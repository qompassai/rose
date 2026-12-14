package fittune

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
)

// MaxSafetensorsHeader bounds the JSON header read from any one
// safetensors shard. Real headers are kilobytes to a few megabytes;
// the bound exists so a corrupt or hostile file cannot make the
// reader allocate without limit.
const MaxSafetensorsHeader = 64 << 20

// MaxSafetensorsShards bounds the shard count in one model directory.
const MaxSafetensorsShards = 4096

type safetensorsTensor struct {
	DType       string   `json:"dtype"`
	Shape       []int64  `json:"shape"`
	DataOffsets [2]int64 `json:"data_offsets"`
}

type hfConfig struct {
	Architectures     []string `json:"architectures"`
	HiddenSize        int      `json:"hidden_size"`
	NumHiddenLayers   int      `json:"num_hidden_layers"`
	NumAttentionHeads int      `json:"num_attention_heads"`
	NumKeyValueHeads  *int     `json:"num_key_value_heads"`
	HeadDim           int      `json:"head_dim"`
	MaxPositionEmbeds int      `json:"max_position_embeddings"`
	NumLocalExperts   int      `json:"num_local_experts"`
	NumRoutedExperts  int      `json:"num_routed_experts"`
	SlidingWindow     *int     `json:"sliding_window"`
	TextConfig        *struct {
		HiddenSize        int  `json:"hidden_size"`
		NumHiddenLayers   int  `json:"num_hidden_layers"`
		NumAttentionHeads int  `json:"num_attention_heads"`
		NumKeyValueHeads  *int `json:"num_key_value_heads"`
		HeadDim           int  `json:"head_dim"`
		MaxPositionEmbeds int  `json:"max_position_embeddings"`
	} `json:"text_config"`
}

// layerNamePattern attributes a tensor to a block layer in the
// layouts Hugging Face architectures use: model.layers.3.*,
// model.language_model.layers.3.*, transformer.h.3.*, layers.3.*.
var layerNamePattern = regexp.MustCompile(`(?:^|\.)(?:layers|h)\.(\d+)\.`)

// FactsFromSafetensorsDir extracts ModelFacts from a Hugging Face
// layout directory: one or more *.safetensors shards plus config.json.
// Tensor bytes come from the headers' data_offsets -- exact, not
// dtype arithmetic. Anything the estimate depends on that the
// directory does not declare is an error, not a default.
func FactsFromSafetensorsDir(dir string) (ModelFacts, []string, error) {
	info, err := os.Stat(dir)
	if err != nil {
		return ModelFacts{}, nil, fmt.Errorf("safetensors model: %w", err)
	}
	if !info.IsDir() {
		return ModelFacts{}, nil, fmt.Errorf("safetensors model: %s is not a directory", dir)
	}

	cfgBytes, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return ModelFacts{}, nil, fmt.Errorf("safetensors model: cannot estimate without config.json: %w", err)
	}
	var cfg hfConfig
	if err := json.Unmarshal(cfgBytes, &cfg); err != nil {
		return ModelFacts{}, nil, fmt.Errorf("safetensors model: parse config.json: %w", err)
	}
	if cfg.NumHiddenLayers == 0 && cfg.TextConfig != nil {
		tc := cfg.TextConfig
		cfg.HiddenSize = tc.HiddenSize
		cfg.NumHiddenLayers = tc.NumHiddenLayers
		cfg.NumAttentionHeads = tc.NumAttentionHeads
		cfg.NumKeyValueHeads = tc.NumKeyValueHeads
		cfg.HeadDim = tc.HeadDim
		cfg.MaxPositionEmbeds = tc.MaxPositionEmbeds
	}
	if cfg.NumHiddenLayers <= 0 || cfg.HiddenSize <= 0 || cfg.NumAttentionHeads <= 0 {
		return ModelFacts{}, nil, fmt.Errorf("safetensors model: config.json lacks num_hidden_layers, hidden_size, or num_attention_heads; cannot estimate")
	}
	if cfg.NumHiddenLayers > MaxLayers {
		return ModelFacts{}, nil, fmt.Errorf("safetensors model: config declares %d layers, above the %d sanity bound", cfg.NumHiddenLayers, MaxLayers)
	}

	kvHeads := cfg.NumAttentionHeads
	if cfg.NumKeyValueHeads != nil {
		kvHeads = *cfg.NumKeyValueHeads
	}
	if kvHeads <= 0 {
		return ModelFacts{}, nil, fmt.Errorf("safetensors model: config declares %d KV heads", kvHeads)
	}
	headDim := cfg.HeadDim
	if headDim == 0 {
		headDim = cfg.HiddenSize / cfg.NumAttentionHeads
	}
	if headDim == 0 {
		return ModelFacts{}, nil, fmt.Errorf("safetensors model: cannot derive head dimension (hidden %d, heads %d)", cfg.HiddenSize, cfg.NumAttentionHeads)
	}

	experts := cfg.NumLocalExperts
	if experts == 0 {
		experts = cfg.NumRoutedExperts
	}

	facts := ModelFacts{
		Source:       dir,
		Format:       "safetensors",
		Layers:       cfg.NumHiddenLayers,
		Embedding:    cfg.HiddenSize,
		HeadDimK:     headDim,
		HeadDimV:     headDim,
		MaxContext:   cfg.MaxPositionEmbeds,
		Experts:      experts,
		WeightsLayer: make([]uint64, cfg.NumHiddenLayers),
		KVHeads:      make([]int, cfg.NumHiddenLayers),
	}
	for i := range facts.KVHeads {
		facts.KVHeads[i] = kvHeads
	}
	if len(cfg.Architectures) > 0 {
		facts.Architecture = cfg.Architectures[0]
	}
	if cfg.SlidingWindow != nil {
		facts.SlidingWindow = *cfg.SlidingWindow
	}

	entries, err := os.ReadDir(dir)
	if err != nil {
		return ModelFacts{}, nil, fmt.Errorf("safetensors model: %w", err)
	}
	var shards []string
	for _, e := range entries {
		if !e.IsDir() && strings.HasSuffix(e.Name(), ".safetensors") {
			shards = append(shards, filepath.Join(dir, e.Name()))
		}
	}
	sort.Strings(shards)
	if len(shards) == 0 {
		return ModelFacts{}, nil, fmt.Errorf("safetensors model: no .safetensors shards in %s", dir)
	}
	if len(shards) > MaxSafetensorsShards {
		return ModelFacts{}, nil, fmt.Errorf("safetensors model: %d shards, above the %d bound", len(shards), MaxSafetensorsShards)
	}

	for _, shard := range shards {
		if err := facts.addSafetensorsShard(shard); err != nil {
			return ModelFacts{}, nil, err
		}
	}

	if err := facts.Validate(); err != nil {
		return ModelFacts{}, nil, fmt.Errorf("safetensors model: %w", err)
	}
	return facts, nil, nil
}

// addSafetensorsShard folds one shard's header into the facts.
func (facts *ModelFacts) addSafetensorsShard(path string) error {
	fh, err := os.Open(path)
	if err != nil {
		return fmt.Errorf("safetensors model: %w", err)
	}
	defer fh.Close()

	st, err := fh.Stat()
	if err != nil {
		return fmt.Errorf("safetensors model: %w", err)
	}
	facts.FileBytes += uint64(st.Size())

	var lenBuf [8]byte
	if _, err := io.ReadFull(fh, lenBuf[:]); err != nil {
		return fmt.Errorf("safetensors model: %s: read header length: %w", path, err)
	}
	headerLen := binary.LittleEndian.Uint64(lenBuf[:])
	if headerLen == 0 || headerLen > MaxSafetensorsHeader {
		return fmt.Errorf("safetensors model: %s: header length %d outside (0, %d]", path, headerLen, MaxSafetensorsHeader)
	}
	header := make([]byte, headerLen)
	if _, err := io.ReadFull(fh, header); err != nil {
		return fmt.Errorf("safetensors model: %s: read header: %w", path, err)
	}
	var tensors map[string]safetensorsTensor
	if err := json.Unmarshal(header, &tensors); err != nil {
		return fmt.Errorf("safetensors model: %s: parse header: %w", path, err)
	}

	for name, t := range tensors {
		if name == "__metadata__" {
			continue
		}
		if t.DataOffsets[1] < t.DataOffsets[0] || t.DataOffsets[0] < 0 {
			return fmt.Errorf("safetensors model: %s: tensor %q has invalid data offsets %v", path, name, t.DataOffsets)
		}
		b := uint64(t.DataOffsets[1] - t.DataOffsets[0])
		facts.WeightsTotal += b
		switch {
		case layerNamePattern.MatchString(name):
			m := layerNamePattern.FindStringSubmatch(name)
			var idx int
			if _, err := fmt.Sscanf(m[1], "%d", &idx); err != nil || idx < 0 || idx >= facts.Layers {
				return fmt.Errorf("safetensors model: %s: tensor %q names a layer outside [0, %d)", path, name, facts.Layers)
			}
			facts.WeightsLayer[idx] += b
		case strings.Contains(name, "embed_tokens") || strings.Contains(name, "tok_embeddings") ||
			strings.HasSuffix(name, "wte.weight") || strings.Contains(name, "embed_in"):
			facts.WeightsEmbed += b
		default:
			// lm_head, final norms, and anything else non-layer
			// follow the output head.
			facts.WeightsOutput += b
		}
	}
	return nil
}
