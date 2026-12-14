package fittune

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/qompassai/rose/fs/gguf"
)

// FactsFromGGUF extracts ModelFacts from a parsed GGUF model. Every
// number comes from the file's key-values and tensor table. Missing
// keys that the estimate depends on are errors, not defaults -- with
// one exception: a missing per-layer KV head array falls back to the
// declared minimum head count, which prices KV at or below the truth
// only when a model varies KV heads per layer, and the fallback is
// reported through the returned notes.
func FactsFromGGUF(f *gguf.Model, source string) (ModelFacts, []string, error) {
	if f == nil {
		return ModelFacts{}, nil, fmt.Errorf("no GGUF model supplied")
	}
	kv := f.KV()
	if kv == nil {
		return ModelFacts{}, nil, fmt.Errorf("%s: GGUF metadata missing", source)
	}

	arch := kv.Architecture()
	layers := kv.BlockCount()
	if layers == 0 || layers > MaxLayers {
		return ModelFacts{}, nil, fmt.Errorf("%s: GGUF declares %d block layers", source, layers)
	}
	embedding := kv.EmbeddingLength()
	if embedding == 0 {
		return ModelFacts{}, nil, fmt.Errorf("%s: GGUF declares no embedding length", source)
	}

	facts := ModelFacts{
		Source:       source,
		Format:       "gguf",
		Architecture: arch,
		QuantLabel:   kv.FileType().String(),
		Layers:       int(layers),
		Embedding:    int(embedding),
		MaxContext:   int(kv.ContextLength()),
		Experts:      int(kv.Uint("expert_count")),
		FileBytes:    f.FileSize(),
	}

	// Head dimensions: explicit key/value lengths win; otherwise the
	// embedding divided by the query head count, which is the layout
	// every architecture in the GGUF ecosystem uses by default.
	headsQ := kv.HeadCountMax()
	if headsQ == 0 {
		return ModelFacts{}, nil, fmt.Errorf("%s: GGUF declares no attention head count", source)
	}
	headDimK := kv.Uint("attention.key_length")
	if headDimK == 0 {
		headDimK = embedding / headsQ
	}
	headDimV := kv.Uint("attention.value_length")
	if headDimV == 0 {
		headDimV = headDimK
	}
	if headDimK == 0 || headDimV == 0 {
		return ModelFacts{}, nil, fmt.Errorf("%s: cannot derive head dimensions (embedding %d, heads %d)", source, embedding, headsQ)
	}
	facts.HeadDimK = int(headDimK)
	facts.HeadDimV = int(headDimV)

	// KV heads: the key may hold one value per layer (models whose
	// layers differ) or a single scalar, stored as uints or ints
	// depending on the writer.
	var notes []string
	kvHeads := uintSlice(kv, "attention.head_count_kv")
	switch {
	case len(kvHeads) == int(layers):
		facts.KVHeads = make([]int, layers)
		for i, h := range kvHeads {
			facts.KVHeads[i] = int(h)
		}
	case len(kvHeads) == 1:
		facts.KVHeads = make([]int, layers)
		for i := range facts.KVHeads {
			facts.KVHeads[i] = int(kvHeads[0])
		}
	default:
		min := kv.HeadCountKVMin()
		if min == 0 {
			return ModelFacts{}, nil, fmt.Errorf("%s: GGUF declares no KV head count", source)
		}
		facts.KVHeads = make([]int, layers)
		for i := range facts.KVHeads {
			facts.KVHeads[i] = int(min)
		}
		notes = append(notes, "per-layer KV head counts not readable; priced every layer at the declared minimum KV head count")
	}

	// Sliding window: applied only with a readable per-layer pattern.
	if w := kv.Uint("attention.sliding_window"); w > 0 {
		facts.SlidingWindow = int(w)
		if pattern := kv.KeyValue("attention.sliding_window_pattern").Bools(); len(pattern) == int(layers) {
			facts.SWALayers = pattern
		}
	}

	// Tensor accounting: exact bytes from the tensor table, split by
	// block layer so placement can be priced per layer.
	facts.WeightsLayer = make([]uint64, layers)
	for _, t := range f.Tensors().Items() {
		b := uint64(t.NumBytes())
		facts.WeightsTotal += b
		switch {
		case strings.HasPrefix(t.Name, "blk."):
			idx, ok := blockIndex(t.Name)
			if !ok || idx >= int(layers) {
				return ModelFacts{}, nil, fmt.Errorf("%s: tensor %q names a block outside [0, %d)", source, t.Name, layers)
			}
			facts.WeightsLayer[idx] += b
		case strings.HasPrefix(t.Name, "token_embd"):
			facts.WeightsEmbed += b
		default:
			// output.weight, output_norm.weight, and any other
			// non-block tensor follow the output head.
			facts.WeightsOutput += b
		}
	}

	if err := facts.Validate(); err != nil {
		return ModelFacts{}, nil, fmt.Errorf("%s: %w", source, err)
	}
	return facts, notes, nil
}

// uintSlice reads a metadata key as a slice of uint64, accepting the
// uint and int storage forms GGUF writers use, mirroring the
// metadata package's own range accessor. A scalar arrives as a
// single-element slice; a missing or negative-containing value
// arrives empty.
func uintSlice(kv *gguf.Metadata, key string) []uint64 {
	v := kv.KeyValue(key)
	if u := v.Uints(); len(u) > 0 {
		return u
	}
	ints := v.Ints()
	if len(ints) > 0 {
		out := make([]uint64, len(ints))
		for i, n := range ints {
			if n < 0 {
				return nil
			}
			out[i] = uint64(n)
		}
		return out
	}
	// Scalar storage: the value is a single number, not an array —
	// the same final fallback the metadata package's uintRange uses.
	if u := kv.Uint(key); u > 0 {
		return []uint64{u}
	}
	return nil
}

// blockIndex parses the layer number out of a "blk.<n>." tensor name.
func blockIndex(name string) (int, bool) {
	rest, ok := strings.CutPrefix(name, "blk.")
	if !ok {
		return 0, false
	}
	num, _, ok := strings.Cut(rest, ".")
	if !ok {
		return 0, false
	}
	n, err := strconv.Atoi(num)
	if err != nil || n < 0 {
		return 0, false
	}
	return n, true
}
