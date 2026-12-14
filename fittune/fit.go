// Package fittune implements rose's pre-flight fit estimator and the
// fingerprint-bound empirical tuning profiles.
//
// The estimator predicts VRAM and RAM for a (model artefact x context x
// KV mode x placement) combination from the artefact's own metadata --
// GGUF key-values and tensor tables, or safetensors headers plus the
// model's config.json -- never from per-model lookup tables. When an
// artefact's metadata cannot support an estimate, the code says so with
// an error instead of guessing.
//
// The tuning half sweeps the serving knobs rose actually exposes against
// a fixed deterministic probe set on the machine the profile will run
// on, and persists the winner as a named profile stamped with hardware
// and build fingerprints. A profile whose fingerprints no longer match
// the machine or the build is stale: loading it is refused until it is
// revalidated. Heuristic defaults are never presented as measurements.
package fittune

import (
	"errors"
	"fmt"
	"strings"
)

// Bounds for externally supplied values, per Tiger Style: every input
// is validated against a named maximum before it drives any work.
const (
	// MaxContext caps a single fit request so a typo cannot produce a
	// silently astronomical KV estimate.
	MaxContext = 4_194_304
	// MaxLayers caps per-layer slices accepted from artefact metadata.
	MaxLayers = 10_000
	// MaxProfileName bounds tuning profile names (they become filenames).
	MaxProfileName = 64
)

// DefaultContextForVRAM mirrors the server's VRAM-tier default
// context (server/routes.go, "vram-based default context"): the
// context length a hand-run server uses when nothing sets one. The
// server sums VRAM across the GPUs it can see minus a per-GPU
// overhead; the tune surface prices a single target GPU, so the
// tier is applied to that GPU's total — the tiers differ only
// within the overhead of a threshold.
func DefaultContextForVRAM(totalVRAM uint64) int {
	switch {
	case totalVRAM >= 47<<30:
		return 262144
	case totalVRAM >= 23<<30:
		return 32768
	default:
		return 4096
	}
}

// KVMode names a KV cache element format, using llama.cpp's cache-type
// spellings, which are also the values ROSE_KV_CACHE_TYPE accepts.
type KVMode string

// KV cache modes rose can pass to its llama.cpp-family runner.
const (
	KVF32  KVMode = "f32"
	KVF16  KVMode = "f16"
	KVBF16 KVMode = "bf16"
	KVQ8_0 KVMode = "q8_0"
	KVQ4_0 KVMode = "q4_0"
	KVQ4_1 KVMode = "q4_1"
	KVQ5_0 KVMode = "q5_0"
	KVQ5_1 KVMode = "q5_1"
)

// kvBlockBytes holds, per KV mode, the stored bytes per block and the
// number of elements per block. Quantized formats are block formats:
// q8_0 stores 32 elements in 34 bytes, q4_0 in 18, and so on. These are
// properties of the formats, not of any model.
var kvBlockBytes = map[KVMode][2]uint64{
	KVF32:  {128, 32},
	KVF16:  {64, 32},
	KVBF16: {64, 32},
	KVQ8_0: {34, 32},
	KVQ4_0: {18, 32},
	KVQ4_1: {20, 32},
	KVQ5_0: {22, 32},
	KVQ5_1: {24, 32},
}

// BytesPerElement returns the average stored bytes per KV element.
// The second return value is false for an unknown mode.
func (m KVMode) BytesPerElement() (float64, bool) {
	bb, ok := kvBlockBytes[m]
	if !ok {
		return 0, false
	}
	return float64(bb[0]) / float64(bb[1]), true
}

// PrecisionRank orders KV modes by retained precision for variant
// ranking: higher keeps more information. It is a ranking aid only and
// never enters the byte math.
func (m KVMode) PrecisionRank() int {
	switch m {
	case KVF32:
		return 5
	case KVF16, KVBF16:
		return 4
	case KVQ8_0:
		return 3
	case KVQ5_0, KVQ5_1:
		return 2
	case KVQ4_0, KVQ4_1:
		return 1
	default:
		return 0
	}
}

// ParseKVMode validates a cache-type spelling.
func ParseKVMode(s string) (KVMode, error) {
	m := KVMode(strings.ToLower(strings.TrimSpace(s)))
	if _, ok := kvBlockBytes[m]; !ok {
		return "", fmt.Errorf("unknown KV cache type %q (want one of f32, f16, bf16, q8_0, q4_0, q4_1, q5_0, q5_1)", s)
	}
	return m, nil
}

// ModelFacts is everything the estimator needs, extracted from one
// artefact's metadata. All fields come from the artefact itself.
type ModelFacts struct {
	// Source identifies the artefact: a file path or a model name.
	Source string
	// Format is "gguf" or "safetensors".
	Format string
	// Architecture is the artefact's declared architecture, if any.
	Architecture string
	// QuantLabel is the artefact's declared quantization, if any.
	QuantLabel string

	// Layers is the transformer block count. Must be > 0.
	Layers int
	// Embedding is the model's hidden size. Must be > 0.
	Embedding int
	// HeadDimK and HeadDimV are per-head K and V dimensions.
	HeadDimK int
	HeadDimV int
	// KVHeads holds the KV head count per layer; len == Layers.
	KVHeads []int
	// MaxContext is the artefact's trained context length; 0 means the
	// metadata does not declare one.
	MaxContext int
	// Experts is the MoE expert count; 0 means a dense model. Experts
	// do not change residency: llama.cpp loads every expert's weights.
	Experts int

	// WeightsTotal is the exact sum of tensor bytes in the artefact.
	WeightsTotal uint64
	// WeightsLayer holds tensor bytes per block layer; len == Layers.
	WeightsLayer []uint64
	// WeightsEmbed holds the token embedding tensor bytes. Embeddings
	// stay CPU-resident under partial offload.
	WeightsEmbed uint64
	// WeightsOutput holds the output head and final norm bytes. The
	// output head follows the last offloaded layer's device.
	WeightsOutput uint64
	// FileBytes is the artefact's on-disk size across all shards.
	FileBytes uint64

	// SlidingWindow is the sliding-window attention span, 0 if none.
	SlidingWindow int
	// SWALayers marks which layers use sliding-window attention. It is
	// set only when the artefact declares the per-layer pattern; when
	// it is nil the estimator prices every layer at full context and
	// says so in the estimate's notes rather than assuming a pattern.
	SWALayers []bool
}

// Validate checks the facts are internally consistent enough to price.
// An artefact that fails validation cannot be estimated; the caller
// must surface the error, not a number.
func (f ModelFacts) Validate() error {
	if f.Layers <= 0 {
		return errors.New("model metadata declares no transformer layers")
	}
	if f.Layers > MaxLayers {
		return fmt.Errorf("model metadata declares %d layers, above the %d sanity bound", f.Layers, MaxLayers)
	}
	if f.Embedding <= 0 {
		return errors.New("model metadata declares no embedding length")
	}
	if f.HeadDimK <= 0 || f.HeadDimV <= 0 {
		return fmt.Errorf("model metadata declares invalid head dimensions (k=%d, v=%d)", f.HeadDimK, f.HeadDimV)
	}
	if len(f.KVHeads) != f.Layers {
		return fmt.Errorf("KV head counts cover %d layers, model has %d", len(f.KVHeads), f.Layers)
	}
	for i, h := range f.KVHeads {
		if h <= 0 {
			return fmt.Errorf("layer %d declares %d KV heads", i, h)
		}
	}
	if len(f.WeightsLayer) != f.Layers {
		return fmt.Errorf("per-layer weights cover %d layers, model has %d", len(f.WeightsLayer), f.Layers)
	}
	var sum uint64
	for _, w := range f.WeightsLayer {
		sum += w
	}
	if sum+f.WeightsEmbed+f.WeightsOutput != f.WeightsTotal {
		return fmt.Errorf("tensor accounting does not add up: layers %d + embed %d + output %d != total %d",
			sum, f.WeightsEmbed, f.WeightsOutput, f.WeightsTotal)
	}
	if f.WeightsTotal == 0 {
		return errors.New("model metadata declares no tensor bytes")
	}
	if f.SWALayers != nil && len(f.SWALayers) != f.Layers {
		return fmt.Errorf("sliding-window pattern covers %d layers, model has %d", len(f.SWALayers), f.Layers)
	}
	return nil
}

// FitRequest is one (context x KV mode x placement) combination to
// price. GPULayers of -1 means "all layers"; 0 means CPU only.
type FitRequest struct {
	Context   int
	KV        KVMode
	GPULayers int
	// Batch is the runner's batch size (num_batch). It sizes the
	// compute-buffer allowance. Zero selects DefaultBatch.
	Batch int
}

// DefaultBatch mirrors api.DefaultOptions' runner batch.
const DefaultBatch = 512

// Compute-buffer allowance constants. The weights and KV figures in an
// Estimate are exact arithmetic over the artefact's tensor table; the
// compute buffer is not derivable from metadata, so it is priced as a
// stated allowance: a fixed graph allowance plus a per-batch-token
// activation allowance scaled by hidden size. The constants are
// calibrated against the compute buffers llama-server (b11556) reports
// in its load log on this estate's hardware; the calibration evidence
// is recorded with the fit/tune commission record. Treat the compute
// figure as an allowance with margin, never as a measurement.
//
// Calibration, 2026-12-14, RTX A6000, batch 512: llama-server reported
// compute buffers of 212 MiB (qwen2.5-coder-7b), 200 MiB
// (qwen3-8b) and 290 MiB (qwen3moe-30b) where this allowance yields
// 142-151 MiB — but its model/context accounting sits below the exact
// tensor/KV sums by more than that gap, so predicted totals landed
// +2.3% to +7.4% above the measured device totals across the three
// models: conservative, the safe side for a fit gate. The constants
// are deliberately not chased closer; the residual is llama.cpp's
// accounting, not arithmetic error.
const (
	computeBaseBytes        = 128 << 20 // 128 MiB graph + misc buffers
	computeBytesPerTokenDim = 8         // bytes per (batch token x hidden unit)
)

// Estimate is the priced result of one FitRequest. Byte fields are
// exact sums unless a field's name says Allowance.
type Estimate struct {
	Request   FitRequest
	GPULayers int // resolved: 0..Layers

	WeightsGPU uint64
	WeightsRAM uint64
	KVCacheGPU uint64
	KVCacheRAM uint64
	// ComputeGPU and ComputeRAM are allowances (see constants above),
	// charged to a side when any of the graph executes there.
	ComputeGPU uint64
	ComputeRAM uint64

	TotalVRAM uint64
	TotalRAM  uint64

	Notes []string
}

// Price prices one request against the facts. It is a pure
// function: same facts and request, same numbers.
func Price(facts ModelFacts, req FitRequest) (Estimate, error) {
	if err := facts.Validate(); err != nil {
		return Estimate{}, err
	}
	if req.Context <= 0 || req.Context > MaxContext {
		return Estimate{}, fmt.Errorf("context %d outside (0, %d]", req.Context, MaxContext)
	}
	bpe, ok := req.KV.BytesPerElement()
	if !ok {
		return Estimate{}, fmt.Errorf("unknown KV cache type %q", string(req.KV))
	}
	batch := req.Batch
	if batch == 0 {
		batch = DefaultBatch
	}
	if batch < 0 || batch > MaxContext {
		return Estimate{}, fmt.Errorf("batch %d outside [0, %d]", batch, MaxContext)
	}

	gpuLayers := req.GPULayers
	switch {
	case gpuLayers == -1:
		gpuLayers = facts.Layers
	case gpuLayers < -1 || gpuLayers > facts.Layers:
		return Estimate{}, fmt.Errorf("GPU layers %d outside [-1, %d]", req.GPULayers, facts.Layers)
	}

	est := Estimate{Request: req, GPULayers: gpuLayers}
	req.Batch = batch
	est.Request = req

	// Weights: block layers split at the offload boundary. llama.cpp
	// offloads a prefix of the block stack; per-layer sizes are close
	// enough that prefix vs suffix placement is inside the allowance
	// margin, and the exact per-layer table is used either way.
	for i := 0; i < facts.Layers; i++ {
		if i < gpuLayers {
			est.WeightsGPU += facts.WeightsLayer[i]
		} else {
			est.WeightsRAM += facts.WeightsLayer[i]
		}
	}
	// Embeddings stay CPU-resident under partial offload and join the
	// GPU only at full offload. The output head follows the GPU when
	// any layer is offloaded.
	if gpuLayers == facts.Layers {
		est.WeightsGPU += facts.WeightsEmbed
	} else {
		est.WeightsRAM += facts.WeightsEmbed
	}
	if gpuLayers > 0 {
		est.WeightsGPU += facts.WeightsOutput
	} else {
		est.WeightsRAM += facts.WeightsOutput
	}

	// KV cache: per layer, K and V for every context position. The
	// cache lives on the same side as the layer that owns it.
	for i := 0; i < facts.Layers; i++ {
		ctx := uint64(req.Context)
		if facts.SWALayers != nil && facts.SWALayers[i] && facts.SlidingWindow > 0 && uint64(facts.SlidingWindow) < ctx {
			ctx = uint64(facts.SlidingWindow)
		}
		perLayer := ctx * uint64(facts.KVHeads[i]) * uint64(facts.HeadDimK+facts.HeadDimV)
		bytes := uint64(float64(perLayer) * bpe)
		if i < gpuLayers {
			est.KVCacheGPU += bytes
		} else {
			est.KVCacheRAM += bytes
		}
	}
	if facts.SlidingWindow > 0 && facts.SWALayers == nil {
		est.Notes = append(est.Notes, "artefact declares a sliding window but no per-layer pattern; KV priced at full context (conservative)")
	}

	allowance := uint64(computeBaseBytes) + uint64(batch)*uint64(facts.Embedding)*computeBytesPerTokenDim
	if gpuLayers > 0 {
		est.ComputeGPU = allowance
	}
	if gpuLayers < facts.Layers {
		est.ComputeRAM = allowance
	}

	est.TotalVRAM = est.WeightsGPU + est.KVCacheGPU + est.ComputeGPU
	est.TotalRAM = est.WeightsRAM + est.KVCacheRAM + est.ComputeRAM
	return est, nil
}
