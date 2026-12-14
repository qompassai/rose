package fittune

import (
	"fmt"
	"sort"
)

// Workload names the use a ranking is computed for. The ranking rules
// differ per workload and are stated on RankVariants; there is no
// workload-free "best" configuration.
type Workload string

// Workloads the fit estimator can rank for.
const (
	WorkloadChat  Workload = "chat"
	WorkloadCoder Workload = "coder"
	WorkloadBatch Workload = "batch"
)

// ParseWorkload validates a workload spelling.
func ParseWorkload(s string) (Workload, error) {
	switch Workload(s) {
	case WorkloadChat, WorkloadCoder, WorkloadBatch:
		return Workload(s), nil
	default:
		return "", fmt.Errorf("unknown workload %q (want chat, coder, or batch)", s)
	}
}

// FreeMemory is the live memory snapshot a variant is priced against:
// one target GPU plus system RAM.
type FreeMemory struct {
	GPUName  string
	GPUTotal uint64
	GPUFree  uint64
	RAMTotal uint64
	RAMFree  uint64
}

// Variant is one priced combination with its fit verdict against a
// live memory snapshot.
type Variant struct {
	Request  FitRequest
	Estimate Estimate

	FitsVRAM bool
	FitsRAM  bool
	// HeadroomVRAM is GPUFree - TotalVRAM when it fits, else negative
	// space is reported through FitsVRAM only (the field stays 0).
	HeadroomVRAM uint64

	// Score is the workload ranking score; higher is better. It is a
	// ranking aid computed by the stated rules, not a performance
	// prediction.
	Score float64
	// Rank is 1-based after sorting; 0 for variants that do not fit.
	Rank int
}

// Fits reports whether the variant fits on both sides.
func (v Variant) Fits() bool { return v.FitsVRAM && v.FitsRAM }

// contextLadder is the bounded set of context sizes variants are
// priced at, before the model's own maximum is added.
var contextLadder = []int{4096, 8192, 16384, 32768, 65536, 131072}

// variantKVModes is the bounded set of KV modes variants are priced
// in: full precision, the near-lossless quant, and the compact quant.
var variantKVModes = []KVMode{KVF16, KVQ8_0, KVQ4_0}

// EnumerateVariants prices the bounded grid of (context x KV mode x
// placement) combinations for a model. Placement offers, per cell:
// full GPU offload, the largest partial offload whose weights alone
// fit the GPU's free memory, and CPU only. The grid is deliberately
// small -- at most len(contextLadder)+1 contexts x 3 KV modes x 3
// placements -- so the full table stays readable.
func EnumerateVariants(facts ModelFacts, free FreeMemory) ([]Variant, error) {
	if err := facts.Validate(); err != nil {
		return nil, err
	}

	contexts := make([]int, 0, len(contextLadder)+1)
	for _, c := range contextLadder {
		if facts.MaxContext == 0 || c <= facts.MaxContext {
			contexts = append(contexts, c)
		}
	}
	if facts.MaxContext > 0 {
		seen := false
		for _, c := range contexts {
			if c == facts.MaxContext {
				seen = true
			}
		}
		if !seen {
			contexts = append(contexts, facts.MaxContext)
		}
	}
	sort.Ints(contexts)

	var variants []Variant
	for _, ctx := range contexts {
		for _, kv := range variantKVModes {
			placements := []int{facts.Layers, 0}
			if p := largestFittingOffload(facts, free.GPUFree); p > 0 && p < facts.Layers {
				placements = append(placements, p)
			}
			for _, g := range placements {
				est, err := Price(facts, FitRequest{Context: ctx, KV: kv, GPULayers: g})
				if err != nil {
					return nil, err
				}
				v := Variant{Request: est.Request, Estimate: est}
				v.FitsVRAM = est.TotalVRAM <= free.GPUFree
				v.FitsRAM = est.TotalRAM <= free.RAMFree
				if v.FitsVRAM {
					v.HeadroomVRAM = free.GPUFree - est.TotalVRAM
				}
				variants = append(variants, v)
			}
		}
	}
	return variants, nil
}

// largestFittingOffload returns the largest layer count whose weights
// (plus the output head) fit in gpuFree, ignoring KV and compute --
// it chooses which partial placement is worth pricing, it is not
// itself a fit verdict.
func largestFittingOffload(facts ModelFacts, gpuFree uint64) int {
	used := facts.WeightsOutput
	best := 0
	for i := 0; i < facts.Layers; i++ {
		used += facts.WeightsLayer[i]
		if used > gpuFree {
			break
		}
		best = i + 1
	}
	return best
}

// RankVariants scores fitting variants for a workload and sorts the
// slice best-first, assigning Rank. Non-fitting variants keep Score 0
// and Rank 0 and sort last. The rules, stated so an operator can
// predict the ranking:
//
//   - every workload prefers a larger GPU-resident fraction;
//   - chat then prefers KV precision, then context up to 32k;
//   - coder then prefers context up to the model's maximum, then
//     precision (long contexts are the coder's binding constraint);
//   - batch then prefers VRAM headroom (room for larger batches and
//     parallel slots), then context.
func RankVariants(variants []Variant, facts ModelFacts, workload Workload) {
	gpuFrac := func(v Variant) float64 {
		if facts.WeightsTotal == 0 {
			return 0
		}
		return float64(v.Estimate.WeightsGPU) / float64(facts.WeightsTotal)
	}
	cappedCtx := func(v Variant, cap int) float64 {
		c := v.Request.Context
		if c > cap {
			c = cap
		}
		return float64(c) / 1024.0
	}
	for i := range variants {
		v := &variants[i]
		if !v.Fits() {
			v.Score = 0
			continue
		}
		switch workload {
		case WorkloadCoder:
			v.Score = cappedCtx(*v, facts.MaxContext)*10 + gpuFrac(*v)*100 + float64(v.Request.KV.PrecisionRank())
		case WorkloadBatch:
			headroomGiB := float64(v.HeadroomVRAM) / float64(1<<30)
			if headroomGiB > 20 {
				headroomGiB = 20
			}
			v.Score = gpuFrac(*v)*1000 + headroomGiB*10 + cappedCtx(*v, 32768)
		default: // chat
			v.Score = gpuFrac(*v)*1000 + cappedCtx(*v, 32768) + float64(v.Request.KV.PrecisionRank())*2
		}
	}
	sort.SliceStable(variants, func(i, j int) bool {
		if variants[i].Fits() != variants[j].Fits() {
			return variants[i].Fits()
		}
		return variants[i].Score > variants[j].Score
	})
	rank := 0
	for i := range variants {
		if variants[i].Fits() {
			rank++
			variants[i].Rank = rank
		}
	}
}
