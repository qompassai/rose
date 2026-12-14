package fittune

import "testing"

func generousFree() FreeMemory {
	return FreeMemory{GPUName: "test gpu", GPUTotal: 64 << 30, GPUFree: 64 << 30, RAMTotal: 128 << 30, RAMFree: 128 << 30}
}

func TestEnumerateAndRank(t *testing.T) {
	facts := testFacts()
	variants, err := EnumerateVariants(facts, generousFree())
	if err != nil {
		t.Fatalf("EnumerateVariants: %v", err)
	}
	if len(variants) == 0 {
		t.Fatal("no variants enumerated")
	}
	for _, v := range variants {
		if v.Request.Context > facts.MaxContext && facts.MaxContext > 0 {
			t.Errorf("variant ctx %d exceeds model max %d", v.Request.Context, facts.MaxContext)
		}
	}
	RankVariants(variants, facts, WorkloadChat)
	if !variants[0].Fits() || variants[0].Rank != 1 {
		t.Errorf("top variant = %+v, want a fitting rank-1 variant", variants[0])
	}
	// Chat ranking: full offload at f16 should lead for this model.
	top := variants[0]
	if top.Estimate.GPULayers != facts.Layers || top.Request.KV != KVF16 {
		t.Errorf("top chat variant = ctx %d kv %s gpu %d, want full offload f16", top.Request.Context, top.Request.KV, top.Estimate.GPULayers)
	}
}

func TestEnumerateNothingFitsGPU(t *testing.T) {
	facts := testFacts()
	free := generousFree()
	free.GPUFree = 100 // bytes: nothing with weights fits
	variants, err := EnumerateVariants(facts, free)
	if err != nil {
		t.Fatalf("EnumerateVariants: %v", err)
	}
	RankVariants(variants, facts, WorkloadChat)
	var cpu *Variant
	for i := range variants {
		if variants[i].Estimate.GPULayers == 0 {
			cpu = &variants[i]
		}
		if variants[i].Estimate.GPULayers > 0 && variants[i].FitsVRAM {
			t.Errorf("GPU variant with %d layers claims to fit in 100 bytes", variants[i].Estimate.GPULayers)
		}
	}
	if cpu == nil || !cpu.Fits() {
		t.Error("CPU-only variant should fit in abundant RAM")
	}
	if variants[0].Estimate.GPULayers != 0 {
		t.Errorf("with no GPU room the top variant should be CPU-only, got %d GPU layers", variants[0].Estimate.GPULayers)
	}
}

func TestRankCoderPrefersContext(t *testing.T) {
	facts := testFacts()
	variants, err := EnumerateVariants(facts, generousFree())
	if err != nil {
		t.Fatalf("EnumerateVariants: %v", err)
	}
	RankVariants(variants, facts, WorkloadCoder)
	if variants[0].Request.Context != facts.MaxContext {
		t.Errorf("top coder variant ctx = %d, want the model max %d", variants[0].Request.Context, facts.MaxContext)
	}
}
