package fittune

import (
	"math"
	"testing"
)

// testFacts: 4 layers, hidden 64, 2 KV heads per layer, head dims
// 16+16, 1000 bytes of weights per layer, 500 embed, 300 output.
func testFacts() ModelFacts {
	f := ModelFacts{
		Source:        "test",
		Format:        "gguf",
		Architecture:  "testarch",
		Layers:        4,
		Embedding:     64,
		HeadDimK:      16,
		HeadDimV:      16,
		KVHeads:       []int{2, 2, 2, 2},
		MaxContext:    8192,
		WeightsLayer:  []uint64{1000, 1000, 1000, 1000},
		WeightsEmbed:  500,
		WeightsOutput: 300,
	}
	f.WeightsTotal = 4800
	return f
}

func TestEstimateFullGPU(t *testing.T) {
	est, err := Price(testFacts(), FitRequest{Context: 1024, KV: KVF16, GPULayers: -1})
	if err != nil {
		t.Fatalf("Estimate: %v", err)
	}
	if est.GPULayers != 4 {
		t.Errorf("GPULayers = %d, want 4", est.GPULayers)
	}
	if est.WeightsGPU != 4800 || est.WeightsRAM != 0 {
		t.Errorf("weights GPU/RAM = %d/%d, want 4800/0", est.WeightsGPU, est.WeightsRAM)
	}
	// KV per layer: 1024 positions x 2 heads x (16+16) dims x 2 bytes.
	wantKV := uint64(1024*2*32*2) * 4
	if est.KVCacheGPU != wantKV || est.KVCacheRAM != 0 {
		t.Errorf("KV GPU/RAM = %d/%d, want %d/0", est.KVCacheGPU, est.KVCacheRAM, wantKV)
	}
	wantCompute := uint64(computeBaseBytes) + uint64(DefaultBatch)*64*computeBytesPerTokenDim
	if est.ComputeGPU != wantCompute || est.ComputeRAM != 0 {
		t.Errorf("compute GPU/RAM = %d/%d, want %d/0", est.ComputeGPU, est.ComputeRAM, wantCompute)
	}
	if est.TotalVRAM != 4800+wantKV+wantCompute {
		t.Errorf("TotalVRAM = %d, want %d", est.TotalVRAM, 4800+wantKV+wantCompute)
	}
}

func TestEstimatePartialOffload(t *testing.T) {
	est, err := Price(testFacts(), FitRequest{Context: 1024, KV: KVF16, GPULayers: 2})
	if err != nil {
		t.Fatalf("Estimate: %v", err)
	}
	// Layers 0,1 + output head on GPU; layers 2,3 + embed in RAM.
	if est.WeightsGPU != 2300 || est.WeightsRAM != 2500 {
		t.Errorf("weights GPU/RAM = %d/%d, want 2300/2500", est.WeightsGPU, est.WeightsRAM)
	}
	perLayer := uint64(1024*2*32*2)
	if est.KVCacheGPU != 2*perLayer || est.KVCacheRAM != 2*perLayer {
		t.Errorf("KV GPU/RAM = %d/%d, want %d/%d", est.KVCacheGPU, est.KVCacheRAM, 2*perLayer, 2*perLayer)
	}
	if est.ComputeGPU == 0 || est.ComputeRAM == 0 {
		t.Errorf("split execution should charge the compute allowance to both sides, got %d/%d", est.ComputeGPU, est.ComputeRAM)
	}
}

func TestEstimateCPUOnly(t *testing.T) {
	est, err := Price(testFacts(), FitRequest{Context: 512, KV: KVQ8_0, GPULayers: 0})
	if err != nil {
		t.Fatalf("Estimate: %v", err)
	}
	if est.TotalVRAM != 0 {
		t.Errorf("TotalVRAM = %d, want 0 for CPU-only", est.TotalVRAM)
	}
	if est.WeightsRAM != 4800 {
		t.Errorf("WeightsRAM = %d, want 4800", est.WeightsRAM)
	}
	// q8_0: 34 bytes per 32 elements.
	wantKV := uint64(float64(512*2*32) * (34.0 / 32.0)) * 4
	if est.KVCacheRAM != wantKV {
		t.Errorf("KVCacheRAM = %d, want %d", est.KVCacheRAM, wantKV)
	}
}

func TestEstimateQuantizedKVBytes(t *testing.T) {
	f := testFacts()
	f.Layers = 1
	f.KVHeads = []int{1}
	f.WeightsLayer = []uint64{1000}
	f.WeightsTotal = 1000 + 500 + 300
	est, err := Price(f, FitRequest{Context: 3200, KV: KVQ4_0, GPULayers: 1})
	if err != nil {
		t.Fatalf("Estimate: %v", err)
	}
	// 3200 positions x 1 head x 32 dims x (18/32) bytes = 57600.
	want := uint64(3200 * 32 * 18 / 32)
	if est.KVCacheGPU != want {
		t.Errorf("KVCacheGPU = %d, want %d", est.KVCacheGPU, want)
	}
}

func TestEstimateSlidingWindow(t *testing.T) {
	f := testFacts()
	f.SlidingWindow = 100
	f.SWALayers = []bool{true, false, true, false}
	est, err := Price(f, FitRequest{Context: 1000, KV: KVF16, GPULayers: -1})
	if err != nil {
		t.Fatalf("Estimate: %v", err)
	}
	swa := uint64(100*2*32*2)
	full := uint64(1000*2*32*2)
	if est.KVCacheGPU != 2*swa+2*full {
		t.Errorf("KVCacheGPU = %d, want %d", est.KVCacheGPU, 2*swa+2*full)
	}

	// Without a per-layer pattern the window must not be assumed.
	f.SWALayers = nil
	est, err = Price(f, FitRequest{Context: 1000, KV: KVF16, GPULayers: -1})
	if err != nil {
		t.Fatalf("Estimate: %v", err)
	}
	if est.KVCacheGPU != 4*full {
		t.Errorf("KVCacheGPU without pattern = %d, want %d (full context)", est.KVCacheGPU, 4*full)
	}
	if len(est.Notes) == 0 {
		t.Error("expected a note explaining the sliding-window pricing")
	}
}

func TestEstimateRejectsBadRequests(t *testing.T) {
	f := testFacts()
	cases := []FitRequest{
		{Context: 0, KV: KVF16, GPULayers: -1},
		{Context: -5, KV: KVF16, GPULayers: -1},
		{Context: MaxContext + 1, KV: KVF16, GPULayers: -1},
		{Context: 1024, KV: KVMode("q9_9"), GPULayers: -1},
		{Context: 1024, KV: KVF16, GPULayers: 5},  // more layers than the model has
		{Context: 1024, KV: KVF16, GPULayers: -2}, // only -1 is a valid sentinel
		{Context: 1024, KV: KVF16, GPULayers: -1, Batch: -1},
	}
	for i, req := range cases {
		if _, err := Price(f, req); err == nil {
			t.Errorf("case %d (%+v): expected error, got none", i, req)
		}
	}
}

func TestFactsValidateRejectsInconsistent(t *testing.T) {
	cases := map[string]func(*ModelFacts){
		"no layers":      func(f *ModelFacts) { f.Layers = 0 },
		"kv heads short": func(f *ModelFacts) { f.KVHeads = f.KVHeads[:3] },
		"kv heads zero":  func(f *ModelFacts) { f.KVHeads[1] = 0 },
		"weights short":  func(f *ModelFacts) { f.WeightsLayer = f.WeightsLayer[:2] },
		"weights lie":    func(f *ModelFacts) { f.WeightsTotal++ },
		"no head dim":    func(f *ModelFacts) { f.HeadDimK = 0 },
		"swa short":      func(f *ModelFacts) { f.SWALayers = []bool{true} },
	}
	for name, mutate := range cases {
		f := testFacts()
		mutate(&f)
		if err := f.Validate(); err == nil {
			t.Errorf("%s: expected validation error, got none", name)
		}
	}
}

func TestKVModeBytesPerElement(t *testing.T) {
	for mode, want := range map[KVMode]float64{
		KVF32: 4, KVF16: 2, KVBF16: 2,
		KVQ8_0: 34.0 / 32, KVQ4_0: 18.0 / 32, KVQ4_1: 20.0 / 32,
		KVQ5_0: 22.0 / 32, KVQ5_1: 24.0 / 32,
	} {
		got, ok := mode.BytesPerElement()
		if !ok || math.Abs(got-want) > 1e-9 {
			t.Errorf("%s: BytesPerElement = %v, %v; want %v", mode, got, ok, want)
		}
	}
	if _, ok := KVMode("nope").BytesPerElement(); ok {
		t.Error("unknown mode reported a bytes-per-element")
	}
	if _, err := ParseKVMode("Q8_0"); err != nil {
		t.Errorf("ParseKVMode should accept case-insensitive spellings: %v", err)
	}
	if _, err := ParseKVMode("int8"); err == nil {
		t.Error("ParseKVMode accepted an unknown type")
	}
}

func TestDefaultContextForVRAMTiers(t *testing.T) {
	cases := []struct {
		vram uint64
		want int
	}{
		{8 << 30, 4096},
		{23<<30 - 1, 4096},
		{23 << 30, 32768},
		{44 << 30, 32768}, // the A6000 class: rose-serve's effective tier
		{47<<30 - 1, 32768},
		{47 << 30, 262144},
		{80 << 30, 262144},
	}
	for _, c := range cases {
		if got := DefaultContextForVRAM(c.vram); got != c.want {
			t.Errorf("DefaultContextForVRAM(%d) = %d, want %d", c.vram, got, c.want)
		}
	}
}
