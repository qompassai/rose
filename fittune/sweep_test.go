package fittune

import (
	"context"
	"errors"
	"testing"
	"time"
)

// fakeMeasurer scores configurations by a deterministic rule:
// baseline shape decodes at 100 tok/s; batch 1024 adds 20; q8_0 KV
// adds 10; half GPU layers costs 50; a config with NumCtx 999 always
// fails to load.
type fakeMeasurer struct {
	calls int
	fatal error
}

func (m *fakeMeasurer) Measure(_ context.Context, cfg Config) (Measurement, error) {
	m.calls++
	if m.fatal != nil {
		return Measurement{}, m.fatal
	}
	if cfg.NumCtx == 999 {
		return Measurement{Config: cfg, Err: "simulated load failure"}, nil
	}
	decode := 100.0
	if cfg.NumBatch == 1024 {
		decode += 20
	}
	if cfg.KVCacheType == "q8_0" {
		decode += 10
	}
	if cfg.NumGPU == 16 {
		decode -= 50
	}
	return Measurement{Config: cfg, DecodeTokPerSec: decode, PrefillTokPerSec: 1000, VRAMBytes: 1 << 30}, nil
}

func baselineConfig() Config {
	return Config{NumCtx: 8192, NumBatch: 512, NumGPU: 32, NumThread: 0, FlashAttention: "auto", KVCacheType: "f16"}
}

func testSpace() KnobSpace {
	return KnobSpace{
		GPULayers: []int{32, 24, 16},
		Batches:   []int{512, 1024, 2048},
		Threads:   []int{0, 8},
		KVTypes:   []string{"f16", "q8_0"},
		Flashes:   []string{"auto", "on"},
	}
}

func TestSweepFindsImprovement(t *testing.T) {
	m := &fakeMeasurer{}
	res, err := Sweep(context.Background(), m, baselineConfig(), testSpace(), 0)
	if err != nil {
		t.Fatalf("Sweep: %v", err)
	}
	if !res.Improved {
		t.Fatalf("expected an improvement, best = %+v", res.Best)
	}
	if res.Best.Config.NumBatch != 1024 || res.Best.Config.KVCacheType != "q8_0" {
		t.Errorf("best config = %+v, want batch 1024 + q8_0", res.Best.Config)
	}
	if res.Best.Config.NumGPU != 32 {
		t.Errorf("best NumGPU = %d, want 32 (half offload is worse)", res.Best.Config.NumGPU)
	}
	wantDelta := 30.0 // (130-100)/100
	if res.DeltaPct < wantDelta-0.01 || res.DeltaPct > wantDelta+0.01 {
		t.Errorf("DeltaPct = %v, want %v", res.DeltaPct, wantDelta)
	}
	if res.Baseline.DecodeTokPerSec != 100 {
		t.Errorf("baseline decode = %v, want 100", res.Baseline.DecodeTokPerSec)
	}
}

func TestSweepBaselineWinsHonestly(t *testing.T) {
	// A measurer where the baseline shape is optimal: every knob
	// change costs performance.
	m := &reverseMeasurer{}
	res, err := Sweep(context.Background(), m, baselineConfig(), testSpace(), 0)
	if err != nil {
		t.Fatalf("Sweep: %v", err)
	}
	if res.Improved {
		t.Errorf("Improved = true, but nothing beat the baseline (best %+v)", res.Best)
	}
	if res.Best.Config != baselineConfig() {
		t.Errorf("best config = %+v, want the baseline", res.Best.Config)
	}
	if res.DeltaPct != 0 {
		t.Errorf("DeltaPct = %v, want 0", res.DeltaPct)
	}
}

type reverseMeasurer struct{ calls int }

func (m *reverseMeasurer) Measure(_ context.Context, cfg Config) (Measurement, error) {
	m.calls++
	decode := 100.0
	if cfg != baselineConfig() {
		decode = 90
	}
	return Measurement{Config: cfg, DecodeTokPerSec: decode, PrefillTokPerSec: 1000}, nil
}

func TestSweepBudgetExhaustionKeepsBest(t *testing.T) {
	m := &fakeMeasurer{}
	res, err := Sweep(context.Background(), m, baselineConfig(), testSpace(), time.Nanosecond)
	if err != nil {
		t.Fatalf("Sweep: %v", err)
	}
	if !res.Exhausted {
		t.Error("expected Exhausted with a nanosecond budget")
	}
	if res.Best.DecodeTokPerSec != 100 {
		t.Errorf("best = %v, want the measured baseline (100)", res.Best.DecodeTokPerSec)
	}
}

func TestSweepFailures(t *testing.T) {
	t.Run("fatal measurer error aborts", func(t *testing.T) {
		m := &fakeMeasurer{fatal: errors.New("apparatus down")}
		if _, err := Sweep(context.Background(), m, baselineConfig(), testSpace(), 0); err == nil {
			t.Error("expected error")
		}
	})

	t.Run("baseline that cannot run aborts", func(t *testing.T) {
		m := &fakeMeasurer{}
		bad := baselineConfig()
		bad.NumCtx = 999
		if _, err := Sweep(context.Background(), m, bad, testSpace(), 0); err == nil {
			t.Error("expected error when the baseline does not run")
		}
	})

	t.Run("failing candidate is skipped, not fatal", func(t *testing.T) {
		m := &ctxFailMeasurer{}
		res, err := Sweep(context.Background(), m, baselineConfig(), testSpace(), 0)
		if err != nil {
			t.Fatalf("Sweep: %v", err)
		}
		found := false
		for _, tr := range res.Trials {
			if tr.Err != "" {
				found = true
			}
		}
		if !found {
			t.Error("expected at least one failed trial in the record")
		}
		if !res.Best.OK() {
			t.Error("best should be a working configuration")
		}
	})

	t.Run("nil measurer rejected", func(t *testing.T) {
		if _, err := Sweep(context.Background(), nil, baselineConfig(), testSpace(), 0); err == nil {
			t.Error("expected error for nil measurer")
		}
	})
}

// ctxFailMeasurer fails (per-config) whenever NumBatch is 2048.
type ctxFailMeasurer struct{}

func (m *ctxFailMeasurer) Measure(_ context.Context, cfg Config) (Measurement, error) {
	if cfg.NumBatch == 2048 {
		return Measurement{Config: cfg, Err: "simulated OOM"}, nil
	}
	return Measurement{Config: cfg, DecodeTokPerSec: 100, PrefillTokPerSec: 900}, nil
}

func TestDefaultKnobSpace(t *testing.T) {
	space := DefaultKnobSpace(32, 16)
	if len(space.GPULayers) != 3 || space.GPULayers[0] != 32 {
		t.Errorf("GPULayers = %v, want [32 24 16]", space.GPULayers)
	}
	if len(space.Threads) != 2 || space.Threads[1] != 8 {
		t.Errorf("Threads = %v, want [0 8]", space.Threads)
	}
	space = DefaultKnobSpace(1, 2)
	if len(space.GPULayers) != 1 || len(space.Threads) != 1 {
		t.Errorf("small model/machine space = %+v, want singletons", space)
	}
}
