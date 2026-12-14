package fittune

import (
	"context"
	"fmt"
	"time"
)

// Measurement is one configuration's measured performance. A
// configuration that failed to load or run carries Err and zero
// rates; it is a trial outcome, not a sweep failure.
type Measurement struct {
	Config           Config
	DecodeTokPerSec  float64
	PrefillTokPerSec float64
	VRAMBytes        uint64
	TotalBytes       uint64
	LoadDuration     time.Duration
	Err              string
}

// OK reports whether the measurement is a real measurement.
func (m Measurement) OK() bool { return m.Err == "" && m.DecodeTokPerSec > 0 }

// Measurer runs one configuration and measures it. A non-nil error
// is fatal to the sweep (the measurement apparatus itself failed);
// per-configuration failures are returned as Measurement.Err.
type Measurer interface {
	Measure(ctx context.Context, cfg Config) (Measurement, error)
}

// MinImprovement is the relative decode-rate gain a challenger must
// beat the incumbent by to be adopted. It exists so timer noise does
// not churn the winner between near-identical configurations.
const MinImprovement = 0.005

// better reports whether challenger a should replace incumbent b:
// primarily decode rate beyond the noise floor; on a near-tie the
// faster prefill wins, which is the chat-latency tiebreak.
func better(a, b Measurement) bool {
	if !a.OK() {
		return false
	}
	if !b.OK() {
		return true
	}
	if a.DecodeTokPerSec > b.DecodeTokPerSec*(1+MinImprovement) {
		return true
	}
	if b.DecodeTokPerSec > a.DecodeTokPerSec*(1+MinImprovement) {
		return false
	}
	return a.PrefillTokPerSec > b.PrefillTokPerSec
}

// KnobSpace is the bounded set of values the sweep may try per knob.
type KnobSpace struct {
	GPULayers []int
	Batches   []int
	Threads   []int
	KVTypes   []string
	Flashes   []string
}

// DefaultKnobSpace derives the sweep's knob values from the model and
// machine. GPU layer options are all layers, three quarters, and
// half -- the placements that change residency class. Thread options
// are the runtime default (0) and half the machine's CPUs, the two
// values that bracket the useful range for CPU-side work.
func DefaultKnobSpace(layers, cpuCount int) KnobSpace {
	space := KnobSpace{
		Batches: []int{512, 1024, 2048},
		Threads: []int{0},
		KVTypes: []string{string(KVF16), string(KVQ8_0)},
		Flashes: []string{"auto", "on"},
	}
	if layers > 0 {
		space.GPULayers = []int{layers}
		for _, n := range []int{layers * 3 / 4, layers / 2} {
			if n > 0 && n < layers {
				space.GPULayers = append(space.GPULayers, n)
			}
		}
	}
	if cpuCount >= 4 {
		space.Threads = append(space.Threads, cpuCount/2)
	}
	return space
}

// SweepResult is the outcome of a sweep: the baseline measurement,
// every trial in order, and the adopted winner.
type SweepResult struct {
	Baseline  Measurement
	Trials    []Measurement
	Best      Measurement
	Improved  bool    // Best beats Baseline beyond the noise floor
	DeltaPct  float64 // decode-rate change of Best vs Baseline, percent
	Exhausted bool    // the budget ran out before the space was covered
}

// Sweep measures the baseline, then runs coordinate descent: for
// each knob in a fixed order it tries the knob's other values with
// all other knobs held at the current best, adopting improvements.
// The descent is deterministic -- same measurer results, same winner.
// The budget, when positive, stops the sweep between trials; the
// best-so-far is returned with Exhausted set, never discarded.
func Sweep(ctx context.Context, m Measurer, baseline Config, space KnobSpace, budget time.Duration) (SweepResult, error) {
	if m == nil {
		return SweepResult{}, fmt.Errorf("sweep requires a measurer")
	}
	deadline := time.Time{}
	if budget > 0 {
		deadline = time.Now().Add(budget)
	}
	overBudget := func() bool {
		return !deadline.IsZero() && time.Now().After(deadline)
	}

	var res SweepResult
	measure := func(cfg Config) (Measurement, error) {
		mm, err := m.Measure(ctx, cfg)
		if err != nil {
			return Measurement{}, err
		}
		mm.Config = cfg
		res.Trials = append(res.Trials, mm)
		return mm, nil
	}

	base, err := measure(baseline)
	if err != nil {
		return SweepResult{}, fmt.Errorf("measure baseline: %w", err)
	}
	if !base.OK() {
		return SweepResult{}, fmt.Errorf("baseline configuration does not run: %s", base.Err)
	}
	res.Baseline = base
	res.Best = base

	// dimensions enumerates (values, apply) per knob in descent order.
	type dimension struct {
		name  string
		apply func(cfg Config, i int) Config
		count int
	}
	dims := []dimension{
		{"gpu layers", func(c Config, i int) Config { c.NumGPU = space.GPULayers[i]; return c }, len(space.GPULayers)},
		{"batch", func(c Config, i int) Config { c.NumBatch = space.Batches[i]; return c }, len(space.Batches)},
		{"kv cache type", func(c Config, i int) Config { c.KVCacheType = space.KVTypes[i]; return c }, len(space.KVTypes)},
		{"flash attention", func(c Config, i int) Config { c.FlashAttention = space.Flashes[i]; return c }, len(space.Flashes)},
		{"threads", func(c Config, i int) Config { c.NumThread = space.Threads[i]; return c }, len(space.Threads)},
	}

	for _, dim := range dims {
		for i := 0; i < dim.count; i++ {
			candidate := dim.apply(res.Best.Config, i)
			if candidate == res.Best.Config {
				continue
			}
			if overBudget() {
				res.Exhausted = true
				res.finish()
				return res, nil
			}
			mm, err := measure(candidate)
			if err != nil {
				return SweepResult{}, fmt.Errorf("measure %s candidate %+v: %w", dim.name, candidate, err)
			}
			if better(mm, res.Best) {
				res.Best = mm
			}
		}
	}
	res.finish()
	return res, nil
}

func (r *SweepResult) finish() {
	if r.Baseline.DecodeTokPerSec > 0 && r.Best.DecodeTokPerSec > 0 {
		r.DeltaPct = (r.Best.DecodeTokPerSec - r.Baseline.DecodeTokPerSec) / r.Baseline.DecodeTokPerSec * 100
	}
	r.Improved = better(r.Best, r.Baseline) && r.Best.Config != r.Baseline.Config
}
