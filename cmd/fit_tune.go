package cmd

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"runtime"
	"strings"
	"time"

	"github.com/spf13/cobra"

	"github.com/qompassai/rose/api"
	"github.com/qompassai/rose/discover"
	"github.com/qompassai/rose/envconfig"
	"github.com/qompassai/rose/fittune"
	"github.com/qompassai/rose/format"
	"github.com/qompassai/rose/fs/gguf"
	"github.com/qompassai/rose/llm"
	"github.com/qompassai/rose/manifest"
	"github.com/qompassai/rose/ml"
	"github.com/qompassai/rose/types/model"
)

// This file is the operator surface for the fittune package:
// `rose fit` prices a model against live memory before any load, and
// `rose tune` measures serving configurations on this machine and
// persists the winner as a fingerprint-bound profile. Both work
// without a running server.

// resolvedModel is a model argument resolved to on-disk artefacts.
type resolvedModel struct {
	DisplayName    string
	Digest         string
	ModelPath      string // GGUF main shard; empty for safetensors dirs
	ShardPaths     []string
	AdapterPaths   []string
	ProjectorPaths []string
	Params         map[string]any // Modelfile parameters, may be nil

	GGUF        *gguf.Model // nil for safetensors models
	Facts       fittune.ModelFacts
	FactsNotes  []string
	Safetensors bool
}

// resolveModelArg resolves a CLI argument: an existing file or
// directory is priced directly; anything else is a model name in the
// local store. Fit prices artefacts that are present -- a model that
// has not been pulled has no local metadata to price, and the error
// says exactly that.
func resolveModelArg(arg string) (*resolvedModel, error) {
	if st, err := os.Stat(arg); err == nil {
		switch {
		case st.IsDir():
			facts, notes, err := fittune.FactsFromSafetensorsDir(arg)
			if err != nil {
				return nil, err
			}
			return &resolvedModel{DisplayName: arg, Facts: facts, FactsNotes: notes, Safetensors: true}, nil
		case strings.HasSuffix(strings.ToLower(arg), ".gguf"):
			f, err := llm.LoadModel(arg, 1024)
			if err != nil {
				return nil, fmt.Errorf("read GGUF metadata: %w", err)
			}
			facts, notes, err := fittune.FactsFromGGUF(f, arg)
			if err != nil {
				return nil, err
			}
			return &resolvedModel{DisplayName: arg, ModelPath: arg, GGUF: f, Facts: facts, FactsNotes: notes}, nil
		default:
			return nil, fmt.Errorf("%s: not a .gguf file or a safetensors directory", arg)
		}
	}

	name := model.ParseName(arg)
	m, err := manifest.ParseNamedManifest(name)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, fmt.Errorf("model %q is not in the local store, so there is no artefact metadata to price; pull it first with `rose pull %s`", arg, arg)
		}
		return nil, fmt.Errorf("read manifest for %q: %w", arg, err)
	}

	rm := &resolvedModel{DisplayName: name.DisplayShortest(), Digest: m.Digest()}
	for _, layer := range m.Layers {
		blobPath, err := manifest.BlobsPath(layer.Digest)
		if err != nil {
			return nil, fmt.Errorf("locate blob for %q: %w", arg, err)
		}
		switch layer.MediaType {
		case manifest.MediaTypeImageModel, manifest.MediaTypeImageDraft:
			if rm.ModelPath == "" {
				rm.ModelPath = blobPath
			} else {
				rm.ShardPaths = append(rm.ShardPaths, blobPath)
			}
		case "application/vnd.ollama.image.adapter":
			rm.AdapterPaths = append(rm.AdapterPaths, blobPath)
		case "application/vnd.ollama.image.projector":
			rm.ProjectorPaths = append(rm.ProjectorPaths, blobPath)
		case manifest.MediaTypeImageParams:
			data, err := os.ReadFile(blobPath)
			if err != nil {
				return nil, fmt.Errorf("read parameters for %q: %w", arg, err)
			}
			var params map[string]any
			if err := json.Unmarshal(data, &params); err != nil {
				return nil, fmt.Errorf("parse parameters for %q: %w", arg, err)
			}
			rm.Params = params
		}
	}
	if rm.ModelPath == "" {
		return nil, fmt.Errorf("model %q has no GGUF weights layer in its manifest", arg)
	}
	f, err := llm.LoadModel(rm.ModelPath, 1024, rm.ShardPaths...)
	if err != nil {
		return nil, fmt.Errorf("read GGUF metadata for %q: %w", arg, err)
	}
	rm.GGUF = f
	facts, notes, err := fittune.FactsFromGGUF(f, name.DisplayShortest())
	if err != nil {
		return nil, err
	}
	rm.Facts = facts
	rm.FactsNotes = notes
	return rm, nil
}

// pickGPU selects the target GPU: an explicit index into the
// discovered list, or by default the discrete GPU with the most
// memory (the card a server would be placed on).
func pickGPU(gpus []ml.DeviceInfo, index int) (ml.DeviceInfo, error) {
	if len(gpus) == 0 {
		return ml.DeviceInfo{}, errors.New("no GPUs discovered on this machine")
	}
	if index >= 0 {
		if index >= len(gpus) {
			return ml.DeviceInfo{}, fmt.Errorf("gpu index %d out of range: %d GPUs discovered", index, len(gpus))
		}
		return gpus[index], nil
	}
	best := 0
	for i, g := range gpus {
		if g.Integrated && !gpus[best].Integrated {
			continue
		}
		if gpus[best].Integrated && !g.Integrated || g.TotalMemory > gpus[best].TotalMemory {
			best = i
		}
	}
	return gpus[best], nil
}

// liveFreeMemory snapshots live free memory for the target GPU.
func liveFreeMemory(ctx context.Context, gpuIndex int) (fittune.FreeMemory, ml.DeviceInfo, []ml.DeviceInfo, ml.SystemInfo, error) {
	gpus := discover.GPUDevices(ctx, nil)
	sys := discover.GetSystemInfo()
	gpu, err := pickGPU(gpus, gpuIndex)
	if err != nil {
		return fittune.FreeMemory{}, ml.DeviceInfo{}, nil, ml.SystemInfo{}, err
	}
	free := fittune.FreeMemory{
		GPUName:  gpu.Name,
		GPUTotal: gpu.TotalMemory,
		GPUFree:  gpu.FreeMemory,
		RAMTotal: sys.TotalMemory,
		RAMFree:  sys.FreeMemory,
	}
	return free, gpu, gpus, sys, nil
}

func printFacts(rm *resolvedModel) {
	f := rm.Facts
	arch := f.Architecture
	if arch == "" {
		arch = "(undeclared)"
	}
	fmt.Printf("Model: %s (%s, %s, %s)\n", rm.DisplayName, f.Format, arch, f.QuantLabel)
	fmt.Printf("  layers %d · hidden %d · head dim %d/%d · trained ctx %d · weights %s (files %s)\n",
		f.Layers, f.Embedding, f.HeadDimK, f.HeadDimV, f.MaxContext,
		format.HumanBytes2(f.WeightsTotal), format.HumanBytes2(f.FileBytes))
	for _, n := range rm.FactsNotes {
		fmt.Printf("  note: %s\n", n)
	}
}

// --- rose fit ---

type fitOptions struct {
	workload string
	gpuIndex int
	ctx      int
	jsonOut  bool
	showAll  bool
}

func FitHandler(cmd *cobra.Command, args []string) error {
	opts := fitOptions{gpuIndex: -1}
	opts.workload, _ = cmd.Flags().GetString("workload")
	if v, _ := cmd.Flags().GetInt("gpu"); cmd.Flags().Changed("gpu") {
		opts.gpuIndex = v
	}
	opts.ctx, _ = cmd.Flags().GetInt("ctx")
	opts.jsonOut, _ = cmd.Flags().GetBool("json")
	opts.showAll, _ = cmd.Flags().GetBool("all")

	workload, err := fittune.ParseWorkload(opts.workload)
	if err != nil {
		return err
	}
	rm, err := resolveModelArg(args[0])
	if err != nil {
		return err
	}
	free, _, _, _, err := liveFreeMemory(cmd.Context(), opts.gpuIndex)
	if err != nil {
		return err
	}
	variants, err := fittune.EnumerateVariants(rm.Facts, free)
	if err != nil {
		return err
	}
	if opts.ctx > 0 {
		filtered := variants[:0]
		for _, v := range variants {
			if v.Request.Context == opts.ctx {
				filtered = append(filtered, v)
			}
		}
		if len(filtered) == 0 {
			return fmt.Errorf("context %d is not priceable for this model (trained max %d)", opts.ctx, rm.Facts.MaxContext)
		}
		variants = filtered
	}
	fittune.RankVariants(variants, rm.Facts, workload)

	if opts.jsonOut {
		out := map[string]any{
			"model":    rm.DisplayName,
			"facts":    rm.Facts,
			"target":   free,
			"workload": workload,
			"variants": variants,
		}
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(out)
	}

	printFacts(rm)
	fmt.Printf("Target: %s — VRAM free %s of %s · RAM free %s of %s\n",
		free.GPUName, format.HumanBytes2(free.GPUFree), format.HumanBytes2(free.GPUTotal),
		format.HumanBytes2(free.RAMFree), format.HumanBytes2(free.RAMTotal))
	fmt.Printf("Ranked variants for workload %q (weights and KV are exact from the artefact's metadata; the compute figure is an allowance, not a measurement):\n", workload)
	fmt.Printf("  %-4s %-8s %-5s %-11s %-10s %-10s %s\n", "rank", "ctx", "kv", "gpu layers", "vram", "ram", "verdict")

	limit := 10
	if opts.showAll {
		limit = len(variants)
	}
	shown := 0
	for _, v := range variants {
		if shown >= limit {
			break
		}
		shown++
		rank := "-"
		verdict := "does not fit"
		if v.Fits() {
			rank = fmt.Sprintf("%d", v.Rank)
			verdict = fmt.Sprintf("fits, %s VRAM headroom", format.HumanBytes2(v.HeadroomVRAM))
		} else if v.FitsRAM && !v.FitsVRAM {
			verdict = "VRAM short"
		} else if v.FitsVRAM && !v.FitsRAM {
			verdict = "RAM short"
		}
		fmt.Printf("  %-4s %-8d %-5s %-11s %-10s %-10s %s\n",
			rank, v.Request.Context, v.Request.KV,
			fmt.Sprintf("%d/%d", v.Estimate.GPULayers, rm.Facts.Layers),
			format.HumanBytes2(v.Estimate.TotalVRAM), format.HumanBytes2(v.Estimate.TotalRAM), verdict)
	}
	if len(variants) > shown {
		fmt.Printf("  ... %d more variants (pass --all to see every priced combination)\n", len(variants)-shown)
	}
	seenNotes := map[string]bool{}
	for _, v := range variants {
		for _, n := range v.Estimate.Notes {
			if !seenNotes[n] {
				seenNotes[n] = true
				fmt.Printf("  note: %s\n", n)
			}
		}
	}
	return nil
}

// --- rose tune ---

// baselineConfigFor derives the configuration the sweep must beat:
// rose's defaults merged with the model's stored parameters and the
// runner environment -- i.e. what an operator runs today, hand-set.
func baselineConfigFor(rm *resolvedModel) fittune.Config {
	d := api.DefaultOptions()
	cfg := fittune.Config{
		NumCtx:         d.NumCtx,
		NumBatch:       d.NumBatch,
		NumGPU:         rm.Facts.Layers, // DefaultOptions' -1 resolves to full offload when it fits
		NumThread:      d.NumThread,
		FlashAttention: "auto",
		KVCacheType:    string(fittune.KVF16),
	}
	if v := envconfig.KvCacheType(); v != "" {
		cfg.KVCacheType = v
	}
	if envconfig.FlashAttention(false) {
		cfg.FlashAttention = "on"
	}
	if rm.Params != nil {
		if v, ok := rm.Params["num_ctx"].(float64); ok && v > 0 {
			cfg.NumCtx = int(v)
		}
		if v, ok := rm.Params["num_batch"].(float64); ok && v > 0 {
			cfg.NumBatch = int(v)
		}
		if v, ok := rm.Params["num_gpu"].(float64); ok && v >= 0 {
			cfg.NumGPU = int(v)
		}
		if v, ok := rm.Params["num_thread"].(float64); ok && v >= 0 {
			cfg.NumThread = int(v)
		}
	}
	return cfg
}

// resolveBaseline finishes the baseline the way the server does:
// an unset context resolves through the VRAM-tier default for the
// target GPU, capped at the model's trained context.
func resolveBaseline(rm *resolvedModel, gpu ml.DeviceInfo) fittune.Config {
	cfg := baselineConfigFor(rm)
	if cfg.NumCtx <= 0 {
		cfg.NumCtx = fittune.DefaultContextForVRAM(gpu.TotalMemory)
	}
	if cfg.NumCtx > rm.Facts.MaxContext {
		cfg.NumCtx = rm.Facts.MaxContext
	}
	return cfg
}

// runnerMeasurer measures configurations by actually serving the
// model with rose's own runner and running the fixed probe set.
type runnerMeasurer struct {
	sysInfo     ml.SystemInfo
	gpu         ml.DeviceInfo
	rm          *resolvedModel
	probes      int
	loadTimeout time.Duration
}

func setRunnerEnv(cfg fittune.Config) (restore func()) {
	prevFlash, hadFlash := os.LookupEnv("ROSE_FLASH_ATTENTION")
	prevKV, hadKV := os.LookupEnv("ROSE_KV_CACHE_TYPE")
	switch cfg.FlashAttention {
	case "on":
		os.Setenv("ROSE_FLASH_ATTENTION", "true")
	case "off":
		os.Setenv("ROSE_FLASH_ATTENTION", "false")
	default: // auto: the runner's own default path
		os.Unsetenv("ROSE_FLASH_ATTENTION")
	}
	os.Setenv("ROSE_KV_CACHE_TYPE", cfg.KVCacheType)
	return func() {
		if hadFlash {
			os.Setenv("ROSE_FLASH_ATTENTION", prevFlash)
		} else {
			os.Unsetenv("ROSE_FLASH_ATTENTION")
		}
		if hadKV {
			os.Setenv("ROSE_KV_CACHE_TYPE", prevKV)
		} else {
			os.Unsetenv("ROSE_KV_CACHE_TYPE")
		}
	}
}

func (m *runnerMeasurer) Measure(ctx context.Context, cfg fittune.Config) (fittune.Measurement, error) {
	restore := setRunnerEnv(cfg)
	defer restore()

	opts := api.DefaultOptions()
	opts.NumCtx = cfg.NumCtx
	opts.NumBatch = cfg.NumBatch
	opts.NumGPU = cfg.NumGPU
	opts.NumThread = cfg.NumThread
	opts.Temperature = float32(fittune.ProbeTemperature)
	opts.Seed = fittune.ProbeSeed
	opts.NumPredict = fittune.ProbeNumPredict

	gpus := []ml.DeviceInfo{m.gpu}
	loadCtx, cancel := context.WithTimeout(ctx, m.loadTimeout)
	defer cancel()

	start := time.Now()
	srv, err := llm.NewLlamaServer(m.sysInfo, gpus, m.rm.ModelPath, m.rm.GGUF, m.rm.AdapterPaths, m.rm.ProjectorPaths, opts, 1, llm.LlamaServerConfig{})
	if err != nil {
		return fittune.Measurement{Err: fmt.Sprintf("create runner: %v", err)}, nil
	}
	defer srv.Close()

	if _, err := srv.Load(loadCtx, m.sysInfo, gpus, false); err != nil {
		return fittune.Measurement{Err: fmt.Sprintf("load: %v", err)}, nil
	}
	if err := srv.WaitUntilRunning(loadCtx); err != nil {
		return fittune.Measurement{Err: fmt.Sprintf("wait for runner: %v", err)}, nil
	}
	loadDuration := time.Since(start)

	runProbe := func(prompt string, numPredict int) (llm.CompletionResponse, error) {
		probeOpts := opts
		probeOpts.NumPredict = numPredict
		var final llm.CompletionResponse
		err := srv.Completion(ctx, llm.CompletionRequest{Prompt: prompt, Options: &probeOpts}, func(r llm.CompletionResponse) {
			if r.Done {
				final = r
			}
		})
		return final, err
	}

	if _, err := runProbe(fittune.ProbePrompts[0], fittune.ProbeWarmupPredict); err != nil {
		return fittune.Measurement{Err: fmt.Sprintf("warmup probe: %v", err)}, nil
	}

	var evalCount, promptCount int
	var evalDur, promptDur time.Duration
	for r := 0; r < m.probes; r++ {
		for _, prompt := range fittune.ProbePrompts {
			resp, err := runProbe(prompt, fittune.ProbeNumPredict)
			if err != nil {
				return fittune.Measurement{Err: fmt.Sprintf("probe: %v", err)}, nil
			}
			evalCount += resp.EvalCount
			evalDur += resp.EvalDuration
			promptCount += resp.PromptEvalCount
			promptDur += resp.PromptEvalDuration
		}
	}

	meas := fittune.Measurement{LoadDuration: loadDuration}
	if evalDur > 0 {
		meas.DecodeTokPerSec = float64(evalCount) / evalDur.Seconds()
	}
	if promptDur > 0 {
		meas.PrefillTokPerSec = float64(promptCount) / promptDur.Seconds()
	}
	meas.TotalBytes, meas.VRAMBytes = srv.MemorySize()
	if meas.DecodeTokPerSec == 0 {
		meas.Err = "runner produced no timed generation"
	}
	return meas, nil
}

func tuneStore() (fittune.Store, error) {
	dir, err := fittune.DefaultStoreDir()
	if err != nil {
		return fittune.Store{}, err
	}
	return fittune.Store{Dir: dir}, nil
}

func printTrials(res fittune.SweepResult) {
	fmt.Printf("  %-22s %-8s %-10s %-10s %s\n", "config (gpu/batch/kv/fa/thr)", "decode", "prefill", "vram", "note")
	for _, tr := range res.Trials {
		label := fmt.Sprintf("%d/%d/%s/%s/%d", tr.Config.NumGPU, tr.Config.NumBatch, tr.Config.KVCacheType, tr.Config.FlashAttention, tr.Config.NumThread)
		note := ""
		if tr.Err != "" {
			note = "failed: " + tr.Err
		}
		fmt.Printf("  %-22s %-8.1f %-10.1f %-10s %s\n", label, tr.DecodeTokPerSec, tr.PrefillTokPerSec, format.HumanBytes2(tr.VRAMBytes), note)
	}
}

func TuneRunHandler(cmd *cobra.Command, args []string) error {
	name, _ := cmd.Flags().GetString("name")
	workloadStr, _ := cmd.Flags().GetString("workload")
	ctxOverride, _ := cmd.Flags().GetInt("ctx")
	budget, _ := cmd.Flags().GetDuration("budget")
	gpuIndex := -1
	if v, _ := cmd.Flags().GetInt("gpu"); cmd.Flags().Changed("gpu") {
		gpuIndex = v
	}
	jsonOut, _ := cmd.Flags().GetBool("json")

	workload, err := fittune.ParseWorkload(workloadStr)
	if err != nil {
		return err
	}
	rm, err := resolveModelArg(args[0])
	if err != nil {
		return err
	}
	if rm.Safetensors {
		return fmt.Errorf("tune serves GGUF models through rose's runner; %s is a safetensors directory -- import it first with `rose create`", args[0])
	}
	if name == "" {
		name = strings.ReplaceAll(rm.DisplayName, ":", "-") + "-" + string(workload)
	}
	if err := fittune.ValidateProfileName(name); err != nil {
		return err
	}

	_, gpu, gpus, sys, err := liveFreeMemory(cmd.Context(), gpuIndex)
	if err != nil {
		return err
	}

	baseline := resolveBaseline(rm, gpu)
	if ctxOverride > 0 {
		baseline.NumCtx = ctxOverride
	}

	measurer := &runnerMeasurer{sysInfo: sys, gpu: gpu, rm: rm, probes: 2, loadTimeout: 10 * time.Minute}
	space := fittune.DefaultKnobSpace(rm.Facts.Layers, runtime.NumCPU())

	fmt.Printf("Tuning %s on %s (baseline: gpu %d, batch %d, kv %s, flash %s, threads %d, ctx %d)\n",
		rm.DisplayName, gpu.Name, baseline.NumGPU, baseline.NumBatch, baseline.KVCacheType, baseline.FlashAttention, baseline.NumThread, baseline.NumCtx)
	res, err := fittune.Sweep(cmd.Context(), measurer, baseline, space, budget)
	if err != nil {
		return err
	}
	printTrials(res)
	if res.Exhausted {
		fmt.Println("  note: time budget exhausted; the winner is the best measured so far, not a full sweep")
	}

	profile := fittune.Profile{
		Name:           name,
		Model:          rm.DisplayName,
		ModelDigest:    rm.Digest,
		Workload:       workload,
		CreatedAt:      time.Now().UTC(),
		Hardware:       fittune.CurrentHardware(gpus, sys),
		Build:          fittune.CurrentBuild(),
		Config:         res.Best.Config,
		Result:         fittune.MeasureResult{DecodeTokPerSec: res.Best.DecodeTokPerSec, PrefillTokPerSec: res.Best.PrefillTokPerSec, MeasuredVRAM: res.Best.VRAMBytes, MeasuredTotal: res.Best.TotalBytes, Trials: len(res.Trials)},
		Baseline:       fittune.MeasureResult{DecodeTokPerSec: res.Baseline.DecodeTokPerSec, PrefillTokPerSec: res.Baseline.PrefillTokPerSec, MeasuredVRAM: res.Baseline.VRAMBytes, MeasuredTotal: res.Baseline.TotalBytes, Trials: len(res.Trials)},
		BaselineConfig: baseline,
	}
	store, err := tuneStore()
	if err != nil {
		return err
	}
	if err := store.Save(profile); err != nil {
		return err
	}

	if jsonOut {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(profile)
	}
	if res.Improved {
		fmt.Printf("Saved tuning %q: decode %.1f tok/s vs baseline %.1f tok/s (%+.1f%%), config gpu %d, batch %d, kv %s, flash %s, threads %d\n",
			name, res.Best.DecodeTokPerSec, res.Baseline.DecodeTokPerSec, res.DeltaPct,
			res.Best.Config.NumGPU, res.Best.Config.NumBatch, res.Best.Config.KVCacheType, res.Best.Config.FlashAttention, res.Best.Config.NumThread)
	} else {
		fmt.Printf("Saved tuning %q: the sweep found nothing better than the current configuration (decode %.1f tok/s); the profile records the measured baseline so the result is auditable\n",
			name, res.Baseline.DecodeTokPerSec)
	}
	return nil
}

func TuneListHandler(cmd *cobra.Command, args []string) error {
	store, err := tuneStore()
	if err != nil {
		return err
	}
	names, err := store.List()
	if err != nil {
		return err
	}
	if len(names) == 0 {
		fmt.Println("No tuning profiles stored. Create one with: rose tune MODEL --name NAME")
		return nil
	}
	_, _, gpus, sys, err := liveFreeMemory(cmd.Context(), -1)
	hw := fittune.HardwareFingerprint{}
	b := fittune.BuildFingerprint{}
	if err == nil {
		hw = fittune.CurrentHardware(gpus, sys)
		b = fittune.CurrentBuild()
	}
	for _, n := range names {
		p, err := store.Load(n)
		if err != nil {
			fmt.Printf("%s (unreadable: %v)\n", n, err)
			continue
		}
		state := "fresh"
		if err == nil && len(p.Mismatches(hw, b)) > 0 {
			state = "STALE"
		}
		fmt.Printf("%-32s %-24s %-6s decode %.1f tok/s (tuned %s)\n", p.Name, p.Model, state, p.Result.DecodeTokPerSec, p.CreatedAt.Format("2006-01-02"))
	}
	return nil
}

func TuneShowHandler(cmd *cobra.Command, args []string) error {
	store, err := tuneStore()
	if err != nil {
		return err
	}
	_, _, gpus, sys, err := liveFreeMemory(cmd.Context(), -1)
	if err != nil {
		return err
	}
	// LoadFresh is the staleness gate: a mismatched profile is
	// refused here, with every differing field named.
	p, err := store.LoadFresh(args[0], fittune.CurrentHardware(gpus, sys), fittune.CurrentBuild())
	if err != nil {
		return err
	}
	fmt.Printf("Tuning %q for %s (workload %s, tuned %s)\n", p.Name, p.Model, p.Workload, p.CreatedAt.Format(time.RFC3339))
	fmt.Printf("  config: ctx %d, batch %d, gpu layers %d, threads %d, flash %s, kv %s\n",
		p.Config.NumCtx, p.Config.NumBatch, p.Config.NumGPU, p.Config.NumThread, p.Config.FlashAttention, p.Config.KVCacheType)
	fmt.Printf("  measured: decode %.1f tok/s, prefill %.1f tok/s, vram %s (baseline was %.1f tok/s)\n",
		p.Result.DecodeTokPerSec, p.Result.PrefillTokPerSec, format.HumanBytes2(p.Result.MeasuredVRAM), p.Baseline.DecodeTokPerSec)
	return nil
}

func TuneRevalidateHandler(cmd *cobra.Command, args []string) error {
	budget, _ := cmd.Flags().GetDuration("budget")
	store, err := tuneStore()
	if err != nil {
		return err
	}
	p, err := store.Load(args[0])
	if err != nil {
		return err
	}
	rm, err := resolveModelArg(p.Model)
	if err != nil {
		return fmt.Errorf("revalidate %q: the tuned model is no longer resolvable: %w", args[0], err)
	}
	if rm.Safetensors {
		return fmt.Errorf("revalidate %q: model now resolves to a safetensors directory; tune requires GGUF", args[0])
	}
	_, gpu, gpus, sys, err := liveFreeMemory(cmd.Context(), -1)
	if err != nil {
		return err
	}

	// The revalidation sweep is the full sweep's bounded sibling:
	// one probe per configuration and a knob space restricted to the
	// values the baseline and the profile already use, so it runs in
	// the ~2-minute class. It re-measures rather than trusting the
	// recorded numbers.
	baseline := resolveBaseline(rm, gpu)
	space := fittune.KnobSpace{
		GPULayers: []int{baseline.NumGPU, p.Config.NumGPU},
		Batches:   []int{baseline.NumBatch, p.Config.NumBatch},
		Threads:   []int{baseline.NumThread, p.Config.NumThread},
		KVTypes:   []string{baseline.KVCacheType, p.Config.KVCacheType},
		Flashes:   []string{baseline.FlashAttention, p.Config.FlashAttention},
	}
	measurer := &runnerMeasurer{sysInfo: sys, gpu: gpu, rm: rm, probes: 1, loadTimeout: 10 * time.Minute}
	res, err := fittune.Sweep(cmd.Context(), measurer, baseline, space, budget)
	if err != nil {
		return err
	}
	printTrials(res)
	if res.Best.Config != p.Config {
		return fmt.Errorf("revalidation failed: profile %q no longer measures best on this machine (best now: gpu %d, batch %d, kv %s, flash %s, threads %d at %.1f tok/s vs profile's %.1f tok/s); run a full `rose tune %s`",
			p.Name, res.Best.Config.NumGPU, res.Best.Config.NumBatch, res.Best.Config.KVCacheType, res.Best.Config.FlashAttention, res.Best.Config.NumThread,
			res.Best.DecodeTokPerSec, decodeOf(res, p.Config), p.Model)
	}
	p.Hardware = fittune.CurrentHardware(gpus, sys)
	p.Build = fittune.CurrentBuild()
	p.CreatedAt = time.Now().UTC()
	p.Result = fittune.MeasureResult{DecodeTokPerSec: res.Best.DecodeTokPerSec, PrefillTokPerSec: res.Best.PrefillTokPerSec, MeasuredVRAM: res.Best.VRAMBytes, MeasuredTotal: res.Best.TotalBytes, Trials: len(res.Trials)}
	if err := store.Save(p); err != nil {
		return err
	}
	fmt.Printf("Revalidated tuning %q on %s: decode %.1f tok/s, fingerprints refreshed\n", p.Name, gpu.Name, res.Best.DecodeTokPerSec)
	return nil
}

func decodeOf(res fittune.SweepResult, cfg fittune.Config) float64 {
	for _, tr := range res.Trials {
		if tr.Config == cfg {
			return tr.DecodeTokPerSec
		}
	}
	return 0
}
