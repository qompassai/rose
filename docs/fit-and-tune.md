# Fit and tune: pricing a model before it loads, tuning it on the machine it runs on

Rose has two operator tools for the question "will this model run well
here?" — asked *before* resources are committed, and answered from
measurements rather than habit.

## `rose fit` — the pre-flight estimator

```
rose fit MODEL [--workload chat|coder|batch] [--ctx N] [--gpu I] [--all] [--json]
```

`MODEL` is a model name in the local store, a path to a `.gguf` file,
or a path to a safetensors (Hugging Face layout) directory. Fit works
without a running server.

For every combination of context size (a bounded ladder, plus the
model's trained maximum), KV cache type (f16, q8_0, q4_0), and
placement (full GPU offload, the largest partial offload whose weights
fit, CPU only), fit predicts VRAM and RAM and checks both against
**live** free memory on the target GPU and the host. Variants are
ranked per workload:

- **chat** prefers GPU residency, then KV precision, then context to 32k;
- **coder** prefers context (up to the model's maximum), then residency;
- **batch** prefers residency, then VRAM headroom, then context.

### Where the numbers come from

Weights and KV figures are **exact arithmetic over the artefact's own
metadata**: per-tensor byte counts from the GGUF tensor table (or the
safetensors headers' `data_offsets`), split by block layer, and KV
bytes from the declared layer count, per-layer KV head counts, and
head dimensions. There are no per-model lookup tables. An artefact
whose metadata cannot support an estimate — a missing head count, a
config without a layer count — is an error, never a guessed number.

Two honest qualifications, printed with the output:

- The **compute buffer is an allowance, not a measurement**: a fixed
  graph allowance plus a per-batch-token activation allowance scaled
  by hidden size, calibrated against the compute buffers llama-server
  reports in its load log. It is deliberately conservative.
- A model that is not in the local store cannot be priced: fit reads
  the artefact itself, and an unpulled model has no local artefact.
  (Provenance and safety are the intake gates' job; fit is the
  resource question, asked of the artefact you actually have.)

Placement rules follow the runner: embeddings stay CPU-resident under
partial offload and join the GPU only at full offload; the output head
follows the GPU when any layer is offloaded; a layer's KV cache lives
on the same side as the layer. Sliding-window attention is priced at
the window only when the artefact declares the per-layer pattern;
otherwise KV is priced at full context and the output says so.

### Estimator accuracy, measured (2026-12-14, RTX A6000)

Predicted totals against the runner's own measured device totals
(`MemorySize()` over real loads driven by `rose tune`'s measurer;
context 32768, f16 KV, batch 512, full offload):

| model | predicted | measured | error |
|---|---|---|---|
| qwen2.5-coder:7b (qwen2, Q4_K_M) | 6,705,065,984 B | 6,255,678,586 B | +7.2% |
| srguard-auditor-qwen3-8b (qwen3, Q8_0) | 13,686,394,880 B | 12,744,644,362 B | +7.4% |
| hf-qwen3-coder-30b (qwen3moe, Q4_K_M) | 21,914,548,224 B | 21,430,303,457 B | +2.3% |

Every error is an over-prediction — the safe side for a fit gate.
The residual is llama.cpp's internal accounting (its reported
model/context figures sit below the exact tensor/KV sums), not
arithmetic error; the estimator deliberately keeps the margin
rather than fitting to the runner's accounting quirks.

## `rose tune` — empirical, fingerprint-bound tuning

```
rose tune MODEL [--name NAME] [--workload W] [--ctx N] [--budget 12m] [--gpu I]
rose tune list
rose tune show NAME
rose tune revalidate NAME [--budget 3m]
```

`tune` serves the model with rose's own runner on the target GPU and
measures a fixed probe set — the same three prompts, greedy decoding,
a fixed seed, a fixed generation length — while sweeping the knobs
rose actually exposes: GPU layer count, batch size, KV cache type,
flash attention, and thread count. The sweep is coordinate descent
from the current configuration (rose's defaults merged with the
model's stored parameters and the runner environment — the hand-set
baseline an operator runs today). The baseline is measured first, and
the result reports the delta honestly: when nothing beats the
baseline, the profile records the measured baseline and says the sweep
found nothing better.

The winner is saved as a **named profile** in `~/.rose/tunings/`
(`ROSE_TUNING_DIR` overrides), stamped with:

- a **hardware fingerprint**: each GPU's name, VRAM, and driver
  version, plus CPU count and total RAM;
- a **build fingerprint**: the rose version and source revision;
- the measured decode/prefill rates and VRAM of both the winner and
  the baseline, so the profile's value stays auditable.

`rose tune show` (and any future consumer loading a profile through
the store) **refuses a profile whose fingerprints no longer match**
this machine or this build, and names every differing field. A stale
profile is never silently applied. `rose tune revalidate` re-measures
the profile's configuration against the baseline in a bounded sweep
(the ~2-minute class) and refreshes the fingerprints only if the
profile's configuration still measures best.

One limitation, stated plainly: the build fingerprint identifies the
rose binary. Swapping the bundled llama-server payload without
rebuilding rose is not detected by the fingerprint; revalidate after a
payload swap.
