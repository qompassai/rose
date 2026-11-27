# rose record-and-replay corpus — release gate

`replay.py` + `cases.jsonl`: a designed record-and-replay corpus for rose
requests, built per the Anthropic migration study's adopt list (estate study
`~/workspace/anthropic-rust-migration-study-20261127/STUDY.md` §2.1–2.3) and
the Rose-in-Rust plan §5(d) (`~/workspace/rose-rust-rewrite-plan-20261127/PLAN.md`).

## How the gate runs

1. **Record** against the current release (the oracle), once:
   `python3 replay.py record --base http://127.0.0.1:<port> --out corpus-recorded.jsonl`
2. **Replay** against any candidate build:
   `python3 replay.py replay --base http://127.0.0.1:<port> --recorded corpus-recorded.jsonl`
3. Exit code is non-zero iff a **deterministic surface** diverges: HTTP
   status, model, message role, done_reason, tool_calls, prompt_eval_count,
   eval_count — compared byte-exact, checkpoint by checkpoint, in that
   order. The first diverging checkpoint localises the divergence; diffs are
   grouped by fingerprint `(first checkpoint, diff-size class)`.
   Tool-call **ids are excluded** from the comparison: they are random per
   call by runner-protocol design (proven by the 2026-11-27 identity run,
   where three tool-call cases diverged on id only, with identical
   name/arguments) — a volatile surface, like durations.
4. Generated **content** is a GPU surface. Cases run at temperature 0 with a
   fixed seed; on the same build + GPU the identity replay is expected to
   match, and the identity run's content-divergence count *is* the measured
   noise floor. Content divergences are reported with fingerprints and do
   not fail the gate unless `--strict-content` is passed. Timing fields are
   never compared.
5. **eval_count noise floor (measured, identity run 2026-11-27):** on a
   partially CPU-offloaded model (phi-4 on an 8 GB GPU), eval_count
   wobbled by exactly 1 token across runs of the same build while
   prompt_eval_count and tool_calls stayed byte-identical and content
   moved by at most that one token at the generation tail — backend
   sampling numerics, not a host difference. An eval_count delta of ≤1
   with identical tool_calls and content within one token (prefix
   relation or ≤8 chars) is reported as a counted NOISE-FLOOR event,
   not a divergence; any larger delta, or a delta with materially
   differing content, fails. prompt_eval_count has no tolerance: it was
   exact on every run.

## Corpus

28 cases, estate 50/50 split: 14 validation (plain/multi-turn/system chat,
generate, tool calls on two models, tool-result turn, code completion,
suffix completion, JSON format, long-prompt summary, show, embed, stop
sequences) and 14 adversarial (unknown model ×2, empty messages, empty
prompt, fenced-tool-call bait — the D-1127 shape, JSON-escape-heavy text —
the Anthropic study's named production-only divergence, pair-truncation
history under a small context, tiny-context overflow, negative
num_predict, extreme temperature, seed variation, injection-shaped
prompt, tool demand with no tools defined, huge num_predict).

Raw material: gauntlet/phlow traffic shapes (tool-call chats, long
document prompts, multi-turn histories) and rose's own
`ROSE_DEBUG_LOG_REQUESTS` request logger (`server/inference_request_log.go`),
which writes real request bodies + replay curl commands to a temp dir when
enabled — the capture path for growing this corpus from live seat traffic.

Known v1 limits: the embed case compares status/model only (embeddings are
not yet a checkpoint); streaming responses are exercised by the profiling
harness, not this corpus (record/replay uses stream=false for capture
determinism).

## Identity-run requirement

Before this gate means anything, replay against the *same* build that
recorded must pass all deterministic surfaces. The first identity run
(2026-11-27, build efef7bb0, RTX 4070) is recorded in
`~/workspace/rose-measurement-20261127/RECORD.md`.
