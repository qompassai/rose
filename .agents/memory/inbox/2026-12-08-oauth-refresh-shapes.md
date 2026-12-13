---
origin_lane: qompassai
content_label: sfw
---

# Design note — OAuth refresh-mechanism shapes for rose's provider layer — 2026-12-08

Status: **note only, no code.** Filed under decision-walk item #18
(proposal P4 of `opencode-plugin-intake-20261207/PROPOSALS.md`, census
§5, the claude-auth mechanism census). This note pre-decides nothing:
any actual OAuth brokering in rose would be a separate Owner decision,
argued on its own merits.

## Standing fact

rose does **not** broker OAuth today and has no account surface to
hang it on: auth is API keys / the registry key, and the ollama-realm
account surface (signin/connect, `/api/me`, session tokens) was
removed at R2 (commit d734d26a, 2026-12-07). Nothing below changes
that; the shapes are recorded so a future design starts from the
census instead of re-deriving it.

## Required shapes, IF rose ever brokers OAuth

1. **Transient/terminal refresh classification.** Every refresh
   outcome is classified before it is acted on: `ok`; `transient`
   (HTTP 429/5xx, network failure — back off and retry, the token is
   not condemned); `terminal` (`invalid_grant` and equivalents — the
   refresh token is dead, stop retrying and surface it). Never treat
   a transient failure as token death, and never retry a terminal one.
2. **Single-flight refresh-token spend across processes.** Refresh
   tokens are single-use in effect: a cross-process lock ensures two
   rose processes cannot spend the same refresh token concurrently.
   Refresh proactively ahead of expiry (the census shape used a 60 s
   threshold) and reactively on a 401, then sync the rotated
   credential back to the shared auth store so other processes see
   the new token, not the spent one.
3. **Per-credential account resolution.** Callers resolve the account
   a given credential belongs to; there is no process-wide "active
   account" that a credential silently inherits. Account identity
   travels with the credential, not with ambient process state.

Explicitly not recorded as shapes: account rotation / quota
spreading and request identity injection were refused on the merits
in the intake matrix (MATRIX #12, #15) and are not revived by this
note.

## One line for phlow-llm

A thinking-signature cache/store is the shape to copy if cross-model
thinking-signature continuity ever becomes a live problem in
phlow-llm (census §3/§5 pattern; no action implied today).
