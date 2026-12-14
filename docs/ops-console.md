# Ops console and API keys

Rose's HTTP API is unauthenticated by default, exactly as upstream's
is. The ops console is the operator surface for the served APIs:
API-key management, per-model request queues, a filterable request
log with per-request accounting, and per-client connection recipes.
It lives at `/ops` on the serving address, with a JSON API under
`/ops/api/` that the `rose ops` CLI consumes.

```sh
rose ops key issue --label "my laptop"          # shown once; save it
rose ops key issue --label "operator" --admin   # also opens the console remotely
rose ops key list
rose ops key revoke key_0123abcd
rose ops status
rose ops requests --model some-model --status 200
rose ops recipe
```

## API keys

A key is `rose_` followed by random bytes, shown **once** at issue —
in the CLI output or the issue response, nowhere else. The server
stores only the key's SHA-256 digest in `~/.rose/ops_keys.json`
(0600; override the path with `ROSE_OPS_KEYS_FILE`), so reading the
store file does not yield a usable credential, and key material is
never logged.

<details>
<summary>Behavior contract</summary>

- **No key record and `ROSE_API_TOKEN` unset (the default):** no
  behavior change at all. The API is unauthenticated, a supplied
  credential is ignored, and the request log attributes requests to
  the label `none`. The console and the startup log carry the warning
  for this state: *any device that can reach this server can use your
  models.*
- **First key issued:** authentication turns on for the `/api/` and
  `/v1/` trees (the same scope as `ROSE_API_TOKEN`; see
  `docs/api-token.md`). Every request in scope, loopback included,
  must carry a valid credential: `Authorization: Bearer <key>` or
  `X-Api-Key: <key>`. `ROSE_API_TOKEN`, when set, remains accepted
  alongside the keys and is attributed as `env-token`.
- **Revoked key:** refused from the next request on. The server
  re-reads the store file whenever it changes, so revoking with the
  CLI takes effect on a running server without a restart. Revoking
  the last active key does **not** turn authentication back off: the
  API stays closed while any key record exists. To return to the
  unauthenticated default, delete the store file.
- **Failure:** missing or wrong credentials get `401` with the fixed
  body `{"error":"unauthorized"}`. Comparisons are constant-time over
  SHA-256 digests, as with the API token.
- **Broken store:** if the store file exists but cannot be parsed,
  API requests fail closed with `500 {"error":"api key store
  unavailable"}` — a corrupt store never silently drops
  authentication.
- **Bounds:** at most 256 active keys and 1024 stored records;
  labels are at most 128 bytes and may not contain control
  characters.

</details>

## Console access

`/ops` and `/ops/api/` accept two kinds of caller:

- **Loopback peers.** The check uses the transport peer address only;
  `X-Forwarded-For` and friends are never trusted, so a proxy cannot
  mint loopback requests.
- **Admin keys.** A key issued with `--admin` (or `"admin": true`)
  authenticates console requests from any peer, as a Bearer or
  X-Api-Key credential. Non-admin keys do not open the console.

Everything else gets `401 {"error":"ops console requires a loopback
connection or an admin api key"}`.

When the server is bound beyond localhost, the console page, the
status JSON, and the startup log all carry the exposure warning, and
a second one when no admin key exists yet: the console can then only
be reached from the machine itself.

## Request log and accounting

Requests to `/api/generate`, `/api/chat`, `/v1/chat/completions`,
`/v1/completions`, `/v1/responses`, and `/v1/messages` are recorded
in memory (1024 entries, newest served first; a restart clears the
log), including requests the credential check refuses. Each record
carries the model, the credential's label, the HTTP status, token
counts, time to first token, and latency.

A metric the runner did not report is recorded as `null` and shown as
**unavailable** — never estimated and never zero-filled. Every metric
is served with a one-line caption stating what it does not say (for
example, latency includes this server's queue wait and excludes
network time to the client); the page, the JSON, and the CLI all show
the same captions.

Filters (`model`, `key`, `status`, `since`, `until`, `limit`) are
exact equality on typed values. There is no query language: a filter
value such as `' OR '1'='1` is a literal model name that matches
nothing. Malformed typed values (a non-numeric `status`, a
non-RFC-3339 `since`) are refused with `400`.

## Queues

Per-model queue depth and oldest wait come from the scheduler's own
accounting of its pending queue: a request counts from the moment it
enters the queue until the scheduler takes it. Requests that find
their runner already loaded never queue and are not counted.

## Recipes

`/ops/api/recipes` and `rose ops recipe` print, per active key, the
base URL and the exact credential shapes per client family
(`OPENAI_BASE_URL`/`OPENAI_API_KEY`, `ANTHROPIC_BASE_URL`/
`ANTHROPIC_API_KEY`/`ANTHROPIC_AUTH_TOKEN`, and a `curl` check). The
key value appears as the placeholder `<key>`: it was shown once at
issue and cannot be recovered from the server.
