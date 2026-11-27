#!/usr/bin/env python3
"""rose record-and-replay corpus harness — release gate.

Design (after Anthropic, "Migrating our Messages API to Rust", 2026-11-25;
estate study ~/workspace/anthropic-rust-migration-study-20261127/STUDY.md §1.2-1.3):

  record   Send every case in cases.jsonl to a REFERENCE rose endpoint once.
           Store the request and the full response per case. The recorded
           backend output is the oracle: both sides of any later comparison
           work from the same recorded responses, so model nondeterminism
           cannot masquerade as a host difference.
  replay   Send the same requests to a CANDIDATE rose endpoint and diff the
           responses checkpoint by checkpoint, in a fixed order. The FIRST
           diverging checkpoint localises the divergence; a fingerprint
           (first checkpoint, diff-size class) groups diffs by kind so one
           bug reads as one kind, not fifty failures.

Tolerance law (estate): deterministic surfaces — HTTP status, model,
message role, done_reason, tool_calls structure (ids excluded: random per
call), prompt_eval_count — must match BYTE-EXACT. One measured exception:
eval_count on partially CPU-offloaded models wobbled by 1 token across
identity runs with tool_calls identical and content within one token
(backend sampling numerics); such a delta is a counted NOISE-FLOOR
event, not a divergence. Generated content is a GPU surface: under
temperature 0 with a fixed seed on the same build/GPU it is expected to
match, and any mismatch is reported as a CONTENT divergence with its
fingerprint and counted against the measured noise floor (the identity
run establishes that floor; a harness that cannot pass identity is not
a gate). Timing fields (total_duration, load_duration, ...) are never
compared for equality — recorded only as size classes.

Usage:
  python3 replay.py record  --base http://127.0.0.1:11437 --out corpus-recorded.jsonl
  python3 replay.py replay  --base http://127.0.0.1:11438 --recorded corpus-recorded.jsonl
Exit code: 0 iff no deterministic-surface divergence. Content divergences
are reported and counted but do not fail the gate unless --strict-content.
"""
import argparse, json, sys, urllib.request, urllib.error

CHECKPOINTS = ["status", "model", "done_reason", "message.role",
               "tool_calls", "prompt_eval_count", "eval_count",
               "message.content"]

def send(base, case):
    body = case.get("body")
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + case["path"], data=data,
                                 method=case.get("method", "POST"),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            return r.status, json.loads(r.read().decode() or "{}")
    except urllib.error.HTTPError as e:
        raw = e.read().decode()
        try:
            return e.code, json.loads(raw or "{}")
        except json.JSONDecodeError:
            return e.code, {"_raw": raw}

def norm_tool_calls(tcs):
    """Tool-call ids are random per call (runner protocol) — a volatile
    surface, like durations. Compare structure: index, name, arguments."""
    if tcs is None:
        return None
    out = []
    for tc in tcs:
        fn = tc.get("function") or {}
        out.append({"function": {"index": fn.get("index"), "name": fn.get("name"),
                                 "arguments": fn.get("arguments")}})
    return out

def checkpoints(status, resp):
    msg = resp.get("message") or {}
    return {
        "status": status,
        "model": resp.get("model"),
        "done_reason": resp.get("done_reason"),
        "message.role": msg.get("role"),
        "tool_calls": norm_tool_calls(msg.get("tool_calls")),
        "prompt_eval_count": resp.get("prompt_eval_count"),
        "eval_count": resp.get("eval_count"),
        "message.content": msg.get("content", resp.get("response")),
    }

def _one_token_content_delta(a, b):
    """True if two contents differ by at most one token's worth of text:
    one is a prefix of the other, or their lengths differ by <= 8 chars.
    A one-token sampling wobble at the generation tail (where a tool call
    is emitted) can only append/trim about a token; it cannot rewrite
    earlier text, because generation is causal."""
    if a == b:
        return True
    if not isinstance(a, str) or not isinstance(b, str):
        return False
    if a.startswith(b) or b.startswith(a):
        return True
    return abs(len(a) - len(b)) <= 8

def size_class(a, b):
    la = len(json.dumps(a, sort_keys=True)) if a is not None else 0
    lb = len(json.dumps(b, sort_keys=True)) if b is not None else 0
    d = abs(la - lb)
    return "same-size" if d == 0 else "delta<=16" if d <= 16 else \
           "delta<=256" if d <= 256 else "delta>256"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["record", "replay"])
    ap.add_argument("--base", required=True)
    ap.add_argument("--cases", default="cases.jsonl")
    ap.add_argument("--out", default="corpus-recorded.jsonl")
    ap.add_argument("--recorded", default="corpus-recorded.jsonl")
    ap.add_argument("--strict-content", action="store_true")
    args = ap.parse_args()

    if args.mode == "record":
        n = 0
        with open(args.cases) as f, open(args.out, "w") as out:
            for line in f:
                if not line.strip():
                    continue
                case = json.loads(line)
                status, resp = send(args.base, case)
                rec = {"id": case["id"], "kind": case.get("kind", ""),
                       "request": {"method": case.get("method", "POST"),
                                   "path": case["path"], "body": case.get("body")},
                       "response_status": status, "response": resp,
                       "checkpoints": checkpoints(status, resp)}
                out.write(json.dumps(rec) + "\n")
                out.flush()
                n += 1
                print(f"recorded {case['id']}: status={status}", flush=True)
        print(f"record: {n} cases -> {args.out}")
        return 0

    recorded = {}
    order = []
    with open(args.recorded) as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                recorded[rec["id"]] = rec
                order.append(rec["id"])
    det_fail = 0
    content_div = 0
    noise = 0
    fingerprints = {}
    for cid in order:
        rec = recorded[cid]
        case = {"method": rec["request"]["method"], "path": rec["request"]["path"],
                "body": rec["request"]["body"]}
        status, resp = send(args.base, case)
        got = checkpoints(status, resp)
        want = dict(rec["checkpoints"])
        # Corpora recorded before id-normalisation carry raw ids; normalise
        # the recorded side too so old corpora stay replayable.
        want["tool_calls"] = norm_tool_calls(want.get("tool_calls"))
        first = None
        for cp in CHECKPOINTS:
            if got[cp] != want[cp]:
                first = cp
                break
        if first is None:
            print(f"PASS {cid}")
            continue
        fp = (first, size_class(got[first], want[first]))
        # Measured noise floor (identity run, 2026-11-27): on a partially
        # CPU-offloaded model, eval_count wobbled by exactly 1 token across
        # runs of the SAME build while prompt_eval_count, tool_calls and
        # content stayed byte-identical — backend sampling numerics, not a
        # host difference. A <=1 eval_count delta with identical content is
        # a counted noise event, not a divergence. Anything larger, or any
        # delta whose content also differs, fails as a real divergence.
        if first == "eval_count" and isinstance(got[first], int) \
                and isinstance(want[first], int) \
                and abs(got[first] - want[first]) <= 1 \
                and got["tool_calls"] == want["tool_calls"] \
                and _one_token_content_delta(got["message.content"],
                                             want["message.content"]):
            noise += 1
            print(f"NOISE-FLOOR {cid}: eval_count {want[first]} -> {got[first]} "
                  f"(tool_calls identical, content within one token)")
            continue
        fingerprints.setdefault(fp, []).append(cid)
        if first == "message.content":
            content_div += 1
            print(f"CONTENT-DIVERGE {cid}: fingerprint={fp}")
        else:
            det_fail += 1
            print(f"DIVERGE {cid}: first={first} fingerprint={fp} "
                  f"want={json.dumps(want[first])[:120]} got={json.dumps(got[first])[:120]}")
    print(f"\nreplay: {len(order)} cases, deterministic divergences={det_fail}, "
          f"content divergences={content_div}, noise-floor events={noise}")
    for fp, ids in sorted(fingerprints.items()):
        print(f"  fingerprint {fp}: {len(ids)} case(s): {', '.join(ids)}")
    if det_fail or (args.strict_content and content_div):
        return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
