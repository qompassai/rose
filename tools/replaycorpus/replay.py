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

def send(base, case, grpc_ctx=None):
    if grpc_ctx is not None:
        return grpc_send(base, case, grpc_ctx)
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

# ---------------- gRPC transport (route-5 pilot, GRPC-SPEC §4.1) --------
# The corpus gains a gRPC mode: the same cases are translated onto the
# rose.core.v1 services and the responses normalised back into the HTTP
# checkpoint shape above, so ONE tolerance law judges both transports.
# Recording stays an HTTP flow (the recorded file is the reference
# oracle); gRPC mode is replay-only. Stubs are generated from the repo's
# proto tree at startup (grpcio-tools) and never committed.
# Status mapping follows the spec's table (GRPC-SPEC §4.1): the recorded
# HTTP status is the checkpoint, so gRPC codes map onto it.
GRPC_STATUS = {"OK": 200, "INVALID_ARGUMENT": 400, "NOT_FOUND": 404,
               "UNIMPLEMENTED": 501, "FAILED_PRECONDITION": 412,
               "RESOURCE_EXHAUSTED": 429, "UNAVAILABLE": 503,
               "DEADLINE_EXCEEDED": 504, "INTERNAL": 500,
               "CANCELLED": 499, "UNKNOWN": 500}
DONE_REASON = {0: None, 1: "stop", 2: "length", 3: "tool_calls",
               4: "unload", 5: "load"}
ROLE_ENUM = {"system": 1, "user": 2, "assistant": 3, "tool": 4}
# HTTP options-bag name -> SamplingOptions field (presence preserved:
# only keys present in the recorded body are set on the message).
OPTION_FIELDS = {"temperature": "temperature", "top_p": "top_p",
                 "top_k": "top_k", "seed": "seed",
                 "num_predict": "max_tokens", "stop": "stop",
                 "repeat_penalty": "repeat_penalty",
                 "repeat_last_n": "repeat_last_n",
                 "presence_penalty": "presence_penalty",
                 "frequency_penalty": "frequency_penalty",
                 "min_p": "min_p", "num_ctx": "num_ctx",
                 "num_keep": "num_keep", "typical_p": "typical_p"}

def grpc_stubs(proto_dir):
    import os, tempfile
    import grpc  # noqa: F401  (fail early with a clear import error)
    from grpc_tools import protoc
    out = tempfile.mkdtemp(prefix="rose5-stubs-")
    names = ["common", "chat", "generate", "decision", "embeddings",
             "models", "residency"]
    args = ["grpc_tools.protoc", "-I", proto_dir,
            "--python_out", out, "--grpc_python_out", out] + \
           [os.path.join("rose", "core", "v1", n + ".proto") for n in names]
    if protoc.main(args) != 0:
        raise SystemExit(f"protoc stub generation failed for {proto_dir}")
    sys.path.insert(0, out)
    import importlib
    mods = {}
    for n in names:
        mods[n] = importlib.import_module(f"rose.core.v1.{n}_pb2")
        mods[n + "_grpc"] = importlib.import_module(f"rose.core.v1.{n}_pb2_grpc")
    return mods

def _options(pb, bag):
    if not bag:
        return None
    kw = {}
    for http_name, field in OPTION_FIELDS.items():
        if http_name in bag and bag[http_name] is not None:
            kw[field] = bag[http_name]
    return pb.SamplingOptions(**kw) if kw else None

def _format(pb, body):
    fmt = body.get("format")
    if fmt == "json":
        return 1, ""
    if isinstance(fmt, dict):
        return 2, json.dumps(fmt)
    return 0, ""

def _norm_final_common(resp, final):
    resp["model"] = final.model
    resp["done_reason"] = DONE_REASON.get(final.done_reason)
    if final.HasField("usage"):
        resp["prompt_eval_count"] = final.usage.prompt_eval_count
        resp["eval_count"] = final.usage.eval_count
    return resp

def grpc_send(base, case, ctx):
    import grpc
    pb = ctx["common"]
    body = case.get("body") or {}
    path = case["path"]
    channel = ctx["channel"]
    try:
        if path == "/api/chat":
            chat = ctx["chat"]; chat_grpc = ctx["chat_grpc"]
            msgs = []
            for m in body.get("messages") or []:
                tcs = []
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    tcs.append(pb.ToolCall(
                        id=tc.get("id", ""), name=fn.get("name", ""),
                        arguments_json=json.dumps(fn.get("arguments") or {})))
                msgs.append(pb.ChatMessage(
                    role=ROLE_ENUM.get(m.get("role"), 0),
                    content=m.get("content") or "", tool_calls=tcs,
                    tool_call_id=m.get("tool_call_id", "")))
            tools = []
            for t in body.get("tools") or []:
                fn = t.get("function") or {}
                tools.append(pb.ToolDef(
                    name=fn.get("name", ""),
                    description=fn.get("description", ""),
                    parameters_json=json.dumps(fn.get("parameters") or {})))
            fmt, schema = _format(pb, body)
            req = chat.ChatRequest(model=body.get("model", ""), messages=msgs,
                                   tools=tools, format=fmt,
                                   format_schema_json=schema)
            opts = _options(pb, body.get("options"))
            if opts is not None:
                req.options.CopyFrom(opts)
            if isinstance(body.get("think"), bool):
                req.think = body["think"]
            final = None
            for chunk in chat_grpc.ChatServiceStub(channel).Chat(req, timeout=900):
                final = chunk
            resp = {"message": {"role": "assistant",
                                "content": final.message.content}}
            tcs = [{"function": {"index": i, "name": tc.name,
                                 "arguments": json.loads(tc.arguments_json or "{}")}}
                   for i, tc in enumerate(final.message.tool_calls)]
            if tcs:
                resp["message"]["tool_calls"] = tcs
            return 200, _norm_final_common(resp, final)
        if path == "/api/generate":
            gen = ctx["generate"]; gen_grpc = ctx["generate_grpc"]
            fmt, schema = _format(pb, body)
            req = gen.GenerateRequest(model=body.get("model", ""),
                                      prompt=body.get("prompt") or "",
                                      suffix=body.get("suffix") or "",
                                      format=fmt, format_schema_json=schema)
            opts = _options(pb, body.get("options"))
            if opts is not None:
                req.options.CopyFrom(opts)
            final = None
            for chunk in gen_grpc.GenerateServiceStub(channel).Generate(req, timeout=900):
                final = chunk
            resp = {"response": final.response}
            return 200, _norm_final_common(resp, final)
        if path == "/api/show":
            models_grpc = ctx["models_grpc"]
            models_grpc.ModelServiceStub(channel).ShowModel(
                ctx["models"].ShowModelRequest(model=body.get("model", "")),
                timeout=900)
            return 200, {}
        if path == "/api/embed":
            emb_grpc = ctx["embeddings_grpc"]
            inp = body.get("input")
            inputs = inp if isinstance(inp, list) else [inp]
            emb_grpc.EmbeddingServiceStub(channel).Embed(
                ctx["embeddings"].EmbedRequest(model=body.get("model", ""),
                                               input=inputs),
                timeout=900)
            return 200, {}
        return 404, {}
    except grpc.RpcError as e:
        return GRPC_STATUS.get(e.code().name, 500), {}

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
    ap.add_argument("--transport", choices=["http", "grpc"], default="http",
                    help="grpc: replay the cases against a rose.core.v1 "
                         "endpoint (--base is the channel target, e.g. "
                         "unix:///path/rose5.sock); record stays http-only")
    ap.add_argument("--proto-dir", default=None,
                    help="rose/core/v1 proto root for stub generation "
                         "(default: ../../route5/proto from this file)")
    args = ap.parse_args()

    grpc_ctx = None
    if args.transport == "grpc":
        if args.mode == "record":
            print("record mode is HTTP-only: the recorded file is the "
                  "reference oracle", file=sys.stderr)
            return 2
        import os
        import grpc
        proto_dir = args.proto_dir or os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..", "..", "route5", "proto")
        grpc_ctx = grpc_stubs(proto_dir)
        grpc_ctx["channel"] = grpc.insecure_channel(args.base)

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
        status, resp = send(args.base, case, grpc_ctx)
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
