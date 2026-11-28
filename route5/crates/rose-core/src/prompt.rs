//! Prompt machinery: chat-template application and truncation.
//!
//! For GGUF seats the incumbent takes llama-server's native chat
//! path (rose's template/jinja.go: "llama-server renders them on
//! the native chat path"), so the semantics ported here are
//! llama.cpp common's: the model's own jinja template rendered
//! with the common chat context, and rose's pair-aware message
//! truncation (server/routes.go truncateNativeChatMessages, the
//! efef7bb0 fix) whose fit test renders each candidate window and
//! counts its tokens.

use crate::engine::LoadedModel;
use crate::error::{Code, CoreError, Result};
use llama_cpp_2::token::LlamaToken;
use serde_json::{json, Map, Value};

#[derive(Debug, Clone, Default)]
pub struct ToolCallIn {
    pub id: String,
    pub name: String,
    /// Arguments as JSON text (both incumbent dialects carry JSON).
    pub arguments_json: String,
}

#[derive(Debug, Clone, Default)]
pub struct ChatMessageIn {
    pub role: String,
    pub content: String,
    pub tool_calls: Vec<ToolCallIn>,
    pub tool_call_id: String,
}

#[derive(Debug, Clone, Default)]
pub struct ToolDefIn {
    pub name: String,
    pub description: String,
    /// JSON Schema as JSON text.
    pub parameters_json: String,
}

/// The token text of a special token (e.g. "<|endoftext|>"), as
/// templates expect bos_token / eos_token.
fn special_piece(loaded: &LoadedModel, token: LlamaToken) -> String {
    let vocab = loaded.model.vocab();
    String::from_utf8_lossy(&vocab.detokenize(&[token], false, true)).into_owned()
}

/// Build the jinja message values exactly as the incumbent
/// forwards them to llama-server (llm.llamaServerChatMessage):
/// role, content, tool_call_id and name when present, tool_calls
/// in OpenAI shape with arguments as a JSON string.
fn message_value(msg: &ChatMessageIn) -> Value {
    let mut m = Map::new();
    m.insert("role".into(), Value::String(msg.role.clone()));
    if !msg.tool_call_id.is_empty() {
        m.insert(
            "tool_call_id".into(),
            Value::String(msg.tool_call_id.clone()),
        );
    }
    if !msg.tool_calls.is_empty() {
        let calls: Vec<Value> = msg
            .tool_calls
            .iter()
            .enumerate()
            .map(|(i, tc)| {
                json!({
                    "id": tc.id,
                    "index": i,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": tc.arguments_json,
                    }
                })
            })
            .collect();
        m.insert("tool_calls".into(), Value::Array(calls));
    }
    m.insert("content".into(), Value::String(msg.content.clone()));
    Value::Object(m)
}

fn tools_value(tools: &[ToolDefIn]) -> Value {
    let arr: Vec<Value> = tools
        .iter()
        .map(|t| {
            let params: Value = if t.parameters_json.trim().is_empty() {
                json!({"type": "object", "properties": {}})
            } else {
                serde_json::from_str(&t.parameters_json)
                    .map(|v| go_parameters(&v))
                    .unwrap_or(Value::Null)
            };
            // ToolFunction's description is omitempty in Go: an
            // empty description leaves the object entirely.
            let mut function = Map::new();
            function.insert("name".into(), Value::String(t.name.clone()));
            if !t.description.is_empty() {
                function.insert("description".into(), Value::String(t.description.clone()));
            }
            function.insert("parameters".into(), params);
            json!({
                "type": "function",
                "function": Value::Object(function),
            })
        })
        .collect();
    Value::Array(arr)
}

/// A tool's parameters object as the incumbent forwards it. Rose
/// re-marshals tools through its Go api structs before llama-server
/// renders them (llm/llama_server.go: body["tools"] = req.Tools),
/// so the template sees Go's field order, not the request's
/// document order: ToolFunctionParameters (api/types.go) marshals
/// type, $defs, items, required, properties — in that order, with
/// unknown keys dropped and properties always present (a nil
/// properties map marshals as null). The recorded corpus proves
/// the point: every tools case's prompt count is one token off
/// until the parameters object takes this shape.
fn go_parameters(params: &Value) -> Value {
    let Value::Object(obj) = params else {
        return params.clone();
    };
    let mut out = Map::new();
    for key in ["type", "$defs", "items", "required"] {
        if let Some(v) = obj.get(key) {
            out.insert(key.into(), v.clone());
        }
    }
    match obj.get("properties") {
        Some(Value::Object(props)) => {
            let mut mapped = Map::new();
            for (name, prop) in props {
                mapped.insert(name.clone(), go_property(prop));
            }
            out.insert("properties".into(), Value::Object(mapped));
        }
        Some(other) => {
            out.insert("properties".into(), other.clone());
        }
        None => {
            out.insert("properties".into(), Value::Null);
        }
    }
    Value::Object(out)
}

/// One schema property as ToolProperty marshals it (api/types.go):
/// anyOf, type, items, description, enum, properties, required —
/// all omitempty, unknown keys dropped. The type is a
/// PropertyType: a bare string when it names exactly one type,
/// an array otherwise (its MarshalJSON).
fn go_property(prop: &Value) -> Value {
    let Value::Object(obj) = prop else {
        return prop.clone();
    };
    let mut out = Map::new();
    if let Some(v) = obj.get("anyOf") {
        let mapped = match v {
            Value::Array(items) => Value::Array(items.iter().map(go_property).collect()),
            other => other.clone(),
        };
        out.insert("anyOf".into(), mapped);
    }
    if let Some(v) = obj.get("type") {
        out.insert("type".into(), go_property_type(v));
    }
    for key in ["items", "description", "enum"] {
        if let Some(v) = obj.get(key) {
            out.insert(key.into(), v.clone());
        }
    }
    if let Some(v) = obj.get("properties") {
        let mapped = match v {
            Value::Object(props) => {
                let mut m = Map::new();
                for (name, sub) in props {
                    m.insert(name.clone(), go_property(sub));
                }
                Value::Object(m)
            }
            other => other.clone(),
        };
        out.insert("properties".into(), mapped);
    }
    if let Some(v) = obj.get("required") {
        out.insert("required".into(), v.clone());
    }
    Value::Object(out)
}

/// PropertyType's marshal shape: one named type is a bare string,
/// any other count is an array of the names.
fn go_property_type(v: &Value) -> Value {
    match v {
        Value::String(_) => v.clone(),
        Value::Array(items) if items.len() == 1 => items[0].clone(),
        other => other.clone(),
    }
}

/// The template environment for chat renders: minijinja plus the
/// two pieces of minja surface the estate templates exercise that
/// minijinja does not provide — string methods (round 1,
/// `set_unknown_method_callback`) and the `tojson` filter (cure
/// round 2, below).
fn chat_template_env() -> minijinja::Environment<'static> {
    let mut env = minijinja::Environment::new();
    env.add_filter("tojson", filter_tojson);
    env.set_unknown_method_callback(minja_string_method);
    env
}

fn tojson_bad_arg(msg: &str) -> minijinja::Error {
    minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, msg.to_string())
}

/// One tojson argument: the positional value wins; an absent or
/// explicitly-undefined positional falls back to the keyword value
/// (minja reads ensure_ascii's undefined as "not given" too).
fn tojson_pick(
    pos: Option<minijinja::Value>,
    kwargs: &minijinja::value::Kwargs,
    name: &str,
) -> std::result::Result<Option<minijinja::Value>, minijinja::Error> {
    match pos {
        Some(v) if !v.is_undefined() => Ok(Some(v)),
        _ => {
            let v: Option<minijinja::Value> = kwargs.get(name)?;
            Ok(v.filter(|v| !v.is_undefined()))
        }
    }
}

/// minja's `tojson` filter (llama.cpp common/jinja/value.cpp),
/// ported. Every tools-bearing chat case failed the identity gate
/// with 400 "filter tojson is unknown": minijinja's own tojson is
/// behind its `json` feature and is not minja-faithful besides
/// (compact separators, serde float formatting). Minja's semantics
/// are Python json.dumps':
///
/// - arguments, positional or keyword, in the order (ensure_ascii,
///   indent, separators, sort_keys); ensure_ascii defaults to false,
///   indent to none;
/// - the item separator is ", " with no indent, "," with one; the
///   key separator is ": "; explicit separators replace both;
/// - floats are written as Python's repr writes them (see
///   `float_repr`), NaN and Infinity literally;
/// - strings escape only the JSON specials and control characters
///   unless ensure_ascii asks for the \uXXXX pass (astral characters
///   become surrogate pairs, as Python writes them);
/// - sort_keys=true is refused, as minja refuses it;
/// - containers nested 128 deep are refused (minja's
///   JINJA_RECURSIVE_LIMIT).
///
/// Object key order is the render value's own iteration order —
/// minja's ordered object — never re-sorted.
fn filter_tojson(
    value: &minijinja::Value,
    args: minijinja::value::Rest<minijinja::Value>,
    kwargs: minijinja::value::Kwargs,
) -> std::result::Result<minijinja::Value, minijinja::Error> {
    let pos = |i: usize| args.get(i).cloned();
    let ensure_ascii = match tojson_pick(pos(0), &kwargs, "ensure_ascii")? {
        Some(v) => {
            bool::try_from(v).map_err(|_| tojson_bad_arg("tojson ensure_ascii must be a bool"))?
        }
        None => false,
    };
    let indent: i64 = match tojson_pick(pos(1), &kwargs, "indent")? {
        Some(v) => i64::try_from(v).map_err(|_| tojson_bad_arg("tojson indent must be an int"))?,
        None => -1,
    };
    let (item_sep, key_sep) = match tojson_pick(pos(2), &kwargs, "separators")? {
        Some(v) => {
            let items: Vec<minijinja::Value> = v
                .try_iter()
                .map(|it| it.collect())
                .map_err(|_| tojson_bad_arg("tojson separators must be a pair of strings"))?;
            if items.len() != 2 {
                return Err(tojson_bad_arg(
                    "tojson separators must be a pair of strings",
                ));
            }
            let item = items[0]
                .as_str()
                .ok_or_else(|| tojson_bad_arg("tojson separators must be strings"))?
                .to_string();
            let key = items[1]
                .as_str()
                .ok_or_else(|| tojson_bad_arg("tojson separators must be strings"))?
                .to_string();
            (item, key)
        }
        None => (
            if indent < 0 { ", " } else { "," }.to_string(),
            ": ".to_string(),
        ),
    };
    if let Some(v) = tojson_pick(pos(3), &kwargs, "sort_keys")? {
        let sort =
            bool::try_from(v).map_err(|_| tojson_bad_arg("tojson sort_keys must be a bool"))?;
        if sort {
            return Err(minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                "tojson sort_keys=true not implemented",
            ));
        }
    }
    let mut out = String::new();
    write_tojson(
        &mut out,
        value,
        0,
        indent,
        &item_sep,
        &key_sep,
        ensure_ascii,
    )?;
    Ok(minijinja::Value::from(out))
}

fn tojson_depth_error() -> minijinja::Error {
    minijinja::Error::new(
        minijinja::ErrorKind::InvalidOperation,
        "value is nested more than 128 levels deep",
    )
}

fn tojson_newline(indent: i64) -> &'static str {
    if indent >= 0 {
        "\n"
    } else {
        ""
    }
}

fn tojson_indent_str(indent: i64, lvl: usize) -> String {
    if indent > 0 {
        " ".repeat(lvl * indent as usize)
    } else {
        String::new()
    }
}

/// An object key as minja writes it: float keys go through
/// float_json, string keys are themselves, anything else falls back
/// to the value's Display form (JSON object keys are strings in
/// every value the render context carries).
fn tojson_key_string(key: &minijinja::Value) -> String {
    use minijinja::value::ValueKind;
    match key.kind() {
        ValueKind::String => key.as_str().unwrap_or("").to_string(),
        ValueKind::Number if !key.is_integer() => {
            float_json(f64::try_from(key.clone()).unwrap_or(0.0))
        }
        _ => format!("{key}"),
    }
}

/// Recursive minja JSON writer (value_to_json in value.cpp). `lvl`
/// is the container depth of `v` itself; a container at depth 128
/// is refused. Kinds minja does not model (its fallthrough) write
/// null.
fn write_tojson(
    out: &mut String,
    v: &minijinja::Value,
    lvl: usize,
    indent: i64,
    item_sep: &str,
    key_sep: &str,
    ensure_ascii: bool,
) -> std::result::Result<(), minijinja::Error> {
    use minijinja::value::ValueKind;
    match v.kind() {
        ValueKind::Undefined | ValueKind::None => out.push_str("null"),
        ValueKind::Bool => out.push_str(if bool::try_from(v.clone()).unwrap_or(false) {
            "true"
        } else {
            "false"
        }),
        ValueKind::Number => {
            if v.is_integer() {
                if let Some(i) = v.as_i64() {
                    out.push_str(&i.to_string());
                } else if let Ok(u) = u64::try_from(v.clone()) {
                    out.push_str(&u.to_string());
                }
            } else if let Ok(f) = f64::try_from(v.clone()) {
                out.push_str(&float_json(f));
            }
        }
        ValueKind::String => write_tojson_string(out, v.as_str().unwrap_or(""), ensure_ascii),
        ValueKind::Seq => {
            if lvl >= 128 {
                return Err(tojson_depth_error());
            }
            let items: Vec<minijinja::Value> = v.try_iter()?.collect();
            out.push('[');
            if !items.is_empty() {
                out.push_str(tojson_newline(indent));
                for (i, item) in items.iter().enumerate() {
                    out.push_str(&tojson_indent_str(indent, lvl + 1));
                    write_tojson(out, item, lvl + 1, indent, item_sep, key_sep, ensure_ascii)?;
                    if i + 1 < items.len() {
                        out.push_str(item_sep);
                    }
                    out.push_str(tojson_newline(indent));
                }
                out.push_str(&tojson_indent_str(indent, lvl));
            }
            out.push(']');
        }
        ValueKind::Map => {
            if lvl >= 128 {
                return Err(tojson_depth_error());
            }
            let keys: Vec<minijinja::Value> = v.try_iter()?.collect();
            out.push('{');
            if !keys.is_empty() {
                out.push_str(tojson_newline(indent));
                for (i, key) in keys.iter().enumerate() {
                    out.push_str(&tojson_indent_str(indent, lvl + 1));
                    write_tojson_string(out, &tojson_key_string(key), ensure_ascii);
                    out.push_str(key_sep);
                    let val = v.get_item(key)?;
                    write_tojson(out, &val, lvl + 1, indent, item_sep, key_sep, ensure_ascii)?;
                    if i + 1 < keys.len() {
                        out.push_str(item_sep);
                    }
                    out.push_str(tojson_newline(indent));
                }
                out.push_str(&tojson_indent_str(indent, lvl));
            }
            out.push('}');
        }
        _ => out.push_str("null"),
    }
    Ok(())
}

/// A JSON string as minja writes it: the JSON specials and control
/// characters escaped, everything else literal — unless
/// ensure_ascii, where every character at or above U+007F takes the
/// \uXXXX form (surrogate pairs for astral characters), exactly
/// Python's ensure_ascii pass.
fn write_tojson_string(out: &mut String, s: &str, ensure_ascii: bool) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c if ensure_ascii && (c as u32) >= 0x7f => {
                let n = c as u32;
                if n <= 0xffff {
                    out.push_str(&format!("\\u{n:04x}"));
                } else {
                    let v = n - 0x1_0000;
                    out.push_str(&format!(
                        "\\u{:04x}\\u{:04x}",
                        0xd800 + (v >> 10),
                        0xdc00 + (v & 0x3ff)
                    ));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// A float as minja's float_json writes it: NaN and Infinity
/// literally (not valid JSON — Python json.dumps writes them too),
/// anything else as Python's repr.
fn float_json(f: f64) -> String {
    if f.is_nan() {
        return "NaN".to_string();
    }
    if f.is_infinite() {
        return if f < 0.0 {
            "-Infinity".to_string()
        } else {
            "Infinity".to_string()
        };
    }
    float_repr(f)
}

/// A float as Python's repr() writes it: the shortest digits that
/// read back as the same value; fixed notation for
/// 1e-4 <= |x| < 1e16, scientific outside. Ported from minja's
/// float_repr (itself a port of CPython's float_repr_style); the
/// digit search collapses to Rust's LowerExp, which is also a
/// shortest-round-trip formatting.
fn float_repr(f: f64) -> String {
    debug_assert!(f.is_finite());
    let sci = format!("{:e}", f.abs());
    let (mant, exp) = sci.split_once('e').unwrap_or(("0", "0"));
    let exp10: i32 = exp.parse().unwrap_or_default();
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let n = digits.len() as i32;
    let point = exp10 + 1; // digits before the decimal point
    let mut out = String::new();
    if f.is_sign_negative() {
        out.push('-');
    }
    if point > -4 && point <= 16 {
        if point <= 0 {
            out.push_str("0.");
            for _ in 0..-point {
                out.push('0');
            }
            out.push_str(&digits);
        } else if point >= n {
            out.push_str(&digits);
            for _ in 0..(point - n) {
                out.push('0');
            }
            out.push_str(".0");
        } else {
            out.push_str(&digits[..point as usize]);
            out.push('.');
            out.push_str(&digits[point as usize..]);
        }
    } else {
        out.push_str(&digits[..1]);
        if n > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push_str(&format!(
            "e{}{:02}",
            if exp10 < 0 { "-" } else { "+" },
            exp10.abs()
        ));
    }
    out
}

/// Render the model's GGUF chat template with llama.cpp common's
/// context: messages, tools (only when non-empty), bos/eos token
/// text, enable_thinking (always present), add_generation_prompt
/// (present when true).
pub fn apply_chat_template(
    loaded: &LoadedModel,
    messages: &[ChatMessageIn],
    tools: &[ToolDefIn],
    think: Option<bool>,
) -> Result<String> {
    let template = loaded.chat_template().ok_or_else(|| {
        CoreError::new(
            Code::Unimplemented,
            format!(
                "model {} has no GGUF chat template; the pilot core serves the native (jinja) path only",
                loaded.arch
            ),
        )
    })?;
    let vocab = loaded.model.vocab();
    let mut inp = Map::new();
    inp.insert(
        "messages".into(),
        Value::Array(messages.iter().map(message_value).collect()),
    );
    inp.insert(
        "bos_token".into(),
        Value::String(special_piece(loaded, vocab.bos())),
    );
    inp.insert(
        "eos_token".into(),
        Value::String(special_piece(loaded, vocab.eos())),
    );
    inp.insert("enable_thinking".into(), Value::Bool(think.unwrap_or(true)));
    if !tools.is_empty() {
        inp.insert("tools".into(), tools_value(tools));
    }
    inp.insert("add_generation_prompt".into(), Value::Bool(true));

    let mut env = chat_template_env();
    env.add_template_owned("chat", template.to_string())
        .map_err(|e| CoreError::invalid(format!("chat template parse failed: {e}")))?;
    let tmpl = env
        .get_template("chat")
        .map_err(|e| CoreError::internal(format!("chat template lookup failed: {e}")))?;
    let rendered = tmpl
        .render(minijinja::Value::from_serialize(Value::Object(inp)))
        .map_err(|e| CoreError::invalid(format!("chat template render failed: {e}")))?;
    Ok(rendered)
}

/// Tokenize a rendered prompt for GENERATION: llama-server
/// tokenizes the chat prompt with add_special=true — and common's
/// direct-apply strips a leading bos_token text from the render
/// when the tokenizer will add BOS itself, so there is exactly
/// one BOS. Mirrored here.
pub fn tokenize_prompt(loaded: &LoadedModel, rendered: &str) -> Vec<LlamaToken> {
    let vocab = loaded.model.vocab();
    let mut text = rendered;
    let owned;
    if vocab.should_add_bos() {
        let bos = special_piece(loaded, vocab.bos());
        if !bos.is_empty() && text.starts_with(&bos) {
            owned = text[bos.len()..].to_string();
            text = &owned;
        }
    }
    vocab.tokenize(text.as_bytes(), vocab.should_add_bos(), true)
}

/// Tokenize for the truncation FIT TEST: the runner's Tokenize
/// endpoint is called with add_special=false, parse_special=true
/// (llm/llama_server.go Tokenize).
pub fn tokenize_for_fit(loaded: &LoadedModel, rendered: &str) -> Vec<LlamaToken> {
    loaded
        .model
        .vocab()
        .tokenize(rendered.as_bytes(), false, true)
}

/// Pair-aware message truncation, ported from
/// truncateNativeChatMessages: candidate windows start only at
/// non-tool messages (a tool group is kept or dropped whole);
/// system messages in the dropped prefix are collected and
/// prepended; the first window whose rendered token count fits
/// num_ctx wins; if none fits, the latest legal window (the final
/// tool group kept whole) is used.
pub fn truncate_chat_messages(
    loaded: &LoadedModel,
    messages: &[ChatMessageIn],
    tools: &[ToolDefIn],
    think: Option<bool>,
    num_ctx: i32,
    truncate: bool,
) -> Result<Vec<ChatMessageIn>> {
    if !truncate || num_ctx <= 0 || messages.len() <= 1 {
        return Ok(messages.to_vec());
    }
    let last_idx = messages.len() - 1;
    let mut last_cut = last_idx;
    while last_cut > 0 && messages[last_cut].role == "tool" {
        last_cut -= 1;
    }
    let mut chosen: Option<usize> = None;
    for i in 0..=last_cut {
        if messages[i].role == "tool" {
            continue;
        }
        let mut window: Vec<ChatMessageIn> = messages[..i]
            .iter()
            .filter(|m| m.role == "system")
            .cloned()
            .collect();
        window.extend_from_slice(&messages[i..]);
        let rendered = match apply_chat_template(loaded, &window, tools, think) {
            Ok(r) => r,
            Err(e) => {
                if i == last_cut {
                    return Err(e);
                }
                continue;
            }
        };
        let count = tokenize_for_fit(loaded, &rendered).len() as i32;
        if count <= num_ctx {
            chosen = Some(i);
            break;
        }
    }
    let cut = chosen.unwrap_or(last_cut);
    let mut window: Vec<ChatMessageIn> = messages[..cut]
        .iter()
        .filter(|m| m.role == "system")
        .cloned()
        .collect();
    window.extend_from_slice(&messages[cut..]);
    Ok(window)
}

/// The generate path's prompt preparation, ported from
/// llamaServerRunner.completionPrompt +
/// completionPromptForRequest: strip a leading BOS the tokenizer
/// would re-add; tokenize with specials; if the token list
/// exceeds num_ctx - 1, context-shift truncation keeps num_keep
/// leading tokens and the tail (the incumbent enables context
/// shift for every non-deepseek2 model, and the request default
/// is shift-on).
pub fn prepare_completion_tokens(
    loaded: &LoadedModel,
    prompt: &str,
    num_ctx: i32,
    num_keep: i32,
    truncate: bool,
) -> Result<Vec<LlamaToken>> {
    let vocab = loaded.model.vocab();
    let adds_bos = vocab.should_add_bos()
        || loaded.meta_str("tokenizer.ggml.pre") == Some("lfm2")
        || loaded.meta_str("tokenizer.ggml.pre") == Some("gemma4")
        || loaded.meta_str("tokenizer.ggml.model") == Some("gemma4");
    let mut text = prompt;
    let owned;
    if adds_bos {
        let bos_piece = special_piece(loaded, vocab.bos());
        if !bos_piece.is_empty() && text.starts_with(&bos_piece) {
            owned = text[bos_piece.len()..].to_string();
            text = &owned;
        } else if text.starts_with("<bos>") {
            owned = text["<bos>".len()..].to_string();
            text = &owned;
        }
    }
    let tokens = vocab.tokenize(text.as_bytes(), true, true);
    if !truncate || num_ctx <= 1 || (prompt.len() as i32) < num_ctx {
        return Ok(tokens);
    }
    let full_limit = num_ctx - 1;
    if tokens.len() as i32 <= full_limit {
        return Ok(tokens);
    }
    // contextShiftPromptLimit: num_ctx - max((num_ctx - n_keep)/2, 1)
    let mut n_keep = num_keep;
    if n_keep < 0 {
        n_keep = tokens.len() as i32;
    }
    if adds_bos {
        n_keep += 1;
    }
    n_keep = n_keep.min(full_limit);
    let keep_clamped = n_keep.max(0).min(num_ctx - 1);
    let limit = num_ctx - ((num_ctx - keep_clamped) / 2).max(1);
    let discard = tokens.len() as i32 - limit;
    if discard <= 0 {
        return Ok(tokens);
    }
    let mut out: Vec<LlamaToken> = Vec::with_capacity(limit as usize);
    out.extend_from_slice(&tokens[..n_keep as usize]);
    out.extend_from_slice(&tokens[(n_keep + discard) as usize..]);
    Ok(out)
}

/// Method-call coverage for jinja strings, ported from llama.cpp
/// common's minja engine (common/jinja/value.cpp — the incumbent's
/// renderer, whose string values carry a builtin method table).
/// minijinja dispatches method calls on plain values to the
/// environment's unknown-method callback, so this function is that
/// table: it is registered for every chat-template render and
/// applies to any string in any template, never to one template.
///
/// The implemented set is what the store's chat templates exercise
/// (census 2026-11-28 over every cached tokenizer.chat_template in
/// the rose store: startswith, endswith, strip, lstrip, rstrip,
/// split, replace), plus rsplit (split's pair, same minja table)
/// and the unambiguous transforms upper/lower/length. Anything
/// else returns UnknownMethod, so an unsupported method fails
/// exactly as it did before this cure. Semantics follow minja's
/// implementations, including two quirks: split's default
/// delimiter is a single literal space (minja does not implement
/// Python's whitespace-run splitting), and replace with a positive
/// count argument raises in minja too ("not implemented"). One
/// known micro-delta: minja's empty-needle replace inserts between
/// bytes; here insertion is between chars (a Rust string cannot
/// hold the byte-level result for non-ASCII input).
fn minja_string_method(
    _state: &minijinja::State,
    value: &minijinja::Value,
    method: &str,
    args: &[minijinja::Value],
) -> std::result::Result<minijinja::Value, minijinja::Error> {
    use minijinja::{Error, ErrorKind, Value as MjValue};
    let unknown = || Error::from(ErrorKind::UnknownMethod);
    let Some(s) = value.as_str() else {
        return Err(unknown());
    };
    let str_arg = |i: usize| -> std::result::Result<String, Error> {
        args.get(i)
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .ok_or_else(|| {
                Error::new(
                    ErrorKind::InvalidOperation,
                    format!("{method}() argument {} must be a string", i + 1),
                )
            })
    };
    let int_arg = |i: usize| -> std::result::Result<i64, Error> {
        args.get(i)
            .and_then(|v| i64::try_from(v.clone()).ok())
            .ok_or_else(|| {
                Error::new(
                    ErrorKind::InvalidOperation,
                    format!("{method}() argument {} must be an integer", i + 1),
                )
            })
    };
    let argc = |want: std::ops::RangeInclusive<usize>| -> std::result::Result<(), Error> {
        if want.contains(&args.len()) {
            Ok(())
        } else {
            Err(Error::new(
                ErrorKind::InvalidOperation,
                format!("{method}() called with {} arguments", args.len()),
            ))
        }
    };
    let strip_side = |side: u8, chars: Option<String>| -> MjValue {
        let pred = |c: char| match &chars {
            Some(set) => set.contains(c),
            None => c.is_whitespace(),
        };
        let out = match side {
            0 => s.trim_start_matches(pred),
            1 => s.trim_end_matches(pred),
            _ => s.trim_matches(pred),
        };
        MjValue::from(out)
    };
    match method {
        "startswith" => {
            argc(1..=1)?;
            Ok(MjValue::from(s.starts_with(&str_arg(0)?)))
        }
        "endswith" => {
            argc(1..=1)?;
            Ok(MjValue::from(s.ends_with(&str_arg(0)?)))
        }
        "upper" => {
            argc(0..=0)?;
            Ok(MjValue::from(s.to_uppercase()))
        }
        "lower" => {
            argc(0..=0)?;
            Ok(MjValue::from(s.to_lowercase()))
        }
        "length" => {
            argc(0..=0)?;
            Ok(MjValue::from(s.chars().count() as i64))
        }
        "strip" | "lstrip" | "rstrip" => {
            argc(0..=1)?;
            let chars = if args.is_empty() {
                None
            } else {
                Some(str_arg(0)?)
            };
            let side = match method {
                "lstrip" => 0,
                "rstrip" => 1,
                _ => 2,
            };
            Ok(strip_side(side, chars))
        }
        "split" | "rsplit" => {
            argc(0..=2)?;
            let sep = if args.is_empty() {
                " ".to_string()
            } else {
                str_arg(0)?
            };
            if sep.is_empty() {
                return Err(Error::new(ErrorKind::InvalidOperation, "empty separator"));
            }
            let mut remaining: i64 = if args.len() > 1 { int_arg(1)? } else { -1 };
            let mut parts: Vec<MjValue> = Vec::new();
            let mut rest = s;
            if method == "split" {
                while remaining != 0 {
                    match rest.find(&sep) {
                        Some(pos) => {
                            parts.push(MjValue::from(&rest[..pos]));
                            rest = &rest[pos + sep.len()..];
                            remaining -= 1;
                        }
                        None => break,
                    }
                }
                parts.push(MjValue::from(rest));
            } else {
                while remaining != 0 {
                    match rest.rfind(&sep) {
                        Some(pos) => {
                            parts.push(MjValue::from(&rest[pos + sep.len()..]));
                            rest = &rest[..pos];
                            remaining -= 1;
                        }
                        None => break,
                    }
                }
                parts.push(MjValue::from(rest));
                parts.reverse();
            }
            Ok(MjValue::from(parts))
        }
        "replace" => {
            argc(2..=3)?;
            let old = str_arg(0)?;
            let new = str_arg(1)?;
            if args.len() == 3 && int_arg(2)? > 0 {
                return Err(Error::new(
                    ErrorKind::InvalidOperation,
                    "String replace with count argument not implemented",
                ));
            }
            if old.is_empty() {
                let mut out = new.clone();
                for c in s.chars() {
                    out.push(c);
                    out.push_str(&new);
                }
                Ok(MjValue::from(out))
            } else {
                Ok(MjValue::from(s.replace(&old, &new)))
            }
        }
        _ => Err(unknown()),
    }
}

#[cfg(test)]
mod minja_string_method_tests {
    use super::minja_string_method;

    fn render(tmpl: &str) -> std::result::Result<String, minijinja::Error> {
        let mut env = minijinja::Environment::new();
        env.set_unknown_method_callback(minja_string_method);
        env.add_template_owned("t", tmpl.to_string())?;
        env.get_template("t")?.render(minijinja::context! {})
    }

    #[test]
    fn startswith_endswith() {
        assert_eq!(
            render("{{ 'hello world'.startswith('hello') }}").unwrap(),
            "True"
        );
        assert_eq!(
            render("{{ 'hello world'.startswith('world') }}").unwrap(),
            "False"
        );
        assert_eq!(render("{{ 'hello'.endswith('llo') }}").unwrap(), "True");
    }

    #[test]
    fn strip_family() {
        assert_eq!(render("{{ '  pad  '.strip() }}").unwrap(), "pad");
        assert_eq!(render("{{ '  pad  '.lstrip() }}").unwrap(), "pad  ");
        assert_eq!(render("{{ '  pad  '.rstrip() }}").unwrap(), "  pad");
        assert_eq!(render("{{ 'xxhixx'.strip('x') }}").unwrap(), "hi");
    }

    #[test]
    fn split_and_rsplit() {
        assert_eq!(
            render("{{ 'a,b,c'.split(',') | join('-') }}").unwrap(),
            "a-b-c"
        );
        // minja's default delimiter is one literal space, empties kept.
        assert_eq!(render("{{ 'a  b'.split() | length }}").unwrap(), "3");
        assert_eq!(
            render("{{ 'a,b,c'.split(',', 1) | join('-') }}").unwrap(),
            "a-b,c"
        );
        assert_eq!(
            render("{{ 'a,b,c'.rsplit(',', 1) | join('-') }}").unwrap(),
            "a,b-c"
        );
    }

    #[test]
    fn replace_semantics() {
        assert_eq!(render("{{ 'aaa'.replace('a', 'b') }}").unwrap(), "bbb");
        assert_eq!(render("{{ 'ab'.replace('', '-') }}").unwrap(), "-a-b-");
        // minja raises on a positive count; so does the port.
        assert!(render("{{ 'aaa'.replace('a', 'b', 1) }}").is_err());
    }

    #[test]
    fn unknown_method_still_errors() {
        assert!(render("{{ 'x'.frobnicate() }}").is_err());
        assert!(render("{{ 'x'.startswith(1) }}").is_err());
    }
}

#[cfg(test)]
mod tojson_tests {
    use super::chat_template_env;

    fn render(tmpl: &str, ctx: serde_json::Value) -> std::result::Result<String, minijinja::Error> {
        let mut env = chat_template_env();
        env.add_template_owned("t", tmpl.to_string())?;
        env.get_template("t")?
            .render(minijinja::Value::from_serialize(ctx))
    }

    #[test]
    fn compact_default_separators() {
        let out = render(
            "{{ v | tojson }}",
            serde_json::json!({"v": {"a": 1, "b": [true, null, "x"], "c": {"d": 2.5}}}),
        )
        .unwrap();
        assert_eq!(
            out,
            "{\"a\": 1, \"b\": [true, null, \"x\"], \"c\": {\"d\": 2.5}}"
        );
    }

    #[test]
    fn tool_object_shape() {
        // The qwen3.5 template's tools line: `{{- tool | tojson}}`.
        let out = render(
            "{{- tool | tojson }}",
            serde_json::json!({"tool": {"type": "function", "function": {
                "name": "get_weather", "description": "Get the weather",
                "parameters": {"type": "object",
                               "properties": {"city": {"type": "string"}},
                               "required": ["city"]}}}}),
        )
        .unwrap();
        assert_eq!(
            out,
            "{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \
             \"description\": \"Get the weather\", \"parameters\": {\"type\": \"object\", \
             \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}"
        );
    }

    #[test]
    fn indent_four_pretty() {
        // Python json.dumps({"a": 1, "b": [1, 2]}, indent=4).
        let out = render(
            "{{ v | tojson(indent=4) }}",
            serde_json::json!({"v": {"a": 1, "b": [1, 2]}}),
        )
        .unwrap();
        assert_eq!(
            out,
            "{\n    \"a\": 1,\n    \"b\": [\n        1,\n        2\n    ]\n}"
        );
    }

    #[test]
    fn empty_containers_stay_tight_under_indent() {
        let out = render(
            "{{ v | tojson(indent=2) }}",
            serde_json::json!({"v": {"a": [], "b": {}}}),
        )
        .unwrap();
        assert_eq!(out, "{\n  \"a\": [],\n  \"b\": {}\n}");
    }

    #[test]
    fn ensure_ascii_pass() {
        let ctx = serde_json::json!({"v": "café 😊"});
        assert_eq!(
            render("{{ v | tojson }}", ctx.clone()).unwrap(),
            "\"café 😊\""
        );
        assert_eq!(
            render("{{ v | tojson(ensure_ascii=true) }}", ctx).unwrap(),
            "\"caf\\u00e9 \\ud83d\\ude0a\""
        );
    }

    #[test]
    fn positional_ensure_ascii() {
        let out = render("{{ v | tojson(true) }}", serde_json::json!({"v": "é"})).unwrap();
        assert_eq!(out, "\"\\u00e9\"");
    }

    #[test]
    fn separators_kwarg_tight() {
        let out = render(
            "{{ v | tojson(separators=[\",\", \":\"]) }}",
            serde_json::json!({"v": {"a": 1, "b": 2}}),
        )
        .unwrap();
        assert_eq!(out, "{\"a\":1,\"b\":2}");
    }

    #[test]
    fn floats_python_repr() {
        let out = render(
            "{{ v | tojson }}",
            serde_json::json!({"v": [1.0, 100.0, 0.0001, 0.00001, 1e20,
                                      1234567890123456.0, -0.0, 2.5]}),
        )
        .unwrap();
        assert_eq!(
            out,
            "[1.0, 100.0, 0.0001, 1e-05, 1e+20, 1234567890123456.0, -0.0, 2.5]"
        );
    }

    #[test]
    fn string_escapes() {
        let out = render(
            "{{ v | tojson }}",
            serde_json::json!({"v": "a\"b\\c\nd\te\u{0001}f"}),
        )
        .unwrap();
        assert_eq!(out, "\"a\\\"b\\\\c\\nd\\te\\u0001f\"");
    }

    #[test]
    fn sort_keys_refused() {
        let err = render(
            "{{ v | tojson(sort_keys=true) }}",
            serde_json::json!({"v": {"b": 1, "a": 2}}),
        )
        .unwrap_err();
        assert!(err.to_string().contains("sort_keys"), "got: {err}");
    }

    #[test]
    fn unknown_filter_still_errors_by_name() {
        // Planted control: curing the tojson gap must not soften the
        // unknown-filter surface — an unimplemented filter still
        // fails the render, as an UnknownFilter error.
        let err = render("{{ v | nosuchfilter }}", serde_json::json!({"v": 1})).unwrap_err();
        assert_eq!(err.kind(), minijinja::ErrorKind::UnknownFilter);
    }
}

#[cfg(test)]
mod go_parameters_tests {
    use super::go_parameters;

    fn norm(v: serde_json::Value) -> String {
        serde_json::to_string(&go_parameters(&v)).unwrap()
    }

    #[test]
    fn parameters_take_go_field_order() {
        // The corpus tools shape: document order type/properties/
        // required becomes Go's type/required/properties — the
        // one-token prompt-count difference on every tools case.
        assert_eq!(
            norm(serde_json::json!({"type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]})),
            "{\"type\":\"object\",\"required\":[\"city\"],\
             \"properties\":{\"city\":{\"type\":\"string\"}}}"
        );
    }

    #[test]
    fn unknown_keys_drop_and_properties_always_present() {
        assert_eq!(
            norm(serde_json::json!({"type": "object", "additionalProperties": false})),
            "{\"type\":\"object\",\"properties\":null}"
        );
    }

    #[test]
    fn property_shape_recurses() {
        assert_eq!(
            norm(serde_json::json!({"type": "object", "properties": {
                "unit": {"type": ["string"], "description": "Unit", "bogus": 1},
                "opts": {"type": "object",
                         "properties": {"n": {"type": "integer"}},
                         "required": ["n"]}}})),
            "{\"type\":\"object\",\"properties\":{\
             \"unit\":{\"type\":\"string\",\"description\":\"Unit\"},\
             \"opts\":{\"type\":\"object\",\"properties\":{\"n\":{\"type\":\"integer\"}},\"required\":[\"n\"]}}}"
        );
    }
}
