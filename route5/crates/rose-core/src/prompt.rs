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
                serde_json::from_str(&t.parameters_json).unwrap_or(Value::Null)
            };
            json!({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": params,
                }
            })
        })
        .collect();
    Value::Array(arr)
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

    let mut env = minijinja::Environment::new();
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
