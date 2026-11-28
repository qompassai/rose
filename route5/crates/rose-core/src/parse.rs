//! Output parsing: thinking separation, tool-call extraction, and
//! the D-1127 fenced-call promotion.
//!
//! The incumbent's native path lets llama-server parse, then rose
//! post-processes (server/routes.go handleNativeChat): when the
//! reply carries no native tool calls and tools were provided,
//! tools.FencedCalls may promote a terminal fenced JSON block.
//! Content is never modified by promotion (corpus v05/a03: the
//! fence stays in content, the calls appear beside it).

use crate::prompt::{ToolCallIn, ToolDefIn};
use serde_json::Value;

#[derive(Debug, Default)]
pub struct ParsedOutput {
    pub thinking: String,
    pub content: String,
    pub tool_calls: Vec<ToolCallIn>,
}

/// Split a completed generation into thinking / content / native
/// tool calls.
///
/// `starts_in_thinking` is template-derived: the rendered prompt
/// ended inside a think block (the qwen-family templates pre-open
/// `<think>` when thinking is enabled), so the generation begins
/// as reasoning until `</think>`. This is exactly the state
/// llama.cpp's template-analysing chat parser starts in.
pub fn parse_output(text: &str, starts_in_thinking: bool) -> ParsedOutput {
    let (thinking, rest) = split_thinking(text, starts_in_thinking);
    let (content, tool_calls) = extract_tool_calls(&rest);
    ParsedOutput {
        thinking,
        content,
        tool_calls,
    }
}

fn split_thinking(text: &str, starts_in_thinking: bool) -> (String, String) {
    if starts_in_thinking {
        return match text.find("</think>") {
            Some(i) => (
                text[..i].to_string(),
                text[i + "</think>".len()..].trim_start().to_string(),
            ),
            None => (text.to_string(), String::new()),
        };
    }
    let trimmed = text.trim_start();
    if let Some(after_open) = trimmed.strip_prefix("<think>") {
        let after_open = after_open.trim_start();
        return match after_open.find("</think>") {
            Some(i) => (
                after_open[..i].to_string(),
                after_open[i + "</think>".len()..].trim_start().to_string(),
            ),
            None => (after_open.to_string(), String::new()),
        };
    }
    (String::new(), text.to_string())
}

/// Extract hermes/qwen-style `<tool_call>{...}</tool_call>` blocks
/// (the native form llama.cpp's qwen-family parsers claim).
/// Content keeps the surrounding prose; if blocks were removed
/// and only whitespace remains, content is empty (corpus v06).
fn extract_tool_calls(text: &str) -> (String, Vec<ToolCallIn>) {
    if !text.contains("<tool_call>") {
        return (text.to_string(), Vec::new());
    }
    let mut calls = Vec::new();
    let mut content = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("<tool_call>") {
        let after = &rest[start + "<tool_call>".len()..];
        match after.find("</tool_call>") {
            Some(end) => {
                let inner = after[..end].trim();
                match parse_tool_call_json(inner) {
                    Some(call) => {
                        content.push_str(&rest[..start]);
                        calls.push(call);
                        rest = &after[end + "</tool_call>".len()..];
                    }
                    None => {
                        // Not a well-formed call: the block is text.
                        content.push_str(&rest[..start + "<tool_call>".len()]);
                        rest = after;
                    }
                }
            }
            None => break,
        }
    }
    content.push_str(rest);
    if !calls.is_empty() && content.trim().is_empty() {
        content.clear();
    }
    (content, calls)
}

fn parse_tool_call_json(inner: &str) -> Option<ToolCallIn> {
    let v: Value = serde_json::from_str(inner).ok()?;
    let name = v.get("name")?.as_str()?.to_string();
    let args = v.get("arguments")?;
    Some(ToolCallIn {
        id: String::new(), // assigned by the caller (native-style id)
        name,
        arguments_json: serde_json::to_string(args).ok()?,
    })
}

/// tools.FencedCalls (tools/fenced.go), ported rule for rule:
///
/// Returns the tool calls in a complete reply whose only code
/// fence is a terminal ```json block holding one call object or
/// an array of them. Returns none unless tools were provided, the
/// reply has exactly one fence, that fence is tagged json and
/// ends the reply, its body is strict JSON of exactly
/// {name, arguments}, and every call names a provided tool
/// exactly with an arguments object carrying all required and no
/// unknown parameters. All calls promote or none do.
pub fn fenced_calls(tools: &[ToolDefIn], content: &str) -> Vec<ToolCallIn> {
    if tools.is_empty() {
        return Vec::new();
    }
    const FENCE: &str = "```";
    const OPEN: &str = "```json\n";
    let reply = content.trim_end_matches([' ', '\t', '\r', '\n']);
    if reply.matches(FENCE).count() != 2 || !reply.ends_with(FENCE) {
        return Vec::new();
    }
    let Some(start) = reply.find(OPEN) else {
        return Vec::new();
    };
    if start > 0 && reply.as_bytes()[start - 1] != b'\n' {
        return Vec::new();
    }
    let body = &reply[start + OPEN.len()..reply.len() - FENCE.len()];
    let trimmed = body.trim();

    // Strict shape: exactly {"name": string, "arguments": object}.
    let parse_call = |v: &Value| -> Option<(String, serde_json::Map<String, Value>)> {
        let obj = v.as_object()?;
        if obj.len() != 2 {
            return None;
        }
        let name = obj.get("name")?.as_str()?.to_string();
        let args = obj.get("arguments")?.as_object()?.clone();
        Some((name, args))
    };

    let parsed_value: Value = match serde_json::from_str(trimmed) {
        Ok(v) => v,
        Err(_) => return Vec::new(),
    };
    let raw_calls: Vec<(String, serde_json::Map<String, Value>)> = if trimmed.starts_with('[') {
        let Some(arr) = parsed_value.as_array() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for item in arr {
            match parse_call(item) {
                Some(c) => out.push(c),
                None => return Vec::new(),
            }
        }
        out
    } else {
        match parse_call(&parsed_value) {
            Some(c) => vec![c],
            None => return Vec::new(),
        }
    };
    if raw_calls.is_empty() {
        return Vec::new();
    }
    let mut calls = Vec::new();
    for (name, args) in &raw_calls {
        let Some(tool) = tools.iter().find(|t| &t.name == name) else {
            return Vec::new();
        };
        if !arguments_fit(tool, args) {
            return Vec::new();
        }
        calls.push(ToolCallIn {
            id: String::new(), // assigned by the caller (call_... id)
            name: tool.name.clone(),
            arguments_json: Value::Object(args.clone()).to_string(),
        });
    }
    calls
}

/// Whether args carries every required parameter and, when the
/// tool declares properties, no parameter outside them.
fn arguments_fit(tool: &ToolDefIn, args: &serde_json::Map<String, Value>) -> bool {
    let params: Value = if tool.parameters_json.trim().is_empty() {
        Value::Null
    } else {
        serde_json::from_str(&tool.parameters_json).unwrap_or(Value::Null)
    };
    if let Some(required) = params.get("required").and_then(|r| r.as_array()) {
        for name in required {
            if let Some(name) = name.as_str() {
                if !args.contains_key(name) {
                    return false;
                }
            }
        }
    }
    if let Some(props) = params.get("properties").and_then(|p| p.as_object()) {
        for name in args.keys() {
            if !props.contains_key(name) {
                return false;
            }
        }
    }
    true
}
