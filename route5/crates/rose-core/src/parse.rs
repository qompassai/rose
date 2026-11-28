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
pub fn parse_output(text: &str, starts_in_thinking: bool, tools: &[ToolDefIn]) -> ParsedOutput {
    let (thinking, rest) = split_thinking(text, starts_in_thinking);
    let (content, tool_calls) = extract_tool_calls(&rest, tools);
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

/// Extract `<tool_call>...</tool_call>` blocks in both native
/// forms the incumbent's parsers claim: a JSON object (hermes /
/// llama.cpp's generic chat parser) and the qwen XML form
/// `<function=name><parameter=key>value</parameter></function>`
/// (rose's qwen35 parser, delegating to its qwen3-coder parser).
/// Content keeps the surrounding prose; if blocks were removed
/// and only whitespace remains, content is empty (corpus v06).
fn extract_tool_calls(text: &str, tools: &[ToolDefIn]) -> (String, Vec<ToolCallIn>) {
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
                match parse_tool_call_json(inner).or_else(|| parse_tool_call_xml(inner, tools)) {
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

/// The qwen XML tool-call form (model/parsers/qwen3coder.go
/// parseToolCall), ported: `<function=name>` wraps one
/// `<parameter=key>value</parameter>` per argument. Values are
/// typed by the tool's declared schema (see
/// parse_xml_param_value). A block that does not scan cleanly is
/// not a call — it stays text, the same rule the JSON form uses.
fn parse_tool_call_xml(inner: &str, tools: &[ToolDefIn]) -> Option<ToolCallIn> {
    let rest = inner.strip_prefix("<function=")?;
    let gt = rest.find('>')?;
    let name = rest[..gt].trim();
    if name.is_empty() {
        return None;
    }
    let body = rest[gt + 1..].trim_end().strip_suffix("</function>")?;
    let mut args = serde_json::Map::new();
    let mut rest = body;
    while let Some(pstart) = rest.find("<parameter=") {
        let after = &rest[pstart + "<parameter=".len()..];
        let pgt = after.find('>')?;
        let key = after[..pgt].trim();
        if key.is_empty() {
            return None;
        }
        let after = &after[pgt + 1..];
        let pend = after.find("</parameter>")?;
        let types = tool_param_types(tools, name, key);
        let value = parse_xml_param_value(&after[..pend], &types);
        args.insert(key.to_string(), value);
        rest = &after[pend + "</parameter>".len()..];
    }
    Some(ToolCallIn {
        id: String::new(), // assigned by the caller (native-style id)
        name: name.to_string(),
        arguments_json: serde_json::to_string(&Value::Object(args)).ok()?,
    })
}

/// The declared types of one parameter of one tool, from its
/// parameters schema: the property's own `type` (a name or a list
/// of names), or the union over its `anyOf` — the set the
/// incumbent's parseToolCall collects.
fn tool_param_types(tools: &[ToolDefIn], name: &str, param: &str) -> Vec<String> {
    fn collect_type(v: &Value, out: &mut Vec<String>) {
        match v {
            Value::String(s) => out.push(s.clone()),
            Value::Array(items) => {
                for item in items {
                    collect_type(item, out);
                }
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    let Some(tool) = tools.iter().find(|t| t.name == name) else {
        return out;
    };
    let Ok(params) = serde_json::from_str::<Value>(&tool.parameters_json) else {
        return out;
    };
    let Some(prop) = params.get("properties").and_then(|p| p.get(param)) else {
        return out;
    };
    if let Some(any_of) = prop.get("anyOf").and_then(|a| a.as_array()) {
        for entry in any_of {
            if let Some(t) = entry.get("type") {
                collect_type(t, &mut out);
            }
        }
    } else if let Some(t) = prop.get("type") {
        collect_type(t, &mut out);
    }
    out
}

/// A raw XML parameter value, typed per the incumbent's
/// parseValue / parseTypedToolValue: one leading and one trailing
/// newline come off first; "null" (any case) is null regardless of
/// the declared types; with no declared type the value stays a
/// string; otherwise boolean, integer, number, array, object are
/// tried in that precedence order, a lone declared type falling
/// back to false (boolean) or the raw string (the rest) when its
/// parse fails.
fn parse_xml_param_value(raw: &str, types: &[String]) -> Value {
    let raw = raw.strip_prefix('\n').unwrap_or(raw);
    let raw = raw.strip_suffix('\n').unwrap_or(raw);
    if raw.eq_ignore_ascii_case("null") {
        return Value::Null;
    }
    if types.is_empty() {
        return Value::String(raw.to_string());
    }
    let has = |t: &str| types.iter().any(|x| x == t);
    if has("boolean") {
        match raw.to_ascii_lowercase().as_str() {
            "true" => return Value::Bool(true),
            "false" => return Value::Bool(false),
            _ => {
                if types.len() == 1 {
                    return Value::Bool(false);
                }
            }
        }
    }
    if has("integer") {
        if let Ok(i) = raw.parse::<i64>() {
            return serde_json::json!(i);
        }
        if types.len() == 1 {
            return Value::String(raw.to_string());
        }
    }
    if has("number") {
        if let Ok(f) = raw.parse::<f64>() {
            if f.fract() == 0.0 && f >= i64::MIN as f64 && f <= i64::MAX as f64 {
                return serde_json::json!(f as i64);
            }
            return serde_json::json!(f);
        }
        if types.len() == 1 {
            return Value::String(raw.to_string());
        }
    }
    if has("array") {
        if let Ok(v @ Value::Array(_)) = serde_json::from_str::<Value>(raw) {
            return v;
        }
        if types.len() == 1 {
            return Value::String(raw.to_string());
        }
    }
    if has("object") {
        if let Ok(v @ Value::Object(_)) = serde_json::from_str::<Value>(raw) {
            return v;
        }
        if types.len() == 1 {
            return Value::String(raw.to_string());
        }
    }
    Value::String(raw.to_string())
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

#[cfg(test)]
mod xml_tool_call_tests {
    use super::{extract_tool_calls, ToolDefIn};

    fn weather_tool() -> Vec<ToolDefIn> {
        vec![ToolDefIn {
            name: "get_weather".into(),
            description: "Get the current weather for a city".into(),
            parameters_json: "{\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}".into(),
        }]
    }

    #[test]
    fn qwen_xml_form_v06() {
        // Corpus v06's generation, verbatim: the recorded reply
        // carries this call with content "".
        let text = "<tool_call>\n<function=get_weather>\n<parameter=city>\nSpokane\n</parameter>\n</function>\n</tool_call>";
        let (content, calls) = extract_tool_calls(text, &weather_tool());
        assert_eq!(content, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments_json, "{\"city\":\"Spokane\"}");
    }

    #[test]
    fn xml_values_take_declared_types() {
        let tools = vec![ToolDefIn {
            name: "mix".into(),
            description: String::new(),
            parameters_json: "{\"type\": \"object\", \"properties\": {\
                \"n\": {\"type\": \"integer\"}, \"ok\": {\"type\": \"boolean\"},\
                \"f\": {\"type\": \"number\"}, \"xs\": {\"type\": \"array\"},\
                \"s\": {\"type\": \"string\"}, \"any\": {}}}"
                .into(),
        }];
        let text = "<tool_call><function=mix>\
            <parameter=n>42</parameter>\
            <parameter=ok>true</parameter>\
            <parameter=f>2.5</parameter>\
            <parameter=xs>[1, 2]</parameter>\
            <parameter=s>42</parameter>\
            <parameter=any>null</parameter>\
            </function></tool_call>";
        let (_, calls) = extract_tool_calls(text, &tools);
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0].arguments_json,
            "{\"n\":42,\"ok\":true,\"f\":2.5,\"xs\":[1,2],\"s\":\"42\",\"any\":null}"
        );
    }

    #[test]
    fn xml_malformed_block_stays_text() {
        // Planted control: a block that does not scan is content,
        // never a call.
        let text = "before <tool_call><function=broken</tool_call> after";
        let (content, calls) = extract_tool_calls(text, &weather_tool());
        assert!(calls.is_empty());
        assert_eq!(content, text);
    }

    #[test]
    fn json_form_still_parses() {
        let text = "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Spokane\"}}</tool_call>";
        let (content, calls) = extract_tool_calls(text, &weather_tool());
        assert_eq!(content, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments_json, "{\"city\":\"Spokane\"}");
    }
}
