//! Exact Qwen3.8 chat-template renderer and incremental streaming/non-streaming
//! `<think>` + Qwen3.8 XML (and fallback JSON) `<tool_call>` parser.
//!
//! Matches `Qwen3.8-27B-Q8_0.gguf` `tokenizer.chat_template` verbatim so multi-turn
//! agentic conversations (e.g. Hermes, opencode) are 100% deterministic append-only
//! prefix extensions across turns for maximum KV/recurrent prefix cache reuse.

use crate::openai_json::{json_escape, parse_json, JsonValue};
use crate::tokenizer::ReasoningEffort;
use std::collections::HashMap;

const QWEN38_XHIGH_REASONING_DIRECTIVE: &str =
    "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";

const QWEN38_LOW_REASONING_DIRECTIVE: &str =
    "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";

const QWEN38_TOOL_FORMAT_INSTRUCTIONS: &str = "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoice {
    Auto,
    None,
    Required,
    Named(String),
}

impl Default for ToolChoice {
    fn default() -> Self {
        Self::Auto
    }
}

impl ToolChoice {
    pub fn from_json(val: &JsonValue) -> Result<Self, String> {
        match val {
            JsonValue::Null => Ok(Self::Auto),
            JsonValue::String(s) => match s.as_str() {
                "auto" => Ok(Self::Auto),
                "none" => Ok(Self::None),
                "required" => Ok(Self::Required),
                other => Err(format!(
                    "Invalid tool_choice '{}': expected 'auto', 'none', 'required', or function object",
                    other
                )),
            },
            JsonValue::Object(_) => {
                if let Some(name) = val
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|n| n.as_str())
                    .or_else(|| val.get("name").and_then(|n| n.as_str()))
                {
                    if name.is_empty() {
                        return Err("tool_choice function name cannot be empty".into());
                    }
                    Ok(Self::Named(name.to_string()))
                } else {
                    Err("tool_choice object must specify function.name".into())
                }
            }
            _ => Err("Invalid tool_choice type".into()),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ChatRenderOptions {
    pub reasoning_effort: ReasoningEffort,
    pub enable_thinking: Option<bool>,
    pub preserve_thinking: Option<bool>,
    pub tool_choice: ToolChoice,
    pub add_vision_id: bool,
}

impl Default for ChatRenderOptions {
    fn default() -> Self {
        Self {
            reasoning_effort: ReasoningEffort::XHigh,
            enable_thinking: None,
            preserve_thinking: None,
            tool_choice: ToolChoice::Auto,
            add_vision_id: false,
        }
    }
}

impl ChatRenderOptions {
    pub fn resolved_enable_thinking(&self) -> bool {
        if let Some(explicit) = self.enable_thinking {
            if !explicit {
                return false;
            }
        }
        self.reasoning_effort != ReasoningEffort::None
    }

    pub fn resolved_preserve_thinking(&self) -> bool {
        // Matches Qwen3.8 GGUF template: preserve_thinking defaults to true when undefined.
        self.preserve_thinking.unwrap_or(true)
    }

    pub fn reasoning_instructions(&self) -> &'static str {
        if !self.resolved_enable_thinking() {
            return "";
        }
        match self.reasoning_effort {
            ReasoningEffort::XHigh | ReasoningEffort::High | ReasoningEffort::Default => {
                QWEN38_XHIGH_REASONING_DIRECTIVE
            }
            ReasoningEffort::Low => QWEN38_LOW_REASONING_DIRECTIVE,
            ReasoningEffort::Medium | ReasoningEffort::None => "",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderedPrompt {
    pub prompt: String,
    pub starts_in_thinking: bool,
    pub has_image: bool,
    /// Byte offset inside `prompt` immediately after the leading `<|im_start|>system...<|im_end|>\n` block.
    pub system_prefix_bytes: usize,
}

/// Renders OpenAI `messages` and optional `tools` using Qwen3.8-27B's exact GGUF chat template.
pub fn render_qwen38_chat_prompt(
    messages: &[JsonValue],
    tools: Option<&[JsonValue]>,
    opts: &ChatRenderOptions,
) -> Result<RenderedPrompt, String> {
    if messages.is_empty() {
        return Err("No messages provided.".into());
    }

    let mut image_count = 0usize;
    let mut video_count = 0usize;
    let mut has_image = false;

    // 1. Merge consecutive leading system / developer messages.
    let mut num_sys = 0usize;
    let mut merged_system = String::new();
    for (idx, msg) in messages.iter().enumerate() {
        let role = msg
            .get("role")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("Message {} missing string 'role'", idx))?;
        if num_sys == idx && (role == "system" || role == "developer") {
            let content = render_message_content(
                msg.get("content"),
                false,
                true,
                opts.add_vision_id,
                &mut image_count,
                &mut video_count,
                &mut has_image,
            )?;
            let trimmed = content.trim();
            if !trimmed.is_empty() {
                if !merged_system.is_empty() {
                    merged_system.push('\n');
                }
                merged_system.push_str(trimmed);
            }
            num_sys += 1;
        } else {
            break;
        }
    }

    // 2. Resolve active tools according to tool_choice.
    let active_tools: Vec<&JsonValue> = match (tools, &opts.tool_choice) {
        (Some(list), ToolChoice::None) if !list.is_empty() => Vec::new(),
        (Some(list), ToolChoice::Named(target)) if !list.is_empty() => {
            let matched: Vec<&JsonValue> = list
                .iter()
                .filter(|t| extract_tool_name(t) == Some(target.as_str()))
                .collect();
            if matched.is_empty() {
                list.iter().collect()
            } else {
                matched
            }
        }
        (Some(list), _) if !list.is_empty() => list.iter().collect(),
        _ => Vec::new(),
    };

    let reasoning_instructions = opts.reasoning_instructions();
    let mut out = String::with_capacity(4096);

    // 3. Emit system block (with # Tools when active_tools is non-empty).
    if !active_tools.is_empty() {
        out.push_str("<|im_start|>system\n");
        if !reasoning_instructions.is_empty() {
            out.push_str(reasoning_instructions);
            out.push_str("\n\n");
        }
        out.push_str("# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for tool in &active_tools {
            out.push('\n');
            tool.write_json_spaced(&mut out);
        }
        out.push_str("\n</tools>");
        out.push_str(QWEN38_TOOL_FORMAT_INSTRUCTIONS);

        match &opts.tool_choice {
            ToolChoice::Required => {
                out.push_str("\n\nYou MUST call at least one of the available functions in your response.");
            }
            ToolChoice::Named(fn_name) => {
                out.push_str("\n\nYou MUST call the function `");
                out.push_str(fn_name);
                out.push_str("` in your response.");
            }
            ToolChoice::Auto | ToolChoice::None => {}
        }

        if !merged_system.is_empty() {
            out.push_str("\n\n");
            out.push_str(&merged_system);
        }
        out.push_str("<|im_end|>\n");
    } else if !merged_system.is_empty() {
        out.push_str("<|im_start|>system\n");
        if !reasoning_instructions.is_empty() {
            out.push_str(reasoning_instructions);
            out.push_str("\n\n");
        }
        out.push_str(&merged_system);
        out.push_str("<|im_end|>\n");
    } else if !reasoning_instructions.is_empty() {
        out.push_str("<|im_start|>system\n");
        out.push_str(reasoning_instructions);
        out.push_str("<|im_end|>\n");
    }
    let system_prefix_bytes = out.len();

    // 4. Find last_query_index (last user message that isn't a <tool_response>...</tool_response>).
    let mut last_query_index = messages.len().saturating_sub(1);
    for (idx, msg) in messages.iter().enumerate().rev() {
        if msg.get("role").and_then(|v| v.as_str()) == Some("user") {
            let mut dummy_img = 0usize;
            let mut dummy_vid = 0usize;
            let mut dummy_has = false;
            let content = render_message_content(
                msg.get("content"),
                false,
                false,
                opts.add_vision_id,
                &mut dummy_img,
                &mut dummy_vid,
                &mut dummy_has,
            )?;
            let trimmed = content.trim();
            if !(trimmed.starts_with("<tool_response>") && trimmed.ends_with("</tool_response>")) {
                last_query_index = idx;
                break;
            }
        }
    }

    let preserve_thinking = opts.resolved_preserve_thinking();

    // 5. Render conversation turns from num_sys onward.
    for idx in num_sys..messages.len() {
        let msg = &messages[idx];
        let role = msg
            .get("role")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("Message {} missing string 'role'", idx))?;

        let raw_content = render_message_content(
            msg.get("content"),
            true,
            false,
            opts.add_vision_id,
            &mut image_count,
            &mut video_count,
            &mut has_image,
        )?;
        let content_trimmed = raw_content.trim();

        match role {
            "user" => {
                out.push_str("<|im_start|>user\n");
                out.push_str(content_trimmed);
                out.push_str("<|im_end|>\n");
            }
            "assistant" => {
                // Support reasoning_content (OpenAI/vLLM/llama.cpp) and reasoning (opencode),
                // plus fallback splitting if client embedded <think>...</think> inside content.
                let explicit_reasoning = msg
                    .get("reasoning_content")
                    .and_then(|v| v.as_str())
                    .or_else(|| msg.get("reasoning").and_then(|v| v.as_str()));

                let (reasoning_trimmed, effective_content) = if let Some(rc) = explicit_reasoning {
                    (rc.trim(), content_trimmed)
                } else if let Some((rc, rest)) = extract_embedded_think(content_trimmed) {
                    (rc, rest)
                } else {
                    ("", content_trimmed)
                };

                if preserve_thinking || idx > last_query_index {
                    out.push_str("<|im_start|>assistant\n<think>\n");
                    out.push_str(reasoning_trimmed);
                    out.push_str("\n</think>\n\n");
                    out.push_str(effective_content);
                } else {
                    out.push_str("<|im_start|>assistant\n");
                    out.push_str(effective_content);
                }

                if let Some(tool_calls) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                    for (tc_idx, tc) in tool_calls.iter().enumerate() {
                        let fn_obj = tc.get("function").unwrap_or(tc);
                        let fn_name = fn_obj
                            .get("name")
                            .and_then(|v| v.as_str())
                            .ok_or_else(|| "Tool call is missing a function name.".to_string())?;

                        if tc_idx == 0 {
                            if !effective_content.is_empty() {
                                out.push_str("\n\n<tool_call>\n<function=");
                            } else {
                                out.push_str("<tool_call>\n<function=");
                            }
                        } else {
                            out.push_str("\n<tool_call>\n<function=");
                        }
                        out.push_str(fn_name);
                        out.push_str(">\n");

                        if let Some(args_val) = fn_obj.get("arguments") {
                            render_tool_call_arguments(args_val, &mut out);
                        }

                        out.push_str("</function>\n</tool_call>");
                    }
                }
                out.push_str("<|im_end|>\n");
            }
            "tool" => {
                let prev_is_tool = idx > num_sys
                    && messages[idx - 1].get("role").and_then(|v| v.as_str()) == Some("tool");
                if !prev_is_tool {
                    out.push_str("<|im_start|>user");
                }
                out.push_str("\n<tool_response>\n");
                out.push_str(content_trimmed);
                out.push_str("\n</tool_response>");

                let next_is_tool = idx + 1 < messages.len()
                    && messages[idx + 1].get("role").and_then(|v| v.as_str()) == Some("tool");
                if !next_is_tool {
                    out.push_str("<|im_end|>\n");
                }
            }
            "system" | "developer" => {
                // Mid-conversation system/developer message: render deterministically rather than aborting.
                out.push_str("<|im_start|>system\n");
                out.push_str(content_trimmed);
                out.push_str("<|im_end|>\n");
            }
            other => {
                return Err(format!("Unexpected message role '{}'.", other));
            }
        }
    }

    // 6. Generation prompt.
    let starts_in_thinking = opts.resolved_enable_thinking();
    out.push_str("<|im_start|>assistant\n");
    if starts_in_thinking {
        out.push_str("<think>\n");
    } else {
        out.push_str("<think>\n\n</think>\n\n");
    }

    Ok(RenderedPrompt {
        prompt: out,
        starts_in_thinking,
        has_image,
        system_prefix_bytes,
    })
}

fn extract_tool_name(tool: &JsonValue) -> Option<&str> {
    tool.get("function")
        .and_then(|f| f.get("name"))
        .and_then(|n| n.as_str())
        .or_else(|| tool.get("name").and_then(|n| n.as_str()))
}

fn extract_embedded_think(content: &str) -> Option<(&str, &str)> {
    let rest = content.strip_prefix("<think>")?;
    let end = rest.find("</think>")?;
    let think_body = rest[..end].trim();
    let after = rest[end + "</think>".len()..].trim();
    Some((think_body, after))
}

fn render_tool_call_arguments(args_val: &JsonValue, out: &mut String) {
    match args_val {
        JsonValue::Object(entries) => {
            write_xml_parameters(entries, out);
        }
        JsonValue::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() || trimmed == "{}" {
                return;
            }
            if let Ok(JsonValue::Object(entries)) = parse_json(trimmed) {
                write_xml_parameters(&entries, out);
            }
        }
        _ => {}
    }
}

fn write_xml_parameters(entries: &[(String, JsonValue)], out: &mut String) {
    for (k, v) in entries {
        out.push_str("<parameter=");
        out.push_str(k);
        out.push_str(">\n");
        match v {
            JsonValue::String(s) => out.push_str(s),
            other => other.write_json_spaced(out),
        }
        out.push_str("\n</parameter>\n");
    }
}

fn render_message_content(
    content: Option<&JsonValue>,
    do_vision_count: bool,
    is_system_content: bool,
    add_vision_id: bool,
    image_count: &mut usize,
    video_count: &mut usize,
    has_image: &mut bool,
) -> Result<String, String> {
    let Some(val) = content else {
        return Ok(String::new());
    };
    match val {
        JsonValue::Null => Ok(String::new()),
        JsonValue::String(s) => Ok(s.clone()),
        JsonValue::Array(parts) => {
            let mut buf = String::new();
            for item in parts {
                if let Some(text) = item.as_str() {
                    buf.push_str(text);
                    continue;
                }
                let part_type = item.get("type").and_then(|v| v.as_str()).unwrap_or("");
                if item.contains_key("image")
                    || item.contains_key("image_url")
                    || part_type == "image"
                    || part_type == "image_url"
                {
                    if is_system_content {
                        return Err("System message cannot contain images.".into());
                    }
                    *has_image = true;
                    if do_vision_count {
                        *image_count += 1;
                    }
                    if add_vision_id {
                        buf.push_str(&format!("Picture {}: ", *image_count));
                    }
                    buf.push_str("<|vision_start|><|image_pad|><|vision_end|>");
                } else if item.contains_key("video")
                    || item.contains_key("video_url")
                    || part_type == "video"
                {
                    if is_system_content {
                        return Err("System message cannot contain videos.".into());
                    }
                    if do_vision_count {
                        *video_count += 1;
                    }
                    if add_vision_id {
                        buf.push_str(&format!("Video {}: ", *video_count));
                    }
                    buf.push_str("<|vision_start|><|video_pad|><|vision_end|>");
                } else if let Some(text) = item.get("text").and_then(|v| v.as_str()) {
                    buf.push_str(text);
                } else {
                    return Err("Unexpected item type in content.".into());
                }
            }
            Ok(buf)
        }
        _ => Err("Unexpected content type.".into()),
    }
}

// ============================================================================
// Tool Schema Registry (for JSON type coercion of XML parameters)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParamSchemaType {
    String,
    Integer,
    Number,
    Boolean,
    Array,
    Object,
    Null,
    Union(Vec<ParamSchemaType>),
    Any,
}

#[derive(Debug, Clone, Default)]
pub struct ToolSchemaMap {
    /// tool_name -> (param_name -> expected JSON schema type)
    tools: HashMap<String, HashMap<String, ParamSchemaType>>,
}

impl ToolSchemaMap {
    pub fn from_tools(tools: Option<&[JsonValue]>) -> Self {
        let mut map = HashMap::new();
        let Some(list) = tools else {
            return Self { tools: map };
        };
        for tool in list {
            let fn_obj = tool.get("function").unwrap_or(tool);
            let Some(name) = fn_obj.get("name").and_then(|v| v.as_str()) else {
                continue;
            };
            let mut param_map = HashMap::new();
            if let Some(params) = fn_obj.get("parameters") {
                let defs = params.get("$defs").or_else(|| params.get("definitions"));
                if let Some(props) = params.get("properties").and_then(|v| v.as_object()) {
                    for (p_name, p_schema) in props {
                        param_map.insert(p_name.clone(), parse_param_schema_type(p_schema, defs, 0));
                    }
                }
            }
            map.insert(name.to_string(), param_map);
        }
        Self { tools: map }
    }

    pub fn param_type(&self, tool_name: &str, param_name: &str) -> Option<&ParamSchemaType> {
        self.tools.get(tool_name)?.get(param_name)
    }
}

fn parse_param_schema_type(
    schema: &JsonValue,
    defs: Option<&JsonValue>,
    depth: usize,
) -> ParamSchemaType {
    if depth > 8 {
        return ParamSchemaType::Any;
    }
    if let Some(ref_str) = schema.get("$ref").and_then(|v| v.as_str()) {
        if let Some(defs_obj) = defs {
            if let Some(def_name) = ref_str.rsplit('/').next() {
                if let Some(target) = defs_obj.get(def_name) {
                    return parse_param_schema_type(target, defs, depth + 1);
                }
            }
        }
    }
    if let Some(t) = schema.get("type") {
        if let Some(s) = t.as_str() {
            return single_type_from_str(s);
        }
        if let Some(arr) = t.as_array() {
            let types: Vec<ParamSchemaType> = arr
                .iter()
                .filter_map(|v| v.as_str())
                .map(single_type_from_str)
                .collect();
            if types.len() == 1 {
                return types.into_iter().next().unwrap();
            } else if !types.is_empty() {
                return ParamSchemaType::Union(types);
            }
        }
    }
    if let Some(variants) = schema
        .get("anyOf")
        .or_else(|| schema.get("oneOf"))
        .and_then(|v| v.as_array())
    {
        let types: Vec<ParamSchemaType> = variants
            .iter()
            .map(|v| parse_param_schema_type(v, defs, depth + 1))
            .filter(|t| *t != ParamSchemaType::Any)
            .collect();
        if types.len() == 1 {
            return types.into_iter().next().unwrap();
        } else if !types.is_empty() {
            return ParamSchemaType::Union(types);
        }
    }
    ParamSchemaType::Any
}

fn single_type_from_str(s: &str) -> ParamSchemaType {
    match s {
        "string" => ParamSchemaType::String,
        "integer" => ParamSchemaType::Integer,
        "number" => ParamSchemaType::Number,
        "boolean" => ParamSchemaType::Boolean,
        "array" => ParamSchemaType::Array,
        "object" => ParamSchemaType::Object,
        "null" => ParamSchemaType::Null,
        _ => ParamSchemaType::Any,
    }
}

fn matches_schema_type(val: &JsonValue, ty: &ParamSchemaType) -> bool {
    match (val, ty) {
        (JsonValue::String(_), ParamSchemaType::String) => true,
        (JsonValue::Int(_), ParamSchemaType::Integer | ParamSchemaType::Number) => true,
        (JsonValue::Number(f), ParamSchemaType::Integer) => f.fract() == 0.0,
        (JsonValue::Number(_), ParamSchemaType::Number) => true,
        (JsonValue::Bool(_), ParamSchemaType::Boolean) => true,
        (JsonValue::Array(_), ParamSchemaType::Array) => true,
        (JsonValue::Object(_), ParamSchemaType::Object) => true,
        (JsonValue::Null, ParamSchemaType::Null) => true,
        (_, ParamSchemaType::Any) => true,
        (v, ParamSchemaType::Union(list)) => list.iter().any(|t| matches_schema_type(v, t)),
        _ => false,
    }
}

pub fn coerce_param_value(raw: &str, expected: Option<&ParamSchemaType>) -> JsonValue {
    match expected {
        Some(ParamSchemaType::String) => JsonValue::String(raw.to_string()),
        Some(ParamSchemaType::Integer) => {
            let trimmed = raw.trim();
            if let Ok(i) = trimmed.parse::<i64>() {
                JsonValue::Int(i)
            } else if let Ok(v @ (JsonValue::Int(_) | JsonValue::Number(_))) = parse_json(trimmed) {
                if let Some(i) = v.as_i64() {
                    JsonValue::Int(i)
                } else {
                    v
                }
            } else {
                JsonValue::String(raw.to_string())
            }
        }
        Some(ParamSchemaType::Number) => {
            let trimmed = raw.trim();
            if let Ok(v @ (JsonValue::Int(_) | JsonValue::Number(_))) = parse_json(trimmed) {
                v
            } else {
                JsonValue::String(raw.to_string())
            }
        }
        Some(ParamSchemaType::Boolean) => match raw.trim().to_ascii_lowercase().as_str() {
            "true" => JsonValue::Bool(true),
            "false" => JsonValue::Bool(false),
            _ => JsonValue::String(raw.to_string()),
        },
        Some(ParamSchemaType::Array) => {
            let trimmed = raw.trim();
            if let Ok(v @ JsonValue::Array(_)) = parse_json(trimmed) {
                v
            } else {
                JsonValue::String(raw.to_string())
            }
        }
        Some(ParamSchemaType::Object) => {
            let trimmed = raw.trim();
            if let Ok(v @ JsonValue::Object(_)) = parse_json(trimmed) {
                v
            } else {
                JsonValue::String(raw.to_string())
            }
        }
        Some(ParamSchemaType::Null) => {
            if raw.trim() == "null" {
                JsonValue::Null
            } else {
                JsonValue::String(raw.to_string())
            }
        }
        Some(ParamSchemaType::Union(types)) => {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                if let Ok(parsed) = parse_json(trimmed) {
                    // Prefer matching any non-string variant (e.g. boolean/array/integer/null).
                    if types
                        .iter()
                        .any(|t| *t != ParamSchemaType::String && matches_schema_type(&parsed, t))
                    {
                        return parsed;
                    }
                }
                if types.contains(&ParamSchemaType::Boolean) {
                    if trimmed.eq_ignore_ascii_case("true") {
                        return JsonValue::Bool(true);
                    }
                    if trimmed.eq_ignore_ascii_case("false") {
                        return JsonValue::Bool(false);
                    }
                }
            }
            JsonValue::String(raw.to_string())
        }
        Some(ParamSchemaType::Any) | None => {
            // Safe untyped coercion: parse booleans, null, JSON numbers, arrays, and objects;
            // keep all other text (including leading-zero IDs or strings) as JsonValue::String.
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return JsonValue::String(raw.to_string());
            }
            if let Ok(parsed) = parse_json(trimmed) {
                match parsed {
                    JsonValue::String(_) => JsonValue::String(raw.to_string()),
                    other => other,
                }
            } else {
                JsonValue::String(raw.to_string())
            }
        }
    }
}

// ============================================================================
// Parsed Tool Call & Incremental Streaming State Machine
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub index: usize,
    pub id: String,
    pub name: String,
    pub arguments: String,
}

impl ParsedToolCall {
    /// Formats this tool call as an OpenAI non-streaming `message.tool_calls` element.
    pub fn to_openai_message_json(&self) -> String {
        format!(
            r#"{{"id":"{}","type":"function","function":{{"name":"{}","arguments":"{}"}}}}"#,
            json_escape(&self.id),
            json_escape(&self.name),
            json_escape(&self.arguments)
        )
    }

    /// Formats this tool call as an OpenAI streaming `delta.tool_calls` element.
    pub fn to_openai_delta_json(&self) -> String {
        format!(
            r#"{{"index":{},"id":"{}","type":"function","function":{{"name":"{}","arguments":"{}"}}}}"#,
            self.index,
            json_escape(&self.id),
            json_escape(&self.name),
            json_escape(&self.arguments)
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamEvent {
    Reasoning(String),
    Content(String),
    ToolCall(ParsedToolCall),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedOutput {
    pub reasoning_content: Option<String>,
    pub content: String,
    pub tool_calls: Vec<ParsedToolCall>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserState {
    /// Used when prompt did NOT prefill `<think>\n`; detects an optional explicit `<think>`.
    Init,
    /// Inside `<think>...</think>`.
    Thinking { skip_leading_nl: bool },
    /// Immediately after `</think>`; skips template separator whitespace (`\n\n`).
    AfterThink,
    /// Normal assistant content; detects `<tool_call>`.
    Content,
    /// Inside `<tool_call>...</tool_call>`.
    InToolCall,
    /// Immediately after `</tool_call>`; skips whitespace between parallel tool calls.
    AfterToolCall,
}

const OPEN_THINK: &str = "<think>";
const CLOSE_THINK: &str = "</think>";
const OPEN_TOOL_CALL: &str = "<tool_call>";
const CLOSE_TOOL_CALL: &str = "</tool_call>";

pub struct Qwen38StreamParser<'a> {
    state: ParserState,
    buf: String,
    /// Held trailing `\r`/`\n` in Thinking so a newline immediately before `</think>` is dropped.
    pending_think_nl: String,
    /// Held trailing whitespace in Content so `\n\n` immediately before `<tool_call>` is dropped.
    pending_content_ws: String,
    /// Accumulator for the current `<tool_call>...</tool_call>` body.
    tool_buf: String,
    next_tool_index: usize,
    parse_tool_calls: bool,
    schemas: &'a ToolSchemaMap,
    call_id_prefix: String,
}

impl<'a> Qwen38StreamParser<'a> {
    pub fn new(
        starts_in_thinking: bool,
        schemas: &'a ToolSchemaMap,
        call_id_prefix: impl Into<String>,
    ) -> Self {
        Self {
            state: if starts_in_thinking {
                ParserState::Thinking {
                    skip_leading_nl: false,
                }
            } else {
                ParserState::Init
            },
            buf: String::new(),
            pending_think_nl: String::new(),
            pending_content_ws: String::new(),
            tool_buf: String::new(),
            next_tool_index: 0,
            parse_tool_calls: true,
            schemas,
            call_id_prefix: call_id_prefix.into(),
        }
    }

    pub fn with_parse_tool_calls(mut self, enabled: bool) -> Self {
        self.parse_tool_calls = enabled;
        self
    }

    pub fn push(&mut self, piece: &str, out: &mut Vec<StreamEvent>) {
        if piece.is_empty() {
            return;
        }
        self.buf.push_str(piece);
        self.pump(out, false);
    }

    pub fn finish(&mut self, out: &mut Vec<StreamEvent>) {
        self.pump(out, true);
    }

    fn emit_reasoning(out: &mut Vec<StreamEvent>, text: String) {
        if text.is_empty() {
            return;
        }
        if let Some(StreamEvent::Reasoning(prev)) = out.last_mut() {
            prev.push_str(&text);
        } else {
            out.push(StreamEvent::Reasoning(text));
        }
    }

    fn emit_content(out: &mut Vec<StreamEvent>, text: String) {
        if text.is_empty() {
            return;
        }
        if let Some(StreamEvent::Content(prev)) = out.last_mut() {
            prev.push_str(&text);
        } else {
            out.push(StreamEvent::Content(text));
        }
    }

    fn push_thinking_chunk(&mut self, chunk: &str, out: &mut Vec<StreamEvent>) {
        if chunk.is_empty() {
            return;
        }
        // Split off trailing \r / \n into pending_think_nl so newlines directly before `</think>`
        // are cleanly stripped while all other newlines stream immediately.
        let trimmed_end = chunk.trim_end_matches(|c| c == '\n' || c == '\r');
        let trailing = &chunk[trimmed_end.len()..];
        if !trimmed_end.is_empty() {
            if !self.pending_think_nl.is_empty() {
                let mut combined = std::mem::take(&mut self.pending_think_nl);
                combined.push_str(trimmed_end);
                Self::emit_reasoning(out, combined);
            } else {
                Self::emit_reasoning(out, trimmed_end.to_string());
            }
        }
        if !trailing.is_empty() {
            self.pending_think_nl.push_str(trailing);
        }
    }

    fn push_content_chunk(&mut self, chunk: &str, out: &mut Vec<StreamEvent>) {
        if chunk.is_empty() {
            return;
        }
        let trimmed_end = chunk.trim_end_matches(|c: char| c.is_ascii_whitespace());
        let trailing = &chunk[trimmed_end.len()..];
        if !trimmed_end.is_empty() {
            if !self.pending_content_ws.is_empty() {
                let mut combined = std::mem::take(&mut self.pending_content_ws);
                combined.push_str(trimmed_end);
                Self::emit_content(out, combined);
            } else {
                Self::emit_content(out, trimmed_end.to_string());
            }
        }
        if !trailing.is_empty() {
            self.pending_content_ws.push_str(trailing);
        }
    }

    fn pump(&mut self, out: &mut Vec<StreamEvent>, eof: bool) {
        loop {
            match self.state {
                ParserState::Init => {
                    if self.buf.starts_with(OPEN_THINK) {
                        self.buf.drain(..OPEN_THINK.len());
                        self.state = ParserState::Thinking {
                            skip_leading_nl: true,
                        };
                        continue;
                    }
                    if !eof && OPEN_THINK.starts_with(&self.buf) {
                        break;
                    }
                    self.state = ParserState::Content;
                    continue;
                }

                ParserState::Thinking {
                    mut skip_leading_nl,
                } => {
                    if skip_leading_nl && !self.buf.is_empty() {
                        if self.buf.starts_with("\r\n") {
                            self.buf.drain(..2);
                            skip_leading_nl = false;
                            self.state = ParserState::Thinking { skip_leading_nl };
                        } else if self.buf.starts_with('\n') {
                            self.buf.drain(..1);
                            skip_leading_nl = false;
                            self.state = ParserState::Thinking { skip_leading_nl };
                        } else if self.buf == "\r" && !eof {
                            break;
                        } else {
                            skip_leading_nl = false;
                            self.state = ParserState::Thinking { skip_leading_nl };
                        }
                    }

                    if self.buf.is_empty() {
                        if eof && !self.pending_think_nl.is_empty() {
                            let rem = std::mem::take(&mut self.pending_think_nl);
                            Self::emit_reasoning(out, rem);
                        }
                        break;
                    }

                    if let Some(lt_idx) = self.buf.find('<') {
                        if lt_idx > 0 {
                            let prefix: String = self.buf.drain(..lt_idx).collect();
                            self.push_thinking_chunk(&prefix, out);
                        }
                        // Now self.buf starts with '<'.
                        if self.buf.starts_with(CLOSE_THINK) {
                            self.buf.drain(..CLOSE_THINK.len());
                            self.pending_think_nl.clear();
                            self.state = ParserState::AfterThink;
                            continue;
                        }
                        if self.parse_tool_calls && self.buf.starts_with(OPEN_TOOL_CALL) {
                            // Model jumped directly from reasoning to <tool_call> without </think>.
                            self.buf.drain(..OPEN_TOOL_CALL.len());
                            self.pending_think_nl.clear();
                            self.tool_buf.clear();
                            self.state = ParserState::InToolCall;
                            continue;
                        }
                        if !eof
                            && (CLOSE_THINK.starts_with(&self.buf)
                                || (self.parse_tool_calls && OPEN_TOOL_CALL.starts_with(&self.buf)))
                        {
                            break;
                        }
                        // Literal '<' inside reasoning (e.g. `a < b` or `<html>`).
                        self.buf.drain(..1);
                        self.push_thinking_chunk("<", out);
                        continue;
                    } else {
                        let chunk = std::mem::take(&mut self.buf);
                        self.push_thinking_chunk(&chunk, out);
                        if eof && !self.pending_think_nl.is_empty() {
                            let rem = std::mem::take(&mut self.pending_think_nl);
                            Self::emit_reasoning(out, rem);
                        }
                        break;
                    }
                }

                ParserState::AfterThink => {
                    let ws_len = self
                        .buf
                        .find(|c: char| !c.is_ascii_whitespace())
                        .unwrap_or(self.buf.len());
                    if ws_len > 0 {
                        self.buf.drain(..ws_len);
                    }
                    if self.buf.is_empty() {
                        break;
                    }
                    self.state = ParserState::Content;
                    continue;
                }

                ParserState::Content => {
                    if self.buf.is_empty() {
                        if eof && !self.pending_content_ws.is_empty() {
                            let rem = std::mem::take(&mut self.pending_content_ws);
                            Self::emit_content(out, rem);
                        }
                        break;
                    }

                    if !self.parse_tool_calls {
                        let chunk = std::mem::take(&mut self.buf);
                        Self::emit_content(out, chunk);
                        break;
                    }

                    if let Some(lt_idx) = self.buf.find('<') {
                        if lt_idx > 0 {
                            let prefix: String = self.buf.drain(..lt_idx).collect();
                            self.push_content_chunk(&prefix, out);
                        }
                        // Now self.buf starts with '<'.
                        if self.buf.starts_with(OPEN_TOOL_CALL) {
                            self.buf.drain(..OPEN_TOOL_CALL.len());
                            self.pending_content_ws.clear();
                            self.tool_buf.clear();
                            self.state = ParserState::InToolCall;
                            continue;
                        }
                        if !eof && OPEN_TOOL_CALL.starts_with(&self.buf) {
                            break;
                        }
                        self.buf.drain(..1);
                        self.push_content_chunk("<", out);
                        continue;
                    } else {
                        let chunk = std::mem::take(&mut self.buf);
                        self.push_content_chunk(&chunk, out);
                        if eof && !self.pending_content_ws.is_empty() {
                            let rem = std::mem::take(&mut self.pending_content_ws);
                            Self::emit_content(out, rem);
                        }
                        break;
                    }
                }

                ParserState::InToolCall => {
                    if !self.buf.is_empty() {
                        self.tool_buf.push_str(&self.buf);
                        self.buf.clear();
                    }
                    if let Some(close_idx) = self.tool_buf.find(CLOSE_TOOL_CALL) {
                        let body = self.tool_buf[..close_idx].to_string();
                        let rest = self.tool_buf[close_idx + CLOSE_TOOL_CALL.len()..].to_string();
                        self.tool_buf.clear();
                        self.buf.push_str(&rest);

                        let parsed = parse_tool_call_body(
                            &body,
                            self.schemas,
                            &self.call_id_prefix,
                            &mut self.next_tool_index,
                        );
                        if parsed.is_empty() {
                            // Unparseable block; preserve raw text rather than silently losing it.
                            let raw = format!("{}{}{}", OPEN_TOOL_CALL, body, CLOSE_TOOL_CALL);
                            Self::emit_content(out, raw);
                        } else {
                            for tc in parsed {
                                out.push(StreamEvent::ToolCall(tc));
                            }
                        }
                        self.state = ParserState::AfterToolCall;
                        continue;
                    }
                    if eof {
                        // Model stopped inside <tool_call> without </tool_call>.
                        // If a complete </function> or valid JSON object is present, recover it;
                        // otherwise surface the truncated raw text as content.
                        let body = std::mem::take(&mut self.tool_buf);
                        let can_recover = body.contains("</function>")
                            || parse_json(body.trim())
                                .map(|v| matches!(v, JsonValue::Object(_) | JsonValue::Array(_)))
                                .unwrap_or(false);
                        if can_recover {
                            let parsed = parse_tool_call_body(
                                &body,
                                self.schemas,
                                &self.call_id_prefix,
                                &mut self.next_tool_index,
                            );
                            if !parsed.is_empty() {
                                for tc in parsed {
                                    out.push(StreamEvent::ToolCall(tc));
                                }
                                break;
                            }
                        }
                        if !body.is_empty() {
                            let raw = format!("{}{}", OPEN_TOOL_CALL, body);
                            Self::emit_content(out, raw);
                        }
                    }
                    break;
                }

                ParserState::AfterToolCall => {
                    let ws_len = self
                        .buf
                        .find(|c: char| !c.is_ascii_whitespace())
                        .unwrap_or(self.buf.len());
                    if ws_len > 0 {
                        self.buf.drain(..ws_len);
                    }
                    if self.buf.is_empty() {
                        break;
                    }
                    self.state = ParserState::Content;
                    continue;
                }
            }
        }
    }
}

/// Parses a complete model output using the exact same `Qwen38StreamParser` state machine.
pub fn parse_complete_output(
    text: &str,
    starts_in_thinking: bool,
    schemas: &ToolSchemaMap,
    call_id_prefix: &str,
) -> ParsedOutput {
    parse_complete_output_with_tools(text, starts_in_thinking, true, schemas, call_id_prefix)
}

pub fn parse_complete_output_with_tools(
    text: &str,
    starts_in_thinking: bool,
    parse_tool_calls: bool,
    schemas: &ToolSchemaMap,
    call_id_prefix: &str,
) -> ParsedOutput {
    let mut parser = Qwen38StreamParser::new(starts_in_thinking, schemas, call_id_prefix)
        .with_parse_tool_calls(parse_tool_calls);
    let mut events = Vec::new();
    parser.push(text, &mut events);
    parser.finish(&mut events);

    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_calls = Vec::new();
    for ev in events {
        match ev {
            StreamEvent::Reasoning(r) => reasoning.push_str(&r),
            StreamEvent::Content(c) => content.push_str(&c),
            StreamEvent::ToolCall(tc) => tool_calls.push(tc),
        }
    }
    ParsedOutput {
        reasoning_content: if reasoning.is_empty() {
            None
        } else {
            Some(reasoning)
        },
        content,
        tool_calls,
    }
}

/// Parses the body inside `<tool_call>...</tool_call>`, supporting:
/// 1. Native Qwen3.8 XML: `<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>`
/// 2. Fallback JSON: `{"name": "NAME", "arguments": {...}}` (or JSON array thereof)
pub fn parse_tool_call_body(
    body: &str,
    schemas: &ToolSchemaMap,
    call_id_prefix: &str,
    next_index: &mut usize,
) -> Vec<ParsedToolCall> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    // 1. Native Qwen3.8 XML format.
    if trimmed.contains("<function=") {
        let mut results = Vec::new();
        let mut rest = trimmed;
        while let Some(fn_start) = rest.find("<function=") {
            let after_open = &rest[fn_start + "<function=".len()..];
            let Some(gt_idx) = after_open.find('>') else {
                break;
            };
            let fn_name = after_open[..gt_idx].trim();
            if fn_name.is_empty() {
                rest = &after_open[gt_idx + 1..];
                continue;
            }
            let after_name = &after_open[gt_idx + 1..];
            let (fn_body, remaining) = if let Some(fn_end) = find_function_close(after_name) {
                (&after_name[..fn_end], &after_name[fn_end + "</function>".len()..])
            } else {
                (after_name, "")
            };

            let args_entries = parse_xml_parameters(fn_body, fn_name, schemas);
            let args_json = JsonValue::Object(args_entries).to_json_string();

            let idx = *next_index;
            *next_index += 1;
            results.push(ParsedToolCall {
                index: idx,
                id: format!("{}_{}", call_id_prefix, idx),
                name: fn_name.to_string(),
                arguments: args_json,
            });
            rest = remaining;
        }
        if !results.is_empty() {
            return results;
        }
    }

    // 2. Fallback JSON format: {"name": "...", "arguments": {...}} or [...]
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        if let Ok(val) = parse_json(trimmed) {
            let mut results = Vec::new();
            match val {
                JsonValue::Object(_) => {
                    if let Some(tc) =
                        json_obj_to_tool_call(&val, call_id_prefix, next_index)
                    {
                        results.push(tc);
                    }
                }
                JsonValue::Array(items) => {
                    for item in &items {
                        if let Some(tc) =
                            json_obj_to_tool_call(item, call_id_prefix, next_index)
                        {
                            results.push(tc);
                        }
                    }
                }
                _ => {}
            }
            return results;
        }
    }

    Vec::new()
}

fn find_function_close(s: &str) -> Option<usize> {
    // Prefer the last `</function>` if nested literal `</function>` appeared inside a code param,
    // unless another `<function=` follows it.
    let mut search_from = 0usize;
    let mut last_candidate = None;
    while let Some(rel) = s[search_from..].find("</function>") {
        let abs = search_from + rel;
        let after = s[abs + "</function>".len()..].trim_start();
        if after.is_empty() || after.starts_with("<function=") {
            return Some(abs);
        }
        last_candidate = Some(abs);
        search_from = abs + "</function>".len();
    }
    last_candidate
}

fn parse_xml_parameters(
    fn_body: &str,
    fn_name: &str,
    schemas: &ToolSchemaMap,
) -> Vec<(String, JsonValue)> {
    let mut entries = Vec::new();
    let mut rest = fn_body;

    while let Some(p_start) = rest.find("<parameter=") {
        let after_open = &rest[p_start + "<parameter=".len()..];
        let Some(gt_idx) = after_open.find('>') else {
            break;
        };
        let param_name = after_open[..gt_idx].trim();
        let after_tag = &after_open[gt_idx + 1..];

        // Strip at most ONE leading template newline after `<parameter=KEY>`.
        let val_start = after_tag
            .strip_prefix("\r\n")
            .or_else(|| after_tag.strip_prefix('\n'))
            .unwrap_or(after_tag);

        let Some((close_idx, next_rest)) = find_parameter_close(val_start) else {
            break;
        };
        let raw_slice = &val_start[..close_idx];

        // Strip at most ONE trailing template newline before `</parameter>`.
        let raw_val = raw_slice
            .strip_suffix("\r\n")
            .or_else(|| raw_slice.strip_suffix('\n'))
            .unwrap_or(raw_slice);

        if !param_name.is_empty() {
            let expected = schemas.param_type(fn_name, param_name);
            let coerced = coerce_param_value(raw_val, expected);
            entries.push((param_name.to_string(), coerced));
        }

        rest = next_rest;
    }

    entries
}

/// Finds the closing `</parameter>` for a parameter value, preferring a `</parameter>`
/// immediately followed (ignoring whitespace) by `<parameter=` or end-of-function-body
/// so code literals containing `"</parameter>"` do not prematurely split a parameter.
fn find_parameter_close(s: &str) -> Option<(usize, &str)> {
    const TAG: &str = "</parameter>";
    let mut search_from = 0usize;
    let mut first_match: Option<usize> = None;

    while let Some(rel) = s[search_from..].find(TAG) {
        let abs = search_from + rel;
        if first_match.is_none() {
            first_match = Some(abs);
        }
        let after = &s[abs + TAG.len()..];
        let after_ws = after.trim_start();
        if after_ws.is_empty() || after_ws.starts_with("<parameter=") {
            return Some((abs, after));
        }
        search_from = abs + TAG.len();
    }

    first_match.map(|abs| (abs, &s[abs + TAG.len()..]))
}

fn json_obj_to_tool_call(
    obj: &JsonValue,
    call_id_prefix: &str,
    next_index: &mut usize,
) -> Option<ParsedToolCall> {
    let fn_obj = obj.get("function").unwrap_or(obj);
    let name = fn_obj.get("name").and_then(|v| v.as_str())?;
    if name.is_empty() {
        return None;
    }
    let arguments = match fn_obj.get("arguments") {
        Some(JsonValue::String(s)) => {
            let t = s.trim();
            if t.is_empty() {
                "{}".to_string()
            } else if let Ok(v) = parse_json(t) {
                v.to_json_string()
            } else {
                s.clone()
            }
        }
        Some(JsonValue::Null) | None => "{}".to_string(),
        Some(other) => other.to_json_string(),
    };
    let idx = *next_index;
    *next_index += 1;
    Some(ParsedToolCall {
        index: idx,
        id: format!("{}_{}", call_id_prefix, idx),
        name: name.to_string(),
        arguments,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_hermes_tools() -> Vec<JsonValue> {
        let raw = r#"[
          {
            "type": "function",
            "function": {
              "name": "read_file",
              "description": "Read a file with line numbers.",
              "parameters": {
                "type": "object",
                "properties": {
                  "path": {"type": "string"},
                  "offset": {"type": "integer"},
                  "limit": {"type": "integer"}
                },
                "required": ["path"]
              }
            }
          },
          {
            "type": "function",
            "function": {
              "name": "write_file",
              "description": "Write file content.",
              "parameters": {
                "type": "object",
                "properties": {
                  "path": {"type": "string"},
                  "content": {"type": "string"}
                },
                "required": ["path", "content"]
              }
            }
          },
          {
            "type": "function",
            "function": {
              "name": "patch",
              "description": "Find and replace.",
              "parameters": {
                "type": "object",
                "properties": {
                  "path": {"type": "string"},
                  "old_string": {"type": "string"},
                  "new_string": {"type": "string"},
                  "replace_all": {"type": "boolean"}
                },
                "required": ["path", "old_string", "new_string"]
              }
            }
          },
          {
            "type": "function",
            "function": {
              "name": "terminal",
              "description": "Run shell command.",
              "parameters": {
                "type": "object",
                "properties": {
                  "command": {"type": "string"},
                  "background": {"type": "boolean"},
                  "timeout": {"type": "integer"},
                  "notify": {"anyOf": [{"type": "boolean"}, {"type": "array", "items": {"type": "string"}}]}
                },
                "required": ["command"]
              }
            }
          }
        ]"#;
        parse_json(raw).unwrap().as_array().unwrap().to_vec()
    }

    #[test]
    fn test_qwen38_prompt_rendering_tools_and_grouped_tool_responses() {
        let tools = sample_hermes_tools();
        let messages = parse_json(
            r#"[
              {"role": "system", "content": "You are Hermes Agent."},
              {"role": "developer", "content": "Always verify tests."},
              {"role": "user", "content": [{"type": "text", "text": "Inspect a.py and b.py"}]},
              {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Let's read both files in parallel.",
                "tool_calls": [
                  {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"/workspace/a.py\",\"offset\":1,\"limit\":50}"}},
                  {"id": "call_2", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"/workspace/b.py\"}"}}
                ]
              },
              {"role": "tool", "tool_call_id": "call_1", "content": "1|def a(): return 1"},
              {"role": "tool", "tool_call_id": "call_2", "content": "1|def b(): return 2"}
            ]"#,
        )
        .unwrap();

        let opts = ChatRenderOptions {
            reasoning_effort: ReasoningEffort::XHigh,
            enable_thinking: None,
            preserve_thinking: Some(true),
            tool_choice: ToolChoice::Auto,
            add_vision_id: false,
        };
        let rendered =
            render_qwen38_chat_prompt(messages.as_array().unwrap(), Some(&tools), &opts).unwrap();
        assert!(rendered.starts_in_thinking);

        let p = &rendered.prompt;
        assert!(p.starts_with("<|im_start|>system\nReasoning effort is set to xhigh."));
        assert!(p.contains("# Tools\n\nYou have access to the following functions:\n\n<tools>\n"));
        assert!(p.contains("</tools>\n\nIf you choose to call a function ONLY reply in the following format"));
        assert!(p.contains("\n\nYou are Hermes Agent.\nAlways verify tests.<|im_end|>\n"));
        assert!(p.contains("<|im_start|>user\nInspect a.py and b.py<|im_end|>\n"));
        assert!(p.contains(
            "<|im_start|>assistant\n<think>\nLet's read both files in parallel.\n</think>\n\n<tool_call>\n<function=read_file>\n<parameter=path>\n/workspace/a.py\n</parameter>\n<parameter=offset>\n1\n</parameter>\n<parameter=limit>\n50\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=read_file>\n<parameter=path>\n/workspace/b.py\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
        ));
        // Consecutive tool messages MUST be grouped into a single <|im_start|>user ... <|im_end|> turn!
        assert!(p.contains(
            "<|im_start|>user\n<tool_response>\n1|def a(): return 1\n</tool_response>\n<tool_response>\n1|def b(): return 2\n</tool_response><|im_end|>\n"
        ));
        assert!(p.ends_with("<|im_start|>assistant\n<think>\n"));
    }

    #[test]
    fn test_prefix_stability_across_multi_turn_agentic_loop() {
        let tools = sample_hermes_tools();
        let schemas = ToolSchemaMap::from_tools(Some(&tools));
        let opts = ChatRenderOptions {
            reasoning_effort: ReasoningEffort::Medium,
            enable_thinking: Some(true),
            preserve_thinking: Some(true),
            tool_choice: ToolChoice::Auto,
            add_vision_id: false,
        };

        // Turn 1 prompt
        let msgs_t1 = parse_json(
            r#"[
              {"role": "system", "content": "You are Hermes."},
              {"role": "user", "content": "Fix windows.py"}
            ]"#,
        )
        .unwrap();
        let r1 = render_qwen38_chat_prompt(msgs_t1.as_array().unwrap(), Some(&tools), &opts).unwrap();

        // Simulated exact raw model output on Turn 1 (starts after `<think>\n`).
        let raw_gen_t1 = "Let's inspect the directory.\n</think>\n\n<tool_call>\n<function=terminal>\n<parameter=command>\nls -la /workspace\n</parameter>\n<parameter=timeout>\n60\n</parameter>\n</function>\n</tool_call>";
        let parsed_t1 = parse_complete_output(raw_gen_t1, r1.starts_in_thinking, &schemas, "call_1");
        assert_eq!(parsed_t1.reasoning_content.as_deref(), Some("Let's inspect the directory."));
        assert_eq!(parsed_t1.content, "");
        assert_eq!(parsed_t1.tool_calls.len(), 1);
        assert_eq!(parsed_t1.tool_calls[0].name, "terminal");
        assert_eq!(
            parsed_t1.tool_calls[0].arguments,
            r#"{"command":"ls -la /workspace","timeout":60}"#
        );

        // Turn 2 sends Turn 1's parsed assistant message + tool response back!
        let msgs_t2 = JsonValue::Array(vec![
            msgs_t1.as_array().unwrap()[0].clone(),
            msgs_t1.as_array().unwrap()[1].clone(),
            JsonValue::Object(vec![
                ("role".into(), JsonValue::String("assistant".into())),
                ("content".into(), JsonValue::String(parsed_t1.content.clone())),
                (
                    "reasoning_content".into(),
                    JsonValue::String(parsed_t1.reasoning_content.clone().unwrap()),
                ),
                (
                    "tool_calls".into(),
                    JsonValue::Array(vec![JsonValue::Object(vec![
                        ("id".into(), JsonValue::String(parsed_t1.tool_calls[0].id.clone())),
                        ("type".into(), JsonValue::String("function".into())),
                        (
                            "function".into(),
                            JsonValue::Object(vec![
                                ("name".into(), JsonValue::String(parsed_t1.tool_calls[0].name.clone())),
                                (
                                    "arguments".into(),
                                    JsonValue::String(parsed_t1.tool_calls[0].arguments.clone()),
                                ),
                            ]),
                        ),
                    ])]),
                ),
            ]),
            JsonValue::Object(vec![
                ("role".into(), JsonValue::String("tool".into())),
                ("tool_call_id".into(), JsonValue::String(parsed_t1.tool_calls[0].id.clone())),
                ("content".into(), JsonValue::String("README.md\nwindows.py".into())),
            ]),
        ]);
        let r2 = render_qwen38_chat_prompt(msgs_t2.as_array().unwrap(), Some(&tools), &opts).unwrap();

        // CRITICAL PREFIX CACHE INVARIANT:
        // Turn 2's prompt MUST start with Turn 1's EXACT prompt + Turn 1's EXACT generated text + `<|im_end|>\n`!
        let expected_prefix = format!("{}{}<|im_end|>\n", r1.prompt, raw_gen_t1);
        assert!(
            r2.prompt.starts_with(&expected_prefix),
            "Turn 2 prompt diverged from Turn 1 prefix!\nExpected prefix:\n{}\nActual start:\n{}",
            expected_prefix,
            &r2.prompt[..r2.prompt.len().min(expected_prefix.len() + 40)]
        );
    }

    #[test]
    fn test_streaming_char_by_char_matches_batch_parallel_xml_tool_calls() {
        let tools = sample_hermes_tools();
        let schemas = ToolSchemaMap::from_tools(Some(&tools));

        let raw = concat!(
            "Checking if x < 10 and reading both files.\n",
            "</think>\n\n",
            "I will inspect both files and update code.\n\n",
            "<tool_call>\n",
            "<function=patch>\n",
            "<parameter=path>\n",
            "/workspace/windows.py\n",
            "</parameter>\n",
            "<parameter=old_string>\n",
            "    if a < b:\n        return \"</parameter>\"\n",
            "</parameter>\n",
            "<parameter=new_string>\n",
            "    if a <= b:\n        return \"ok\"\n",
            "</parameter>\n",
            "<parameter=replace_all>\n",
            "true\n",
            "</parameter>\n",
            "</function>\n",
            "</tool_call>\n",
            "<tool_call>\n",
            "<function=write_file>\n",
            "<parameter=path>\n",
            "/workspace/num.txt\n",
            "</parameter>\n",
            "<parameter=content>\n",
            "12345\n",
            "</parameter>\n",
            "</function>\n",
            "</tool_call>\n",
            "<tool_call>\n",
            "<function=terminal>\n",
            "<parameter=command>\n",
            "pytest -q\n",
            "</parameter>\n",
            "<parameter=notify>\n",
            "[\"done\"]\n",
            "</parameter>\n",
            "</function>\n",
            "</tool_call>"
        );

        let batch = parse_complete_output(raw, true, &schemas, "call_test");

        // Feed 1 UTF-8 char at a time to stress EVERY tag-boundary split.
        let mut parser = Qwen38StreamParser::new(true, &schemas, "call_test");
        let mut stream_events = Vec::new();
        let mut reasoning_chunks = 0usize;
        let mut content_chunks = 0usize;
        for ch in raw.chars() {
            let mut s = [0u8; 4];
            let piece = ch.encode_utf8(&mut s);
            let mut step = Vec::new();
            parser.push(piece, &mut step);
            for ev in step {
                match &ev {
                    StreamEvent::Reasoning(_) => reasoning_chunks += 1,
                    StreamEvent::Content(_) => content_chunks += 1,
                    StreamEvent::ToolCall(_) => {}
                }
                stream_events.push(ev);
            }
        }
        parser.finish(&mut stream_events);

        // Verify incremental streaming actually emitted multiple chunks (not dumped at end).
        assert!(reasoning_chunks > 10, "reasoning should stream incrementally");
        assert!(content_chunks > 10, "content should stream incrementally");

        let mut s_reasoning = String::new();
        let mut s_content = String::new();
        let mut s_tools = Vec::new();
        for ev in stream_events {
            match ev {
                StreamEvent::Reasoning(r) => s_reasoning.push_str(&r),
                StreamEvent::Content(c) => s_content.push_str(&c),
                StreamEvent::ToolCall(tc) => s_tools.push(tc),
            }
        }

        assert_eq!(Some(s_reasoning), batch.reasoning_content);
        assert_eq!(s_content, batch.content);
        assert_eq!(s_tools, batch.tool_calls);

        assert_eq!(
            batch.reasoning_content.as_deref(),
            Some("Checking if x < 10 and reading both files.")
        );
        assert_eq!(batch.content, "I will inspect both files and update code.");
        assert_eq!(batch.tool_calls.len(), 3);

        // Tool 0: patch — indentation preserved, embedded "</parameter>" survived, bool coerced!
        let tc0 = parse_json(&batch.tool_calls[0].arguments).unwrap();
        assert_eq!(batch.tool_calls[0].index, 0);
        assert_eq!(batch.tool_calls[0].name, "patch");
        assert_eq!(
            tc0.get("old_string").unwrap().as_str().unwrap(),
            "    if a < b:\n        return \"</parameter>\""
        );
        assert_eq!(tc0.get("replace_all"), Some(&JsonValue::Bool(true)));

        // Tool 1: write_file — numeric string "12345" MUST remain a JSON String because schema says string!
        let tc1 = parse_json(&batch.tool_calls[1].arguments).unwrap();
        assert_eq!(batch.tool_calls[1].index, 1);
        assert_eq!(tc1.get("content"), Some(&JsonValue::String("12345".into())));

        // Tool 2: terminal — anyOf [boolean, array<string>] coerced to JSON array!
        let tc2 = parse_json(&batch.tool_calls[2].arguments).unwrap();
        assert_eq!(batch.tool_calls[2].index, 2);
        assert_eq!(
            tc2.get("notify"),
            Some(&JsonValue::Array(vec![JsonValue::String("done".into())]))
        );
    }

    #[test]
    fn test_fallback_json_tool_call_and_explicit_think_tag() {
        let schemas = ToolSchemaMap::default();
        let sample = "<think>\nstep 1\n</think>\nAnswer<tool_call>{\"name\":\"exec\",\"arguments\":{\"cmd\":\"ls\",\"count\":3}}</tool_call>";
        let parsed = parse_complete_output(sample, false, &schemas, "call_fb");
        assert_eq!(parsed.reasoning_content.as_deref(), Some("step 1"));
        assert_eq!(parsed.content, "Answer");
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "exec");
        assert_eq!(parsed.tool_calls[0].arguments, r#"{"cmd":"ls","count":3}"#);
    }

    #[test]
    fn test_enable_thinking_false_and_tool_choice_modes() {
        let tools = sample_hermes_tools();
        let msgs = parse_json(r#"[{"role":"user","content":"Hello"}]"#).unwrap();

        // enable_thinking = false + tool_choice = none
        let opts_none = ChatRenderOptions {
            reasoning_effort: ReasoningEffort::XHigh,
            enable_thinking: Some(false),
            preserve_thinking: Some(true),
            tool_choice: ToolChoice::None,
            add_vision_id: false,
        };
        let r_none =
            render_qwen38_chat_prompt(msgs.as_array().unwrap(), Some(&tools), &opts_none).unwrap();
        assert!(!r_none.starts_in_thinking);
        assert!(!r_none.prompt.contains("# Tools"));
        assert!(r_none.prompt.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));

        // tool_choice = named("read_file")
        let opts_named = ChatRenderOptions {
            reasoning_effort: ReasoningEffort::Low,
            enable_thinking: Some(true),
            preserve_thinking: Some(true),
            tool_choice: ToolChoice::Named("read_file".into()),
            add_vision_id: false,
        };
        let r_named =
            render_qwen38_chat_prompt(msgs.as_array().unwrap(), Some(&tools), &opts_named).unwrap();
        assert!(r_named.starts_in_thinking);
        assert!(r_named.prompt.contains("Reasoning effort is set to low."));
        assert!(r_named.prompt.contains("\"name\": \"read_file\""));
        assert!(!r_named.prompt.contains("\"name\": \"terminal\""));
        assert!(r_named.prompt.contains("You MUST call the function `read_file`"));
    }

    #[test]
    fn test_reasoning_jumping_straight_to_tool_call_without_close_think() {
        let schemas = ToolSchemaMap::default();
        let sample = "Need to list files.\n<tool_call>\n<function=terminal>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>";
        let parsed = parse_complete_output(sample, true, &schemas, "call_notk");
        assert_eq!(parsed.reasoning_content.as_deref(), Some("Need to list files."));
        assert_eq!(parsed.content, "");
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "terminal");
        assert_eq!(parsed.tool_calls[0].arguments, r#"{"command":"ls"}"#);
    }

    #[test]
    fn test_preserve_thinking_false_across_multiple_user_turns() {
        let messages = parse_json(
            r#"[
              {"role": "user", "content": "First question"},
              {"role": "assistant", "reasoning_content": "Old secret reasoning", "content": "First answer"},
              {"role": "user", "content": "Second question"},
              {"role": "assistant", "reasoning_content": "Current turn reasoning", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"a.py\"}"}}
              ]},
              {"role": "tool", "tool_call_id": "c1", "content": "1|x = 1"}
            ]"#,
        )
        .unwrap();
        let opts = ChatRenderOptions {
            reasoning_effort: ReasoningEffort::Medium,
            enable_thinking: Some(true),
            preserve_thinking: Some(false),
            tool_choice: ToolChoice::Auto,
            add_vision_id: false,
        };
        let rendered =
            render_qwen38_chat_prompt(messages.as_array().unwrap(), None, &opts).unwrap();
        // Assistant before last_query_index drops <think>, assistant after last_query_index keeps <think>.
        assert!(!rendered.prompt.contains("Old secret reasoning"));
        assert!(rendered.prompt.contains("<|im_start|>assistant\nFirst answer<|im_end|>\n"));
        assert!(rendered
            .prompt
            .contains("<|im_start|>assistant\n<think>\nCurrent turn reasoning\n</think>\n\n<tool_call>"));
    }

    #[test]
    fn test_tools_disabled_preserves_literal_tool_call_in_prose() {
        let schemas = ToolSchemaMap::default();
        let raw = "Explaining XML format.\n</think>\n\nUse <tool_call>\n<function=foo>\n</function>\n</tool_call> in docs.";
        let parsed = parse_complete_output_with_tools(raw, true, false, &schemas, "call_off");
        assert_eq!(parsed.reasoning_content.as_deref(), Some("Explaining XML format."));
        assert!(parsed.tool_calls.is_empty());
        assert_eq!(
            parsed.content,
            "Use <tool_call>\n<function=foo>\n</function>\n</tool_call> in docs."
        );
    }

    #[test]
    fn test_empty_parameter_value_and_truncated_tool_call_handling() {
        let tools = sample_hermes_tools();
        let schemas = ToolSchemaMap::from_tools(Some(&tools));

        // Empty new_string parameter in patch (delete text) + missing closing </tool_call> at EOF.
        let raw = "Deleting block.\n</think>\n\n<tool_call>\n<function=patch>\n<parameter=path>\n/a.py\n</parameter>\n<parameter=old_string>\nfoo\n</parameter>\n<parameter=new_string>\n\n</parameter>\n</function>";
        let parsed = parse_complete_output(raw, true, &schemas, "call_empty");
        assert_eq!(parsed.tool_calls.len(), 1);
        let args = parse_json(&parsed.tool_calls[0].arguments).unwrap();
        assert_eq!(args.get("new_string"), Some(&JsonValue::String(String::new())));

        // Incomplete truncated tool call (hit max_tokens mid-argument) stays as content, not broken JSON.
        let truncated = "Thinking.\n</think>\n\n<tool_call>\n<function=write_file>\n<parameter=content>\npartial";
        let parsed_trunc = parse_complete_output(truncated, true, &schemas, "call_trunc");
        assert!(parsed_trunc.tool_calls.is_empty());
        assert!(parsed_trunc.content.starts_with("<tool_call>"));
    }
}
