//! Pure OpenAI <-> Anthropic Messages API translation (no HTTP, no gateway wiring).
//!
//! Everything here is deterministic and side-effect free (the only clock read is
//! `from_response`, which has a `_at` variant taking `created`). The gateway (or any
//! other caller) is expected to:
//!
//! 1. build the upstream body with [`to_request`] / [`to_request_with`],
//! 2. send it with the headers from [`request_headers`] to `POST /v1/messages`,
//! 3. translate the answer with [`from_response`], feed an SSE body through a
//!    [`StreamTranslator`], or map an error with [`translate_error`].
//!
//! Limitations are listed in ARCHITECTURE.md ("Anthropic adapter") and on each function.
use bytes::Bytes;
use serde_json::{Map, Value, json};
use std::collections::HashMap;

/// `anthropic-version` header value sent on every request.
pub const ANTHROPIC_VERSION: &str = "2023-06-01";

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TranslateError {
    /// The OpenAI request is malformed (the client should get a 400).
    #[error("invalid request: {0}")]
    Invalid(String),
    /// The request uses a feature this adapter cannot express (the client should get a 400).
    #[error("unsupported: {0}")]
    Unsupported(String),
}

fn invalid<T>(m: impl Into<String>) -> Result<T, TranslateError> {
    Err(TranslateError::Invalid(m.into()))
}
fn unsupported<T>(m: impl Into<String>) -> Result<T, TranslateError> {
    Err(TranslateError::Unsupported(m.into()))
}

/// How `reasoning_effort` is expressed upstream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ThinkingMode {
    /// `thinking: {"type":"enabled","budget_tokens":N}` (legacy "extended thinking"; Anthropic
    /// documents it as deprecated and newer models reject it with a 400).
    #[default]
    Budget,
    /// `thinking: {"type":"adaptive"}` plus `output_config.effort` (newer models).
    Adaptive,
    /// Ignore `reasoning_effort` entirely.
    Off,
}

#[derive(Debug, Clone)]
pub struct Options {
    /// `max_tokens` used when the client sent neither `max_tokens` nor `max_completion_tokens`.
    pub default_max_tokens: u32,
    pub thinking: ThinkingMode,
    /// `budget_tokens` for `reasoning_effort` low / medium / high (Budget mode). Anthropic's
    /// minimum is 1024.
    pub budget_low: u32,
    pub budget_medium: u32,
    pub budget_high: u32,
}

impl Default for Options {
    fn default() -> Self {
        Self { default_max_tokens: 4096, thinking: ThinkingMode::Budget, budget_low: 1024, budget_medium: 4096, budget_high: 16384 }
    }
}

const MIN_BUDGET: u64 = 1024;

/// Headers for `POST https://api.anthropic.com/v1/messages`. `beta` entries are trimmed,
/// de-duplicated and joined with commas into one `anthropic-beta` header (omitted when empty).
pub fn request_headers(api_key: &str, beta: &[String]) -> Vec<(String, String)> {
    let mut h = vec![
        ("x-api-key".to_string(), api_key.to_string()),
        ("anthropic-version".to_string(), ANTHROPIC_VERSION.to_string()),
        ("content-type".to_string(), "application/json".to_string()),
    ];
    let mut seen: Vec<&str> = Vec::new();
    for b in beta {
        let b = b.trim();
        if !b.is_empty() && !seen.contains(&b) {
            seen.push(b);
        }
    }
    if !seen.is_empty() {
        h.push(("anthropic-beta".to_string(), seen.join(",")));
    }
    h
}

// ---------------------------------------------------------------------------------------------
// Request: OpenAI chat.completions -> Anthropic messages
// ---------------------------------------------------------------------------------------------

/// [`to_request_with`] with default [`Options`].
pub fn to_request(openai: &Value, upstream_model: &str) -> Result<Value, TranslateError> {
    to_request_with(openai, upstream_model, &Options::default())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    User,
    Assistant,
}

fn copy_cache_control(from: &Value, to: &mut Value) {
    if let Some(cc) = from.get("cache_control") {
        if cc.is_object() {
            to["cache_control"] = cc.clone();
        }
    }
}

fn parse_image(url: &str) -> Result<Value, TranslateError> {
    if let Some(rest) = url.strip_prefix("data:") {
        let (meta, data) = match rest.split_once(',') {
            Some(x) => x,
            None => return invalid("malformed data: URL in image_url"),
        };
        let mut it = meta.split(';');
        let media = it.next().unwrap_or("");
        if !it.any(|p| p.eq_ignore_ascii_case("base64")) {
            return unsupported("data: image URLs must be base64 encoded");
        }
        if !media.starts_with("image/") {
            return invalid("data: URL media type must be image/*");
        }
        Ok(json!({"type":"image","source":{"type":"base64","media_type":media,"data":data}}))
    } else if url.starts_with("https://") || url.starts_with("http://") {
        Ok(json!({"type":"image","source":{"type":"url","url":url}}))
    } else {
        invalid("image_url must be a data: URL or an http(s) URL")
    }
}

/// Converts OpenAI message content (string or parts) into Anthropic content blocks.
/// Empty/whitespace-only text is dropped (Anthropic rejects empty text blocks).
fn content_blocks(content: &Value, allow_images: bool) -> Result<Vec<Value>, TranslateError> {
    let mut out = Vec::new();
    match content {
        Value::Null => {}
        Value::String(s) => {
            if !s.trim().is_empty() {
                out.push(json!({"type":"text","text":s}));
            }
        }
        Value::Array(parts) => {
            for p in parts {
                if let Some(s) = p.as_str() {
                    if !s.trim().is_empty() {
                        out.push(json!({"type":"text","text":s}));
                    }
                    continue;
                }
                let ty = p.get("type").and_then(Value::as_str).unwrap_or("");
                match ty {
                    "text" | "refusal" => {
                        let key = if ty == "text" { "text" } else { "refusal" };
                        let t = p.get(key).and_then(Value::as_str).unwrap_or("");
                        if t.trim().is_empty() {
                            continue;
                        }
                        let mut b = json!({"type":"text","text":t});
                        copy_cache_control(p, &mut b);
                        out.push(b);
                    }
                    "image_url" => {
                        if !allow_images {
                            return invalid("image parts are only valid in user and tool messages");
                        }
                        let url = match p.get("image_url") {
                            Some(Value::String(s)) => s.as_str(),
                            Some(o) => o.get("url").and_then(Value::as_str).unwrap_or(""),
                            None => "",
                        };
                        let mut b = parse_image(url)?;
                        copy_cache_control(p, &mut b);
                        out.push(b);
                    }
                    other => return unsupported(format!("content part type `{other}`")),
                }
            }
        }
        _ => return invalid("message content must be a string, an array of parts or null"),
    }
    Ok(out)
}

fn tool_use_block(tc: &Value) -> Result<Value, TranslateError> {
    let ty = tc.get("type").and_then(Value::as_str).unwrap_or("function");
    if ty != "function" {
        return unsupported(format!("tool call type `{ty}`"));
    }
    let id = tc.get("id").and_then(Value::as_str).unwrap_or("");
    let f = tc.get("function").unwrap_or(&Value::Null);
    let name = f.get("name").and_then(Value::as_str).unwrap_or("");
    if id.is_empty() || name.is_empty() {
        return invalid("tool_calls entries need an id and a function name");
    }
    let input = match f.get("arguments") {
        None | Some(Value::Null) => json!({}),
        Some(Value::String(s)) if s.trim().is_empty() => json!({}),
        Some(Value::String(s)) => match serde_json::from_str::<Value>(s) {
            Ok(v) => v,
            Err(e) => return invalid(format!("arguments of tool call `{id}` are not valid JSON: {e}")),
        },
        Some(v) => v.clone(),
    };
    if !input.is_object() {
        return invalid(format!("arguments of tool call `{id}` must be a JSON object"));
    }
    Ok(json!({"type":"tool_use","id":id,"name":name,"input":input}))
}

fn tool_result_block(m: &Value) -> Result<Value, TranslateError> {
    let id = m.get("tool_call_id").and_then(Value::as_str).unwrap_or("");
    if id.is_empty() {
        return invalid("tool messages need a tool_call_id");
    }
    let blocks = content_blocks(m.get("content").unwrap_or(&Value::Null), true)?;
    let plain_text = blocks.iter().all(|b| b["type"] == "text" && b.get("cache_control").is_none());
    let mut r = json!({"type":"tool_result","tool_use_id":id});
    if blocks.is_empty() {
        // an empty result is legal for Anthropic: send an empty string, not an empty block list
        r["content"] = json!("");
    } else if plain_text {
        let joined: Vec<&str> = blocks.iter().filter_map(|b| b["text"].as_str()).collect();
        r["content"] = json!(joined.join("\n"));
    } else {
        r["content"] = Value::Array(blocks);
    }
    Ok(r)
}

fn tool_def(t: &Value) -> Result<Value, TranslateError> {
    let ty = t.get("type").and_then(Value::as_str).unwrap_or("function");
    if ty != "function" {
        return unsupported(format!("tool type `{ty}` (only function tools are translated)"));
    }
    let f = t.get("function").unwrap_or(&Value::Null);
    let name = f.get("name").and_then(Value::as_str).unwrap_or("");
    if name.is_empty() {
        return invalid("tools[].function.name is required");
    }
    let mut d = json!({"name":name});
    if let Some(desc) = f.get("description").and_then(Value::as_str) {
        if !desc.is_empty() {
            d["description"] = json!(desc);
        }
    }
    d["input_schema"] = match f.get("parameters") {
        Some(p) if p.is_object() => p.clone(),
        _ => json!({"type":"object","properties":{}}),
    };
    copy_cache_control(f, &mut d);
    copy_cache_control(t, &mut d);
    Ok(d)
}

fn map_tool_choice(tc: &Value) -> Result<Value, TranslateError> {
    match tc {
        Value::String(s) => match s.as_str() {
            "auto" => Ok(json!({"type":"auto"})),
            "required" => Ok(json!({"type":"any"})),
            "none" => Ok(json!({"type":"none"})),
            o => invalid(format!("unknown tool_choice `{o}`")),
        },
        Value::Object(_) => {
            let name = tc.pointer("/function/name").and_then(Value::as_str);
            match (tc.get("type").and_then(Value::as_str), name) {
                (Some("function") | None, Some(n)) => Ok(json!({"type":"tool","name":n})),
                _ => unsupported("tool_choice object must be {\"type\":\"function\",\"function\":{\"name\":..}}"),
            }
        }
        _ => invalid("tool_choice must be a string or an object"),
    }
}

/// Best-effort `response_format`: Anthropic's Messages API has no OpenAI-style JSON mode, so
/// this adds an instruction to the system prompt. It is a hint, not a guarantee.
fn response_format_hint(rf: &Value) -> Option<String> {
    match rf.get("type").and_then(Value::as_str)? {
        "json_object" => Some("Respond with a single valid JSON object and nothing else (no prose, no code fences).".into()),
        "json_schema" => {
            let schema = rf.pointer("/json_schema/schema").cloned().unwrap_or(Value::Null);
            Some(format!(
                "Respond with a single valid JSON value and nothing else (no prose, no code fences) that conforms to this JSON Schema:\n{}",
                serde_json::to_string(&schema).unwrap_or_default()
            ))
        }
        _ => None,
    }
}

fn budget_for(effort: &str, o: &Options) -> Option<u64> {
    match effort {
        "minimal" | "low" => Some(o.budget_low as u64),
        "medium" => Some(o.budget_medium as u64),
        "high" | "xhigh" | "max" => Some(o.budget_high as u64),
        _ => None,
    }
}

/// Translates an OpenAI `chat/completions` body into an Anthropic `messages` body.
///
/// Notes (see ARCHITECTURE.md for the full list): unknown fields are ignored; `n > 1`,
/// non-function tools, audio/file parts and legacy `function` messages are `Unsupported`;
/// `reasoning_content` on assistant messages is ignored (it is plain text, Anthropic needs the
/// signed blocks); an assistant message's `thinking_blocks` (as returned by [`from_response`]) are
/// replayed first in its content, unchanged. `temperature` is clamped to 1.0.
///
/// See [`to_request_notes`] for the variant that also reports what was degraded.
pub fn to_request_with(openai: &Value, upstream_model: &str, opts: &Options) -> Result<Value, TranslateError> {
    to_request_notes(openai, upstream_model, opts).map(|(v, _)| v)
}

/// Note returned (and logged at `warn`) when thinking was switched off for a request because the
/// tool-use turn in progress had no usable thinking blocks to replay.
pub const NOTE_THINKING_DISABLED_MISSING_BLOCKS: &str = "thinking-disabled-missing-blocks";

/// Valid replayable blocks of an assistant message's `thinking_blocks`, or empty when the array is
/// absent or any entry is malformed (a partial run would be a 400 upstream, so all or nothing).
fn replay_thinking(m: &Value) -> Vec<Value> {
    let Some(arr) = m.get("thinking_blocks").and_then(Value::as_array) else { return vec![] };
    let mut out = Vec::new();
    for b in arr {
        match b.get("type").and_then(Value::as_str) {
            Some("thinking") => match (b.get("thinking").and_then(Value::as_str), b.get("signature").and_then(Value::as_str)) {
                (Some(t), Some(sig)) if !sig.is_empty() => out.push(json!({"type":"thinking","thinking":t,"signature":sig})),
                _ => return vec![],
            },
            Some("redacted_thinking") => match b.get("data").and_then(Value::as_str) {
                Some(d) if !d.is_empty() => out.push(json!({"type":"redacted_thinking","data":d})),
                _ => return vec![],
            },
            _ => return vec![],
        }
    }
    out
}

fn is_thinking(b: &Value) -> bool {
    matches!(b["type"].as_str(), Some("thinking") | Some("redacted_thinking"))
}

/// True when the tool loop in progress (assistant turns after the last real user message) has an
/// assistant turn with `tool_use` that does not start with a thinking block.
fn tool_turn_missing_thinking(turns: &[(Role, Vec<Value>)]) -> bool {
    for (r, b) in turns.iter().rev() {
        match r {
            Role::User if b.iter().any(|x| x["type"] != "tool_result") => return false,
            Role::User => {}
            Role::Assistant => {
                if b.iter().any(|x| x["type"] == "tool_use") && !b.first().is_some_and(is_thinking) {
                    return true;
                }
            }
        }
    }
    false
}

/// [`to_request_with`] plus the list of degradations applied (currently only
/// [`NOTE_THINKING_DISABLED_MISSING_BLOCKS`]); callers may surface it as a response header.
pub fn to_request_notes(openai: &Value, upstream_model: &str, opts: &Options) -> Result<(Value, Vec<&'static str>), TranslateError> {
    let mut notes: Vec<&'static str> = Vec::new();
    let obj = match openai.as_object() {
        Some(o) => o,
        None => return invalid("request body must be a JSON object"),
    };
    let msgs = match obj.get("messages").and_then(Value::as_array) {
        Some(m) => m,
        None => return invalid("`messages` must be an array"),
    };
    if obj.get("n").and_then(Value::as_u64).is_some_and(|n| n > 1) {
        return unsupported("n > 1 (Anthropic returns a single choice)");
    }

    let mut system: Vec<Value> = Vec::new();
    let mut turns: Vec<(Role, Vec<Value>)> = Vec::new();
    for m in msgs {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("");
        let content = m.get("content").unwrap_or(&Value::Null);
        let (r, blocks) = match role {
            "system" | "developer" => {
                system.extend(content_blocks(content, false)?);
                continue;
            }
            "user" => (Role::User, content_blocks(content, true)?),
            "assistant" => {
                let mut b = content_blocks(content, false)?;
                if let Some(tcs) = m.get("tool_calls").and_then(Value::as_array) {
                    for tc in tcs {
                        b.push(tool_use_block(tc)?);
                    }
                }
                // signed thinking blocks go first, unchanged (never alone: a request may not end on one)
                if !b.is_empty() {
                    let mut t = replay_thinking(m);
                    t.extend(b);
                    b = t;
                }
                (Role::Assistant, b)
            }
            "tool" => (Role::User, vec![tool_result_block(m)?]),
            "function" => return unsupported("legacy `function` role messages (use `tool`)"),
            other => return invalid(format!("unknown message role `{other}`")),
        };
        if blocks.is_empty() {
            continue;
        }
        match turns.last_mut() {
            Some((lr, lb)) if *lr == r => lb.extend(blocks),
            _ => turns.push((r, blocks)),
        }
    }
    if turns.is_empty() {
        return invalid("no user/assistant content to send (Anthropic needs at least one message)");
    }
    // Thinking blocks must be a prefix of an assistant turn; after merging adjacent messages a
    // block may sit mid-turn, and a partial or reordered run is a 400, so drop them from that turn.
    for (r, b) in turns.iter_mut() {
        if *r == Role::Assistant {
            let prefix = b.iter().take_while(|x| is_thinking(x)).count();
            if b[prefix..].iter().any(is_thinking) {
                b.retain(|x| !is_thinking(x));
            }
        }
    }
    // Anthropic wants tool_result blocks first inside a user turn.
    for (r, b) in turns.iter_mut() {
        if *r == Role::User {
            let (mut results, rest): (Vec<Value>, Vec<Value>) = std::mem::take(b).into_iter().partition(|x| x["type"] == "tool_result");
            results.extend(rest);
            *b = results;
        }
    }
    if let Some(rf) = obj.get("response_format") {
        if let Some(h) = response_format_hint(rf) {
            system.push(json!({"type":"text","text":h}));
        }
    }

    let mut req = Map::new();
    req.insert("model".into(), json!(upstream_model));
    if !system.is_empty() {
        if system.iter().any(|b| b.get("cache_control").is_some()) {
            req.insert("system".into(), Value::Array(system));
        } else {
            let t: Vec<&str> = system.iter().filter_map(|b| b["text"].as_str()).collect();
            req.insert("system".into(), json!(t.join("\n\n")));
        }
    }

    // tools / tool_choice
    let mut tool_choice = match obj.get("tool_choice") {
        Some(Value::Null) | None => None,
        Some(tc) => Some(map_tool_choice(tc)?),
    };
    let tools: Vec<Value> = match obj.get("tools").and_then(Value::as_array) {
        Some(ts) => ts.iter().map(tool_def).collect::<Result<_, _>>()?,
        None => vec![],
    };
    if tools.is_empty() {
        // Anthropic rejects tool_choice without tools.
        tool_choice = None;
    } else {
        req.insert("tools".into(), Value::Array(tools));
        if obj.get("parallel_tool_calls") == Some(&json!(false)) {
            let mut tc = tool_choice.take().unwrap_or(json!({"type":"auto"}));
            if tc["type"] != "none" {
                tc["disable_parallel_tool_use"] = json!(true);
            }
            tool_choice = Some(tc);
        }
    }
    let forced = tool_choice.as_ref().is_some_and(|t| t["type"] == "any" || t["type"] == "tool");

    // max_tokens
    let explicit =
        match obj.get("max_completion_tokens").filter(|v| !v.is_null()).or_else(|| obj.get("max_tokens").filter(|v| !v.is_null())) {
            Some(v) => match v.as_u64() {
                Some(n) if n >= 1 => Some(n),
                _ => return invalid("max_tokens / max_completion_tokens must be a positive integer"),
            },
            None => None,
        };
    let mut max_tokens = explicit.unwrap_or(opts.default_max_tokens as u64);

    // reasoning_effort -> thinking
    let effort = obj.get("reasoning_effort").and_then(Value::as_str).map(str::to_ascii_lowercase);
    let mut thinking_on = false;
    if let Some(e) = effort.as_deref() {
        match opts.thinking {
            ThinkingMode::Off => {}
            ThinkingMode::Budget => {
                // Anthropic rejects forced tool use together with thinking: forcing wins.
                if let (Some(mut budget), false) = (budget_for(e, opts), forced) {
                    budget = budget.max(MIN_BUDGET);
                    if explicit.is_none() {
                        max_tokens = max_tokens.max(budget + MIN_BUDGET);
                    } else if budget >= max_tokens {
                        budget = max_tokens.saturating_sub(1);
                    }
                    if budget < MIN_BUDGET {
                        return invalid(format!(
                            "reasoning_effort needs max_tokens > {MIN_BUDGET} (Anthropic's minimum thinking budget); got {max_tokens}"
                        ));
                    }
                    req.insert("thinking".into(), json!({"type":"enabled","budget_tokens":budget}));
                    thinking_on = true;
                }
            }
            ThinkingMode::Adaptive => {
                let eff = match e {
                    "minimal" => Some("low"),
                    "low" | "medium" | "high" | "xhigh" | "max" => Some(e),
                    _ => None,
                };
                if let (Some(eff), false) = (eff, forced) {
                    req.insert("thinking".into(), json!({"type":"adaptive"}));
                    req.insert("output_config".into(), json!({"effort":eff}));
                    // adaptive thinking is thinking: Anthropic rejects temperature / top_k tuning with it
                    thinking_on = true;
                }
            }
        }
    }
    // Thinking with a tool loop needs the previous assistant turn's signed blocks. When the client
    // dropped them, the request would be invalid or lose its reasoning: send it without thinking.
    if thinking_on && tool_turn_missing_thinking(&turns) {
        req.remove("thinking");
        req.remove("output_config");
        thinking_on = false;
        notes.push(NOTE_THINKING_DISABLED_MISSING_BLOCKS);
        tracing::warn!(
            note = NOTE_THINKING_DISABLED_MISSING_BLOCKS,
            "anthropic: tool-use history without thinking blocks, thinking disabled for this request"
        );
    }
    // Without thinking the history carries none (they are only valid alongside it).
    if !thinking_on {
        for (_, b) in turns.iter_mut() {
            b.retain(|x| !is_thinking(x));
        }
        turns.retain(|(_, b)| !b.is_empty());
    }
    let messages: Vec<Value> =
        turns.into_iter().map(|(r, b)| json!({"role": if r == Role::User {"user"} else {"assistant"}, "content": b})).collect();
    req.insert("messages".into(), Value::Array(messages));
    req.insert("max_tokens".into(), json!(max_tokens));
    if let Some(tc) = tool_choice {
        req.insert("tool_choice".into(), tc);
    }

    // sampling: Anthropic rejects temperature != 1 / top_p tuning while thinking is enabled
    if !thinking_on {
        if let Some(t) = obj.get("temperature").and_then(Value::as_f64) {
            req.insert("temperature".into(), json!(t.clamp(0.0, 1.0)));
        }
        if let Some(p) = obj.get("top_p").and_then(Value::as_f64) {
            req.insert("top_p".into(), json!(p));
        }
        if let Some(k) = obj.get("top_k").and_then(Value::as_u64) {
            req.insert("top_k".into(), json!(k));
        }
    }
    match obj.get("stop") {
        Some(Value::String(s)) if !s.is_empty() => {
            req.insert("stop_sequences".into(), json!([s]));
        }
        Some(Value::Array(a)) => {
            let v: Vec<&str> = a.iter().filter_map(Value::as_str).filter(|s| !s.is_empty()).collect();
            if !v.is_empty() {
                req.insert("stop_sequences".into(), json!(v));
            }
        }
        _ => {}
    }
    if obj.get("stream") == Some(&json!(true)) {
        req.insert("stream".into(), json!(true));
    }
    if let Some(u) = obj.get("user").and_then(Value::as_str) {
        if !u.is_empty() {
            req.insert("metadata".into(), json!({"user_id":u}));
        }
    }
    Ok((Value::Object(req), notes))
}

// ---------------------------------------------------------------------------------------------
// Response: Anthropic message -> OpenAI chat.completion
// ---------------------------------------------------------------------------------------------

/// Maps an Anthropic `stop_reason` to an OpenAI `finish_reason`. `pause_turn` and unknown
/// values map to `stop`.
pub fn map_stop_reason(r: Option<&str>) -> &'static str {
    match r {
        Some("max_tokens") | Some("model_context_window_exceeded") => "length",
        Some("tool_use") => "tool_calls",
        Some("refusal") => "content_filter",
        _ => "stop",
    }
}

fn u(v: &Value, k: &str) -> u64 {
    v.get(k).and_then(Value::as_u64).unwrap_or(0)
}

/// OpenAI `usage` object from an Anthropic `usage` object.
pub fn map_usage(a: &Value) -> Value {
    let (input, cc, cr, out) =
        (u(a, "input_tokens"), u(a, "cache_creation_input_tokens"), u(a, "cache_read_input_tokens"), u(a, "output_tokens"));
    let prompt = input + cc + cr;
    let mut o = json!({
        "prompt_tokens": prompt,
        "completion_tokens": out,
        "total_tokens": prompt + out,
        "prompt_tokens_details": {"cached_tokens": cr},
        "cache_creation_input_tokens": cc,
        "cache_read_input_tokens": cr,
    });
    if let Some(t) = a.pointer("/output_tokens_details/thinking_tokens").and_then(Value::as_u64) {
        o["completion_tokens_details"] = json!({"reasoning_tokens": t});
    }
    o
}

fn oai_id(anthropic_id: &str) -> String {
    format!("chatcmpl-{}", anthropic_id.strip_prefix("msg_").unwrap_or(anthropic_id))
}

fn now_secs() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// [`from_response_at`] stamped with the current time.
pub fn from_response(anthropic: &Value, requested_model: &str) -> Value {
    from_response_at(anthropic, requested_model, now_secs())
}

fn thinking_block(text: &str, signature: Option<&str>) -> Value {
    let mut b = json!({"type":"thinking","thinking":text});
    if let Some(s) = signature {
        b["signature"] = json!(s);
    }
    b
}

/// Anthropic `message` -> OpenAI `chat.completion`. `thinking` blocks become
/// `message.reasoning_content` (text only) and, for the round trip, `message.thinking_blocks`
/// (LiteLLM's shape: `thinking`/`redacted_thinking` entries with `signature` / `data`, in order);
/// server-tool blocks are ignored; `message.content` is `null` when there is no text.
pub fn from_response_at(anthropic: &Value, requested_model: &str, created: u64) -> Value {
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut blocks: Vec<Value> = Vec::new();
    let mut tool_calls: Vec<Value> = Vec::new();
    for b in anthropic.get("content").and_then(Value::as_array).into_iter().flatten() {
        match b.get("type").and_then(Value::as_str) {
            Some("text") => text.push_str(b.get("text").and_then(Value::as_str).unwrap_or("")),
            Some("thinking") => {
                let t = b.get("thinking").and_then(Value::as_str).unwrap_or("");
                reasoning.push_str(t);
                blocks.push(thinking_block(t, b.get("signature").and_then(Value::as_str)));
            }
            Some("redacted_thinking") => {
                blocks.push(json!({"type":"redacted_thinking","data":b.get("data").cloned().unwrap_or(Value::Null)}))
            }
            Some("tool_use") => {
                let args = serde_json::to_string(b.get("input").unwrap_or(&json!({}))).unwrap_or_else(|_| "{}".into());
                tool_calls.push(json!({
                    "id": b.get("id").cloned().unwrap_or(Value::Null),
                    "type": "function",
                    "function": {"name": b.get("name").cloned().unwrap_or(Value::Null), "arguments": args},
                }));
            }
            _ => {}
        }
    }
    let mut msg = json!({"role":"assistant","content": if text.is_empty() && !tool_calls.is_empty() { Value::Null } else { json!(text) }});
    if !reasoning.is_empty() {
        msg["reasoning_content"] = json!(reasoning);
    }
    if !blocks.is_empty() {
        msg["thinking_blocks"] = Value::Array(blocks);
    }
    if !tool_calls.is_empty() {
        msg["tool_calls"] = Value::Array(tool_calls);
    }
    let id = anthropic.get("id").and_then(Value::as_str).map(oai_id).unwrap_or_else(|| "chatcmpl-anthropic".into());
    json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": requested_model,
        "choices": [{
            "index": 0,
            "message": msg,
            "finish_reason": map_stop_reason(anthropic.get("stop_reason").and_then(Value::as_str)),
        }],
        "usage": map_usage(anthropic.get("usage").unwrap_or(&Value::Null)),
    })
}

// ---------------------------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------------------------

/// (http status, OpenAI error type) for an Anthropic error type; `None` for unknown types.
fn error_kind(t: &str) -> Option<(u16, &'static str)> {
    Some(match t {
        "invalid_request_error" => (400, "invalid_request_error"),
        "authentication_error" => (401, "authentication_error"),
        "billing_error" => (402, "insufficient_quota"),
        "permission_error" => (403, "permission_error"),
        "not_found_error" => (404, "not_found_error"),
        "request_too_large" => (413, "invalid_request_error"),
        "rate_limit_error" => (429, "rate_limit_error"),
        "api_error" => (502, "server_error"),
        "timeout_error" => (504, "server_error"),
        "overloaded_error" => (503, "server_error"),
        _ => return None,
    })
}

fn status_kind(s: u16) -> (u16, &'static str) {
    match s {
        400 => (400, "invalid_request_error"),
        401 => (401, "authentication_error"),
        402 => (402, "insufficient_quota"),
        403 => (403, "permission_error"),
        404 => (404, "not_found_error"),
        413 => (413, "invalid_request_error"),
        429 => (429, "rate_limit_error"),
        504 => (504, "server_error"),
        529 => (503, "server_error"),
        _ => (502, "server_error"),
    }
}

/// Maps an Anthropic error (HTTP status + body `{"type":"error","error":{"type","message"}}`)
/// to an OpenAI-style `(status, {"error":{message,type,param,code}})`. 529/overloaded -> 503,
/// 500/api_error -> 502 (the upstream, not the router, failed), `code` is the Anthropic error
/// type. A body that is not an Anthropic error is mapped by status alone.
pub fn translate_error(status: u16, body: &Value) -> (u16, Value) {
    let at = body.pointer("/error/type").and_then(Value::as_str);
    let msg = body.pointer("/error/message").and_then(Value::as_str).unwrap_or("upstream error");
    let (st, ty) = match at.and_then(error_kind) {
        Some(k) => k,
        None => status_kind(status),
    };
    let code = at.map(Value::from).unwrap_or(Value::Null);
    (st, json!({"error":{"message":msg,"type":ty,"param":null,"code":code}}))
}

// ---------------------------------------------------------------------------------------------
// Streaming
// ---------------------------------------------------------------------------------------------

enum BlockKind {
    Text,
    Thinking { text: String, signature: String },
    Redacted { data: String },
    Tool { oai_index: usize, args_emitted: bool },
    Ignored,
}

#[derive(Default)]
struct StreamUsage {
    input: u64,
    cache_creation: u64,
    cache_read: u64,
    output: u64,
    thinking: Option<u64>,
}

/// Incremental Anthropic SSE -> OpenAI `chat.completion.chunk` SSE translator.
///
/// Feed raw upstream bytes (any chunking) to [`push`](Self::push), call
/// [`finish`](Self::finish) when the upstream body ends. Output frames are complete
/// `data: {...}\n\n` events. After the terminal event (`message_stop` or an `error` event) the
/// translator has already emitted `data: [DONE]` and ignores further input.
pub struct StreamTranslator {
    model: String,
    include_usage: bool,
    id: String,
    created: u64,
    line: Vec<u8>,
    data: Vec<String>,
    started: bool,
    finish_sent: bool,
    done: bool,
    blocks: HashMap<u64, BlockKind>,
    next_tool: usize,
    finish_reason: &'static str,
    usage: StreamUsage,
    usage_seen: bool,
}

impl StreamTranslator {
    pub fn new(requested_model: &str, include_usage: bool) -> Self {
        Self::new_at(requested_model, include_usage, now_secs())
    }

    /// Like [`new`](Self::new) with an explicit `created` timestamp (deterministic output).
    pub fn new_at(requested_model: &str, include_usage: bool, created: u64) -> Self {
        Self {
            model: requested_model.to_string(),
            include_usage,
            id: "chatcmpl-anthropic".into(),
            created,
            line: Vec::new(),
            data: Vec::new(),
            started: false,
            finish_sent: false,
            done: false,
            blocks: HashMap::new(),
            next_tool: 0,
            finish_reason: "stop",
            usage: StreamUsage::default(),
            usage_seen: false,
        }
    }

    /// Usage the provider reported so far (`message_start`: input and cache tokens; `message_delta`: cumulative output), in
    /// OpenAI shape. `None` before the provider reported any. Partial until `message_stop`: a stream cut short may have
    /// generated more than the last reported output count.
    pub fn partial_usage(&self) -> Option<Value> {
        self.usage_seen.then(|| self.usage_value())
    }

    /// True once `[DONE]` has been emitted.
    pub fn is_done(&self) -> bool {
        self.done
    }

    pub fn push(&mut self, bytes: &[u8]) -> Vec<Bytes> {
        let mut out = Vec::new();
        for &b in bytes {
            if b == b'\n' {
                let line = std::mem::take(&mut self.line);
                self.handle_line(&line, &mut out);
            } else {
                self.line.push(b);
            }
        }
        out
    }

    /// Call when the upstream body ended. Flushes a trailing partial event; if the upstream
    /// ended before `message_stop` an error frame and `[DONE]` are emitted.
    pub fn finish(&mut self) -> Vec<Bytes> {
        let mut out = Vec::new();
        if !self.line.is_empty() {
            let line = std::mem::take(&mut self.line);
            self.handle_line(&line, &mut out);
        }
        self.dispatch(&mut out);
        if !self.done {
            self.error_frame(
                json!({"error":{"message":"upstream stream ended before message_stop","type":"server_error","param":null,"code":"stream_truncated"}}),
                &mut out,
            );
        }
        out
    }

    fn handle_line(&mut self, raw: &[u8], out: &mut Vec<Bytes>) {
        let raw = raw.strip_suffix(b"\r").unwrap_or(raw);
        if raw.is_empty() {
            self.dispatch(out);
            return;
        }
        let s = String::from_utf8_lossy(raw);
        if let Some(rest) = s.strip_prefix("data:") {
            self.data.push(rest.strip_prefix(' ').unwrap_or(rest).to_string());
        }
        // `event:`, `id:`, `retry:` and `:` comments carry nothing we need: the JSON has `type`.
    }

    fn dispatch(&mut self, out: &mut Vec<Bytes>) {
        if self.data.is_empty() {
            return;
        }
        let payload = std::mem::take(&mut self.data).join("\n");
        if self.done {
            return;
        }
        if let Ok(v) = serde_json::from_str::<Value>(&payload) {
            self.event(&v, out);
        }
    }

    fn frame(v: &Value) -> Bytes {
        Bytes::from(format!("data: {v}\n\n"))
    }

    fn chunk(&self, delta: Value, finish: Option<&str>) -> Bytes {
        let mut c = json!({
            "id": self.id, "object": "chat.completion.chunk", "created": self.created, "model": self.model,
            "choices": [{"index":0,"delta":delta,"finish_reason":finish}],
        });
        if self.include_usage {
            c["usage"] = Value::Null;
        }
        Self::frame(&c)
    }

    fn ensure_started(&mut self, out: &mut Vec<Bytes>) {
        if !self.started {
            self.started = true;
            out.push(self.chunk(json!({"role":"assistant","content":""}), None));
        }
    }

    fn error_frame(&mut self, body: Value, out: &mut Vec<Bytes>) {
        out.push(Self::frame(&body));
        out.push(Bytes::from_static(b"data: [DONE]\n\n"));
        self.done = true;
    }

    fn absorb_usage(&mut self, u: &Value) {
        self.usage_seen = true;
        let set = |dst: &mut u64, k: &str| {
            if let Some(n) = u.get(k).and_then(Value::as_u64) {
                *dst = n;
            }
        };
        set(&mut self.usage.input, "input_tokens");
        set(&mut self.usage.cache_creation, "cache_creation_input_tokens");
        set(&mut self.usage.cache_read, "cache_read_input_tokens");
        set(&mut self.usage.output, "output_tokens");
        if let Some(t) = u.pointer("/output_tokens_details/thinking_tokens").and_then(Value::as_u64) {
            self.usage.thinking = Some(t);
        }
    }

    fn usage_value(&self) -> Value {
        let mut a = json!({
            "input_tokens": self.usage.input,
            "cache_creation_input_tokens": self.usage.cache_creation,
            "cache_read_input_tokens": self.usage.cache_read,
            "output_tokens": self.usage.output,
        });
        if let Some(t) = self.usage.thinking {
            a["output_tokens_details"] = json!({"thinking_tokens": t});
        }
        map_usage(&a)
    }

    fn event(&mut self, v: &Value, out: &mut Vec<Bytes>) {
        match v.get("type").and_then(Value::as_str).unwrap_or("") {
            "message_start" => {
                if let Some(id) = v.pointer("/message/id").and_then(Value::as_str) {
                    self.id = oai_id(id);
                }
                if let Some(u) = v.pointer("/message/usage") {
                    self.absorb_usage(u);
                }
                self.ensure_started(out);
            }
            "content_block_start" => {
                self.ensure_started(out);
                let idx = v.get("index").and_then(Value::as_u64).unwrap_or(0);
                let cb = v.get("content_block").unwrap_or(&Value::Null);
                match cb.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        self.blocks.insert(idx, BlockKind::Text);
                        if let Some(t) = cb.get("text").and_then(Value::as_str).filter(|t| !t.is_empty()) {
                            out.push(self.chunk(json!({"content":t}), None));
                        }
                    }
                    Some("thinking") => {
                        let sig = cb.get("signature").and_then(Value::as_str).unwrap_or("").to_string();
                        let t0 = cb.get("thinking").and_then(Value::as_str).unwrap_or("").to_string();
                        self.blocks.insert(idx, BlockKind::Thinking { text: t0, signature: sig });
                        if let Some(t) = cb.get("thinking").and_then(Value::as_str).filter(|t| !t.is_empty()) {
                            out.push(self.chunk(json!({"reasoning_content":t}), None));
                        }
                    }
                    Some("redacted_thinking") => {
                        let data = cb.get("data").and_then(Value::as_str).unwrap_or("").to_string();
                        self.blocks.insert(idx, BlockKind::Redacted { data });
                    }
                    Some("tool_use") => {
                        let oai_index = self.next_tool;
                        self.next_tool += 1;
                        let initial = cb.get("input").filter(|i| i.as_object().is_some_and(|o| !o.is_empty()));
                        let args = initial.map(|i| i.to_string()).unwrap_or_default();
                        let args_emitted = !args.is_empty();
                        self.blocks.insert(idx, BlockKind::Tool { oai_index, args_emitted });
                        out.push(self.chunk(
                            json!({"tool_calls":[{"index":oai_index,"id":cb.get("id"),"type":"function","function":{"name":cb.get("name"),"arguments":args}}]}),
                            None,
                        ));
                    }
                    _ => {
                        self.blocks.insert(idx, BlockKind::Ignored);
                    }
                }
            }
            "content_block_delta" => {
                let idx = v.get("index").and_then(Value::as_u64).unwrap_or(0);
                let d = v.get("delta").unwrap_or(&Value::Null);
                match (self.blocks.get_mut(&idx), d.get("type").and_then(Value::as_str)) {
                    (Some(BlockKind::Text), Some("text_delta")) => {
                        let t = d.get("text").and_then(Value::as_str).unwrap_or("");
                        if !t.is_empty() {
                            out.push(self.chunk(json!({"content":t}), None));
                        }
                    }
                    (Some(BlockKind::Thinking { signature, .. }), Some("signature_delta")) => {
                        signature.push_str(d.get("signature").and_then(Value::as_str).unwrap_or(""));
                    }
                    (Some(BlockKind::Thinking { text, .. }), Some("thinking_delta")) => {
                        let t = d.get("thinking").and_then(Value::as_str).unwrap_or("");
                        text.push_str(t);
                        if !t.is_empty() {
                            out.push(self.chunk(json!({"reasoning_content":t}), None));
                        }
                    }
                    (Some(BlockKind::Tool { oai_index, args_emitted }), Some("input_json_delta")) => {
                        let p = d.get("partial_json").and_then(Value::as_str).unwrap_or("");
                        if !p.is_empty() {
                            *args_emitted = true;
                            let i = *oai_index;
                            out.push(self.chunk(json!({"tool_calls":[{"index":i,"function":{"arguments":p}}]}), None));
                        }
                    }
                    _ => {} // signature_delta, citations_delta, deltas of ignored blocks
                }
            }
            "content_block_stop" => {
                let idx = v.get("index").and_then(Value::as_u64).unwrap_or(0);
                match self.blocks.remove(&idx) {
                    Some(BlockKind::Tool { oai_index, args_emitted: false }) => {
                        // a tool call without arguments must still carry valid JSON
                        out.push(self.chunk(json!({"tool_calls":[{"index":oai_index,"function":{"arguments":"{}"}}]}), None));
                    }
                    // a signed block is only replayable whole: emit it once, when complete
                    Some(BlockKind::Thinking { text, signature }) => {
                        let sig = (!signature.is_empty()).then_some(signature.as_str());
                        out.push(self.chunk(json!({"thinking_blocks":[thinking_block(&text, sig)]}), None));
                    }
                    Some(BlockKind::Redacted { data }) => {
                        out.push(self.chunk(json!({"thinking_blocks":[{"type":"redacted_thinking","data":data}]}), None));
                    }
                    _ => {}
                }
            }
            "message_delta" => {
                self.ensure_started(out);
                if let Some(u) = v.get("usage") {
                    self.absorb_usage(u);
                }
                self.finish_reason = map_stop_reason(v.pointer("/delta/stop_reason").and_then(Value::as_str));
                if !self.finish_sent {
                    self.finish_sent = true;
                    out.push(self.chunk(json!({}), Some(self.finish_reason)));
                }
            }
            "message_stop" => {
                self.ensure_started(out);
                if !self.finish_sent {
                    self.finish_sent = true;
                    out.push(self.chunk(json!({}), Some(self.finish_reason)));
                }
                if self.include_usage {
                    out.push(Self::frame(&json!({
                        "id": self.id, "object": "chat.completion.chunk", "created": self.created, "model": self.model,
                        "choices": [], "usage": self.usage_value(),
                    })));
                }
                out.push(Bytes::from_static(b"data: [DONE]\n\n"));
                self.done = true;
            }
            "error" => {
                let (_, body) = translate_error(0, v);
                self.error_frame(body, out);
            }
            _ => {} // ping and unknown future events
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_reason_table() {
        assert_eq!(map_stop_reason(Some("end_turn")), "stop");
        assert_eq!(map_stop_reason(Some("max_tokens")), "length");
        assert_eq!(map_stop_reason(None), "stop");
    }

    #[test]
    fn data_url_parsing() {
        let b = parse_image("data:image/jpeg;base64,AAAA").unwrap();
        assert_eq!(b["source"]["media_type"], "image/jpeg");
        assert!(parse_image("data:text/plain;base64,AAAA").is_err());
        assert!(parse_image("data:image/png;base64").is_err());
    }

    #[test]
    fn usage_without_cache_fields() {
        let u = map_usage(&json!({"input_tokens":3,"output_tokens":4}));
        assert_eq!(u["prompt_tokens"], 3);
        assert_eq!(u["prompt_tokens_details"]["cached_tokens"], 0);
    }

    #[test]
    fn empty_tool_use_stream_yields_empty_object_args() {
        let mut t = StreamTranslator::new_at("m", false, 0);
        let mut out = t.push(b"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"a\",\"name\":\"f\",\"input\":{}}}\n\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n");
        out.extend(t.finish());
        let s: String = out.iter().map(|b| String::from_utf8_lossy(b).into_owned()).collect();
        assert!(s.contains("\"arguments\":\"{}\""));
    }
}
