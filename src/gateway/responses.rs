//! `/v1/responses` for engines that only speak chat/completions (`api = "chat_only"`).
//!
//! * [`to_chat`] maps a Responses request onto a chat/completions request: `instructions` and `developer` messages become
//!   `system`, `input` items (messages, `function_call`, `function_call_output`) become chat messages, function tools and
//!   `tool_choice`/`text.format`/`reasoning.effort`/`max_output_tokens` are renamed. Text and image parts are kept.
//! * [`chat_to_response`] maps a non-streaming chat completion onto a Response object (a `message` item and one
//!   `function_call` item per tool call, `usage` renamed, `finish_reason = "length"` -> `status: "incomplete"`).
//! * [`SseTranslator`] / [`ResponsesStream`] turn a chat SSE stream into Responses events (`response.created`,
//!   `output_item.added`, `output_text.delta`, `function_call_arguments.delta`, ..., `response.completed`).
//!
//! Not translated (see ARCHITECTURE §20): `previous_response_id` (the router is stateless: 400), hosted tools
//! (`web_search`, `file_search`, ... are dropped), reasoning items and reasoning text, file inputs, audio, `include`/`store`.
use bytes::{Bytes, BytesMut};
use futures_util::Stream;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, VecDeque};
use std::pin::Pin;
use std::task::{Context, Poll};

/// A non-streaming body above this is no longer buffered for translation: it is passed through unchanged.
pub const JSON_CAP: usize = 8 * 1024 * 1024;
/// An SSE line longer than this is dropped by the translator (a malformed or hostile engine).
const LINE_CAP: usize = 4 * 1024 * 1024;

fn text_of_part(p: &Value) -> Option<&str> {
    match p.get("type").and_then(Value::as_str) {
        Some("input_text" | "output_text" | "text") => p.get("text").and_then(Value::as_str),
        Some("refusal") => p.get("refusal").and_then(Value::as_str),
        _ => None,
    }
}

/// Chat message content for a Responses message. Image parts are only kept for `user` messages.
fn chat_content(role: &str, content: &Value) -> Value {
    let parts = match content {
        Value::String(s) => return Value::String(s.clone()),
        Value::Array(a) => a,
        _ => return Value::String(String::new()),
    };
    let mut out: Vec<Value> = Vec::new();
    let mut has_image = false;
    for p in parts {
        if let Some(t) = text_of_part(p) {
            out.push(json!({"type": "text", "text": t}));
        } else if role == "user" && p.get("type").and_then(Value::as_str) == Some("input_image") {
            let url = match p.get("image_url") {
                Some(Value::String(u)) => Some(u.clone()),
                Some(o) => o.get("url").and_then(Value::as_str).map(str::to_string),
                None => None,
            };
            if let Some(url) = url {
                let mut iu = json!({"url": url});
                if let Some(d) = p.get("detail").filter(|d| d.is_string()) {
                    iu["detail"] = d.clone();
                }
                out.push(json!({"type": "image_url", "image_url": iu}));
                has_image = true;
            }
        }
    }
    if has_image {
        return Value::Array(out);
    }
    Value::String(out.iter().filter_map(|p| p["text"].as_str()).collect::<Vec<_>>().join(""))
}

fn arguments_string(a: Option<&Value>) -> String {
    match a {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Null) | None => "{}".into(),
        Some(v) => v.to_string(),
    }
}

/// Responses request -> chat/completions request. Errors are client errors (400).
pub fn to_chat(req: &Value) -> Result<Value, String> {
    let o = req.as_object().ok_or("request body must be a JSON object")?;
    if o.get("previous_response_id").is_some_and(|v| !v.is_null()) {
        return Err("previous_response_id is not supported by this backend (the router keeps no response state): resend the conversation in `input`".into());
    }
    let mut msgs: Vec<Value> = Vec::new();
    if let Some(Value::String(s)) = o.get("instructions") {
        if !s.is_empty() {
            msgs.push(json!({"role": "system", "content": s}));
        }
    }
    match o.get("input") {
        Some(Value::String(s)) => msgs.push(json!({"role": "user", "content": s})),
        Some(Value::Array(items)) => {
            for it in items {
                let ty = it.get("type").and_then(Value::as_str);
                match ty {
                    Some("function_call") => {
                        let call = json!({
                            "id": it.get("call_id").or_else(|| it.get("id")).cloned().unwrap_or(json!("call_0")),
                            "type": "function",
                            "function": {"name": it.get("name").cloned().unwrap_or(json!("")), "arguments": arguments_string(it.get("arguments"))}
                        });
                        match msgs.last_mut() {
                            Some(m) if m["role"] == "assistant" => {
                                if !m["tool_calls"].is_array() {
                                    m["tool_calls"] = json!([]);
                                }
                                m["tool_calls"].as_array_mut().unwrap().push(call);
                            }
                            _ => msgs.push(json!({"role": "assistant", "content": null, "tool_calls": [call]})),
                        }
                    }
                    Some("function_call_output") => {
                        let out = match it.get("output") {
                            Some(Value::String(s)) => s.clone(),
                            Some(Value::Null) | None => String::new(),
                            Some(v) => v.to_string(),
                        };
                        msgs.push(json!({"role": "tool", "tool_call_id": it.get("call_id").cloned().unwrap_or(json!("")), "content": out}));
                    }
                    // A message item (`type` is optional when `role` is present). Reasoning items and unknown types are skipped.
                    Some("message") | None => {
                        let Some(role) = it.get("role").and_then(Value::as_str) else { continue };
                        let role = if role == "developer" { "system" } else { role };
                        msgs.push(json!({"role": role, "content": chat_content(role, it.get("content").unwrap_or(&Value::Null))}));
                    }
                    Some(_) => {}
                }
            }
        }
        _ => return Err("`input` must be a string or an array of items".into()),
    }
    let mut out = Map::new();
    out.insert("model".into(), o.get("model").cloned().unwrap_or(Value::Null));
    out.insert("messages".into(), Value::Array(msgs));
    // Sampling and engine extensions a Responses client may send alongside the standard fields are kept as they are.
    for k in [
        "temperature",
        "top_p",
        "user",
        "parallel_tool_calls",
        "seed",
        "top_k",
        "min_p",
        "repeat_penalty",
        "frequency_penalty",
        "presence_penalty",
        "chat_template_kwargs",
        "cache_prompt",
        "session_id",
    ] {
        if let Some(v) = o.get(k).filter(|v| !v.is_null()) {
            out.insert(k.into(), v.clone());
        }
    }
    if let Some(v) = o.get("max_output_tokens").filter(|v| v.is_number()) {
        out.insert("max_tokens".into(), v.clone());
    }
    if o.get("stream").and_then(Value::as_bool) == Some(true) {
        out.insert("stream".into(), json!(true));
        out.insert("stream_options".into(), json!({"include_usage": true}));
    }
    if let Some(e) = o.get("reasoning").and_then(|r| r.get("effort")).filter(|e| e.is_string()) {
        out.insert("reasoning_effort".into(), e.clone());
    }
    if let Some(f) = o.get("text").and_then(|t| t.get("format")) {
        match f.get("type").and_then(Value::as_str) {
            Some("json_object") => {
                out.insert("response_format".into(), json!({"type": "json_object"}));
            }
            Some("json_schema") => {
                let mut js = Map::new();
                for k in ["name", "schema", "strict", "description"] {
                    if let Some(v) = f.get(k) {
                        js.insert(k.into(), v.clone());
                    }
                }
                out.insert("response_format".into(), json!({"type": "json_schema", "json_schema": js}));
            }
            _ => {}
        }
    }
    let tools: Vec<Value> = o
        .get("tools")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter(|t| t.get("type").and_then(Value::as_str) == Some("function"))
                .map(|t| {
                    let mut f = Map::new();
                    f.insert("name".into(), t.get("name").cloned().unwrap_or(json!("")));
                    if let Some(d) = t.get("description").filter(|d| !d.is_null()) {
                        f.insert("description".into(), d.clone());
                    }
                    f.insert(
                        "parameters".into(),
                        t.get("parameters").filter(|p| !p.is_null()).cloned().unwrap_or(json!({"type": "object", "properties": {}})),
                    );
                    if let Some(s) = t.get("strict").filter(|s| s.is_boolean()) {
                        f.insert("strict".into(), s.clone());
                    }
                    json!({"type": "function", "function": f})
                })
                .collect()
        })
        .unwrap_or_default();
    if !tools.is_empty() {
        out.insert("tools".into(), Value::Array(tools));
        match o.get("tool_choice") {
            Some(Value::String(s)) => {
                out.insert("tool_choice".into(), json!(s));
            }
            Some(c) if c.get("type").and_then(Value::as_str) == Some("function") && c.get("name").is_some() => {
                out.insert("tool_choice".into(), json!({"type": "function", "function": {"name": c["name"]}}));
            }
            _ => {}
        }
    }
    Ok(Value::Object(out))
}

fn usage_of(chat: Option<&Value>) -> Value {
    let Some(u) = chat.filter(|u| u.is_object()) else { return Value::Null };
    let n = |v: &Value| v.as_u64().unwrap_or(0);
    let (i, o) = (n(&u["prompt_tokens"]), n(&u["completion_tokens"]));
    json!({
        "input_tokens": i,
        "input_tokens_details": {"cached_tokens": n(&u["prompt_tokens_details"]["cached_tokens"])},
        "output_tokens": o,
        "output_tokens_details": {"reasoning_tokens": n(&u["completion_tokens_details"]["reasoning_tokens"])},
        "total_tokens": u.get("total_tokens").and_then(Value::as_u64).unwrap_or(i + o),
    })
}

fn base_id(chat_id: &str) -> String {
    chat_id.trim_start_matches("chatcmpl-").to_string()
}

fn response_object(
    base: &str,
    model: &str,
    created: u64,
    finish: Option<&str>,
    output: Vec<Value>,
    usage: Value,
    completed: bool,
) -> Value {
    let (status, incomplete) = match finish {
        _ if !completed => ("in_progress", Value::Null),
        Some("length") => ("incomplete", json!({"reason": "max_output_tokens"})),
        Some("content_filter") => ("incomplete", json!({"reason": "content_filter"})),
        _ => ("completed", Value::Null),
    };
    json!({
        "id": format!("resp_{base}"), "object": "response", "created_at": created, "status": status, "error": null,
        "incomplete_details": incomplete, "model": model, "output": output, "usage": usage,
    })
}

fn message_item(base: &str, text: &str, done: bool) -> Value {
    json!({
        "id": format!("msg_{base}"), "type": "message", "status": if done { "completed" } else { "in_progress" }, "role": "assistant",
        "content": if done { json!([{"type": "output_text", "text": text, "annotations": []}]) } else { json!([]) },
    })
}

fn call_item(base: &str, n: usize, call_id: &str, name: &str, args: &str, done: bool) -> Value {
    json!({
        "id": format!("fc_{base}_{n}"), "type": "function_call", "status": if done { "completed" } else { "in_progress" },
        "call_id": call_id, "name": name, "arguments": args,
    })
}

/// Non-streaming chat completion -> Response object. None when the body is not a chat completion.
pub fn chat_to_response(chat: &Value) -> Option<Value> {
    let choice = chat.get("choices")?.get(0)?;
    let msg = choice.get("message")?;
    let base = base_id(chat.get("id").and_then(Value::as_str).unwrap_or("0"));
    let mut output = Vec::new();
    let text = msg.get("content").and_then(Value::as_str).unwrap_or("");
    let calls = msg.get("tool_calls").and_then(Value::as_array).cloned().unwrap_or_default();
    if !text.is_empty() || calls.is_empty() {
        output.push(message_item(&base, text, true));
    }
    for (n, c) in calls.iter().enumerate() {
        let f = &c["function"];
        output.push(call_item(
            &base,
            n,
            c.get("id").and_then(Value::as_str).unwrap_or(&format!("call_{n}")),
            f.get("name").and_then(Value::as_str).unwrap_or(""),
            &arguments_string(f.get("arguments")),
            true,
        ));
    }
    Some(response_object(
        &base,
        chat.get("model").and_then(Value::as_str).unwrap_or(""),
        chat.get("created").and_then(Value::as_u64).unwrap_or(0),
        choice.get("finish_reason").and_then(Value::as_str),
        output,
        usage_of(chat.get("usage")),
        true,
    ))
}

struct TextItem {
    out: usize,
    text: String,
    open: bool,
}
struct Tool {
    out: usize,
    n: usize,
    call_id: String,
    name: String,
    args: String,
    open: bool,
}

/// Chat SSE -> Responses SSE, one `data:` line at a time. No I/O: feed it lines, get encoded events back.
pub struct SseTranslator {
    /// Cap on the cumulative translated output (message text + tool arguments); beyond it the response fails.
    cap: usize,
    produced: usize,
    done_seen: bool,
    seq: u64,
    started: bool,
    finished: bool,
    base: String,
    model: String,
    created: u64,
    next_out: usize,
    text: Option<TextItem>,
    tools: BTreeMap<u64, Tool>,
    /// Finished output items by output index.
    items: BTreeMap<usize, Value>,
    finish_reason: Option<String>,
    usage: Value,
}

/// Most distinct tool-call indices one streamed response may open.
const MAX_TOOLS: usize = 256;
/// Default for `server.responses_max_output_bytes`.
pub const DEFAULT_MAX_OUTPUT: usize = 16 * 1024 * 1024;

impl Default for SseTranslator {
    fn default() -> Self {
        Self::with_cap(DEFAULT_MAX_OUTPUT)
    }
}

impl SseTranslator {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_cap(cap: usize) -> Self {
        Self {
            cap,
            produced: 0,
            done_seen: false,
            seq: 0,
            started: false,
            finished: false,
            base: String::new(),
            model: String::new(),
            created: 0,
            next_out: 0,
            text: None,
            tools: BTreeMap::new(),
            items: BTreeMap::new(),
            finish_reason: None,
            usage: Value::Null,
        }
    }

    /// Terminal failure: close what is open and send `response.failed` (status `failed`, with the error). Idempotent.
    fn fail(&mut self, code: &str, msg: &str, out: &mut Vec<Bytes>) {
        if self.finished {
            return;
        }
        self.finished = true;
        if !self.started {
            return;
        }
        self.close_text(out);
        self.close_tools(out);
        let mut r = self.snapshot(true);
        r["status"] = json!("failed");
        r["error"] = json!({"code": code, "message": msg});
        out.push(self.ev("response.failed", json!({"response": r})));
    }

    /// Account `n` more output bytes; false when the cap is exceeded (the caller fails the response).
    fn room(&mut self, n: usize) -> bool {
        self.produced = self.produced.saturating_add(n);
        self.produced <= self.cap
    }

    fn ev(&mut self, ty: &str, mut v: Value) -> Bytes {
        v["type"] = json!(ty);
        v["sequence_number"] = json!(self.seq);
        self.seq += 1;
        Bytes::from(format!("event: {ty}\ndata: {v}\n\n"))
    }

    fn snapshot(&self, completed: bool) -> Value {
        let output = self.items.values().cloned().collect();
        response_object(&self.base, &self.model, self.created, self.finish_reason.as_deref(), output, self.usage.clone(), completed)
    }

    fn start(&mut self, chunk: &Value, out: &mut Vec<Bytes>) {
        self.started = true;
        self.base = base_id(chunk.get("id").and_then(Value::as_str).unwrap_or("0"));
        self.model = chunk.get("model").and_then(Value::as_str).unwrap_or("").to_string();
        self.created = chunk.get("created").and_then(Value::as_u64).unwrap_or(0);
        let r = self.snapshot(false);
        out.push(self.ev("response.created", json!({"response": r.clone()})));
        out.push(self.ev("response.in_progress", json!({"response": r})));
    }

    fn close_text(&mut self, out: &mut Vec<Bytes>) {
        let Some(t) = self.text.as_mut().filter(|t| t.open) else { return };
        t.open = false;
        let (idx, text) = (t.out, t.text.clone());
        let id = format!("msg_{}", self.base);
        let part = json!({"type": "output_text", "text": text, "annotations": []});
        out.push(self.ev("response.output_text.done", json!({"item_id": id, "output_index": idx, "content_index": 0, "text": text})));
        out.push(self.ev("response.content_part.done", json!({"item_id": id, "output_index": idx, "content_index": 0, "part": part})));
        let item = message_item(&self.base, &text, true);
        self.items.insert(idx, item.clone());
        out.push(self.ev("response.output_item.done", json!({"output_index": idx, "item": item})));
    }

    fn close_tools(&mut self, out: &mut Vec<Bytes>) {
        let keys: Vec<u64> = self.tools.iter().filter(|(_, t)| t.open).map(|(k, _)| *k).collect();
        for k in keys {
            let t = self.tools.get_mut(&k).unwrap();
            t.open = false;
            let (idx, n, cid, name) = (t.out, t.n, t.call_id.clone(), t.name.clone());
            let args = if t.args.is_empty() { "{}".to_string() } else { t.args.clone() };
            let id = format!("fc_{}_{}", self.base, n);
            out.push(self.ev("response.function_call_arguments.done", json!({"item_id": id, "output_index": idx, "arguments": args})));
            let item = call_item(&self.base, n, &cid, &name, &args, true);
            self.items.insert(idx, item.clone());
            out.push(self.ev("response.output_item.done", json!({"output_index": idx, "item": item})));
        }
    }

    fn delta(&mut self, d: &Value, out: &mut Vec<Bytes>) {
        if let Some(c) = d.get("content").and_then(Value::as_str).filter(|c| !c.is_empty()) {
            if self.text.is_none() {
                let idx = self.next_out;
                self.next_out += 1;
                self.text = Some(TextItem { out: idx, text: String::new(), open: true });
                let id = format!("msg_{}", self.base);
                out.push(self.ev("response.output_item.added", json!({"output_index": idx, "item": message_item(&self.base, "", false)})));
                out.push(self.ev(
                    "response.content_part.added",
                    json!({"item_id": id, "output_index": idx, "content_index": 0, "part": {"type": "output_text", "text": "", "annotations": []}}),
                ));
            }
            if !self.room(c.len()) {
                self.fail("output_too_large", "translated output exceeds server.responses_max_output_bytes", out);
                return;
            }
            let t = self.text.as_mut().unwrap();
            if t.open {
                t.text.push_str(c);
                let (idx, id) = (t.out, format!("msg_{}", self.base));
                out.push(
                    self.ev("response.output_text.delta", json!({"item_id": id, "output_index": idx, "content_index": 0, "delta": c})),
                );
            }
        }
        for tc in d.get("tool_calls").and_then(Value::as_array).into_iter().flatten() {
            let ci = tc.get("index").and_then(Value::as_u64).unwrap_or(0);
            if !self.tools.contains_key(&ci) {
                if self.tools.len() >= MAX_TOOLS {
                    self.fail("output_too_large", "too many tool calls in one response", out);
                    return;
                }
                self.close_text(out);
                let (idx, n) = (self.next_out, self.tools.len());
                self.next_out += 1;
                let call_id = tc.get("id").and_then(Value::as_str).map(str::to_string).unwrap_or_else(|| format!("call_{n}"));
                let name = tc["function"].get("name").and_then(Value::as_str).unwrap_or("").to_string();
                let item = call_item(&self.base, n, &call_id, &name, "", false);
                self.tools.insert(ci, Tool { out: idx, n, call_id, name, args: String::new(), open: true });
                out.push(self.ev("response.output_item.added", json!({"output_index": idx, "item": item})));
            }
            let alen = tc["function"].get("arguments").and_then(Value::as_str).map_or(0, str::len);
            if !self.room(alen) {
                self.fail("output_too_large", "translated output exceeds server.responses_max_output_bytes", out);
                return;
            }
            let t = self.tools.get_mut(&ci).unwrap();
            if !t.open {
                continue;
            }
            // A later chunk may still carry the name (some engines send it after the id).
            if t.name.is_empty() {
                if let Some(nm) = tc["function"].get("name").and_then(Value::as_str) {
                    t.name = nm.to_string();
                }
            }
            if let Some(a) = tc["function"].get("arguments").and_then(Value::as_str).filter(|a| !a.is_empty()) {
                t.args.push_str(a);
                let (idx, id) = (t.out, format!("fc_{}_{}", self.base, t.n));
                out.push(self.ev("response.function_call_arguments.delta", json!({"item_id": id, "output_index": idx, "delta": a})));
            }
        }
    }

    /// One complete line of the chat SSE stream (without its newline).
    pub fn line(&mut self, line: &str) -> Vec<Bytes> {
        let mut out = Vec::new();
        let Some(rest) = line.strip_prefix("data:") else { return out };
        let payload = rest.trim();
        if self.finished || payload.is_empty() {
            return out;
        }
        if payload == "[DONE]" {
            self.done_seen = true;
            return self.finish();
        }
        let Ok(chunk) = serde_json::from_str::<Value>(payload) else { return out };
        // An engine (or the router) reporting an error in-band.
        if chunk.get("error").is_some() && chunk.get("choices").is_none() {
            let e = &chunk["error"];
            let msg = e.get("message").and_then(Value::as_str).unwrap_or("upstream error").to_string();
            let code = e.get("type").or_else(|| e.get("code")).cloned().unwrap_or(Value::Null);
            out.push(self.ev("error", json!({"message": msg, "code": code, "param": null})));
            // An error after the response started ends it as failed, never as completed.
            self.fail("upstream_error", &msg, &mut out);
            self.finished = true;
            return out;
        }
        if !self.started {
            self.start(&chunk, &mut out);
        }
        if let Some(u) = chunk.get("usage").filter(|u| u.is_object()) {
            self.usage = usage_of(Some(u));
        }
        if let Some(c) = chunk.get("choices").and_then(Value::as_array).and_then(|c| c.first()) {
            if let Some(d) = c.get("delta") {
                self.delta(d, &mut out);
                if self.finished {
                    return out;
                }
            }
            if let Some(f) = c.get("finish_reason").and_then(Value::as_str) {
                self.finish_reason = Some(f.to_string());
            }
        }
        out
    }

    /// The upstream body ended. Without `[DONE]` and without a `finish_reason` the model never finished: the response is failed
    /// instead of presented as completed.
    pub fn eof(&mut self) -> Vec<Bytes> {
        let mut out = Vec::new();
        if !self.finished && self.started && !self.done_seen && self.finish_reason.is_none() {
            self.fail("upstream_incomplete", "the upstream stream ended before the model finished", &mut out);
            return out;
        }
        self.finish()
    }

    /// End of stream (`[DONE]` or EOF): close open items and send the terminal event. Idempotent.
    pub fn finish(&mut self) -> Vec<Bytes> {
        let mut out = Vec::new();
        if self.finished || !self.started {
            return out;
        }
        self.finished = true;
        self.close_text(&mut out);
        self.close_tools(&mut out);
        let r = self.snapshot(true);
        let ty = if r["status"] == "incomplete" { "response.incomplete" } else { "response.completed" };
        out.push(self.ev(ty, json!({"response": r})));
        out
    }
}

/// Stream adapter: `sse = true` translates a chat SSE stream, `false` buffers a chat completion JSON body and converts it.
pub struct ResponsesStream<S> {
    inner: S,
    sse: Option<SseTranslator>,
    buf: BytesMut,
    pending: VecDeque<Bytes>,
    done: bool,
    passthrough: bool,
}

impl<S> ResponsesStream<S> {
    pub fn new(inner: S, sse: bool) -> Self {
        Self::with_cap(inner, sse, DEFAULT_MAX_OUTPUT)
    }

    pub fn with_cap(inner: S, sse: bool, cap: usize) -> Self {
        Self {
            inner,
            sse: sse.then(|| SseTranslator::with_cap(cap)),
            buf: BytesMut::new(),
            pending: VecDeque::new(),
            done: false,
            passthrough: false,
        }
    }

    fn lines(&mut self) {
        while let Some(i) = self.buf.iter().position(|b| *b == b'\n') {
            let line = self.buf.split_to(i + 1);
            let s = String::from_utf8_lossy(&line[..line.len() - 1]);
            let ev = self.sse.as_mut().unwrap().line(s.trim_end_matches('\r'));
            self.pending.extend(ev);
            // The response ended (completed or failed): stop reading, so the upstream body and its guards are dropped.
            if self.sse.as_ref().is_some_and(|t| t.finished) {
                self.done = true;
                self.buf.clear();
                return;
            }
        }
        if self.buf.len() > LINE_CAP {
            self.buf.clear();
        }
    }
}

impl<S: Stream<Item = Result<Bytes, reqwest::Error>> + Unpin> Stream for ResponsesStream<S> {
    type Item = Result<Bytes, reqwest::Error>;
    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        loop {
            if let Some(b) = self.pending.pop_front() {
                return Poll::Ready(Some(Ok(b)));
            }
            if self.done {
                return Poll::Ready(None);
            }
            if self.passthrough {
                return Pin::new(&mut self.inner).poll_next(cx);
            }
            match Pin::new(&mut self.inner).poll_next(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(Some(Err(e))) => return Poll::Ready(Some(Err(e))),
                Poll::Ready(Some(Ok(b))) => {
                    self.buf.extend_from_slice(&b);
                    if self.sse.is_some() {
                        self.lines();
                    } else if self.buf.len() > JSON_CAP {
                        self.passthrough = true;
                        let raw = self.buf.split().freeze();
                        self.pending.push_back(raw);
                    }
                }
                Poll::Ready(None) => {
                    self.done = true;
                    let rest = self.buf.split().freeze();
                    if let Some(t) = self.sse.as_mut() {
                        let mut ev =
                            if rest.is_empty() { Vec::new() } else { t.line(String::from_utf8_lossy(&rest).trim_end_matches('\r')) };
                        ev.extend(t.eof());
                        self.pending.extend(ev);
                    } else {
                        let conv = serde_json::from_slice::<Value>(&rest).ok().and_then(|v| chat_to_response(&v));
                        self.pending.push_back(match conv {
                            Some(r) => Bytes::from(r.to_string()),
                            None => rest,
                        });
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::StreamExt;

    #[test]
    fn request_maps_messages_tools_and_params() {
        let r = to_chat(&json!({
            "model": "m", "instructions": "be brief", "max_output_tokens": 50, "temperature": 0.2, "stream": true,
            "reasoning": {"effort": "low"},
            "text": {"format": {"type": "json_schema", "name": "x", "schema": {"type": "object"}, "strict": true}},
            "tools": [{"type": "function", "name": "get_w", "description": "d", "parameters": {"type": "object"}}, {"type": "web_search"}],
            "tool_choice": {"type": "function", "name": "get_w"},
            "input": [
                {"role": "developer", "content": "dev"},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}, {"type": "input_image", "image_url": "http://i/x.png"}]},
                {"role": "assistant", "content": [{"type": "output_text", "text": "calling"}]},
                {"type": "function_call", "call_id": "c1", "name": "get_w", "arguments": "{\"a\":1}"},
                {"type": "function_call", "call_id": "c2", "name": "get_w", "arguments": {"b": 2}},
                {"type": "function_call_output", "call_id": "c1", "output": "sunny"},
                {"type": "reasoning", "summary": []}
            ]
        }))
        .unwrap();
        assert_eq!(r["max_tokens"], 50);
        assert_eq!(r["stream_options"]["include_usage"], true);
        assert_eq!(r["reasoning_effort"], "low");
        assert_eq!(r["response_format"]["json_schema"]["name"], "x");
        assert_eq!(r["tools"].as_array().unwrap().len(), 1);
        assert_eq!(r["tools"][0]["function"]["name"], "get_w");
        assert_eq!(r["tool_choice"]["function"]["name"], "get_w");
        let m = r["messages"].as_array().unwrap();
        assert_eq!(m.len(), 5, "{m:?}");
        assert_eq!((m[0]["role"].as_str(), m[0]["content"].as_str()), (Some("system"), Some("be brief")));
        assert_eq!(m[1]["role"], "system");
        assert_eq!(m[2]["content"][1]["image_url"]["url"], "http://i/x.png");
        // the function calls merge into the assistant message that precedes them
        assert_eq!(m[3]["role"], "assistant");
        assert_eq!(m[3]["content"], "calling");
        assert_eq!(m[3]["tool_calls"].as_array().unwrap().len(), 2);
        assert_eq!(m[3]["tool_calls"][1]["function"]["arguments"], "{\"b\":2}");
        assert_eq!(m[4], json!({"role": "tool", "tool_call_id": "c1", "content": "sunny"}));
    }

    #[test]
    fn request_edge_cases() {
        assert!(to_chat(&json!({"model": "m", "input": "x", "previous_response_id": "resp_1"})).is_err());
        assert!(to_chat(&json!({"model": "m"})).is_err());
        let r = to_chat(&json!({"model": "m", "input": "hello", "tools": [{"type": "web_search"}], "tool_choice": "auto"})).unwrap();
        assert_eq!(r["messages"][0], json!({"role": "user", "content": "hello"}));
        assert!(r.get("tools").is_none() && r.get("tool_choice").is_none() && r.get("stream").is_none());
    }

    #[test]
    fn non_stream_response_has_message_calls_and_usage() {
        let chat = json!({"id": "chatcmpl-9", "created": 5, "model": "al", "choices": [{"finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": "ok", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7, "completion_tokens_details": {"reasoning_tokens": 2}}});
        let r = chat_to_response(&chat).unwrap();
        assert_eq!((r["object"].as_str(), r["status"].as_str(), r["id"].as_str()), (Some("response"), Some("completed"), Some("resp_9")));
        assert_eq!(r["output"][0]["content"][0]["text"], "ok");
        assert_eq!(r["output"][1]["type"], "function_call");
        assert_eq!(r["output"][1]["call_id"], "c1");
        assert_eq!(r["usage"]["input_tokens"], 3);
        assert_eq!(r["usage"]["output_tokens_details"]["reasoning_tokens"], 2);
        let cut = json!({"id": "x", "model": "m", "choices": [{"finish_reason": "length", "message": {"content": "par"}}]});
        let r = chat_to_response(&cut).unwrap();
        assert_eq!((r["status"].as_str(), r["incomplete_details"]["reason"].as_str()), (Some("incomplete"), Some("max_output_tokens")));
        assert!(chat_to_response(&json!({"error": {"message": "x"}})).is_none());
    }

    fn feed(lines: &[&str]) -> Vec<(String, Value)> {
        let mut t = SseTranslator::new();
        let mut out: Vec<Bytes> = lines.iter().flat_map(|l| t.line(l)).collect();
        out.extend(t.eof());
        out.iter()
            .map(|b| {
                let s = std::str::from_utf8(b).unwrap();
                let (e, d) = s.trim_end().split_once("\ndata: ").unwrap();
                (e.trim_start_matches("event: ").to_string(), serde_json::from_str(d).unwrap())
            })
            .collect()
    }

    #[test]
    fn stream_text_events_in_order() {
        let ev = feed(&[
            r#"data: {"id":"chatcmpl-1","model":"al","created":1,"choices":[{"delta":{"role":"assistant","content":""}}]}"#,
            r#"data: {"id":"chatcmpl-1","model":"al","choices":[{"delta":{"content":"Hel"}}]}"#,
            r#"data: {"id":"chatcmpl-1","model":"al","choices":[{"delta":{"content":"lo"},"finish_reason":"stop"}]}"#,
            r#"data: {"id":"chatcmpl-1","model":"al","choices":[],"usage":{"prompt_tokens":2,"completion_tokens":2}}"#,
            "data: [DONE]",
        ]);
        let names: Vec<&str> = ev.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(
            names,
            [
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_text.delta",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.completed"
            ]
        );
        let seqs: Vec<u64> = ev.iter().map(|(_, v)| v["sequence_number"].as_u64().unwrap()).collect();
        assert_eq!(seqs, (0..10).collect::<Vec<_>>());
        assert_eq!(ev[4].1["delta"], "Hel");
        let done = &ev[9].1["response"];
        assert_eq!(done["output"][0]["content"][0]["text"], "Hello");
        assert_eq!(done["usage"]["total_tokens"], 4);
        assert_eq!(done["model"], "al");
        assert_eq!(ev[0].1["response"]["status"], "in_progress");
    }

    #[test]
    fn stream_tool_calls_and_eof_without_done() {
        let ev = feed(&[
            r#"data: {"id":"chatcmpl-2","model":"m","choices":[{"delta":{"content":"x"}}]}"#,
            r#"data: {"id":"chatcmpl-2","model":"m","choices":[{"delta":{"tool_calls":[{"index":0,"id":"c9","function":{"name":"f","arguments":""}}]}}]}"#,
            r#"data: {"id":"chatcmpl-2","model":"m","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"a\""}}]}}]}"#,
            r#"data: {"id":"chatcmpl-2","model":"m","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":":1}"}}]},"finish_reason":"tool_calls"}]}"#,
        ]);
        let names: Vec<&str> = ev.iter().map(|(n, _)| n.as_str()).collect();
        let pos = |n: &str| names.iter().position(|x| *x == n).unwrap();
        assert!(pos("response.output_text.done") < pos("response.function_call_arguments.delta"));
        assert_eq!(names.iter().filter(|n| **n == "response.function_call_arguments.delta").count(), 2);
        let last = &ev.last().unwrap();
        assert_eq!(last.0, "response.completed");
        let out = last.1["response"]["output"].as_array().unwrap();
        assert_eq!((out[0]["type"].as_str(), out[1]["type"].as_str()), (Some("message"), Some("function_call")));
        assert_eq!(out[1]["arguments"], "{\"a\":1}");
        assert_eq!(out[1]["call_id"], "c9");
        assert_eq!(ev.iter().find(|(n, _)| n == "response.output_item.added").unwrap().1["output_index"], 0);
    }

    #[test]
    fn stream_length_is_incomplete_and_errors_pass_as_error_events() {
        let ev = feed(&[r#"data: {"id":"a","model":"m","choices":[{"delta":{"content":"p"},"finish_reason":"length"}]}"#]);
        assert_eq!(ev.last().unwrap().0, "response.incomplete");
        let ev = feed(&[r#"data: {"error":{"type":"stream_idle_timeout","message":"slow"}}"#]);
        assert_eq!(ev.len(), 1);
        assert_eq!((ev[0].0.as_str(), ev[0].1["message"].as_str()), ("error", Some("slow")));
    }

    fn line_of(content: &str, extra: &str) -> String {
        format!(r#"data: {{"id":"a","model":"m","choices":[{{"delta":{{"content":{content:?}}}{extra}}}]}}"#)
    }

    #[test]
    fn premature_eof_and_in_band_errors_are_failed_not_completed() {
        // EOF with neither [DONE] nor a finish_reason
        let ev = feed(&[&line_of("part", "")]);
        let last = ev.last().unwrap();
        assert_eq!(last.0, "response.failed", "{ev:?}");
        assert_eq!(last.1["response"]["status"], "failed");
        assert_eq!(last.1["response"]["error"]["code"], "upstream_incomplete");
        // [DONE] or a finish_reason is a normal end
        assert_eq!(feed(&[&line_of("x", ""), "data: [DONE]"]).last().unwrap().0, "response.completed");
        assert_eq!(feed(&[&line_of("x", r#","finish_reason":"stop""#)]).last().unwrap().0, "response.completed");
        // an error after the response started: error event, then failed (and a later [DONE] adds nothing)
        let ev = feed(&[&line_of("x", ""), r#"data: {"error":{"type":"boom","message":"engine died"}}"#, "data: [DONE]"]);
        let names: Vec<&str> = ev.iter().map(|(n, _)| n.as_str()).collect();
        assert!(names.contains(&"error") && names.last() == Some(&"response.failed"), "{names:?}");
        assert!(!names.contains(&"response.completed"));
    }

    #[test]
    fn cumulative_output_and_tool_count_are_capped() {
        let mut t = SseTranslator::with_cap(100);
        let mut out = Vec::new();
        for _ in 0..50 {
            out.extend(t.line(&line_of("0123456789", "")));
        }
        let txt: String = out.iter().map(|b| String::from_utf8_lossy(b).into_owned()).collect();
        assert!(txt.contains("response.failed") && txt.contains("output_too_large"), "{txt}");
        assert!(t.text.as_ref().unwrap().text.len() <= 100, "accumulation stopped at the cap");
        assert!(t.line(&line_of("more", "")).is_empty(), "nothing after the failure");
        // tool-call indices
        let mut t = SseTranslator::new();
        let mut out = Vec::new();
        for i in 0..(MAX_TOOLS + 5) {
            out.extend(t.line(&format!(
                r#"data: {{"id":"a","model":"m","choices":[{{"delta":{{"tool_calls":[{{"index":{i},"id":"c{i}","function":{{"name":"f","arguments":"{{}}"}}}}]}}}}]}}"#
            )));
        }
        assert!(t.tools.len() <= MAX_TOOLS);
        assert!(out.iter().any(|b| String::from_utf8_lossy(b).contains("response.failed")));
    }

    fn bytes_stream(parts: &[&str]) -> impl Stream<Item = Result<Bytes, reqwest::Error>> + Unpin + use<> {
        futures_util::stream::iter(parts.iter().map(|p| Ok(Bytes::from(p.to_string()))).collect::<Vec<_>>())
    }

    #[tokio::test]
    async fn adapter_handles_split_chunks_and_json() {
        let s = ResponsesStream::new(
            bytes_stream(&[
                "data: {\"id\":\"c\",\"model\":\"m\",\"choi",
                "ces\":[{\"delta\":{\"content\":\"a\"}}]}\n\ndata: [DO",
                "NE]\n\n",
            ]),
            true,
        );
        let out: Vec<Bytes> = s.map(|r| r.unwrap()).collect().await;
        let txt = String::from_utf8(out.concat()).unwrap();
        assert!(txt.starts_with("event: response.created\n"), "{txt}");
        assert!(txt.trim_end().ends_with('}') && txt.contains("event: response.completed"), "{txt}");
        let s = ResponsesStream::new(
            bytes_stream(&["{\"id\":\"c\",\"model\":\"m\",\"choices\":[{\"mess", "age\":{\"content\":\"yo\"}}]}"]),
            false,
        );
        let out: Vec<Bytes> = s.map(|r| r.unwrap()).collect().await;
        let v: Value = serde_json::from_slice(&out.concat()).unwrap();
        assert_eq!(v["output"][0]["content"][0]["text"], "yo");
        // a body that is not a chat completion is returned untouched
        let s = ResponsesStream::new(bytes_stream(&["{\"x\":1}"]), false);
        let out: Vec<Bytes> = s.map(|r| r.unwrap()).collect().await;
        assert_eq!(out.concat(), b"{\"x\":1}");
    }
}
