//! Request path of API models: authorize (name or access group), pick a deployment under budget, call the provider, account
//! the spend from `usage`. No pool lock, no model swap, no activity guard: a deployment is always Hot and independent of the
//! local GPU pool. No retry or fallback to another deployment after a request was sent (spend would be ambiguous).
use super::mgmt::lerr;
use super::{Dep, Reservation, cost_usd};
use crate::config::Config;
use crate::gateway::{AppState, authorize_groups, priority, req_id};
use crate::metrics::Trace;
use crate::providers::Provider;
use crate::providers::anthropic::{self, StreamTranslator, ThinkingMode};
use axum::Json;
use axum::body::{Body, Bytes};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use futures_util::{Stream, StreamExt};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

/// Bound on waiting for the provider's response headers / a whole non-streamed body.
const RESPONSE_TIMEOUT: Duration = Duration::from_secs(600);
/// Largest non-streamed success body, largest error body and longest SSE line accepted from a provider. Bigger ones are
/// refused (502 `upstream_response_too_large`) so a misbehaving endpoint cannot exhaust the router's memory.
const MAX_BODY_BYTES: usize = 32 * 1024 * 1024;
const MAX_ERROR_BYTES: usize = 64 * 1024;
const MAX_SSE_LINE_BYTES: usize = 1024 * 1024;

/// Longest line seen in `chunk` (continuing a line of `run` bytes already open) and the length of the line left open at
/// its end. Every segment between newlines counts, so one huge chunk that ends with `\n` cannot slip under the cap.
fn line_lengths(run: usize, chunk: &[u8]) -> (usize, usize) {
    let mut longest = 0;
    let mut cur = run;
    let mut segs = chunk.split(|c| *c == b'\n').peekable();
    while let Some(seg) = segs.next() {
        cur = cur.saturating_add(seg.len());
        longest = longest.max(cur);
        if segs.peek().is_some() {
            cur = 0; // a newline follows: the next segment starts a fresh line
        }
    }
    (longest, cur)
}

enum ReadErr {
    TooLarge,
    Failed,
}

/// Read a response body incrementally, giving up as soon as it exceeds `cap` (the rest is never buffered).
async fn read_capped(mut up: reqwest::Response, cap: usize) -> Result<Bytes, ReadErr> {
    if up.content_length().is_some_and(|n| n > cap as u64) {
        return Err(ReadErr::TooLarge);
    }
    let mut buf: Vec<u8> = Vec::new();
    loop {
        match up.chunk().await {
            Ok(Some(c)) => {
                if buf.len() + c.len() > cap {
                    return Err(ReadErr::TooLarge);
                }
                buf.extend_from_slice(&c);
            }
            Ok(None) => return Ok(Bytes::from(buf)),
            Err(_) => return Err(ReadErr::Failed),
        }
    }
}

fn wants_stream(path: &str, v: &Value) -> bool {
    crate::gateway::stream::wants_stream(path, v)
}

fn usage_of(v: &Value) -> Option<&Value> {
    [v.get("usage"), v.pointer("/response/usage")].into_iter().flatten().find(|u| u.is_object())
}

/// Output assumed when the client sets no `max_tokens`-style limit (reserved against the budget, and the cap of the
/// no-usage fallback). Without a client limit the reservation is a heuristic, not a bound.
const DEFAULT_MAX_OUT_TOKENS: u64 = 4096;
const MAX_OUT_TOKENS_CAP: u64 = 1_000_000;

/// Rough token estimates: ~3 bytes/characters per token is deliberately on the cautious (high) side for English and code.
fn tokens_of(len: usize) -> u64 {
    (len as u64).div_ceil(3)
}

/// Most choices (`n` / `best_of`) one request may ask for; more is clamped in the request that is sent upstream.
const MAX_CHOICES: u64 = 128;
const OUT_KEYS: [&str; 3] = ["max_tokens", "max_completion_tokens", "max_output_tokens"];

/// A positive number the way a provider would read it: integers and whole-ish floats (`4096.0`), rounded up.
fn num_of(v: &Value) -> Option<u64> {
    v.as_u64().or_else(|| v.as_f64().filter(|f| f.is_finite() && *f >= 0.0).map(|f| f.ceil() as u64))
}

/// Output the client allows per choice: the MAXIMUM of every limit key it sent (providers do not agree on which key wins),
/// the default when it sent none.
fn out_limit(body: &Value) -> u64 {
    OUT_KEYS.iter().filter_map(|k| body.get(*k).and_then(num_of)).max().unwrap_or(DEFAULT_MAX_OUT_TOKENS).clamp(1, MAX_OUT_TOKENS_CAP)
}

/// Choices generated (and billed) per request: the largest of `n` and `best_of`, at least 1.
fn choices_of(body: &Value) -> u64 {
    ["n", "best_of"].iter().filter_map(|k| body.get(*k).and_then(num_of)).max().unwrap_or(1).clamp(1, MAX_CHOICES)
}

/// Make the body that is sent upstream carry exactly what was reserved: every output-limit key is clamped to the reserved
/// per-choice cap and `n` / `best_of` to the reserved number of choices (a key the client did not send stays absent).
fn bind_to_reservation(body: &mut Value, out: u64) {
    let Some(o) = body.as_object_mut() else { return };
    for k in OUT_KEYS {
        if let Some(n) = o.get(k).and_then(num_of) {
            o.insert(k.into(), json!(n.clamp(1, out)));
        }
    }
    for k in ["n", "best_of"] {
        if let Some(n) = o.get(k).and_then(num_of) {
            o.insert(k.into(), json!(n.clamp(1, MAX_CHOICES)));
        }
    }
}

/// `(input tokens, total output cap)` estimated from the client's request body: the largest output limit times the number
/// of choices.
fn estimate_tokens(body: &Value) -> (u64, u64) {
    let input = tokens_of(body.to_string().len());
    (input, out_limit(body).saturating_mul(choices_of(body)))
}

/// Characters of generated text in a chunk (`delta`) or a complete response (`message`): content, reasoning, tool calls.
fn text_chars(v: &Value) -> usize {
    fn s(v: Option<&Value>) -> usize {
        match v {
            Some(Value::String(t)) => t.len(),
            Some(Value::Array(a)) => a.iter().map(|p| s(p.get("text"))).sum(),
            _ => 0,
        }
    }
    let Some(choices) = v.get("choices").and_then(Value::as_array) else { return 0 };
    choices
        .iter()
        .map(|c| {
            let m = c.get("delta").or_else(|| c.get("message"));
            let direct = s(c.get("text"));
            let msg = m.map_or(0, |m| {
                s(m.get("content"))
                    + s(m.get("reasoning_content"))
                    + s(m.get("reasoning"))
                    + m.get("tool_calls")
                        .and_then(Value::as_array)
                        .map_or(0, |t| t.iter().map(|t| s(t.pointer("/function/name")) + s(t.pointer("/function/arguments"))).sum())
            });
            direct + msg
        })
        .sum()
}

/// Settles the budget reservation of a request when dropped, so a client that leaves mid-stream (or any other end of the
/// stream) is still accounted for: the real `usage` when the provider reported it, otherwise an estimate from what was
/// sent and received (input estimate + generated characters / 3, never more than the output cap that was reserved).
struct Meter {
    dep: Arc<Dep>,
    api: Arc<super::ApiModels>,
    resv: Option<Reservation>,
    usage: Option<Value>,
    /// Usage an Anthropic stream reported so far, final or not (a cut stream never reaches the final usage frame).
    partial: Option<Value>,
    in_tokens: u64,
    max_out: u64,
    out_chars: usize,
}
impl Meter {
    fn sync(&mut self, p: &SseProc) {
        if p.usage.is_some() {
            self.usage = p.usage.clone();
        }
        self.out_chars = p.out_chars;
    }
}
impl Meter {
    /// Cost of a request that ended without final usage: the estimate (input estimate + generated characters / 3, capped at
    /// the reserved output), raised to what the provider reported before the stream broke.
    fn fallback_cost(&self) -> f64 {
        let out = tokens_of(self.out_chars).min(self.max_out);
        let estimate = self.in_tokens as f64 * self.dep.prices.input + out as f64 * self.dep.prices.output;
        match &self.partial {
            Some(p) => estimate.max(cost_usd(&self.dep.prices, p)),
            None => estimate,
        }
    }
}
impl Drop for Meter {
    fn drop(&mut self) {
        let Some(resv) = self.resv.take() else { return };
        let cost = match &self.usage {
            Some(u) => cost_usd(&self.dep.prices, u),
            None => self.fallback_cost(),
        };
        resv.settle(self.api.now_ms(), cost);
    }
}

/// Line-oriented SSE rewrite: records `usage`, drops the extra usage chunk when the client did not ask for it, and reports
/// the deployment's `model_name` as `model`.
struct SseProc {
    buf: Vec<u8>,
    strip_usage: bool,
    skip_blank: bool,
    model: String,
    usage: Option<Value>,
    /// Generated characters seen so far (the no-usage fallback of `Meter`).
    out_chars: usize,
}

impl SseProc {
    fn line(&mut self, raw: &[u8]) -> Option<Vec<u8>> {
        let line = raw.strip_suffix(b"\r").unwrap_or(raw);
        if line.is_empty() {
            if std::mem::take(&mut self.skip_blank) {
                return None;
            }
            return Some(b"\n".to_vec());
        }
        self.skip_blank = false;
        if let Some(rest) = line.strip_prefix(b"data:") {
            let payload = rest.strip_prefix(b" ").unwrap_or(rest);
            if payload != b"[DONE]" {
                if let Ok(mut v) = serde_json::from_slice::<Value>(payload) {
                    self.out_chars = self.out_chars.saturating_add(text_chars(&v));
                    if let Some(u) = usage_of(&v) {
                        self.usage = Some(u.clone());
                        if self.strip_usage {
                            if v.get("choices").and_then(Value::as_array).is_none_or(|c| c.is_empty()) {
                                self.skip_blank = true;
                                return None;
                            }
                            v.as_object_mut().map(|o| o.remove("usage"));
                        }
                    }
                    if v.get("model").is_some_and(Value::is_string) {
                        v["model"] = json!(self.model);
                    }
                    return Some(format!("data: {v}\n").into_bytes());
                }
            }
        }
        let mut out = line.to_vec();
        out.push(b'\n');
        Some(out)
    }

    fn feed(&mut self, b: &[u8]) -> Vec<Bytes> {
        self.buf.extend_from_slice(b);
        let mut out = Vec::new();
        while let Some(i) = self.buf.iter().position(|c| *c == b'\n') {
            let raw: Vec<u8> = self.buf.drain(..=i).collect();
            if let Some(l) = self.line(&raw[..raw.len() - 1]) {
                out.push(Bytes::from(l));
            }
        }
        out
    }

    fn finish(&mut self) -> Vec<Bytes> {
        let rest = std::mem::take(&mut self.buf);
        if rest.is_empty() { vec![] } else { self.line(&rest).map(Bytes::from).into_iter().collect() }
    }
}

type UpStream = Pin<Box<dyn Stream<Item = Result<Bytes, reqwest::Error>> + Send>>;

struct StreamState {
    up: UpStream,
    proc: SseProc,
    meter: Meter,
    idle: Duration,
    tr: Trace,
    out: VecDeque<Bytes>,
    done: bool,
    /// Bytes received since the last newline (bounds the SSE line buffer, also inside the Anthropic translator).
    line_run: usize,
    /// Anthropic Messages SSE -> OpenAI chunks (its frames then go through `proc` like any OpenAI-compatible stream).
    xlate: Option<StreamTranslator>,
}

fn thinking_mode(d: &Dep) -> ThinkingMode {
    match d.info.get("anthropic_thinking").and_then(Value::as_str) {
        Some("adaptive") => ThinkingMode::Adaptive,
        Some("off") => ThinkingMode::Off,
        _ => ThinkingMode::Budget,
    }
}

fn error_event(kind: &str, msg: &str) -> Bytes {
    Bytes::from(format!("data: {}\n\n", json!({"error": {"type": kind, "message": msg}})))
}

fn fail(mut tr: Trace, r: Response) -> Response {
    tr.set_status(r.status().as_u16());
    tr.complete();
    r
}

pub async fn handle(
    st: &AppState,
    cfg: &Arc<Config>,
    headers: &HeaderMap,
    v: Value,
    path: &'static str,
    model: &str,
    deps: Vec<Arc<Dep>>,
) -> Response {
    let prio = priority(headers);
    let mut tr = st.metrics.begin(req_id(headers).to_string(), model, prio.label());
    tr.set_alias(model);
    // A key may use a deployment when its allowed list has the model name, `*`, or one of the deployment's access groups.
    // Paid cloud models are never served without a key: with no `api_keys` configured the gateway has no way to tell callers apart.
    if cfg.server.api_keys.is_empty() {
        return fail(
            tr,
            lerr(StatusCode::UNAUTHORIZED, "api_key_required", "API models need a configured API key (server.api_keys is empty)"),
        );
    }
    let mut denied = None;
    let mut allowed = Vec::new();
    for d in deps {
        match authorize_groups(cfg, headers, model, &d.access_groups) {
            None => allowed.push(d),
            Some(r) => denied = Some(r),
        }
    }
    if allowed.is_empty() {
        return fail(
            tr,
            denied.unwrap_or_else(|| lerr(StatusCode::FORBIDDEN, "alias_not_allowed", format!("key not allowed for {model}"))),
        );
    }
    let now = st.api.now_ms();
    let mut v = v;
    let (in_tokens, max_out) = estimate_tokens(&v);
    let per_choice = out_limit(&v);
    bind_to_reservation(&mut v, per_choice);
    let mut budget_err = None;
    let mut chosen = None;
    for d in allowed {
        // An Anthropic deployment is reserved against the TRANSLATED request: its `max_tokens` is what the provider may
        // generate (it can exceed the client's limit, e.g. room for a thinking budget).
        let mut translated = None;
        let mut out_cap = max_out;
        if d.provider == Provider::Anthropic && path == "/chat/completions" {
            let opts = anthropic::Options { thinking: thinking_mode(&d), ..Default::default() };
            match anthropic::to_request_with(&v, &d.upstream, &opts) {
                Ok(b) => {
                    out_cap = b.get("max_tokens").and_then(Value::as_u64).unwrap_or(DEFAULT_MAX_OUT_TOKENS).clamp(1, MAX_OUT_TOKENS_CAP);
                    translated = Some(b);
                }
                Err(e) => return fail(tr, lerr(StatusCode::BAD_REQUEST, "invalid_request", e)),
            }
        }
        let est = in_tokens as f64 * d.prices.input + out_cap as f64 * d.prices.output;
        match d.reserve(now, est) {
            Ok(r) => {
                chosen = Some((d, r, translated, out_cap));
                break;
            }
            Err(m) => {
                budget_err.get_or_insert(m);
            }
        }
    }
    // The reservation lives until the request ends: every early return below releases it without charging.
    let Some((dep, resv, translated, max_out)) = chosen else {
        return fail(tr, lerr(StatusCode::BAD_REQUEST, "budget_exceeded", budget_err.unwrap_or_default()));
    };
    let anth = dep.provider == Provider::Anthropic;
    if anth && path != "/chat/completions" {
        return fail(tr, lerr(StatusCode::BAD_REQUEST, "invalid_request", "anthropic deployments only serve /v1/chat/completions"));
    }
    tr.set_backend(&format!("api:{}", dep.provider.name()), 0, 0, false);

    let mut body = v;
    let stream = wants_stream(path, &body);
    let asked = body.pointer("/stream_options/include_usage").and_then(Value::as_bool) == Some(true);
    let mut strip_usage = false;
    let (url, req_headers) = if anth {
        body = translated.expect("an anthropic request was translated for its reservation");
        strip_usage = stream && !asked;
        let base = dep.base_url();
        let url = if base.ends_with("/v1") { format!("{base}/messages") } else { format!("{base}/v1/messages") };
        (url, anthropic::request_headers(&dep.key, &[]))
    } else {
        body["model"] = json!(dep.upstream);
        if stream && matches!(path, "/chat/completions" | "/completions") && !asked {
            match body.get_mut("stream_options").and_then(Value::as_object_mut) {
                Some(o) => {
                    o.insert("include_usage".into(), json!(true));
                }
                None => body["stream_options"] = json!({"include_usage": true}),
            }
            strip_usage = true;
        }
        (format!("{}{}", dep.base_url(), path), vec![("authorization".to_string(), format!("Bearer {}", dep.key))])
    };
    if stream {
        tr.set_stream();
    }
    let mut rb = st.api_http.post(url).json(&body);
    for (k, v) in req_headers {
        rb = rb.header(k, v);
    }
    if let Some(a) = headers.get(header::ACCEPT) {
        rb = rb.header(header::ACCEPT, a);
    }
    let up = match tokio::time::timeout(RESPONSE_TIMEOUT, rb.send()).await {
        Err(_) => {
            dep.note_error("upstream timeout");
            return fail(tr, lerr(StatusCode::GATEWAY_TIMEOUT, "upstream_timeout", format!("{model}: no response from the provider")));
        }
        Ok(Err(e)) => {
            let m = e.without_url().to_string();
            dep.note_error(&format!("unreachable: {m}"));
            return fail(tr, lerr(StatusCode::BAD_GATEWAY, "upstream_unreachable", format!("{model}: {m}")));
        }
        Ok(Ok(r)) => r,
    };
    let status = up.status();
    tr.set_status(status.as_u16());
    let ct = up.headers().get(header::CONTENT_TYPE).cloned();
    let mut rb = Response::builder().status(status.as_u16());
    if let Ok(hv) = HeaderValue::from_str(model) {
        rb = rb.header("x-resolved-model", hv.clone()).header("x-alias", hv);
    }
    if !status.is_success() {
        dep.note_error(&format!("HTTP {}", status.as_u16()));
        let bytes = match tokio::time::timeout(RESPONSE_TIMEOUT, read_capped(up, MAX_ERROR_BYTES)).await {
            Ok(Ok(b)) => b,
            Ok(Err(ReadErr::TooLarge)) => {
                return fail(
                    tr,
                    lerr(StatusCode::BAD_GATEWAY, "upstream_response_too_large", format!("{model}: the provider error body is too large")),
                );
            }
            _ => Bytes::new(),
        };
        tr.complete();
        if anth {
            let j: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
            let (code, out) = anthropic::translate_error(status.as_u16(), &j);
            return (StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_GATEWAY), Json(out)).into_response();
        }
        if let Some(ct) = ct {
            rb = rb.header(header::CONTENT_TYPE, ct);
        }
        return rb.body(Body::from(bytes)).unwrap();
    }
    dep.clear_error();
    let meter =
        Meter { dep: dep.clone(), api: st.api.clone(), resv: Some(resv), usage: None, partial: None, in_tokens, max_out, out_chars: 0 };
    if stream {
        let st_ = StreamState {
            up: Box::pin(up.bytes_stream()),
            proc: SseProc { buf: vec![], strip_usage, skip_blank: false, model: model.to_string(), usage: None, out_chars: 0 },
            meter,
            idle: Duration::from_secs(cfg.server.stream_idle_timeout_s.max(1)),
            tr,
            out: VecDeque::new(),
            done: false,
            line_run: 0,
            xlate: anth.then(|| StreamTranslator::new(model, true)),
        };
        let s = futures_util::stream::unfold(st_, |mut s| async move {
            loop {
                if let Some(b) = s.out.pop_front() {
                    s.tr.chunk(&b);
                    return Some((Ok::<Bytes, std::io::Error>(b), s));
                }
                if s.done {
                    s.tr.complete();
                    return None;
                }
                match tokio::time::timeout(s.idle, s.up.next()).await {
                    Err(_) => {
                        s.out
                            .push_back(error_event("stream_idle_timeout", &format!("no data from the provider for {}s", s.idle.as_secs())));
                        s.done = true;
                    }
                    Ok(None) => {
                        let mut rest = Vec::new();
                        if let Some(x) = s.xlate.as_mut() {
                            for f in x.finish() {
                                rest.extend(s.proc.feed(&f));
                            }
                        }
                        rest.extend(s.proc.finish());
                        s.out.extend(rest);
                        // usage that only appears while flushing at EOF (translator `finish()`, a last frame without newline)
                        s.meter.sync(&s.proc);
                        s.done = true;
                    }
                    Ok(Some(Ok(b))) => {
                        let (longest, run) = line_lengths(s.line_run, &b);
                        s.line_run = run;
                        if longest > MAX_SSE_LINE_BYTES {
                            // dropping the state drops the upstream connection; whatever usage was seen is still charged
                            s.out.push_back(error_event("upstream_response_too_large", "the provider sent an oversized stream line"));
                            s.done = true;
                            s.meter.sync(&s.proc);
                            continue;
                        }
                        let o = match s.xlate.as_mut() {
                            Some(x) => x.push(&b).iter().flat_map(|f| s.proc.feed(f)).collect(),
                            None => s.proc.feed(&b),
                        };
                        s.out.extend(o);
                        s.meter.sync(&s.proc);
                        s.meter.partial = s.xlate.as_ref().and_then(StreamTranslator::partial_usage);
                    }
                    Ok(Some(Err(e))) => {
                        s.out.push_back(error_event("upstream_error", &format!("provider stream failed: {}", e.without_url())));
                        s.done = true;
                    }
                }
            }
        });
        return rb
            .header(header::CONTENT_TYPE, "text/event-stream")
            .header(header::CACHE_CONTROL, "no-cache")
            .header("x-accel-buffering", "no")
            .body(Body::from_stream(s))
            .unwrap();
    }
    let mut meter = meter;
    let bytes = match tokio::time::timeout(RESPONSE_TIMEOUT, read_capped(up, MAX_BODY_BYTES)).await {
        Ok(Ok(b)) => b,
        Ok(Err(ReadErr::TooLarge)) => {
            dep.note_error("response body too large");
            return fail(
                tr,
                lerr(StatusCode::BAD_GATEWAY, "upstream_response_too_large", format!("{model}: the provider response is too large")),
            );
        }
        _ => {
            dep.note_error("response body failed");
            return fail(tr, lerr(StatusCode::BAD_GATEWAY, "upstream_error", format!("{model}: the provider response could not be read")));
        }
    };
    // Accounting and rewriting depend on the body parsing as JSON, not on the Content-Type the provider declared.
    let parsed = serde_json::from_slice::<Value>(&bytes).map(|j| if anth { anthropic::from_response(&j, model) } else { j });
    let out = match parsed {
        Ok(mut j) => {
            meter.usage = usage_of(&j).cloned();
            meter.out_chars = text_chars(&j);
            if j.get("model").is_some_and(Value::is_string) {
                j["model"] = json!(model);
            }
            Bytes::from(j.to_string())
        }
        _ => {
            meter.out_chars = bytes.len();
            bytes
        }
    };
    drop(meter);
    tr.complete();
    if let Some(ct) = ct {
        rb = rb.header(header::CONTENT_TYPE, ct);
    }
    rb.body(Body::from(out)).unwrap().into_response()
}

#[cfg(test)]
mod line_tests {
    use super::*;

    #[test]
    fn line_lengths_counts_every_segment() {
        // one huge line closed by a newline in the same chunk
        let mut big = vec![b'a'; MAX_SSE_LINE_BYTES + 10];
        big.push(b'\n');
        let (longest, open) = line_lengths(0, &big);
        assert!(longest > MAX_SSE_LINE_BYTES);
        assert_eq!(open, 0);
        // continuation of an open line, no newline
        assert_eq!(line_lengths(5, b"abc"), (8, 8));
        // continuation closed by a newline, then a short open tail
        assert_eq!(line_lengths(5, b"ab\ncd"), (7, 2));
        assert_eq!(line_lengths(0, b""), (0, 0));
    }
}
