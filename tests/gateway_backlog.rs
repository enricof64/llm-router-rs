//! Gateway backlog (ARCHITECTURE §20): multipart caps and duplicate fields, ride admission for streamed uploads, request
//! header forwarding, and `/v1/responses` translation for chat-only engines.
mod rigx;
use axum::body::Bytes;
use axum::extract::{Multipart, State};
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use serde_json::{Value, json};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tokio::sync::Notify;

const MIB: usize = 1024 * 1024;

#[derive(Clone, Default)]
struct Seen {
    /// (model name, request headers, JSON body) of every chat/completions call.
    chat: Arc<Mutex<Vec<(String, HeaderMap, Value)>>>,
    stt_hits: Arc<AtomicUsize>,
    /// Ride test: the first transcription announces itself on `entered` and waits for `release`.
    entered: Arc<Notify>,
    release: Arc<Notify>,
    hold_first: Arc<AtomicUsize>,
}

#[derive(Clone)]
struct Eng {
    name: String,
    seen: Seen,
}

async fn chat(State(e): State<Eng>, headers: HeaderMap, body: Bytes) -> Response {
    let v: Value = serde_json::from_slice(&body).unwrap();
    e.seen.chat.lock().unwrap().push((e.name.clone(), headers, v.clone()));
    let tools = v.get("tools").is_some();
    if v["stream"] == true {
        let mut s = String::new();
        let chunk = |d: Value, fin: Value| {
            format!(
                "data: {}\n\n",
                json!({"id": "chatcmpl-7", "model": "chat-up", "created": 9, "choices": [{"index": 0, "delta": d, "finish_reason": fin}]})
            )
        };
        if tools {
            s += &chunk(
                json!({"role": "assistant", "tool_calls": [{"index": 0, "id": "call_a", "type": "function", "function": {"name": "get_weather", "arguments": ""}}]}),
                Value::Null,
            );
            s += &chunk(json!({"tool_calls": [{"index": 0, "function": {"arguments": "{\"city\":"}}]}), Value::Null);
            s += &chunk(json!({"tool_calls": [{"index": 0, "function": {"arguments": "\"Rome\"}"}}]}), json!("tool_calls"));
        } else {
            s += &chunk(json!({"role": "assistant", "content": "Hel"}), Value::Null);
            s += &chunk(json!({"content": "lo"}), json!("stop"));
        }
        s += &format!(
            "data: {}\n\n",
            json!({"id": "chatcmpl-7", "model": "chat-up", "choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}})
        );
        s += "data: [DONE]\n\n";
        return ([("content-type", "text/event-stream")], s).into_response();
    }
    let msg = if tools {
        json!({"role": "assistant", "content": null, "tool_calls": [{"id": "call_a", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Rome\"}"}}]})
    } else {
        json!({"role": "assistant", "content": "Hello there"})
    };
    Json(json!({"id": "chatcmpl-7", "object": "chat.completion", "created": 9, "model": "chat-up",
        "choices": [{"index": 0, "message": msg, "finish_reason": if tools { "tool_calls" } else { "stop" }}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}}))
    .into_response()
}

async fn transcribe(State(e): State<Eng>, mut mp: Multipart) -> Response {
    e.seen.stt_hits.fetch_add(1, Ordering::SeqCst);
    if e.name == "rider" && e.seen.hold_first.fetch_add(1, Ordering::SeqCst) == 0 {
        e.seen.entered.notify_one();
        e.seen.release.notified().await;
    }
    let mut n = 0usize;
    while let Some(mut f) = mp.next_field().await.unwrap() {
        let is_file = f.name() == Some("file");
        while let Ok(Some(c)) = f.chunk().await {
            if is_file {
                n += c.len();
            }
        }
    }
    Json(json!({"backend": e.name, "bytes": n})).into_response()
}

const EXTRA: &str = r#"
[models.chatonly]
tier="gpu_exclusive"
driver="process"
command="x"
port=7
upstream_model="chat-up"
api="chat_only"
min_free_mib = { gpu0 = 5000 }
[aliases.resp]
strategy="pinned"
target="chatonly"
[aliases.resp-nothink]
strategy="pinned"
target="chatonly"
defaults = { chat_template_kwargs = { enable_thinking = false } }
overrides = { top_p = 0.5 }
[models.rider]
tier="gpu_exclusive"
driver="process"
command="x"
port=8
upstream_model="rider-up"
min_free_mib = { gpu0 = 500 }
rideable = true
max_concurrency = 1
[aliases.stt-ride]
strategy="active"
mode="ride"
fallback="rider"
[aliases.sp]
strategy="spillover"
primary="qwen"
overflow_target="stt-fallback"
queue_timeout_ms=200
"#;

struct World {
    rig: rigx::XRig,
    seen: Seen,
    http: reqwest::Client,
}

async fn world() -> World {
    let seen = Seen::default();
    let s2 = seen.clone();
    let rig = rigx::rig(&format!("{}{EXTRA}", rigx::CFG), move |n| {
        let e = Eng { name: n.into(), seen: s2.clone() };
        Router::new()
            .route("/chat/completions", post(chat))
            .route("/audio/transcriptions", post(transcribe))
            .layer(axum::extract::DefaultBodyLimit::disable())
            .with_state(e)
    })
    .await;
    World { rig, seen, http: reqwest::Client::new() }
}

impl World {
    fn url(&self, p: &str) -> String {
        format!("http://{}{p}", self.rig.addr)
    }
    async fn responses(&self, body: Value) -> reqwest::Response {
        self.http.post(self.url("/v1/responses")).json(&body).send().await.unwrap()
    }
}

// ---------- /v1/responses on a chat-only engine ----------

#[tokio::test]
async fn responses_non_stream_is_translated_both_ways() {
    let w = world().await;
    let r = w
        .responses(json!({"model": "resp", "instructions": "be brief", "input": "hi", "max_output_tokens": 9,
            "tools": [{"type": "function", "name": "get_weather", "parameters": {"type": "object"}}]}))
        .await;
    assert_eq!(r.status(), 200);
    let v: Value = r.json().await.unwrap();
    assert_eq!(v["object"], "response");
    assert_eq!(v["status"], "completed");
    assert_eq!(v["model"], "resp", "alias reported, not the upstream id");
    assert_eq!(v["output"][0]["type"], "function_call");
    assert_eq!(v["output"][0]["name"], "get_weather");
    assert_eq!(v["output"][0]["arguments"], "{\"city\":\"Rome\"}");
    assert_eq!(v["usage"]["input_tokens"], 5);
    let seen = w.seen.chat.lock().unwrap();
    let (name, _, body) = &seen[0];
    assert_eq!(name, "chatonly");
    assert_eq!(body["model"], "chat-up");
    assert_eq!(body["max_tokens"], 9);
    assert_eq!(body["messages"][0], json!({"role": "system", "content": "be brief"}));
    assert_eq!(body["messages"][1], json!({"role": "user", "content": "hi"}));
    assert_eq!(body["tools"][0]["function"]["name"], "get_weather");
}

#[tokio::test]
async fn responses_text_reply_has_a_message_item() {
    let w = world().await;
    let v: Value = w
        .responses(json!({"model": "resp", "input": [{"role": "user", "content": [{"type": "input_text", "text": "yo"}]}]}))
        .await
        .json()
        .await
        .unwrap();
    assert_eq!(v["output"][0]["type"], "message");
    assert_eq!(v["output"][0]["content"][0]["text"], "Hello there");
}

fn events(txt: &str) -> Vec<(String, Value)> {
    txt.split("\n\n")
        .filter(|b| !b.trim().is_empty() && !b.starts_with(':')) // keep-alive comments while the model starts
        .map(|b| {
            let (e, d) = b.split_once("\ndata: ").unwrap_or_else(|| panic!("bad frame {b:?}"));
            (e.trim_start_matches("event: ").to_string(), serde_json::from_str(d).unwrap())
        })
        .collect()
}

#[tokio::test]
async fn responses_stream_text_events() {
    let w = world().await;
    let r = w.responses(json!({"model": "resp", "input": "hi", "stream": true})).await;
    assert_eq!(r.status(), 200);
    assert!(r.headers()["content-type"].to_str().unwrap().starts_with("text/event-stream"));
    let ev = events(&r.text().await.unwrap());
    let names: Vec<&str> = ev.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names.first(), Some(&"response.created"));
    assert_eq!(names.iter().filter(|n| **n == "response.output_text.delta").count(), 2);
    let (last, v) = ev.last().unwrap();
    assert_eq!(last, "response.completed");
    assert_eq!(v["response"]["output"][0]["content"][0]["text"], "Hello");
    assert_eq!(v["response"]["model"], "resp");
    assert_eq!(v["response"]["usage"]["total_tokens"], 7);
    let seen = w.seen.chat.lock().unwrap();
    assert_eq!(seen[0].2["stream_options"]["include_usage"], true);
}

#[tokio::test]
async fn responses_stream_function_call() {
    let w = world().await;
    let r = w
        .responses(json!({"model": "resp", "input": "weather?", "stream": true,
            "tools": [{"type": "function", "name": "get_weather", "parameters": {"type": "object"}}]}))
        .await;
    let ev = events(&r.text().await.unwrap());
    let names: Vec<&str> = ev.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names.iter().filter(|n| **n == "response.function_call_arguments.delta").count(), 2, "{names:?}");
    assert!(names.contains(&"response.function_call_arguments.done"));
    let done = &ev.last().unwrap().1["response"]["output"][0];
    assert_eq!(
        (done["type"].as_str(), done["call_id"].as_str(), done["arguments"].as_str()),
        (Some("function_call"), Some("call_a"), Some("{\"city\":\"Rome\"}"))
    );
}

#[tokio::test]
async fn responses_previous_response_id_is_a_clear_400() {
    let w = world().await;
    let r = w.responses(json!({"model": "resp", "input": "x", "previous_response_id": "resp_1"})).await;
    assert_eq!(r.status(), 400);
    let v: Value = r.json().await.unwrap();
    assert!(v["error"]["message"].as_str().unwrap().contains("previous_response_id"), "{v}");
    assert!(w.seen.chat.lock().unwrap().is_empty(), "nothing reached the engine");
    assert!(
        !w.rig.events().iter().any(|e| e.contains("chatonly")),
        "no model was started for a request that cannot be served: {:?}",
        w.rig.events()
    );
}

#[tokio::test]
async fn responses_alias_defaults_and_overrides_reach_a_chat_only_engine() {
    let w = world().await;
    let r = w.responses(json!({"model": "resp-nothink", "input": "hi", "top_p": 0.9, "top_k": 20})).await;
    assert_eq!(r.status(), 200);
    let seen = w.seen.chat.lock().unwrap();
    let b = &seen[0].2;
    assert_eq!(b["chat_template_kwargs"], json!({"enable_thinking": false}), "{b}");
    assert_eq!(b["top_p"], 0.5, "alias override wins over the client value");
    assert_eq!(b["top_k"], 20, "engine extension passes through");
}

#[tokio::test]
async fn openai_api_models_keep_the_plain_passthrough_for_responses() {
    let w = world().await;
    // `qwen` is a normal (api = openai) model whose mock engine has no /responses: the router must not translate for it.
    let r = w.responses(json!({"model": "qwen", "input": "x"})).await;
    assert_eq!(r.status(), 404, "the engine's own answer is passed through");
    assert!(w.seen.chat.lock().unwrap().is_empty());
}

// ---------- request headers ----------

#[tokio::test]
async fn only_allowlisted_client_headers_reach_the_engine() {
    let w = world().await;
    let r = w
        .http
        .post(w.url("/v1/chat/completions"))
        .header("authorization", "Bearer client-secret")
        .header("cookie", "sid=1")
        .header("x-forwarded-for", "9.9.9.9")
        .header("x-api-key", "k")
        .header("proxy-authorization", "p")
        .header("user-agent", "my-client/1.0")
        .header("accept-language", "it")
        .header("idempotency-key", "idem-1")
        .header("traceparent", "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01")
        .json(&json!({"model": "resp", "messages": [{"role": "user", "content": "x"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    let seen = w.seen.chat.lock().unwrap();
    let h = &seen[0].1;
    for gone in ["authorization", "cookie", "x-forwarded-for", "x-api-key", "proxy-authorization", "x-vr-trusted-internal"] {
        assert!(!h.contains_key(gone), "{gone} must not be forwarded: {h:?}");
    }
    assert_eq!(h["user-agent"], "my-client/1.0");
    assert_eq!(h["accept-language"], "it");
    assert_eq!(h["idempotency-key"], "idem-1");
    assert!(h.contains_key("traceparent") && h.contains_key("x-request-id"));
}

// ---------- multipart ----------

fn text_form(fields: &[(&str, &str)]) -> reqwest::multipart::Form {
    fields.iter().fold(reqwest::multipart::Form::new(), |f, (k, v)| f.text(k.to_string(), v.to_string()))
}
fn file_part(n: usize) -> reqwest::multipart::Part {
    reqwest::multipart::Part::bytes(vec![7u8; n]).file_name("a.wav").mime_str("audio/wav").unwrap()
}
async fn post_form(w: &World, f: reqwest::multipart::Form) -> reqwest::Response {
    w.http.post(w.url("/v1/audio/transcriptions")).multipart(f).send().await.unwrap()
}
async fn err_type(r: reqwest::Response) -> (u16, String) {
    let s = r.status().as_u16();
    let v: Value = r.json().await.unwrap_or_default();
    (s, v["error"]["type"].as_str().unwrap_or("").to_string())
}

#[tokio::test]
async fn buffered_duplicate_model_or_file_is_a_400() {
    let w = world().await;
    let f = text_form(&[("model", "whisper-1"), ("model", "qwen")]).part("file", file_part(100));
    assert_eq!(err_type(post_form(&w, f).await).await, (400, "duplicate_field".into()));
    let f = text_form(&[("model", "whisper-1")]).part("file", file_part(100)).part("file", file_part(100));
    assert_eq!(err_type(post_form(&w, f).await).await, (400, "duplicate_field".into()));
    assert_eq!(w.seen.stt_hits.load(Ordering::SeqCst), 0);
    // a single model and file still work
    let f = text_form(&[("model", "whisper-1"), ("language", "it")]).part("file", file_part(100));
    assert_eq!(post_form(&w, f).await.status(), 200);
}

#[tokio::test]
async fn buffered_form_field_count_is_capped() {
    let w = world().await;
    let names: Vec<String> = (0..70).map(|i| format!("f{i}")).collect();
    let mut f = text_form(&[("model", "whisper-1")]);
    for n in &names {
        f = f.text(n.clone(), "v");
    }
    assert_eq!(post_form(&w, f.part("file", file_part(10))).await.status(), 400);
}

#[tokio::test]
async fn streamed_duplicate_model_is_a_400_before_any_engine_contact() {
    let w = world().await;
    let f = text_form(&[("model", "whisper-1"), ("model", "qwen")]).part("file", file_part(2 * MIB));
    assert_eq!(err_type(post_form(&w, f).await).await, (400, "duplicate_field".into()));
    assert_eq!(w.seen.stt_hits.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn streamed_late_model_or_second_file_is_a_400_and_never_completes_upstream() {
    let w = world().await;
    // a late `model` after the file: refused, the engine only ever saw an unfinished body
    let f = text_form(&[("model", "whisper-1")]).part("file", file_part(2 * MIB)).text("model", "qwen");
    assert_eq!(err_type(post_form(&w, f).await).await, (400, "duplicate_field".into()));
    let f = text_form(&[("model", "whisper-1")]).part("file", file_part(2 * MIB)).part("file", file_part(10));
    assert_eq!(err_type(post_form(&w, f).await).await, (400, "duplicate_field".into()));
    // a late harmless field is fine, and so is a normal upload afterwards
    let f = text_form(&[("model", "whisper-1")]).part("file", file_part(2 * MIB)).text("prompt", "late");
    assert_eq!(post_form(&w, f).await.status(), 200);
}

#[tokio::test]
async fn streamed_field_count_and_size_are_capped() {
    let w = world().await;
    let mut f = text_form(&[("model", "whisper-1")]);
    for i in 0..40 {
        f = f.text(format!("f{i}"), "v");
    }
    let r = post_form(&w, f.part("file", file_part(2 * MIB))).await;
    assert_eq!(err_type(r).await, (400, "bad_multipart".into()));
    let f = text_form(&[("model", "whisper-1"), ("prompt", &"a".repeat(40 * 1024))]).part("file", file_part(2 * MIB));
    assert_eq!(post_form(&w, f).await.status(), 400);
    assert_eq!(w.seen.stt_hits.load(Ordering::SeqCst), 0);
    // normal streamed upload still works
    let f = text_form(&[("language", "it"), ("model", "whisper-1")]).part("file", file_part(2 * MIB));
    let r = post_form(&w, f).await;
    assert_eq!(r.status(), 200);
    assert_eq!(r.json::<Value>().await.unwrap()["bytes"], 2 * MIB);
}

// ---------- ride admission for streamed uploads ----------

#[tokio::test]
async fn streamed_upload_to_a_ride_alias_takes_a_slot_and_is_refused_when_full() {
    let w = world().await;
    w.rig.sched.ensure_hot("rider", vram_router::config::Priority::Interactive).await.unwrap();
    // the first upload occupies the only slot of `rider` (max_concurrency = 1) until released
    let url = w.url("/v1/audio/transcriptions");
    let c = w.http.clone();
    let first = tokio::spawn(async move {
        let f = text_form(&[("model", "stt-ride")]).part("file", file_part(2 * MIB));
        c.post(url).multipart(f).send().await.unwrap().status().as_u16()
    });
    tokio::time::timeout(std::time::Duration::from_secs(10), w.seen.entered.notified()).await.expect("first upload reached the engine");
    // Ride semantics: no free slot -> 503 slots_full (the plain admission path would have let it through).
    let f = text_form(&[("model", "stt-ride")]).part("file", file_part(2 * MIB));
    assert_eq!(err_type(post_form(&w, f).await).await, (503, "slots_full".into()));
    w.seen.release.notify_one();
    assert_eq!(first.await.unwrap(), 200);
    // slot free again
    let f = text_form(&[("model", "stt-ride")]).part("file", file_part(2 * MIB));
    assert_eq!(post_form(&w, f).await.status(), 200);
}
