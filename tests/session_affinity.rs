//! Session affinity forwarding and per-request cache attribution (ARCHITECTURE §20, "Session affinity").
mod common;
mod rigx;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const SESSION_HEADERS: [&str; 6] =
    ["x-llm-flow-id", "x-claude-code-session-id", "x-session-id", "x-session-affinity", "x-grok-conv-id", "x-grok-session-id"];

#[derive(Clone, Default)]
struct Seen(Arc<Mutex<Vec<(String, HeaderMap, Value)>>>);

#[derive(Clone)]
struct Eng {
    name: String,
    seen: Seen,
}

async fn chat(State(e): State<Eng>, headers: HeaderMap, body: Bytes) -> Response {
    let v: Value = serde_json::from_slice(&body).unwrap();
    e.seen.0.lock().unwrap().push((e.name.clone(), headers, v));
    Json(json!({"id": "c1", "object": "chat.completion", "model": "chat-up",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 3, "total_tokens": 103, "prompt_tokens_details": {"cached_tokens": 60}}}))
    .into_response()
}

const EXTRA: &str = r#"
[models.rmt]
tier="remote"
driver="remote_http"
base_url="http://unused/v1"
upstream_model="rmt-up"
[aliases.rmt-alias]
strategy="pinned"
target="rmt"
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
[aliases.local-qwen]
strategy="pinned"
target="qwen"
"#;

fn sha(s: &str) -> String {
    hex::encode(Sha256::digest(s.as_bytes()))
}

struct World {
    rig: rigx::XRig,
    seen: Seen,
    http: reqwest::Client,
}

async fn world(extra: &str) -> World {
    let seen = Seen::default();
    let s2 = seen.clone();
    let rig = rigx::rig(&format!("{}{EXTRA}{extra}", rigx::CFG), move |n| {
        let e = Eng { name: n.into(), seen: s2.clone() };
        Router::new().route("/chat/completions", post(chat)).with_state(e)
    })
    .await;
    World { rig, seen, http: reqwest::Client::new() }
}

impl World {
    async fn chat(&self, model: &str, hdrs: &[(&str, &str)], extra: Value) -> reqwest::Response {
        let mut b = json!({"model": model, "messages": [{"role": "user", "content": "x"}]});
        for (k, v) in extra.as_object().into_iter().flatten() {
            b[k] = v.clone();
        }
        let mut rb = self.http.post(format!("http://{}/v1/chat/completions", self.rig.addr)).json(&b);
        for (k, v) in hdrs {
            rb = rb.header(*k, *v);
        }
        rb.send().await.unwrap()
    }
    fn last(&self) -> (String, HeaderMap, Value) {
        self.seen.0.lock().unwrap().last().cloned().unwrap()
    }
    async fn ring_until(&self, f: impl Fn(&vram_router::metrics::TrafficEntry) -> bool) -> vram_router::metrics::TrafficEntry {
        for _ in 0..200 {
            if let Some(e) = self.rig.sched.metrics.traffic(50).into_iter().find(|e| f(e)) {
                return e;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        panic!("no matching traffic entry: {:?}", self.rig.sched.metrics.traffic(50));
    }
}

#[tokio::test]
async fn every_session_header_reaches_a_local_engine_case_insensitively() {
    let w = world("").await;
    for h in SESSION_HEADERS {
        let upper = h.to_ascii_uppercase();
        let r = w.chat("local-qwen", &[(upper.as_str(), "sess-1")], json!({})).await;
        assert_eq!(r.status(), 200);
        let (name, hdrs, _) = w.last();
        assert_eq!(name, "qwen");
        assert_eq!(hdrs[h], "sess-1", "{h} must reach the engine");
        for other in SESSION_HEADERS.iter().filter(|o| **o != h) {
            assert!(!hdrs.contains_key(*other), "{other} was not sent");
        }
    }
}

#[tokio::test]
async fn invalid_session_values_are_dropped_not_repaired() {
    let w = world("").await;
    let long = "a".repeat(257);
    let ok256 = "b".repeat(256);
    let r = w.chat("local-qwen", &[("x-session-id", long.as_str()), ("x-grok-conv-id", ok256.as_str())], json!({})).await;
    assert_eq!(r.status(), 200);
    let (_, hdrs, _) = w.last();
    assert!(!hdrs.contains_key("x-session-id"), "257 bytes is over the cap");
    assert_eq!(hdrs["x-grok-conv-id"].len(), 256);
    // control characters and non-ASCII bytes
    let rb = w
        .http
        .post(format!("http://{}/v1/chat/completions", w.rig.addr))
        .header("x-llm-flow-id", reqwest::header::HeaderValue::from_bytes(b"a\tb").unwrap())
        .header("x-claude-code-session-id", reqwest::header::HeaderValue::from_bytes("caf\u{e9}".as_bytes()).unwrap())
        .json(&json!({"model": "local-qwen", "messages": []}));
    assert_eq!(rb.send().await.unwrap().status(), 200);
    let (_, hdrs, _) = w.last();
    assert!(!hdrs.contains_key("x-llm-flow-id") && !hdrs.contains_key("x-claude-code-session-id"), "{hdrs:?}");
}

#[tokio::test]
async fn remote_tier_never_gets_session_headers() {
    let w = world("").await;
    let r = w.chat("rmt-alias", &SESSION_HEADERS.map(|h| (h, "sess-r")), json!({})).await;
    assert_eq!(r.status(), 200);
    let (name, hdrs, _) = w.last();
    assert_eq!(name, "rmt");
    for h in SESSION_HEADERS {
        assert!(!hdrs.contains_key(h), "{h} leaked to a remote-tier model");
    }
}

#[tokio::test]
async fn body_session_id_is_untouched_also_through_the_responses_translation() {
    let w = world("").await;
    w.chat("local-qwen", &[], json!({"session_id": "body-sess", "temperature": 0.2})).await;
    assert_eq!(w.last().2["session_id"], "body-sess");
    let r = w
        .http
        .post(format!("http://{}/v1/responses", w.rig.addr))
        .header("x-session-affinity", "hdr-sess")
        .json(&json!({"model": "resp", "input": "hi", "session_id": "resp-sess"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    let (name, hdrs, body) = w.last();
    assert_eq!(name, "chatonly");
    assert_eq!(body["session_id"], "resp-sess");
    assert_eq!(hdrs["x-session-affinity"], "hdr-sess");
}

#[tokio::test]
async fn traffic_entry_carries_key_name_session_hash_and_cache_split() {
    let key = format!("\n[[server.api_keys]]\nname=\"code-client\"\nkey_sha256=\"{}\"\nallowed_aliases=[\"*\"]\n", sha("secret-token"));
    let w = world(&key).await;
    let r = w
        .http
        .post(format!("http://{}/v1/chat/completions", w.rig.addr))
        .bearer_auth("secret-token")
        .header("x-claude-code-session-id", "my-session")
        .json(&json!({"model": "local-qwen", "messages": []}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    r.bytes().await.unwrap();
    let e = w.ring_until(|e| e.alias == "local-qwen").await;
    assert_eq!(e.key, "code-client");
    assert_eq!(e.session, &sha("my-session")[..8]);
    assert_eq!((e.prompt_tokens, e.cached_tokens, e.cache_creation_tokens, e.slot), (Some(100), Some(60), None, None));
    let j = serde_json::to_string(&e).unwrap();
    assert!(!j.contains("my-session") && !j.contains("secret-token"), "{j}");

    // a request without session and key: empty hash, key `none`
    let n = w.chat("local-qwen", &[], json!({})).await.status();
    assert_eq!(n, 401, "keys are configured, so an anonymous request is refused");

    // Prometheus: bounded labels, no session label
    let t = w.rig.sched.metrics.render(&w.rig.sched);
    assert!(t.contains("vram_router_prompt_tokens_total{alias=\"local-qwen\",kind=\"cached\"} 60"), "{t}");
    assert!(t.contains("vram_router_prompt_tokens_total{alias=\"local-qwen\",kind=\"new\"} 40"), "{t}");
    assert!(t.contains("vram_router_requests_with_session_total{alias=\"local-qwen\",has_session=\"true\"} 1"), "{t}");
    assert!(!t.contains(&sha("my-session")[..8]) && !t.contains("my-session"));
}

#[tokio::test]
async fn open_gateway_records_key_none_and_body_session_hash() {
    let w = world("").await;
    w.chat("local-qwen", &[], json!({"session_id": "only-body"})).await.bytes().await.unwrap();
    let e = w.ring_until(|e| e.alias == "local-qwen").await;
    assert_eq!((e.key.as_str(), e.session.as_str()), ("none", &sha("only-body")[..8]));
    w.chat("local-qwen", &[], json!({})).await.bytes().await.unwrap();
    for _ in 0..200 {
        if w.rig.sched.metrics.render(&w.rig.sched).contains("has_session=\"false\"} 1") {
            return;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    panic!("no has_session=false series");
}

#[tokio::test]
async fn daily_stats_gain_cached_tokens_and_a_key_breakdown() {
    let w = world("").await;
    w.chat("local-qwen", &[], json!({})).await.bytes().await.unwrap();
    w.ring_until(|e| e.alias == "local-qwen").await;
    let v = w.rig.sched.metrics.daily().report(vram_router::metrics::now_ms(), 1).await;
    let d = &v["days"][0];
    assert_eq!(d["tokens_cached"], 60);
    assert_eq!(d["by_key"][0]["name"], "none");
    assert_eq!(d["by_key"][0]["tokens_cached"], 60);
}

#[tokio::test]
async fn slot_poll_exposes_occupancy_in_status_and_metrics() {
    let cfg = common::CFG.replace("[models.qwen]\n", "[models.qwen]\nslots_stats_path = \"/slots\"\n");
    let rig = common::rig_with(&cfg).await;
    assert_eq!(rig.chat("qwen", json!({})).await.status(), 200);
    let http = reqwest::Client::new();
    vram_router::slotstats::poll_once(&rig.sched, &rig.sched.metrics, &http).await;
    let t = rig.sched.metrics.render(&rig.sched);
    assert!(t.contains("vram_router_engine_slots{model=\"qwen\",state=\"idle\"} 1"), "{t}");
    let admin = common::serve_admin(&rig, None).await;
    let v: Value = http.get(format!("{admin}/admin/api/status")).send().await.unwrap().json().await.unwrap();
    assert_eq!(v["slots"]["qwen"]["total"], 1);
    assert!(v["slots"].get("coder").is_none(), "models without slots_stats_path are not polled");
}
