//! Hardening regressions for API models and the admin API: bounded provider bodies, accounting at EOF and by body shape,
//! cache-token pricing, duration limits, maintenance validation, key overlays vs the config file, scrubbed parse errors.
mod common;
use axum::body::Bytes;
use axum::extract::State;
use axum::response::IntoResponse;
use axum::routing::post;
use axum::{Json, Router};
use common::*;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

const SECRET: &str = "test-master-secret-0123456789";
static N: AtomicUsize = AtomicUsize::new(0);
const ADMIN: &str = "admin-key";
const KA: &str = "key-a";
const KB: &str = "key-b";

fn sha(s: &str) -> String {
    hex::encode(Sha256::digest(s.as_bytes()))
}

struct T {
    rig: Rig,
    admin_url: String,
    cfg_path: PathBuf,
}

/// Spawn an upstream whose `/v1/chat/completions` and `/v1/messages` both answer with `h`.
async fn upstream<F, Fut>(h: F) -> String
where
    F: Fn(Value) -> Fut + Clone + Send + Sync + 'static,
    Fut: std::future::Future<Output = axum::response::Response> + Send + 'static,
{
    #[derive(Clone)]
    struct S<F>(F);
    async fn go<F, Fut>(State(S(f)): State<S<F>>, Json(v): Json<Value>) -> axum::response::Response
    where
        F: Fn(Value) -> Fut + Clone + Send + Sync + 'static,
        Fut: std::future::Future<Output = axum::response::Response> + Send + 'static,
    {
        f(v).await
    }
    let app = Router::new().route("/v1/chat/completions", post(go::<F, Fut>)).route("/v1/messages", post(go::<F, Fut>)).with_state(S(h));
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    url
}

async fn setup_with(extra_cfg: &str) -> T {
    unsafe { std::env::set_var("VR_APIM_SECRET", SECRET) };
    let dir = std::env::temp_dir().join(format!("vr-apimh-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
    std::fs::create_dir_all(&dir).unwrap();
    let mut text = CFG.replace(
        "max_retryable_body_bytes = 1048576",
        &format!(
            "max_retryable_body_bytes = 1048576\nstate_dir = {:?}\nsecret_key_env = \"VR_APIM_SECRET\"\n{extra_cfg}",
            dir.join("state").to_str().unwrap()
        ),
    );
    for (name, key, admin, allowed) in
        [("root", ADMIN, true, r#"["*"]"#), ("ka", KA, false, r#"["paid"]"#), ("kb", KB, false, r#"["local-hot"]"#)]
    {
        text += &format!("\n[[server.api_keys]]\nname=\"{name}\"\nkey_sha256=\"{}\"\nadmin={admin}\nallowed_aliases={allowed}\n", sha(key));
    }
    let rig = rig_with(&text).await;
    let cfg_path = dir.join("config.toml");
    std::fs::write(&cfg_path, &text).unwrap();
    rig.sched.cfg.set_source(cfg_path.clone(), text);
    let admin_url = serve_admin(&rig, None).await;
    T { rig, admin_url, cfg_path }
}

async fn setup() -> T {
    setup_with("").await
}

impl T {
    async fn call(&self, m: reqwest::Method, path: &str, key: Option<&str>, body: Option<Value>) -> (u16, Value, String) {
        let mut rb = self.rig.http.request(m, format!("{}{path}", self.rig.url));
        if let Some(k) = key {
            rb = rb.bearer_auth(k);
        }
        if let Some(b) = body {
            rb = rb.json(&b);
        }
        let r = rb.send().await.unwrap();
        let s = r.status().as_u16();
        let t = r.text().await.unwrap();
        (s, serde_json::from_str(&t).unwrap_or(Value::Null), t)
    }
    async fn admin(&self, m: reqwest::Method, path: &str, body: Option<String>) -> (u16, String) {
        let mut rb = self.rig.http.request(m, format!("{}{path}", self.admin_url));
        if let Some(b) = body {
            rb = rb.header("content-type", "application/toml").body(b);
        }
        let r = rb.send().await.unwrap();
        (r.status().as_u16(), r.text().await.unwrap())
    }
    async fn model(&self, id: &str, base: &str, provider: &str, extra: Value) -> (u16, Value, String) {
        let mut p = json!({"model": format!("{provider}/up-id"), "api_key": "sk-real-secret-1", "api_base": base, "allow_custom_api_base": true,
            "input_cost_per_token": 1e-5, "output_cost_per_token": 2e-5,
            "cache_read_input_token_cost": 1e-6, "cache_creation_input_token_cost": 1.25e-5});
        for (k, v) in extra.as_object().cloned().unwrap_or_default() {
            p[k] = v;
        }
        let body = json!({"model_name": id, "litellm_params": p, "model_info": {"id": id, "access_groups": ["paid"]}});
        self.call(reqwest::Method::POST, "/model/new", Some(ADMIN), Some(body)).await
    }
    async fn chat(&self, key: &str, model: &str, stream: bool) -> (u16, String) {
        let r = self
            .rig
            .http
            .post(format!("{}/v1/chat/completions", self.rig.url))
            .bearer_auth(key)
            .json(&json!({"model": model, "stream": stream, "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}))
            .send()
            .await
            .unwrap();
        (r.status().as_u16(), r.text().await.unwrap())
    }
    async fn spend(&self, id: &str) -> f64 {
        let v = self.call(reqwest::Method::GET, "/model/info", Some(ADMIN), None).await.1;
        v["data"].as_array().unwrap().iter().find(|d| d["model_info"]["id"] == id).unwrap()["model_info"]["spend"].as_f64().unwrap()
    }
    async fn wait_spend(&self, id: &str, want: f64) -> f64 {
        let mut s = 0.0;
        for _ in 0..200 {
            s = self.spend(id).await;
            if (s - want).abs() < 1e-9 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        s
    }
    fn audit_text(&self) -> String {
        let mut p = self.cfg_path.clone().into_os_string();
        p.push(".audit.jsonl");
        std::fs::read_to_string(PathBuf::from(p)).unwrap_or_default()
    }
}

fn big_body(chunks: usize, chunk: usize, status: u16, ct: &'static str) -> axum::response::Response {
    let pieces = (0..chunks).map(move |_| Ok::<Bytes, std::io::Error>(Bytes::from(vec![b'a'; chunk])));
    axum::response::Response::builder()
        .status(status)
        .header("content-type", ct)
        .body(axum::body::Body::from_stream(futures_util::stream::iter(pieces)))
        .unwrap()
}

#[tokio::test]
async fn oversized_provider_bodies_are_refused() {
    let t = setup().await;
    // 33 MiB success body (non-streamed)
    let base = upstream(|_| async { big_body(33, 1 << 20, 200, "application/json") }).await + "/v1";
    assert_eq!(t.model("bigbody", &base, "openai", json!({})).await.0, 200);
    let (s, raw) = t.chat(KA, "bigbody", false).await;
    assert_eq!(s, 502, "{}", &raw[..raw.len().min(200)]);
    assert!(raw.contains("upstream_response_too_large"));
    // 100 KiB error body
    let base = upstream(|_| async { big_body(100, 1024, 500, "text/plain") }).await + "/v1";
    assert_eq!(t.model("bigerr", &base, "openai", json!({})).await.0, 200);
    let (s, raw) = t.chat(KA, "bigerr", false).await;
    assert_eq!(s, 502, "{}", &raw[..raw.len().min(200)]);
    assert!(raw.contains("upstream_response_too_large"));
    // a small error body still passes through with its status
    let base = upstream(|_| async { big_body(1, 100, 429, "text/plain") }).await + "/v1";
    assert_eq!(t.model("smallerr", &base, "openai", json!({})).await.0, 200);
    assert_eq!(t.chat(KA, "smallerr", false).await.0, 429);
}

#[tokio::test]
async fn endless_sse_line_aborts_the_stream_with_an_error_frame() {
    let t = setup().await;
    // never a newline: 8 MiB of "data: aaaa..."
    let base = upstream(|_| async {
        let first = Ok::<Bytes, std::io::Error>(Bytes::from_static(b"data: "));
        let rest = (0..8).map(|_| Ok(Bytes::from(vec![b'a'; 1 << 20])));
        let s = futures_util::stream::iter(std::iter::once(first).chain(rest));
        axum::response::Response::builder().header("content-type", "text/event-stream").body(axum::body::Body::from_stream(s)).unwrap()
    })
    .await
        + "/v1";
    assert_eq!(t.model("endless", &base, "openai", json!({})).await.0, 200);
    let (s, raw) = t.chat(KA, "endless", true).await;
    assert_eq!(s, 200);
    assert!(raw.contains("upstream_response_too_large"), "no error frame, got {} bytes", raw.len());
    assert!(raw.len() < 4 << 20, "the oversized line must not be relayed ({} bytes)", raw.len());
}

#[tokio::test]
async fn deleting_a_key_from_the_file_drops_its_overlay() {
    let t = setup().await;
    assert_eq!(t.call(reqwest::Method::POST, "/key/update", Some(ADMIN), Some(json!({"key": KB, "models": ["paid"]}))).await.0, 200);
    assert!(t.rig.sched.cfg.current().overlay.get(&sha(KB)).is_some());
    let r = t.rig.http.delete(format!("{}/admin/api/keys/kb", t.admin_url)).send().await.unwrap();
    assert_eq!(r.status().as_u16(), 200);
    assert!(t.rig.sched.cfg.current().overlay.get(&sha(KB)).is_none(), "overlay of a removed key must be dropped");
    assert!(t.audit_text().contains("key.overlay_dropped"));
}

#[tokio::test]
async fn openai_final_usage_frame_without_newline_is_charged() {
    let t = setup().await;
    let base = upstream(|_| async {
        let body = "data: {\"id\":\"1\",\"model\":\"up-id\",\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n\
                    data: {\"id\":\"1\",\"model\":\"up-id\",\"choices\":[],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":50}}";
        axum::response::Response::builder().header("content-type", "text/event-stream").body(axum::body::Body::from(body)).unwrap()
    })
    .await
        + "/v1";
    assert_eq!(t.model("noeol", &base, "openai", json!({})).await.0, 200);
    assert_eq!(t.chat(KA, "noeol", true).await.0, 200);
    let want = 100.0 * 1e-5 + 50.0 * 2e-5;
    assert!((t.wait_spend("noeol", want).await - want).abs() < 1e-9);
}

fn ev(name: &str, v: Value) -> String {
    format!("event: {name}\ndata: {v}\n\n")
}

/// Anthropic usage with cache fields: input 100 (excludes cache), 400 read, 100 created, 50 output.
const AN_COST: f64 = 400.0 * 1e-6 + 100.0 * 1.25e-5 + 100.0 * 1e-5 + 50.0 * 2e-5;

#[tokio::test]
async fn anthropic_stream_whose_final_event_has_no_blank_line_is_charged() {
    let t = setup().await;
    let base = upstream(|_| async {
        let mut s = ev(
            "message_start",
            json!({"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"c","content":[],
                "usage":{"input_tokens":100,"cache_read_input_tokens":400,"cache_creation_input_tokens":100,"output_tokens":1}}}),
        );
        s += &ev("content_block_start", json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}));
        s += &ev("content_block_delta", json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"x"}}));
        s += &ev("content_block_stop", json!({"type":"content_block_stop","index":0}));
        s += &ev("message_delta", json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":50}}));
        // the terminal event is cut right after its data line: usage is only emitted when the translator flushes at EOF
        s += &format!("event: message_stop\ndata: {}", json!({"type":"message_stop"}));
        axum::response::Response::builder().header("content-type", "text/event-stream").body(axum::body::Body::from(s)).unwrap()
    })
    .await;
    assert_eq!(t.model("claude", &base, "anthropic", json!({})).await.0, 200);
    assert_eq!(t.chat(KA, "claude", true).await.0, 200);
    assert!((t.wait_spend("claude", AN_COST).await - AN_COST).abs() < 1e-9);
}

#[tokio::test]
async fn anthropic_cache_usage_is_priced_exactly_once_non_streamed() {
    let t = setup().await;
    let base = upstream(|_| async {
        Json(json!({"id":"msg_1","type":"message","role":"assistant","model":"c","content":[{"type":"text","text":"hello"}],
            "stop_reason":"end_turn",
            "usage":{"input_tokens":100,"cache_read_input_tokens":400,"cache_creation_input_tokens":100,"output_tokens":50}}))
        .into_response()
    })
    .await;
    assert_eq!(t.model("claude", &base, "anthropic", json!({})).await.0, 200);
    assert_eq!(t.chat(KA, "claude", false).await.0, 200);
    assert!((t.wait_spend("claude", AN_COST).await - AN_COST).abs() < 1e-9);
}

#[tokio::test]
async fn json_body_with_wrong_content_type_is_still_charged() {
    let t = setup().await;
    let base = upstream(|_| async {
        axum::response::Response::builder()
            .header("content-type", "text/plain")
            .body(axum::body::Body::from(
                json!({"id":"1","model":"up-id","choices":[{"message":{"role":"assistant","content":"x"}}],
                    "usage":{"prompt_tokens":100,"completion_tokens":50}})
                .to_string(),
            ))
            .unwrap()
    })
    .await
        + "/v1";
    assert_eq!(t.model("ct", &base, "openai", json!({})).await.0, 200);
    let (s, raw) = t.chat(KA, "ct", false).await;
    assert_eq!(s, 200);
    assert!(raw.contains("\"model\":\"ct\""), "{raw}");
    let want = 100.0 * 1e-5 + 50.0 * 2e-5;
    assert!((t.wait_spend("ct", want).await - want).abs() < 1e-9);
}

#[tokio::test]
async fn absurd_budget_durations_are_rejected() {
    let t = setup().await;
    let base = "http://127.0.0.1:9/v1";
    for (i, d) in ["400d", "13mo", "20000000000000000s", "99999999999999999999d"].into_iter().enumerate() {
        let (s, v, raw) = t.model(&format!("d{i}"), base, "openai", json!({"max_budget": 1.0, "budget_duration": d})).await;
        assert_eq!(s, 400, "{d}: {raw}");
        assert_eq!(v["error"]["type"], "invalid_request");
    }
    assert_eq!(t.model("ok", base, "openai", json!({"max_budget": 1.0, "budget_duration": "366d"})).await.0, 200);
}

#[tokio::test]
async fn rejected_maintenance_request_changes_nothing() {
    let t = setup().await;
    let hdr = |b: Value| {
        let c = t.rig.http.clone();
        let u = format!("{}/admin/api/maintenance", t.admin_url);
        async move {
            let r = c.post(u).header("content-type", "application/json").body(b.to_string()).send().await.unwrap();
            (r.status().as_u16(), r.text().await.unwrap())
        }
    };
    assert_eq!(hdr(json!({"on": true})).await.0, 200);
    let before = t.audit_text().lines().count();
    assert_eq!(hdr(json!({"on": false, "drain": true})).await.0, 400);
    let (_, st) = t.admin(reqwest::Method::GET, "/admin/api/maintenance", None).await;
    assert!(st.contains("\"on\":true"), "maintenance must still be on: {st}");
    assert_eq!(t.audit_text().lines().count(), before, "a rejected request writes no audit entry");
}

#[tokio::test]
async fn file_revocation_drops_the_key_overlay_and_listing_shows_effective_rights() {
    let t = setup().await;
    assert_eq!(t.model("paid-a", "http://127.0.0.1:9/v1", "openai", json!({})).await.0, 200);
    // runtime grant: kb may use the group
    assert_eq!(t.call(reqwest::Method::POST, "/key/update", Some(ADMIN), Some(json!({"key": KB, "models": ["paid"]}))).await.0, 200);
    let (_, keys) = t.admin(reqwest::Method::GET, "/admin/api/keys", None).await;
    let keys: Value = serde_json::from_str(&keys).unwrap();
    let kb = keys["keys"].as_array().unwrap().iter().find(|k| k["name"] == "kb").unwrap();
    assert_eq!(kb["allowed_aliases"], json!(["paid"]), "effective list, not the file's");
    assert_eq!(kb["overlay_active"], true);
    assert_eq!(kb["file_allowed_aliases"], json!(["local-hot"]));
    // an unrelated structured edit keeps the overlay
    let put = |name: &str, aliases: Value| {
        let c = t.rig.http.clone();
        let u = format!("{}/admin/api/keys/{name}", t.admin_url);
        async move {
            let r = c.put(u).json(&json!({"allowed_aliases": aliases})).send().await.unwrap();
            (r.status().as_u16(), r.text().await.unwrap())
        }
    };
    assert_eq!(put("ka", json!(["local-hot"])).await.0, 200);
    assert_ne!(t.chat(KB, "paid-a", false).await.0, 403, "overlay of an untouched key survives");
    // the operator restricts kb in the file: the overlay must not override that
    let (s, b) = put("kb", json!(["local-hot"])).await;
    assert_eq!(s, 200, "{b}");
    assert_eq!(t.chat(KB, "paid-a", false).await.0, 403, "file revocation wins");
    let (_, keys) = t.admin(reqwest::Method::GET, "/admin/api/keys", None).await;
    let keys: Value = serde_json::from_str(&keys).unwrap();
    let kb = keys["keys"].as_array().unwrap().iter().find(|k| k["name"] == "kb").unwrap();
    assert!(kb.get("overlay_active").is_none());
    assert!(t.audit_text().contains("key.overlay_dropped"));
    // and it stays gone after a restart-style reload
    t.rig.sched.reload_from_file().await.unwrap();
    assert_eq!(t.chat(KB, "paid-a", false).await.0, 403);
}

#[tokio::test]
async fn parse_errors_never_quote_config_source() {
    let t = setup().await;
    let bad = "[server]\nlisten = \"x\"\nleak = \"hunter2-literal-secret\" oops\n";
    let (s, body) = t.admin(reqwest::Method::POST, "/admin/api/config/apply", Some(bad.into())).await;
    assert_eq!(s, 422);
    assert!(!body.contains("hunter2") && body.contains("line"), "{body}");
    let (_, body) = t.admin(reqwest::Method::POST, "/admin/api/config/validate", Some(bad.into())).await;
    assert!(!body.contains("hunter2"), "{body}");
    assert!(!t.audit_text().contains("hunter2"), "{}", t.audit_text());
    assert!(t.audit_text().contains("rejected"));
}
