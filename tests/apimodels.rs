//! API models: LiteLLM-compatible management API, encrypted store, routing by name/access group, budgets and spend.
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
use std::sync::atomic::{AtomicU16, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use vram_router::apimodels::store::Store;

const SECRET: &str = "test-master-secret-0123456789";
static N: AtomicUsize = AtomicUsize::new(0);

fn sha(s: &str) -> String {
    hex::encode(Sha256::digest(s.as_bytes()))
}

fn set_secret() {
    unsafe { std::env::set_var("VR_APIM_SECRET", SECRET) };
}

/// Mock OpenAI-compatible provider.
#[derive(Clone)]
struct Up {
    url: String,
    seen: Arc<Mutex<Vec<(String, Value)>>>,
    usage: Arc<Mutex<Value>>,
    status: Arc<AtomicU16>,
}

impl Up {
    fn hits(&self) -> usize {
        self.seen.lock().unwrap().len()
    }
    fn last(&self) -> (String, Value) {
        self.seen.lock().unwrap().last().cloned().unwrap()
    }
}

async fn mock_up() -> Up {
    #[derive(Clone)]
    struct S(Up);
    async fn chat(State(S(u)): State<S>, headers: axum::http::HeaderMap, Json(v): Json<Value>) -> axum::response::Response {
        let auth = headers.get("authorization").and_then(|h| h.to_str().ok()).unwrap_or("").to_string();
        u.seen.lock().unwrap().push((auth, v.clone()));
        let code = u.status.load(Ordering::SeqCst);
        if code != 200 {
            return (axum::http::StatusCode::from_u16(code).unwrap(), Json(json!({"error": {"message": "nope"}}))).into_response();
        }
        let usage = u.usage.lock().unwrap().clone();
        if v.get("stream").and_then(Value::as_bool) == Some(true) {
            let mut t = String::new();
            t += "data: {\"id\":\"1\",\"model\":\"up-id\",\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n";
            t += "data: {\"id\":\"1\",\"model\":\"up-id\",\"choices\":[{\"delta\":{\"content\":\"!\"}}]}\n\n";
            if v.pointer("/stream_options/include_usage").and_then(Value::as_bool) == Some(true) {
                t += &format!("data: {{\"id\":\"1\",\"model\":\"up-id\",\"choices\":[],\"usage\":{usage}}}\n\n");
            }
            t += "data: [DONE]\n\n";
            let pieces: Vec<Result<Bytes, std::io::Error>> = t.as_bytes().chunks(7).map(|c| Ok(Bytes::copy_from_slice(c))).collect();
            return axum::response::Response::builder()
                .header("content-type", "text/event-stream")
                .body(axum::body::Body::from_stream(futures_util::stream::iter(pieces)))
                .unwrap();
        }
        Json(json!({"id": "1", "model": "up-id", "choices": [{"message": {"role": "assistant", "content": "hello"}}], "usage": usage}))
            .into_response()
    }
    let up = Up {
        url: String::new(),
        seen: Default::default(),
        usage: Arc::new(Mutex::new(json!({"prompt_tokens": 100, "completion_tokens": 50}))),
        status: Arc::new(AtomicU16::new(200)),
    };
    let app = Router::new().route("/v1/chat/completions", post(chat)).with_state(S(up.clone()));
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/v1", l.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    Up { url, ..up }
}

struct T {
    rig: Rig,
    up: Up,
    dir: PathBuf,
    text: String,
    cfg_path: PathBuf,
}

const ADMIN: &str = "admin-key";
const KA: &str = "key-a";
const KB: &str = "key-b";

fn cfg_text(dir: &std::path::Path, secret_env: &str) -> String {
    let state = dir.join("state");
    let mut t = CFG.replace(
        "max_retryable_body_bytes = 1048576",
        &format!("max_retryable_body_bytes = 1048576\nstate_dir = {:?}\nsecret_key_env = \"{secret_env}\"", state.to_str().unwrap()),
    );
    for (name, key, admin, allowed) in
        [("root", ADMIN, true, r#"["*"]"#), ("ka", KA, false, r#"["paid"]"#), ("kb", KB, false, r#"["local-hot"]"#)]
    {
        t += &format!("\n[[server.api_keys]]\nname=\"{name}\"\nkey_sha256=\"{}\"\nadmin={admin}\nallowed_aliases={allowed}\n", sha(key));
    }
    t
}

async fn setup() -> T {
    set_secret();
    let dir = std::env::temp_dir().join(format!("vr-apim-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
    std::fs::create_dir_all(&dir).unwrap();
    let text = cfg_text(&dir, "VR_APIM_SECRET");
    boot(dir, text, mock_up().await).await
}

async fn boot(dir: PathBuf, text: String, up: Up) -> T {
    let rig = rig_with(&text).await;
    let cfg_path = dir.join("config.toml");
    std::fs::write(&cfg_path, &text).unwrap();
    rig.sched.cfg.set_source(cfg_path.clone(), text.clone());
    T { rig, up, dir, text, cfg_path }
}

/// API deployments in a `/model/info` listing (config aliases/models carry no `model_info.id`).
fn dep_count(info: &Value) -> usize {
    info["data"].as_array().unwrap().iter().filter(|d| d["model_info"].get("id").is_some()).count()
}

fn deployment(name: &str, id: &str, up: &Up, extra: Value) -> Value {
    let mut params = json!({"model": "openai/up-id", "api_key": "sk-real-secret-1", "api_base": up.url, "allow_custom_api_base": true,
        "input_cost_per_token": 1e-5, "output_cost_per_token": 2e-5});
    for (k, v) in extra["litellm_params"].as_object().cloned().unwrap_or_default() {
        params[k] = v;
    }
    let mut info = json!({"id": id, "access_groups": ["paid"], "app_paid": true, "app_provider": "openai"});
    for (k, v) in extra["model_info"].as_object().cloned().unwrap_or_default() {
        info[k] = v;
    }
    json!({"model_name": name, "litellm_params": params, "model_info": info})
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
    async fn new_model(&self, body: Value) -> (u16, Value, String) {
        self.call(reqwest::Method::POST, "/model/new", Some(ADMIN), Some(body)).await
    }
    async fn info(&self) -> Value {
        self.call(reqwest::Method::GET, "/model/info", Some(ADMIN), None).await.1
    }
    async fn chat_as(&self, key: &str, model: &str, extra: Value) -> (u16, Value, String) {
        let mut b = json!({"model": model, "messages": [{"role": "user", "content": "hi"}]});
        for (k, v) in extra.as_object().cloned().unwrap_or_default() {
            b[k] = v;
        }
        self.call(reqwest::Method::POST, "/v1/chat/completions", Some(key), Some(b)).await
    }
    fn api(&self) -> Arc<vram_router::apimodels::ApiModels> {
        self.rig.sched.cfg.api_models()
    }
    fn spend_of(info: &Value, id: &str) -> f64 {
        info["data"].as_array().unwrap().iter().find(|d| d["model_info"]["id"] == id).unwrap()["model_info"]["spend"].as_f64().unwrap()
    }
}

#[tokio::test]
async fn lifecycle_new_info_update_delete_never_returns_secrets() {
    let t = setup().await;
    let (s, v, raw) = t.new_model(deployment("paid-a", "dep-1", &t.up, json!({}))).await;
    assert_eq!(s, 200, "{raw}");
    assert_eq!(v["model_info"]["id"], "dep-1");
    assert_eq!(v["litellm_params"]["api_key"], "***redacted***");
    assert!(!raw.contains("sk-real-secret-1"));
    // duplicate id -> 409, config name -> 409, bad provider -> 400, missing key -> 400
    assert_eq!(t.new_model(deployment("paid-b", "dep-1", &t.up, json!({}))).await.0, 409);
    assert_eq!(t.new_model(deployment("qwen", "dep-x", &t.up, json!({}))).await.0, 409);
    let mut bad = deployment("paid-c", "dep-c", &t.up, json!({}));
    bad["litellm_params"]["model"] = json!("nope/x");
    assert_eq!(t.new_model(bad).await.0, 400);
    let mut nokey = deployment("paid-c", "dep-c", &t.up, json!({}));
    nokey["litellm_params"].as_object_mut().unwrap().remove("api_key");
    assert_eq!(t.new_model(nokey).await.0, 400);
    let mut secretish = deployment("paid-c", "dep-c", &t.up, json!({}));
    secretish["litellm_params"]["client_secret"] = json!("zzz");
    assert_eq!(t.new_model(secretish).await.0, 400);

    let (s, info, raw) = t.call(reqwest::Method::GET, "/model/info", Some(ADMIN), None).await;
    assert_eq!(s, 200);
    assert!(!raw.contains("sk-real-secret-1"));
    let d = &info["data"][0];
    assert_eq!(d["model_name"], "paid-a");
    assert_eq!(d["model_info"]["access_groups"], json!(["paid"]));
    assert_eq!(d["model_info"]["app_paid"], true);
    assert_eq!(d["model_info"]["app_provider"], "openai");
    assert_eq!(d["litellm_params"]["api_key"], "***redacted***");
    assert_eq!(dep_count(&info), 1);
    // /v1/model/info and the id filter
    let (_, one, _) = t.call(reqwest::Method::GET, "/v1/model/info?litellm_model_id=nope", Some(ADMIN), None).await;
    assert_eq!(one["data"].as_array().unwrap().len(), 0);

    // inference uses the key stored at creation
    assert_eq!(t.chat_as(KA, "paid-a", json!({})).await.0, 200);
    assert_eq!(t.up.last().0, "Bearer sk-real-secret-1");
    assert_eq!(t.up.last().1["model"], "up-id");

    // partial update: rotate the key, change budget + groups; secrets are not echoed
    let patch = json!({"litellm_params": {"api_key": "sk-rotated-2", "max_budget": 5.0, "budget_duration": "7d"},
                       "model_info": {"access_groups": ["paid", "extra"], "note": "x"}});
    let (s, v, raw) = t.call(reqwest::Method::PATCH, "/model/dep-1/update", Some(ADMIN), Some(patch)).await;
    assert_eq!(s, 200, "{raw}");
    assert!(!raw.contains("sk-rotated-2") && !raw.contains("sk-real-secret-1"));
    assert_eq!(v["litellm_params"]["max_budget"], 5.0);
    assert_eq!(v["model_info"]["access_groups"], json!(["paid", "extra"]));
    assert_eq!(v["model_info"]["app_paid"], true, "untouched fields are kept");
    assert_eq!(v["litellm_params"]["input_cost_per_token"], 1e-5);
    assert_eq!(t.chat_as(KA, "paid-a", json!({})).await.0, 200);
    assert_eq!(t.up.last().0, "Bearer sk-rotated-2");
    assert_eq!(t.call(reqwest::Method::PATCH, "/model/nope/update", Some(ADMIN), Some(json!({}))).await.0, 404);
    let (s, ..) = t.call(reqwest::Method::PATCH, "/model/dep-1/update", Some(ADMIN), Some(json!({"model_info": {"id": "other"}}))).await;
    assert_eq!(s, 400);

    // delete
    assert_eq!(t.call(reqwest::Method::POST, "/model/delete", Some(ADMIN), Some(json!({"id": "dep-1"}))).await.0, 200);
    assert_eq!(t.call(reqwest::Method::POST, "/model/delete", Some(ADMIN), Some(json!({"id": "dep-1"}))).await.0, 404);
    assert_eq!(dep_count(&t.info().await), 0);
    assert_eq!(t.chat_as(ADMIN, "paid-a", json!({})).await.0, 404);

    // audit log: names only, never a key
    let audit = std::fs::read_to_string(format!("{}.audit.jsonl", t.cfg_path.display())).unwrap();
    for a in ["api_model_create", "api_model_update", "api_model_delete"] {
        assert!(audit.contains(a), "missing {a}");
    }
    assert!(!audit.contains("sk-real") && !audit.contains("sk-rotated"));
}

#[tokio::test]
async fn keys_are_encrypted_at_rest_and_a_wrong_secret_fails_clearly() {
    let t = setup().await;
    assert_eq!(t.new_model(deployment("paid-a", "dep-1", &t.up, json!({}))).await.0, 200);
    let state = t.dir.join("state");
    for f in std::fs::read_dir(&state).unwrap() {
        let bytes = std::fs::read(f.unwrap().path()).unwrap();
        assert!(!bytes.windows(14).any(|w| w == b"sk-real-secret"), "plaintext key found on disk");
    }
    let db = Store::open(Some(&state), SECRET).unwrap();
    let rows = db.load_models().unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].key, "sk-real-secret-1");
    assert!(!rows[0].params.contains_key("api_key"));
    let err = Store::open(Some(&state), "another-secret").err().expect("wrong secret must fail");
    assert!(err.contains("different secret key"), "{err}");
}

#[tokio::test]
async fn routing_by_slashed_name_never_touches_the_local_pool() {
    let t = setup().await;
    assert_eq!(t.new_model(deployment("vendor/model-x:free", "dep-s", &t.up, json!({}))).await.0, 200);
    let before = t.rig.events();
    let r = t
        .rig
        .http
        .post(format!("{}/v1/chat/completions", t.rig.url))
        .bearer_auth(KA)
        .json(&json!({"model": "vendor/model-x:free", "messages": []}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    assert_eq!(r.headers()["x-resolved-model"], "vendor/model-x:free");
    let v: Value = r.json().await.unwrap();
    assert_eq!(v["model"], "vendor/model-x:free", "the client sees the deployment name, not the upstream id");
    assert_eq!(t.up.last().1["model"], "up-id");
    assert_eq!(t.rig.events(), before, "no start/stop/swap");
    // an unknown model: 403 for a key without it (existing authorize-first semantics), 404 for a wildcard key
    assert_eq!(t.chat_as(KA, "vendor/unknown", json!({})).await.0, 403);
    assert_eq!(t.chat_as(ADMIN, "vendor/unknown", json!({})).await.0, 404);
    // no key at all -> 401
    let (s, ..) = t.call(reqwest::Method::POST, "/v1/chat/completions", None, Some(json!({"model": "vendor/model-x:free"}))).await;
    assert_eq!(s, 401);
}

#[tokio::test]
async fn access_groups_and_key_overlay() {
    let t = setup().await;
    assert_eq!(t.new_model(deployment("paid-a", "dep-1", &t.up, json!({}))).await.0, 200);
    assert_eq!(t.chat_as(KA, "paid-a", json!({})).await.0, 200, "group member");
    assert_eq!(t.chat_as(KB, "paid-a", json!({})).await.0, 403, "not in the group");
    assert_eq!(t.chat_as(ADMIN, "paid-a", json!({})).await.0, 200, "wildcard");
    // key/info of the caller
    let (s, v, _) = t.call(reqwest::Method::GET, "/key/info", Some(KB), None).await;
    assert_eq!(s, 200);
    assert_eq!(v["info"]["models"], json!(["local-hot"]));
    assert_eq!(v["info"]["key_alias"], "kb");
    assert_eq!(t.call(reqwest::Method::GET, "/key/info", Some("bogus"), None).await.0, 401);
    // /key/update: admin only, non-empty, known key
    let upd = |models: Value| json!({"key": KB, "models": models});
    assert_eq!(t.call(reqwest::Method::POST, "/key/update", Some(KB), Some(upd(json!(["paid"])))).await.0, 403);
    assert_eq!(t.call(reqwest::Method::POST, "/key/update", Some(ADMIN), Some(upd(json!([])))).await.0, 400);
    assert_eq!(t.call(reqwest::Method::POST, "/key/update", Some(ADMIN), Some(json!({"key": KB}))).await.0, 400);
    assert_eq!(t.call(reqwest::Method::POST, "/key/update", Some(ADMIN), Some(json!({"key": "nobody", "models": ["x"]}))).await.0, 404);
    let (s, _, raw) = t.call(reqwest::Method::POST, "/key/update", Some(ADMIN), Some(upd(json!(["paid"])))).await;
    assert_eq!(s, 200, "{raw}");
    assert!(!raw.contains(KB));
    assert_eq!(t.chat_as(KB, "paid-a", json!({})).await.0, 200, "overlay grants the group");
    assert_eq!(t.chat_as(KB, "local-hot", json!({})).await.0, 403, "overlay replaces the file list");
    assert_eq!(t.call(reqwest::Method::GET, "/key/info", Some(KB), None).await.1["info"]["models"], json!(["paid"]));
    // a config reload keeps the overlay (the new snapshot adopts it)
    t.rig.sched.reload_from_file().await.unwrap();
    assert_eq!(t.chat_as(KB, "paid-a", json!({})).await.0, 200);
    assert_eq!(t.chat_as(KB, "local-hot", json!({})).await.0, 403);
    // model name itself also works as an allowed entry
    t.call(reqwest::Method::POST, "/key/update", Some(ADMIN), Some(upd(json!(["paid-a"])))).await;
    assert_eq!(t.chat_as(KB, "paid-a", json!({})).await.0, 200);
}

#[tokio::test]
async fn admin_endpoints_need_an_admin_key() {
    let t = setup().await;
    let body = deployment("paid-a", "dep-1", &t.up, json!({}));
    let (s, v, _) = t.call(reqwest::Method::POST, "/model/new", Some(KA), Some(body.clone())).await;
    assert_eq!(s, 403);
    assert_eq!(v["error"]["type"], "admin_required");
    assert_eq!(t.call(reqwest::Method::POST, "/model/new", None, Some(body.clone())).await.0, 401);
    assert_eq!(t.call(reqwest::Method::GET, "/model/info", Some(KB), None).await.0, 403);
    assert_eq!(t.call(reqwest::Method::POST, "/model/delete", Some(KB), Some(json!({"id": "x"}))).await.0, 403);
    assert_eq!(t.call(reqwest::Method::PATCH, "/model/x/update", Some(KB), Some(json!({}))).await.0, 403);
    assert_eq!(dep_count(&t.info().await), 0);
    // existing keys keep working for inference
    assert_eq!(t.chat_as(KB, "local-hot", json!({})).await.0, 200);
}

#[tokio::test]
async fn budget_window_cost_and_streamed_usage() {
    let t = setup().await;
    // cost per request: 100 * 1e-5 + 50 * 2e-5 = 0.002
    let extra = json!({"litellm_params": {"max_budget": 0.0099, "budget_duration": "1h"}});
    assert_eq!(t.new_model(deployment("paid-a", "dep-1", &t.up, extra)).await.0, 200);
    for i in 0..5 {
        assert_eq!(t.chat_as(KA, "paid-a", json!({"max_tokens": 50})).await.0, 200, "request {i}");
    }
    let hits = t.up.hits();
    let info = t.info().await;
    assert!((T::spend_of(&info, "dep-1") - 0.01).abs() < 1e-9);
    assert!(info["data"][0]["model_info"]["budget_reset_at"].is_string());
    assert_eq!(info["data"][0]["model_info"]["max_budget"], 0.0099);
    let (s, v, _) = t.chat_as(KA, "paid-a", json!({})).await;
    assert_eq!(s, 400);
    assert_eq!(v["error"]["type"], "budget_exceeded");
    assert_eq!(v["error"]["code"], "400");
    assert!(v["error"]["message"].as_str().unwrap().starts_with("Budget has been exceeded!"));
    let (s, ..) = t.chat_as(KA, "paid-a", json!({"stream": true})).await;
    assert_eq!(s, 400);
    assert_eq!(t.up.hits(), hits, "refused before calling the provider");
    // metrics (admin listener) expose the spend
    let admin = serve_admin(&t.rig, None).await;
    let m = t.rig.http.get(format!("{admin}/metrics")).send().await.unwrap().text().await.unwrap();
    assert!(m.contains("vram_router_api_spend_usd{model=\"paid-a\"} 0.01"), "{m}");

    // window elapses -> spend resets and the model answers again
    t.api().advance_clock(3_601_000);
    assert_eq!(t.chat_as(KA, "paid-a", json!({"max_tokens": 50})).await.0, 200);
    let info = t.info().await;
    assert!((T::spend_of(&info, "dep-1") - 0.002).abs() < 1e-9, "window spend restarted");
    assert!((info["data"][0]["model_info"]["spend_total"].as_f64().unwrap() - 0.012).abs() < 1e-9);

    // streamed request without stream_options: usage is requested upstream but the extra chunk is hidden from the client
    let r = t
        .rig
        .http
        .post(format!("{}/v1/chat/completions", t.rig.url))
        .bearer_auth(KA)
        .json(&json!({"model": "paid-a", "stream": true, "messages": [], "max_tokens": 50}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    let text = r.text().await.unwrap();
    assert_eq!(t.up.last().1["stream_options"]["include_usage"], true);
    assert!(text.contains("\"content\":\"hi\"") && text.contains("data: [DONE]"));
    assert!(!text.contains("usage"), "the extra usage chunk is stripped: {text}");
    assert!(text.contains("\"model\":\"paid-a\""));
    assert!(!text.contains("\n\n\n"), "no stray blank line where the chunk was removed: {text:?}");
    let mut spend = 0.0;
    for _ in 0..100 {
        spend = T::spend_of(&t.info().await, "dep-1");
        if (spend - 0.004).abs() < 1e-9 {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert!((spend - 0.004).abs() < 1e-9, "streamed usage accounted: {spend}");
    // client asked for usage itself: it keeps the chunk
    let r = t
        .rig
        .http
        .post(format!("{}/v1/chat/completions", t.rig.url))
        .bearer_auth(KA)
        .json(&json!({"model": "paid-a", "stream": true, "stream_options": {"include_usage": true}, "messages": [], "max_tokens": 50}))
        .send()
        .await
        .unwrap();
    assert!(r.text().await.unwrap().contains("\"usage\""));
}

#[tokio::test]
async fn cache_prices_apply_when_the_provider_reports_cached_tokens() {
    let t = setup().await;
    let extra = json!({"litellm_params": {"cache_read_input_token_cost": 1e-6, "cache_creation_input_token_cost": 1.25e-5}});
    assert_eq!(t.new_model(deployment("paid-a", "dep-1", &t.up, extra)).await.0, 200);
    *t.up.usage.lock().unwrap() = json!({"prompt_tokens": 1000, "completion_tokens": 10,
        "prompt_tokens_details": {"cached_tokens": 400}, "cache_creation_input_tokens": 100});
    assert_eq!(t.chat_as(KA, "paid-a", json!({})).await.0, 200);
    // 400 read * 1e-6 + 100 created * 1.25e-5 + 500 plain * 1e-5 + 10 out * 2e-5
    let want = 400.0 * 1e-6 + 100.0 * 1.25e-5 + 500.0 * 1e-5 + 10.0 * 2e-5;
    assert!((T::spend_of(&t.info().await, "dep-1") - want).abs() < 1e-9);
}

#[tokio::test]
async fn upstream_errors_are_passed_through_and_shown_as_last_error() {
    let t = setup().await;
    assert_eq!(t.new_model(deployment("paid-a", "dep-1", &t.up, json!({}))).await.0, 200);
    t.up.status.store(401, Ordering::SeqCst);
    let (s, v, _) = t.chat_as(KA, "paid-a", json!({})).await;
    assert_eq!(s, 401);
    assert_eq!(v["error"]["message"], "nope");
    assert_eq!(t.info().await["data"][0]["model_info"]["last_error"], "HTTP 401");
    t.up.status.store(200, Ordering::SeqCst);
    assert_eq!(t.chat_as(KA, "paid-a", json!({})).await.0, 200);
    assert!(t.info().await["data"][0]["model_info"]["last_error"].is_null());
}

/// Mock Anthropic Messages server.
#[derive(Clone)]
struct An {
    base: String,
    seen: Arc<Mutex<Vec<(axum::http::HeaderMap, Value)>>>,
    status: Arc<AtomicU16>,
}

async fn mock_an() -> An {
    #[derive(Clone)]
    struct S(An);
    async fn messages(State(S(a)): State<S>, headers: axum::http::HeaderMap, Json(v): Json<Value>) -> axum::response::Response {
        a.seen.lock().unwrap().push((headers, v.clone()));
        let code = a.status.load(Ordering::SeqCst);
        if code != 200 {
            return (
                axum::http::StatusCode::from_u16(code).unwrap(),
                Json(json!({"type": "error", "error": {"type": "overloaded_error", "message": "busy"}})),
            )
                .into_response();
        }
        let usage = json!({"input_tokens": 100, "output_tokens": 50, "cache_read_input_tokens": 400, "cache_creation_input_tokens": 100});
        let tools = v.get("tools").is_some();
        let tool_result_back = v.to_string().contains("tool_result");
        if v.get("stream").and_then(Value::as_bool) == Some(true) {
            let ev = |n: &str, d: Value| format!("event: {n}\ndata: {d}\n\n");
            let mut t = ev(
                "message_start",
                json!({"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-x", "content": [], "usage": {"input_tokens": 100, "cache_read_input_tokens": 400, "cache_creation_input_tokens": 100, "output_tokens": 1}}}),
            );
            t += &ev(
                "content_block_start",
                json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
            );
            t += &ev(
                "content_block_delta",
                json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "let me check"}}),
            );
            t += &ev("content_block_stop", json!({"type": "content_block_stop", "index": 0}));
            if tools {
                t += &ev(
                    "content_block_start",
                    json!({"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {}}}),
                );
                t += &ev(
                    "content_block_delta",
                    json!({"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": "{\"city\":"}}),
                );
                t += &ev(
                    "content_block_delta",
                    json!({"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": "\"Paris\"}"}}),
                );
                t += &ev("content_block_stop", json!({"type": "content_block_stop", "index": 1}));
            }
            let stop = if tools { "tool_use" } else { "end_turn" };
            t += &ev("message_delta", json!({"type": "message_delta", "delta": {"stop_reason": stop}, "usage": {"output_tokens": 50}}));
            t += &ev("message_stop", json!({"type": "message_stop"}));
            let pieces: Vec<Result<Bytes, std::io::Error>> = t.as_bytes().chunks(11).map(|c| Ok(Bytes::copy_from_slice(c))).collect();
            return axum::response::Response::builder()
                .header("content-type", "text/event-stream")
                .body(axum::body::Body::from_stream(futures_util::stream::iter(pieces)))
                .unwrap();
        }
        let (content, stop) = if tools && !tool_result_back {
            (json!([{"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}}]), "tool_use")
        } else {
            (json!([{"type": "text", "text": "hello"}]), "end_turn")
        };
        Json(json!({"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-x", "content": content, "stop_reason": stop, "usage": usage})).into_response()
    }
    let a = An { base: String::new(), seen: Default::default(), status: Arc::new(AtomicU16::new(200)) };
    let app = Router::new().route("/v1/messages", post(messages)).with_state(S(a.clone()));
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", l.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    An { base, ..a }
}

fn claude(an: &An, extra: Value) -> Value {
    let mut d = deployment("claude-x", "dep-an", &mock_up_stub(), extra);
    d["litellm_params"]["model"] = json!("anthropic/claude-x-up");
    d["litellm_params"]["api_base"] = json!(an.base);
    d["litellm_params"]["api_key"] = json!("sk-ant-secret-9");
    d["litellm_params"]["cache_read_input_token_cost"] = json!(1e-6);
    d["litellm_params"]["cache_creation_input_token_cost"] = json!(1.25e-5);
    d
}

fn mock_up_stub() -> Up {
    Up { url: String::new(), seen: Default::default(), usage: Default::default(), status: Arc::new(AtomicU16::new(200)) }
}

// cost of the mock usage: 400 read + 100 created + 100 plain input + 50 output
const AN_COST: f64 = 400.0 * 1e-6 + 100.0 * 1.25e-5 + 100.0 * 1e-5 + 50.0 * 2e-5;

#[tokio::test]
async fn anthropic_non_stream_headers_spend_and_tool_round_trip() {
    let t = setup().await;
    let an = mock_an().await;
    let (s, v, raw) = t.new_model(claude(&an, json!({}))).await;
    assert_eq!(s, 200, "{raw}");
    assert_eq!(v["model_info"]["provider"], "anthropic");
    let (s, v, raw) = t.chat_as(KA, "claude-x", json!({"max_tokens": 64})).await;
    assert_eq!(s, 200, "{raw}");
    assert_eq!(v["choices"][0]["message"]["content"], "hello");
    assert_eq!(v["model"], "claude-x");
    assert!(!raw.contains("sk-ant-secret-9"));
    {
        let seen = an.seen.lock().unwrap();
        let (h, b) = &seen[0];
        assert_eq!(h["x-api-key"], "sk-ant-secret-9");
        assert!(h.get("authorization").is_none());
        assert!(h.contains_key("anthropic-version"));
        assert_eq!(b["model"], "claude-x-up");
    }
    assert!((T::spend_of(&t.info().await, "dep-an") - AN_COST).abs() < 1e-9);
    assert_eq!(t.up.hits(), 0);

    // tool call and the tool result coming back
    let tools = json!([{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]);
    let (s, v, raw) = t.chat_as(KA, "claude-x", json!({"tools": tools})).await;
    assert_eq!(s, 200, "{raw}");
    let call = &v["choices"][0]["message"]["tool_calls"][0];
    assert_eq!(call["function"]["name"], "get_weather");
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
    let msgs = json!([{"role": "user", "content": "weather?"},
        {"role": "assistant", "content": null, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "content": "sunny"}]);
    let (s, v, raw) = t.chat_as(KA, "claude-x", json!({"tools": tools, "messages": msgs})).await;
    assert_eq!(s, 200, "{raw}");
    assert_eq!(v["choices"][0]["message"]["content"], "hello");
    let body = an.seen.lock().unwrap().last().unwrap().1.to_string();
    assert!(body.contains("tool_result") && body.contains("sunny"), "{body}");
}

#[tokio::test]
async fn anthropic_stream_with_tool_call_strips_usage_and_accounts_spend() {
    let t = setup().await;
    let an = mock_an().await;
    assert_eq!(t.new_model(claude(&an, json!({}))).await.0, 200);
    let tools = json!([{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]);
    let r = t
        .rig
        .http
        .post(format!("{}/v1/chat/completions", t.rig.url))
        .bearer_auth(KA)
        .json(&json!({"model": "claude-x", "stream": true, "tools": tools, "messages": [{"role": "user", "content": "hi"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    let text = r.text().await.unwrap();
    assert!(text.contains("let me check") && text.contains("get_weather") && text.contains("Paris"), "{text}");
    assert!(text.contains("\"tool_calls\"") && text.trim_end().ends_with("data: [DONE]"));
    assert!(!text.contains("\"usage\":{"), "extra usage chunk stripped: {text}");
    assert!(!text.contains("sk-ant-secret-9"));
    let mut spend = 0.0;
    for _ in 0..100 {
        spend = T::spend_of(&t.info().await, "dep-an");
        if (spend - AN_COST).abs() < 1e-9 {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert!((spend - AN_COST).abs() < 1e-9, "stream spend {spend}");
    // client asked for usage: it is kept
    let r = t.rig.http.post(format!("{}/v1/chat/completions", t.rig.url)).bearer_auth(KA)
        .json(&json!({"model": "claude-x", "stream": true, "stream_options": {"include_usage": true}, "messages": [{"role": "user", "content": "hi"}]}))
        .send().await.unwrap();
    assert!(r.text().await.unwrap().contains("\"usage\":{"));
}

#[tokio::test]
async fn anthropic_errors_budget_and_thinking_selection() {
    let t = setup().await;
    let an = mock_an().await;
    let mut d = claude(&an, json!({"model_info": {"anthropic_thinking": "adaptive"}, "litellm_params": {"max_budget": 0.003}}));
    d["litellm_params"]["input_cost_per_token"] = json!(1e-5);
    d["litellm_params"]["output_cost_per_token"] = json!(2e-5);
    assert_eq!(t.new_model(d).await.0, 200);
    // error mapping: 529 overloaded -> 503, shown as last_error
    an.status.store(529, Ordering::SeqCst);
    let (s, v, raw) = t.chat_as(KA, "claude-x", json!({"max_tokens": 50})).await;
    assert_eq!(s, 503, "{raw}");
    assert_eq!(v["error"]["code"], "overloaded_error");
    assert_eq!(t.info().await["data"][0]["model_info"]["last_error"], "HTTP 529");
    an.status.store(200, Ordering::SeqCst);
    // adaptive thinking is what reaches the provider
    assert_eq!(t.chat_as(KA, "claude-x", json!({"reasoning_effort": "high", "max_tokens": 50})).await.0, 200);
    assert_eq!(an.seen.lock().unwrap().last().unwrap().1["thinking"]["type"], "adaptive");
    // one request cost AN_COST (> 0.003): the next one is refused before the provider is called
    let hits = an.seen.lock().unwrap().len();
    let (s, v, _) = t.chat_as(KA, "claude-x", json!({})).await;
    assert_eq!(s, 400);
    assert_eq!(v["error"]["type"], "budget_exceeded");
    assert_eq!(an.seen.lock().unwrap().len(), hits);
    // invalid selector is refused at registration; other paths are not served
    let mut bad = claude(&an, json!({"model_info": {"anthropic_thinking": "sometimes"}}));
    bad["model_info"]["id"] = json!("dep-bad");
    bad["model_name"] = json!("claude-bad");
    assert_eq!(t.new_model(bad).await.0, 400);
}

#[tokio::test]
async fn persistence_across_restart_keeps_models_spend_and_overlays() {
    let t = setup().await;
    assert_eq!(
        t.new_model(deployment("paid-a", "dep-1", &t.up, json!({"litellm_params": {"max_budget": 1.0, "budget_duration": "30d"}}))).await.0,
        200
    );
    assert_eq!(t.chat_as(KA, "paid-a", json!({})).await.0, 200);
    t.call(reqwest::Method::POST, "/key/update", Some(ADMIN), Some(json!({"key": KB, "models": ["paid"]}))).await;
    t.api().flush();
    // "restart": a new router on the same state dir
    let t2 = boot(t.dir.clone(), t.text.clone(), t.up.clone()).await;
    let info = t2.info().await;
    assert_eq!(dep_count(&info), 1);
    assert!((T::spend_of(&info, "dep-1") - 0.002).abs() < 1e-9, "spend survived");
    assert_eq!(info["data"][0]["litellm_params"]["max_budget"], 1.0);
    assert_eq!(t2.chat_as(KB, "paid-a", json!({})).await.0, 200, "overlay survived and the key decrypts");
    assert_eq!(t2.up.last().0, "Bearer sk-real-secret-1");
    assert_eq!(t2.chat_as(KB, "local-hot", json!({})).await.0, 403);
    assert_eq!(t2.call(reqwest::Method::POST, "/model/delete", Some(ADMIN), Some(json!({"id": "dep-1"}))).await.0, 200);
    let t3 = boot(t.dir.clone(), t.text.clone(), t.up.clone()).await;
    assert_eq!(dep_count(&t3.info().await), 0);
}

#[tokio::test]
async fn management_refuses_without_the_master_secret() {
    let dir = std::env::temp_dir().join(format!("vr-apim-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
    std::fs::create_dir_all(&dir).unwrap();
    let text = cfg_text(&dir, "VR_APIM_SECRET_UNSET_VAR");
    let up = mock_up().await;
    let t = boot(dir.clone(), text, up).await;
    let (s, v, raw) = t.new_model(deployment("paid-a", "dep-1", &t.up, json!({}))).await;
    assert_eq!(s, 503);
    assert_eq!(v["error"]["type"], "management_unavailable");
    assert!(raw.contains("secret_key_env"));
    assert!(!dir.join("state").exists(), "nothing was written");
    assert!(t.api().init_error().is_some());
    // config validation: an admin key needs secret_key_env
    let cfg = vram_router::config::Config::parse(&t.text.replace("secret_key_env = \"VR_APIM_SECRET_UNSET_VAR\"", "")).unwrap();
    assert!(cfg.validate().iter().any(|e| e.contains("secret_key_env")), "{:?}", cfg.validate());
}

#[tokio::test]
async fn admin_ui_lists_and_deletes_api_models() {
    let t = setup().await;
    assert_eq!(
        t.new_model(deployment("paid-a", "dep-1", &t.up, json!({"litellm_params": {"max_budget": 2.0, "budget_duration": "30d"}}))).await.0,
        200
    );
    let admin = serve_admin(&t.rig, None).await;
    let (s, raw): (u16, String) = {
        let r = t.rig.http.get(format!("{admin}/admin/api/api-models")).send().await.unwrap();
        (r.status().as_u16(), r.text().await.unwrap())
    };
    assert_eq!(s, 200);
    assert!(!raw.contains("sk-real-secret-1"));
    let v: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(v["enabled"], true);
    assert_eq!(v["data"][0]["model_info"]["id"], "dep-1");
    let r = t.rig.http.delete(format!("{admin}/admin/api/api-models/dep-1")).send().await.unwrap();
    assert_eq!(r.status(), 200);
    assert_eq!(t.rig.http.delete(format!("{admin}/admin/api/api-models/dep-1")).send().await.unwrap().status(), 404);
    assert_eq!(dep_count(&t.info().await), 0);
    // UI shell: the page, its route and its API
    let html = t.rig.http.get(format!("{admin}/ui")).send().await.unwrap().text().await.unwrap();
    for m in ["#/api-models", "api-models", "/admin/api/api-models", "buildApiModels", "updateApiModels", "access groups", "budget"] {
        assert!(html.contains(m), "missing UI marker {m}");
    }
    assert!(!html.contains("http://") && !html.contains("https://"));
    assert!(!html.contains("innerHTML"));
}

// ---- compat listener: keyless internal clients (compat_auth = "none") ----

async fn keyless(t: &T, base: &str, m: reqwest::Method, path: &str, body: Value) -> u16 {
    t.rig.http.request(m, format!("{base}{path}")).json(&body).send().await.unwrap().status().as_u16()
}

#[tokio::test]
async fn keyless_compat_reaches_config_models_only() {
    let t = setup().await;
    assert_eq!(t.new_model(deployment("paid-a", "dep-1", &t.up, json!({}))).await.0, 200);
    let (c, m) = (t.rig.compat_url.clone(), t.rig.url.clone());
    let post = reqwest::Method::POST;
    let chat = |model: &str| json!({"model": model, "messages": [{"role": "user", "content": "hi"}]});
    // config alias / model: chat, embeddings, rerank (both spellings) on compat without any key
    assert_eq!(keyless(&t, &c, post.clone(), "/v1/chat/completions", chat("local-hot")).await, 200);
    assert_eq!(keyless(&t, &c, post.clone(), "/v1/embeddings", json!({"model": "embedder", "input": "x"})).await, 200);
    assert_eq!(keyless(&t, &c, post.clone(), "/rerank", json!({"model": "embedder", "query": "q"})).await, 200);
    // dynamic (paid) deployment, management and key routes: still need a key
    assert_eq!(keyless(&t, &c, post.clone(), "/v1/chat/completions", chat("paid-a")).await, 401);
    assert_eq!(t.up.hits(), 0);
    assert!(matches!(keyless(&t, &c, post.clone(), "/model/new", deployment("x", "d", &t.up, json!({}))).await, 401 | 403));
    assert!(matches!(keyless(&t, &c, reqwest::Method::GET, "/model/info", json!({})).await, 401 | 403));
    assert!(matches!(keyless(&t, &c, post.clone(), "/key/update", json!({})).await, 401 | 403));
    // the main listener never trusts anyone, and a client-sent marker header changes nothing
    assert_eq!(keyless(&t, &m, post.clone(), "/v1/chat/completions", chat("local-hot")).await, 401);
    let spoof = t
        .rig
        .http
        .post(format!("{m}/v1/chat/completions"))
        .header("x-vr-trusted-internal", "1")
        .json(&chat("local-hot"))
        .send()
        .await
        .unwrap();
    assert_eq!(spoof.status(), 401);
    // an invalid key on compat is not silently accepted
    let bad = t.rig.http.post(format!("{c}/v1/chat/completions")).bearer_auth("nope").json(&chat("local-hot")).send().await.unwrap();
    assert_eq!(bad.status(), 401);
}

#[tokio::test]
async fn compat_bearer_mode_still_requires_a_key() {
    set_secret();
    let dir = std::env::temp_dir().join(format!("vr-apim-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
    std::fs::create_dir_all(&dir).unwrap();
    let text = cfg_text(&dir, "VR_APIM_SECRET").replacen(
        "max_retryable_body_bytes = 1048576",
        "max_retryable_body_bytes = 1048576\ncompat_auth=\"bearer\"",
        1,
    );
    let t = boot(dir, text, mock_up().await).await;
    let c = t.rig.compat_url.clone();
    let body = json!({"model": "local-hot", "messages": [{"role": "user", "content": "hi"}]});
    assert_eq!(keyless(&t, &c, reqwest::Method::POST, "/v1/chat/completions", body.clone()).await, 401);
    assert_eq!(keyless(&t, &c, reqwest::Method::GET, "/running", json!({})).await, 401);
}

#[tokio::test]
async fn api_models_are_refused_when_no_api_keys_are_configured() {
    let t = setup().await;
    assert_eq!(t.new_model(deployment("paid-a", "dep-1", &t.up, json!({}))).await.0, 200);
    // reload a config without any api_keys: the gateway is open, but paid deployments must not be
    let text = t.text.split("\n[[server.api_keys]]").next().unwrap().to_string();
    std::fs::write(&t.cfg_path, &text).unwrap();
    t.rig.sched.reload_from_file().await.unwrap();
    assert!(t.rig.sched.cfg.current().server.api_keys.is_empty());
    let (s, _, raw) = t.chat_as("anything", "paid-a", json!({})).await;
    assert_eq!(s, 401, "{raw}");
    assert_eq!(t.up.hits(), 0);
    let (s, _, _) = t.chat_as("anything", "local-hot", json!({})).await;
    assert_eq!(s, 200, "config models stay open without keys");
}

// ---- spend accounting: reservations, disconnects, PATCH, api_base policy, history after delete ----

/// Mock provider under test control: non-streamed calls wait for a permit (`gate`) and every arrival is counted; streamed
/// calls emit content forever (never any usage) until the client goes away.
struct Gated {
    url: String,
    hits: Arc<AtomicUsize>,
    gate: Arc<tokio::sync::Semaphore>,
}

async fn mock_gated() -> Gated {
    #[derive(Clone)]
    struct G(Arc<AtomicUsize>, Arc<tokio::sync::Semaphore>);
    async fn chat(State(G(hits, gate)): State<G>, Json(v): Json<Value>) -> axum::response::Response {
        hits.fetch_add(1, Ordering::SeqCst);
        if v.get("stream").and_then(Value::as_bool) == Some(true) {
            let s = futures_util::stream::unfold(0u32, |n| async move {
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                let line = "data: {\"id\":\"1\",\"model\":\"up-id\",\"choices\":[{\"delta\":{\"content\":\"abcdefghijkl\"}}]}\n\n";
                Some((Ok::<Bytes, std::io::Error>(Bytes::from(line)), n + 1))
            });
            return axum::response::Response::builder()
                .header("content-type", "text/event-stream")
                .body(axum::body::Body::from_stream(s))
                .unwrap();
        }
        gate.acquire().await.unwrap().forget();
        Json(json!({"id": "1", "model": "up-id", "choices": [{"message": {"role": "assistant", "content": "hello"}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50}}))
        .into_response()
    }
    let hits = Arc::new(AtomicUsize::new(0));
    let gate = Arc::new(tokio::sync::Semaphore::new(0));
    let app = Router::new().route("/v1/chat/completions", post(chat)).with_state(G(hits.clone(), gate.clone()));
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/v1", l.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    Gated { url, hits, gate }
}

async fn until(what: &str, mut f: impl FnMut() -> bool) {
    for _ in 0..500 {
        if f() {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    panic!("timed out waiting for: {what}");
}

fn spawn_chat(t: &T, key: &str, model: &str, extra: Value) -> tokio::task::JoinHandle<u16> {
    let http = t.rig.http.clone();
    let url = format!("{}/v1/chat/completions", t.rig.url);
    let mut b = json!({"model": model, "messages": [{"role": "user", "content": "hi"}]});
    for (k, v) in extra.as_object().cloned().unwrap_or_default() {
        b[k] = v;
    }
    let key = key.to_string();
    tokio::spawn(async move { http.post(url).bearer_auth(key).json(&b).send().await.unwrap().status().as_u16() })
}

fn reserved_of(t: &T, id: &str) -> f64 {
    t.api().get(id).unwrap().state_copy(t.api().now_ms()).reserved
}

#[tokio::test]
async fn concurrent_requests_cannot_overshoot_the_budget() {
    let t = setup().await;
    let g = mock_gated().await;
    let up = Up { url: g.url.clone(), ..t.up.clone() };
    // estimate per request ~ 0.0202 (1000 reserved output tokens * 2e-5 + input); budget fits two reservations, not three
    let extra = json!({"litellm_params": {"max_budget": 0.05}});
    assert_eq!(t.new_model(deployment("paid-a", "dep-1", &up, extra)).await.0, 200);
    let hs: Vec<_> = (0..6).map(|_| spawn_chat(&t, KA, "paid-a", json!({"max_tokens": 1000}))).collect();
    until("4 refusals and 2 admitted calls", || hs.iter().filter(|h| h.is_finished()).count() == 4 && g.hits.load(Ordering::SeqCst) == 2)
        .await;
    assert!(reserved_of(&t, "dep-1") > 0.04, "two reservations held");
    g.gate.add_permits(2);
    let mut codes = Vec::new();
    for h in hs {
        codes.push(h.await.unwrap());
    }
    codes.sort();
    assert_eq!(codes, vec![200, 200, 400, 400, 400, 400], "only what the budget can hold was sent upstream");
    assert_eq!(g.hits.load(Ordering::SeqCst), 2);
    let info = t.info().await;
    assert!((T::spend_of(&info, "dep-1") - 0.004).abs() < 1e-9, "settled with the real usage, not the estimate");
    assert!(reserved_of(&t, "dep-1") < 1e-12, "reservations released");
    // the budget is free again for the next request
    g.gate.add_permits(1);
    assert_eq!(t.chat_as(KA, "paid-a", json!({"max_tokens": 1000})).await.0, 200);
}

#[tokio::test]
async fn a_failed_or_refused_upstream_call_releases_its_reservation_without_charge() {
    let t = setup().await;
    let extra = json!({"litellm_params": {"max_budget": 1.0}});
    assert_eq!(t.new_model(deployment("paid-a", "dep-1", &t.up, extra)).await.0, 200);
    t.up.status.store(500, Ordering::SeqCst);
    assert_eq!(t.chat_as(KA, "paid-a", json!({})).await.0, 500);
    assert!(reserved_of(&t, "dep-1") < 1e-12);
    assert_eq!(T::spend_of(&t.info().await, "dep-1"), 0.0);
}

#[tokio::test]
async fn a_client_leaving_mid_stream_is_still_charged_an_estimate() {
    let t = setup().await;
    let g = mock_gated().await;
    let up = Up { url: g.url.clone(), ..t.up.clone() };
    assert_eq!(t.new_model(deployment("paid-a", "dep-1", &up, json!({"litellm_params": {"max_budget": 10.0}}))).await.0, 200);
    let mut r = t
        .rig
        .http
        .post(format!("{}/v1/chat/completions", t.rig.url))
        .bearer_auth(KA)
        .json(&json!({"model": "paid-a", "stream": true, "max_tokens": 500, "messages": [{"role": "user", "content": "hi"}]}))
        .send()
        .await
        .unwrap();
    for _ in 0..3 {
        assert!(r.chunk().await.unwrap().is_some());
    }
    drop(r); // the provider never reports usage; it keeps generating until the router hangs up
    let api = t.api();
    until("the abandoned stream to be charged", || api.get("dep-1").unwrap().state_copy(api.now_ms()).spend_total > 0.0).await;
    let st = api.get("dep-1").unwrap().state_copy(api.now_ms());
    assert!(st.reserved < 1e-12, "reservation released");
    // at least the input estimate (~14 tokens), at most input + the reserved output cap (500 tokens)
    assert!(st.spend_total > 1e-4 && st.spend_total <= 14.0 * 1e-5 + 500.0 * 2e-5 + 1e-4, "{}", st.spend_total);
}

#[tokio::test]
async fn patch_while_a_request_is_in_flight_neither_loses_nor_doubles_spend() {
    let t = setup().await;
    let g = mock_gated().await;
    let up = Up { url: g.url.clone(), ..t.up.clone() };
    assert_eq!(t.new_model(deployment("paid-a", "dep-1", &up, json!({"litellm_params": {"max_budget": 5.0}}))).await.0, 200);
    let h = spawn_chat(&t, KA, "paid-a", json!({}));
    until("the request to reach the provider", || g.hits.load(Ordering::SeqCst) == 1).await;
    for budget in [6.0, 7.0] {
        let (s, v, _) = t
            .call(
                reqwest::Method::PATCH,
                "/model/dep-1/update",
                Some(ADMIN),
                Some(json!({"litellm_params": {"max_budget": budget}, "model_info": {"note": "edited"}})),
            )
            .await;
        assert_eq!(s, 200, "{v}");
    }
    g.gate.add_permits(1);
    assert_eq!(h.await.unwrap(), 200);
    let info = t.info().await;
    assert!((T::spend_of(&info, "dep-1") - 0.002).abs() < 1e-9, "the in-flight request was charged to the edited deployment");
    assert!((info["data"][0]["model_info"]["spend_total"].as_f64().unwrap() - 0.002).abs() < 1e-9);
    assert_eq!(info["data"][0]["litellm_params"]["max_budget"], 7.0);
    // persisted once, not twice: a restart sees the same figure
    t.api().flush();
    let t2 = boot(t.dir.clone(), t.text.clone(), t.up.clone()).await;
    assert!((T::spend_of(&t2.info().await, "dep-1") - 0.002).abs() < 1e-9);
}

#[tokio::test]
async fn spend_history_survives_delete_and_re_add_of_the_same_id_or_name() {
    let t = setup().await;
    let extra = json!({"litellm_params": {"max_budget": 1.0, "budget_duration": "30d"}});
    assert_eq!(t.new_model(deployment("paid-a", "dep-1", &t.up, extra.clone())).await.0, 200);
    assert_eq!(t.chat_as(KA, "paid-a", json!({})).await.0, 200);
    let del = |id: &'static str| t.call(reqwest::Method::POST, "/model/delete", Some(ADMIN), Some(json!({"id": id})));
    assert_eq!(del("dep-1").await.0, 200);
    assert_eq!(dep_count(&t.info().await), 0);
    // same id, in the same window: the 0.002 is still there
    assert_eq!(t.new_model(deployment("paid-a", "dep-1", &t.up, extra.clone())).await.0, 200);
    assert!((T::spend_of(&t.info().await, "dep-1") - 0.002).abs() < 1e-9);
    // also across a flush and a restart while deleted
    assert_eq!(t.chat_as(KA, "paid-a", json!({})).await.0, 200);
    assert_eq!(del("dep-1").await.0, 200);
    t.api().flush();
    let t2 = boot(t.dir.clone(), t.text.clone(), t.up.clone()).await;
    assert_eq!(t2.new_model(deployment("paid-a", "dep-1", &t2.up, extra.clone())).await.0, 200);
    assert!((T::spend_of(&t2.info().await, "dep-1") - 0.004).abs() < 1e-9);
    // no explicit id: the single deleted deployment of that name lends its id back
    assert_eq!(t2.call(reqwest::Method::POST, "/model/delete", Some(ADMIN), Some(json!({"id": "dep-1"}))).await.0, 200);
    let mut anon = deployment("paid-a", "x", &t2.up, extra);
    anon["model_info"].as_object_mut().unwrap().remove("id");
    let (s, v, _) = t2.new_model(anon).await;
    assert_eq!(s, 200);
    assert_eq!(v["model_info"]["id"], "dep-1");
    assert!((v["model_info"]["spend"].as_f64().unwrap() - 0.004).abs() < 1e-9);
}

#[test]
fn deleted_spend_history_is_purged_after_the_retention() {
    let s = Store::open(None, SECRET).unwrap();
    s.save_spend(&[("d".into(), "n".into(), 1, 0.5, 2.0)]).unwrap();
    s.delete_model("d", "n", 1_000, (1, 0.5, 2.0)).unwrap();
    assert_eq!(s.load_spend("d", 1_000).unwrap(), Some((1, 0.5, 2.0)));
    assert_eq!(s.tombstones_named("n", 0).unwrap(), vec!["d".to_string()]);
    assert_eq!(s.load_spend("d", 1_001).unwrap(), None, "older than the retention");
    s.purge_spend(1_001).unwrap();
    assert!(s.tombstones_named("n", 0).unwrap().is_empty());
    // a late flush of a live ledger never revives a tombstone
    s.save_spend(&[("e".into(), "m".into(), 1, 1.0, 1.0)]).unwrap();
    s.delete_model("e", "m", 5, (1, 1.0, 1.0)).unwrap();
    s.save_spend(&[("e".into(), "m".into(), 1, 1.5, 1.5)]).unwrap();
    assert_eq!(s.tombstones_named("m", 0).unwrap(), vec!["e".to_string()]);
}

#[tokio::test]
async fn api_base_must_not_silently_receive_the_stored_key() {
    let t = setup().await;
    let mk = |name: &str, id: &str, base: &str, confirm: Option<bool>| {
        let mut d = deployment(name, id, &t.up, json!({}));
        d["litellm_params"]["api_base"] = json!(base);
        let o = d["litellm_params"].as_object_mut().unwrap();
        o.remove("allow_custom_api_base");
        if let Some(c) = confirm {
            o.insert("allow_custom_api_base".into(), json!(c));
        }
        d
    };
    // a custom origin (loopback, private, another host) needs the confirmation
    for base in ["http://127.0.0.1:9/v1", "http://192.0.2.3/v1", "https://proxy.example.com/v1", "http://api.openai.com/v1"] {
        let (s, v, _) = t.new_model(mk("paid-x", "dep-x", base, None)).await;
        assert_eq!(s, 400, "{base}: {v}");
        assert!(v["error"]["message"].as_str().unwrap().contains("allow_custom_api_base"), "{v}");
        assert_eq!(t.new_model(mk("paid-x", "dep-x", base, Some(false))).await.0, 400);
    }
    // never, even confirmed: metadata / link-local / unspecified, user information, query strings
    for base in [
        "http://169.254.169.254/v1",
        "http://[fe80::1]/v1",
        "http://0.0.0.0/v1",
        "https://user:pw@proxy.example.com/v1",
        "https://proxy.example.com/v1?token=abc",
    ] {
        assert_eq!(t.new_model(mk("paid-x", "dep-x", base, Some(true))).await.0, 400, "{base}");
    }
    // the provider's own endpoint needs nothing
    assert_eq!(t.new_model(mk("paid-d", "dep-d", "https://api.openai.com/v1", None)).await.0, 200);
    // confirmed custom origin
    assert_eq!(t.new_model(mk("paid-a", "dep-1", &t.up.url, Some(true))).await.0, 200);

    let patch = |id: &str, body: Value| {
        let path = format!("/model/{id}/update");
        let t = &t;
        async move { t.call(reqwest::Method::PATCH, &path, Some(ADMIN), Some(body)).await }
    };
    // unrelated edits of a confirmed deployment keep working
    assert_eq!(patch("dep-1", json!({"litellm_params": {"max_budget": 3.0}})).await.0, 200);
    // moving the stored key to another host: refused unless confirmed again in the same request, or a new key comes along
    let (s, v, _) = patch("dep-1", json!({"litellm_params": {"api_base": "https://other.example.com/v1"}})).await;
    assert_eq!(s, 400, "{v}");
    assert_eq!(
        patch("dep-1", json!({"litellm_params": {"api_base": "https://other.example.com/v1", "allow_custom_api_base": false}})).await.0,
        400
    );
    assert_eq!(
        patch("dep-1", json!({"litellm_params": {"api_base": "https://other.example.com/v1", "allow_custom_api_base": true}})).await.0,
        200
    );
    assert_eq!(
        patch("dep-1", json!({"litellm_params": {"api_base": "https://third.example.com/v1", "api_key": "sk-new"}})).await.0,
        200,
        "a new key in the same request is a deliberate move"
    );
    // back to the provider default: fine
    assert_eq!(patch("dep-1", json!({"litellm_params": {"api_base": "https://api.openai.com/v1"}})).await.0, 200);
    // changing the provider keeps another provider's key: needs a new one
    assert_eq!(patch("dep-d", json!({"litellm_params": {"model": "mistral/m"}})).await.0, 400);
    assert_eq!(patch("dep-d", json!({"litellm_params": {"model": "mistral/m", "api_key": "sk-m", "api_base": null}})).await.0, 200);
}

#[tokio::test]
async fn budget_reservation_cannot_be_dodged_with_competing_keys_or_choices() {
    let t = setup().await;
    // price: 1e-5 in, 2e-5 out -> 1000 output tokens reserve ~0.02
    let extra = json!({"litellm_params": {"max_budget": 0.05}});
    assert_eq!(t.new_model(deployment("paid-a", "dep-1", &t.up, extra)).await.0, 200);
    // a small max_tokens next to a huge max_completion_tokens: the maximum is reserved (refused), not the first key
    let (s, v, _) = t.chat_as(KA, "paid-a", json!({"max_tokens": 1, "max_completion_tokens": 900_000})).await;
    assert_eq!((s, v["error"]["type"].as_str()), (400, Some("budget_exceeded")));
    // n multiplies the reservation
    let (s, _, _) = t.chat_as(KA, "paid-a", json!({"max_tokens": 1000, "n": 50})).await;
    assert_eq!(s, 400);
    let (s, _, _) = t.chat_as(KA, "paid-a", json!({"max_tokens": 1000, "best_of": 50})).await;
    assert_eq!(s, 400);
    assert_eq!(t.up.hits(), 0, "nothing was sent upstream");
    // a lone request that cannot fit what is left is refused too (no idle exception)
    let (s, _, _) = t.chat_as(KA, "paid-a", json!({"max_tokens": 5000})).await;
    assert_eq!(s, 400);
    // what fits goes through, and the body upstream carries the clamped values
    let (s, _, _) = t.chat_as(KA, "paid-a", json!({"max_tokens": 100, "max_output_tokens": 50, "n": 2})).await;
    assert_eq!(s, 200);
    let sent = t.up.last().1;
    assert_eq!((sent["max_tokens"].as_u64(), sent["max_output_tokens"].as_u64(), sent["n"].as_u64()), (Some(100), Some(50), Some(2)));
}

/// Anthropic mock whose stream reports input usage and a large cumulative output count, then keeps trickling text forever
/// (the stream never reaches `message_stop`).
async fn mock_an_endless() -> An {
    #[derive(Clone)]
    struct S(An);
    async fn messages(State(S(a)): State<S>, headers: axum::http::HeaderMap, Json(v): Json<Value>) -> axum::response::Response {
        a.seen.lock().unwrap().push((headers, v));
        let ev = |n: &str, d: Value| format!("event: {n}\ndata: {d}\n\n");
        let mut head = ev(
            "message_start",
            json!({"type": "message_start", "message": {"id": "msg_9", "type": "message", "role": "assistant", "model": "claude-x", "content": [], "usage": {"input_tokens": 1000, "output_tokens": 1}}}),
        );
        head +=
            &ev("content_block_start", json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}));
        head += &ev("message_delta", json!({"type": "message_delta", "delta": {}, "usage": {"output_tokens": 6000}}));
        let tick =
            ev("content_block_delta", json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "x"}}));
        let s = futures_util::stream::unfold(Some(head), move |first| {
            let tick = tick.clone();
            async move {
                let next = match first {
                    Some(h) => h,
                    None => {
                        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                        tick
                    }
                };
                Some((Ok::<Bytes, std::io::Error>(Bytes::from(next)), None))
            }
        });
        axum::response::Response::builder().header("content-type", "text/event-stream").body(axum::body::Body::from_stream(s)).unwrap()
    }
    let a = An { base: String::new(), seen: Default::default(), status: Arc::new(AtomicU16::new(200)) };
    let app = Router::new().route("/v1/messages", post(messages)).with_state(S(a.clone()));
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", l.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    An { base, ..a }
}

#[tokio::test]
async fn anthropic_reservation_follows_the_translated_limit_and_a_cut_stream_keeps_provider_usage() {
    let t = setup().await;
    let an = mock_an_endless().await;
    assert_eq!(t.new_model(claude(&an, json!({"litellm_params": {"max_budget": 10.0}}))).await.0, 200);
    let mut r = t
        .rig
        .http
        .post(format!("{}/v1/chat/completions", t.rig.url))
        .bearer_auth(KA)
        .json(&json!({"model": "claude-x", "stream": true, "reasoning_effort": "high", "messages": [{"role": "user", "content": "hi"}]}))
        .send()
        .await
        .unwrap();
    for _ in 0..3 {
        assert!(r.chunk().await.unwrap().is_some());
    }
    // thinking raises the provider's limit to 17408: that, not the 4096 default, is what was reserved
    let sent = an.seen.lock().unwrap().last().unwrap().1.clone();
    assert_eq!(sent["max_tokens"], 17408);
    assert!(reserved_of(&t, "dep-an") > 17408.0 * 2e-5, "reserved {}", reserved_of(&t, "dep-an"));
    drop(r); // cut: no message_stop, no final usage frame
    let api = t.api();
    until("the abandoned stream to be charged", || api.get("dep-an").unwrap().state_copy(api.now_ms()).spend_total > 0.0).await;
    let st = api.get("dep-an").unwrap().state_copy(api.now_ms());
    assert!(st.reserved < 1e-12, "reservation released");
    // the provider reported 1000 input and 6000 output tokens before the cut
    assert!(st.spend_total >= 1000.0 * 1e-5 + 6000.0 * 2e-5 - 1e-9, "charged only {}", st.spend_total);
    assert!(st.spend_total <= 1000.0 * 1e-5 + 17408.0 * 2e-5 + 1e-3, "{}", st.spend_total);
}
