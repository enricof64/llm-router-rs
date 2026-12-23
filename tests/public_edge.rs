//! Public edge keys: requests marked `X-Edge: public` by the Internet-facing proxy may only use keys with `public = true`.
mod common;
use common::*;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio_tungstenite::tungstenite::client::IntoClientRequest;

const PUB: &str = "pub-key-secret";
const INTERNAL: &str = "internal-key-secret";
const ADMIN: &str = "admin-key-secret";
static N: AtomicUsize = AtomicUsize::new(0);

fn sha(s: &str) -> String {
    hex::encode(Sha256::digest(s.as_bytes()))
}

fn cfg(extra_server: &str) -> String {
    let mut t = CFG.replace("max_retryable_body_bytes = 1048576", &format!("max_retryable_body_bytes = 1048576\n{extra_server}"));
    t += &format!(
        "\n[[server.api_keys]]\nname=\"edge-client\"\nkey_sha256=\"{}\"\npublic=true\nallowed_aliases=[\"qwen\",\"whisper-1\"]\n",
        sha(PUB)
    );
    t += &format!("\n[[server.api_keys]]\nname=\"internal\"\nkey_sha256=\"{}\"\nallowed_aliases=[\"*\"]\n", sha(INTERNAL));
    t += &format!("\n[[server.api_keys]]\nname=\"root\"\nkey_sha256=\"{}\"\nadmin=true\nallowed_aliases=[\"*\"]\n", sha(ADMIN));
    t
}

async fn edge_rig() -> Rig {
    unsafe { std::env::set_var("VR_EDGE_SECRET", "edge-test-master-secret-0123456789") };
    let dir = std::env::temp_dir().join(format!("vr-edge-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
    std::fs::create_dir_all(&dir).unwrap();
    // `edge_ride_only = false`: most tests are about authentication, they must be able to start a cold model.
    let text =
        cfg(&format!("state_dir = {:?}\nsecret_key_env = \"VR_EDGE_SECRET\"\nedge_ride_only = false", dir.join("state").to_str().unwrap()));
    rig_with(&text).await
}

fn body(model: &str) -> Value {
    json!({"model": model, "messages": [{"role": "user", "content": "hi"}]})
}

async fn post(r: &Rig, base: &str, path: &str, key: Option<&str>, edge: bool, b: Value) -> (u16, String) {
    let mut rb = r.http.post(format!("{base}{path}")).json(&b);
    if let Some(k) = key {
        rb = rb.bearer_auth(k);
    }
    if edge {
        rb = rb.header("x-edge", "public");
    }
    let resp = rb.send().await.unwrap();
    (resp.status().as_u16(), resp.text().await.unwrap())
}

async fn get(r: &Rig, base: &str, path: &str, key: Option<&str>, edge: bool) -> (u16, String) {
    let mut rb = r.http.get(format!("{base}{path}"));
    if let Some(k) = key {
        rb = rb.bearer_auth(k);
    }
    if edge {
        rb = rb.header("x-edge", "public");
    }
    let resp = rb.send().await.unwrap();
    (resp.status().as_u16(), resp.text().await.unwrap())
}

#[tokio::test]
async fn json_route_edge_matrix() {
    let r = edge_rig().await;
    let u = r.url.clone();
    let p = "/v1/chat/completions";
    assert_eq!(post(&r, &u, p, Some(PUB), true, body("qwen")).await.0, 200, "public key on the edge");
    // an alias the public key is not allowed -> normal alias check
    assert_eq!(post(&r, &u, p, Some(PUB), true, body("coder")).await.0, 403);
    let (s, t) = post(&r, &u, p, Some(INTERNAL), true, body("qwen")).await;
    assert_eq!((s, t.contains("key_not_public")), (403, true), "non-public key");
    let (s, t) = post(&r, &u, p, Some(ADMIN), true, body("qwen")).await;
    assert_eq!((s, t.contains("key_not_public")), (403, true), "admin key");
    assert_eq!(post(&r, &u, p, None, true, body("qwen")).await.0, 401, "keyless");
    assert_eq!(post(&r, &u, p, Some("nope"), true, body("qwen")).await.0, 401, "unknown token");
    // without the marker nothing changes: internal keys keep working, the public key too
    assert_eq!(post(&r, &u, p, Some(INTERNAL), false, body("coder")).await.0, 200);
    assert_eq!(post(&r, &u, p, Some(PUB), false, body("qwen")).await.0, 200);
    // the refusal of a non-public key is an event with the key NAME, never the secret
    let ev = r.sched.metrics.events().list(50, Some("edge_refused"));
    assert!(ev.iter().any(|e| e.detail.as_deref().is_some_and(|d| d.contains("internal"))));
    assert!(ev.iter().all(|e| !e.detail.as_deref().unwrap_or("").contains(INTERNAL)));
}

#[tokio::test]
async fn sse_route_edge() {
    let r = edge_rig().await;
    let mut b = body("qwen");
    b["stream"] = json!(true);
    let (s, t) = post(&r, &r.url, "/v1/chat/completions", Some(PUB), true, b.clone()).await;
    assert_eq!(s, 200);
    assert!(t.contains("data:"));
    assert_eq!(post(&r, &r.url, "/v1/chat/completions", Some(INTERNAL), true, b.clone()).await.0, 403);
    assert_eq!(post(&r, &r.url, "/v1/chat/completions", None, true, b).await.0, 401);
}

#[tokio::test]
async fn other_json_routes_edge() {
    let r = edge_rig().await;
    for path in ["/v1/completions", "/v1/responses", "/v1/embeddings", "/v1/rerank", "/rerank", "/v1/audio/speech"] {
        assert_eq!(post(&r, &r.url, path, Some(INTERNAL), true, body("qwen")).await.0, 403, "{path}");
        assert_eq!(post(&r, &r.url, path, None, true, body("qwen")).await.0, 401, "{path}");
    }
}

#[tokio::test]
async fn upload_route_edge() {
    let r = edge_rig().await;
    for (key, want) in [(Some(INTERNAL), 403), (Some(ADMIN), 403), (None, 401)] {
        let f = reqwest::multipart::Form::new()
            .text("model", "whisper-1")
            .part("file", reqwest::multipart::Part::bytes(vec![0u8; 64]).file_name("a.wav"));
        let mut rb = r.http.post(format!("{}/v1/audio/transcriptions", r.url)).header("x-edge", "public").multipart(f);
        if let Some(k) = key {
            rb = rb.bearer_auth(k);
        }
        assert_eq!(rb.send().await.unwrap().status(), want, "{key:?}");
    }
}

#[tokio::test]
async fn websocket_route_edge() {
    let r = edge_rig().await;
    let addr = r.url.trim_start_matches("http://").to_string();
    for (key, want) in [(INTERNAL, 403u16), (ADMIN, 403)] {
        let mut req = format!("ws://{addr}/v1/realtime?model=whisper-1").into_client_request().unwrap();
        req.headers_mut().insert("x-edge", "public".parse().unwrap());
        req.headers_mut().insert("authorization", format!("Bearer {key}").parse().unwrap());
        match tokio_tungstenite::connect_async(req).await {
            Err(tokio_tungstenite::tungstenite::Error::Http(resp)) => assert_eq!(resp.status().as_u16(), want),
            other => panic!("expected an HTTP refusal, got {:?}", other.map(|_| ())),
        }
    }
    let mut req = format!("ws://{addr}/v1/realtime?model=whisper-1").into_client_request().unwrap();
    req.headers_mut().insert("x-edge", "public".parse().unwrap());
    match tokio_tungstenite::connect_async(req).await {
        Err(tokio_tungstenite::tungstenite::Error::Http(resp)) => assert_eq!(resp.status().as_u16(), 401),
        other => panic!("expected 401, got {:?}", other.map(|_| ())),
    }
    // a public key passes the gate (the upgrade itself then needs a real engine: only "not 401/403" is asserted)
    let mut req = format!("ws://{addr}/v1/realtime?model=whisper-1").into_client_request().unwrap();
    req.headers_mut().insert("x-edge", "public".parse().unwrap());
    req.headers_mut().insert("authorization", format!("Bearer {PUB}").parse().unwrap());
    if let Err(tokio_tungstenite::tungstenite::Error::Http(resp)) = tokio_tungstenite::connect_async(req).await {
        assert!(!matches!(resp.status().as_u16(), 401 | 403), "{}", resp.status());
    }
}

#[tokio::test]
async fn compat_keyless_never_counts_on_the_edge() {
    let r = rig_with(&cfg("compat_auth=\"none\"\nsecret_key_env=\"X\"")).await;
    // the trusted keyless shortcut works internally...
    assert_eq!(post(&r, &r.compat_url, "/v1/chat/completions", None, false, body("qwen")).await.0, 200);
    // ...never when the request is marked as edge
    assert_eq!(post(&r, &r.compat_url, "/v1/chat/completions", None, true, body("qwen")).await.0, 401);
    assert_eq!(post(&r, &r.compat_url, "/v1/chat/completions", Some(INTERNAL), true, body("qwen")).await.0, 403);
    assert_eq!(post(&r, &r.compat_url, "/v1/chat/completions", Some(PUB), true, body("qwen")).await.0, 200);
    // llama-swap routes: 404 for any edge request
    for p in ["/running", "/health"] {
        assert_eq!(get(&r, &r.compat_url, p, Some(PUB), true).await.0, 404, "{p}");
    }
    assert_eq!(post(&r, &r.compat_url, "/unload", Some(PUB), true, json!({})).await.0, 404);
    assert_eq!(get(&r, &r.compat_url, "/upstream/qwen/slots", Some(PUB), true).await.0, 404);
}

#[tokio::test]
async fn admin_and_management_routes_are_closed_to_the_edge() {
    let r = edge_rig().await;
    for key in [PUB, INTERNAL, ADMIN] {
        for p in [
            "/admin/status",
            "/model/info",
            "/v1/model/info",
            "/key/info",
            "/running",
            "/metrics",
            "/ui",
            "/unload",
            "/upstream/qwen/x",
            "/api/models/unload/qwen",
        ] {
            assert_eq!(get(&r, &r.url, p, Some(key), true).await.0, 404, "GET {p} with {key}");
        }
        assert_eq!(post(&r, &r.url, "/model/new", Some(key), true, json!({})).await.0, 404);
        assert_eq!(post(&r, &r.url, "/key/update", Some(key), true, json!({})).await.0, 404);
    }
    // the same admin key without the marker still reaches the management API
    assert_eq!(get(&r, &r.url, "/key/info", Some(ADMIN), false).await.0, 200);
    // the admin listener answers 404 to an edge request even with its token
    let admin = serve_admin(&r, None).await;
    assert_eq!(get(&r, &admin, "/admin/api/status", None, true).await.0, 404);
    assert_eq!(get(&r, &admin, "/ui", None, true).await.0, 404);
    assert_eq!(get(&r, &admin, "/admin/api/status", None, false).await.0, 200);
}

#[tokio::test]
async fn models_listing_on_the_edge_is_filtered_and_needs_a_key() {
    let r = edge_rig().await;
    let (s, t) = get(&r, &r.url, "/v1/models", Some(PUB), true).await;
    assert_eq!(s, 200);
    let ids: Vec<String> =
        serde_json::from_str::<Value>(&t).unwrap()["data"].as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap().into()).collect();
    assert_eq!(ids, vec!["qwen".to_string(), "whisper-1".to_string()]);
    assert_eq!(get(&r, &r.url, "/v1/models", None, true).await.0, 401);
    assert_eq!(get(&r, &r.url, "/v1/models", Some(INTERNAL), true).await.0, 403);
    // internal listing is unchanged (no key needed on a keyed gateway is not part of this feature: a key still lists everything)
    let (_, t) = get(&r, &r.url, "/v1/models", Some(INTERNAL), false).await;
    assert!(serde_json::from_str::<Value>(&t).unwrap()["data"].as_array().unwrap().len() > 2);
    // /health stays open for the proxy's own checks
    assert_eq!(get(&r, &r.url, "/health", None, true).await.0, 200);
}

#[test]
fn config_validation_rules() {
    let ok = cfg("");
    assert!(!vram_router::config::Config::parse(&ok).unwrap().validate().iter().any(|e| e.contains("public")));
    for (bad, what) in
        [("admin=true\npublic=true\nallowed_aliases=[\"qwen\"]", "admin"), ("public=true\nallowed_aliases=[\"*\"]", "no \"*\"")]
    {
        let t = format!("{}\n[[server.api_keys]]\nname=\"bad\"\nkey_sha256=\"{}\"\n{bad}\n", cfg("secret_key_env=\"X\""), sha("x"));
        let errs = vram_router::config::Config::parse(&t).unwrap().validate();
        assert!(errs.iter().any(|e| e.contains("api key bad") && e.contains("public") && e.contains(what)), "{what}: {errs:?}");
    }
    // default is false
    let c = vram_router::config::Config::parse(&ok).unwrap();
    assert!(c.server.api_keys.iter().filter(|k| k.public).map(|k| k.name.as_str()).eq(["edge-client"]));
}

#[tokio::test]
async fn overlay_keeps_public_and_refuses_wildcard() {
    let r = edge_rig().await;
    let u = r.url.clone();
    let upd = |models: Value| json!({"key": PUB, "models": models});
    // a runtime overlay can only NARROW a public key's file list (qwen, whisper-1): never "*", never a name outside the file
    assert_eq!(post(&r, &u, "/key/update", Some(ADMIN), false, upd(json!(["*"]))).await.0, 400);
    assert_eq!(post(&r, &u, "/key/update", Some(ADMIN), false, upd(json!(["coder"]))).await.0, 200);
    assert_eq!(post(&r, &u, "/v1/chat/completions", Some(PUB), true, body("coder")).await.0, 403, "outside the file list");
    assert_eq!(post(&r, &u, "/key/update", Some(ADMIN), false, upd(json!(["qwen"]))).await.0, 200);
    // the key stays public and the narrowed overlay governs what it may call on the edge
    assert_eq!(post(&r, &u, "/v1/chat/completions", Some(PUB), true, body("qwen")).await.0, 200);
    assert_eq!(post(&r, &u, "/v1/chat/completions", Some(PUB), true, body("coder")).await.0, 403);
    let ids: Vec<String> = serde_json::from_str::<Value>(&get(&r, &u, "/v1/models", Some(PUB), true).await.1).unwrap()["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap().into())
        .collect();
    assert_eq!(ids, vec!["qwen".to_string()]);
    // a non-public key's overlay is not affected by the rule, and does not make it public
    assert_eq!(post(&r, &u, "/key/update", Some(ADMIN), false, json!({"key": INTERNAL, "models": ["*"]})).await.0, 200);
    assert_eq!(post(&r, &u, "/v1/chat/completions", Some(INTERNAL), true, body("qwen")).await.0, 403);
}

#[tokio::test]
async fn edge_wildcard_in_a_stale_overlay_is_ignored() {
    // A key made public after it received a "*" overlay must not get a wildcard on the edge.
    let r = edge_rig().await;
    r.sched.cfg.current().overlay.set(&sha(PUB), vec!["*".into()]);
    // the wildcard is dropped from the effective list of a public key (fail closed: nothing widens, on or off the edge)
    assert_eq!(post(&r, &r.url, "/v1/chat/completions", Some(PUB), true, body("coder")).await.0, 403);
    assert_eq!(post(&r, &r.url, "/v1/chat/completions", Some(PUB), false, body("coder")).await.0, 403);
}

struct AdminEnv {
    rig: Rig,
    admin: String,
    path: PathBuf,
}

async fn admin_env() -> AdminEnv {
    let text = cfg("secret_key_env = \"VR_EDGE_SECRET_UNSET\"\nedge_ride_only = false");
    let rig = rig_with(&text).await;
    let dir = std::env::temp_dir().join(format!("vr-edge-adm-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("config.toml");
    std::fs::write(&path, &text).unwrap();
    rig.sched.cfg.set_source(path.clone(), text);
    let admin = serve_admin(&rig, None).await;
    AdminEnv { rig, admin, path }
}

impl AdminEnv {
    async fn send(&self, m: reqwest::Method, p: String, b: Value) -> (u16, Value) {
        let r = self.rig.http.request(m, format!("{}{p}", self.admin)).json(&b).send().await.unwrap();
        (r.status().as_u16(), r.json().await.unwrap_or(Value::Null))
    }
}

#[tokio::test]
async fn admin_api_creates_and_edits_public_keys() {
    let e = admin_env().await;
    let post_k = |b: Value| e.send(reqwest::Method::POST, "/admin/api/keys".into(), b);
    // a public key needs explicit aliases
    assert_eq!(post_k(json!({"name": "web", "public": true, "allowed_aliases": ["*"]})).await.0, 422);
    let (st, v) = post_k(json!({"name": "web", "public": true, "allowed_aliases": ["qwen"]})).await;
    assert_eq!(st, 200, "{v}");
    let secret = v["key"].as_str().unwrap().to_string();
    assert!(std::fs::read_to_string(&e.path).unwrap().contains("public = true"));
    // the new key works on the edge, and the listing says so
    assert_eq!(post(&e.rig, &e.rig.url, "/v1/chat/completions", Some(&secret), true, body("qwen")).await.0, 200);
    let l = e.rig.http.get(format!("{}/admin/api/keys", e.admin)).send().await.unwrap().json::<Value>().await.unwrap();
    let pubs: Vec<&str> =
        l["keys"].as_array().unwrap().iter().filter(|k| k["public"] == true).map(|k| k["name"].as_str().unwrap()).collect();
    assert!(pubs.contains(&"web") && pubs.contains(&"edge-client"));
    // a key created without the flag is internal
    let (_, v) = post_k(json!({"name": "lan", "allowed_aliases": ["qwen"]})).await;
    let lan = v["key"].as_str().unwrap().to_string();
    assert_eq!(post(&e.rig, &e.rig.url, "/v1/chat/completions", Some(&lan), true, body("qwen")).await.0, 403);
    // edits: flag on, then a wildcard on a public key is refused, admin keys cannot be public
    let put = |n: &str, b: Value| e.send(reqwest::Method::PUT, format!("/admin/api/keys/{n}"), b);
    assert_eq!(put("lan", json!({"allowed_aliases": ["qwen"], "public": true})).await.0, 200);
    assert_eq!(post(&e.rig, &e.rig.url, "/v1/chat/completions", Some(&lan), true, body("qwen")).await.0, 200);
    assert_eq!(put("lan", json!({"allowed_aliases": ["*"]})).await.0, 422, "wildcard on a key that is already public");
    assert_eq!(put("lan", json!({"allowed_aliases": ["*"], "public": false})).await.0, 200);
    assert_eq!(put("root", json!({"allowed_aliases": ["*"], "public": true})).await.0, 422);
    assert_eq!(put("edge-client", json!({"allowed_aliases": ["qwen", "*"], "public": true})).await.0, 422);
}

#[tokio::test]
async fn public_metrics_route_is_closed_to_the_edge() {
    let r = rig_with(&cfg("metrics_public = true\nsecret_key_env=\"X\"")).await;
    for base in [&r.url, &r.compat_url] {
        assert_eq!(get(&r, base, "/metrics", None, false).await.0, 200, "internal scrape keeps working on {base}");
        for key in [None, Some(PUB), Some(ADMIN)] {
            assert_eq!(get(&r, base, "/metrics", key, true).await.0, 404, "{key:?} on {base}");
        }
    }
}

/// Default `edge_ride_only = true`: an edge request never starts a cold model (503 `model_not_loaded` with `Retry-After`),
/// while the same request from the LAN does start it. `coder` is never started by the router on its own.
#[tokio::test]
async fn edge_request_never_starts_a_cold_model() {
    unsafe { std::env::set_var("VR_EDGE_SECRET", "edge-test-master-secret-0123456789") };
    let dir = std::env::temp_dir().join(format!("vr-edge-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
    std::fs::create_dir_all(&dir).unwrap();
    let mut text = cfg(&format!("state_dir = {:?}\nsecret_key_env = \"VR_EDGE_SECRET\"", dir.join("state").to_str().unwrap()));
    text += &format!(
        "\n[[server.api_keys]]\nname=\"edge-coder\"\nkey_sha256=\"{}\"\npublic=true\nallowed_aliases=[\"coder\"]\n",
        sha("coder-pub-secret")
    );
    let r = rig_with(&text).await;
    let u = r.url.clone();
    let (s, t) = post(&r, &u, "/v1/chat/completions", Some("coder-pub-secret"), true, body("coder")).await;
    assert_eq!(s, 503, "{t}");
    assert!(t.contains("model_not_loaded"), "{t}");
    assert_eq!(post(&r, &u, "/v1/chat/completions", Some(INTERNAL), false, body("coder")).await.0, 200, "a LAN request starts it");
    assert_eq!(post(&r, &u, "/v1/chat/completions", Some("coder-pub-secret"), true, body("coder")).await.0, 200, "now it is Hot");
}
