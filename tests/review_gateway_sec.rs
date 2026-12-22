//! Gateway/compat security findings of the independent review (keyless compat reach, unload scope, `/upstream` path tricks,
//! pre-auth body handling, provider redirects, slow clients).
mod common;
use common::*;
use serde_json::json;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

/// sha256("secret") and sha256("narrow") as used by the other gateway tests.
const KEYS: &str =
    "api_keys=[{name=\"k\", key_sha256=\"2bb80d537b1da3e38bd30361aa855686bde0eacd7162fef6a25fe97bf527a25b\", allowed_aliases=[\"*\"]}]";

fn keyed(extra: &str) -> String {
    let cfg = CFG.replacen("listen=\"x\"", &format!("listen=\"x\"\ncompat_auth=\"none\"\n{KEYS}\n{extra}"), 1);
    cfg + "\n[aliases.to-remote]\nstrategy=\"pinned\"\ntarget=\"stt-fallback\"\n[aliases.nested]\nstrategy=\"pinned\"\ntarget=\"to-remote\"\n"
}

async fn chat(r: &Rig, base: &str, model: &str, key: Option<&str>) -> reqwest::Response {
    let mut rb =
        r.http.post(format!("{base}/v1/chat/completions")).json(&json!({"model": model, "messages": [{"role": "user", "content": "hi"}]}));
    if let Some(k) = key {
        rb = rb.bearer_auth(k);
    }
    rb.timeout(Duration::from_secs(8)).send().await.unwrap()
}

#[tokio::test]
async fn keyless_compat_reaches_local_models_and_aliases_only() {
    let r = rig_with(&keyed("")).await;
    for ok in ["qwen", "embedder", "local-hot", "coding"] {
        assert_eq!(chat(&r, &r.compat_url, ok, None).await.status(), 200, "{ok} must stay llama-swap compatible");
    }
    let rr = r
        .http
        .post(format!("{}/v1/rerank", r.compat_url))
        .json(&json!({"model": "embedder", "query": "q", "documents": ["a"]}))
        .send()
        .await
        .unwrap();
    assert_eq!(rr.status(), 200);
    // remote model, an alias to it, an alias to that alias, an alias with a remote fallback: all need a key
    for bad in ["stt-fallback", "to-remote", "nested", "whisper-1"] {
        assert_eq!(chat(&r, &r.compat_url, bad, None).await.status(), 401, "{bad} must not be reachable without a key");
        assert_eq!(chat(&r, &r.compat_url, bad, Some("secret")).await.status(), 200, "{bad} with a valid key");
    }
}

#[tokio::test]
async fn compat_unload_never_stops_residents_or_remote_models() {
    let r = rig().await;
    for m in ["embedder", "whisper", "embedder-cpu", "stt-fallback"] {
        let u = r.http.post(format!("{}/api/models/unload/{m}", r.compat_url)).send().await.unwrap();
        assert_eq!(u.status(), 403, "{m}");
    }
    assert_eq!(r.count("stop:embedder"), 0);
    assert_eq!(r.count("stop:whisper"), 0);
    assert_eq!(r.http.post(format!("{}/api/models/unload/nope", r.compat_url)).send().await.unwrap().status(), 404);
}

#[tokio::test]
async fn upstream_rejects_encoded_dots_percent_and_remote_models() {
    let r = rig().await;
    r.chat("qwen", json!({})).await;
    for p in ["slots/%252e%252e/x", "slots/..%2fx", "slots/a%5cb", "slots/%25"] {
        let s = r.http.get(format!("{}/upstream/qwen/{p}", r.compat_url)).send().await.unwrap();
        assert_eq!(s.status(), 403, "{p}");
    }
    assert_eq!(r.http.get(format!("{}/upstream/qwen/slots", r.compat_url)).send().await.unwrap().status(), 200);
    let s = r.http.get(format!("{}/upstream/stt-fallback/v1/models", r.compat_url)).send().await.unwrap();
    assert_eq!(s.status(), 403, "remote models are not proxied raw");
}

#[tokio::test]
async fn unauthenticated_bodies_are_refused_or_capped_before_parsing() {
    let r = rig_with(&keyed("max_unauth_body_bytes = 1000")).await;
    let pad = "x".repeat(5000);
    let body = json!({"model": "qwen", "messages": [{"role": "user", "content": pad}]});
    // main listener: no key while keys exist -> 401 without reading the body
    let s = r.http.post(format!("{}/v1/chat/completions", r.url)).json(&body).send().await.unwrap();
    assert_eq!(s.status(), 401);
    // compat listener, keyless trusted client: allowed, but capped
    let s = r.http.post(format!("{}/v1/chat/completions", r.compat_url)).json(&body).send().await.unwrap();
    assert_eq!(s.status(), 413);
    // a valid key keeps the large limit
    let s = r.http.post(format!("{}/v1/chat/completions", r.compat_url)).bearer_auth("secret").json(&body).send().await.unwrap();
    assert_eq!(s.status(), 200);
    // a small keyless request still works
    assert_eq!(chat(&r, &r.compat_url, "qwen", None).await.status(), 200);
}

#[tokio::test]
async fn unauthenticated_stalled_upload_is_refused_without_buffering() {
    let r = rig_with(&keyed("")).await;
    // chunked body that sends one chunk and then never finishes
    let s = futures_util::stream::once(async { Ok::<_, std::io::Error>(bytes::Bytes::from_static(b"--b\r\n")) })
        .chain(futures_util::stream::pending());
    use futures_util::StreamExt;
    let resp = r
        .http
        .post(format!("{}/v1/audio/transcriptions", r.url))
        .header("content-type", "multipart/form-data; boundary=b")
        .body(reqwest::Body::wrap_stream(s))
        .timeout(Duration::from_secs(5))
        .send()
        .await
        .expect("must answer 401 before the body ends");
    assert_eq!(resp.status(), 401);
}

#[tokio::test]
async fn provider_redirects_are_not_followed() {
    use axum::routing::post;
    let hits = Arc::new(AtomicUsize::new(0));
    let h2 = hits.clone();
    let target = axum::Router::new().route(
        "/v1/chat/completions",
        post(move || {
            h2.fetch_add(1, Ordering::SeqCst);
            async { axum::Json(json!({"landed": true})) }
        }),
    );
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let tgt = format!("http://{}", l.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(l, target).await.unwrap() });
    let loc = format!("{tgt}/v1/chat/completions");
    let redirector = axum::Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let loc = loc.clone();
            async move { (axum::http::StatusCode::TEMPORARY_REDIRECT, [("location", loc)]) }
        }),
    );
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}/v1", l.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(l, redirector).await.unwrap() });
    use sha2::Digest;
    let key_hash = hex::encode(sha2::Sha256::digest(b"secret"));
    let toml = format!(
        r#"
[server]
listen="x"
admin_listen="y"
api_keys=[{{name="k", key_sha256="{key_hash}", allowed_aliases=["*"]}}]
[hardware]
backend="mock"
[models.cloud]
tier="remote"
driver="remote_http"
base_url="{base}"
upstream_model="cloud-up"
"#
    );
    let cfg = Arc::new(vram_router::config::Config::parse(&toml).unwrap());
    let mut drivers: std::collections::HashMap<String, Arc<dyn vram_router::drivers::RuntimeDriver>> = Default::default();
    drivers.insert("cloud".into(), Arc::new(vram_router::drivers::remote::RemoteHttpDriver::new("cloud", &cfg.models["cloud"])));
    let hw = Arc::new(vram_router::hardware::MockMonitor::new(vec![], 1_000_000));
    let sched = vram_router::scheduler::Scheduler::new(cfg.clone(), hw, drivers, Arc::new(Default::default()));
    sched.boot().await;
    let st = vram_router::gateway::AppState::new(cfg, sched);
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    let app = vram_router::gateway::public_router(st);
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    let resp = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .unwrap()
        .post(format!("{url}/v1/chat/completions"))
        .bearer_auth("secret")
        .json(&json!({"model": "cloud", "messages": [{"role": "user", "content": "hi"}]}))
        .timeout(Duration::from_secs(8))
        .send()
        .await
        .unwrap();
    assert_ne!(resp.status(), 200, "the 307 must not be followed");
    assert_eq!(hits.load(Ordering::SeqCst), 0, "redirect target was contacted");
}
