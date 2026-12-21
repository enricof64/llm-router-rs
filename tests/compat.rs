mod common;
use common::*;

fn running_of(v: &serde_json::Value, m: &str) -> Option<serde_json::Value> {
    v["running"].as_array().unwrap().iter().find(|e| e["model"] == m).cloned()
}

async fn running(r: &Rig) -> serde_json::Value {
    r.http.get(format!("{}/running", r.compat_url)).send().await.unwrap().json().await.unwrap()
}

#[tokio::test]
async fn running_reflects_boot_and_swap() {
    let r = rig().await;
    assert!(running_of(&running(&r).await, "qwen").is_none());
    assert_eq!(r.chat("qwen", serde_json::json!({})).await.status(), 200);
    let v = running(&r).await;
    assert_eq!(running_of(&v, "qwen").unwrap()["state"], "ready");
    assert_eq!(running_of(&v, "embedder").unwrap()["state"], "ready");
    assert!(running_of(&v, "coder").is_none());
    assert!(running_of(&v, "stt-fallback").is_none(), "remote backends are not listed");
    let proxy = running_of(&v, "qwen").unwrap()["proxy"].as_str().unwrap().to_string();
    assert!(proxy.starts_with("http://127.0.0.1:") && !proxy.ends_with("/v1"), "{proxy}");
    assert_eq!(r.chat("coder", serde_json::json!({})).await.status(), 200);
    let v = running(&r).await;
    assert_eq!(running_of(&v, "coder").unwrap()["state"], "ready");
    assert!(running_of(&v, "qwen").is_none());
}

#[tokio::test]
async fn health_is_plain_ok_and_public_routes_are_served() {
    let r = rig().await;
    let h = r.http.get(format!("{}/health", r.compat_url)).send().await.unwrap();
    assert_eq!(h.status(), 200);
    assert_eq!(h.text().await.unwrap(), "OK");
    let m = r.http.get(format!("{}/v1/models", r.compat_url)).send().await.unwrap();
    assert_eq!(m.status(), 200);
}

#[tokio::test]
async fn unload_stops_backend_and_unknown_is_404() {
    let r = rig().await;
    r.chat("qwen", serde_json::json!({})).await;
    let u = r.http.post(format!("{}/api/models/unload/qwen", r.compat_url)).send().await.unwrap();
    assert_eq!(u.status(), 200);
    assert_eq!(u.json::<serde_json::Value>().await.unwrap()["status"], "ok");
    assert_eq!(r.count("stop:qwen"), 1);
    assert!(running_of(&running(&r).await, "qwen").is_none());
    let n = r.http.post(format!("{}/api/models/unload/nope", r.compat_url)).send().await.unwrap();
    assert_eq!(n.status(), 404);
}

#[tokio::test]
async fn unload_all_stops_exclusive_but_keeps_residents() {
    let r = rig().await;
    r.chat("qwen", serde_json::json!({})).await;
    assert_eq!(r.http.post(format!("{}/unload", r.compat_url)).send().await.unwrap().status(), 200);
    assert_eq!(r.count("stop:qwen"), 1);
    assert_eq!(r.count("stop:embedder"), 0);
    assert_eq!(r.count("stop:whisper"), 0);
}

#[tokio::test]
async fn upstream_passthrough_hits_engine_root() {
    let r = rig().await;
    r.chat("qwen", serde_json::json!({})).await;
    let s = r.http.get(format!("{}/upstream/qwen/slots?x=1", r.compat_url)).send().await.unwrap();
    assert_eq!(s.status(), 200);
    let v: serde_json::Value = s.json().await.unwrap();
    assert_eq!(v[0]["backend"], "qwen");
}

#[tokio::test]
async fn upstream_on_stopped_backend_is_503_and_never_starts_it() {
    let r = rig().await;
    let s = r.http.get(format!("{}/upstream/coder/slots", r.compat_url)).send().await.unwrap();
    assert_eq!(s.status(), 503);
    assert_eq!(r.count("start:coder"), 0);
    let n = r.http.get(format!("{}/upstream/nope/slots", r.compat_url)).send().await.unwrap();
    assert_eq!(n.status(), 404);
}

fn bearer_cfg() -> String {
    CFG.replacen(
        "listen=\"x\"",
        "listen=\"x\"\ncompat_auth=\"bearer\"\napi_keys=[{name=\"k\", key_sha256=\"2bb80d537b1da3e38bd30361aa855686bde0eacd7162fef6a25fe97bf527a25b\", allowed_aliases=[\"*\"]},{name=\"narrow\", key_sha256=\"5eda958e9ddee7721fb71e7a7618c64dbf20cc77b06ba4e4d2269d6c3e50655b\", allowed_aliases=[\"qwen\"]}]",
        1,
    )
}

#[tokio::test]
async fn bearer_mode_requires_a_key() {
    let r = rig_with(&bearer_cfg()).await;
    r.sched.start_model("qwen").await.unwrap();
    let url = format!("{}/running", r.compat_url);
    assert_eq!(r.http.get(&url).send().await.unwrap().status(), 401);
    assert_eq!(r.http.get(&url).bearer_auth("wrong").send().await.unwrap().status(), 401);
    assert_eq!(r.http.get(&url).bearer_auth("secret").send().await.unwrap().status(), 200);
    assert_eq!(r.http.get(&url).bearer_auth("narrow").send().await.unwrap().status(), 403);
    let up = format!("{}/upstream/qwen/slots", r.compat_url);
    assert_eq!(r.http.get(&up).send().await.unwrap().status(), 401);
    assert_eq!(r.http.get(&up).bearer_auth("secret").send().await.unwrap().status(), 200);
}

#[tokio::test]
async fn none_mode_needs_no_token_even_with_keys_configured() {
    let cfg = bearer_cfg().replace("compat_auth=\"bearer\"", "compat_auth=\"none\"");
    let r = rig_with(&cfg).await;
    assert_eq!(r.http.get(format!("{}/running", r.compat_url)).send().await.unwrap().status(), 200);
}
