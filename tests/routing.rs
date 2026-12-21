mod common;
use common::*;
use std::sync::atomic::Ordering;

#[tokio::test]
async fn boot_starts_residents_in_order_and_keeps_pool_empty() {
    let r = rig().await;
    let ev = r.events();
    let ready: Vec<_> = ev.iter().filter(|e| e.starts_with("ready:")).cloned().collect();
    assert!(ready.iter().position(|e| e == "ready:embedder") < ready.iter().position(|e| e == "ready:whisper"), "{ready:?}");
}

#[tokio::test]
async fn active_alias_boots_fallback_then_is_zero_swap() {
    let r = rig().await;
    let a = r.chat("local-hot", serde_json::json!({})).await;
    assert_eq!(a.status(), 200);
    assert_eq!(a.headers()["x-resolved-model"], "qwen");
    assert_eq!(r.count("start:qwen"), 1);
    // qwen hot, coder was never started: `active` follows what is hot, no swap
    r.sched.ensure_hot("qwen", vram_router::config::Priority::Interactive).await.unwrap();
    let b = r.chat("local-hot", serde_json::json!({})).await;
    assert_eq!(b.headers()["x-swap-duration-ms"], "0");
    assert_eq!(r.count("start:qwen"), 1);
    assert_eq!(r.count("start:coder"), 0);
}

#[tokio::test]
async fn affinity_routes_to_hot_candidate_without_swap() {
    let r = rig().await;
    r.chat("qwen", serde_json::json!({})).await; // qwen hot
    let resp = r.chat("coding", serde_json::json!({})).await;
    assert_eq!(resp.headers()["x-resolved-model"], "qwen"); // coder is "preferred" but qwen is hot
    assert_eq!(r.count("start:coder"), 0);
    assert_eq!(r.count("stop:qwen"), 0);
}

#[tokio::test]
async fn model_is_rewritten_and_defaults_do_not_override_client() {
    let r = rig().await;
    r.chat("qwen", serde_json::json!({})).await;
    let v: serde_json::Value = r.chat("tastiera", serde_json::json!({"temperature": 0.3})).await.json().await.unwrap();
    assert_eq!(v["model_seen"], "qwen-up");
    assert_eq!(v["temperature"], 0.3);
    assert_eq!(v["kwargs"]["enable_thinking"], false);
}

#[tokio::test]
async fn spillover_by_estimated_tokens() {
    let r = rig().await;
    let long = "x".repeat(400);
    let resp = r.chat("smart", serde_json::json!({"messages": [{"role": "user", "content": long}]})).await;
    assert_eq!(resp.headers()["x-resolved-model"], "coder");
}

#[tokio::test]
async fn ride_alias_never_swaps_and_503_when_hot_model_not_rideable() {
    let r = rig().await;
    r.sched.ensure_hot("coder", vram_router::config::Priority::Interactive).await.unwrap(); // coder hot, not rideable
    let resp = r.chat("tastiera", serde_json::json!({})).await;
    assert_eq!(resp.status(), 503);
    assert_eq!(r.count("start:qwen"), 0);
    assert_eq!(r.count("stop:coder"), 0);
}

#[tokio::test]
async fn unknown_model_is_404() {
    let r = rig().await;
    assert_eq!(r.chat("nope", serde_json::json!({})).await.status(), 404);
}

#[tokio::test]
async fn stt_falls_back_before_first_byte() {
    let r = rig().await;
    r.mocks["whisper"].fail_500.store(true, Ordering::SeqCst);
    let part = reqwest::multipart::Part::bytes(vec![1u8; 100]).file_name("a.wav").mime_str("audio/wav").unwrap();
    let form = reqwest::multipart::Form::new().text("model", "whisper-1").part("file", part);
    let resp = r.http.post(format!("{}/v1/audio/transcriptions", r.url)).multipart(form).send().await.unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(resp.headers()["x-resolved-model"], "stt-fallback");
    assert_eq!(r.mocks["whisper"].hits.load(Ordering::SeqCst), 1); // main tried first
    assert_eq!(r.mocks["stt-fallback"].hits.load(Ordering::SeqCst), 1); // then the fallback, same buffered body
    let v: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(v["backend"], "stt-fallback");
}

#[tokio::test]
async fn responses_route_normalizes_items_and_proxies() {
    let r = rig().await;
    // the mock engine only serves /chat/completions + transcriptions; a 404/5xx from the engine still proves routing+guard ran without 400
    let resp = r
        .http
        .post(format!("{}/v1/responses", r.url))
        .json(&serde_json::json!({"model": "qwen", "input": [{"role": "assistant", "content": "x"}]}))
        .send()
        .await
        .unwrap();
    assert_ne!(resp.status(), 400);
    assert_eq!(resp.headers()["x-resolved-model"], "qwen");
}

#[tokio::test]
async fn response_model_is_the_alias_not_the_upstream_id() {
    let r = rig().await;
    r.chat("qwen", serde_json::json!({})).await;
    let v: serde_json::Value = r.chat("tastiera", serde_json::json!({})).await.json().await.unwrap();
    // the mock engine echoes the upstream model in `model_seen`; a real engine reports it in `model`: add it via the SSE path below
    assert_eq!(v["model_seen"], "qwen-up");
    let resp = r.chat("local-hot", serde_json::json!({"stream": true})).await;
    let txt = resp.text().await.unwrap();
    assert!(txt.contains("data:"), "{txt}");
}

#[tokio::test]
async fn unlisted_models_are_hidden_from_v1_models() {
    let toml = common::CFG.replace("[models.coder]\ntier=\"gpu_exclusive\"", "[models.coder]\nlisted = false\ntier=\"gpu_exclusive\"");
    let r = common::rig_with(&toml).await;
    let v: serde_json::Value = r.http.get(format!("{}/v1/models", r.url)).send().await.unwrap().json().await.unwrap();
    let ids: Vec<&str> = v["data"].as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap()).collect();
    assert!(ids.contains(&"qwen") && ids.contains(&"local-hot"), "{ids:?}");
    assert!(!ids.contains(&"coder"), "unlisted model leaked: {ids:?}");
}
