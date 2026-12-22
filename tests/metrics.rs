mod common;
use common::*;
use serde_json::Value;
use std::sync::atomic::Ordering;
use std::time::Duration;

async fn scrape(rig: &Rig, base: &str) -> String {
    rig.http.get(format!("{base}/metrics")).send().await.unwrap().text().await.unwrap()
}

/// Poll the scrape until `needle` shows up (request traces are recorded when the response body is dropped server side).
async fn scrape_until(rig: &Rig, base: &str, needle: &str) -> String {
    for _ in 0..200 {
        let t = scrape(rig, base).await;
        if t.contains(needle) {
            return t;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    panic!("never saw `{needle}` in:\n{}", scrape(rig, base).await);
}

#[tokio::test]
async fn scrape_has_series_after_swap_fallback_stream_and_crash() {
    let rig = rig().await;
    let admin = serve_admin(&rig, None).await;

    // swap: coder then qwen (both gpu_exclusive)
    assert_eq!(rig.chat("coder", serde_json::json!({})).await.status(), 200);
    assert_eq!(rig.chat("qwen", serde_json::json!({})).await.status(), 200);
    // fallback before the first byte: whisper answers 500, the remote fallback takes over
    rig.mocks["whisper"].fail_500.store(true, Ordering::SeqCst);
    let r = rig.chat("whisper-1", serde_json::json!({})).await;
    assert_eq!(r.headers()["x-resolved-model"], "stt-fallback");
    r.bytes().await.unwrap();
    rig.mocks["whisper"].fail_500.store(false, Ordering::SeqCst);
    // stream
    let r = rig.chat("qwen", serde_json::json!({"stream": true})).await;
    assert!(r.text().await.unwrap().contains("[DONE]"));
    // crash + automatic restart of a resident
    rig.drivers["whisper"].crash();

    let t = scrape_until(&rig, &admin, "vram_router_backend_restarts_total{backend=\"whisper\"} 1").await;
    let t = scrape_until(&rig, &admin, "vram_router_stream_bytes_total{").await.lines().chain(t.lines()).collect::<Vec<_>>().join("\n");
    for needle in [
        "vram_router_requests_total{alias=\"qwen\",backend=\"qwen\",status=\"200\",priority=\"interactive\"}",
        "vram_router_swaps_total{from=\"none\",to=\"coder\"} 1",
        "vram_router_swaps_total{from=\"coder\",to=\"qwen\"} 1",
        "vram_router_swap_duration_seconds_count{from=\"coder\",to=\"qwen\"} 1",
        "vram_router_fallbacks_total{from=\"whisper\",to=\"stt-fallback\"} 1",
        "vram_router_stream_ttfb_seconds_count{alias=\"qwen\",backend=\"qwen\"} 1",
        "vram_router_stream_max_chunk_gap_seconds_bucket{alias=\"qwen\",backend=\"qwen\",le=\"+Inf\"} 1",
        "vram_router_backend_crashes_total{backend=\"whisper\"} 1",
        "vram_router_admission_total{outcome=\"admitted\"}",
        "vram_router_backend_state{backend=\"qwen\",state=\"hot\"} 1",
        "vram_router_backend_state{backend=\"qwen\",state=\"stopped\"} 0",
        "vram_router_in_flight{backend=\"qwen\"}",
        "vram_router_queue_depth{lane=\"interactive\"}",
        "vram_router_gpu_memory_free_bytes{gpu=\"gpu0\"}",
        "vram_router_host_ram_budget_bytes",
        "vram_router_keepalive_frames_total",
    ] {
        assert!(t.contains(needle), "missing `{needle}` in:\n{t}");
    }
    // the stream counted real bytes
    let bytes_line = t.lines().find(|l| l.starts_with("vram_router_stream_bytes_total{alias=\"qwen\"")).unwrap();
    assert!(bytes_line.rsplit(' ').next().unwrap().parse::<u64>().unwrap() > 0);
}

#[tokio::test]
async fn swap_failure_is_counted_by_reason() {
    let rig = rig().await;
    let admin = serve_admin(&rig, None).await;
    rig.drivers["coder"].set_fail_start(true);
    assert!(!rig.chat("coding", serde_json::json!({})).await.status().is_success());
    let t = scrape(&rig, &admin).await;
    assert!(t.contains("vram_router_swap_failures_total{reason=\"start_failed\"} 1"), "{t}");
}

#[tokio::test]
async fn request_id_is_accepted_generated_and_echoed() {
    let rig = rig().await;
    let body = serde_json::json!({"model": "qwen", "messages": []});
    let send = |id: Option<&'static str>| {
        let mut rb = rig.http.post(format!("{}/v1/chat/completions", rig.url)).json(&body);
        if let Some(i) = id {
            rb = rb.header("x-request-id", i);
        }
        rb.send()
    };
    let r = send(Some("client-id_1.2")).await.unwrap();
    assert_eq!(r.headers()["x-request-id"], "client-id_1.2");
    let r = send(None).await.unwrap();
    assert!(r.headers()["x-request-id"].to_str().unwrap().starts_with("req-"));
    // not a sane token: replaced
    let r = send(Some("bad id with spaces")).await.unwrap();
    assert!(r.headers()["x-request-id"].to_str().unwrap().starts_with("req-"));
    // also echoed on errors and streams
    let r = rig.http.get(format!("{}/nope", rig.url)).header("x-request-id", "e1").send().await.unwrap();
    assert_eq!(r.headers()["x-request-id"], "e1");
    let r = rig.chat("qwen", serde_json::json!({"stream": true})).await;
    assert!(r.headers().contains_key("x-request-id"));
}

#[tokio::test]
async fn traffic_buffer_is_bounded_ordered_and_content_free() {
    let toml = CFG.replace("max_retryable_body_bytes = 1048576", "max_retryable_body_bytes = 1048576\ntraffic_buffer = 3");
    let rig = rig_with(&toml).await;
    let admin = serve_admin(&rig, None).await;
    for i in 1..=5 {
        let r = rig
            .http
            .post(format!("{}/v1/chat/completions", rig.url))
            .header("x-request-id", format!("r{i}"))
            .json(&serde_json::json!({"model": "qwen", "messages": [{"role": "user", "content": "SECRET-PROMPT"}]}))
            .send()
            .await
            .unwrap();
        r.bytes().await.unwrap();
        // wait for this request's summary before sending the next, so the order is deterministic
        for _ in 0..200 {
            let v: Value = rig.http.get(format!("{admin}/admin/api/traffic?limit=1")).send().await.unwrap().json().await.unwrap();
            if v["requests"][0]["id"] == format!("r{i}") {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }
    let raw = rig.http.get(format!("{admin}/admin/api/traffic?limit=50")).send().await.unwrap().text().await.unwrap();
    assert!(!raw.contains("SECRET-PROMPT"));
    let v: Value = serde_json::from_str(&raw).unwrap();
    let ids: Vec<&str> = v["requests"].as_array().unwrap().iter().map(|e| e["id"].as_str().unwrap()).collect();
    assert_eq!(ids, ["r5", "r4", "r3"]);
    let e = &v["requests"][0];
    assert_eq!(e["alias"], "qwen");
    assert_eq!(e["backend"], "qwen");
    assert_eq!(e["status"], 200);
    assert_eq!(e["priority"], "interactive");
    assert!(e["bytes"].as_u64().unwrap() > 0 && e["fallback_used"] == false);
    let v: Value = rig.http.get(format!("{admin}/admin/api/traffic?limit=2")).send().await.unwrap().json().await.unwrap();
    assert_eq!(v["requests"].as_array().unwrap().len(), 2);
}

#[tokio::test]
async fn client_disconnect_is_a_cancellation_and_unknown_models_are_bounded() {
    let rig = rig_full(CFG, 50, 100).await;
    let admin = serve_admin(&rig, None).await;
    rig.chat("qwen", serde_json::json!({})).await.bytes().await.unwrap(); // hot: the stream takes the fast path
    let mut r = rig.chat("qwen", serde_json::json!({"stream": true})).await;
    assert!(r.chunk().await.unwrap().is_some());
    drop(r);
    for i in 0..5 {
        rig.chat(&format!("made-up-{i}"), serde_json::json!({})).await;
    }
    let t = scrape_until(&rig, &admin, "vram_router_cancellations_total{alias=\"qwen\",backend=\"qwen\"} 1").await;
    assert!(t.contains("status=\"499\""));
    assert!(!t.contains("made-up-"), "unknown model names must not become labels:\n{t}");
}

#[tokio::test]
async fn metrics_not_on_public_listener_by_default() {
    let rig = rig().await;
    assert_eq!(rig.http.get(format!("{}/metrics", rig.url)).send().await.unwrap().status(), 404);
    let admin = serve_admin(&rig, None).await;
    let r = rig.http.get(format!("{admin}/metrics")).send().await.unwrap();
    assert_eq!(r.status(), 200);
    assert!(r.headers()["content-type"].to_str().unwrap().starts_with("text/plain"));

    let toml = CFG.replace("max_retryable_body_bytes = 1048576", "max_retryable_body_bytes = 1048576\nmetrics_public = true");
    let rig = rig_with(&toml).await;
    assert_eq!(rig.http.get(format!("{}/metrics", rig.url)).send().await.unwrap().status(), 200);
}

#[tokio::test]
async fn admin_token_protects_metrics_and_traffic() {
    let rig = rig().await;
    let admin = serve_admin(&rig, Some("s3cret")).await;
    for p in ["/metrics", "/admin/api/traffic"] {
        assert_eq!(rig.http.get(format!("{admin}{p}")).send().await.unwrap().status(), 401);
        assert_eq!(rig.http.get(format!("{admin}{p}")).bearer_auth("s3cret").send().await.unwrap().status(), 200);
    }
}

#[tokio::test]
async fn thousand_concurrent_requests_do_not_panic_and_are_all_counted() {
    // 0 = no limit on ordinary requests (an explicit non-zero max_concurrency now queues them for a slot)
    let rig = rig_with(&CFG.replace("max_concurrency = 2", "max_concurrency = 0")).await;
    let admin = serve_admin(&rig, None).await;
    assert_eq!(rig.chat("qwen", serde_json::json!({})).await.status(), 200); // warm
    let mut tasks = Vec::new();
    for i in 0..1000 {
        let (http, url) = (rig.http.clone(), rig.url.clone());
        tasks.push(tokio::spawn(async move {
            let body = serde_json::json!({"model": "qwen", "messages": [], "stream": i % 4 == 0});
            let r = http.post(format!("{url}/v1/chat/completions")).json(&body).send().await.unwrap();
            let ok = r.status() == 200;
            r.bytes().await.unwrap();
            ok
        }));
    }
    let mut ok = 0;
    for t in tasks {
        ok += usize::from(t.await.unwrap());
    }
    assert_eq!(ok, 1000);
    let t = scrape_until(&rig, &admin, "status=\"200\",priority=\"interactive\"} 1001").await;
    assert!(t.contains("vram_router_queue_depth{lane=\"interactive\"} 0"));
}
