mod common;
use common::*;
use futures_util::StreamExt;
use std::sync::atomic::Ordering;
use std::time::Duration;

async fn warm(r: &Rig, m: &str) {
    assert_eq!(r.chat(m, serde_json::json!({})).await.status(), 200);
}

async fn read_all(resp: reqwest::Response) -> String {
    let mut s = resp.bytes_stream();
    let mut out = String::new();
    while let Some(c) = s.next().await {
        match c {
            Ok(b) => out.push_str(&String::from_utf8_lossy(&b)),
            Err(_) => break,
        }
    }
    out
}

/// Status of the newest traffic entry answered by `backend` (waits until the request trace has been recorded).
async fn recorded_status(r: &Rig, backend: &str) -> u16 {
    let t0 = std::time::Instant::now();
    loop {
        // `warm` leaves an earlier 200 entry; the streamed request is the newest one.
        if let Some(e) = r.sched.metrics.traffic(1).into_iter().find(|e| e.backend == backend && e.bytes > 0) {
            return e.status;
        }
        assert!(t0.elapsed() < Duration::from_secs(5), "trace never recorded");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[tokio::test]
async fn control_char_model_name_does_not_panic_and_non_ascii_works() {
    let extra = "[models.\"m\\u0001x\"]\ntier=\"always_on_cpu\"\ndriver=\"process\"\ncommand=\"x\"\nport=21\nupstream_model=\"cc\"\nautostart=true\n\
[models.\"modèle\"]\ntier=\"always_on_cpu\"\ndriver=\"process\"\ncommand=\"x\"\nport=22\nupstream_model=\"nn\"\nautostart=true\n";
    let r = rig_with(&format!("{CFG}\n{extra}")).await;
    for (m, stream) in [("m\u{1}x", false), ("m\u{1}x", true), ("modèle", false), ("modèle", true)] {
        let resp = r.chat(m, serde_json::json!({"stream": stream})).await;
        assert_eq!(resp.status(), 200, "{m:?} stream={stream}");
        let _ = read_all(resp).await;
    }
}

#[tokio::test]
async fn keepalive_precedes_first_chunk_during_slow_swap() {
    let r = rig_delays(&sse_cfg(50, 5), 3, 20, &[("coder", 600)]).await;
    let resp = r.chat("coder", serde_json::json!({"stream": true})).await;
    assert_eq!(resp.status(), 200);
    assert_eq!(resp.headers()["content-type"], "text/event-stream");
    assert_eq!(resp.headers()["x-resolved-model"], "coder");
    let body = read_all(resp).await;
    let ka = body.matches(": keepalive\n\n").count();
    assert!(ka >= 3, "expected several keepalives, got {ka}: {body}");
    assert!(body.find(": keepalive").unwrap() < body.find("data:").unwrap());
    assert!(body.contains("\"backend\":\"coder\""));
    assert!(body.trim_end().ends_with("data: [DONE]"));
    assert_eq!(r.count("ready:coder"), 1);
}

#[tokio::test]
async fn start_failure_after_keepalive_becomes_error_event() {
    let r = rig_delays(&sse_cfg(30, 5), 3, 20, &[("coder", 100)]).await;
    r.drivers["coder"].set_fail_start(true);
    let resp = r.chat("coder", serde_json::json!({"stream": true})).await;
    assert_eq!(resp.status(), 200);
    let body = read_all(resp).await;
    assert!(body.contains("\"type\":\"backend_unavailable\""), "{body}");
    assert!(body.trim_end().ends_with("data: [DONE]"), "{body}");
    assert!(!body.contains("\"backend\":\"coder\""));
}

#[tokio::test]
async fn non_stream_failure_is_still_http_503() {
    let r = rig_delays(&sse_cfg(30, 5), 3, 20, &[]).await;
    r.drivers["coder"].set_fail_start(true);
    let resp = r.chat("coder", serde_json::json!({})).await;
    assert_eq!(resp.status(), 503);
}

#[tokio::test]
async fn stalled_stream_is_closed_by_idle_timeout() {
    let r = rig_full(&sse_cfg(50, 1), 6, 20).await;
    warm(&r, "qwen").await;
    r.mocks["qwen"].stall_after.store(1, Ordering::SeqCst);
    let resp = r.chat("qwen", serde_json::json!({"stream": true})).await;
    assert_eq!(resp.status(), 200);
    let body = tokio::time::timeout(Duration::from_secs(8), read_all(resp)).await.expect("stream must be closed by the router");
    assert!(body.contains("\"i\":0"), "{body}");
    assert!(body.contains("stream_idle_timeout"), "{body}");
    assert!(!body.contains("[DONE]"));
    assert_eq!(recorded_status(&r, "qwen").await, 504, "a stream cut by the idle timeout is not a 200 in the metrics");
    // the slot is released
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(r.sched.backend("qwen").unwrap().in_flight(), 0);
}

#[tokio::test]
async fn long_stream_survives_because_timeout_is_per_phase() {
    // 5 chunks x 400 ms = 2 s in total, with a 1 s idle timeout.
    let r = rig_full(&sse_cfg(50, 1), 5, 400).await;
    warm(&r, "qwen").await;
    let resp = r.chat("qwen", serde_json::json!({"stream": true})).await;
    let body = read_all(resp).await;
    assert!(body.trim_end().ends_with("data: [DONE]"), "{body}");
    assert!(!body.contains("error"));
}

#[tokio::test]
async fn mid_stream_failure_emits_error_event_without_splicing() {
    let r = rig_full(&sse_cfg(50, 5), 6, 20).await;
    warm(&r, "qwen").await;
    r.mocks["qwen"].abort_after.store(2, Ordering::SeqCst);
    let resp = r.chat("local-hot", serde_json::json!({"stream": true})).await;
    let body = read_all(resp).await;
    assert!(body.contains("\"i\":0"), "{body}");
    assert!(body.contains("\"type\":\"upstream_error\""), "{body}");
    assert!(!body.contains("[DONE]"));
    assert_eq!(recorded_status(&r, "qwen").await, 502, "a stream that broke mid-way is not a 200 in the metrics");
    assert_eq!(r.sched.backend("qwen").unwrap().in_flight(), 0, "in-flight released");
}

#[tokio::test]
async fn fast_path_has_no_keepalive_and_keeps_swap_header() {
    let r = rig_full(&sse_cfg(10, 5), 4, 60).await;
    warm(&r, "qwen").await;
    let resp = r.chat("qwen", serde_json::json!({"stream": true})).await;
    assert_eq!(resp.status(), 200);
    assert!(resp.headers().contains_key("x-swap-duration-ms"));
    assert_eq!(resp.headers()["x-resolved-model"], "qwen");
    let body = read_all(resp).await;
    assert!(!body.contains("keepalive"), "{body}");
    assert!(body.trim_end().ends_with("data: [DONE]"));
}

#[tokio::test]
async fn client_disconnect_releases_in_flight_so_a_swap_can_proceed() {
    let r = rig_full(&sse_cfg(50, 30), 200, 50).await;
    warm(&r, "qwen").await;
    let resp = r.chat("qwen", serde_json::json!({"stream": true})).await;
    let mut s = resp.bytes_stream();
    s.next().await.unwrap().unwrap();
    assert_eq!(r.sched.backend("qwen").unwrap().in_flight(), 1);
    drop(s);
    let t0 = std::time::Instant::now();
    while r.sched.backend("qwen").unwrap().in_flight() != 0 {
        assert!(t0.elapsed() < Duration::from_secs(3), "in-flight guard not released after disconnect");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let swap = tokio::time::timeout(Duration::from_secs(4), r.chat("coder", serde_json::json!({}))).await.expect("swap blocked");
    assert_eq!(swap.status(), 200);
    assert_eq!(r.count("stop:qwen"), 1);
}

#[tokio::test]
async fn client_disconnect_during_keepalive_phase_cancels_the_request() {
    let r = rig_delays(&sse_cfg(30, 5), 3, 20, &[("coder", 400)]).await;
    let resp = r.chat("coder", serde_json::json!({"stream": true})).await;
    let mut s = resp.bytes_stream();
    let first = s.next().await.unwrap().unwrap();
    assert!(String::from_utf8_lossy(&first).starts_with(": keepalive"));
    drop(s);
    tokio::time::sleep(Duration::from_millis(900)).await;
    assert_eq!(r.sched.backend("coder").unwrap().in_flight(), 0);
}
