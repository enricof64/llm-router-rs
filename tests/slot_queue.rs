//! Ordinary requests queue for a slot of a model held by `max_concurrency` (up to the model's `queue_timeout_s`, default the
//! request timeout) instead of failing after the short `ride` wait; `ride` keeps its own short wait.
mod common;
use common::*;
use futures_util::StreamExt;
use std::time::{Duration, Instant};

/// qwen: ONE slot; the only spillover alias has a 100 ms `queue_timeout_ms` (so the ride wait is 100 ms, not the 5 s default).
fn cfg() -> String {
    sse_cfg(50, 10)
        .replace("max_concurrency = 2", "max_concurrency = 1")
        .replace("overflow_context_tokens=50", "overflow_context_tokens=50\nqueue_timeout_ms = 100")
}

/// Streaming request in flight on qwen (first data chunk read): the single slot is taken for ~chunks * delay.
type Held = std::pin::Pin<Box<dyn futures_util::Stream<Item = reqwest::Result<bytes::Bytes>> + Send>>;

async fn hold_slot(r: &Rig) -> Held {
    assert_eq!(r.chat("qwen", serde_json::json!({})).await.status(), 200); // hot (no keep-alive prefix below)
    let resp = r.chat("qwen", serde_json::json!({"stream": true})).await;
    assert_eq!(resp.status(), 200);
    let mut s: Held = Box::pin(resp.bytes_stream());
    let first = s.next().await.unwrap().unwrap();
    assert!(String::from_utf8_lossy(&first).contains("data:"));
    s
}

#[tokio::test]
async fn second_ordinary_request_waits_for_the_slot_and_succeeds() {
    let r = rig_full(&cfg(), 6, 100).await;
    let mut held = hold_slot(&r).await;
    assert_eq!(r.sched.backend("qwen").unwrap().in_flight(), 1);
    let t0 = Instant::now();
    let second = r.chat("qwen", serde_json::json!({})).await;
    // it queued behind the first request (~500 ms left of it) instead of failing after the 100 ms ride wait
    assert_eq!(second.status(), 200, "{:?}", second.text().await);
    assert!(t0.elapsed() > Duration::from_millis(150), "did not wait: {:?}", t0.elapsed());
    while held.next().await.is_some() {}
}

#[tokio::test]
async fn queue_timeout_s_bounds_the_wait() {
    let toml = cfg().replace("max_concurrency = 1", "max_concurrency = 1\nqueue_timeout_s = 0");
    let r = rig_full(&toml, 6, 100).await;
    let mut held = hold_slot(&r).await;
    let second = r.chat("qwen", serde_json::json!({})).await;
    assert_eq!(second.status(), 503);
    assert!(second.text().await.unwrap().contains("slots_full"));
    while held.next().await.is_some() {}
}

#[tokio::test]
async fn streaming_request_queued_for_a_slot_gets_keepalives() {
    let r = rig_full(&cfg(), 6, 100).await;
    let mut held = hold_slot(&r).await;
    let resp = r.chat("qwen", serde_json::json!({"stream": true})).await;
    assert_eq!(resp.status(), 200);
    let mut s = resp.bytes_stream();
    let first = String::from_utf8_lossy(&s.next().await.unwrap().unwrap()).to_string();
    assert!(first.starts_with(": keepalive"), "first frame while queued: {first:?}");
    let mut all = first;
    while let Some(c) = s.next().await {
        all.push_str(&String::from_utf8_lossy(&c.unwrap()));
    }
    assert!(all.contains("\"backend\":\"qwen\"") && all.contains("data: [DONE]"), "queued stream did not succeed: {all}");
    while held.next().await.is_some() {}
}

#[tokio::test]
async fn ride_requests_keep_their_short_wait() {
    let r = rig_full(&cfg(), 12, 100).await;
    let _held = hold_slot(&r).await; // ~1.1 s of stream left
    let t0 = Instant::now();
    let ride = r.chat("tastiera", serde_json::json!({})).await; // mode = "ride"
    assert_eq!(ride.status(), 503);
    assert!(ride.text().await.unwrap().contains("slots_full"));
    assert!(t0.elapsed() < Duration::from_millis(900), "ride waited too long: {:?}", t0.elapsed());
}

/// Two streams arriving together on an idle, hot, one-slot model: exactly one claims the slot, the other is queued WITH
/// keep-alive frames (it used to wait inside dispatch with no response at all until the slot freed).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn two_simultaneous_streams_on_a_one_slot_model_never_hang_without_frames() {
    let r = rig_full(&cfg(), 6, 100).await;
    assert_eq!(r.chat("qwen", serde_json::json!({})).await.status(), 200); // hot and idle
    for _ in 0..5 {
        let t0 = Instant::now();
        let (a, b) = tokio::join!(r.chat("qwen", serde_json::json!({"stream": true})), r.chat("qwen", serde_json::json!({"stream": true})));
        // Both answered quickly (headers + first frame); the loser would otherwise only answer once the winner's ~600 ms stream ended.
        let (mut a, mut b) = (a.bytes_stream(), b.bytes_stream());
        let (fa, fb) = tokio::join!(a.next(), b.next());
        let (fa, fb) =
            (String::from_utf8_lossy(&fa.unwrap().unwrap()).to_string(), String::from_utf8_lossy(&fb.unwrap().unwrap()).to_string());
        assert!(t0.elapsed() < Duration::from_millis(400), "a stream hung without frames: {:?}", t0.elapsed());
        let ka = [&fa, &fb].iter().filter(|f| f.starts_with(": keepalive")).count();
        assert_eq!(ka, 1, "exactly the loser queues with a keep-alive: {fa:?} / {fb:?}");
        let (mut ra, mut rb) = (fa, fb);
        while let Some(c) = a.next().await {
            ra.push_str(&String::from_utf8_lossy(&c.unwrap()));
        }
        while let Some(c) = b.next().await {
            rb.push_str(&String::from_utf8_lossy(&c.unwrap()));
        }
        assert!(ra.contains("data: [DONE]") && rb.contains("data: [DONE]"), "both streams finish: {ra} / {rb}");
        assert_eq!(r.sched.backend("qwen").unwrap().in_flight(), 0);
    }
}
