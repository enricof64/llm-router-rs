//! "Follow whatever is loaded" ride aliases: vision-aware ride (an image request leaves the ride lane, with a bounded swap wait),
//! TTL neutrality of ride traffic, response identification headers and the slot-full 503.
mod common;
use common::*;
use futures_util::StreamExt;
use serde_json::json;
use std::time::{Duration, Instant};
use vram_router::scheduler::BackendState;

/// `guest`: a big model a long session loaded (rideable, no vision). `driver`: the normal model (vision, profile).
const CFG: &str = r#"
[server]
listen="x"
admin_listen="y"
max_retryable_body_bytes = 1048576
keepalive_interval_ms = 50
[hardware]
backend="mock"
safety_margin_mib = 100
[[hardware.gpus]]
id="gpu0"
uuid="GPU-0"
[scheduler]
drain_timeout_s = 5
background_max_wait_s = 1
vram_wait_s = 1
restart_backoff_ms = 30
housekeeping_ms = 20

[models.guest]
tier="gpu_exclusive"
driver="process"
command="x"
port=3
upstream_model="guest-up"
max_concurrency = 2
rideable = true
ttl_idle_s = 1
profiles = { nothink = { cache_prompt = false } }
min_free_mib = { gpu0 = 5000 }
[models.driver]
tier="gpu_exclusive"
driver="process"
command="x"
port=4
upstream_model="driver-up"
capabilities = ["vision"]
rideable = true
profiles = { nothink = {} }
min_free_mib = { gpu0 = 5000 }

[aliases.auto]
strategy="active"
mode="ride"
fallback="driver"
defaults_profile="nothink"
swap_wait_ms = 300
# its queue_timeout_ms also sets how long a ride request waits for a free slot
[aliases.spare]
strategy="spillover"
primary="driver"
overflow_target="guest"
queue_timeout_ms = 200
"#;

fn image_body() -> serde_json::Value {
    json!({"messages": [{"role": "user", "content": [
        {"type": "text", "text": "what is this"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    ]}]})
}

fn hdr(r: &reqwest::Response, k: &str) -> String {
    r.headers().get(k).map(|v| v.to_str().unwrap().to_string()).unwrap_or_default()
}

async fn guest_hot(toml: &str, chunks: usize, delay: u64) -> Rig {
    let r = rig_full(toml, chunks, delay).await;
    r.sched.ensure_hot("guest", vram_router::scheduler::Priority::Interactive).await.unwrap();
    r
}

type Held = std::pin::Pin<Box<dyn futures_util::Stream<Item = reqwest::Result<bytes::Bytes>> + Send>>;

/// A streaming request straight on `model`, first data chunk read: its slot stays taken for about chunks * delay.
async fn hold(r: &Rig, model: &str) -> Held {
    let resp = r.chat(model, json!({"stream": true})).await;
    assert_eq!(resp.status(), 200);
    let mut s: Held = Box::pin(resp.bytes_stream());
    let first = s.next().await.unwrap().unwrap();
    assert!(String::from_utf8_lossy(&first).contains("data:"));
    s
}

#[tokio::test]
async fn text_request_rides_the_guest_and_is_identified() {
    let r = guest_hot(CFG, 3, 20).await;
    let resp = r.chat("auto", json!({})).await;
    assert_eq!(resp.status(), 200);
    assert_eq!(hdr(&resp, "x-resolved-model"), "guest");
    assert_eq!(hdr(&resp, "x-router-model"), "guest");
    assert_eq!(r.sched.backend("driver").unwrap().state(), BackendState::Stopped, "a text request must not swap");
}

#[tokio::test]
async fn streaming_ride_responses_carry_both_headers() {
    let r = guest_hot(CFG, 3, 20).await;
    // fast path: guest is Hot with a free slot
    let resp = r.chat("auto", json!({"stream": true})).await;
    assert_eq!((hdr(&resp, "x-resolved-model"), hdr(&resp, "x-router-model")), ("guest".into(), "guest".into()));
    let _ = resp.bytes().await;
    // keep-alive path: no free slot on the guest for a moment -> the queued stream answers at once with the same headers
    let _held = (hold(&r, "guest").await, hold(&r, "guest").await);
    let resp = r.chat("auto", json!({"stream": true})).await;
    assert_eq!((hdr(&resp, "x-resolved-model"), hdr(&resp, "x-router-model")), ("guest".into(), "guest".into()));
}

#[tokio::test]
async fn image_request_leaves_the_ride_lane_and_swaps_to_the_driver_when_the_guest_is_idle() {
    let r = guest_hot(CFG, 3, 20).await;
    let resp = r.chat("auto", image_body()).await;
    assert_eq!(resp.status(), 200, "{:?}", resp.text().await);
    assert_eq!(hdr(&resp, "x-resolved-model"), "driver");
    assert_eq!(hdr(&resp, "x-router-model"), "driver");
    assert_ne!(r.sched.backend("guest").unwrap().state(), BackendState::Hot);
}

#[tokio::test]
async fn image_request_is_refused_with_retry_after_when_the_guest_stays_busy() {
    let r = guest_hot(CFG, 40, 50).await; // ~2 s of stream: longer than swap_wait_ms = 300
    let _held = hold(&r, "guest").await;
    let t0 = Instant::now();
    let resp = r.chat("auto", image_body()).await;
    assert_eq!(resp.status(), 503);
    assert!(resp.headers().get("retry-after").is_some(), "503 without Retry-After");
    let body = resp.text().await.unwrap();
    assert!(body.contains("backend_busy") && body.contains("guest") && body.contains("busy"), "{body}");
    assert!(t0.elapsed() < Duration::from_millis(1500), "waited for drain_timeout_s, not swap_wait_ms: {:?}", t0.elapsed());
    // the guest was not evicted: still Hot, serving, and riders still ride it
    let g = r.sched.backend("guest").unwrap();
    assert_eq!(g.state(), BackendState::Hot);
    assert_eq!(g.in_flight(), 1);
    assert_eq!(hdr(&r.chat("auto", json!({})).await, "x-resolved-model"), "guest");
}

#[tokio::test]
async fn image_request_waits_for_a_short_job_within_the_bound() {
    let r = guest_hot(CFG, 3, 30).await; // ~100 ms of stream < swap_wait_ms
    let _held = hold(&r, "guest").await;
    let resp = r.chat("auto", image_body()).await;
    assert_eq!(resp.status(), 200, "{:?}", resp.text().await);
    assert_eq!(hdr(&resp, "x-resolved-model"), "driver");
}

#[tokio::test]
async fn image_request_rides_a_guest_that_can_see() {
    let toml = CFG.replace("rideable = true\nttl_idle_s = 1", "rideable = true\ncapabilities = [\"vision\"]\nttl_idle_s = 1");
    let r = guest_hot(&toml, 3, 20).await;
    let resp = r.chat("auto", image_body()).await;
    assert_eq!(hdr(&resp, "x-resolved-model"), "guest");
}

#[tokio::test]
async fn full_guest_gives_a_clear_503_with_retry_after() {
    let toml = CFG.replace("max_concurrency = 2", "max_concurrency = 1");
    let r = guest_hot(&toml, 40, 50).await;
    let _held = hold(&r, "guest").await;
    let t0 = Instant::now();
    let resp = r.chat("auto", json!({})).await;
    assert_eq!(resp.status(), 503);
    assert_eq!(hdr(&resp, "retry-after"), "5");
    let body = resp.text().await.unwrap();
    assert!(body.contains("slots_full") && body.contains("guest") && body.contains("no free slot"), "{body}");
    assert!(t0.elapsed() < Duration::from_millis(1500), "{:?}", t0.elapsed());
}

#[tokio::test]
async fn ride_traffic_does_not_keep_the_guest_alive_but_direct_requests_do() {
    let r = guest_hot(CFG, 3, 5).await;
    r.sched.start_housekeeping();
    // ride requests for ~1.6 s (ttl_idle_s = 1): the guest is parked anyway, a ride request never restarts the clock
    let t0 = Instant::now();
    let mut parked_at = None;
    while t0.elapsed() < Duration::from_millis(3500) {
        if r.sched.backend("guest").unwrap().state() != BackendState::Hot {
            parked_at = Some(t0.elapsed());
            break;
        }
        assert_eq!(r.chat("auto", json!({})).await.status(), 200);
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let parked_at = parked_at.expect("guest kept alive by ride traffic");
    assert!(parked_at >= Duration::from_millis(900), "parked before the TTL: {parked_at:?}");

    // direct request: wakes it and restarts the clock; ride requests after it do not extend it
    assert_eq!(r.chat("guest", json!({})).await.status(), 200);
    assert_eq!(r.sched.backend("guest").unwrap().state(), BackendState::Hot);
    tokio::time::sleep(Duration::from_millis(600)).await;
    assert_eq!(r.sched.backend("guest").unwrap().state(), BackendState::Hot, "TTL did not restart on a direct request");
    assert_eq!(r.chat("guest", json!({})).await.status(), 200); // restart again at ~600 ms
    tokio::time::sleep(Duration::from_millis(600)).await;
    assert_eq!(r.sched.backend("guest").unwrap().state(), BackendState::Hot);
    r.sched.shutdown().await;
}

#[tokio::test]
async fn ride_refreshes_ttl_switch_keeps_the_guest_alive() {
    let toml = CFG.replace("ttl_idle_s = 1", "ttl_idle_s = 1\nride_refreshes_ttl = true");
    let r = guest_hot(&toml, 3, 5).await;
    r.sched.start_housekeeping();
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_millis(2500) {
        assert_eq!(r.chat("auto", json!({})).await.status(), 200);
        assert_eq!(r.sched.backend("guest").unwrap().state(), BackendState::Hot);
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    r.sched.shutdown().await;
}

#[tokio::test]
async fn in_flight_ride_request_is_never_parked_even_past_the_ttl() {
    let r = guest_hot(CFG, 40, 50).await; // ~2 s stream through the ride alias
    r.sched.start_housekeeping();
    let resp = r.chat("auto", json!({"stream": true})).await;
    let mut s = resp.bytes_stream();
    let _ = s.next().await;
    tokio::time::sleep(Duration::from_millis(1300)).await; // past ttl_idle_s = 1 while in flight
    assert_eq!(r.sched.backend("guest").unwrap().state(), BackendState::Hot);
    drop(s);
    r.sched.shutdown().await;
}
