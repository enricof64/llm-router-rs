//! Built-in watchdog: idle TTL parking and home-model auto-restore (ARCHITECTURE §12).
mod common;
use common::*;
use futures_util::StreamExt;
use std::sync::Arc;
use std::time::{Duration, Instant};
use vram_router::scheduler::BackendState;

const DEADLINE: Duration = Duration::from_secs(15);

fn cfg(home: bool, extra_models: &[(&str, &str)]) -> String {
    let mut c = CFG.replace("restart_backoff_ms = 30", "restart_backoff_ms = 30\nhousekeeping_ms = 20");
    if !home {
        c = c.replace("home_model = \"qwen\"\n", "");
    }
    for (anchor, add) in extra_models {
        c = c.replace(anchor, &format!("{anchor}\n{add}"));
    }
    c
}

async fn until(what: &str, mut f: impl FnMut() -> bool) {
    let t0 = Instant::now();
    while !f() {
        assert!(t0.elapsed() < DEADLINE, "timed out waiting for: {what}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

fn state(r: &Rig, m: &str) -> BackendState {
    r.sched.backend(m).unwrap().state()
}

fn pos(ev: &[String], s: &str) -> usize {
    ev.iter().position(|e| e == s).unwrap_or_else(|| panic!("{s} missing in {ev:?}"))
}

#[tokio::test]
async fn ttl_parks_an_idle_exclusive_model() {
    let r = rig_with(&cfg(false, &[("[models.coder]", "ttl_idle_s = 1")])).await;
    assert_eq!(r.chat("coder", serde_json::json!({})).await.status(), 200);
    let t0 = Instant::now();
    r.sched.start_housekeeping();
    until("coder parked", || state(&r, "coder") == BackendState::Stopped).await;
    assert!(t0.elapsed() >= Duration::from_millis(900), "parked before the TTL elapsed");
    assert_eq!(r.count("stop:coder"), 1);
    // residents are untouched by a plain TTL park
    assert_eq!(state(&r, "embedder"), BackendState::Hot);
    // a later request simply starts it again
    assert_eq!(r.chat("coder", serde_json::json!({})).await.status(), 200);
    assert_eq!(r.count("start:coder"), 2);
    r.sched.shutdown().await;
}

#[tokio::test]
async fn model_with_inflight_stream_is_not_parked() {
    // 25 chunks x 100 ms: the stream outlives the 1 s TTL by a wide margin
    let r = rig_full(&cfg(false, &[("[models.coder]", "ttl_idle_s = 1")]), 25, 100).await;
    r.sched.start_housekeeping();
    let resp = r.chat("coder", serde_json::json!({"stream": true})).await;
    assert_eq!(resp.status(), 200);
    let mut stream = resp.bytes_stream();
    let t0 = Instant::now();
    while let Some(c) = stream.next().await {
        c.unwrap();
        assert_eq!(r.count("stop:coder"), 0, "parked with a stream in flight");
    }
    assert!(t0.elapsed() > Duration::from_millis(1500), "stream was not long enough to cover the TTL");
    assert_eq!(state(&r, "coder"), BackendState::Hot);
    // once the stream is done the idle clock starts, and the model is parked
    until("coder parked after the stream", || state(&r, "coder") == BackendState::Stopped).await;
    r.sched.shutdown().await;
}

#[tokio::test]
async fn evict_all_idle_stops_then_restores_residents_then_home_in_order() {
    let r = rig_with(&cfg(true, &[("[models.big]", "ttl_idle_s = 1")])).await;
    assert_eq!(r.chat("qwen", serde_json::json!({})).await.status(), 200);
    assert_eq!(r.chat("big", serde_json::json!({})).await.status(), 200);
    assert_eq!(state(&r, "embedder"), BackendState::Stopped, "big evicts residents");
    let pre = r.events().len();
    r.sched.start_housekeeping();
    until("home model back", || state(&r, "qwen") == BackendState::Hot).await;
    let ev = r.events();
    let tail = &ev[pre..];
    assert!(pos(tail, "stop:big") < pos(tail, "ready:embedder"), "{tail:?}");
    assert!(pos(tail, "ready:embedder") < pos(tail, "ready:whisper"), "{tail:?}");
    assert!(pos(tail, "ready:whisper") < pos(tail, "start:qwen"), "{tail:?}");
    assert_eq!(state(&r, "embedder"), BackendState::Hot);
    assert_eq!(state(&r, "whisper"), BackendState::Hot);
    assert_eq!(state(&r, "big"), BackendState::Stopped);
    r.sched.shutdown().await;
}

#[tokio::test]
async fn no_home_restore_while_another_exclusive_model_is_hot() {
    let r = rig_with(&cfg(true, &[])).await;
    assert_eq!(r.chat("coder", serde_json::json!({})).await.status(), 200);
    r.sched.start_housekeeping();
    // ~25 housekeeping periods
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert_eq!(r.count("start:qwen"), 0, "home restored on top of a hot exclusive model");
    assert_eq!(r.sched.hot_exclusive(), vec!["coder".to_string()]);
    r.sched.shutdown().await;
}

#[tokio::test]
async fn pool_empty_at_startup_starts_the_home_model() {
    let r = rig_with(&cfg(true, &[])).await;
    r.sched.start_housekeeping();
    until("home model started", || state(&r, "qwen") == BackendState::Hot).await;
    assert_eq!(r.count("start:qwen"), 1);
    r.sched.shutdown().await;
}

#[tokio::test]
async fn interactive_request_during_home_restore_wins_and_home_stays_down() {
    let r = Arc::new(rig_with(&cfg(true, &[])).await);
    r.drivers["qwen"].set_start_delay(Duration::from_millis(600));
    r.sched.start_housekeeping();
    until("home restore in progress", || r.count("start:qwen") == 1).await;
    // interactive request for another exclusive model while the home model is still starting
    let resp = r.chat("coder", serde_json::json!({})).await;
    assert_eq!(resp.status(), 200);
    assert_eq!(resp.headers()["x-resolved-model"], "coder");
    assert_eq!(r.sched.hot_exclusive(), vec!["coder".to_string()]);
    // plenty of housekeeping periods: the home model must not come back while coder is Hot
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert_eq!(r.count("start:qwen"), 1, "home restarted while coder is Hot");
    assert_eq!(r.sched.hot_exclusive(), vec!["coder".to_string()]);
    r.sched.shutdown().await;
}

#[tokio::test]
async fn failed_home_start_backs_off() {
    let r = rig_with(&cfg(true, &[])).await;
    r.drivers["qwen"].set_fail_start(true);
    r.sched.start_housekeeping();
    until("first attempt", || r.count("start:qwen") >= 1).await;
    // 30 ms base: attempts at ~0, 60, 180, 420, 900 ms... a tight loop would make 70+ attempts in this window
    tokio::time::sleep(Duration::from_millis(1500)).await;
    let n = r.count("start:qwen");
    assert!((2..=8).contains(&n), "expected a handful of backed-off attempts, got {n}");
    // once the model is healthy the next (backed-off) attempt brings it up
    r.drivers["qwen"].set_fail_start(false);
    until("home recovered", || state(&r, "qwen") == BackendState::Hot).await;
    r.sched.shutdown().await;
}

#[tokio::test]
async fn shutdown_stops_housekeeping() {
    let r = rig_with(&cfg(true, &[])).await;
    r.sched.start_housekeeping();
    until("home model started", || state(&r, "qwen") == BackendState::Hot).await;
    r.sched.shutdown().await;
    assert_eq!(state(&r, "qwen"), BackendState::Stopped);
    let n = r.events().len();
    // with housekeeping alive the empty pool would be refilled within a few periods
    tokio::time::sleep(Duration::from_millis(400)).await;
    assert_eq!(r.events().len(), n, "events after shutdown: {:?}", &r.events()[n..]);
    assert_eq!(state(&r, "qwen"), BackendState::Stopped);
}
