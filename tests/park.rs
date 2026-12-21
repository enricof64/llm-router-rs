//! Park strategies in the scheduler (unload / checkpoint / engine sleep) against mock drivers.
mod common;
use common::*;
use std::sync::Arc;
use std::time::Duration;
use vram_router::config::Priority;
use vram_router::drivers::mock::Inject;
use vram_router::scheduler::{BackendState, SchedError};

const TOML: &str = r#"
[server]
listen="x"
admin_listen="y"
max_retryable_body_bytes = 1048576
[hardware]
backend="mock"
ram_evict_threshold_mib = 10
[[hardware.gpus]]
id="gpu0"
uuid="GPU-0"
[scheduler]
drain_timeout_s = 5
background_max_wait_s = 1
vram_wait_s = 2
restart_backoff_ms = 30

[models.p1]
tier="gpu_exclusive"
driver="capy_flash"
command="x"
port=1
upstream_model="p1-up"
args=["--unload-endpoints"]
park="unload"
park_verified=true
host_ram_mib=100
[models.p2]
tier="gpu_exclusive"
driver="capy_flash"
command="x"
port=2
upstream_model="p2-up"
args=["--unload-endpoints"]
park="unload"
park_verified=true
host_ram_mib=100
[models.pb]
tier="gpu_exclusive"
driver="capy_flash"
command="x"
port=3
upstream_model="pb-up"
args=["--unload-endpoints"]
park="unload"
park_verified=true
park_timeout_s=1
[models.np]
tier="gpu_exclusive"
driver="capy_flash"
command="x"
port=4
upstream_model="np-up"
args=["--unload-endpoints"]
park="unload"
[models.ck]
tier="gpu_exclusive"
driver="cuda_checkpoint"
checkpoint_bin="/bin/sh"
command="x"
port=5
upstream_model="ck-up"
park="checkpoint"
park_verified=true
host_ram_mib=100
[models.sl]
tier="gpu_exclusive"
driver="process"
command="x"
port=6
upstream_model="sl-up"
park="sleep"
park_verified=true
sleeping_json={ state="sleeping" }
host_ram_mib=100
[models.p3]
tier="gpu_exclusive"
driver="process"
command="x"
port=7
upstream_model="p3-up"
[models.big]
tier="gpu_exclusive"
driver="process"
command="x"
port=8
upstream_model="big-up"
host_ram_mib=500
[models.pt]
tier="gpu_exclusive"
driver="capy_flash"
command="x"
port=9
upstream_model="pt-up"
args=["--unload-endpoints"]
park="unload"
park_verified=true
ttl_idle_s=1

[aliases.aff]
strategy="affinity"
candidates=["p3","p1"]
preferred="p3"
"#;

async fn r() -> Rig {
    let r = rig_with(TOML).await;
    for d in r.drivers.values() {
        d.set_caps(true, true, true);
    }
    r
}

async fn ok(r: &Rig, m: &str) {
    assert_eq!(r.chat(m, serde_json::json!({})).await.status(), 200, "chat {m}");
}

fn st(r: &Rig, m: &str) -> BackendState {
    r.sched.backend(m).unwrap().state()
}

#[tokio::test]
async fn unload_park_then_reload_without_process_restart() {
    let r = r().await;
    ok(&r, "p1").await;
    ok(&r, "p2").await;
    assert_eq!(st(&r, "p1"), BackendState::Unloaded);
    assert_eq!(r.count("unload:p1"), 1);
    assert_eq!(r.count("stop:p1"), 0);
    ok(&r, "p1").await;
    assert_eq!(r.count("load:p1"), 1);
    assert_eq!((r.count("start:p1"), r.count("stop:p1")), (1, 0), "{:?}", r.events());
    assert_eq!(st(&r, "p1"), BackendState::Hot);
    assert_eq!(st(&r, "p2"), BackendState::Unloaded);
    // single hot LLM (I1) holds with parked backends around
    assert_eq!(r.sched.hot_exclusive(), vec!["p1"]);
}

#[tokio::test]
async fn busy_unload_is_retried_until_it_succeeds() {
    let r = r().await;
    ok(&r, "p1").await;
    r.drivers["p1"].inject("unload", [Inject::Busy, Inject::Busy]);
    ok(&r, "p2").await;
    assert_eq!(r.count("unload:p1"), 3);
    assert_eq!(r.count("stop:p1"), 0);
    assert_eq!(st(&r, "p1"), BackendState::Unloaded);
}

#[tokio::test]
async fn busy_past_the_timeout_falls_back_to_stop() {
    let r = r().await;
    ok(&r, "pb").await;
    r.drivers["pb"].inject("unload", std::iter::repeat_n(Inject::Busy, 1000));
    ok(&r, "p2").await;
    assert_eq!(r.count("stop:pb"), 1, "{:?}", r.events());
    assert_eq!(st(&r, "pb"), BackendState::Stopped);
    assert_eq!(st(&r, "p2"), BackendState::Hot);
}

#[tokio::test]
async fn failing_unload_falls_back_to_stop() {
    let r = r().await;
    ok(&r, "p1").await;
    r.drivers["p1"].inject("unload", [Inject::Failed]);
    ok(&r, "p2").await;
    assert_eq!((r.count("unload:p1"), r.count("stop:p1")), (1, 1));
}

#[tokio::test]
async fn unsupported_driver_falls_back_to_stop() {
    let r = r().await;
    r.drivers["p1"].set_caps(false, false, false);
    ok(&r, "p1").await;
    ok(&r, "p2").await;
    assert_eq!((r.count("unload:p1"), r.count("stop:p1")), (0, 1));
}

#[tokio::test]
async fn load_without_vram_keeps_it_parked_and_reports_insufficient() {
    let r = r().await;
    ok(&r, "p1").await;
    ok(&r, "p2").await;
    r.drivers["p1"].inject("load", [Inject::Insufficient]);
    let e = r.sched.ensure_hot("p1", Priority::Interactive).await;
    assert!(matches!(e, Err(SchedError::Insufficient(_))), "{e:?}");
    assert_eq!(st(&r, "p1"), BackendState::Unloaded);
    assert_eq!(r.count("stop:p1"), 0);
    r.sched.ensure_hot("p1", Priority::Interactive).await.unwrap();
    assert_eq!(st(&r, "p1"), BackendState::Hot);
}

#[tokio::test]
async fn failed_load_cold_restarts_the_process() {
    let r = r().await;
    ok(&r, "p1").await;
    ok(&r, "p2").await;
    r.drivers["p1"].inject("load", [Inject::Failed]);
    r.sched.ensure_hot("p1", Priority::Interactive).await.unwrap();
    assert_eq!((r.count("stop:p1"), r.count("start:p1")), (1, 2), "{:?}", r.events());
    assert_eq!(st(&r, "p1"), BackendState::Hot);
}

#[tokio::test]
async fn checkpoint_park_and_restore() {
    let r = r().await;
    ok(&r, "ck").await;
    ok(&r, "p3").await;
    assert_eq!(st(&r, "ck"), BackendState::Checkpointed);
    assert_eq!(r.count("checkpoint:ck"), 1);
    ok(&r, "ck").await;
    assert_eq!((r.count("restore:ck"), r.count("start:ck"), r.count("stop:ck")), (1, 1, 0));
    assert_eq!(st(&r, "ck"), BackendState::Hot);
}

#[tokio::test]
async fn ram_guard_forces_stop_instead_of_checkpoint() {
    let r = r().await;
    ok(&r, "ck").await;
    r.hw.set_mem(50); // retained estimate is 100 MiB
    ok(&r, "p3").await;
    assert_eq!((r.count("checkpoint:ck"), r.count("stop:ck")), (0, 1));
    assert_eq!(st(&r, "ck"), BackendState::Stopped);
}

#[tokio::test]
async fn unverified_park_is_ignored() {
    let r = r().await;
    ok(&r, "np").await;
    ok(&r, "p3").await;
    assert_eq!((r.count("unload:np"), r.count("stop:np")), (0, 1));
}

#[tokio::test]
async fn parked_backend_is_not_reported_as_crashed_but_a_real_crash_is() {
    let r = r().await;
    ok(&r, "p1").await;
    ok(&r, "p2").await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(st(&r, "p1"), BackendState::Unloaded);
    assert!(r.sched.status()["backends"].as_array().unwrap().iter().all(|b| b["last_error"].is_null()));
    // the process dying while parked is still detected
    r.drivers["p1"].crash();
    for _ in 0..100 {
        if st(&r, "p1") == BackendState::Failed {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(st(&r, "p1"), BackendState::Failed);
    ok(&r, "p1").await; // next request cold-starts it
    assert_eq!(st(&r, "p1"), BackendState::Hot);
}

#[tokio::test]
async fn affinity_alias_prefers_a_parked_candidate_over_a_cold_one() {
    let r = r().await;
    ok(&r, "p1").await;
    ok(&r, "p2").await;
    let resp = r.chat("aff", serde_json::json!({})).await;
    assert_eq!(resp.status(), 200);
    assert_eq!(resp.headers()["x-resolved-model"], "p1");
    assert_eq!((r.count("load:p1"), r.count("start:p3")), (1, 0));
}

#[tokio::test]
async fn sleeping_backend_is_admitted_and_returns_to_hot() {
    let r = r().await;
    ok(&r, "sl").await;
    r.drivers["sl"].set_sleeping(true);
    r.sched.housekeeping_pass().await;
    assert_eq!(st(&r, "sl"), BackendState::Sleeping);
    // a sleeping backend holds no VRAM: another model starts without evicting it
    ok(&r, "p3").await;
    assert_eq!(st(&r, "sl"), BackendState::Sleeping);
    assert_eq!(r.count("stop:sl"), 0);
    // a request wakes it: no process restart, no load call
    r.drivers["sl"].set_sleeping(false);
    ok(&r, "sl").await;
    assert_eq!(st(&r, "sl"), BackendState::Hot);
    assert_eq!((r.count("start:sl"), r.count("stop:sl"), r.count("load:sl")), (1, 0, 0));
}

#[tokio::test]
async fn retained_ram_is_reclaimed_oldest_first_before_a_big_start() {
    let r = Arc::new(r().await);
    ok(&r, "sl").await;
    r.drivers["sl"].set_sleeping(true);
    r.sched.housekeeping_pass().await;
    assert_eq!(st(&r, "sl"), BackendState::Sleeping);
    r.hw.set_mem(100); // `big` needs 500 MiB
    let (r2, log) = (r.clone(), r.log.clone());
    tokio::spawn(async move {
        loop {
            if log.lock().unwrap().iter().any(|e| e == "stop:sl") {
                r2.hw.set_mem(10_000);
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    });
    ok(&r, "big").await;
    assert_eq!(r.count("stop:sl"), 1);
    assert_eq!(st(&r, "sl"), BackendState::Stopped);
    assert_eq!(st(&r, "big"), BackendState::Hot);
}

#[tokio::test]
async fn idle_ttl_parks_by_the_models_strategy() {
    let r = r().await;
    ok(&r, "pt").await;
    tokio::time::sleep(Duration::from_millis(1200)).await;
    r.sched.housekeeping_pass().await;
    assert_eq!(st(&r, "pt"), BackendState::Unloaded);
    assert_eq!((r.count("unload:pt"), r.count("stop:pt")), (1, 0));
}
