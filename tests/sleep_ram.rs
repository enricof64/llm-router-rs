//! Regression: the production failure of the first real `engine_sleep` swap. A 28000 MiB model parked by sleep keeps its
//! RSS, so the live RAM budget (MemAvailable) was ~13.5 GiB. Starting a 14000 MiB model then failed the RAM check without
//! reclaiming the sleeper (the reclaim was gated by `ram_evict_threshold_mib`), and waking the sleeper demanded its
//! whole `host_ram_mib` again, so every request returned 503 until a restart.
mod common;
use common::*;
use std::sync::Arc;
use std::time::Duration;
use vram_router::config::Priority;
use vram_router::scheduler::{BackendState, SchedError};

const TOML: &str = r#"
[server]
listen="x"
admin_listen="y"
max_retryable_body_bytes = 1048576
[hardware]
backend="mock"
ram_safety_margin_mib = 4096
ram_evict_threshold_mib = 40000
[[hardware.gpus]]
id="gpu0"
uuid="GPU-0"
[scheduler]
drain_timeout_s = 5
background_max_wait_s = 1
vram_wait_s = 1
restart_backoff_ms = 30

[models.qwen]
tier="gpu_exclusive"
driver="engine_sleep"
command="x"
port=1
upstream_model="qwen-up"
park="sleep"
park_verified=true
host_ram_mib=28000
park_extra_ram_mib=6000
min_free_mib = { gpu0 = 100 }
[models.capy]
tier="gpu_exclusive"
driver="process"
command="x"
port=2
upstream_model="capy-up"
host_ram_mib=14000
[models.stopper]
tier="gpu_exclusive"
driver="process"
command="x"
port=3
upstream_model="stopper-up"
host_ram_mib=100
[models.plain]
tier="gpu_exclusive"
driver="process"
command="x"
port=4
upstream_model="plain-up"
host_ram_mib=28000
[models.tiny]
tier="gpu_exclusive"
driver="process"
command="x"
port=5
upstream_model="tiny-up"
"#;

/// MemAvailable once the sleeping 28000 MiB model holds its RSS.
const BUDGET: u64 = 13_587;

async fn r() -> Arc<Rig> {
    let r = rig_with(TOML).await;
    r.drivers["qwen"].set_sleep_cmd(true);
    Arc::new(r)
}

async fn ok(r: &Rig, m: &str) {
    assert_eq!(r.chat(m, serde_json::json!({})).await.status(), 200, "chat {m}: {:?}", r.events());
}

fn st(r: &Rig, m: &str) -> BackendState {
    r.sched.backend(m).unwrap().state()
}

/// When `stop:<model>` shows up in the log the RSS is gone: the budget grows.
fn free_ram_when_stopped(r: &Arc<Rig>, model: &'static str) {
    let (r2, log) = (r.clone(), r.log.clone());
    tokio::spawn(async move {
        loop {
            if log.lock().unwrap().iter().any(|e| e == &format!("stop:{model}")) {
                r2.hw.set_mem(40_000);
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    });
}

#[tokio::test]
async fn swap_away_from_a_sleeper_reclaims_its_ram_when_the_target_does_not_fit() {
    let r = r().await;
    r.hw.set_mem(40_000);
    ok(&r, "qwen").await;
    ok(&r, "stopper").await; // qwen parks (budget is ample)
    assert_eq!(st(&r, "qwen"), BackendState::Sleeping);
    r.hw.set_mem(BUDGET); // the sleeper's retained RSS is out of the live budget
    free_ram_when_stopped(&r, "qwen");
    ok(&r, "capy").await;
    assert_eq!((r.count("stop:qwen"), st(&r, "qwen")), (1, BackendState::Stopped), "{:?}", r.events());
    assert_eq!(st(&r, "capy"), BackendState::Hot);
}

#[tokio::test]
async fn waking_a_sleeper_needs_no_host_ram_and_reclaims_nothing() {
    let r = r().await;
    r.hw.set_mem(40_000);
    ok(&r, "qwen").await;
    ok(&r, "stopper").await;
    assert_eq!(st(&r, "qwen"), BackendState::Sleeping);
    r.hw.set_mem(BUDGET); // far below host_ram_mib + margin
    ok(&r, "qwen").await;
    assert_eq!(st(&r, "qwen"), BackendState::Hot);
    assert_eq!((r.count("wake:qwen"), r.count("stop:qwen"), r.count("start:qwen")), (1, 0, 1), "{:?}", r.events());
}

#[tokio::test]
async fn a_failing_wake_precondition_falls_back_to_a_cold_start_and_never_wedges() {
    let r = r().await;
    r.hw.set_mem(40_000);
    ok(&r, "qwen").await;
    ok(&r, "stopper").await;
    assert_eq!(st(&r, "qwen"), BackendState::Sleeping);
    r.hw.set_free("GPU-0", 50); // below min_free_mib: the pre-wake VRAM check fails
    let e = r.sched.ensure_hot("qwen", Priority::Interactive).await;
    assert!(matches!(e, Err(SchedError::Insufficient(_))), "{e:?}");
    assert_ne!(st(&r, "qwen"), BackendState::Sleeping, "must not stay parked after a failed request");
    assert_eq!(r.count("stop:qwen"), 1, "{:?}", r.events());
    assert!(!r.sched.metrics.events().list(10, Some("park_fallback")).is_empty());
    r.hw.set_free("GPU-0", 16_000);
    ok(&r, "qwen").await; // plain cold start
    assert_eq!((st(&r, "qwen"), r.count("start:qwen")), (BackendState::Hot, 2), "{:?}", r.events());
}

#[tokio::test]
async fn stop_parked_flow_is_unchanged() {
    let r = r().await;
    r.hw.set_mem(40_000);
    ok(&r, "plain").await;
    ok(&r, "tiny").await; // plain (park = default stop) is stopped, not retained
    assert_eq!((r.count("stop:plain"), st(&r, "plain")), (1, BackendState::Stopped));
    // a model that fits starts without reclaiming anything
    r.hw.set_mem(20_000);
    ok(&r, "capy").await;
    assert_eq!(r.count("stop:tiny"), 1, "swap victim only: {:?}", r.events());
    // one that does not fit and has nothing to reclaim fails as before
    r.hw.set_mem(BUDGET);
    let e = r.sched.ensure_hot("plain", Priority::Interactive).await;
    assert!(matches!(e, Err(SchedError::Insufficient(_))), "{e:?}");
    assert_eq!(st(&r, "plain"), BackendState::Stopped);
}
