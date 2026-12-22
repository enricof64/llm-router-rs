//! Engine-commanded sleep/wake park (`park = "sleep"` with `driver = "engine_sleep"`) in the scheduler, against mock drivers.
mod common;
use common::*;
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

[models.sc1]
tier="gpu_exclusive"
driver="engine_sleep"
command="x"
port=1
upstream_model="sc1-up"
park="sleep"
park_verified=true
host_ram_mib=100
sleep_endpoints={ sleep="/sleep", wake="/wake" }
[models.scx]
tier="gpu_exclusive"
driver="engine_sleep"
command="x"
port=9
upstream_model="scx-up"
park="sleep"
park_verified=true
host_ram_mib=1000
park_extra_ram_mib=30
[models.sc2]
tier="gpu_exclusive"
driver="engine_sleep"
command="x"
port=2
upstream_model="sc2-up"
park="sleep"
park_verified=true
host_ram_mib=100
[models.scb]
tier="gpu_exclusive"
driver="engine_sleep"
command="x"
port=3
upstream_model="scb-up"
park="sleep"
park_verified=true
park_timeout_s=1
[models.scu]
tier="gpu_exclusive"
driver="engine_sleep"
command="x"
port=4
upstream_model="scu-up"
park="sleep"
host_ram_mib=100
[models.sct]
tier="gpu_exclusive"
driver="engine_sleep"
command="x"
port=5
upstream_model="sct-up"
park="sleep"
park_verified=true
host_ram_mib=100
ttl_idle_s=1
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
"#;

async fn r() -> Rig {
    let r = rig_with(TOML).await;
    for (n, d) in &r.drivers {
        if n.starts_with("sc") {
            d.set_sleep_cmd(true);
        }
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
async fn sleep_then_wake_round_trip_keeps_the_process() {
    let r = r().await;
    ok(&r, "sc1").await;
    ok(&r, "sc2").await;
    assert_eq!(st(&r, "sc1"), BackendState::Sleeping);
    assert_eq!((r.count("sleep:sc1"), r.count("stop:sc1")), (1, 0));
    ok(&r, "sc1").await;
    assert_eq!(st(&r, "sc1"), BackendState::Hot);
    assert_eq!((r.count("wake:sc1"), r.count("start:sc1"), r.count("stop:sc1")), (1, 1, 0), "{:?}", r.events());
    assert_eq!(st(&r, "sc2"), BackendState::Sleeping);
    assert_eq!(r.sched.hot_exclusive(), vec!["sc1"]);
    // events and metrics carry the durations
    let ev = r.sched.metrics.events();
    assert_eq!(ev.list(10, Some("park")).len(), 2);
    assert_eq!(ev.list(10, Some("wake")).len(), 1);
    let m = r.sched.metrics.render(&r.sched);
    assert!(m.contains("park_duration_seconds_count{model=\"sc1\",strategy=\"sleep\"} 1"), "{m}");
    assert!(m.contains("wake_duration_seconds_count{model=\"sc1\",strategy=\"sleep\"} 1"), "{m}");
}

#[tokio::test]
async fn failed_wake_falls_back_to_a_cold_restart_and_records_it() {
    let r = r().await;
    ok(&r, "sc1").await;
    ok(&r, "sc2").await;
    r.drivers["sc1"].inject("wake", [Inject::Failed]);
    r.sched.ensure_hot("sc1", Priority::Interactive).await.unwrap();
    assert_eq!((r.count("stop:sc1"), r.count("start:sc1")), (1, 2), "{:?}", r.events());
    assert_eq!(st(&r, "sc1"), BackendState::Hot);
    assert!(!r.sched.metrics.events().list(10, Some("park_fallback")).is_empty());
}

#[tokio::test]
async fn wake_without_vram_keeps_it_sleeping() {
    let r = r().await;
    ok(&r, "sc1").await;
    ok(&r, "sc2").await;
    r.drivers["sc1"].inject("wake", [Inject::Insufficient]);
    let e = r.sched.ensure_hot("sc1", Priority::Interactive).await;
    assert!(matches!(e, Err(SchedError::Insufficient(_))), "{e:?}");
    assert_eq!(st(&r, "sc1"), BackendState::Sleeping);
    assert_eq!(r.count("stop:sc1"), 0);
    r.sched.ensure_hot("sc1", Priority::Interactive).await.unwrap();
    assert_eq!(st(&r, "sc1"), BackendState::Hot);
}

#[tokio::test]
async fn failed_sleep_falls_back_to_stop() {
    let r = r().await;
    ok(&r, "sc1").await;
    r.drivers["sc1"].inject("sleep", [Inject::Failed]);
    ok(&r, "sc2").await;
    assert_eq!((r.count("sleep:sc1"), r.count("stop:sc1")), (1, 1));
    assert_eq!(st(&r, "sc1"), BackendState::Stopped);
    assert_eq!(st(&r, "sc2"), BackendState::Hot);
}

#[tokio::test]
async fn sleep_that_stays_busy_past_the_timeout_falls_back_to_stop() {
    let r = r().await;
    ok(&r, "scb").await;
    r.drivers["scb"].inject("sleep", std::iter::repeat_n(Inject::Busy, 1000));
    ok(&r, "sc2").await;
    assert_eq!(r.count("stop:scb"), 1, "{:?}", r.events());
    assert_eq!(st(&r, "scb"), BackendState::Stopped);
    assert_eq!(st(&r, "sc2"), BackendState::Hot);
}

#[tokio::test]
async fn ram_guard_refuses_the_sleep() {
    let r = r().await;
    ok(&r, "sc1").await;
    r.hw.set_mem(50); // retained estimate is 100 MiB
    ok(&r, "p3").await;
    assert_eq!((r.count("sleep:sc1"), r.count("stop:sc1")), (0, 1));
    assert_eq!(st(&r, "sc1"), BackendState::Stopped);
}

#[tokio::test]
async fn unverified_sleep_is_ignored() {
    let r = r().await;
    ok(&r, "scu").await;
    ok(&r, "p3").await;
    assert_eq!((r.count("sleep:scu"), r.count("stop:scu")), (0, 1));
}

#[tokio::test]
async fn swap_to_another_model_counts_the_sleeping_ram_and_not_its_vram() {
    let r = std::sync::Arc::new(r().await);
    ok(&r, "sc1").await;
    ok(&r, "p3").await;
    assert_eq!(st(&r, "sc1"), BackendState::Sleeping);
    // a Sleeping model is never a swap victim: starting others does not touch it
    ok(&r, "sc2").await;
    assert_eq!((r.count("stop:sc1"), r.count("sleep:sc1")), (0, 1));
    // but its host RAM is accounted: a RAM-hungry start reclaims it (oldest parked first)
    r.hw.set_mem(100); // `big` needs 500 MiB
    let (r2, log) = (r.clone(), r.log.clone());
    tokio::spawn(async move {
        loop {
            if log.lock().unwrap().iter().any(|e| e == "stop:sc1") {
                r2.hw.set_mem(10_000);
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    });
    ok(&r, "big").await;
    assert_eq!(st(&r, "sc1"), BackendState::Stopped);
    assert_eq!(st(&r, "big"), BackendState::Hot);
}

#[tokio::test]
async fn crash_of_a_sleeping_engine_is_detected() {
    let r = r().await;
    ok(&r, "sc1").await;
    ok(&r, "sc2").await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(st(&r, "sc1"), BackendState::Sleeping);
    assert!(r.sched.status()["backends"].as_array().unwrap().iter().all(|b| b["last_error"].is_null()));
    r.drivers["sc1"].crash();
    for _ in 0..100 {
        if st(&r, "sc1") == BackendState::Failed {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(st(&r, "sc1"), BackendState::Failed);
    ok(&r, "sc1").await; // cold start, no wake call on a dead engine
    assert_eq!((st(&r, "sc1"), r.count("wake:sc1")), (BackendState::Hot, 0));
}

#[tokio::test]
async fn idle_ttl_sleeps_the_model_and_a_request_wakes_it() {
    let r = r().await;
    ok(&r, "sct").await;
    tokio::time::sleep(Duration::from_millis(1200)).await;
    r.sched.housekeeping_pass().await;
    assert_eq!(st(&r, "sct"), BackendState::Sleeping);
    assert_eq!((r.count("sleep:sct"), r.count("stop:sct")), (1, 0));
    ok(&r, "sct").await;
    assert_eq!((st(&r, "sct"), r.count("wake:sct")), (BackendState::Hot, 1));
}

#[tokio::test]
async fn test_mode_never_wakes_a_sleeping_model() {
    let r = r().await;
    ok(&r, "sc1").await;
    ok(&r, "sc2").await;
    r.sched.test_mode_enable(Some(600), "bench", "tester").unwrap();
    let resp = r.chat("sc1", serde_json::json!({})).await;
    assert_eq!(resp.status(), 503);
    assert_eq!((st(&r, "sc1"), r.count("wake:sc1")), (BackendState::Sleeping, 0));
    assert!(r.sched.test_mode_disable("tester"));
}

#[tokio::test]
async fn park_extra_ram_sizes_the_guard_instead_of_the_whole_footprint() {
    let r = r().await;
    ok(&r, "scx").await;
    r.hw.set_mem(40); // far below host_ram_mib = 1000, above park_extra_ram_mib = 30
    ok(&r, "p3").await;
    assert_eq!((r.count("sleep:scx"), r.count("stop:scx")), (1, 0), "{:?}", r.events());
    assert_eq!(st(&r, "scx"), BackendState::Sleeping);
}

#[tokio::test]
async fn park_extra_ram_too_small_budget_falls_back_to_stop() {
    let r = r().await;
    ok(&r, "scx").await;
    r.hw.set_mem(20); // below park_extra_ram_mib = 30
    ok(&r, "p3").await;
    assert_eq!((r.count("sleep:scx"), r.count("stop:scx")), (0, 1), "{:?}", r.events());
    assert_eq!(st(&r, "scx"), BackendState::Stopped);
}

#[tokio::test]
async fn sleeping_model_with_park_extra_is_reclaimed_by_a_ram_hungry_start() {
    let r = std::sync::Arc::new(r().await);
    ok(&r, "scx").await;
    ok(&r, "p3").await;
    assert_eq!(st(&r, "scx"), BackendState::Sleeping);
    r.hw.set_mem(100); // `big` needs 500 MiB: the sleeping model still holds host_ram_mib, so it is reclaimed
    let (r2, log) = (r.clone(), r.log.clone());
    tokio::spawn(async move {
        loop {
            if log.lock().unwrap().iter().any(|e| e == "stop:scx") {
                r2.hw.set_mem(10_000);
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    });
    ok(&r, "big").await;
    assert_eq!(st(&r, "scx"), BackendState::Stopped);
    assert_eq!(st(&r, "big"), BackendState::Hot);
}

#[test]
fn park_extra_ram_validation() {
    let head = &TOML[..TOML.find("[models.sc1]").unwrap()];
    let base = |extra: &str, park: &str| {
        format!(
            "{head}[models.m]\ntier=\"gpu_exclusive\"\ndriver=\"process\"\ncommand=\"x\"\nport=1\nupstream_model=\"u\"\nhost_ram_mib=100\n{park}\n{extra}\n"
        )
    };
    let errs = |t: String| vram_router::config::Config::parse(&t).unwrap_or_else(|e| panic!("{e}")).validate();
    assert!(errs(base("park_extra_ram_mib=50", "park=\"sleep\"")).iter().all(|e| !e.contains("park_extra")));
    assert!(errs(base("park_extra_ram_mib=201", "park=\"sleep\"")).iter().any(|e| e.contains("twice")));
    assert!(errs(base("park_extra_ram_mib=50", "park=\"stop\"")).iter().any(|e| e.contains("park != ")));
}
