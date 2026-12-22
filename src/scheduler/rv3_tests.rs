//! Ops review pass (findings 10, 11, 12, 18): activity gating, housekeeping isolation, shutdown bound, fail-fast crash detection.
use super::*;
use crate::drivers::mock::{EventLog, MockDriver};
use crate::hardware::{GpuStats, MockMonitor};

const BASE: &str = r#"
[server]
listen="x"
admin_listen="y"
shutdown_drain_s = 1
[hardware]
backend="mock"
[[hardware.gpus]]
id="gpu0"
uuid="U0"
[scheduler]
swap_ready_timeout_s = 1
drain_timeout_s = 1
vram_wait_s = 0
restart_backoff_ms = 20
housekeeping_ms = 10
health_probe_interval_s = 1
health_probe_failures = 1
[models.res]
tier="gpu_resident"
driver="process"
command="x"
port=1
upstream_model="r"
autostart = true
ready_timeout_s = 8
[models.res2]
tier="gpu_resident"
driver="process"
command="x"
port=7
upstream_model="r2"
autostart = true
ready_timeout_s = 8
[models.a]
tier="gpu_exclusive"
driver="process"
command="x"
port=2
upstream_model="a"
ready_timeout_s = 1
engine_health_fail_fast = 2
[models.b]
tier="gpu_exclusive"
driver="process"
command="x"
port=3
upstream_model="b"
ready_timeout_s = 1
[models.rem]
tier="remote"
driver="remote_http"
base_url="http://127.0.0.1:1/v1"
upstream_model="x"
"#;

struct T {
    s: Arc<Scheduler>,
    log: EventLog,
    d: HashMap<String, Arc<MockDriver>>,
}

async fn rig() -> T {
    let cfg = Arc::new(Config::parse(BASE).unwrap_or_else(|e| panic!("{e}")));
    assert!(cfg.validate().is_empty(), "{:?}", cfg.validate());
    let log: EventLog = Arc::new(Mutex::new(vec![]));
    let mut d = HashMap::new();
    let mut dd: HashMap<String, Arc<dyn RuntimeDriver>> = HashMap::new();
    for n in cfg.models.keys() {
        let m = Arc::new(MockDriver::new(n, "http://127.0.0.1:1/v1", log.clone()));
        d.insert(n.clone(), m.clone());
        dd.insert(n.clone(), m as Arc<dyn RuntimeDriver>);
    }
    let hw = Arc::new(MockMonitor::new(
        vec![GpuStats { index: 0, uuid: "U0".into(), total_mib: 10_000, used_mib: 0, free_mib: 10_000 }],
        1 << 20,
    ));
    let s = Scheduler::new(cfg, hw, dd, Arc::new(Default::default()));
    s.boot().await;
    drop(s.pool.lock().await); // a finished transaction releases the pool after its admission grace
    T { s, log, d }
}

async fn until(what: &str, mut f: impl FnMut() -> bool) {
    let t0 = Instant::now();
    while !f() {
        assert!(t0.elapsed() < Duration::from_secs(5), "timed out waiting for {what}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

// ---- #10: only work that can contend for a GPU swap counts as interactive activity -------------------------------------

#[tokio::test]
async fn only_gpu_swappable_interactive_work_counts_as_activity() {
    let t = rig().await;
    let s = &t.s;
    for (names, counts) in [
        (vec!["a"], true),
        (vec!["res", "a"], true), // a fallback chain that can reach an exclusive model
        (vec!["res"], false),     // resident engine: never swaps
        (vec!["rem"], false),     // remote tier
        (vec!["nope"], false),
        (vec![], false),
    ] {
        let g = s.begin_request_for(Priority::Interactive, names.iter().copied());
        assert_eq!(s.interactive_busy(), counts, "{names:?}");
        drop(g);
        assert!(!s.interactive_busy(), "{names:?}: guard did not release");
    }
    // background work never counts, an untracked guard (WebSocket session, metadata poll) neither
    let _bg = s.begin_request_for(Priority::Background, ["a"]);
    let _u = s.begin_untracked();
    assert!(!s.interactive_busy());
    // real LLM requests keep their semantics
    let g = s.begin_request(Priority::Interactive);
    assert!(s.interactive_busy());
    drop(g);
    assert!(!s.interactive_busy());
}

#[tokio::test]
async fn untracked_guard_does_not_hold_off_the_home_restore_gate() {
    let t = rig().await;
    let _ws = t.s.begin_untracked();
    // wait_no_interactive (background swaps) returns at once
    tokio::time::timeout(Duration::from_millis(500), t.s.wait_no_interactive()).await.expect("held off by an untracked guard").unwrap();
}

// ---- #11: a stuck resident restore must not starve hang detection ------------------------------------------------------

#[tokio::test]
async fn slow_resident_restore_does_not_starve_hang_detection() {
    let t = rig().await;
    t.s.ensure_hot("a", Priority::Interactive).await.unwrap();
    // evict a resident whose restart takes 3 s, and make `a` hang
    t.s.evicted.lock().unwrap().push("res".into());
    t.s.bk("res").suppressed.store(true, Ordering::SeqCst);
    let _ = t.s.stop_backend(&t.s.bk("res")).await;
    t.d["res"].set_start_delay(Duration::from_secs(3));
    t.d["a"].set_unresponsive(true);
    t.s.start_housekeeping();
    until("restore of res started", || t.log.lock().unwrap().iter().filter(|e| e.as_str() == "start:res").count() >= 2).await;
    // the restore is mid-start now (3 s): the fast loop must still flag `a`, well before the restore finishes
    let t0 = Instant::now();
    until("hang flag", || t.s.bk("a").unhealthy.load(Ordering::SeqCst)).await;
    assert!(t0.elapsed() < Duration::from_millis(2500), "hang detection waited for the restore: {:?}", t0.elapsed());
    assert_eq!(t.s.bk("res").state(), BackendState::Starting, "the restore should still be running");
    t.s.shutdown().await;
}

#[tokio::test]
async fn stepwise_restore_brings_back_every_evicted_resident() {
    let t = rig().await;
    for n in ["res", "res2"] {
        t.s.evicted.lock().unwrap().push(n.into());
        t.s.bk(n).suppressed.store(true, Ordering::SeqCst);
        let _ = t.s.stop_backend(&t.s.bk(n)).await;
    }
    t.s.housekeeping_pass().await;
    assert!(t.s.evicted.lock().unwrap().is_empty());
    for n in ["res", "res2"] {
        assert_eq!(t.s.bk(n).state(), BackendState::Hot, "{n}");
    }
}

// ---- #12: shutdown is bounded even if the pool never frees up ----------------------------------------------------------

#[tokio::test]
async fn shutdown_does_not_wait_for_a_pool_that_never_frees() {
    let t = rig().await;
    t.s.ensure_hot("a", Priority::Interactive).await.unwrap();
    let _held = t.s.pool.lock().await; // a stuck holder for the whole shutdown
    let t0 = Instant::now();
    t.s.shutdown().await;
    let took = t0.elapsed();
    assert!(took < Duration::from_secs(4), "shutdown took {took:?}");
    assert_eq!(t.s.bk("a").state(), BackendState::Stopped, "stops must run anyway after the bounded wait");
}

// ---- #18: crash detection that follows the engine, not the wrapper shell -------------------------------------------------

#[tokio::test]
async fn fail_fast_turns_a_dead_engine_behind_a_living_leader_into_a_crash() {
    let t = rig().await;
    t.s.ensure_hot("a", Priority::Interactive).await.unwrap();
    t.s.ensure_hot("b", Priority::Interactive).await.unwrap(); // `a` is parked away; b is Hot
    t.s.ensure_hot("a", Priority::Interactive).await.unwrap();
    t.d["a"].set_unresponsive(true); // the engine stopped answering while the leader lives
    t.s.health_probe_pass().await;
    assert_eq!(t.s.bk("a").state(), BackendState::Hot, "one failed probe is below engine_health_fail_fast = 2");
    t.s.health_probe_pass().await;
    until("crash handling", || t.s.bk("a").state() == BackendState::Failed).await;
    assert!(t.s.bk("a").last_error.lock().unwrap().as_deref().unwrap_or("").contains("engine unhealthy"));
}

#[tokio::test]
async fn without_fail_fast_a_hung_engine_stays_alert_only() {
    let t = rig().await;
    t.s.ensure_hot("b", Priority::Interactive).await.unwrap();
    t.d["b"].set_unresponsive(true);
    for _ in 0..4 {
        t.s.health_probe_pass().await;
    }
    assert!(t.s.bk("b").unhealthy.load(Ordering::SeqCst));
    assert_eq!(t.s.bk("b").state(), BackendState::Hot);
}
