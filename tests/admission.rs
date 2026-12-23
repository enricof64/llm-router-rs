//! Resource admission for everything the scheduler starts (ARCHITECTURE §20): a dependency, a dependency's own dependency and a
//! resident being restored go through the same checks as a direct request (host-RAM room, resource check), instead of being
//! started blindly.
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
use vram_router::config::Config;
use vram_router::drivers::RuntimeDriver;
use vram_router::drivers::mock::{EventLog, MockDriver};
use vram_router::hardware::MockMonitor;
use vram_router::scheduler::{BackendState, Priority, SchedError, Scheduler};

fn cfg(leaf_ram: u64, embedder_ram: u64) -> String {
    format!(
        r#"
[server]
listen="x"
admin_listen="y"
[hardware]
backend="mock"
ram_safety_margin_mib = 0
[[hardware.gpus]]
id="gpu0"
uuid="GPU-0"
[scheduler]
restore_order = ["embedder"]
restart_backoff_ms = 10
[models.embedder]
tier="gpu_resident"
driver="process"
command="x"
port=1
upstream_model="bge"
autostart = true
host_ram_mib = {embedder_ram}
[models.leaf]
tier="gpu_resident"
driver="process"
command="x"
port=2
upstream_model="leaf-up"
host_ram_mib = {leaf_ram}
[models.dep]
tier="gpu_resident"
driver="process"
command="x"
port=3
upstream_model="dep-up"
depends_on = ["leaf"]
[models.qwen]
tier="gpu_exclusive"
driver="process"
command="x"
port=4
upstream_model="qwen-up"
depends_on = ["dep"]
[models.big]
tier="gpu_exclusive"
driver="process"
command="x"
port=5
upstream_model="big-up"
evict_all = true
allow_evict_resident = true
"#
    )
}

async fn rig(toml: &str, boot_ram: u64) -> (Arc<Scheduler>, Arc<MockMonitor>, EventLog) {
    let log: EventLog = Default::default();
    let cfg = Arc::new(Config::parse(toml).unwrap());
    let errs = cfg.validate();
    assert!(errs.is_empty(), "{errs:?}");
    let mut drivers: HashMap<String, Arc<dyn RuntimeDriver>> = HashMap::new();
    for n in cfg.models.keys() {
        drivers.insert(n.clone(), Arc::new(MockDriver::new(n, "http://127.0.0.1:1/v1", log.clone())));
    }
    let hw = Arc::new(MockMonitor::new(vec![], boot_ram));
    let s = Scheduler::new(cfg, hw.clone(), drivers, Arc::new(Default::default()));
    s.boot().await;
    (s, hw, log)
}

fn started(log: &EventLog, n: &str) -> usize {
    log.lock().unwrap().iter().filter(|e| **e == format!("start:{n}")).count()
}

/// S1: the dependency's dependency needs more host RAM than there is: nothing in the chain is started.
#[tokio::test]
async fn a_dependency_chain_is_admitted_on_resources_before_anything_starts() {
    let (s, hw, log) = rig(&cfg(5000, 0), 1000).await;
    let err = s.ensure_hot("qwen", Priority::Interactive).await.unwrap_err();
    assert!(matches!(err, SchedError::Insufficient(_)), "{err:?}");
    assert_eq!(started(&log, "leaf") + started(&log, "dep") + started(&log, "qwen"), 0, "{:?}", log.lock().unwrap());
    // with room, the chain comes up leaves first
    hw.set_mem(100_000);
    s.ensure_hot("qwen", Priority::Interactive).await.unwrap();
    let ev = log.lock().unwrap().clone();
    let p = |x: &str| ev.iter().position(|e| e == x).unwrap_or_else(|| panic!("{x} missing in {ev:?}"));
    assert!(p("start:leaf") < p("start:dep") && p("start:dep") < p("start:qwen"), "{ev:?}");
}

/// S1: a resident that cannot be restored for lack of RAM is not started, stays tracked, and comes back once the check passes.
#[tokio::test]
async fn resident_restore_checks_resources_and_stays_tracked_for_retry() {
    let (s, hw, log) = rig(&cfg(0, 5000), 100_000).await;
    assert_eq!(s.backend("embedder").unwrap().state(), BackendState::Hot);
    s.ensure_hot("big", Priority::Interactive).await.unwrap();
    assert!(s.is_suppressed("embedder"));
    hw.set_mem(1000);
    s.stop_model("big").await.unwrap();
    s.housekeeping_pass().await;
    assert_eq!(started(&log, "embedder"), 1, "restore must not start the resident without its RAM: {:?}", log.lock().unwrap());
    assert_ne!(s.backend("embedder").unwrap().state(), BackendState::Hot);
    // RAM comes back: the (backed-off) retry restores it
    hw.set_mem(100_000);
    let t0 = std::time::Instant::now();
    while s.backend("embedder").unwrap().state() != BackendState::Hot {
        assert!(t0.elapsed() < Duration::from_secs(10), "resident never came back: {:?}", log.lock().unwrap());
        tokio::time::sleep(Duration::from_millis(30)).await;
        s.housekeeping_pass().await;
    }
    assert_eq!(started(&log, "embedder"), 2);
    assert!(!s.is_suppressed("embedder"));
}
