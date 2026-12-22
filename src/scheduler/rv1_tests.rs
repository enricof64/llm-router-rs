//! Regression tests of the scheduler core review (findings 1, 7, 8, 9). Each one fails on the code before the fix.
use super::*;
use crate::drivers::mock::{EventLog, MockDriver};
use crate::drivers::{DriverResult, Endpoint, Health};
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
dependency_ready_timeout_s = 1
[models.res]
tier="gpu_resident"
driver="process"
command="x"
port=1
upstream_model="r"
autostart = true
ready_timeout_s = 1
[models.helper]
tier="always_on_cpu"
driver="process"
command="x"
port=5
upstream_model="h"
autostart = false
ttl_idle_s = 300
ready_timeout_s = 1
[models.a]
tier="gpu_exclusive"
driver="process"
command="x"
port=2
upstream_model="a"
ready_timeout_s = 1
[models.b]
tier="gpu_exclusive"
driver="process"
command="x"
port=3
upstream_model="b"
ready_timeout_s = 1
[models.big]
tier="gpu_exclusive"
driver="process"
command="x"
port=4
upstream_model="big"
ready_timeout_s = 1
evict_all = true
allow_evict_resident = true
[models.pan]
tier="gpu_exclusive"
driver="process"
command="x"
port=6
upstream_model="p"
ready_timeout_s = 1
"#;

/// A driver whose start panics (a bug somewhere under a transaction).
struct PanicDriver;
#[async_trait::async_trait]
impl RuntimeDriver for PanicDriver {
    async fn start(&self) -> DriverResult<()> {
        panic!("boom in start");
    }
    async fn stop(&self) -> DriverResult<()> {
        Ok(())
    }
    async fn health(&self) -> Health {
        Health::Down("never started".into())
    }
    fn endpoint(&self) -> Endpoint {
        Endpoint { base_url: "http://127.0.0.1:1/v1".into(), auth_header: None }
    }
}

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
        dd.insert(n.clone(), if n == "pan" { Arc::new(PanicDriver) } else { m as Arc<dyn RuntimeDriver> });
    }
    let hw = Arc::new(MockMonitor::new(
        vec![GpuStats { index: 0, uuid: "U0".into(), total_mib: 10_000, used_mib: 0, free_mib: 10_000 }],
        1 << 20,
    ));
    let s = Scheduler::new(cfg, hw, dd, Arc::new(Default::default()));
    s.boot().await;
    T { s, log, d }
}

impl T {
    fn count(&self, ev: &str) -> usize {
        self.log.lock().unwrap().iter().filter(|e| e.as_str() == ev).count()
    }
}

// ---- #1: an on-demand helper started next to a running evict_all model must not bring the residents back -------------------

#[tokio::test]
async fn starting_a_helper_while_an_evict_all_model_runs_leaves_residents_evicted() {
    let t = rig().await;
    t.s.ensure_hot("big", Priority::Interactive).await.unwrap();
    assert_eq!(t.s.bk("res").state(), BackendState::Stopped);
    assert_eq!(t.count("start:res"), 1);
    // the dry run says the same
    assert!(t.s.plan_preview("helper").unwrap().restores.is_empty());
    t.s.ensure_hot("helper", Priority::Interactive).await.unwrap();
    assert_eq!(t.s.bk("helper").state(), BackendState::Hot);
    assert_eq!(t.count("start:res"), 1, "the resident was started next to the evict_all model");
    assert!(t.s.bk("res").suppressed.load(Ordering::SeqCst));
    assert_eq!(*t.s.evicted.lock().unwrap(), vec!["res".to_string()]);
    assert_eq!(t.s.bk("big").state(), BackendState::Hot);
    // leaving the evict_all model still restores the residents (nothing regressed)
    t.s.ensure_hot("a", Priority::Interactive).await.unwrap();
    assert_eq!(t.count("start:res"), 2);
    assert!(t.s.evicted.lock().unwrap().is_empty());
}

// ---- #7: a failed victim stop must not be followed by a resident restore, nor a housekeeping restore -----------------------

#[tokio::test]
async fn failed_victim_stop_does_not_restore_residents_next_to_it() {
    let t = rig().await;
    t.s.ensure_hot("big", Priority::Interactive).await.unwrap();
    assert_eq!(t.count("start:res"), 1);
    t.d["big"].set_fail_stop(true);
    let r = t.s.ensure_hot("a", Priority::Interactive).await;
    assert!(matches!(r, Err(SchedError::StopFailed(..))), "{r:?}");
    assert!(t.s.bk("big").unconfirmed.load(Ordering::SeqCst));
    assert_eq!(t.count("start:res"), 1, "the transaction restored a resident next to an engine that may still run");
    assert_eq!(t.count("start:a"), 0);
    // housekeeping must not do it either (the unconfirmed engine keeps the pool "busy")
    t.s.housekeeping_pass().await;
    assert_eq!(t.count("start:res"), 1, "housekeeping restored a resident next to an unconfirmed exclusive");
    // once the stop works the residents come back with the next swap
    t.d["big"].set_fail_stop(false);
    t.s.ensure_hot("a", Priority::Interactive).await.unwrap();
    assert_eq!(t.count("start:res"), 2);
}

// ---- #8: a reload must not replace the driver of a backend whose stop was not confirmed -----------------------------------

#[tokio::test]
async fn reload_keeps_the_driver_of_an_unconfirmed_backend_until_its_stop_succeeds() {
    let t = rig().await;
    let log = t.log.clone();
    t.s.set_driver_factory(Arc::new(move |_c, n, _m| {
        Arc::new(MockDriver::new(n, "http://127.0.0.1:1/v1", log.clone())) as Arc<dyn RuntimeDriver>
    }));
    t.s.ensure_hot("a", Priority::Interactive).await.unwrap();
    t.d["a"].set_fail_stop(true);
    assert!(t.s.ensure_hot("b", Priority::Interactive).await.is_err());
    let a = t.s.bk("a");
    assert!(a.unconfirmed.load(Ordering::SeqCst));
    let old = a.driver();
    // an operator edit of a launch field (the port)
    let text = BASE.replace("port=2\n", "port=22\n");
    t.s.apply_config(Arc::new(Config::parse(&text).unwrap()), &text);
    assert!(Arc::ptr_eq(&old, &a.driver()), "the driver that owns the surviving engine was replaced");
    assert_eq!(a.cfg().port, Some(2), "launch config of a possibly running engine must not change");
    // the next start first stops the old engine, then launches with the new config
    t.d["a"].set_fail_stop(false);
    t.s.ensure_hot("a", Priority::Interactive).await.unwrap();
    assert!(!Arc::ptr_eq(&old, &a.driver()), "the staged config never applied");
    assert_eq!(a.cfg().port, Some(22));
    assert!(!a.unconfirmed.load(Ordering::SeqCst));
    assert_eq!(a.state(), BackendState::Hot);
}

// ---- #9: a panic inside a transaction must not wedge the model -----------------------------------------------------------

#[tokio::test]
async fn panicking_transaction_releases_its_bookkeeping() {
    let t = rig().await;
    for _ in 0..2 {
        let r = t.s.ensure_hot("pan", Priority::Interactive).await;
        assert!(matches!(r, Err(SchedError::StartFailed(..))), "{r:?}");
        assert!(t.s.txns.lock().unwrap().is_empty(), "the dead transaction is still registered");
        assert_eq!(t.s.interactive_pending.load(Ordering::SeqCst), 0);
        assert!(!t.s.interactive_busy());
    }
    // other models are unaffected
    t.s.ensure_hot("a", Priority::Interactive).await.unwrap();
}
