//! Regression tests of the scheduler hardening pass 5 (review items 7, 9, 10, 11, 12 second half). Each one fails on the
//! code before the fix. Event-driven: waits poll for the event they need, no sleep decides an outcome.
use super::*;
use crate::drivers::Health;
use crate::drivers::mock::{EventLog, MockDriver};
use crate::hardware::{GpuStats, HardwareMonitor, MockMonitor};

const BASE: &str = r#"
[server]
listen="x"
admin_listen="y"
shutdown_drain_s = 1
[hardware]
backend="mock"
ram_safety_margin_mib = 10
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
[models.cpu]
tier="always_on_cpu"
driver="process"
command="x"
port=5
upstream_model="c"
autostart = true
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
[models.needgpu]
tier="gpu_exclusive"
driver="process"
command="x"
port=6
upstream_model="n"
ready_timeout_s = 1
min_free_mib = { gpu0 = 100 }
[models.needram]
tier="gpu_exclusive"
driver="process"
command="x"
port=7
upstream_model="n"
ready_timeout_s = 1
host_ram_mib = 100
[models.needhuge]
tier="gpu_exclusive"
driver="process"
command="x"
port=8
upstream_model="n"
ready_timeout_s = 1
host_ram_mib = 9223372036854775807
[models.depres]
tier="gpu_exclusive"
driver="process"
command="x"
port=9
upstream_model="d"
ready_timeout_s = 1
depends_on = ["res"]
[models.depcpu]
tier="gpu_exclusive"
driver="process"
command="x"
port=10
upstream_model="d"
ready_timeout_s = 1
depends_on = ["cpu"]
[models.one]
tier="gpu_exclusive"
driver="process"
command="x"
port=11
upstream_model="o"
ready_timeout_s = 1
max_concurrency = 1
[models.zero]
tier="gpu_exclusive"
driver="process"
command="x"
port=12
upstream_model="z"
ready_timeout_s = 1
max_concurrency = 0
"#;

/// A monitor whose every reading fails.
struct Broken;
impl HardwareMonitor for Broken {
    fn gpus(&self) -> anyhow::Result<Vec<GpuStats>> {
        anyhow::bail!("nvml gone")
    }
    fn mem_available_mib(&self) -> anyhow::Result<u64> {
        anyhow::bail!("meminfo gone")
    }
}

struct T {
    s: Arc<Scheduler>,
    log: EventLog,
    d: HashMap<String, Arc<MockDriver>>,
}

fn gpu(free: u64) -> GpuStats {
    GpuStats { index: 0, uuid: "U0".into(), total_mib: 10_000, used_mib: 10_000 - free, free_mib: free }
}

async fn rig_with(text: &str, hw: Arc<dyn HardwareMonitor>) -> T {
    let cfg = Arc::new(Config::parse(text).unwrap_or_else(|e| panic!("{e}")));
    let log: EventLog = Arc::new(Mutex::new(vec![]));
    let mut d = HashMap::new();
    let mut dd: HashMap<String, Arc<dyn RuntimeDriver>> = HashMap::new();
    for n in cfg.models.keys() {
        let m = Arc::new(MockDriver::new(n, "http://127.0.0.1:1/v1", log.clone()));
        d.insert(n.clone(), m.clone());
        dd.insert(n.clone(), m as Arc<dyn RuntimeDriver>);
    }
    let s = Scheduler::new(cfg, hw, dd, Arc::new(Default::default()));
    s.boot().await;
    T { s, log, d }
}

async fn rig() -> T {
    rig_with(BASE, Arc::new(MockMonitor::new(vec![gpu(5000)], 1 << 20))).await
}

impl T {
    fn count(&self, ev: &str) -> usize {
        self.log.lock().unwrap().iter().filter(|e| e.as_str() == ev).count()
    }
    fn pos(&self, ev: &str) -> Option<usize> {
        self.log.lock().unwrap().iter().position(|e| e.as_str() == ev)
    }
    async fn until(&self, what: &str, f: impl Fn(&T) -> bool) {
        for _ in 0..3000 {
            if f(self) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        panic!("timed out waiting for {what}: {:?}", self.log.lock().unwrap());
    }
}

// ---- #10: a requirement that cannot be measured is a failure ---------------------------------------------------------

#[tokio::test]
async fn unreadable_gpu_monitor_blocks_a_model_that_declares_a_gpu_requirement_only() {
    let t = rig_with(BASE, Arc::new(Broken)).await;
    let r = t.s.ensure_hot("needgpu", Priority::Interactive).await;
    assert!(matches!(r, Err(SchedError::Insufficient(_))), "{r:?}");
    assert_eq!(t.count("start:needgpu"), 0);
    // no declared requirement: the broken monitor is irrelevant
    t.s.ensure_hot("a", Priority::Interactive).await.unwrap();
}

#[tokio::test]
async fn configured_gpu_missing_from_the_measurement_is_insufficient() {
    let t = rig_with(BASE, Arc::new(MockMonitor::new(vec![], 1 << 20))).await; // U0 vanished
    let r = t.s.ensure_hot("needgpu", Priority::Interactive).await;
    assert!(matches!(&r, Err(SchedError::Insufficient(m)) if m.contains("not found")), "{r:?}");
    assert_eq!(t.count("start:needgpu"), 0);
}

#[tokio::test]
async fn unreadable_ram_budget_and_overflowing_sums_are_insufficient() {
    let t = rig_with(BASE, Arc::new(Broken)).await;
    let r = t.s.ensure_hot("needram", Priority::Interactive).await;
    assert!(matches!(&r, Err(SchedError::Insufficient(m)) if m.contains("monitoring")), "{r:?}");
    let t = rig().await;
    let r = t.s.ensure_hot("needhuge", Priority::Interactive).await;
    assert!(matches!(r, Err(SchedError::Insufficient(_))), "{r:?}");
    // sane requirements still pass
    t.s.ensure_hot("needram", Priority::Interactive).await.unwrap();
    t.s.ensure_hot("needgpu", Priority::Interactive).await.unwrap();
}

// ---- #12: a dependency that must hold GPU memory has to be Ready ------------------------------------------------------

#[tokio::test]
async fn unloaded_gpu_dependency_is_loaded_before_the_target_starts() {
    let t = rig().await;
    let res = t.s.bk("res");
    t.d["res"].set_caps(true, false, false);
    t.d["res"].unload().await.unwrap();
    res.set_state(BackendState::Unloaded);
    t.s.ensure_hot("depres", Priority::Interactive).await.unwrap();
    let (l, s) = (t.pos("load:res"), t.pos("start:depres"));
    assert!(l.is_some() && s.is_some() && l < s, "{:?}", t.log.lock().unwrap());
    assert_eq!(t.count("start:res"), 1, "the parked process is woken, not started a second time");
    assert_eq!(res.state(), BackendState::Hot);
}

#[tokio::test]
async fn sleeping_gpu_dependency_without_a_way_to_wake_it_fails_with_a_reason() {
    let t = rig().await;
    t.d["res"].set_sleeping(true); // health says Sleeping, nothing can wake it but a request
    let r = t.s.ensure_hot("depres", Priority::Interactive).await;
    assert!(matches!(&r, Err(SchedError::StartFailed(_, m)) if m.contains("sleeping")), "{r:?}");
    assert_eq!(t.count("start:depres"), 0);
}

#[tokio::test]
async fn parked_cpu_and_remote_dependencies_still_count_as_satisfied() {
    let t = rig().await;
    for n in ["cpu", "res"] {
        let b = t.s.bk(n);
        assert!(deps::satisfied(&Health::Ready, &b));
        assert!(deps::satisfied(&Health::Unloaded, &b) == (n == "cpu"));
        assert!(deps::satisfied(&Health::Sleeping, &b) == (n == "cpu"));
        assert!(!deps::satisfied(&Health::Down("x".into()), &b));
    }
    // a Sleeping CPU dependency does not hold the target back
    t.d["cpu"].set_sleeping(true);
    t.s.ensure_hot("depcpu", Priority::Interactive).await.unwrap();
}

// ---- #9: a failed resident restore keeps the exclusive target from starting -----------------------------------------------

#[tokio::test]
async fn failed_resident_restore_blocks_the_exclusive_target_and_stays_tracked() {
    let t = rig().await;
    t.s.ensure_hot("big", Priority::Interactive).await.unwrap(); // evicts the resident
    assert!(t.s.evicted.lock().unwrap().contains(&"res".to_string()));
    t.d["res"].set_fail_start(true);
    let r = t.s.ensure_hot("a", Priority::Interactive).await;
    assert!(r.is_err(), "{r:?}");
    assert_eq!(t.count("start:a"), 0, "the exclusive model started over a resident that did not come back");
    assert_eq!(t.count("start:res"), 2, "boot + exactly one restore attempt in the failed transaction");
    assert_eq!(*t.s.evicted.lock().unwrap(), vec!["res".to_string()], "the failed restore is tracked for retry");
    // the engine is fixed: the next transaction restores it first, then starts the target
    t.d["res"].set_fail_start(false);
    t.s.ensure_hot("a", Priority::Interactive).await.unwrap();
    assert!(t.s.evicted.lock().unwrap().is_empty());
    assert_eq!(t.s.bk("res").state(), BackendState::Hot);
    assert!(t.pos("start:a").is_some());
}

#[tokio::test]
async fn restore_retry_waits_for_a_resident_that_is_already_running() {
    let t = rig().await;
    t.s.ensure_hot("big", Priority::Interactive).await.unwrap();
    // the resident got started by someone else but is not healthy yet when the next restore runs
    t.s.bk("res").suppressed.store(false, Ordering::SeqCst);
    t.s.bk("res").driver().start().await.unwrap();
    t.s.bk("res").set_state(BackendState::Hot);
    let starts = t.count("start:res");
    t.s.ensure_hot("a", Priority::Interactive).await.unwrap();
    assert_eq!(t.count("start:res"), starts, "a running resident must not be restarted by a retry");
    assert!(t.s.evicted.lock().unwrap().is_empty());
}

// ---- #11: an explicit max_concurrency holds ordinary requests ---------------------------------------------------------------

#[tokio::test]
async fn ordinary_requests_respect_an_explicit_max_concurrency() {
    let t = rig().await;
    let w = Duration::from_millis(50);
    let (g1, _) = t.s.acquire("one", Priority::Interactive, false, w).await.unwrap();
    let r = t.s.acquire("one", Priority::Interactive, false, w).await;
    assert!(matches!(r, Err(SchedError::SlotsFull)), "second request got a slot on a 1-slot model");
    // a waiter gets the slot the moment it frees up (no timing involved)
    let s = t.s.clone();
    let waiter = tokio::spawn(async move { s.acquire("one", Priority::Interactive, false, Duration::from_secs(30)).await.map(|r| r.0) });
    tokio::task::yield_now().await;
    drop(g1);
    let g2 = waiter.await.unwrap().unwrap();
    assert_eq!(t.s.bk("one").in_flight(), 1);
    drop(g2);
    assert_eq!(t.s.bk("one").in_flight(), 0);
}

#[tokio::test]
async fn unset_or_zero_max_concurrency_means_no_limit_for_ordinary_requests() {
    let t = rig().await;
    for n in ["a", "zero"] {
        let mut gs = vec![];
        for _ in 0..4 {
            gs.push(t.s.acquire(n, Priority::Interactive, false, Duration::from_millis(10)).await.unwrap().0);
        }
        assert_eq!(t.s.bk(n).in_flight(), 4, "{n}");
        if n == "a" {
            // ride keeps its own rule: unset = 1 slot, and 4 requests are in flight
            let r = t.s.acquire(n, Priority::Interactive, true, Duration::from_millis(10)).await;
            assert!(matches!(r, Err(SchedError::SlotsFull)));
        }
    }
}

#[tokio::test]
async fn cold_requests_on_a_one_slot_model_do_not_hold_the_pool_for_their_claim_grace() {
    let t = rig().await;
    let w = Duration::from_millis(200);
    let (a, b, c) = tokio::join!(
        t.s.acquire("one", Priority::Interactive, false, w),
        t.s.acquire("one", Priority::Interactive, false, w),
        t.s.acquire("one", Priority::Interactive, false, w)
    );
    let rs = [a, b, c];
    assert_eq!(rs.iter().filter(|r| r.is_ok()).count(), 1);
    assert_eq!(rs.iter().filter(|r| matches!(r, Err(SchedError::SlotsFull))).count(), 2);
    assert_eq!(t.count("start:one"), 1);
}

// ---- #7: one model/driver snapshot per transaction ----------------------------------------------------------------------

fn changed(from: &str, model: &str, f: impl Fn(&str) -> String) -> String {
    // rewrite one model block of BASE (the block starts at `[models.<model>]` and ends at the next table)
    let head = format!("[models.{model}]\n");
    let i = from.find(&head).unwrap() + head.len();
    let end = from[i..].find("\n[").map_or(from.len(), |e| i + e + 1);
    format!("{}{}{}", &from[..i], f(&from[i..end]), &from[end..])
}

#[tokio::test]
async fn reload_during_a_transaction_is_staged_for_the_next_one() {
    let t = rig().await;
    // the factory builds the "new" driver of a changed model: it logs under another name
    let log = t.log.clone();
    t.s.set_driver_factory(Arc::new(move |_c, n, _m| Arc::new(MockDriver::new(&format!("{n}-new"), "http://127.0.0.1:1/v1", log.clone()))));
    t.s.ensure_hot("a", Priority::Interactive).await.unwrap();
    t.d["a"].arm_stop_gate(); // the victim's stop hangs: the transaction for b is mid-flight, b is still Stopped
    let s = t.s.clone();
    let req = tokio::spawn(async move { s.ensure_hot("b", Priority::Interactive).await });
    t.until("victim stop started", |t| t.count("stop:a") == 1).await;
    let new_text = changed(BASE, "b", |blk| blk.replace("port=3", "port=33"));
    let rep = t.s.apply_config(Arc::new(Config::parse(&new_text).unwrap()), &new_text);
    assert!(rep.applied);
    t.d["a"].release_stop();
    req.await.unwrap().unwrap();
    assert_eq!(t.count("start:b"), 1, "the transaction launched the config it planned with");
    assert_eq!(t.count("start:b-new"), 0, "a reload swapped the driver under the transaction");
    // the reload is not lost: b is stale and takes it at its next start
    let b = t.s.bk("b");
    assert_eq!(b.state(), BackendState::Hot);
    assert!(b.config_stale());
    assert_eq!(b.cfg().port, Some(3));
    t.s.stop_model("b").await.unwrap();
    t.s.ensure_hot("b", Priority::Interactive).await.unwrap();
    assert_eq!(t.count("start:b-new"), 1);
    assert_eq!(b.cfg().port, Some(33));
}

#[tokio::test]
async fn pending_launch_config_is_applied_before_the_resources_are_checked() {
    let t = rig().await;
    t.s.ensure_hot("b", Priority::Interactive).await.unwrap();
    // reload raises b's VRAM requirement while it runs: staged until its next start
    let new_text = changed(BASE, "b", |blk| format!("{blk}min_free_mib = {{ gpu0 = 9000 }}\n"));
    t.s.apply_config(Arc::new(Config::parse(&new_text).unwrap()), &new_text);
    assert!(t.s.bk("b").config_stale());
    t.s.ensure_hot("a", Priority::Interactive).await.unwrap(); // b leaves
    let r = t.s.ensure_hot("b", Priority::Interactive).await; // free VRAM is 5000
    assert!(matches!(r, Err(SchedError::Insufficient(_))), "planned and checked with the old requirement: {r:?}");
    assert_eq!(t.count("start:b"), 1);
}

/// A joiner that never claims a slot (a caller that only waits for the model to be Hot, or a requester that disconnected
/// after the result was published) must not make the finished transaction hold the pool for the whole claim grace (1.5 s):
/// the grace ends as soon as nobody is left inside `acquire`.
#[tokio::test]
async fn a_joiner_that_never_claims_does_not_hold_the_pool_for_the_claim_grace() {
    let t = rig().await;
    let s = t.s.clone();
    let waiter = tokio::spawn(async move { s.ensure_hot("a", Priority::Interactive).await });
    let g = t.s.acquire("a", Priority::Interactive, false, Duration::from_millis(200)).await;
    assert!(g.is_ok());
    waiter.await.unwrap().unwrap();
    let t0 = Instant::now();
    let pool = tokio::time::timeout(Duration::from_secs(5), t.s.pool.lock()).await.expect("pool never released");
    assert!(t0.elapsed() < Duration::from_millis(900), "the pool was held for the claim grace: {:?}", t0.elapsed());
    drop(pool);
}
