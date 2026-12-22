//! Regression tests of the scheduler hardening pass (each one fails on the code before the fix). Interleavings are built
//! deterministically: the test plays "the earlier transaction" by holding the pool itself, so no sleeps decide an outcome.
use super::*;
use crate::drivers::mock::{EventLog, MockDriver};
use crate::hardware::MockMonitor;

const BASE: &str = r#"
[server]
listen="x"
admin_listen="y"
shutdown_drain_s = 1
[hardware]
backend="mock"
[scheduler]
swap_ready_timeout_s = 1
drain_timeout_s = 1
vram_wait_s = 0
restart_backoff_ms = 20
SCHED_EXTRA
[models.res]
tier="gpu_resident"
driver="process"
command="x"
port=1
upstream_model="r"
autostart = true
ready_timeout_s = 1
[models.a]
tier="gpu_exclusive"
driver="process"
command="x"
port=2
upstream_model="a"
health_timeout_s = 1
ready_timeout_s = 1
[models.b]
tier="gpu_exclusive"
driver="process"
command="x"
port=3
upstream_model="b"
ready_timeout_s = 1
[models.dep]
tier="gpu_exclusive"
driver="process"
command="x"
port=4
upstream_model="dep"
ready_timeout_s = 1
depends_on = ["res"]
dependency_ready_timeout_s = 1
"#;

struct T {
    s: Arc<Scheduler>,
    log: EventLog,
    d: HashMap<String, Arc<MockDriver>>,
}

async fn rig(sched_extra: &str) -> T {
    let cfg = Arc::new(Config::parse(&BASE.replace("SCHED_EXTRA", sched_extra)).unwrap());
    let log: EventLog = Arc::new(Mutex::new(vec![]));
    let mut d = HashMap::new();
    let mut dd: HashMap<String, Arc<dyn RuntimeDriver>> = HashMap::new();
    for n in cfg.models.keys() {
        let m = Arc::new(MockDriver::new(n, "http://127.0.0.1:1/v1", log.clone()));
        d.insert(n.clone(), m.clone());
        dd.insert(n.clone(), m as Arc<dyn RuntimeDriver>);
    }
    let s = Scheduler::new(cfg, Arc::new(MockMonitor::new(vec![], 1 << 20)), dd, Arc::new(Default::default()));
    s.boot().await;
    T { s, log, d }
}

impl T {
    fn count(&self, ev: &str) -> usize {
        self.log.lock().unwrap().iter().filter(|e| e.as_str() == ev).count()
    }
    /// Wait until the transaction of `name` exists (it is then queued on, or running under, the pool).
    async fn txn_queued(&self, name: &str) {
        for _ in 0..2000 {
            if self.s.txns.lock().unwrap().contains_key(name) {
                tokio::task::yield_now().await;
                return;
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        panic!("transaction for {name} never appeared");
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

// ---- B: the transaction revalidates under the pool ------------------------------------------------------------------

#[tokio::test]
async fn queued_resident_transaction_does_not_start_after_it_was_suppressed() {
    let t = rig("").await;
    t.s.stop_model("res").await.unwrap();
    let pool = t.s.pool.lock().await; // the earlier (evict_all) transaction
    let s = t.s.clone();
    let req = tokio::spawn(async move { s.ensure_hot("res", Priority::Interactive).await });
    t.txn_queued("res").await;
    t.s.bk("res").suppressed.store(true, Ordering::SeqCst); // ...which evicted the resident meanwhile
    drop(pool);
    assert!(matches!(req.await.unwrap(), Err(SchedError::ResidentEvicted(_))));
    assert_eq!(t.count("start:res"), 1, "only the boot start");
    assert_eq!(t.s.bk("res").state(), BackendState::Stopped);
}

#[tokio::test]
async fn queued_transaction_does_not_start_a_model_removed_meanwhile() {
    let t = rig("").await;
    let pool = t.s.pool.lock().await;
    let s = t.s.clone();
    let req = tokio::spawn(async move { s.ensure_hot("a", Priority::Interactive).await });
    t.txn_queued("a").await;
    t.s.bk("a").reload.removed.store(true, Ordering::SeqCst);
    drop(pool);
    assert!(matches!(req.await.unwrap(), Err(SchedError::Unknown(_))));
    assert_eq!(t.count("start:a"), 0);
}

#[tokio::test]
async fn queued_transaction_honours_test_mode_turned_on_meanwhile_but_not_for_the_operator() {
    let t = rig("").await;
    let pool = t.s.pool.lock().await;
    let s = t.s.clone();
    let req = tokio::spawn(async move { s.ensure_hot("a", Priority::Interactive).await });
    t.txn_queued("a").await;
    t.s.test_mode_enable(Some(60), "bench", "tester").unwrap();
    drop(pool);
    assert!(matches!(req.await.unwrap(), Err(SchedError::TestMode)));
    assert_eq!(t.count("start:a"), 0);
    // an explicit operator start still works while test mode is on
    t.s.start_model("a").await.unwrap();
    assert_eq!(t.count("start:a"), 1);
}

// ---- C: crash cleanup runs under the pool, on the observed driver --------------------------------------------------

#[tokio::test]
async fn crash_cleanup_cannot_kill_the_replacement_started_by_an_immediate_request() {
    let t = rig("").await;
    t.s.start_model("a").await.unwrap();
    let a = t.s.bk("a");
    t.d["a"].arm_stop_gate(); // the cleanup stop hangs until released
    t.d["a"].crash();
    t.until("crash cleanup started", |t| t.count("stop:a") == 1).await;
    // not restartable (and not replaceable by a reload) until the cleanup finished
    assert_eq!(a.state(), BackendState::Stopping);
    let s = t.s.clone();
    let req = tokio::spawn(async move { s.ensure_hot("a", Priority::Interactive).await });
    // give a (wrong) concurrent start every chance to happen
    tokio::time::sleep(Duration::from_millis(100)).await;
    t.d["a"].release_stop();
    req.await.unwrap().unwrap();
    assert_eq!(a.state(), BackendState::Hot);
    assert!(t.d["a"].is_up(), "the replacement process was killed by the old generation's cleanup");
    assert_eq!(t.count("start:a"), 2);
    assert_eq!(t.count("stop:a"), 1, "exactly one stop: the cleanup of the crashed process");
}

// ---- D: shutdown ---------------------------------------------------------------------------------------------------

#[tokio::test]
async fn transaction_queued_during_shutdown_never_starts_a_backend() {
    let t = rig("").await;
    let pool = t.s.pool.lock().await;
    let s = t.s.clone();
    let req = tokio::spawn(async move { s.ensure_hot("a", Priority::Interactive).await });
    t.txn_queued("a").await;
    let s = t.s.clone();
    let sd = tokio::spawn(async move { s.shutdown().await });
    t.until("shutdown flag", |t| t.s.shutting_down.load(Ordering::SeqCst)).await;
    drop(pool);
    sd.await.unwrap();
    assert!(req.await.unwrap().is_err());
    assert_eq!(t.count("start:a"), 0);
    assert_eq!(t.s.bk("a").state(), BackendState::Stopped);
    assert_eq!(t.s.bk("res").state(), BackendState::Stopped);
    // and nothing new starts after shutdown either
    assert!(t.s.ensure_hot("b", Priority::Interactive).await.is_err());
    assert_eq!(t.count("start:b"), 0);
}

#[tokio::test]
async fn crash_restart_is_not_attempted_during_shutdown() {
    let t = rig("").await;
    // shutdown has to wait 1 s for this in-flight request: a long window in which a restart could sneak in
    t.s.start_model("a").await.unwrap();
    drop(t.s.pool.lock().await); // the finished transaction holds the pool for its claim grace: wait it out
    let _busy = t.s.bk("a").try_admit(false);
    t.d["res"].arm_stop_gate();
    t.d["res"].crash();
    t.until("cleanup started", |t| t.count("stop:res") == 1).await;
    let s = t.s.clone();
    let sd = tokio::spawn(async move { s.shutdown().await });
    t.until("shutdown flag", |t| t.s.shutting_down.load(Ordering::SeqCst)).await;
    t.d["res"].release_stop();
    tokio::time::sleep(Duration::from_millis(200)).await; // well over the 20 ms restart backoff
    assert_eq!(t.count("start:res"), 1, "the resident was restarted while shutting down");
    sd.await.unwrap();
    assert_eq!(t.count("start:res"), 1);
    assert_eq!(t.s.bk("res").state(), BackendState::Stopped);
}

// ---- E: bounded waits ----------------------------------------------------------------------------------------------

#[tokio::test]
async fn pool_acquisition_is_bounded() {
    let t = rig("").await; // swap_ready_timeout_s = 1 -> 2 s
    let _pool = t.s.pool.lock().await; // a stuck holder
    let r = tokio::time::timeout(Duration::from_secs(10), t.s.ensure_hot("a", Priority::Interactive)).await;
    assert!(matches!(r, Ok(Err(SchedError::PoolBusy))), "{r:?}");
    assert_eq!(t.count("start:a"), 0);
    assert!(matches!(t.s.stop_model("res").await, Err(SchedError::PoolBusy)));
}

#[tokio::test]
async fn joiner_wait_for_a_stuck_transaction_is_bounded_and_the_bound_covers_a_slow_cold_start() {
    let t = rig("dependency_ready_timeout_s = 1").await;
    t.s.start_model("a").await.unwrap();
    // pool 2 s + drain 1 s + b (1 + 5 s) + the resident restart (1 + 5 s + 1 s dependency wait) = 16 s
    let bound = t.s.txn_wait_bound(&t.s.bk("b"));
    assert_eq!(bound, Duration::from_secs(16));
    // a target with a dependency adds that dependency's start and wait: a healthy slow start always fits
    assert_eq!(t.s.txn_wait_bound(&t.s.bk("dep")), Duration::from_secs(2 + 1 + 6 + (6 + 1) + (6 + 1)));
    // the victim's stop never returns: the transaction for b is stuck, its joiner must give up with `pool_busy`
    t.d["a"].arm_stop_gate();
    let r = tokio::time::timeout(Duration::from_secs(25), t.s.ensure_hot("b", Priority::Interactive)).await;
    assert!(matches!(r, Ok(Err(SchedError::PoolBusy))), "{r:?}");
}

// ---- F: a removed backend admits nothing --------------------------------------------------------------------------

#[tokio::test]
async fn removed_backend_refuses_every_admission_path() {
    let t = rig("").await;
    let res = t.s.bk("res");
    assert!(matches!(res.try_admit(false), Admit::Admitted(_)));
    res.reload.removed.store(true, Ordering::SeqCst);
    assert!(matches!(res.try_admit(false), Admit::NotHot));
    assert!(matches!(res.try_admit(true), Admit::NotHot));
    assert!(matches!(res.admit_wait(true, Duration::from_millis(50)).await, Admit::NotHot));
    // even though it is still Hot: the fast return of ensure_hot must not hand out a removed backend
    assert_eq!(res.state(), BackendState::Hot);
    assert!(matches!(t.s.ensure_hot("res", Priority::Interactive).await, Err(SchedError::Unknown(_))));
}

// ---- G: a failed stop is not a successful eviction ----------------------------------------------------------------

#[tokio::test]
async fn failed_stop_aborts_the_swap_and_keeps_the_victim_visible() {
    let t = rig("").await;
    t.s.start_model("a").await.unwrap();
    t.d["a"].set_fail_stop(true);
    let r = t.s.start_model("b").await;
    assert!(matches!(r, Err(SchedError::StopFailed(..))), "{r:?}");
    assert_eq!(t.count("start:b"), 0, "b was launched over an engine that may still hold VRAM");
    let a = t.s.bk("a");
    assert_eq!(a.state(), BackendState::Failed);
    assert!(a.last_error.lock().unwrap().as_deref().unwrap().contains("stop failed"));
    assert_eq!(t.s.plan_preview("b").unwrap().victims, vec!["a"], "a must stay visible to victim selection");
    // the operator stop reports the failure too and does not record Stopped
    assert!(matches!(t.s.stop_model("a").await, Err(SchedError::StopFailed(..))));
    assert_eq!(a.state(), BackendState::Failed);
    // once the stop works the swap goes through
    t.d["a"].set_fail_stop(false);
    t.s.start_model("b").await.unwrap();
    assert_eq!(a.state(), BackendState::Stopped);
    assert_eq!(t.s.bk("b").state(), BackendState::Hot);
}

// ---- H: dependency deadline ---------------------------------------------------------------------------------------

#[tokio::test]
async fn dependency_probe_cannot_run_past_the_deadline() {
    let t = rig("").await;
    t.d["res"].set_health_delay(Duration::from_millis(2500)); // answers Ready, but after the 1 s deadline
    let r = t.s.start_model("dep").await;
    assert!(matches!(r, Err(SchedError::DependencyUnhealthy(..))), "{r:?}");
    assert_eq!(t.count("start:dep"), 0);
}

// ---- I: hang detection --------------------------------------------------------------------------------------------

fn unhealthy_of(s: &Scheduler, m: &str) -> bool {
    let st = s.status();
    st["backends"].as_array().unwrap().iter().find(|b| b["name"] == m).unwrap()["unhealthy"].as_bool().unwrap()
}

#[tokio::test]
async fn hung_backend_is_flagged_after_n_failures_and_never_restarted() {
    let t = rig("health_probe_failures = 3").await;
    t.s.start_model("a").await.unwrap();
    let ev = || t.s.metrics.events().list(10, Some("unhealthy"));
    t.d["a"].set_unresponsive(true);
    t.s.health_probe_pass().await;
    t.s.health_probe_pass().await;
    assert!(!unhealthy_of(&t.s, "a") && ev().is_empty());
    t.s.health_probe_pass().await;
    assert!(unhealthy_of(&t.s, "a"));
    assert!(t.s.metrics.render(&t.s).contains("vram_router_backend_unhealthy{model=\"a\"} 1"));
    let e = ev();
    assert_eq!(e.len(), 1);
    assert_eq!(e[0].ok, Some(false));
    t.s.health_probe_pass().await;
    assert_eq!(ev().len(), 1, "one event per episode");
    // alert only: the backend was neither stopped nor restarted
    assert_eq!(t.s.bk("a").state(), BackendState::Hot);
    assert_eq!((t.count("stop:a"), t.count("start:a")), (0, 1));
    // recovery clears everything
    t.d["a"].set_unresponsive(false);
    t.s.health_probe_pass().await;
    assert!(!unhealthy_of(&t.s, "a"));
    assert!(t.s.metrics.render(&t.s).contains("vram_router_backend_unhealthy{model=\"a\"} 0"));
    let e = ev();
    assert_eq!(e.len(), 2);
    assert_eq!(e[0].ok, Some(true));
}

#[tokio::test]
async fn hang_detection_skips_test_mode_and_transitions_and_needs_consecutive_failures() {
    let t = rig("health_probe_failures = 2").await;
    t.s.start_model("a").await.unwrap();
    let a = t.s.bk("a");
    t.d["a"].set_unresponsive(true);
    // not consecutive: a good probe in between resets the count
    t.s.health_probe_pass().await;
    t.d["a"].set_unresponsive(false);
    t.s.health_probe_pass().await;
    t.d["a"].set_unresponsive(true);
    t.s.health_probe_pass().await;
    assert!(!unhealthy_of(&t.s, "a"));
    // test mode: no probing at all
    t.s.test_mode_enable(Some(60), "bench", "tester").unwrap();
    for _ in 0..4 {
        t.s.health_probe_pass().await;
    }
    assert!(!unhealthy_of(&t.s, "a"));
    t.s.test_mode_disable("tester");
    // a backend in a transition is not probed
    a.set_state(BackendState::Draining);
    for _ in 0..4 {
        t.s.health_probe_pass().await;
    }
    assert!(!unhealthy_of(&t.s, "a"));
    a.set_state(BackendState::Hot);
    t.s.health_probe_pass().await;
    t.s.health_probe_pass().await;
    assert!(unhealthy_of(&t.s, "a"));
    // leaving Hot ends the verdict
    a.set_state(BackendState::Stopped);
    t.s.health_probe_pass().await;
    assert!(!unhealthy_of(&t.s, "a"));
}

#[tokio::test]
async fn probes_are_time_bounded_and_do_not_hold_the_pool() {
    let t = rig("health_probe_failures = 1").await;
    t.s.start_model("a").await.unwrap();
    t.d["a"].set_health_delay(Duration::from_secs(30)); // a probe that never answers
    let pool = t.s.pool.lock().await; // the pool is held elsewhere: probing must not care
    let t0 = Instant::now();
    t.s.health_probe_pass().await;
    drop(pool);
    assert!(t0.elapsed() < Duration::from_secs(5), "{:?}", t0.elapsed());
    assert!(unhealthy_of(&t.s, "a"), "a timed-out probe counts as a failure");
}

#[tokio::test]
async fn housekeeping_probes_on_its_interval_and_zero_turns_it_off() {
    let on = rig("health_probe_interval_s = 1\nhealth_probe_failures = 1").await;
    on.s.start_model("a").await.unwrap();
    on.d["a"].set_unresponsive(true);
    on.s.housekeeping_pass().await;
    assert!(unhealthy_of(&on.s, "a"));
    let off = rig("health_probe_interval_s = 0\nhealth_probe_failures = 1").await;
    off.s.start_model("a").await.unwrap();
    off.d["a"].set_unresponsive(true);
    for _ in 0..3 {
        off.s.housekeeping_pass().await;
    }
    assert!(!unhealthy_of(&off.s, "a"));
}

// ---- C (reload half): a crashed backend whose cleanup is pending keeps its driver --------------------------------------

#[tokio::test]
async fn reload_cannot_replace_the_driver_of_a_backend_whose_crash_cleanup_is_pending() {
    let t = rig("").await;
    t.s.start_model("a").await.unwrap();
    let a = t.s.bk("a");
    let old = a.driver();
    let made: Arc<Mutex<Vec<Arc<MockDriver>>>> = Default::default();
    let (m2, log) = (made.clone(), t.log.clone());
    t.s.set_driver_factory(Arc::new(move |_c, n, _m| {
        let d = Arc::new(MockDriver::new(n, "http://127.0.0.1:1/v1", log.clone()));
        m2.lock().unwrap().push(d.clone());
        d as Arc<dyn RuntimeDriver>
    }));
    t.d["a"].arm_stop_gate();
    t.d["a"].crash();
    t.until("cleanup started", |t| t.count("stop:a") == 1).await;
    // a launch field of `a` changes while the old process' cleanup is still running
    let text = BASE.replace("SCHED_EXTRA", "").replace("port=2", "port=22");
    t.s.apply_config(Arc::new(Config::parse(&text).unwrap()), &text);
    assert!(Arc::ptr_eq(&a.driver(), &old), "reload replaced the driver while its crash cleanup was pending");
    assert!(made.lock().unwrap().is_empty());
    assert_eq!(a.cfg().port, Some(2), "launch fields are staged, not applied, while the old process may still run");
    t.d["a"].release_stop();
    t.until("cleanup finished", |_| a.state() == BackendState::Failed).await;
    // the next start applies the staged config on a fresh driver; the old process was stopped exactly once
    t.s.ensure_hot("a", Priority::Interactive).await.unwrap();
    assert_eq!(a.cfg().port, Some(22));
    assert_eq!(made.lock().unwrap().len(), 1);
    assert_eq!(t.count("stop:a"), 1);
    assert!(made.lock().unwrap()[0].is_up());
}
