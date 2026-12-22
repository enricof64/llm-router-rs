//! Queued-transaction cancel: when the last requester of a transaction that has not acted yet goes away, the transaction is
//! cancelled; once a victim is being stopped it always runs to completion.
use super::*;
use crate::drivers::mock::{EventLog, MockDriver};
use crate::hardware::{GpuStats, MockMonitor};

const BASE: &str = r#"
[server]
listen="x"
admin_listen="y"
[hardware]
backend="mock"
[[hardware.gpus]]
id="gpu0"
uuid="U0"
[scheduler]
swap_ready_timeout_s = 5
drain_timeout_s = 2
vram_wait_s = 0
restart_backoff_ms = 20
[models.a]
tier="gpu_exclusive"
driver="process"
command="x"
port=2
upstream_model="a"
ready_timeout_s = 2
[models.b]
tier="gpu_exclusive"
driver="process"
command="x"
port=3
upstream_model="b"
ready_timeout_s = 2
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
    T { s, log, d }
}

async fn until(what: &str, mut f: impl FnMut() -> bool) {
    let t0 = Instant::now();
    while !f() {
        assert!(t0.elapsed() < Duration::from_secs(5), "timed out waiting for {what}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

fn count(t: &T, ev: &str) -> usize {
    t.log.lock().unwrap().iter().filter(|e| e.as_str() == ev).count()
}

fn spawn_hot(s: &Arc<Scheduler>, name: &'static str) -> tokio::task::JoinHandle<Result<u64, SchedError>> {
    let s = s.clone();
    tokio::spawn(async move { s.ensure_hot(name, Priority::Interactive).await })
}

#[tokio::test]
async fn last_requester_leaving_cancels_a_transaction_waiting_for_the_pool() {
    let t = rig().await;
    t.s.ensure_hot("a", Priority::Interactive).await.unwrap();
    let pool = t.s.pool.lock().await; // somebody else is mid-transaction
    let h = spawn_hot(&t.s, "b");
    until("b queued", || t.s.txns.lock().unwrap().contains_key("b")).await;
    assert_eq!(t.s.interactive_pending.load(Ordering::SeqCst), 1);
    h.abort();
    let _ = h.await;
    until("cancel", || t.s.txns_cancelled() == 1).await;
    assert!(t.s.txns.lock().unwrap().is_empty());
    assert_eq!(t.s.interactive_pending.load(Ordering::SeqCst), 0, "the pending count comes back down");
    drop(pool);
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!((count(&t, "stop:a"), count(&t, "start:b")), (0, 0), "nothing was touched: {:?}", t.log.lock().unwrap());
    assert_eq!(t.s.backend("a").unwrap().state(), BackendState::Hot);
    // the model can still be requested afterwards (a fresh transaction, no stale registry entry)
    t.s.ensure_hot("b", Priority::Interactive).await.unwrap();
    assert_eq!(t.s.backend("b").unwrap().state(), BackendState::Hot);
    assert_eq!(t.s.txns_cancelled(), 1);
}

#[tokio::test]
async fn a_transaction_with_another_requester_left_is_not_cancelled() {
    let t = rig().await;
    t.s.ensure_hot("a", Priority::Interactive).await.unwrap();
    let pool = t.s.pool.lock().await;
    let (h1, h2) = (spawn_hot(&t.s, "b"), spawn_hot(&t.s, "b"));
    until("b queued", || t.s.txns.lock().unwrap().contains_key("b")).await;
    tokio::time::sleep(Duration::from_millis(50)).await; // both joined
    h1.abort();
    let _ = h1.await;
    tokio::time::sleep(Duration::from_millis(250)).await; // several cancel polls
    assert_eq!(t.s.txns_cancelled(), 0);
    drop(pool);
    h2.await.unwrap().unwrap();
    assert_eq!(t.s.backend("b").unwrap().state(), BackendState::Hot);
    assert_eq!(t.s.txns_cancelled(), 0);
}

#[tokio::test]
async fn a_transaction_that_started_stopping_a_victim_is_never_cancelled() {
    let t = rig().await;
    t.s.ensure_hot("a", Priority::Interactive).await.unwrap();
    t.d["a"].arm_stop_gate();
    let h = spawn_hot(&t.s, "b");
    until("victim stop begun", || count(&t, "stop:a") == 1).await;
    h.abort();
    let _ = h.await;
    tokio::time::sleep(Duration::from_millis(250)).await;
    assert_eq!(t.s.txns_cancelled(), 0);
    assert!(t.s.txns.lock().unwrap().contains_key("b"), "the transaction is still running");
    t.d["a"].release_stop();
    until("b hot", || t.s.backend("b").unwrap().state() == BackendState::Hot).await;
    assert_eq!(t.s.txns_cancelled(), 0);
    until("registry empty", || t.s.txns.lock().unwrap().is_empty()).await;
}
