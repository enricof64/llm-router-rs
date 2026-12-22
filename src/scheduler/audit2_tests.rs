//! Regression tests of the second review pass (sync_sleeping, hot reload bookkeeping, shutdown, join bound).
//! Each one fails on the code before the fix. No sleeps decide an outcome: waits poll for the event they need.
use super::*;
use crate::config::diff::{LAUNCH_FIELDS, launch_changed, model_fields_changed};
use crate::drivers::mock::{EventLog, MockDriver};
use crate::hardware::MockMonitor;

const BASE: &str = r#"
[server]
listen="x"
admin_listen="y"
shutdown_drain_s = 1
[hardware]
backend="mock"
safety_margin_mib = 100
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
reserved_vram_mib = { "0" = 1000 }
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
[models.sl]
tier="gpu_exclusive"
driver="process"
command="x"
port=4
upstream_model="sl"
ready_timeout_s = 1
health_timeout_s = 1
sleeping_json = { state = "sleeping" }
"#;

struct T {
    s: Arc<Scheduler>,
    d: HashMap<String, Arc<MockDriver>>,
}

async fn rig(text: &str) -> T {
    let cfg = Arc::new(Config::parse(text).unwrap());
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
    T { s, d }
}

async fn until(what: &str, f: impl Fn() -> bool) {
    for _ in 0..3000 {
        if f() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    panic!("timed out waiting for {what}");
}

// ---- #4a: a running backend keeps every launch field -----------------------------------------------------------------

#[test]
fn keep_launch_fields_covers_every_launch_field() {
    let cfg = Config::parse(BASE).unwrap();
    let cur = cfg.models["sl"].clone();
    let mut new = cur.clone();
    new.tier = Tier::GpuResident;
    new.driver = crate::config::DriverKind::Container;
    new.upstream_model = "x".into();
    new.command = Some("y".into());
    new.args = vec!["z".into()];
    new.env.insert("K".into(), "V".into());
    new.port = Some(99);
    new.gpus = vec!["9".into()];
    new.reserved_vram_mib.insert("0".into(), 1);
    new.min_free_mib.insert("0".into(), 1);
    new.host_ram_mib = 7;
    new.health_path = Some("/h".into());
    new.health_timeout_s = 77;
    new.ready_json = Some(Default::default());
    new.unloaded_json = Some(Default::default());
    new.sleeping_json = None;
    new.sleep_endpoints = Some(Default::default());
    new.sleep_idle_s = 5;
    new.checkpoint_bin = Some("cp".into());
    new.container = Some("c".into());
    new.helper_socket = Some("/s".into());
    new.base_url = Some("http://u".into());
    new.api_key_env = Some("E".into());
    let changed = model_fields_changed(&cur, &new);
    for f in LAUNCH_FIELDS {
        assert!(changed.iter().any(|c| c == f), "test does not change launch field `{f}`");
    }
    let mut eff = new.clone();
    reload::keep_launch_fields(&mut eff, &cur);
    assert!(!launch_changed(&eff, &cur), "launch fields leaked into a running backend: {:?}", model_fields_changed(&eff, &cur));
}

// ---- #4b: the VRAM reserve follows the resident set on reload --------------------------------------------------------

#[tokio::test]
async fn reload_keeps_vram_reserve_in_step_with_the_resident_set() {
    let t = rig(BASE).await;
    t.s.recompute_reserve();
    assert_eq!(t.s.reserve.load(Ordering::Relaxed), 1100);
    // a new resident counts at once, without waiting for the next swap
    let log: EventLog = Arc::new(Mutex::new(vec![]));
    t.s.set_driver_factory(Arc::new(move |_, n, _| {
        Arc::new(MockDriver::new(n, "http://127.0.0.1:1/v1", log.clone())) as Arc<dyn RuntimeDriver>
    }));
    let more = format!(
        "{BASE}\n[models.res2]\ntier=\"gpu_resident\"\ndriver=\"process\"\ncommand=\"x\"\nport=8\nupstream_model=\"r2\"\nreserved_vram_mib = {{ \"0\" = 500 }}\n"
    );
    t.s.apply_config(Arc::new(Config::parse(&more).unwrap()), &more);
    assert_eq!(t.s.reserve.load(Ordering::Relaxed), 1600);
    // a resident removed live stops counting once it is down
    let mut cfg = Config::parse(BASE).unwrap();
    cfg.models.remove("res");
    t.s.apply_config(Arc::new(cfg), BASE);
    until("removed resident stopped", || t.s.bk("res").state() == BackendState::Stopped).await;
    until("reserve recomputed", || t.s.reserve.load(Ordering::Relaxed) == 100).await;
}

// ---- #2: sync_sleeping ----------------------------------------------------------------------------------------------

async fn hot_sl() -> T {
    let t = rig(BASE).await;
    t.s.start_model("sl").await.unwrap();
    drop(t.s.pool.lock().await); // the finished transaction holds the pool for its claim grace: wait it out
    t
}

#[tokio::test]
async fn sync_sleeping_probe_is_time_bounded() {
    let t = hot_sl().await;
    t.d["sl"].set_health_delay(Duration::from_secs(30)); // a probe that never answers
    let r = tokio::time::timeout(Duration::from_secs(10), t.s.sync_sleeping()).await;
    assert!(r.is_ok(), "sync_sleeping hung on an unresponsive probe");
    assert_eq!(t.s.bk("sl").state(), BackendState::Hot);
}

#[tokio::test]
async fn sync_sleeping_never_changes_state_while_a_transaction_holds_the_pool() {
    let t = hot_sl().await;
    let b = t.s.bk("sl");
    t.d["sl"].set_sleeping(true);
    let pool = t.s.pool.lock().await;
    t.s.sync_sleeping().await;
    assert_eq!(b.state(), BackendState::Hot, "Hot -> Sleeping committed without the pool");
    drop(pool);
    t.s.sync_sleeping().await;
    assert_eq!(b.state(), BackendState::Sleeping);
    // and back: an engine that woke up on its own is recorded as Hot, again only under the pool
    t.d["sl"].set_sleeping(false);
    let pool = t.s.pool.lock().await;
    t.s.sync_sleeping().await;
    assert_eq!(b.state(), BackendState::Sleeping, "Sleeping -> Hot committed without the pool");
    drop(pool);
    t.s.sync_sleeping().await;
    assert_eq!(b.state(), BackendState::Hot);
}

// ---- #11: shutdown and the joiner bound -----------------------------------------------------------------------------

#[tokio::test]
async fn shutdown_drains_stuck_backends_side_by_side_under_one_deadline() {
    let t = rig(BASE).await;
    t.s.start_model("a").await.unwrap();
    drop(t.s.pool.lock().await);
    // three backends, each with a request that never finishes: sequential drains would take 3 x shutdown_drain_s (1 s)
    let busy: Vec<_> = ["res", "cpu", "a"].iter().map(|n| t.s.bk(n).try_admit(false)).collect();
    assert!(busy.iter().all(|a| matches!(a, Admit::Admitted(_))));
    let t0 = Instant::now();
    t.s.shutdown().await;
    let took = t0.elapsed();
    assert!(took < Duration::from_millis(2200), "shutdown took {took:?}: drains ran one after the other");
    assert!(took >= Duration::from_millis(900), "shutdown did not wait for the drain deadline: {took:?}");
    for n in ["res", "cpu", "a"] {
        assert_eq!(t.s.bk(n).state(), BackendState::Stopped, "{n}");
    }
}

#[tokio::test]
async fn joiner_bound_counts_only_residents_that_a_transaction_can_restore() {
    let t = rig(BASE).await;
    // pool 2 s + drain 1 s + vram 0 + b (1 + 5) + the resident restart (1 + 5 + 1 s wait); `cpu` is never evicted: not counted
    assert_eq!(t.s.txn_wait_bound(&t.s.bk("b")), Duration::from_secs(2 + 1 + 6 + 7));
}
