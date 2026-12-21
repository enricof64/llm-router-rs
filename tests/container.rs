mod fake_docker;
use axum::{Json, Router, extract::State, routing::get};
use fake_docker::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use vram_router::config::{Config, Priority};
use vram_router::drivers::container::ContainerDriver;
use vram_router::drivers::mock::{EventLog, MockDriver};
use vram_router::drivers::{Health, RuntimeDriver};
use vram_router::hardware::{GpuStats, MockMonitor};
use vram_router::scheduler::Scheduler;

/// Mock engine: `/health` returns `{"loaded": <flag>}` (200 either way, like basalt).
async fn engine(loaded: Arc<AtomicBool>) -> String {
    async fn h(State(l): State<Arc<AtomicBool>>) -> Json<serde_json::Value> {
        Json(serde_json::json!({"loaded": l.load(Ordering::SeqCst)}))
    }
    let app = Router::new().route("/health", get(h)).with_state(loaded);
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    format!("http://{addr}/v1")
}

fn cfg_text(f: &Fake, base: &str) -> String {
    format!(
        r#"
[server]
listen="x"
admin_listen="y"
helper_socket="{sock}"
[hardware]
backend="mock"
safety_margin_mib = 100
[[hardware.gpus]]
id="gpu0"
uuid="GPU-0"
[scheduler]
drain_timeout_s = 5
vram_wait_s = 1
restart_backoff_ms = 30
restore_order = ["speech", "qwen"]

[models.speech]
tier="gpu_resident"
driver="container"
container="speech"
base_url="{base}"
health_path="/health"
ready_json = {{ loaded = true }}
ready_timeout_s = 10
upstream_model="speech-up"
reserved_vram_mib = {{ gpu0 = 1000 }}
autostart = true
[models.qwen]
tier="gpu_exclusive"
driver="process"
command="x"
port=3
upstream_model="qwen-up"
min_free_mib = {{ gpu0 = 5000 }}
[models.big]
tier="gpu_exclusive"
driver="process"
command="x"
port=5
upstream_model="big-up"
evict_all = true
allow_evict_resident = true
"#,
        sock = f.socket().display()
    )
}

fn driver(f: &Fake, base: &str) -> ContainerDriver {
    let cfg = Config::parse(&cfg_text(f, base)).unwrap();
    assert!(cfg.validate().is_empty(), "{:?}", cfg.validate());
    ContainerDriver::from_config(&cfg, "speech", &cfg.models["speech"])
}

fn state(f: &Fake) -> String {
    std::fs::read_to_string(f.dir.join("state/speech-engine")).unwrap_or_default().trim().to_string()
}

async fn rig() -> (Fake, Arc<AtomicBool>, String) {
    let f = Fake::new();
    let toml = f.helper_toml(&[("speech", "speech-engine")], "");
    spawn_helper(&f, &toml, None);
    f.set_state("speech-engine", "exited|");
    let loaded = Arc::new(AtomicBool::new(false));
    let base = engine(loaded.clone()).await;
    (f, loaded, base)
}

#[tokio::test]
async fn start_waits_for_engine_readiness_then_stop() {
    let (f, loaded, base) = rig().await;
    let d = driver(&f, &base);
    assert!(matches!(d.health().await, Health::Down(_)));
    let l2 = loaded.clone();
    let f2 = f.dir.clone();
    // the engine becomes ready only after the container is running and some time passed
    tokio::spawn(async move {
        loop {
            if std::fs::read_to_string(f2.join("state/speech-engine")).unwrap_or_default().starts_with("running") {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        tokio::time::sleep(Duration::from_millis(300)).await;
        l2.store(true, Ordering::SeqCst);
    });
    d.start().await.unwrap();
    assert!(loaded.load(Ordering::SeqCst), "start returned before the engine reported ready");
    assert_eq!(d.health().await, Health::Ready);
    assert_eq!(d.endpoint().base_url, base);
    d.stop().await.unwrap();
    assert!(state(&f).starts_with("exited"));
    assert!(matches!(d.health().await, Health::Down(_)));
    d.stop().await.unwrap(); // idempotent
}

#[tokio::test]
async fn start_fails_when_container_dies_before_ready() {
    let (f, _loaded, base) = rig().await;
    let d = Arc::new(driver(&f, &base));
    let d2 = d.clone();
    let h = tokio::spawn(async move { d2.start().await });
    tokio::time::sleep(Duration::from_millis(250)).await;
    f.set_state("speech-engine", "exited|"); // died while loading
    assert!(h.await.unwrap().is_err());
}

#[tokio::test]
async fn exited_fires_when_container_dies() {
    let (f, loaded, base) = rig().await;
    loaded.store(true, Ordering::SeqCst);
    let d = driver(&f, &base);
    d.start().await.unwrap();
    assert!(tokio::time::timeout(Duration::from_millis(600), d.exited()).await.is_err(), "reported exit while running");
    f.set_state("speech-engine", "exited|");
    let why = tokio::time::timeout(Duration::from_secs(5), d.exited()).await.expect("exit not detected");
    assert!(why.contains("exited"), "{why}");
}

#[tokio::test]
async fn evict_all_and_restore_through_the_scheduler() {
    let (f, loaded, base) = rig().await;
    loaded.store(true, Ordering::SeqCst);
    let cfg = Arc::new(Config::parse(&cfg_text(&f, &base)).unwrap());
    let log: EventLog = Arc::new(Mutex::new(vec![]));
    let mut drivers: HashMap<String, Arc<dyn RuntimeDriver>> = HashMap::new();
    for (n, m) in &cfg.models {
        let d: Arc<dyn RuntimeDriver> = if n == "speech" {
            Arc::new(ContainerDriver::from_config(&cfg, n, m))
        } else {
            Arc::new(MockDriver::new(n, "http://127.0.0.1:1/v1", log.clone()))
        };
        drivers.insert(n.clone(), d);
    }
    let hw = Arc::new(MockMonitor::new(
        vec![GpuStats { index: 0, uuid: "GPU-0".into(), total_mib: 16000, used_mib: 0, free_mib: 16000 }],
        1_000_000,
    ));
    let sched = Scheduler::new(cfg, hw, drivers, Arc::new(Default::default()));
    sched.boot().await;
    assert!(state(&f).starts_with("running"), "autostart resident not started via helper");
    sched.ensure_hot("qwen", Priority::Interactive).await.unwrap();
    assert!(state(&f).starts_with("running"), "ordinary swap must leave the resident alone");
    sched.ensure_hot("big", Priority::Interactive).await.unwrap();
    assert!(state(&f).starts_with("exited"), "evict_all must stop the external resident: {}", state(&f));
    sched.ensure_hot("qwen", Priority::Interactive).await.unwrap();
    assert!(state(&f).starts_with("running"), "resident not restored after evict_all");
    let argv = f.argv();
    assert_eq!(argv.iter().filter(|a| a.as_str() == "start speech-engine").count(), 2);
    assert_eq!(argv.iter().filter(|a| a.starts_with("stop -t")).count(), 1);
}

#[test]
fn container_config_validation() {
    let bad = r#"
[server]
listen="x"
admin_listen="y"
[hardware]
backend="mock"
[models.m]
tier="gpu_resident"
driver="container"
upstream_model="m"
"#;
    let errs = Config::parse(bad).unwrap().validate();
    assert_eq!(errs.len(), 3, "{errs:?}");
}
