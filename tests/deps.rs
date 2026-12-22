//! Dependency health gating (ARCHITECTURE §3, §12): a target never starts before every `depends_on` entry reports Ready.
mod common;
use axum::{Json, Router, extract::State, routing::get};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use vram_router::config::Config;
use vram_router::drivers::RuntimeDriver;
use vram_router::drivers::mock::{EventLog, MockDriver};
use vram_router::drivers::remote::RemoteHttpDriver;
use vram_router::hardware::MockMonitor;
use vram_router::scheduler::{BackendState, Priority, SchedError, Scheduler};

/// Mock external service: `/health` answers 503 until `ready` is set, then 200 with `body`.
#[derive(Clone)]
struct Svc {
    ready: Arc<AtomicBool>,
    body: Arc<Mutex<serde_json::Value>>,
    probes: Arc<AtomicUsize>,
    log: EventLog,
}

async fn health(State(s): State<Svc>) -> axum::response::Response {
    use axum::response::IntoResponse;
    s.probes.fetch_add(1, Ordering::SeqCst);
    if s.ready.load(Ordering::SeqCst) {
        let mut l = s.log.lock().unwrap();
        if !l.iter().any(|e| e == "healthy:svc") {
            l.push("healthy:svc".into());
        }
        Json(s.body.lock().unwrap().clone()).into_response()
    } else {
        (axum::http::StatusCode::SERVICE_UNAVAILABLE, "loading").into_response()
    }
}

async fn serve_svc(log: EventLog) -> (Svc, String) {
    let s = Svc {
        ready: Default::default(),
        body: Arc::new(Mutex::new(serde_json::json!({"state": "ready"}))),
        probes: Default::default(),
        log,
    };
    let app = Router::new().route("/health", get(health)).with_state(s.clone());
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    (s, url)
}

fn base_cfg(svc_extra: &str, qwen_extra: &str, url: &str) -> String {
    format!(
        r#"
[server]
listen="x"
admin_listen="y"
[hardware]
backend="mock"
[[hardware.gpus]]
id="gpu0"
uuid="GPU-0"
[scheduler]
restore_order = ["embedder"]
[models.embedder]
tier="gpu_resident"
driver="process"
command="x"
port=1
upstream_model="bge"
autostart = true
[models.svc]
tier="remote"
driver="remote_http"
base_url="{url}/v1"
upstream_model="svc-up"
{svc_extra}
[models.qwen]
tier="gpu_exclusive"
driver="process"
command="x"
port=3
upstream_model="qwen-up"
depends_on = ["svc"]
{qwen_extra}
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

async fn sched(toml: &str, log: EventLog) -> Arc<Scheduler> {
    let cfg = Arc::new(Config::parse(toml).unwrap());
    let errs = cfg.validate();
    assert!(errs.is_empty(), "{errs:?}");
    let mut drivers: HashMap<String, Arc<dyn RuntimeDriver>> = HashMap::new();
    for (n, m) in &cfg.models {
        let d: Arc<dyn RuntimeDriver> = if m.tier == vram_router::config::Tier::Remote {
            Arc::new(RemoteHttpDriver::new(n, m))
        } else {
            Arc::new(MockDriver::new(n, "http://127.0.0.1:1/v1", log.clone()))
        };
        drivers.insert(n.clone(), d);
    }
    let hw = Arc::new(MockMonitor::new(vec![], 1_000_000));
    let s = Scheduler::new(cfg, hw, drivers, Arc::new(Default::default()));
    s.boot().await;
    s
}

fn pos(ev: &[String], s: &str) -> usize {
    ev.iter().position(|e| e == s).unwrap_or_else(|| panic!("{s} missing in {ev:?}"))
}

fn events(s: &Scheduler, kind: &str) -> Vec<vram_router::events::Event> {
    s.metrics.events().list(100, Some(kind))
}

/// Block until `/admin/status` shows `backend` waiting for something (event-driven: no guess about how long the pool
/// takes to free up after boot).
async fn until_waiting(s: &Scheduler, backend: &str) -> Instant {
    let t0 = Instant::now();
    loop {
        let st = s.status();
        let b = st["backends"].as_array().unwrap().iter().find(|b| b["name"] == backend).unwrap().clone();
        if b["waiting_for"].is_string() {
            return Instant::now();
        }
        assert!(t0.elapsed() < Duration::from_secs(20), "{backend} never waited");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[tokio::test]
async fn target_waits_for_slow_remote_dependency() {
    let log: EventLog = Default::default();
    let (svc, url) = serve_svc(log.clone()).await;
    let s = sched(&base_cfg("health_path = \"/health\"\nready_json = { state = \"ready\" }", "", &url), log.clone()).await;
    let s2 = s.clone();
    let h = tokio::spawn(async move { s2.ensure_hot("qwen", Priority::Interactive).await });
    let seen = until_waiting(&s, "qwen").await;
    let st = s.status();
    let q = st["backends"].as_array().unwrap().iter().find(|b| b["name"] == "qwen").unwrap().clone();
    assert_eq!(q["waiting_for"], "waiting for svc");
    assert_eq!(q["state"], "Stopped", "target must not be starting yet");
    assert!(!log.lock().unwrap().iter().any(|e| e == "start:qwen"));
    tokio::time::sleep(Duration::from_millis(600)).await;
    assert!(!log.lock().unwrap().iter().any(|e| e == "start:qwen"), "target started while the dependency was unhealthy");
    svc.ready.store(true, Ordering::SeqCst);
    h.await.unwrap().unwrap();
    assert!(seen.elapsed() >= Duration::from_millis(600));
    let ev = log.lock().unwrap().clone();
    assert!(pos(&ev, "healthy:svc") < pos(&ev, "start:qwen"), "{ev:?}");
    let w = events(&s, "dependency_wait");
    assert_eq!(w.len(), 1);
    assert_eq!(w[0].dependency.as_deref(), Some("svc"));
    assert_eq!(w[0].model.as_deref(), Some("qwen"));
    assert_eq!(w[0].ok, Some(true));
    assert!(w[0].total_ms.unwrap() >= 600);
    let st = s.status();
    assert!(st["backends"].as_array().unwrap().iter().all(|b| b["waiting_for"].is_null()));
}

#[tokio::test]
async fn timeout_fails_txn_restores_residents_and_never_starts_target() {
    let log: EventLog = Default::default();
    let (_svc, url) = serve_svc(log.clone()).await;
    let s = sched(&base_cfg("health_path = \"/health\"", "dependency_ready_timeout_s = 1", &url), log.clone()).await;
    // big evicts the resident embedder
    s.ensure_hot("big", Priority::Interactive).await.unwrap();
    assert!(s.is_suppressed("embedder"));
    let t0 = Instant::now();
    let err = s.ensure_hot("qwen", Priority::Interactive).await.unwrap_err();
    assert!(matches!(err, SchedError::DependencyUnhealthy(ref d, 1) if d == "svc"), "{err:?}");
    assert_eq!(err.to_string(), "dependency svc not healthy after 1 s");
    assert!(t0.elapsed() >= Duration::from_millis(900));
    let ev = log.lock().unwrap().clone();
    assert!(!ev.iter().any(|e| e == "start:qwen"), "{ev:?}");
    // the resident came back and is not suppressed
    assert_eq!(s.backend("embedder").unwrap().state(), BackendState::Hot);
    assert!(!s.is_suppressed("embedder"));
    assert_eq!(ev.iter().filter(|e| *e == "start:embedder").count(), 2);
    assert_eq!(s.backend("qwen").unwrap().state(), BackendState::Stopped);
    let w = events(&s, "dependency_wait");
    assert_eq!(w.len(), 1);
    assert_eq!(w[0].ok, Some(false));
    assert_eq!(events(&s, "swap_failed").len(), 1);
}

#[tokio::test]
async fn remote_without_health_path_passes_immediately() {
    let log: EventLog = Default::default();
    // nothing listens here: with no health_path there is no probe at all
    let s = sched(&base_cfg("", "", "http://127.0.0.1:1"), log.clone()).await;
    let t0 = Instant::now();
    s.ensure_hot("qwen", Priority::Interactive).await.unwrap();
    assert!(t0.elapsed() < Duration::from_secs(3));
    assert!(events(&s, "dependency_wait").is_empty());
}

#[tokio::test]
async fn already_healthy_dependency_records_no_wait() {
    let log: EventLog = Default::default();
    let (svc, url) = serve_svc(log.clone()).await;
    svc.ready.store(true, Ordering::SeqCst);
    let s = sched(&base_cfg("health_path = \"/health\"", "", &url), log.clone()).await;
    s.ensure_hot("qwen", Priority::Interactive).await.unwrap();
    assert!(svc.probes.load(Ordering::SeqCst) >= 1);
    assert!(events(&s, "dependency_wait").is_empty());
}

#[tokio::test]
async fn ready_json_must_match_not_just_http_200() {
    let log: EventLog = Default::default();
    let (svc, url) = serve_svc(log.clone()).await;
    *svc.body.lock().unwrap() = serde_json::json!({"loaded": false});
    svc.ready.store(true, Ordering::SeqCst); // HTTP 200 from the start, body says still loading
    let s = sched(&base_cfg("health_path = \"/health\"\nready_json = { loaded = true }", "", &url), log.clone()).await;
    let s2 = s.clone();
    let h = tokio::spawn(async move { s2.ensure_hot("qwen", Priority::Interactive).await });
    let seen = until_waiting(&s, "qwen").await;
    tokio::time::sleep(Duration::from_millis(600)).await;
    assert!(!log.lock().unwrap().iter().any(|e| e == "start:qwen"), "HTTP 200 alone must not count as ready");
    *svc.body.lock().unwrap() = serde_json::json!({"loaded": true, "extra": 1});
    h.await.unwrap().unwrap();
    assert!(seen.elapsed() >= Duration::from_millis(600));
    assert_eq!(events(&s, "dependency_wait").len(), 1);
}

#[tokio::test]
async fn restore_order_waits_for_remote_probe() {
    let log: EventLog = Default::default();
    let (svc, url) = serve_svc(log.clone()).await;
    // "svc" is first in restore_order: the embedder is only restored once the service answers
    let toml = base_cfg("health_path = \"/health\"", "", &url)
        .replace(r#"restore_order = ["embedder"]"#, r#"restore_order = ["svc", "embedder"]"#);
    let s = sched(&toml, log.clone()).await;
    s.ensure_hot("big", Priority::Interactive).await.unwrap();
    assert!(s.is_suppressed("embedder"));
    // qwen has no evict_all: its transaction restores the evicted residents first
    let s2 = s.clone();
    let h = tokio::spawn(async move { s2.ensure_hot("qwen", Priority::Interactive).await });
    let seen = until_waiting(&s, "svc").await;
    tokio::time::sleep(Duration::from_millis(600)).await;
    let n_embedder = log.lock().unwrap().iter().filter(|e| *e == "start:embedder").count();
    assert_eq!(n_embedder, 1, "embedder restored before the remote probe passed");
    svc.ready.store(true, Ordering::SeqCst);
    h.await.unwrap().unwrap();
    assert!(seen.elapsed() >= Duration::from_millis(600));
    let ev = log.lock().unwrap().clone();
    let last_embedder_start = ev.iter().rposition(|e| e == "start:embedder").unwrap();
    assert!(pos(&ev, "healthy:svc") < last_embedder_start, "{ev:?}");
    assert!(last_embedder_start < pos(&ev, "start:qwen"));
    assert!(!s.is_suppressed("embedder"));
}

#[test]
fn config_validation_of_the_new_fields() {
    let ok =
        base_cfg("health_path = \"/health\"\nhealth_timeout_s = 3\nready_json = { a = 1 }", "dependency_ready_timeout_s = 30", "http://h");
    assert!(Config::parse(&ok).unwrap().validate().is_empty());
    // defaults
    let c = Config::parse(&base_cfg("", "", "http://h")).unwrap();
    assert_eq!(c.models["svc"].health_timeout_s, 5);
    assert_eq!(c.models["qwen"].dependency_ready_timeout_s, None);
    assert_eq!(c.scheduler.dependency_ready_timeout_s, 180);
    let bad = |svc: &str, q: &str| Config::parse(&base_cfg(svc, q, "http://h")).unwrap().validate();
    assert!(bad("health_path = \"health\"", "").iter().any(|e| e.contains("must start with /")));
    assert!(bad("ready_json = { a = 1 }", "").iter().any(|e| e.contains("ready_json needs health_path")));
    assert!(bad("health_timeout_s = 0", "").iter().any(|e| e.contains("health_timeout_s")));
    assert!(bad("", "dependency_ready_timeout_s = 0").iter().any(|e| e.contains("dependency_ready_timeout_s")));
    let mut c = Config::parse(&base_cfg("", "", "http://h")).unwrap();
    c.scheduler.dependency_ready_timeout_s = 0;
    assert!(c.validate().iter().any(|e| e.contains("scheduler: dependency_ready_timeout_s")));
    let s = base_cfg("", "", "http://h").replace("[scheduler]", "[scheduler]\ndependency_ready_timeout_s = 9");
    assert_eq!(Config::parse(&s).unwrap().scheduler.dependency_ready_timeout_s, 9);
}
