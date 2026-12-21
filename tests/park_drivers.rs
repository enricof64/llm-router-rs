//! CapyFlashDriver against a mock HTTP engine, CudaCheckpointDriver against a fake `cuda-checkpoint` script.
use axum::{
    Json, Router,
    extract::State,
    http::StatusCode,
    routing::{get, post},
};
use std::collections::VecDeque;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use vram_router::config::{Config, Model};
use vram_router::drivers::capy_flash::CapyFlashDriver;
use vram_router::drivers::cuda_checkpoint::CudaCheckpointDriver;
use vram_router::drivers::{DriverError, Health, RuntimeDriver};

fn model(driver: &str, extra: &str) -> Model {
    Config::parse(&format!(
        r#"
[server]
listen="x"
admin_listen="y"
[hardware]
backend="mock"
[models.m]
tier="gpu_exclusive"
driver="{driver}"
command="sleep"
args=["30"]
upstream_model="m"
{extra}
"#
    ))
    .unwrap()
    .models
    .remove("m")
    .unwrap()
}

// ---------------------------------------------------------------- capy-flash

#[derive(Clone, Default)]
struct Engine {
    state: Arc<Mutex<&'static str>>,
    unload_codes: Arc<Mutex<VecDeque<u16>>>,
    load_codes: Arc<Mutex<VecDeque<u16>>>,
    posts: Arc<Mutex<Vec<&'static str>>>,
}

async fn engine() -> (Engine, u16) {
    let e = Engine { state: Arc::new(Mutex::new("ready")), ..Default::default() };
    async fn health(State(e): State<Engine>) -> Json<serde_json::Value> {
        Json(serde_json::json!({"state": *e.state.lock().unwrap()}))
    }
    async fn act(e: &Engine, name: &'static str, codes: &Mutex<VecDeque<u16>>, next: &'static str) -> StatusCode {
        e.posts.lock().unwrap().push(name);
        let c = codes.lock().unwrap().pop_front().unwrap_or(200);
        if c == 200 {
            *e.state.lock().unwrap() = next;
        }
        StatusCode::from_u16(c).unwrap()
    }
    async fn unload(State(e): State<Engine>) -> StatusCode {
        act(&e, "unload", &e.unload_codes.clone(), "unloaded").await
    }
    async fn load(State(e): State<Engine>) -> StatusCode {
        act(&e, "load", &e.load_codes.clone(), "ready").await
    }
    let app = Router::new().route("/health", get(health)).route("/unload", post(unload)).route("/load", post(load)).with_state(e.clone());
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = l.local_addr().unwrap().port();
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    (e, port)
}

fn capy(port: u16) -> CapyFlashDriver {
    let m = model(
        "capy_flash",
        &format!(
            "port={port}\nhealth_path=\"/health\"\nready_json={{state=\"ready\"}}\nunloaded_json={{state=\"unloaded\"}}\npark_timeout_s=2\nready_timeout_s=5"
        ),
    );
    CapyFlashDriver::new("m", &m, Arc::new(AtomicU64::new(0)))
}

#[tokio::test]
async fn capy_flash_unload_and_load_keep_the_process() {
    let (e, port) = engine().await;
    let d = capy(port);
    assert!(d.capabilities().unload && !d.capabilities().checkpoint);
    d.start().await.unwrap();
    assert_eq!(d.health().await, Health::Ready);
    d.unload().await.unwrap();
    assert_eq!(d.health().await, Health::Unloaded);
    assert!(tokio::time::timeout(Duration::from_millis(300), d.exited()).await.is_err(), "unload must not kill the process");
    d.load().await.unwrap();
    assert_eq!(d.health().await, Health::Ready);
    assert_eq!(*e.posts.lock().unwrap(), vec!["unload", "load"]);
    // Loading is its own state, Down is the process gone
    *e.state.lock().unwrap() = "loading";
    assert_eq!(d.health().await, Health::Loading);
    d.stop().await.unwrap();
    assert!(matches!(d.health().await, Health::Down(_)));
}

#[tokio::test]
async fn capy_flash_maps_http_status_to_driver_errors() {
    let (e, port) = engine().await;
    let d = capy(port);
    d.start().await.unwrap();
    e.unload_codes.lock().unwrap().extend([409, 500]);
    assert!(matches!(d.unload().await, Err(DriverError::Busy(_))));
    assert!(matches!(d.unload().await, Err(DriverError::Failed(_))));
    d.unload().await.unwrap();
    e.load_codes.lock().unwrap().push_back(503);
    assert!(matches!(d.load().await, Err(DriverError::Insufficient(_))));
    assert_eq!(d.health().await, Health::Unloaded);
    d.load().await.unwrap();
    d.stop().await.unwrap();
}

// ---------------------------------------------------------------- cuda-checkpoint

struct Fake {
    dir: PathBuf,
}
impl Fake {
    /// `mode`: "ok" | "stuck" (toggle does nothing) | "slow" (every call sleeps).
    fn new(mode: &str) -> Self {
        static N: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!("vrpark-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("state"), "running\n").unwrap();
        let d = dir.display();
        let body = match mode {
            "slow" => "exec sleep 10".to_string(),
            m => format!(
                r#"echo "$1" >> {d}/log
case "$1" in
  --get-state) cat {d}/state ;;
  --toggle) if [ "{m}" = stuck ]; then exit 0; fi
    if [ "$(cat {d}/state)" = running ]; then echo checkpointed > {d}/state; else echo running > {d}/state; fi ;;
esac"#
            ),
        };
        let bin = dir.join("cuda-checkpoint");
        std::fs::write(&bin, format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
        Fake { dir }
    }
    fn bin(&self) -> String {
        self.dir.join("cuda-checkpoint").display().to_string()
    }
    fn state(&self) -> String {
        std::fs::read_to_string(self.dir.join("state")).unwrap().trim().to_string()
    }
    fn set_state(&self, s: &str) {
        std::fs::write(self.dir.join("state"), format!("{s}\n")).unwrap();
    }
    fn toggles(&self) -> usize {
        std::fs::read_to_string(self.dir.join("log")).unwrap_or_default().lines().filter(|l| *l == "--toggle").count()
    }
}
impl Drop for Fake {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn cuda(bin: &str, timeout: u64) -> CudaCheckpointDriver {
    let m = model("cuda_checkpoint", &format!("checkpoint_bin=\"{bin}\"\npark_timeout_s={timeout}"));
    CudaCheckpointDriver::new("m", &m, Arc::new(AtomicU64::new(0)))
}

#[tokio::test]
async fn checkpoint_and_restore_toggle_exactly_once_each() {
    let f = Fake::new("ok");
    let d = cuda(&f.bin(), 5);
    assert!(d.capabilities().checkpoint);
    d.start().await.unwrap();
    d.checkpoint().await.unwrap();
    assert_eq!((f.state().as_str(), f.toggles()), ("checkpointed", 1));
    d.checkpoint().await.unwrap(); // already there: reconcile, do not toggle back
    assert_eq!(f.toggles(), 1);
    d.restore().await.unwrap();
    assert_eq!((f.state().as_str(), f.toggles()), ("running", 2));
    d.restore().await.unwrap();
    assert_eq!(f.toggles(), 2);
    d.stop().await.unwrap();
}

#[tokio::test]
async fn state_changed_behind_our_back_is_reconciled_not_toggled_twice() {
    let f = Fake::new("ok");
    let d = cuda(&f.bin(), 5);
    d.start().await.unwrap();
    f.set_state("checkpointed"); // e.g. a previous router run left it frozen
    d.checkpoint().await.unwrap();
    assert_eq!(f.toggles(), 0);
    f.set_state("failed");
    assert!(matches!(d.restore().await, Err(DriverError::Failed(_))));
    assert_eq!(f.toggles(), 0);
    d.stop().await.unwrap();
}

#[tokio::test]
async fn a_toggle_that_does_not_take_effect_is_an_error_not_a_second_toggle() {
    let f = Fake::new("stuck");
    let d = cuda(&f.bin(), 5);
    d.start().await.unwrap();
    assert!(matches!(d.checkpoint().await, Err(DriverError::Failed(_))));
    assert_eq!(f.toggles(), 1);
    d.stop().await.unwrap();
}

#[tokio::test]
async fn every_call_has_a_timeout() {
    let f = Fake::new("slow");
    let d = cuda(&f.bin(), 1);
    d.start().await.unwrap();
    let t = Instant::now();
    let e = d.checkpoint().await.unwrap_err();
    assert!(t.elapsed() < Duration::from_secs(4) && e.to_string().contains("timed out"), "{e}");
    d.stop().await.unwrap();
}

#[tokio::test]
async fn stop_thaws_a_checkpointed_process_first() {
    let f = Fake::new("ok");
    let d = cuda(&f.bin(), 5);
    d.start().await.unwrap();
    d.checkpoint().await.unwrap();
    d.stop().await.unwrap();
    assert_eq!(f.state(), "running");
    assert!(matches!(d.health().await, Health::Down(_)));
}

#[tokio::test]
async fn missing_binary_disables_checkpoint() {
    let d = cuda("/nonexistent/cuda-checkpoint", 1);
    assert!(!d.capabilities().checkpoint);
    d.start().await.unwrap();
    assert!(matches!(d.checkpoint().await, Err(DriverError::Unsupported)));
    assert!(matches!(d.restore().await, Err(DriverError::Unsupported)));
    d.stop().await.unwrap();
}
