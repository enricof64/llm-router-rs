#![allow(dead_code)]
//! Minimal rig where each model's mock engine is an arbitrary axum router (used by the WebSocket and upload tests).
use axum::Router;
use std::sync::{Arc, Mutex};
use vram_router::config::Config;
use vram_router::drivers::RuntimeDriver;
use vram_router::drivers::mock::{EventLog, MockDriver};
use vram_router::gateway::{AppState, public_router};
use vram_router::hardware::{GpuStats, MockMonitor};
use vram_router::scheduler::Scheduler;

pub const CFG: &str = r#"
[server]
listen="x"
admin_listen="y"
max_retryable_body_bytes = 1048576
ws_idle_timeout_s = 300
[hardware]
backend="mock"
safety_margin_mib = 100
[[hardware.gpus]]
id="gpu0"
uuid="GPU-0"
[scheduler]
drain_timeout_s = 10
background_max_wait_s = 1
vram_wait_s = 1
restart_backoff_ms = 30

[models.whisper]
tier="gpu_resident"
driver="process"
command="x"
port=2
upstream_model="whisper-up"
reserved_vram_mib = { gpu0 = 2000 }
autostart = true
[models.stt-fallback]
tier="gpu_resident"
driver="process"
command="x"
port=6
upstream_model="stt-fallback-up"
reserved_vram_mib = { gpu0 = 1000 }
autostart = true
[models.qwen]
tier="gpu_exclusive"
driver="process"
command="x"
port=3
upstream_model="qwen-up"
min_free_mib = { gpu0 = 5000 }
[models.coder]
tier="gpu_exclusive"
driver="process"
command="x"
port=4
upstream_model="coder-up"
min_free_mib = { gpu0 = 5000 }

[aliases.whisper-1]
strategy="pinned"
target="whisper"
fallbacks=["stt-fallback"]
"#;

pub struct XRig {
    pub addr: String,
    pub sched: Arc<Scheduler>,
    pub log: EventLog,
}

/// `engine(model_name)` builds the mock engine router for that model (served under `/v1`).
pub async fn rig(toml: &str, engine: impl Fn(&str) -> Router) -> XRig {
    let cfg = Arc::new(Config::parse(toml).unwrap());
    let errs = cfg.validate();
    assert!(errs.is_empty(), "{errs:?}");
    let log: EventLog = Arc::new(Mutex::new(vec![]));
    let mut dd: std::collections::HashMap<String, Arc<dyn RuntimeDriver>> = Default::default();
    for n in cfg.models.keys() {
        let app = Router::new().nest("/v1", engine(n));
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}/v1", l.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
        dd.insert(n.clone(), Arc::new(MockDriver::new(n, &base, log.clone())));
    }
    let hw = Arc::new(MockMonitor::new(
        vec![GpuStats { index: 0, uuid: "GPU-0".into(), total_mib: 16000, used_mib: 0, free_mib: 16000 }],
        1_000_000,
    ));
    let sched = Scheduler::new(cfg.clone(), hw, dd, Arc::new(Default::default()));
    sched.boot().await;
    let st = AppState::new(cfg, sched.clone());
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap().to_string();
    let app = public_router(st);
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    XRig { addr, sched, log }
}

impl XRig {
    pub fn events(&self) -> Vec<String> {
        self.log.lock().unwrap().clone()
    }
}
