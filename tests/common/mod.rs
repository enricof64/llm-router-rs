#![allow(dead_code)]
use axum::{Json, Router, extract::State, routing::post};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use vram_router::compat::compat_router;
use vram_router::config::Config;
use vram_router::drivers::RuntimeDriver;
use vram_router::drivers::mock::{EventLog, MockDriver};
use vram_router::gateway::{AppState, public_router};
use vram_router::hardware::{GpuStats, MockMonitor};
use vram_router::scheduler::Scheduler;

#[derive(Clone)]
pub struct Mock {
    pub name: String,
    pub hits: Arc<AtomicUsize>,
    pub sse_chunks: usize,
    pub chunk_delay: Duration,
    pub fail_500: Arc<std::sync::atomic::AtomicBool>,
    /// SSE: stop producing (without closing) once this many data chunks were sent. `usize::MAX` = never.
    pub stall_after: Arc<AtomicUsize>,
    /// SSE: abort the connection with an error once this many data chunks were sent. `usize::MAX` = never.
    pub abort_after: Arc<AtomicUsize>,
}

/// Mock upstream engine on a random port. Returns its `/v1` base URL.
pub async fn upstream(m: Mock) -> String {
    async fn chat(State(m): State<Mock>, Json(v): Json<serde_json::Value>) -> axum::response::Response {
        use axum::response::IntoResponse;
        m.hits.fetch_add(1, Ordering::SeqCst);
        if m.fail_500.load(Ordering::SeqCst) {
            return (axum::http::StatusCode::INTERNAL_SERVER_ERROR, "boom").into_response();
        }
        if v.get("hang").and_then(|h| h.as_bool()) == Some(true) {
            tokio::time::sleep(Duration::from_secs(30)).await;
        }
        if v.get("stream").and_then(|s| s.as_bool()).unwrap_or(false) {
            let (n, d, name) = (m.sse_chunks, m.chunk_delay, m.name.clone());
            let (stall, abort) = (m.stall_after.clone(), m.abort_after.clone());
            let s = futures_util::stream::unfold(0usize, move |i| {
                let name = name.clone();
                let (stall, abort) = (stall.clone(), abort.clone());
                async move {
                    if i > n {
                        return None;
                    }
                    if i >= stall.load(Ordering::SeqCst) {
                        std::future::pending::<()>().await;
                    }
                    if i >= abort.load(Ordering::SeqCst) {
                        return Some((Err(std::io::Error::other("mock abort")), usize::MAX));
                    }
                    tokio::time::sleep(d).await;
                    let line =
                        if i < n { format!("data: {{\"i\":{i},\"backend\":\"{name}\"}}\n\n") } else { "data: [DONE]\n\n".to_string() };
                    Some((Ok::<_, std::io::Error>(bytes::Bytes::from(line)), i + 1))
                }
            });
            return axum::response::Response::builder()
                .header("content-type", "text/event-stream")
                .body(axum::body::Body::from_stream(s))
                .unwrap();
        }
        Json(serde_json::json!({"backend": m.name, "model_seen": v["model"], "temperature": v.get("temperature"), "kwargs": v.get("chat_template_kwargs"), "max_tokens": v.get("max_tokens"), "usage": {"prompt_tokens": 7, "completion_tokens": 11, "total_tokens": 18}})).into_response()
    }
    /// Echo endpoint for embeddings / rerank: reports the backend and what it received.
    async fn echo(State(m): State<Mock>, Json(v): Json<serde_json::Value>) -> Json<serde_json::Value> {
        m.hits.fetch_add(1, Ordering::SeqCst);
        Json(serde_json::json!({"backend": m.name, "model_seen": v["model"], "max_tokens": v.get("max_tokens")}))
    }
    async fn transcribe(State(m): State<Mock>) -> axum::response::Response {
        use axum::response::IntoResponse;
        m.hits.fetch_add(1, Ordering::SeqCst);
        if m.fail_500.load(Ordering::SeqCst) {
            return (axum::http::StatusCode::INTERNAL_SERVER_ERROR, "boom").into_response();
        }
        Json(serde_json::json!({"text": "hello", "backend": m.name})).into_response()
    }
    async fn slots(State(m): State<Mock>) -> Json<serde_json::Value> {
        Json(serde_json::json!([{"id": 0, "backend": m.name}]))
    }
    let app = Router::new()
        .route("/slots", axum::routing::get(slots))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/embeddings", post(echo))
        .route("/v1/rerank", post(echo))
        .route("/v1/audio/transcriptions", post(transcribe))
        .with_state(m);
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    format!("http://{addr}/v1")
}

pub struct Rig {
    pub url: String,
    pub compat_url: String,
    pub sched: Arc<Scheduler>,
    pub log: EventLog,
    pub drivers: std::collections::HashMap<String, Arc<MockDriver>>,
    pub mocks: std::collections::HashMap<String, Mock>,
    pub hw: Arc<MockMonitor>,
    pub http: reqwest::Client,
}

pub const CFG: &str = r#"
[server]
listen="x"
admin_listen="y"
max_retryable_body_bytes = 1048576
[hardware]
backend="mock"
safety_margin_mib = 100
[[hardware.gpus]]
id="gpu0"
uuid="GPU-0"
[scheduler]
drain_timeout_s = 5
background_max_wait_s = 1
vram_wait_s = 1
restart_backoff_ms = 30
home_model = "qwen"
restore_order = ["embedder", "whisper", "qwen"]

[models.embedder-cpu]
tier="always_on_cpu"
driver="process"
command="x"
port=11
upstream_model="bge-cpu"
autostart = true
[models.embedder]
cpu_fallback = "embedder-cpu"
tier="gpu_resident"
driver="process"
command="x"
port=1
upstream_model="bge"
reserved_vram_mib = { gpu0 = 1000 }
autostart = true
[models.whisper]
tier="gpu_resident"
driver="process"
command="x"
port=2
upstream_model="whisper-up"
reserved_vram_mib = { gpu0 = 2000 }
autostart = true
[models.stt-fallback]
tier="remote"
driver="remote_http"
base_url="http://unused/v1"
upstream_model="stt-fallback-up"

[models.qwen]
tier="gpu_exclusive"
driver="process"
command="x"
port=3
upstream_model="qwen-up"
max_concurrency = 2
rideable = true
profiles = { nothink = { cache_prompt = false, chat_template_kwargs = { enable_thinking = false } } }
depends_on = ["embedder", "whisper"]
min_free_mib = { gpu0 = 5000 }
[models.coder]
tier="gpu_exclusive"
driver="process"
command="x"
port=4
upstream_model="coder-up"
min_free_mib = { gpu0 = 5000 }
[models.big]
tier="gpu_exclusive"
driver="process"
command="x"
port=5
upstream_model="big-up"
evict_all = true
allow_evict_resident = true
rideable = false
profiles = { nothink = {} }

[aliases.local-hot]
strategy="active"
fallback="qwen"
[aliases.tastiera]
strategy="active"
mode="ride"
fallback="qwen"
defaults_profile="nothink"
[aliases.coding]
strategy="affinity"
candidates=["qwen","coder"]
preferred="coder"
[aliases.whisper-1]
strategy="pinned"
target="whisper"
fallbacks=["stt-fallback"]
[aliases.smart]
strategy="spillover"
primary="qwen"
overflow_target="coder"
overflow_context_tokens=50
"#;

pub async fn rig() -> Rig {
    rig_with(CFG).await
}

pub async fn rig_with(toml: &str) -> Rig {
    rig_full(toml, 6, 100).await
}

/// `chunks` x `delay_ms` controls how long a mock SSE stream stays in flight.
pub async fn rig_full(toml: &str, chunks: usize, delay_ms: u64) -> Rig {
    rig_delays(toml, chunks, delay_ms, &[]).await
}

/// Like `rig_full`, with a per-model start delay in milliseconds (a slow cold start / swap).
pub async fn rig_delays(toml: &str, chunks: usize, delay_ms: u64, start_delays: &[(&str, u64)]) -> Rig {
    let cfg = Arc::new(Config::parse(toml).unwrap());
    let errs = cfg.validate();
    assert!(errs.is_empty(), "{errs:?}");
    let log: EventLog = Arc::new(Mutex::new(vec![]));
    let mut drivers = std::collections::HashMap::new();
    let mut mocks = std::collections::HashMap::new();
    let mut dyn_drivers: std::collections::HashMap<String, Arc<dyn RuntimeDriver>> = Default::default();
    for n in cfg.models.keys() {
        let m = Mock {
            name: n.clone(),
            hits: Arc::new(AtomicUsize::new(0)),
            sse_chunks: chunks,
            chunk_delay: Duration::from_millis(delay_ms),
            fail_500: Default::default(),
            stall_after: Arc::new(AtomicUsize::new(usize::MAX)),
            abort_after: Arc::new(AtomicUsize::new(usize::MAX)),
        };
        let base = upstream(m.clone()).await;
        let mut d = MockDriver::new(n, &base, log.clone());
        if let Some((_, ms)) = start_delays.iter().find(|(k, _)| k == n) {
            d = d.with_start_delay(Duration::from_millis(*ms));
        }
        let d = Arc::new(d);
        dyn_drivers.insert(n.clone(), d.clone());
        drivers.insert(n.clone(), d);
        mocks.insert(n.clone(), m);
    }
    // remote model "stt-fallback" is Hot from the start and uses its mock endpoint
    let hw = Arc::new(MockMonitor::new(
        vec![GpuStats { index: 0, uuid: "GPU-0".into(), total_mib: 16000, used_mib: 0, free_mib: 16000 }],
        1_000_000,
    ));
    let sched = Scheduler::new(cfg.clone(), hw.clone(), dyn_drivers, Arc::new(Default::default()));
    sched.boot().await;
    let st = AppState::new(cfg, sched.clone());
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    let app = public_router(st.clone());
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    let cl = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let compat_url = format!("http://{}", cl.local_addr().unwrap());
    let capp = compat_router(st);
    tokio::spawn(async move { axum::serve(cl, capp).await.unwrap() });
    Rig { url, compat_url, sched, log, drivers, mocks, hw, http: reqwest::Client::new() }
}

impl Rig {
    pub async fn chat(&self, model: &str, extra: serde_json::Value) -> reqwest::Response {
        let mut b = serde_json::json!({"model": model, "messages": [{"role": "user", "content": "hi"}]});
        if let Some(o) = extra.as_object() {
            for (k, v) in o {
                b[k] = v.clone();
            }
        }
        self.http.post(format!("{}/v1/chat/completions", self.url)).json(&b).send().await.unwrap()
    }
    pub fn events(&self) -> Vec<String> {
        self.log.lock().unwrap().clone()
    }
    pub fn count(&self, ev: &str) -> usize {
        self.events().iter().filter(|e| e.as_str() == ev).count()
    }
}

/// Serve the admin router on a random port. `token = Some(..)` turns admin auth on. Returns the base URL.
pub async fn serve_admin(rig: &Rig, token: Option<&str>) -> String {
    let st = AppState::new(rig.sched.cfg.clone(), rig.sched.clone());
    let app = vram_router::admin::router_with_token(st, token.map(String::from));
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    url
}

/// `CFG` with short SSE timings for stream tests.
pub fn sse_cfg(keepalive_ms: u64, idle_s: u64) -> String {
    CFG.replace(
        "max_retryable_body_bytes = 1048576",
        &format!("max_retryable_body_bytes = 1048576\nkeepalive_interval_ms = {keepalive_ms}\nstream_idle_timeout_s = {idle_s}"),
    )
}
