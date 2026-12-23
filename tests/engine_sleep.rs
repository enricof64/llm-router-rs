//! EngineSleepDriver against a fake HTTP engine with explicit `/sleep` and `/wake`. The fake is stricter than a real
//! engine (it also flips `loaded` to false while asleep, so a wake must wait for it); it does not model real timings.
use axum::{
    Json, Router,
    extract::State,
    http::StatusCode,
    routing::{get, post},
};
use std::collections::VecDeque;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use vram_router::config::{Config, Model};
use vram_router::drivers::engine_sleep::EngineSleepDriver;
use vram_router::drivers::{DriverError, Health, RuntimeDriver};

fn model(extra: &str) -> Model {
    Config::parse(&format!(
        r#"
[server]
listen="x"
admin_listen="y"
[hardware]
backend="mock"
[models.m]
tier="gpu_exclusive"
driver="engine_sleep"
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

#[derive(Clone, Default)]
struct Engine {
    loaded: Arc<Mutex<bool>>,
    codes: Arc<Mutex<VecDeque<(&'static str, u16)>>>,
    posts: Arc<Mutex<Vec<(String, serde_json::Value)>>>,
    sleep_delay_ms: Arc<AtomicU64>,
    body_override: Arc<Mutex<Option<&'static str>>>,
    /// Raw 200 body replacing the JSON acknowledgement (empty, invalid JSON, `{}`, wrong type ...).
    raw_override: Arc<Mutex<Option<&'static str>>>,
}

async fn engine() -> (Engine, u16) {
    let e = Engine { loaded: Arc::new(Mutex::new(true)), ..Default::default() };
    async fn health(State(e): State<Engine>) -> Json<serde_json::Value> {
        Json(serde_json::json!({"status": "ok", "loaded": *e.loaded.lock().unwrap()}))
    }
    async fn act(
        e: Engine,
        name: &'static str,
        body: serde_json::Value,
        ok_status: &'static str,
        loaded: bool,
    ) -> axum::response::Response {
        use axum::response::IntoResponse;
        e.posts.lock().unwrap().push((name.into(), body));
        if name == "sleep" {
            let d = e.sleep_delay_ms.load(std::sync::atomic::Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis(d)).await;
        }
        let injected = {
            let mut q = e.codes.lock().unwrap();
            q.iter().position(|(n, _)| *n == name).and_then(|i| q.remove(i)).map(|(_, c)| c)
        };
        let code = injected.unwrap_or(200);
        if code == 200 {
            // after an explicit sleep the weights are gone: `loaded` goes false until woken, like a real engine's 503 window
            *e.loaded.lock().unwrap() = loaded;
            let status = e.body_override.lock().unwrap().unwrap_or(ok_status);
            if let Some(raw) = *e.raw_override.lock().unwrap() {
                return (StatusCode::OK, raw).into_response();
            }
            (StatusCode::OK, Json(serde_json::json!({"status": status}))).into_response()
        } else {
            (StatusCode::from_u16(code).unwrap(), Json(serde_json::json!({"status": "busy"}))).into_response()
        }
    }
    async fn sleep(State(e): State<Engine>, Json(b): Json<serde_json::Value>) -> axum::response::Response {
        act(e, "sleep", b, "asleep", false).await
    }
    async fn wake(State(e): State<Engine>, Json(b): Json<serde_json::Value>) -> axum::response::Response {
        act(e, "wake", b, "awake", true).await
    }
    let app = Router::new().route("/health", get(health)).route("/sleep", post(sleep)).route("/wake", post(wake)).with_state(e.clone());
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = l.local_addr().unwrap().port();
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    (e, port)
}

fn driver(port: u16, extra: &str) -> EngineSleepDriver {
    let m =
        model(&format!("port={port}\nhealth_path=\"/health\"\nready_json={{loaded=true}}\npark_timeout_s=1\nready_timeout_s=5\n{extra}"));
    EngineSleepDriver::new("m", &m, Arc::new(AtomicU64::new(0)))
}

#[tokio::test]
async fn sleep_and_wake_round_trip_with_the_configured_bodies() {
    let (e, port) = engine().await;
    let d = driver(port, "sleep_endpoints={ sleep_body={model=\"m\"}, wake_body={model=\"m\"} }");
    let caps = d.capabilities();
    assert!(caps.sleep_cmd && caps.sleep && !caps.unload && !caps.checkpoint);
    d.start().await.unwrap();
    assert_eq!(d.health().await, Health::Ready);
    d.sleep().await.unwrap();
    assert_eq!(d.health().await, Health::Sleeping);
    assert!(tokio::time::timeout(Duration::from_millis(300), d.exited()).await.is_err(), "sleep must not kill the process");
    d.wake().await.unwrap();
    assert_eq!(d.health().await, Health::Ready);
    let posts = e.posts.lock().unwrap().clone();
    assert_eq!(posts.iter().map(|p| p.0.as_str()).collect::<Vec<_>>(), vec!["sleep", "wake"]);
    assert!(posts.iter().all(|p| p.1 == serde_json::json!({"model": "m"})));
    d.stop().await.unwrap();
    assert!(matches!(d.health().await, Health::Down(_)));
}

#[tokio::test]
async fn default_endpoints_and_empty_bodies() {
    let (e, port) = engine().await;
    let d = driver(port, "");
    d.start().await.unwrap();
    d.sleep().await.unwrap();
    d.wake().await.unwrap();
    assert!(e.posts.lock().unwrap().iter().all(|p| p.1 == serde_json::json!({})));
    d.stop().await.unwrap();
}

#[tokio::test]
async fn refusals_map_to_driver_errors_and_leave_the_engine_awake() {
    let (e, port) = engine().await;
    let d = driver(port, "");
    d.start().await.unwrap();
    e.codes.lock().unwrap().extend([("sleep", 409), ("sleep", 503), ("sleep", 501)]);
    assert!(matches!(d.sleep().await, Err(DriverError::Busy(_))));
    assert_eq!(d.health().await, Health::Ready, "a refused sleep is not asleep");
    assert!(matches!(d.sleep().await, Err(DriverError::Insufficient(_))));
    assert_eq!(d.health().await, Health::Ready);
    // 501: unclear whether it took effect -> never claim Ready; the scheduler stops the process
    assert!(matches!(d.sleep().await, Err(DriverError::Failed(_))));
    assert_eq!(d.health().await, Health::Sleeping);
    d.stop().await.unwrap();
    d.start().await.unwrap();
    assert_eq!(d.health().await, Health::Ready, "start clears the flag");
    d.stop().await.unwrap();
}

#[tokio::test]
async fn a_sleep_that_times_out_is_an_error_and_never_reports_ready() {
    let (e, port) = engine().await;
    e.sleep_delay_ms.store(3000, std::sync::atomic::Ordering::SeqCst);
    let d = driver(port, ""); // park_timeout_s = 1
    d.start().await.unwrap();
    let t0 = Instant::now();
    assert!(matches!(d.sleep().await, Err(DriverError::Failed(_))));
    assert!(t0.elapsed() < Duration::from_millis(2500));
    assert_eq!(d.health().await, Health::Sleeping, "unknown outcome: not Ready");
    d.stop().await.unwrap();
}

#[tokio::test]
async fn a_200_naming_another_status_is_a_failure() {
    let (e, port) = engine().await;
    let d = driver(port, "");
    d.start().await.unwrap();
    *e.body_override.lock().unwrap() = Some("awake");
    assert!(matches!(d.sleep().await, Err(DriverError::Failed(_))));
    d.stop().await.unwrap();
}

#[tokio::test]
async fn wake_retries_while_busy_and_waits_for_loaded() {
    let (e, port) = engine().await;
    let d = driver(port, "");
    d.start().await.unwrap();
    d.sleep().await.unwrap();
    e.codes.lock().unwrap().extend([("wake", 409), ("wake", 409)]);
    d.wake().await.unwrap();
    assert_eq!(e.posts.lock().unwrap().iter().filter(|p| p.0 == "wake").count(), 3);
    assert_eq!(d.health().await, Health::Ready);
    // a 503 on wake (no RAM / not loaded / engine failure) is a failure, never a "stay parked": the model must cold-start
    d.sleep().await.unwrap();
    e.codes.lock().unwrap().push_back(("wake", 503));
    assert!(matches!(d.wake().await, Err(DriverError::Failed(_))));
    assert_eq!(d.health().await, Health::Sleeping, "never Ready after a failed wake");
    d.wake().await.unwrap();
    d.stop().await.unwrap();
}

#[tokio::test]
async fn a_200_without_a_valid_exact_status_is_an_ambiguous_failure_for_sleep_and_wake() {
    for raw in ["", "not json", "{}", "{\"status\": 7}", "{\"status\": null}", "{\"status\": [\"asleep\"]}", "[]"] {
        let (e, port) = engine().await;
        let d = driver(port, "");
        d.start().await.unwrap();
        *e.raw_override.lock().unwrap() = Some(raw);
        assert!(matches!(d.sleep().await, Err(DriverError::Failed(_))), "sleep must reject {raw:?}");
        // the engine may or may not be asleep: never claim Ready, the scheduler stops the process
        assert_eq!(d.health().await, Health::Sleeping, "{raw:?}");
        *e.raw_override.lock().unwrap() = Some(raw);
        assert!(matches!(d.wake().await, Err(DriverError::Failed(_))), "wake must reject {raw:?}");
        assert_eq!(d.health().await, Health::Sleeping, "{raw:?}: a failed wake is never Ready");
        d.stop().await.unwrap();
    }
}
