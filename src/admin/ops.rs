//! Operations endpoints: event ring, audit log and maintenance mode.
use super::{Admin, audit, jerr};
use axum::Json;
use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::time::{Duration, Instant};

fn limit(q: &HashMap<String, String>, default: usize, max: usize) -> usize {
    q.get("limit").and_then(|v| v.parse().ok()).unwrap_or(default).min(max)
}

/// `GET /admin/api/events?limit=&kind=`: newest first.
pub(super) async fn events(State(a): State<Admin>, Query(q): Query<HashMap<String, String>>) -> Json<Value> {
    let ev = a.st.metrics.events();
    Json(
        json!({"events": ev.list(limit(&q, 200, crate::events::RING_CAP), q.get("kind").map(String::as_str)), "maintenance": ev.maintenance()}),
    )
}

/// `GET /admin/api/audit?limit=`: newest first.
pub(super) async fn audit_log(State(a): State<Admin>, Query(q): Query<HashMap<String, String>>) -> Json<Value> {
    Json(json!({"entries": audit::read(&a, limit(&q, 200, 1000))}))
}

pub(super) async fn maintenance_get(State(a): State<Admin>) -> Json<Value> {
    Json(json!({"on": a.st.metrics.events().maintenance(), "in_flight": in_flight(&a)}))
}

fn in_flight(a: &Admin) -> usize {
    a.st.sched.all_backends().iter().map(|b| b.in_flight()).sum()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Maint {
    on: bool,
    /// Also wait until nothing is in flight (any priority). Stops nothing and refuses nothing extra.
    #[serde(default)]
    drain: bool,
    /// Longest drain wait; default `scheduler.drain_timeout_s`, capped at 600.
    #[serde(default)]
    drain_timeout_s: Option<u64>,
}

/// `POST /admin/api/maintenance {on, drain?, drain_timeout_s?}`.
///
/// `on = true`: new `background` requests get 503 `maintenance` (Retry-After 30) at the gateway; `interactive` requests,
/// `/health`, `/metrics` and `/v1/models` are unaffected, and nothing already in flight is cancelled. With `drain = true` the
/// call additionally blocks until the sum of in-flight requests over all backends reaches 0 or the timeout passes, and reports
/// `drained`. Interactive traffic may keep arriving, so a busy router can time out. It never stops a model.
/// `on = false` clears the flag.
pub(super) async fn maintenance_set(State(a): State<Admin>, h: HeaderMap, Json(b): Json<Maint>) -> Response {
    let ev = a.st.metrics.events();
    ev.set_maintenance(b.on);
    audit::record(&a, &audit::actor(&h), "maintenance", if b.on { "on" } else { "off" }, "applied");
    if b.drain && !b.on {
        return jerr(StatusCode::BAD_REQUEST, "drain only makes sense together with on = true");
    }
    let t0 = Instant::now();
    let mut drained = None;
    if b.on && b.drain {
        let to = Duration::from_secs(b.drain_timeout_s.unwrap_or(a.st.cfg.current().scheduler.drain_timeout_s).min(600));
        while in_flight(&a) > 0 && t0.elapsed() < to {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        drained = Some(in_flight(&a) == 0);
    }
    Json(json!({"on": b.on, "drained": drained, "in_flight": in_flight(&a), "waited_ms": t0.elapsed().as_millis() as u64})).into_response()
}
