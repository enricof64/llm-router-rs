//! Admin listener (ARCHITECTURE §18): read-only status/aliases, model start/stop actions, resolver dry-run and the
//! embedded management UI. Never exposed on the public listener.
use crate::config::{ActiveMode, Alias, Priority};
use crate::gateway::AppState;
use crate::resolver::{ResolveError, RouteCtx};
use crate::scheduler::{BackendState, SchedError};
use axum::extract::{Path, Request, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post, put};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

pub(crate) mod audit;
mod config_api;
mod csrf;
mod edit;
mod ops;
mod stats;

const UI_HTML: &str = include_str!("ui.html");

#[derive(Clone)]
struct Admin {
    st: AppState,
    token: Option<String>,
}

/// Admin router. The optional bearer token comes from the env var named by `server.admin_token_env`.
pub fn router(st: AppState) -> Router {
    let token = st.cfg.current().server.admin_token_env.as_deref().and_then(|n| std::env::var(n).ok());
    router_with_token(st, token)
}

/// Same as [`router`] with an explicit token (`None` or empty = auth off).
pub fn router_with_token(st: AppState, token: Option<String>) -> Router {
    let a = Admin { st, token: token.filter(|t| !t.is_empty()) };
    // `/ui` is a static shell without any data: it must load without a header so the page can ask for the token.
    let api = Router::new()
        .route("/admin/status", get(status))
        .route("/admin/api/status", get(api_status))
        .route("/admin/api/aliases", get(api_aliases))
        .route("/admin/api/models/{name}/start", post(start))
        .route("/admin/api/models/{name}/stop", post(stop))
        .route("/admin/api/models/{name}/warmup", post(warmup))
        .route("/admin/api/models/{name}/logs", get(logs))
        .route("/admin/api/route-test", post(route_test))
        .route("/admin/api/traffic", get(traffic))
        .route("/admin/api/stats/daily", get(stats::daily))
        .route("/metrics", get(metrics))
        .route("/admin/api/config", get(config_api::get_config))
        .route("/admin/api/config/reload", post(config_api::reload))
        .route("/admin/api/config/validate", post(config_api::validate))
        .route("/admin/api/config/apply", post(config_api::apply))
        .route("/admin/api/config/history", get(config_api::history))
        .route("/admin/api/config/rollback/{backup}", post(config_api::rollback))
        .route("/admin/api/config/aliases/{name}", put(edit::put_alias).delete(edit::delete_alias))
        .route("/admin/api/config/models/{name}", put(edit::put_model).delete(edit::delete_model))
        .route("/admin/api/keys", get(edit::list_keys).post(edit::create_key))
        .route("/admin/api/keys/{name}", put(edit::update_key).delete(edit::delete_key))
        .route("/admin/api/events", get(ops::events))
        .route("/admin/api/audit", get(ops::audit_log))
        .route("/admin/api/maintenance", get(ops::maintenance_get).post(ops::maintenance_set))
        .route("/admin/api/test-mode", get(ops::test_mode_get).post(ops::test_mode_set))
        .route("/admin/api/api-models", get(api_models_list))
        .route("/admin/api/api-models/{id}", axum::routing::delete(api_models_delete))
        .route_layer(middleware::from_fn_with_state(a.clone(), auth))
        .route_layer(middleware::from_fn_with_state(a.clone(), csrf::guard));
    // Defence in depth: the admin listener is never reachable through the public proxy; a request marked `X-Edge` gets 404.
    Router::new().route("/ui", get(ui)).merge(api).with_state(a).layer(middleware::from_fn(crate::gateway::edge::reject_edge))
}

/// API models (remote deployments): redacted listing and delete. Creating and updating them is the LiteLLM-style API on the
/// main listener (`apimodels::mgmt`).
async fn api_models_list(State(a): State<Admin>) -> Json<Value> {
    Json(crate::apimodels::mgmt::admin_list(&a.st))
}

async fn api_models_delete(State(a): State<Admin>, Path(id): Path<String>, headers: axum::http::HeaderMap) -> Response {
    if !a.st.api.enabled() {
        return jerr(StatusCode::SERVICE_UNAVAILABLE, "API models are not enabled");
    }
    let (st, actor) = (a.st.clone(), audit::actor(&headers));
    tokio::task::spawn_blocking(move || crate::apimodels::mgmt::delete_by_id(&st, &id, &actor))
        .await
        .unwrap_or_else(|_| jerr(StatusCode::INTERNAL_SERVER_ERROR, "the delete task failed (see the router log)"))
}

#[derive(Deserialize)]
struct TrafficQuery {
    limit: Option<usize>,
}

/// Last finished requests, newest first. Summaries only: no prompt or response content is ever stored.
async fn traffic(State(a): State<Admin>, axum::extract::Query(q): axum::extract::Query<TrafficQuery>) -> Json<Value> {
    Json(json!({"requests": a.st.metrics.traffic(q.limit.unwrap_or(100))}))
}

async fn metrics(State(a): State<Admin>) -> Response {
    crate::gateway::metrics_response(&a.st)
}

async fn ui() -> Response {
    let mut r = Html(UI_HTML).into_response();
    r.headers_mut().insert(
        header::CONTENT_SECURITY_POLICY,
        HeaderValue::from_static(
            "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'",
        ),
    );
    r.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    r
}

fn digest_eq(a: &str, b: &str) -> bool {
    let (x, y) = (Sha256::digest(a.as_bytes()), Sha256::digest(b.as_bytes()));
    x.iter().zip(y.iter()).fold(0u8, |acc, (p, q)| acc | (p ^ q)) == 0
}

async fn auth(State(a): State<Admin>, req: Request, next: Next) -> Response {
    if let Some(tok) = &a.token {
        let ok = req
            .headers()
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "))
            .map(|v| digest_eq(v.trim(), tok))
            .unwrap_or(false);
        if !ok {
            let mut r = (StatusCode::UNAUTHORIZED, Json(json!({"error": "admin token required"}))).into_response();
            r.headers_mut().insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
            return r;
        }
    }
    next.run(req).await
}

fn jerr(code: StatusCode, msg: impl ToString) -> Response {
    (code, Json(json!({"error": msg.to_string()}))).into_response()
}

async fn status(State(a): State<Admin>) -> Json<Value> {
    let mut v = a.st.sched.status();
    v["auth_enabled"] = json!(!a.st.cfg.current().server.api_keys.is_empty());
    Json(v)
}

fn model_info(a: &Admin) -> Value {
    let mut m = serde_json::Map::new();
    let cfg = a.st.cfg.current();
    for (n, c) in &cfg.models {
        m.insert(
            n.clone(),
            json!({
                "tier": c.tier,
                "capabilities": c.capabilities,
                "max_concurrency": c.slots(),
                "rideable": c.rideable,
                "ttl_idle_s": c.ttl_idle_s,
                "park": c.park.map(|p| format!("{p:?}").to_lowercase()),
                "autostart": c.autostart,
                "evict_all": c.evict_all,
                "depends_on": c.depends_on,
                "reserved_vram_mib": c.reserved_vram_mib,
                "min_free_mib": c.min_free_mib,
                "host_ram_mib": c.host_ram_mib,
                "park_extra_ram_mib": c.park_extra_ram_mib,
                "profiles": c.profiles.keys().collect::<Vec<_>>(),
                "profiles_full": c.profiles,
                "upstream_model": c.upstream_model,
                "args": c.args,
                "env": c.env.iter().map(|(k, v)| (k.clone(), if edit::secret_name(k) { edit::REDACTED.to_string() } else { v.clone() })).collect::<std::collections::BTreeMap<_, _>>(),
                "listed": c.listed,
                "park_verified": c.park_verified,
                "removed": a.st.sched.backend(n).is_some_and(|b| b.removed()),
                "cpu_fallback": c.cpu_fallback,
                "suppressed": a.st.sched.is_suppressed(n),
                "config_stale": a.st.sched.backend(n).is_some_and(|b| b.config_stale()),
                "cloud_guard": crate::cloudguard::snapshot(n, c),
            }),
        );
    }
    Value::Object(m)
}

async fn api_status(State(a): State<Admin>) -> Json<Value> {
    let mut v = a.st.sched.status();
    v["models"] = model_info(&a);
    v["slots"] = a.st.metrics.slot_stats().json();
    v["auth_enabled"] = json!(!a.st.cfg.current().server.api_keys.is_empty());
    Json(v)
}

fn alias_json(name: &str, al: &Alias) -> Value {
    match al {
        Alias::Active { fallback, mode, defaults_profile, vision_target, swap_wait_ms, defaults, .. } => json!({
            "name": name, "strategy": "active", "mode": if *mode == ActiveMode::Ride { "ride" } else { "hot" },
            "targets": [], "fallbacks": [fallback], "defaults_profile": defaults_profile, "defaults": defaults,
            "vision_target": vision_target, "swap_wait_ms": swap_wait_ms,
        }),
        Alias::Affinity { candidates, preferred, defaults, .. } => json!({
            "name": name, "strategy": "affinity", "targets": candidates, "preferred": preferred, "fallbacks": [], "defaults": defaults,
        }),
        Alias::Pinned { target, fallbacks, defaults, .. } => json!({
            "name": name, "strategy": "pinned", "targets": [target], "fallbacks": fallbacks, "defaults": defaults,
        }),
        Alias::Spillover { primary, overflow_target, overflow_context_tokens, queue_timeout_ms, defaults, .. } => json!({
            "name": name, "strategy": "spillover", "targets": [primary], "fallbacks": [overflow_target],
            "overflow_context_tokens": overflow_context_tokens, "queue_timeout_ms": queue_timeout_ms, "defaults": defaults,
        }),
    }
}

async fn api_aliases(State(a): State<Admin>) -> Json<Value> {
    let list: Vec<Value> = a.st.cfg.current().aliases.iter().map(|(n, al)| alias_json(n, al)).collect();
    Json(json!({ "aliases": list }))
}

fn sched_status(e: &SchedError) -> StatusCode {
    match e {
        SchedError::Unknown(_) => StatusCode::NOT_FOUND,
        SchedError::DrainTimeout(_) | SchedError::ResidentEvicted(_) => StatusCode::CONFLICT,
        _ => StatusCode::SERVICE_UNAVAILABLE,
    }
}

fn state_name(a: &Admin, name: &str) -> Value {
    json!(a.st.sched.backend(name).map(|b| b.state()))
}

async fn start(State(a): State<Admin>, Path(name): Path<String>) -> Response {
    if a.st.sched.backend(&name).is_none() {
        return jerr(StatusCode::NOT_FOUND, format!("unknown model {name}"));
    }
    match a.st.sched.start_model(&name).await {
        Ok(ms) => Json(json!({"model": name, "ok": true, "waited_ms": ms, "state": state_name(&a, &name)})).into_response(),
        Err(e) => jerr(sched_status(&e), e),
    }
}

async fn stop(State(a): State<Admin>, Path(name): Path<String>) -> Response {
    let Some(b) = a.st.sched.backend(&name) else {
        return jerr(StatusCode::NOT_FOUND, format!("unknown model {name}"));
    };
    if b.cfg().tier == crate::config::Tier::Remote {
        return jerr(StatusCode::BAD_REQUEST, format!("{name} is remote and cannot be stopped"));
    }
    match a.st.sched.stop_model(&name).await {
        Ok(()) => Json(json!({"model": name, "ok": true, "state": state_name(&a, &name)})).into_response(),
        Err(e) => jerr(sched_status(&e), e),
    }
}

#[derive(Deserialize)]
struct LogsQuery {
    n: Option<usize>,
    stream: Option<String>,
}

/// Tail of the engine's stdout/stderr (in-memory ring, secrets scrubbed; empty for remote models and engines that never ran).
async fn logs(State(a): State<Admin>, Path(name): Path<String>, axum::extract::Query(q): axum::extract::Query<LogsQuery>) -> Response {
    if a.st.sched.backend(&name).is_none() {
        return jerr(StatusCode::NOT_FOUND, format!("unknown model {name}"));
    }
    let stream = q.stream.as_deref().unwrap_or("all");
    if !matches!(stream, "all" | "stdout" | "stderr") {
        return jerr(StatusCode::BAD_REQUEST, "stream must be stdout, stderr or all");
    }
    let n = q.n.unwrap_or(200).clamp(1, crate::logring::MAX_LINES);
    let ring = crate::logring::get(&name);
    Json(json!({
        "model": name,
        "stream": stream,
        "lines": ring.as_ref().map(|r| r.tail(n, stream)).unwrap_or_default(),
        "total_seen": ring.as_ref().map_or(0, |r| r.total()),
    }))
    .into_response()
}

/// Fire the model's `warmup` request now and report the engine's answer (the model must be Hot).
async fn warmup(State(a): State<Admin>, Path(name): Path<String>) -> Response {
    let Some(b) = a.st.sched.backend(&name) else {
        return jerr(StatusCode::NOT_FOUND, format!("unknown model {name}"));
    };
    if b.cfg().warmup.is_none() {
        return jerr(StatusCode::BAD_REQUEST, format!("{name} has no warmup configured"));
    }
    match a.st.sched.warmup_now(&name).await {
        Ok(code) => Json(json!({"model": name, "ok": true, "status": code})).into_response(),
        Err(e) => jerr(StatusCode::BAD_GATEWAY, e),
    }
}

#[derive(Deserialize)]
struct RouteTest {
    alias: String,
    #[serde(default)]
    priority: Option<String>,
    #[serde(default)]
    est_tokens: u64,
    /// The request carries image input (decides vision-aware ride aliases).
    #[serde(default)]
    has_image: bool,
}

/// Dry-run of the resolver plus the scheduler's plan. Reads state only; starts and stops nothing.
async fn route_test(State(a): State<Admin>, Json(req): Json<RouteTest>) -> Response {
    let prio = match req.priority.as_deref() {
        None | Some("interactive") => Priority::Interactive,
        Some("background") => Priority::Background,
        Some(o) => return jerr(StatusCode::BAD_REQUEST, format!("priority must be interactive or background, got {o}")),
    };
    let prio_s = if prio == Priority::Background { "background" } else { "interactive" };
    let base = |extra: Value| {
        let mut v = json!({"alias": req.alias, "priority": prio_s, "est_tokens": req.est_tokens});
        v.as_object_mut().unwrap().extend(extra.as_object().cloned().unwrap_or_default());
        v
    };
    // The gateway turns background requests away while maintenance mode is on, before any routing.
    if prio == Priority::Background && a.st.metrics.events().maintenance() {
        let why = "maintenance mode is on: new background requests get 503 maintenance";
        return Json(base(json!({"ok": false, "http_status": 503, "verdict": "reject", "error": why, "reasons": [why]}))).into_response();
    }
    let r = match crate::resolver::Resolver::new(a.st.cfg.current()).resolve(
        &req.alias,
        &RouteCtx { est_tokens: req.est_tokens, has_image: req.has_image },
        &*a.st.sched,
    ) {
        Ok(r) => r,
        Err(e) => {
            let status = match e {
                ResolveError::Unknown(_) => 404,
                ResolveError::NoRideable => 503,
                _ => 500,
            };
            return Json(base(json!({"ok": false, "http_status": status, "verdict": "reject", "error": e.to_string(),
                "reasons": [e.to_string()]})))
            .into_response();
        }
    };
    let sched = &a.st.sched;
    let plan = sched.plan_preview(&r.backend);
    let b = sched.backend(&r.backend);
    let mut reasons: Vec<String> = Vec::new();
    let (mut verdict, mut status) = ("serve_now", 200);
    if let (Some(p), Some(b)) = (&plan, b) {
        if p.state == BackendState::Hot {
            reasons.push(format!("{} is already Hot", r.backend));
            if r.ride && !b.cfg().rideable {
                reasons.push("backend is not rideable".into());
            }
            if r.ride && b.in_flight() >= b.cfg().slots() {
                reasons.push("ride request would wait for a free slot (no swap)".into());
            }
        } else if p.suppressed {
            verdict = "reject";
            status = 503;
            reasons.push(format!("{} is suppressed (evicted by an exclusive model); fallbacks are tried instead", r.backend));
        } else if sched.test_mode_on() {
            // Test mode: requests never start or swap anything; only an already Hot model answers.
            verdict = "reject";
            status = 503;
            reasons.push(format!(
                "test mode is on and {} is {:?}: the gateway answers 503 test_mode instead of starting it",
                r.backend, p.state
            ));
        } else if r.ride {
            verdict = "reject";
            status = 503;
            reasons.push(format!("ride never swaps and {} is {:?}; the gateway would re-resolve", r.backend, p.state));
        } else {
            verdict = if p.victims.is_empty() { "start" } else { "swap" };
            reasons.push(format!("{} is {:?}: needs a start", r.backend, p.state));
            if !p.victims.is_empty() {
                reasons.push(format!("exclusive/evict policy: would stop {} first (drain, then park)", p.victims.join(", ")));
            }
            if !p.dependencies_to_start.is_empty() {
                reasons.push(format!("would also start dependencies: {}", p.dependencies_to_start.join(", ")));
            }
            if !p.restores.is_empty() {
                reasons.push(format!("would restore evicted residents: {}", p.restores.join(", ")));
            }
            if prio == Priority::Background && sched.interactive_busy() {
                reasons.push("background priority: waits while interactive traffic is active".into());
            }
        }
    }
    Json(base(json!({
        "ok": status == 200,
        "http_status": status,
        "verdict": verdict,
        "reasons": reasons,
        "resolved": {
            "backend": r.backend,
            "fallbacks": r.fallbacks,
            "ride": r.ride,
            "defaults": r.defaults,
            "state": plan.as_ref().map(|p| p.state),
        },
        "would_start": plan.as_ref().map(|p| p.needs_start && !p.suppressed && !r.ride).unwrap_or(false),
        "would_swap": verdict == "swap",
        "would_stop": if verdict == "swap" { plan.as_ref().map(|p| p.victims.clone()).unwrap_or_default() } else { vec![] },
        "dependencies_to_start": plan.as_ref().map(|p| p.dependencies_to_start.clone()).unwrap_or_default(),
        "restores": plan.as_ref().map(|p| p.restores.clone()).unwrap_or_default(),
    })))
    .into_response()
}
