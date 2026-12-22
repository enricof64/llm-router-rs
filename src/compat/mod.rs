//! llama-swap compatible surface (ARCHITECTURE §15). Served on `server.compat_listen` next to the full public OpenAI router,
//! so host scripts written for llama-swap keep working after cutover. Only adds routes; the main listener is untouched.
use crate::config::{CompatAuth, Tier};
use crate::gateway::{AppState, public_router};
use crate::scheduler::{ActivityGuard, Admit, BackendState, InFlightGuard, SchedError};
use axum::body::{Body, Bytes};
use axum::extract::{Path, Request, State};
use axum::http::StatusCode;
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{any, get, post};
use axum::{Json, Router};
use futures_util::Stream;
use serde_json::{Value, json};
use std::pin::Pin;
use std::task::{Context, Poll};

/// Public OpenAI router plus the llama-swap routes. Compat routes win over public ones (`/health` answers plain `OK`).
pub fn compat_router(st: AppState) -> Router {
    let compat = Router::new()
        .route("/running", get(running))
        .route("/health", get(|| async { "OK" }))
        .route("/api/models/unload/{model}", post(unload_one))
        .route("/unload", post(unload_all))
        .route("/upstream/{model}/{*path}", any(upstream))
        .layer(middleware::from_fn_with_state(st.clone(), auth))
        .layer(middleware::from_fn(crate::gateway::edge::reject_edge))
        .with_state(st.clone());
    compat.fallback_service(public_router(st.clone())).layer(middleware::from_fn_with_state(st, mark_trusted))
}

/// `compat_auth = "none"`: requests on this listener are trusted-internal (ARCHITECTURE §15). The marker is an extension
/// (never a client header); `gateway::authorize` honours it for config aliases/models only.
async fn mark_trusted(State(st): State<AppState>, mut req: Request, next: Next) -> Response {
    if st.cfg.current().server.compat_auth == CompatAuth::None {
        req.extensions_mut().insert(crate::gateway::TrustedInternal);
    }
    next.run(req).await
}

fn jerr(status: StatusCode, kind: &str, msg: impl ToString) -> Response {
    (status, Json(json!({"error": {"type": kind, "message": msg.to_string()}}))).into_response()
}

/// `compat_auth = "bearer"`: a configured key with the `*` alias is required. `"none"` lets everything through.
async fn auth(State(st): State<AppState>, req: Request, next: Next) -> Response {
    let cfg = st.cfg.current();
    // `/health` is a constant liveness answer and stays open so unauthenticated container healthchecks keep working.
    if cfg.server.compat_auth == CompatAuth::Bearer && req.uri().path() != "/health" {
        if let Some(r) = crate::gateway::authorize(&cfg, req.headers(), "*") {
            return r;
        }
    }
    next.run(req).await
}

fn state_name(s: BackendState) -> String {
    match s {
        BackendState::Hot => "ready".into(),
        BackendState::Starting => "starting".into(),
        BackendState::Draining | BackendState::Stopping => "stopping".into(),
        other => format!("{other:?}").to_lowercase(),
    }
}

/// Engine root: the driver endpoint without its trailing `/v1`.
fn engine_root(base_url: &str) -> String {
    let b = base_url.trim_end_matches('/');
    b.strip_suffix("/v1").unwrap_or(b).to_string()
}

async fn running(State(st): State<AppState>) -> Json<Value> {
    let mut out = vec![];
    for b in st.sched.all_backends() {
        let name = &b.name;
        let s = b.state();
        if b.cfg().tier == Tier::Remote || s == BackendState::Stopped {
            continue;
        }
        out.push(json!({
            "model": name,
            "state": state_name(s),
            "proxy": engine_root(&b.driver().endpoint().base_url),
            "ttl": b.cfg().ttl_idle_s,
        }));
    }
    out.sort_by(|a, b| a["model"].as_str().cmp(&b["model"].as_str()));
    Json(json!({"running": out}))
}

fn sched_err(e: SchedError) -> Response {
    match e {
        SchedError::Unknown(m) => jerr(StatusCode::NOT_FOUND, "model_not_found", m),
        SchedError::DrainTimeout(_) => jerr(StatusCode::CONFLICT, "drain_timeout", e),
        other => jerr(StatusCode::INTERNAL_SERVER_ERROR, "unload_failed", other),
    }
}

/// Config-free rule: the llama-swap compatible unload only ever stops `gpu_exclusive` models. Residents, CPU helpers and remote
/// models are not stopped from here (an operator stop is not a crash: nothing would bring a resident back).
async fn unload_one(State(st): State<AppState>, Path(model): Path<String>) -> Response {
    let Some(b) = st.sched.backend(&model) else {
        return jerr(StatusCode::NOT_FOUND, "model_not_found", format!("unknown model {model}"));
    };
    if b.cfg().tier != Tier::GpuExclusive {
        return jerr(StatusCode::FORBIDDEN, "forbidden", format!("{model} is not a gpu_exclusive model: only those can be unloaded here"));
    }
    match st.sched.stop_model(&model).await {
        Ok(()) => Json(json!({"status": "ok"})).into_response(),
        Err(e) => sched_err(e),
    }
}

/// Stops every hot exclusive model. Residents and remote backends stay.
async fn unload_all(State(st): State<AppState>) -> Response {
    for name in st.sched.hot_exclusive() {
        if let Err(e) = st.sched.stop_model(&name).await {
            return sched_err(e);
        }
    }
    Json(json!({"status": "ok"})).into_response()
}

struct Guarded<S> {
    inner: S,
    _g: (InFlightGuard, ActivityGuard),
}
impl<S: Stream<Item = Result<Bytes, reqwest::Error>> + Unpin> Stream for Guarded<S> {
    type Item = Result<Bytes, std::io::Error>;
    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.inner).poll_next(cx).map(|o| o.map(|r| r.map_err(std::io::Error::other)))
    }
}

/// Engine paths the passthrough may reach (first path segment, or the `v1/models` prefix): read-only introspection.
fn upstream_path_allowed(path: &str) -> bool {
    // The path arrives percent-decoded once and is pasted into a URL that the client library normalises again: a `%` or a
    // backslash (an encoded dot/slash that survived the first decoding) and any dot segment are refused outright.
    if path.contains(['%', '\\', '\0']) || path.split('/').any(|s| s == ".." || s == ".") {
        return false;
    }
    let first = path.split('/').next().unwrap_or("");
    matches!(first, "slots" | "props" | "metrics" | "health" | "stats") || path == "v1/models" || path.starts_with("v1/models/")
}

/// Transparent proxy to the engine root. Never starts a model; holds an in-flight guard until the body is done.
async fn upstream(State(st): State<AppState>, Path((model, path)): Path<(String, String)>, req: Request) -> Response {
    if !matches!(*req.method(), axum::http::Method::GET | axum::http::Method::HEAD) || !upstream_path_allowed(&path) {
        return jerr(StatusCode::FORBIDDEN, "forbidden", "only GET/HEAD on slots, props, metrics, health, stats and v1/models are proxied");
    }
    let Some(b) = st.sched.backend(&model) else {
        return jerr(StatusCode::NOT_FOUND, "model_not_found", format!("unknown model {model}"));
    };
    if b.cfg().tier == Tier::Remote {
        // A raw passthrough would carry the router's provider credential to a path of the caller's choosing.
        return jerr(StatusCode::FORBIDDEN, "forbidden", "remote models are not proxied raw");
    }
    let guard = match b.try_admit(false) {
        Admit::Admitted(g) => g,
        _ => return jerr(StatusCode::SERVICE_UNAVAILABLE, "not_ready", format!("{model} is not running")),
    };
    let act = st.sched.begin_request(crate::config::Priority::Interactive);
    let ep = b.driver().endpoint();
    let mut url = format!("{}/{}", engine_root(&ep.base_url), path);
    if let Some(q) = req.uri().query() {
        url.push('?');
        url.push_str(q);
    }
    let (parts, body) = req.into_parts();
    let mut rb = st.http.request(parts.method, url);
    for (k, v) in &parts.headers {
        if matches!(k.as_str(), "host" | "connection" | "transfer-encoding" | "keep-alive" | "authorization") {
            continue;
        }
        rb = rb.header(k, v);
    }
    // The router's own engine credential is only attached for callers that presented a VALID configured key: a keyless
    // caller (or one sending a made-up token) must not borrow it.
    let cfg = st.cfg.current();
    let keyed = crate::gateway::find_key(&cfg, &parts.headers).is_some();
    if let (Some((k, v)), true) = (&ep.auth_header, keyed) {
        rb = rb.header(k, v);
    }
    rb = rb.body(reqwest::Body::wrap_stream(body.into_data_stream()));
    let sent = if cfg.server.upstream_header_timeout_s == 0 {
        rb.send().await
    } else {
        match tokio::time::timeout(std::time::Duration::from_secs(cfg.server.upstream_header_timeout_s), rb.send()).await {
            Ok(r) => r,
            Err(_) => return jerr(StatusCode::GATEWAY_TIMEOUT, "upstream_timeout", format!("{model}: no response headers")),
        }
    };
    let up = match sent {
        Ok(u) => u,
        Err(e) => return jerr(StatusCode::BAD_GATEWAY, "upstream_unreachable", format!("{model}: {e}")),
    };
    let mut resp = Response::builder().status(up.status().as_u16());
    for (k, v) in up.headers() {
        if matches!(k.as_str(), "connection" | "transfer-encoding" | "content-length" | "keep-alive") {
            continue;
        }
        resp = resp.header(k, v);
    }
    resp.body(Body::from_stream(Guarded { inner: Box::pin(up.bytes_stream()), _g: (guard, act) })).unwrap()
}

#[cfg(test)]
mod tests {
    use super::upstream_path_allowed;

    #[test]
    fn upstream_paths_reject_dots_percent_and_foreign_prefixes() {
        for ok in ["slots", "slots/0", "props", "metrics", "health", "v1/models", "v1/models/x"] {
            assert!(upstream_path_allowed(ok), "{ok}");
        }
        for bad in
            ["slots/../x", "slots/./x", "..", "slots/%2e%2e/x", "slots/%252e%252e/x", "slots\\x", "chat/completions", "v1/chat/completions"]
        {
            assert!(!upstream_path_allowed(bad), "{bad}");
        }
    }
}
