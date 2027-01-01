//! Per-key in-flight caps, public-edge response hygiene and the dedicated edge listener's header forcing (ARCHITECTURE §20,
//! "Edge hardening").
//!
//! * [`Limiter`] counts the requests (and WebSocket sessions) each key has in flight; the cap is the key's `max_inflight`, else
//!   `server.edge_max_inflight_per_key` for a `public` key, else none. Over the cap = 429 with `Retry-After`.
//! * [`sanitize_edge`] runs on every edge response: it drops the headers that name the backend and replaces the text of
//!   server-side errors and of relayed engine error bodies with a generic one (details stay in logs and the admin API).
//! * [`force_edge`] is the layer of the dedicated `server.edge_listen` listener: it stamps every request as an edge request.
use super::{AppState, bearer, find_key};
use crate::config::{ApiKey, Config};
use axum::Json;
use axum::body::{Body, Bytes};
use axum::extract::{Request, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use futures_util::{Stream, StreamExt};
use serde_json::json;
use std::collections::HashMap;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};

/// Response extension set by the gateway's own error responses: the error `type`.
#[derive(Clone, Debug)]
pub(crate) struct RouterErr(pub String);

/// Response extension set on a response whose headers/body come from an engine (relayed, not made by the router).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Proxied;

/// In-flight counters per key name.
#[derive(Default)]
pub struct Limiter {
    n: Mutex<HashMap<String, u32>>,
}

/// One unit of a key's in-flight budget; released on drop.
pub struct KeyGuard {
    lim: Arc<Limiter>,
    key: String,
}

impl Drop for KeyGuard {
    fn drop(&mut self) {
        let mut g = self.lim.n.lock().unwrap();
        if let Some(c) = g.get_mut(&self.key) {
            *c = c.saturating_sub(1);
            if *c == 0 {
                g.remove(&self.key);
            }
        }
    }
}

impl Limiter {
    /// `None` = over the cap.
    pub fn try_acquire(self: &Arc<Self>, key: &str, cap: u32) -> Option<KeyGuard> {
        let mut g = self.n.lock().unwrap();
        let c = g.entry(key.to_string()).or_insert(0);
        if *c >= cap {
            if *c == 0 {
                g.remove(key);
            }
            return None;
        }
        *c += 1;
        Some(KeyGuard { lim: self.clone(), key: key.to_string() })
    }

    #[cfg(test)]
    pub fn current(&self, key: &str) -> u32 {
        self.n.lock().unwrap().get(key).copied().unwrap_or(0)
    }
}

/// The in-flight cap of a key (`None` = unlimited).
pub(crate) fn cap_for(cfg: &Config, k: &ApiKey) -> Option<u32> {
    let c = k.max_inflight.or(k.public.then_some(cfg.server.edge_max_inflight_per_key))?;
    (c > 0).then_some(c)
}

/// 429 for a key over its cap.
pub(crate) fn too_many(key: &str) -> Response {
    tracing::warn!(key, "in-flight cap reached: request refused");
    let mut r = super::err(StatusCode::TOO_MANY_REQUESTS, "too_many_requests", "too many requests in flight for this key");
    r.headers_mut().insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
    r
}

/// Acquire the budget of the request's key (if it has a cap). `Err` = the 429 to answer with.
pub(crate) fn acquire(st: &AppState, cfg: &Config, h: &axum::http::HeaderMap) -> Result<Option<KeyGuard>, Response> {
    if bearer(h).is_none() {
        return Ok(None);
    }
    let Some((k, _)) = find_key(cfg, h) else { return Ok(None) };
    let Some(cap) = cap_for(cfg, k) else { return Ok(None) };
    match st.limiter.try_acquire(&k.name, cap) {
        Some(g) => Ok(Some(g)),
        None => Err(too_many(&k.name)),
    }
}

/// Keeps a [`KeyGuard`] alive until the response body is finished or dropped.
struct Held {
    inner: Pin<Box<dyn Stream<Item = Result<Bytes, axum::Error>> + Send>>,
    _g: KeyGuard,
}
impl Stream for Held {
    type Item = Result<Bytes, axum::Error>;
    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.inner.poll_next_unpin(cx)
    }
}

/// Layer: per-key in-flight cap for every route except the WebSocket ones (they hold the budget for the session, `ws.rs`).
pub(crate) async fn key_inflight(State(st): State<AppState>, req: Request, next: Next) -> Response {
    if matches!(req.uri().path(), "/v1/realtime" | "/v1/audio/stream") {
        return next.run(req).await;
    }
    let cfg = st.cfg.current();
    let guard = match acquire(&st, &cfg, req.headers()) {
        Ok(g) => g,
        Err(r) => return r,
    };
    let resp = next.run(req).await;
    match guard {
        None => resp,
        Some(g) => {
            let (parts, body) = resp.into_parts();
            Response::from_parts(parts, Body::from_stream(Held { inner: Box::pin(body.into_data_stream()), _g: g }))
        }
    }
}

/// Generic text of a server-side error, by status.
fn generic(status: StatusCode) -> &'static str {
    match status {
        StatusCode::BAD_GATEWAY => "the model backend could not be reached",
        StatusCode::GATEWAY_TIMEOUT => "the model backend did not answer in time",
        StatusCode::SERVICE_UNAVAILABLE => "the model is temporarily unavailable",
        _ => "internal error",
    }
}

/// Edge hygiene on a finished response (see the module doc). Client errors of the router itself (401, 403, 404, 413, 429...)
/// keep their text: they describe the client's own request.
pub(crate) fn sanitize_edge(mut resp: Response) -> Response {
    resp.headers_mut().remove("x-resolved-model");
    resp.headers_mut().remove("x-router-model");
    resp.headers_mut().remove("x-swap-duration-ms");
    let status = resp.status();
    if status.as_u16() < 400 {
        return resp;
    }
    let own = resp.extensions().get::<RouterErr>().map(|k| k.0.clone());
    let (kind, msg) = match own {
        Some(k) if status.is_server_error() => (k, generic(status)),
        Some(_) => return resp,
        None if resp.extensions().get::<Proxied>().is_some() => ("upstream_error".to_string(), "the model backend returned an error"),
        None => return resp,
    };
    let mut out = (status, Json(json!({"error": {"type": kind, "message": msg}}))).into_response();
    if let Some(v) = resp.headers().get(header::RETRY_AFTER) {
        out.headers_mut().insert(header::RETRY_AFTER, v.clone());
    }
    out.extensions_mut().insert(RouterErr(kind));
    out
}

/// Layer of the dedicated edge listener: every request is an edge request, whatever headers it carries.
pub async fn force_edge(mut req: Request, next: Next) -> Response {
    req.headers_mut().insert(super::edge::HDR, HeaderValue::from_static("public"));
    next.run(req).await
}
