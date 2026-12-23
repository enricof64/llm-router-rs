//! Authentication from headers before any request body is read, and the keyless-compat reach rule (review findings 3, 6, 17).
//!
//! A client without a valid key never gets a body parsed: with keys configured it is refused (401) from the headers alone, and
//! the only keyless callers left (the open gateway, trusted-internal compat clients) are capped at `server.max_unauth_body_bytes`.
//! Valid keys keep the large limit of the router (JSON up to `max(max_retryable_body_bytes, 64 MiB)`, audio uploads up to
//! `max_upload_bytes`).
use super::{AppState, TRUSTED_HDR, alias_label, bearer, edge, err, fail, find_key, priority, req_id};
use crate::config::{Alias, Config, Tier};
use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{Method, StatusCode, header};
use axum::middleware::Next;
use axum::response::Response;
use futures_util::StreamExt;

/// True when `name` (a model or an alias, followed transitively) can only ever route to local models: a keyless trusted
/// compat client may use those, never a remote/API model or an alias that lists one anywhere (target, fallback, overflow).
pub(crate) fn local_only(cfg: &Config, name: &str) -> bool {
    fn go(cfg: &Config, name: &str, depth: u8) -> bool {
        if depth > 3 {
            return false;
        }
        if let Some(al) = cfg.aliases.get(name) {
            let targets: Vec<&str> = match al {
                Alias::Active { fallback, .. } => vec![fallback.as_str()],
                // `preferred` is what the resolver starts when no candidate is hot: it may be outside `candidates`.
                Alias::Affinity { candidates, preferred, .. } => candidates.iter().chain([preferred]).map(String::as_str).collect(),
                Alias::Pinned { target, fallbacks, .. } => {
                    std::iter::once(target.as_str()).chain(fallbacks.iter().map(String::as_str)).collect()
                }
                Alias::Spillover { primary, overflow_target, .. } => vec![primary.as_str(), overflow_target.as_str()],
            };
            return targets.iter().all(|t| go(cfg, t, depth + 1));
        }
        cfg.models.get(name).is_some_and(|m| m.tier != Tier::Remote && m.cpu_fallback.as_deref().is_none_or(|f| go(cfg, f, depth + 1)))
    }
    go(cfg, name, 0)
}

/// Caps a request body: more than `max` bytes fails the read (the extractor answers 400/413).
pub(crate) fn limit_body(body: Body, max: u64) -> Body {
    let mut seen = 0u64;
    Body::from_stream(body.into_data_stream().map(move |r| {
        let b = r.map_err(std::io::Error::other)?;
        seen += b.len() as u64;
        if seen > max { Err(std::io::Error::other("request body too large")) } else { Ok(b) }
    }))
}

/// Middleware of the public router for every method that carries a body.
pub(crate) async fn pre_auth(State(st): State<AppState>, req: Request, next: Next) -> Response {
    // Public edge (`X-Edge`, set by the Internet-facing proxy): every method, before anything else. Admin/management paths are
    // 404; `/health` stays open; everything else needs a valid `public` key (keyless and trusted-internal access never count).
    if edge::is_edge(req.headers()) {
        if let Some(r) = edge::path_gate(req.headers(), req.uri().path()) {
            return r;
        }
        if req.uri().path() != "/health" {
            let cfg = st.cfg.current();
            if let Some(r) = edge::check(&cfg, req.headers()) {
                if let Some(name) = edge::refused_key(&cfg, req.headers()) {
                    st.metrics.events().note("edge_refused", None, false, &format!("key {name} is not public"));
                }
                return r;
            }
            // Edge bodies are small: JSON requests are capped at `server.edge_max_body_bytes` (the multipart transcription upload
            // keeps its own limits).
            if req.uri().path() != "/v1/audio/transcriptions" {
                let max = cfg.server.edge_max_body_bytes;
                let declared = req.headers().get(header::CONTENT_LENGTH).and_then(|v| v.to_str().ok()).and_then(|v| v.parse::<u64>().ok());
                if declared.is_some_and(|n| n > max) {
                    return err(StatusCode::PAYLOAD_TOO_LARGE, "payload_too_large", "request body exceeds server.edge_max_body_bytes");
                }
                let (parts, body) = req.into_parts();
                return next.run(Request::from_parts(parts, limit_body(body, max))).await;
            }
        }
        return next.run(req).await;
    }
    if matches!(*req.method(), Method::GET | Method::HEAD | Method::OPTIONS) {
        return next.run(req).await;
    }
    let cfg = st.cfg.current();
    let h = req.headers();
    if !cfg.server.api_keys.is_empty() {
        if find_key(&cfg, h).is_some() {
            return next.run(req).await;
        }
        // Only a keyless trusted-internal caller (compat listener, `compat_auth = "none"`) may go on; a presented but
        // unknown token is refused like anywhere else.
        if !(h.contains_key(TRUSTED_HDR) && bearer(h).is_none()) {
            return refuse(&st, &cfg, req).await;
        }
    }
    // Audio uploads are exempt from the keyless cap: llama-swap style clients post large files without a key and the handler
    // enforces its own `max_retryable_body_bytes` / `max_upload_bytes` limits (it never parses them as JSON).
    if req.uri().path() == "/v1/audio/transcriptions" {
        return next.run(req).await;
    }
    let max = cfg.server.max_unauth_body_bytes;
    let declared = h.get(header::CONTENT_LENGTH).and_then(|v| v.to_str().ok()).and_then(|v| v.parse::<u64>().ok());
    if declared.is_some_and(|n| n > max) {
        return err(
            StatusCode::PAYLOAD_TOO_LARGE,
            "payload_too_large",
            "request body exceeds server.max_unauth_body_bytes for a request without a valid key",
        );
    }
    let (parts, body) = req.into_parts();
    next.run(Request::from_parts(parts, limit_body(body, max))).await
}

/// 401 for a request without a valid key. The rejection is still recorded (per-key `none`, alias label): the model name is
/// read only from a small JSON body (<= 64 KiB declared, 5 s), never from anything larger or slower.
async fn refuse(st: &AppState, cfg: &Config, req: Request) -> Response {
    const PEEK: u64 = 64 * 1024;
    let h = req.headers();
    let json = h.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).is_some_and(|c| c.starts_with("application/json"));
    let declared = h.get(header::CONTENT_LENGTH).and_then(|v| v.to_str().ok()).and_then(|v| v.parse::<u64>().ok());
    let (id, prio) = (req_id(h).to_string(), priority(h));
    let mut model = String::new();
    if json && declared.is_some_and(|n| n <= PEEK) {
        let body = req.into_body();
        if let Ok(Ok(b)) = tokio::time::timeout(std::time::Duration::from_secs(5), axum::body::to_bytes(body, PEEK as usize)).await {
            model = serde_json::from_slice::<serde_json::Value>(&b)
                .ok()
                .and_then(|v| v["model"].as_str().map(str::to_string))
                .unwrap_or_default();
        }
    }
    let tr = st.metrics.begin(id, &alias_label(cfg, &model), prio.label());
    fail(tr, err(StatusCode::UNAUTHORIZED, "invalid_api_key", "invalid or missing bearer token"))
}
