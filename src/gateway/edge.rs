//! Public-edge requests (ARCHITECTURE §20, "Public edge keys").
//!
//! A reverse proxy that exposes the router to the Internet marks every request it forwards with `X-Edge: public` (and strips
//! the client's own copy first). The router trusts that header ONLY for what it can restrict: an edge request may be
//! authenticated only by a key with `public = true`, never keyless, and never reaches an administration or management route.
//! Internal listeners and clients never send the header. A request carrying the header with ANY value is treated as an edge
//! request (fail closed).
use super::{bearer, err, find_key};
use crate::config::Config;
use axum::extract::Request;
use axum::http::{HeaderMap, StatusCode};
use axum::middleware::Next;
use axum::response::Response;

/// The marker header (lower case).
pub(crate) const HDR: &str = "x-edge";

/// True when the proxy marked this request as coming from the Internet.
pub(crate) fn is_edge(h: &HeaderMap) -> bool {
    h.contains_key(HDR)
}

/// Routes that must never answer an edge request, whatever key it carries (defence in depth: the listener normally is not
/// even reachable through the public proxy).
pub(crate) fn blocked_path(path: &str) -> bool {
    let p = path.trim_start_matches('/');
    let first = p.split('/').next().unwrap_or("");
    // the LiteLLM-style `/v1/model/info` alias of the management API
    p.starts_with("v1/model/") || matches!(first, "admin" | "model" | "key" | "upstream" | "api" | "running" | "metrics" | "unload" | "ui")
}

/// `None` = the request may go on. An edge request needs a valid key whose `public` flag is set; the key NAME (never the
/// secret) is logged when a non-public key is refused.
pub(crate) fn check(cfg: &Config, h: &HeaderMap) -> Option<Response> {
    if !is_edge(h) {
        return None;
    }
    if bearer(h).is_none() {
        return Some(err(StatusCode::UNAUTHORIZED, "invalid_api_key", "a key is required on the public edge"));
    }
    let Some((k, _)) = find_key(cfg, h) else {
        return Some(err(StatusCode::UNAUTHORIZED, "invalid_api_key", "invalid or missing bearer token"));
    };
    if !k.public {
        tracing::warn!(key = %k.name, "edge request refused: key is not public");
        return Some(err(StatusCode::FORBIDDEN, "key_not_public", "this key may not be used through the public edge"));
    }
    None
}

/// Name of the key refused by [`check`] (for the event ring), or None.
pub(crate) fn refused_key(cfg: &Config, h: &HeaderMap) -> Option<String> {
    find_key(cfg, h).filter(|(k, _)| !k.public).map(|(k, _)| k.name.clone())
}

fn not_found() -> Response {
    err(StatusCode::NOT_FOUND, "not_found", "not found")
}

/// Layer for listeners that are never meant to be reached through the public proxy (admin, compat llama-swap routes): an edge
/// request gets 404 on every path.
pub async fn reject_edge(req: Request, next: Next) -> Response {
    if is_edge(req.headers()) { not_found() } else { next.run(req).await }
}

/// 404 for an edge request to an admin/management path, else None.
pub(crate) fn path_gate(h: &HeaderMap, path: &str) -> Option<Response> {
    (is_edge(h) && blocked_path(path)).then(not_found)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocked_paths() {
        for p in [
            "/admin/api/keys",
            "/model/new",
            "/model/info",
            "/key/update",
            "/upstream/x/y",
            "/api/models/unload/x",
            "/running",
            "/metrics",
            "/unload",
            "/ui",
            "/v1/model/info",
            "//admin",
            "/ui/",
        ] {
            assert!(blocked_path(p), "{p}");
        }
        for p in ["/v1/models", "/v1/chat/completions", "/health", "/assets/a.js", "/models"] {
            assert!(!blocked_path(p), "{p}");
        }
    }
}
