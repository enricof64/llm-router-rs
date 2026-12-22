//! Browser-borne attacks on the admin API (ARCHITECTURE §18): CSRF and DNS rebinding.
//!
//! * A mutating request (anything but GET/HEAD/OPTIONS) that carries an `Origin` header must come from the admin listener's own
//!   host (`Origin` authority == `Host`) or from an entry of `server.admin_allowed_origins`. Browsers always send `Origin` on
//!   cross-site POSTs; non-browser clients (`curl`, `vram-router ctl`) send none and are not affected.
//! * With no admin token, `Host` must be an IP literal, `localhost` or an allowed entry: a rebinding page reaches the listener
//!   under its own domain name, which this refuses. With a token, an attacker has nothing to ride on, so only the Origin rule applies.
use super::Admin;
use axum::Json;
use axum::extract::{Request, State};
use axum::http::{Method, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use serde_json::json;

fn forbidden(msg: &str) -> Response {
    (StatusCode::FORBIDDEN, Json(json!({"error": msg}))).into_response()
}

/// `host[:port]` of an origin (`http://h:1`) or of a bare allowlist entry, lowercased, without a trailing slash.
fn authority(s: &str) -> String {
    let s = s.trim().to_ascii_lowercase();
    let s = s.split_once("://").map(|(_, r)| r).unwrap_or(&s);
    s.trim_end_matches('/').split('/').next().unwrap_or("").to_string()
}

/// Host part of `host[:port]` (IPv6 literals keep their brackets stripped).
fn host_only(authority: &str) -> &str {
    if let Some(rest) = authority.strip_prefix('[') {
        return rest.split(']').next().unwrap_or("");
    }
    authority.rsplit_once(':').map(|(h, _)| h).unwrap_or(authority)
}

fn is_ip_or_localhost(host: &str) -> bool {
    host == "localhost" || host.parse::<std::net::IpAddr>().is_ok()
}

pub(super) async fn guard(State(a): State<Admin>, req: Request, next: Next) -> Response {
    let cfg = a.st.cfg.current();
    let allowed: Vec<String> = cfg.server.admin_allowed_origins.iter().map(|o| authority(o)).collect();
    let host = req
        .headers()
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .map(authority)
        .or_else(|| req.uri().authority().map(|x| authority(x.as_str())))
        .unwrap_or_default();
    let host_allowed = |h: &str| allowed.iter().any(|x| x == h || x == host_only(h));
    if a.token.is_none() && !(is_ip_or_localhost(host_only(&host)) || host_allowed(&host)) {
        return forbidden("Host not allowed: use the listener's IP address or add the host to server.admin_allowed_origins");
    }
    if !matches!(*req.method(), Method::GET | Method::HEAD | Method::OPTIONS) {
        if let Some(o) = req.headers().get(header::ORIGIN) {
            let o = o.to_str().unwrap_or("");
            let auth = authority(o);
            if o == "null" || !(auth == host || host_allowed(&auth)) {
                return forbidden("cross-origin admin request refused (see server.admin_allowed_origins)");
            }
        }
    }
    next.run(req).await
}
