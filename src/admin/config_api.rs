//! Config management endpoints (ARCHITECTURE §18): reload, validate, apply, history, rollback.
use super::{Admin, audit, jerr};
use crate::scheduler::reload::ReloadError;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::{Json, body::Bytes};
use serde_json::json;

/// Parser errors quote the offending source line, which may hold a literal credential. Keep only where the problem is.
pub(super) fn scrub(msg: &str) -> String {
    let Some(i) = msg.find("parse error") else { return msg.to_string() };
    let loc = msg.find(" at line ").map(|p| &msg[p..]).and_then(|t| {
        let end = t.find(['\n', ':']).unwrap_or(t.len());
        let seg = t[..end].trim_end_matches([',', ' ']);
        (seg.contains("column") || seg.contains("line")).then(|| seg.to_string())
    });
    let loc = loc.unwrap_or_default();
    format!("{}parse error{loc}: the configuration is not valid (details withheld: they can quote config values)", &msg[..i])
}

pub(super) fn scrub_all(v: &[String]) -> Vec<String> {
    v.iter().map(|m| scrub(m)).collect()
}

pub(super) fn reload_err(e: ReloadError) -> Response {
    let e = match e {
        ReloadError::Invalid(v) => ReloadError::Invalid(scrub_all(&v)),
        o => o,
    };
    match e {
        ReloadError::Invalid(errors) => {
            (StatusCode::UNPROCESSABLE_ENTITY, Json(json!({"ok": false, "applied": false, "errors": errors}))).into_response()
        }
        ReloadError::NoSource | ReloadError::Conflict(_) => jerr(StatusCode::CONFLICT, e),
        ReloadError::BadBackup | ReloadError::NotFound(_) => jerr(StatusCode::NOT_FOUND, e),
        ReloadError::Io(_) => jerr(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

/// Config text bodies must declare `application/json` or `application/toml`: neither is a CORS-safelisted type, so a page on
/// another origin cannot send them without a preflight (which the admin listener never answers). `text/plain` and form types
/// are the classic cross-site POST and are refused.
fn require_declared_type(h: &HeaderMap) -> Result<(), Response> {
    let ct = h.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or("").to_ascii_lowercase();
    let essence = ct.split(';').next().unwrap_or("").trim();
    if matches!(essence, "application/json" | "application/toml") {
        Ok(())
    } else {
        Err(jerr(StatusCode::UNSUPPORTED_MEDIA_TYPE, "Content-Type must be application/json or application/toml"))
    }
}

fn body_text(b: &Bytes) -> Result<String, Response> {
    String::from_utf8(b.to_vec()).map_err(|_| jerr(StatusCode::BAD_REQUEST, "body must be UTF-8 TOML"))
}

/// After a successful config change: drop the persisted `/key/update` overlay of every key whose `allowed_aliases` changed in
/// the file, so a revocation written in the file is not silently overridden (and say so in the audit log).
pub(super) fn reconcile_overlays(a: &Admin, before: &crate::config::Config, who: &str) {
    let dropped = a.st.api.drop_stale_overlays(before, &a.st.cfg.current());
    if !dropped.is_empty() {
        audit::record(a, who, "key.overlay_dropped", &dropped.join(","), "allowed_aliases changed in the config file");
    }
}

/// Current config text (env-var references only, never secrets).
pub(super) async fn get_config(State(a): State<Admin>) -> Response {
    match a.st.sched.config_text() {
        Some(t) => ([(header::CONTENT_TYPE, "text/plain; charset=utf-8")], t).into_response(),
        None => jerr(StatusCode::CONFLICT, ReloadError::NoSource),
    }
}

/// Audit the outcome of a config action and turn it into the HTTP response.
fn finish(
    a: &Admin,
    h: &HeaderMap,
    action: &str,
    subject: &str,
    before: &crate::config::Config,
    r: Result<crate::scheduler::reload::ReloadReport, ReloadError>,
) -> Response {
    let who = audit::actor(h);
    match r {
        Ok(rep) => {
            reconcile_overlays(a, before, &who);
            audit::record(a, &who, action, &format!("{subject}{}", rep.diff.summary()), "applied");
            Json(rep).into_response()
        }
        Err(e) => {
            let e = match e {
                ReloadError::Invalid(v) => ReloadError::Invalid(scrub_all(&v)),
                o => o,
            };
            audit::record(a, &who, action, subject.trim_end_matches(": "), &format!("rejected: {e}"));
            reload_err(e)
        }
    }
}

pub(super) async fn reload(State(a): State<Admin>, h: HeaderMap) -> Response {
    let before = a.st.cfg.current();
    let r = a.st.sched.reload_from_file().await;
    finish(&a, &h, "config.reload", "", &before, r)
}

/// No side effects: validator errors plus the structured diff against the active config.
pub(super) async fn validate(State(a): State<Admin>, h: HeaderMap, body: Bytes) -> Response {
    if let Err(r) = require_declared_type(&h) {
        return r;
    }
    match body_text(&body) {
        Ok(t) => {
            let mut r = a.st.sched.validate_text(&t);
            r.errors = scrub_all(&r.errors);
            r.warnings = scrub_all(&r.warnings);
            Json(r).into_response()
        }
        Err(r) => r,
    }
}

pub(super) async fn apply(State(a): State<Admin>, h: HeaderMap, body: Bytes) -> Response {
    if let Err(r) = require_declared_type(&h) {
        return r;
    }
    let text = match body_text(&body) {
        Ok(t) => t,
        Err(r) => return r,
    };
    let before = a.st.cfg.current();
    let r = a.st.sched.apply_text(&text).await;
    finish(&a, &h, "config.apply", "", &before, r)
}

pub(super) async fn history(State(a): State<Admin>) -> Response {
    match a.st.sched.config_history() {
        Ok(b) => Json(json!({"backups": b})).into_response(),
        Err(e) => reload_err(e),
    }
}

pub(super) async fn rollback(State(a): State<Admin>, h: HeaderMap, Path(backup): Path<String>) -> Response {
    let before = a.st.cfg.current();
    let r = a.st.sched.rollback(&backup).await;
    finish(&a, &h, "config.rollback", &format!("to {backup}: "), &before, r)
}
