//! Config management endpoints (ARCHITECTURE §18): reload, validate, apply, history, rollback.
use super::{Admin, audit, jerr};
use crate::scheduler::reload::ReloadError;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::{Json, body::Bytes};
use serde_json::json;

pub(super) fn reload_err(e: ReloadError) -> Response {
    match e {
        ReloadError::Invalid(errors) => {
            (StatusCode::UNPROCESSABLE_ENTITY, Json(json!({"ok": false, "applied": false, "errors": errors}))).into_response()
        }
        ReloadError::NoSource => jerr(StatusCode::CONFLICT, e),
        ReloadError::BadBackup | ReloadError::NotFound(_) => jerr(StatusCode::NOT_FOUND, e),
        ReloadError::Io(_) => jerr(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

fn body_text(b: &Bytes) -> Result<String, Response> {
    String::from_utf8(b.to_vec()).map_err(|_| jerr(StatusCode::BAD_REQUEST, "body must be UTF-8 TOML"))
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
    r: Result<crate::scheduler::reload::ReloadReport, ReloadError>,
) -> Response {
    let who = audit::actor(h);
    match r {
        Ok(rep) => {
            audit::record(a, &who, action, &format!("{subject}{}", rep.diff.summary()), "applied");
            Json(rep).into_response()
        }
        Err(e) => {
            audit::record(a, &who, action, subject.trim_end_matches(": "), &format!("rejected: {e}"));
            reload_err(e)
        }
    }
}

pub(super) async fn reload(State(a): State<Admin>, h: HeaderMap) -> Response {
    let r = a.st.sched.reload_from_file().await;
    finish(&a, &h, "config.reload", "", r)
}

/// No side effects: validator errors plus the structured diff against the active config.
pub(super) async fn validate(State(a): State<Admin>, body: Bytes) -> Response {
    match body_text(&body) {
        Ok(t) => Json(a.st.sched.validate_text(&t)).into_response(),
        Err(r) => r,
    }
}

pub(super) async fn apply(State(a): State<Admin>, h: HeaderMap, body: Bytes) -> Response {
    let text = match body_text(&body) {
        Ok(t) => t,
        Err(r) => return r,
    };
    let r = a.st.sched.apply_text(&text).await;
    finish(&a, &h, "config.apply", "", r)
}

pub(super) async fn history(State(a): State<Admin>) -> Response {
    match a.st.sched.config_history() {
        Ok(b) => Json(json!({"backups": b})).into_response(),
        Err(e) => reload_err(e),
    }
}

pub(super) async fn rollback(State(a): State<Admin>, h: HeaderMap, Path(backup): Path<String>) -> Response {
    let r = a.st.sched.rollback(&backup).await;
    finish(&a, &h, "config.rollback", &format!("to {backup}: "), r)
}
