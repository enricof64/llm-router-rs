//! Audit log of management actions: one JSON line per config apply/rollback/reload, structured edit, key change and
//! maintenance toggle, appended to `<config path>.audit.jsonl` (rotated to `.1` past [`MAX_BYTES`]).
//!
//! Lines carry time, actor, action, a names-only summary and the result. Never secrets: no key material, no config
//! values, no request content. `actor` is whatever the caller put in the optional `x-admin-actor` header (sanitised); it is
//! a label for humans, not an authenticated identity.
use super::Admin;
use axum::http::HeaderMap;
use serde_json::{Value, json};
use std::io::Write;
use std::path::PathBuf;

/// Rotate when the file grows past this size (one previous generation is kept as `<file>.1`).
pub const MAX_BYTES: u64 = 1024 * 1024;
const MAX_ACTOR: usize = 64;
const MAX_FIELD: usize = 400;

pub fn actor(h: &HeaderMap) -> String {
    let raw = h.get("x-admin-actor").and_then(|v| v.to_str().ok()).unwrap_or("");
    let s: String = raw.chars().filter(|c| !c.is_control()).take(MAX_ACTOR).collect();
    let s = s.trim().to_string();
    if s.is_empty() { "admin".into() } else { s }
}

fn path(h: &crate::config::ConfigHandle) -> Option<PathBuf> {
    let p = h.meta.path.lock().unwrap().clone()?;
    let mut name = p.file_name()?.to_os_string();
    name.push(".audit.jsonl");
    Some(p.with_file_name(name))
}

fn clip(s: &str) -> String {
    s.chars().filter(|c| !c.is_control()).take(MAX_FIELD).collect()
}

/// Proleptic Gregorian date from days since 1970-01-01 (Howard Hinnant's civil_from_days).
pub(crate) fn iso(ms: u64) -> String {
    let secs = (ms / 1000) as i64;
    let (days, rem) = (secs.div_euclid(86400), secs.rem_euclid(86400));
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

/// Append one line. Failures are logged and never fail the action that was already done.
pub(super) fn record(a: &Admin, actor: &str, action: &str, summary: &str, result: &str) {
    record_in(&a.st.cfg, actor, action, summary, result)
}

/// Same as [`record`] for callers without an `Admin` (the management API on the main listener).
pub fn record_in(h: &crate::config::ConfigHandle, actor: &str, action: &str, summary: &str, result: &str) {
    let Some(p) = path(h) else { return };
    let now = crate::metrics::now_ms();
    let line =
        json!({"time_ms": now, "time": iso(now), "actor": actor, "action": action, "summary": clip(summary), "result": clip(result)});
    if std::fs::metadata(&p).map(|m| m.len() > MAX_BYTES).unwrap_or(false) {
        let mut old = p.clone().into_os_string();
        old.push(".1");
        let _ = std::fs::rename(&p, PathBuf::from(old));
    }
    let r = std::fs::OpenOptions::new().create(true).append(true).open(&p).and_then(|mut f| writeln!(f, "{line}"));
    if let Err(e) = r {
        tracing::warn!("audit log write failed: {e}");
    }
}

/// Newest first, up to `limit` lines across the current and the previous generation.
pub(super) fn read(a: &Admin, limit: usize) -> Vec<Value> {
    let Some(p) = path(&a.st.cfg) else { return vec![] };
    let mut old = p.clone().into_os_string();
    old.push(".1");
    let mut out: Vec<Value> = Vec::new();
    for f in [p, PathBuf::from(old)] {
        if let Ok(t) = std::fs::read_to_string(&f) {
            out.extend(t.lines().rev().filter_map(|l| serde_json::from_str::<Value>(l).ok()).take(limit));
        }
        if out.len() >= limit {
            break;
        }
    }
    out.truncate(limit);
    out
}
