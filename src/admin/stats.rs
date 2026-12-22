//! `GET /admin/api/stats/daily?days=N`: persisted daily aggregates (ARCHITECTURE §20). Names, counters and timings only.
use super::Admin;
use axum::Json;
use axum::extract::{Query, State};
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
pub(super) struct DailyQuery {
    days: Option<u32>,
}

/// Newest day first; `days` defaults to 30 and is clamped to the retention. Pending counters are flushed first.
pub(super) async fn daily(State(a): State<Admin>, Query(q): Query<DailyQuery>) -> Json<Value> {
    Json(a.st.metrics.daily().report(crate::metrics::now_ms(), q.days.unwrap_or(30)).await)
}
