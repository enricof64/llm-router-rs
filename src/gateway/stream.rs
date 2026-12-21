//! SSE streams (ARCHITECTURE §19 rules 3, 4, 6, 9): keep-alive comments while a swap/start/slot wait runs, idle-between-chunks
//! timeout, terminal error events, and cancellation on client disconnect.
//!
//! The upstream is read by a task that feeds a bounded channel (backpressure: a slow client slows the upstream read). The task
//! owns the in-flight and activity guards and ends as soon as the body is dropped, so a disconnect drops the upstream request
//! and releases the slot.
use super::{AppState, Attempt, dispatch, resolve_err};
use crate::config::Priority;
use crate::resolver::RouteCtx;
use crate::scheduler::{ActivityGuard, BackendState};
use axum::body::{Body, Bytes};
use axum::http::{HeaderValue, StatusCode};
use axum::response::Response;
use futures_util::StreamExt;
use serde_json::{Value, json};
use std::time::Duration;
use tokio::sync::mpsc::Sender;

type Chunk = Result<Bytes, std::io::Error>;

pub fn wants_stream(path: &str, v: &Value) -> bool {
    matches!(path, "/chat/completions" | "/completions" | "/responses") && v.get("stream").and_then(Value::as_bool) == Some(true)
}

fn event(kind: &str, msg: &str) -> Bytes {
    Bytes::from(format!("data: {}\n\n", json!({"error": {"type": kind, "message": msg}})))
}

fn body_of(rx: tokio::sync::mpsc::Receiver<Chunk>) -> Body {
    Body::from_stream(futures_util::stream::unfold(rx, |mut rx| async move { rx.recv().await.map(|c| (c, rx)) }))
}

/// Forward upstream chunks unchanged until the upstream ends, goes silent for `idle`, fails, or the client leaves.
async fn pipe(up: reqwest::Response, tx: &Sender<Chunk>, idle: Duration) {
    let mut s = up.bytes_stream();
    loop {
        let next = tokio::select! {
            _ = tx.closed() => return,
            n = tokio::time::timeout(idle, s.next()) => n,
        };
        match next {
            Err(_) => {
                let _ = tx.send(Ok(event("stream_idle_timeout", &format!("no data from the backend for {}s", idle.as_secs_f64())))).await;
                return;
            }
            Ok(None) => return,
            Ok(Some(Ok(b))) => {
                if tx.send(Ok(b)).await.is_err() {
                    return;
                }
            }
            // After the first byte: no fallback, no splicing of another backend (§19 rule 6).
            Ok(Some(Err(e))) => {
                let _ = tx.send(Ok(event("upstream_error", &format!("upstream stream failed: {e}")))).await;
                return;
            }
        }
    }
}

async fn error_message(r: Response) -> String {
    let b = axum::body::to_bytes(r.into_body(), 16 * 1024).await.unwrap_or_default();
    serde_json::from_slice::<Value>(&b)
        .ok()
        .and_then(|v| v["error"]["message"].as_str().map(str::to_string))
        .unwrap_or_else(|| String::from_utf8_lossy(&b).into_owned())
}

#[allow(clippy::too_many_arguments)]
pub async fn route(
    st: AppState,
    headers: axum::http::HeaderMap,
    v: Value,
    path: &'static str,
    model: String,
    prio: Priority,
    est: u64,
    act: ActivityGuard,
) -> Response {
    let resolved = match st.resolver.resolve(&model, &RouteCtx { est_tokens: est }, &*st.sched) {
        Ok(r) => r,
        Err(e) => return resolve_err(e),
    };
    let idle = Duration::from_secs(st.cfg.server.stream_idle_timeout_s.max(1));
    let (tx, rx) = tokio::sync::mpsc::channel::<Chunk>(16);
    // Fast path: the primary is Hot and (for ride aliases, which never swap) has a free slot. Nothing to wait for.
    let fast = st
        .sched
        .backend(&resolved.backend)
        .is_some_and(|b| b.state() == BackendState::Hot && (!resolved.ride || b.in_flight() < b.cfg.max_concurrency as usize));
    if fast {
        return match dispatch(&st, &headers, &v, path, &model, prio, est).await {
            Ok((up, att, alias)) => fast_response(up, att, &alias, act, tx, rx, idle),
            Err(r) => r,
        };
    }
    let interval = Duration::from_millis(st.cfg.server.keepalive_interval_ms.max(1));
    let primary = resolved.backend.clone();
    let alias = resolved.alias.clone();
    tokio::spawn(async move {
        let _act = act;
        let disp = dispatch(&st, &headers, &v, path, &model, prio, est);
        tokio::pin!(disp);
        let mut tick = tokio::time::interval(interval);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let out = loop {
            tokio::select! {
                _ = tx.closed() => return,
                _ = tick.tick() => {
                    if tx.send(Ok(Bytes::from_static(b": keepalive\n\n"))).await.is_err() {
                        return;
                    }
                }
                r = &mut disp => break r,
            }
        };
        match out {
            Ok((up, att, _)) if up.status().is_success() => {
                let _guard = att.guard;
                pipe(up, &tx, idle).await;
            }
            Ok((up, att, _)) => {
                let status = up.status();
                let text = up.text().await.unwrap_or_default();
                let text: String = text.chars().take(512).collect();
                let _ = tx.send(Ok(event("upstream_error", &format!("{} returned {status}: {text}", att.backend)))).await;
                let _ = tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;
            }
            Err(r) => {
                let msg = error_message(r).await;
                let _ = tx.send(Ok(event("backend_unavailable", &msg))).await;
                let _ = tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;
            }
        }
    });
    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache")
        .header("x-accel-buffering", "no")
        .header("x-resolved-model", HeaderValue::from_str(&primary).unwrap())
        .header("x-alias", HeaderValue::from_str(&alias).unwrap_or(HeaderValue::from_static("")))
        .body(body_of(rx))
        .unwrap()
}

fn fast_response(
    up: reqwest::Response,
    a: Attempt,
    alias: &str,
    act: ActivityGuard,
    tx: Sender<Chunk>,
    rx: tokio::sync::mpsc::Receiver<Chunk>,
    idle: Duration,
) -> Response {
    let mut rb = Response::builder().status(up.status().as_u16());
    for (k, v) in up.headers() {
        if matches!(k.as_str(), "connection" | "transfer-encoding" | "content-length" | "keep-alive") {
            continue;
        }
        rb = rb.header(k, v);
    }
    rb = rb
        .header("x-resolved-model", HeaderValue::from_str(&a.backend).unwrap())
        .header("x-swap-duration-ms", a.swap_ms.to_string())
        .header("x-alias", HeaderValue::from_str(alias).unwrap_or(HeaderValue::from_static("")));
    tokio::spawn(async move {
        let _g = (a.guard, act);
        pipe(up, &tx, idle).await;
    });
    rb.body(body_of(rx)).unwrap()
}
