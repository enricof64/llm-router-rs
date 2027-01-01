//! SSE streams (ARCHITECTURE §19 rules 3, 4, 6, 9): keep-alive comments while a swap/start/slot wait runs, idle-between-chunks
//! timeout, terminal error events, and cancellation on client disconnect.
//!
//! The upstream is read by a task that feeds a bounded channel (backpressure: a slow client slows the upstream read). The task
//! owns the in-flight and activity guards and ends as soon as the body is dropped, so a disconnect drops the upstream request
//! and releases the slot.
use super::{AppState, Attempt, dispatch, resolve_err};
use crate::config::Priority;
use crate::metrics::Trace;
use crate::resolver::RouteCtx;
use crate::scheduler::{ActivityGuard, Admit, Slots};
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

/// Send one chunk to the client, giving up after `wt` (a client that stopped reading must not keep its guards forever).
/// False = the client is gone or too slow: the caller ends the stream, which drops the upstream request and the guards.
async fn send(tx: &Sender<Chunk>, c: Chunk, wt: Option<Duration>) -> bool {
    match wt {
        None => tx.send(c).await.is_ok(),
        Some(d) => matches!(tokio::time::timeout(d, tx.send(c)).await, Ok(Ok(()))),
    }
}

fn write_timeout(cfg: &crate::config::Config) -> Option<Duration> {
    (cfg.server.stream_write_timeout_s > 0).then(|| Duration::from_secs(cfg.server.stream_write_timeout_s))
}

fn body_of(rx: tokio::sync::mpsc::Receiver<Chunk>) -> Body {
    Body::from_stream(futures_util::stream::unfold(rx, |mut rx| async move { rx.recv().await.map(|c| (c, rx)) }))
}

/// Forward upstream chunks unchanged until the upstream ends, goes silent for `idle`, fails, or the client leaves.
#[allow(clippy::too_many_arguments)]
async fn pipe(
    up: reqwest::Response,
    tx: &Sender<Chunk>,
    idle: Duration,
    wt: Option<Duration>,
    tr: &mut Trace,
    rw: (&str, &str),
    translate: Option<usize>,
    edge: bool,
) {
    let ct = up.headers().get(axum::http::header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).map(str::to_string);
    let translate = translate.filter(|_| up.status().is_success());
    let s = super::rewrite::wrap(Box::pin(up.bytes_stream()), ct.as_deref(), rw.0, rw.1);
    let mut s: std::pin::Pin<Box<dyn futures_util::Stream<Item = Result<Bytes, reqwest::Error>> + Send>> =
        if let Some(cap) = translate { Box::pin(super::responses::ResponsesStream::with_cap(s, true, cap)) } else { Box::pin(s) };
    loop {
        let next = tokio::select! {
            _ = tx.closed() => return,
            n = tokio::time::timeout(idle, s.next()) => n,
        };
        match next {
            Err(_) => {
                let _ =
                    send(tx, Ok(event("stream_idle_timeout", &format!("no data from the backend for {}s", idle.as_secs_f64()))), wt).await;
                // The client already got 200; record the real outcome so broken streams do not count as successes.
                tr.set_status(504);
                tr.complete();
                return;
            }
            Ok(None) => {
                tr.complete();
                return;
            }
            Ok(Some(Ok(b))) => {
                tr.chunk(&b);
                if !send(tx, Ok(b), wt).await {
                    return;
                }
            }
            // After the first byte: no fallback, no splicing of another backend (§19 rule 6).
            Ok(Some(Err(e))) => {
                // The error text of the client library can carry the engine URL; an edge client gets no detail at all.
                let e = e.without_url();
                tracing::warn!("upstream stream failed: {e}");
                let msg = if edge { "upstream stream failed".to_string() } else { format!("upstream stream failed: {e}") };
                let _ = send(tx, Ok(event("upstream_error", &msg)), wt).await;
                tr.set_status(502);
                tr.complete();
                return;
            }
        }
    }
}

/// At most `max` bytes of the body, within `limit`; the rest is dropped with the response.
async fn read_prefix(mut up: reqwest::Response, max: usize, limit: Duration) -> String {
    let mut out: Vec<u8> = Vec::new();
    let _ = tokio::time::timeout(limit, async {
        while let Ok(Some(c)) = up.chunk().await {
            out.extend_from_slice(&c);
            if out.len() >= max {
                break;
            }
        }
    })
    .await;
    out.truncate(max);
    String::from_utf8_lossy(&out).into_owned()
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
    cfg: std::sync::Arc<crate::config::Config>,
    headers: axum::http::HeaderMap,
    v: Value,
    path: &'static str,
    model: String,
    prio: Priority,
    est: u64,
    act: ActivityGuard,
    mut tr: Trace,
) -> Response {
    tr.set_stream();
    let resolved = match crate::resolver::Resolver::new(cfg.clone()).resolve(
        &model,
        &RouteCtx { est_tokens: est, has_image: crate::resolver::has_image(&v) },
        &*st.sched,
    ) {
        Ok(r) => r,
        Err(e) => return fail_trace(tr, resolve_err(e)),
    };
    let idle = Duration::from_secs(cfg.server.stream_idle_timeout_s.max(1));
    let wt = write_timeout(&cfg);
    let cap = cfg.server.responses_max_output_bytes as usize;
    let (tx, rx) = tokio::sync::mpsc::channel::<Chunk>(16);
    // Fast path: the primary is Hot and (for ride aliases, which never swap) has a free slot. Nothing to wait for. The slot is
    // claimed atomically here (claim, then dispatch with the claim) so two requests cannot both pass a free-slot check for one
    // slot; the loser sees `SlotsFull` and takes the queued path below, which sends keep-alives while it waits.
    let slots = if super::ride_for(&cfg, &headers, resolved.ride).on() { Slots::Ride } else { Slots::Ordinary };
    let touch = super::touches_ttl(&cfg, &resolved.backend, super::ride_for(&cfg, &headers, resolved.ride));
    let claim = st.sched.backend(&resolved.backend).and_then(|b| match b.try_admit_opts(slots, touch) {
        Admit::Admitted(g) => Some(g),
        _ => None,
    });
    let fast = claim.is_some();
    let edge = super::edge::is_edge(&headers);
    // Test mode never starts a model: skip the keep-alive path (it exists to wait for a start) so a cold model gets the plain 503.
    if fast || st.sched.test_mode_on() {
        return match dispatch(&st, &cfg, &headers, &v, path, &model, prio, est, claim).await {
            Ok((up, att, alias)) => fast_response(up, att, &alias, act, tx, rx, idle, wt, cap, tr, edge),
            Err(r) => fail_trace(tr, r),
        };
    }
    let interval = Duration::from_millis(cfg.server.keepalive_interval_ms.max(1));
    let primary = resolved.backend.clone();
    let alias = resolved.alias.clone();
    let span = tracing::Span::current();
    tokio::spawn(tracing::Instrument::instrument(
        async move {
            let _act = act;
            let mut tr = tr;
            let disp = dispatch(&st, &cfg, &headers, &v, path, &model, prio, est, None);
            tokio::pin!(disp);
            let mut tick = tokio::time::interval(interval);
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            let out = loop {
                tokio::select! {
                    _ = tx.closed() => return,
                    _ = tick.tick() => {
                        if !send(&tx, Ok(Bytes::from_static(b": keepalive\n\n")), wt).await {
                            return;
                        }
                        st.metrics.keepalive_sent();
                    }
                    r = &mut disp => break r,
                }
            };
            match out {
                Ok((up, att, alias)) if up.status().is_success() => {
                    tr.set_alias(&alias);
                    tr.set_backend(&att.backend, att.queue_ms, att.swap_ms, att.fallback);
                    tr.set_status(up.status().as_u16());
                    let _guard = att.guard;
                    pipe(up, &tx, idle, wt, &mut tr, (&att.upstream_model, &alias), att.translate_responses.then_some(cap), edge).await;
                }
                Ok((up, att, alias)) => {
                    tr.set_alias(&alias);
                    tr.set_backend(&att.backend, att.queue_ms, att.swap_ms, att.fallback);
                    tr.set_status(up.status().as_u16());
                    tr.complete();
                    let status = up.status();
                    let text = tokio::select! {
                        _ = tx.closed() => return,
                        t = read_prefix(up, 4096, Duration::from_secs(5)) => t,
                    };
                    let text: String = text.chars().take(512).collect();
                    // An edge client never sees the engine's error text or the backend name.
                    let msg = if edge {
                        format!("the model backend returned {status}")
                    } else {
                        format!("{} returned {status}: {text}", att.backend)
                    };
                    let _ = send(&tx, Ok(event("upstream_error", &msg)), wt).await;
                    let _ = send(&tx, Ok(Bytes::from_static(b"data: [DONE]\n\n")), wt).await;
                }
                Err(r) => {
                    tr.set_status(r.status().as_u16());
                    tr.complete();
                    let r = if edge { super::limits::sanitize_edge(r) } else { r };
                    let msg = error_message(r).await;
                    let _ = send(&tx, Ok(event("backend_unavailable", &msg)), wt).await;
                    let _ = send(&tx, Ok(Bytes::from_static(b"data: [DONE]\n\n")), wt).await;
                }
            }
        },
        span,
    ));
    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache")
        .header("x-accel-buffering", "no")
        .header("x-resolved-model", HeaderValue::from_str(&primary).unwrap_or(HeaderValue::from_static("")))
        .header("x-router-model", HeaderValue::from_str(&primary).unwrap_or(HeaderValue::from_static("")))
        .header("x-alias", HeaderValue::from_str(&alias).unwrap_or(HeaderValue::from_static("")))
        .body(body_of(rx))
        .unwrap()
}

fn fail_trace(mut tr: Trace, r: Response) -> Response {
    tr.set_status(r.status().as_u16());
    tr.complete();
    r
}

#[allow(clippy::too_many_arguments)]
fn fast_response(
    up: reqwest::Response,
    a: Attempt,
    alias: &str,
    act: ActivityGuard,
    tx: Sender<Chunk>,
    rx: tokio::sync::mpsc::Receiver<Chunk>,
    idle: Duration,
    wt: Option<Duration>,
    cap: usize,
    mut tr: Trace,
    edge: bool,
) -> Response {
    tr.set_alias(alias);
    tr.set_backend(&a.backend, a.queue_ms, a.swap_ms, a.fallback);
    tr.set_status(up.status().as_u16());
    let rb = Response::builder().status(up.status().as_u16());
    let mut rb = super::headers::copy_response_headers(rb, up.headers(), a.upstream_model != alias || a.translate_responses, &[]);
    rb = rb
        .header("x-resolved-model", HeaderValue::from_str(&a.backend).unwrap_or(HeaderValue::from_static("")))
        .header("x-router-model", HeaderValue::from_str(&a.backend).unwrap_or(HeaderValue::from_static("")))
        .header("x-swap-duration-ms", a.swap_ms.to_string())
        .header("x-alias", HeaderValue::from_str(alias).unwrap_or(HeaderValue::from_static("")));
    let span = tracing::Span::current();
    let (up_model, alias_owned, translate) = (a.upstream_model.clone(), alias.to_string(), a.translate_responses.then_some(cap));
    tokio::spawn(tracing::Instrument::instrument(
        async move {
            let _g = (a.guard, act);
            pipe(up, &tx, idle, wt, &mut tr, (&up_model, &alias_owned), translate, edge).await;
        },
        span,
    ));
    rb.body(body_of(rx)).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A client that never reads: the pipe must give up after the write deadline instead of holding its guards forever.
    #[tokio::test]
    async fn pipe_gives_up_on_a_client_that_stops_reading() {
        let app = axum::Router::new().route(
            "/",
            axum::routing::get(|| async {
                let s = futures_util::stream::unfold(0u32, |i| async move {
                    Some((Ok::<_, std::io::Error>(Bytes::from(format!("data: {i}\n\n"))), i + 1))
                });
                axum::response::Response::builder().header("content-type", "text/event-stream").body(Body::from_stream(s)).unwrap()
            }),
        );
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/", l.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
        let up = reqwest::get(&url).await.unwrap();
        let (tx, _rx_never_read) = tokio::sync::mpsc::channel::<Chunk>(2);
        let mut tr = crate::metrics::Metrics::new(10).begin("t".into(), "m", "interactive");
        let done = tokio::time::timeout(
            Duration::from_secs(10),
            pipe(up, &tx, Duration::from_secs(30), Some(Duration::from_millis(300)), &mut tr, ("m", "a"), None, false),
        )
        .await;
        assert!(done.is_ok(), "pipe kept waiting on a client that does not read");
    }
}
