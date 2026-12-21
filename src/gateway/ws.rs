//! WebSocket proxy (ARCHITECTURE §19): `GET /v1/realtime` and `GET /v1/audio/stream`, `?model=<alias|model>`.
//!
//! The model is resolved and acquired like any other request, and the upstream socket is connected *before* the client
//! upgrade is answered, so unknown models, auth failures, swap failures and fallbacks are plain HTTP errors/decisions made
//! before the first frame. After the upgrade, frames are relayed one at a time in both directions (no queue, so a slow peer
//! applies backpressure to the other). One `InFlightGuard` plus one `ActivityGuard` live as long as the session: a swap drains
//! behind it, and a client disconnect closes the upstream socket. Never two backends in one session.
//!
//! Idle policy: a session with no text/binary frame in either direction for `server.ws_idle_timeout_s` is closed (1001);
//! pings go to both peers every half of that, so intermediaries keep the connection open but pongs do not count as traffic.
//! Upstream `wss://` needs a TLS connector this build does not include: use `ws://` (plain, local) engines.
use super::{AppState, Attempt, Prep, authorize, err, prepare, priority, req_id, resolve_err};
use crate::resolver::RouteCtx;
use crate::scheduler::{ActivityGuard, InFlightGuard};
use axum::Router;
use axum::extract::ws::{CloseFrame, Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Query, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use futures_util::{SinkExt, StreamExt};
use std::collections::HashMap;
use std::time::Duration;
use tokio::net::TcpStream;
use tokio::time::Instant;
use tokio_tungstenite::tungstenite::Message as UMsg;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::protocol::CloseFrame as UClose;
use tokio_tungstenite::tungstenite::protocol::frame::coding::CloseCode;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream};

type Upstream = WebSocketStream<MaybeTlsStream<TcpStream>>;

/// The route family (merged into the public router).
pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/v1/realtime", get(|s, h, q, w| ws_route(s, h, q, w, "/realtime")))
        .route("/v1/audio/stream", get(|s, h, q, w| ws_route(s, h, q, w, "/audio/stream")))
}

fn ws_url(base: &str, path: &str) -> String {
    let b = base.trim_end_matches('/');
    let b = if let Some(r) = b.strip_prefix("https://") {
        format!("wss://{r}")
    } else if let Some(r) = b.strip_prefix("http://") {
        format!("ws://{r}")
    } else {
        b.to_string()
    };
    format!("{b}{path}")
}

async fn ws_route(
    State(st): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
    ws: WebSocketUpgrade,
    path: &'static str,
) -> Response {
    let Some(model) = q.get("model").cloned() else {
        return err(StatusCode::BAD_REQUEST, "missing_model", "WebSocket request needs a `model` query parameter");
    };
    let cfg = st.cfg.current();
    if let Some(r) = authorize(&cfg, &headers, &model) {
        return r;
    }
    let prio = priority(&headers);
    let resolved = match crate::resolver::Resolver::new(cfg.clone()).resolve(&model, &RouteCtx { est_tokens: 0 }, &*st.sched) {
        Ok(r) => r,
        Err(e) => return resolve_err(e),
    };
    let act = st.sched.begin_request(prio);
    let mut last = err(StatusCode::SERVICE_UNAVAILABLE, "backend_unavailable", "no backend");
    let cands: Vec<String> = std::iter::once(resolved.backend.clone()).chain(resolved.fallbacks.iter().cloned()).collect();
    for cand in cands {
        let att = match prepare(&st, &cfg, &cand, prio, false, req_id(&headers)).await {
            Ok(a) => a,
            Err(Prep::Fail(r)) => {
                last = r;
                continue;
            }
            Err(Prep::Retry) => continue,
        };
        match connect_upstream(&att, path).await {
            Ok(up) => {
                let Attempt { backend, swap_ms, guard, .. } = att;
                let idle = Duration::from_secs(cfg.server.ws_idle_timeout_s.max(1));
                let mut resp = ws.on_upgrade(move |sock| relay(sock, up, guard, act, idle));
                let h = resp.headers_mut();
                if let Ok(v) = HeaderValue::from_str(&backend) {
                    h.insert("x-resolved-model", v);
                }
                h.insert("x-swap-duration-ms", HeaderValue::from(swap_ms));
                if let Ok(v) = HeaderValue::from_str(&resolved.alias) {
                    h.insert("x-alias", v);
                }
                return resp.into_response();
            }
            Err(e) => last = err(StatusCode::BAD_GATEWAY, "upstream_unreachable", format!("{cand}: {e}")),
        }
    }
    last
}

async fn connect_upstream(att: &Attempt, path: &str) -> Result<Upstream, String> {
    let mut req = ws_url(&att.ep.base_url, path).into_client_request().map_err(|e| e.to_string())?;
    if let Some((k, v)) = &att.ep.auth_header {
        if let (Ok(k), Ok(v)) = (header::HeaderName::from_bytes(k.as_bytes()), HeaderValue::from_str(v)) {
            req.headers_mut().insert(k, v);
        }
    }
    match tokio::time::timeout(Duration::from_secs(10), tokio_tungstenite::connect_async(req)).await {
        Ok(Ok((s, _))) => Ok(s),
        Ok(Err(e)) => Err(e.to_string()),
        Err(_) => Err("connect timeout".into()),
    }
}

fn to_up(m: Message) -> UMsg {
    match m {
        Message::Text(t) => UMsg::text(t.as_str().to_owned()),
        Message::Binary(b) => UMsg::Binary(b),
        Message::Ping(b) => UMsg::Ping(b),
        Message::Pong(b) => UMsg::Pong(b),
        Message::Close(c) => UMsg::Close(c.and_then(|c| {
            let code = CloseCode::from(c.code);
            (!matches!(code, CloseCode::Status | CloseCode::Abnormal | CloseCode::Tls))
                .then(|| UClose { code, reason: c.reason.as_str().to_owned().into() })
        })),
    }
}

fn to_client(m: UMsg) -> Option<Message> {
    Some(match m {
        UMsg::Text(t) => Message::text(t.as_str().to_owned()),
        UMsg::Binary(b) => Message::Binary(b),
        UMsg::Ping(b) => Message::Ping(b),
        UMsg::Pong(b) => Message::Pong(b),
        UMsg::Close(c) => Message::Close(c.and_then(|c| {
            let code: u16 = c.code.into();
            (!matches!(code, 1005 | 1006 | 1015)).then(|| CloseFrame { code, reason: c.reason.as_str().to_owned().into() })
        })),
        UMsg::Frame(_) => return None,
    })
}

fn close_msg(code: u16, reason: &str) -> (Message, UMsg) {
    (
        Message::Close(Some(CloseFrame { code, reason: reason.to_owned().into() })),
        UMsg::Close(Some(UClose { code: CloseCode::from(code), reason: reason.to_owned().into() })),
    )
}

/// How long to keep relaying after one side sent Close, so the closing handshake can complete.
const CLOSE_GRACE: Duration = Duration::from_secs(2);

async fn relay(client: WebSocket, up: Upstream, _guard: InFlightGuard, _act: ActivityGuard, idle: Duration) {
    let (mut ctx, mut crx) = client.split();
    let (mut utx, mut urx) = up.split();
    let mut last_data = Instant::now();
    let mut tick = tokio::time::interval((idle / 2).max(Duration::from_millis(5)));
    tick.tick().await;
    let mut closing: Option<Instant> = None;
    let (mut client_closed, mut up_closed) = (false, false);
    loop {
        let grace = async {
            match closing {
                Some(t) => tokio::time::sleep_until(t).await,
                None => std::future::pending().await,
            }
        };
        tokio::select! {
            _ = grace => break,
            _ = tick.tick() => {
                if closing.is_none() {
                    if last_data.elapsed() >= idle {
                        let (c, u) = close_msg(1001, "idle timeout");
                        let _ = ctx.send(c).await;
                        let _ = utx.send(u).await;
                        closing = Some(Instant::now() + CLOSE_GRACE);
                    } else {
                        let _ = ctx.send(Message::Ping(Default::default())).await;
                        let _ = utx.send(UMsg::Ping(Default::default())).await;
                    }
                }
            }
            m = crx.next() => match m {
                Some(Ok(m)) => {
                    let is_close = matches!(m, Message::Close(_));
                    if matches!(m, Message::Text(_) | Message::Binary(_)) {
                        last_data = Instant::now();
                    }
                    if utx.send(to_up(m)).await.is_err() {
                        break;
                    }
                    if is_close {
                        client_closed = true;
                        closing.get_or_insert(Instant::now() + CLOSE_GRACE);
                    }
                }
                // Client vanished without a close frame: tell the engine and drop the session (guards release on return).
                Some(Err(_)) | None => {
                    if closing.is_none() {
                        let (_, u) = close_msg(1001, "client went away");
                        let _ = utx.send(u).await;
                    }
                    break;
                }
            },
            m = urx.next() => match m {
                Some(Ok(m)) => {
                    let is_close = matches!(m, UMsg::Close(_));
                    if matches!(m, UMsg::Text(_) | UMsg::Binary(_)) {
                        last_data = Instant::now();
                    }
                    if let Some(c) = to_client(m) {
                        if ctx.send(c).await.is_err() {
                            break;
                        }
                    }
                    if is_close {
                        up_closed = true;
                        closing.get_or_insert(Instant::now() + CLOSE_GRACE);
                    }
                }
                // §19 rule 6: after the first frame an upstream failure is a clean close with an error code, never a splice.
                Some(Err(_)) | None => {
                    if closing.is_none() {
                        let (c, _) = close_msg(1011, "upstream connection lost");
                        let _ = ctx.send(c).await;
                    }
                    break;
                }
            },
        }
        // Both close frames seen: handshake complete. Otherwise the grace timer ends the session.
        if client_closed && up_closed {
            break;
        }
    }
    let _ = ctx.close().await;
    let _ = utx.close().await;
}
