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
//! Upstream `wss://` (an engine `base_url` starting with `https://`) uses rustls with the webpki root set; a private CA is not
//! configurable yet (see ARCHITECTURE §20).
use super::upload::rec;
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
    // A session counts against the key's in-flight cap for its whole life (the guard moves into the relay).
    let key_guard = match super::limits::acquire(&st, &cfg, &headers) {
        Ok(g) => g,
        Err(r) => return r,
    };
    let prio = priority(&headers);
    let mut tr = st.metrics.begin(req_id(&headers).to_string(), &super::alias_label(&cfg, &model), prio.label());
    tr.set_session(super::session::effective(&headers, None).as_deref());
    let resolver = crate::resolver::Resolver::new(cfg.clone());
    // A session lives for minutes or hours: it is not interactive activity (see `Scheduler::begin_untracked`).
    let act = st.sched.begin_untracked();
    let mut last = err(StatusCode::SERVICE_UNAVAILABLE, "backend_unavailable", "no backend");
    // Like the HTTP paths: a `ride` alias (or an edge request) never swaps; a model that went away between resolution and
    // admission (`Prep::Retry`) means resolving again.
    let mut key_guard = key_guard;
    for _round in 0..3 {
        let resolved = match resolver.resolve(&model, &RouteCtx::default(), &*st.sched) {
            Ok(r) => r,
            Err(e) => return rec(tr, resolve_err(e)),
        };
        tr.set_alias(&resolved.alias);
        let ride = super::ride_for(&cfg, &headers, resolved.ride);
        let cands: Vec<String> = std::iter::once(resolved.backend.clone()).chain(resolved.fallbacks.iter().cloned()).collect();
        let mut retry = false;
        for cand in cands {
            let mut att = match prepare(&st, &cfg, &cand, prio, ride, req_id(&headers)).await {
                Ok(a) => a,
                Err(Prep::Fail(r)) => {
                    last = r;
                    continue;
                }
                Err(Prep::Retry) => {
                    retry = true;
                    break;
                }
            };
            att.commit();
            let local = super::backend_is_local(&st, &att.backend);
            match connect_upstream(&att, path, &upstream_query(&q, &att.upstream_model), &headers, local).await {
                Ok(up) => {
                    let Attempt { backend, swap_ms, guard, queue_ms, .. } = att;
                    let idle = Duration::from_secs(cfg.server.ws_idle_timeout_s.max(1));
                    let max_session = (cfg.server.ws_max_session_s > 0).then(|| Duration::from_secs(cfg.server.ws_max_session_s));
                    let fell_back = cand != resolved.backend;
                    if fell_back {
                        st.metrics.fallback(&resolved.backend, &cand);
                    }
                    tr.set_backend(&backend, queue_ms, swap_ms, fell_back);
                    tr.set_status(101);
                    let kg = key_guard.take();
                    let mut resp = ws.on_upgrade(move |sock| relay(sock, up, (guard, act, kg), idle, max_session, tr));
                    let h = resp.headers_mut();
                    if let Ok(v) = HeaderValue::from_str(&backend) {
                        h.insert("x-router-model", v.clone());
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
        if !retry {
            break;
        }
    }
    // Stamp the failure on the trace: a dropped, unstamped trace would be recorded as a client cancellation (499).
    rec(tr, last)
}

/// Query for the upstream socket: every client parameter except `model` is kept, `model` is the upstream model name.
fn upstream_query(q: &HashMap<String, String>, upstream_model: &str) -> String {
    fn enc(v: &str) -> String {
        let mut o = String::with_capacity(v.len());
        for b in v.bytes() {
            if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
                o.push(b as char);
            } else {
                o.push_str(&format!("%{b:02X}"));
            }
        }
        o
    }
    let mut keys: Vec<&String> = q.keys().filter(|k| k.as_str() != "model").collect();
    keys.sort();
    let mut out = format!("model={}", enc(upstream_model));
    for k in keys {
        out.push('&');
        out.push_str(&enc(k));
        out.push('=');
        out.push_str(&enc(&q[k]));
    }
    out
}

async fn connect_upstream(att: &Attempt, path: &str, query: &str, client: &HeaderMap, local: bool) -> Result<Upstream, String> {
    let mut req = format!("{}?{query}", ws_url(&att.ep.base_url, path)).into_client_request().map_err(|e| e.to_string())?;
    // Session-affinity headers (same rules as the HTTP path, `gateway/session.rs`): valid ones, local engines only.
    if local {
        for n in super::session::SESSION_HEADERS {
            if let Some(v) = client.get(n).filter(|v| super::session::valid(v.as_bytes())) {
                req.headers_mut().insert(header::HeaderName::from_static(n), v.clone());
            }
        }
    }
    if let Some((k, v)) = &att.ep.auth_header {
        if let (Ok(k), Ok(v)) = (header::HeaderName::from_bytes(k.as_bytes()), HeaderValue::from_str(v)) {
            req.headers_mut().insert(k, v);
        }
    }
    connect_with(req, None).await
}

/// Connect with an optional explicit TLS connector (None: tokio-tungstenite's default, rustls + webpki roots for `wss://`).
async fn connect_with(
    req: tokio_tungstenite::tungstenite::http::Request<()>,
    connector: Option<tokio_tungstenite::Connector>,
) -> Result<Upstream, String> {
    match tokio::time::timeout(Duration::from_secs(10), tokio_tungstenite::connect_async_tls_with_config(req, None, false, connector)).await
    {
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

/// A peer that stops reading must not freeze the relay loop (idle timer, grace timer, guards): every send is bounded.
const SEND_TIMEOUT: Duration = Duration::from_secs(10);

async fn tsend<S, M>(sink: &mut S, m: M) -> bool
where
    S: futures_util::Sink<M> + Unpin,
{
    matches!(tokio::time::timeout(SEND_TIMEOUT, sink.send(m)).await, Ok(Ok(())))
}

/// How long to keep relaying after one side sent Close, so the closing handshake can complete.
const CLOSE_GRACE: Duration = Duration::from_secs(2);

async fn relay(
    client: WebSocket,
    up: Upstream,
    _guards: (InFlightGuard, ActivityGuard, Option<super::limits::KeyGuard>),
    idle: Duration,
    max_session: Option<Duration>,
    mut tr: crate::metrics::Trace,
) {
    let session_end = max_session.map(|d| Instant::now() + d);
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
        let over = async {
            match session_end {
                Some(t) => tokio::time::sleep_until(t).await,
                None => std::future::pending().await,
            }
        };
        tokio::select! {
            _ = grace => break,
            _ = over, if closing.is_none() => {
                let (c, u) = close_msg(1008, "session time limit");
                let _ = tsend(&mut ctx, c).await;
                let _ = tsend(&mut utx, u).await;
                closing = Some(Instant::now() + CLOSE_GRACE);
            }
            _ = tick.tick() => {
                if closing.is_none() {
                    if last_data.elapsed() >= idle {
                        let (c, u) = close_msg(1001, "idle timeout");
                        let _ = tsend(&mut ctx, c).await;
                        let _ = tsend(&mut utx, u).await;
                        closing = Some(Instant::now() + CLOSE_GRACE);
                    } else {
                        let a = tsend(&mut ctx, Message::Ping(Default::default())).await;
                        let b = tsend(&mut utx, UMsg::Ping(Default::default())).await;
                        if !(a && b) {
                            break;
                        }
                    }
                }
            }
            m = crx.next() => match m {
                Some(Ok(m)) => {
                    let is_close = matches!(m, Message::Close(_));
                    if matches!(m, Message::Text(_) | Message::Binary(_)) {
                        last_data = Instant::now();
                    }
                    if !tsend(&mut utx, to_up(m)).await {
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
                        let _ = tsend(&mut utx, u).await;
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
                    match &m {
                        UMsg::Text(t) => tr.chunk(t.as_bytes()),
                        UMsg::Binary(b) => tr.chunk(b),
                        _ => {}
                    }
                    if let Some(c) = to_client(m) {
                        if !tsend(&mut ctx, c).await {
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
                        let _ = tsend(&mut ctx, c).await;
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
    let _ = tokio::time::timeout(SEND_TIMEOUT, ctx.close()).await;
    let _ = tokio::time::timeout(SEND_TIMEOUT, utx.close()).await;
    tr.complete();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upstream_query_rewrites_model_and_keeps_the_rest() {
        let mut q = HashMap::new();
        q.insert("model".to_string(), "alias".to_string());
        q.insert("language".to_string(), "it".to_string());
        q.insert("voice".to_string(), "a b&c".to_string());
        assert_eq!(upstream_query(&q, "real/model"), "model=real%2Fmodel&language=it&voice=a%20b%26c");
    }
}

#[cfg(test)]
mod tls_tests {
    use super::*;
    use rustls::pki_types::{CertificateDer, PrivateKeyDer, pem::PemObject};
    use std::sync::Arc;

    /// One throw-away self-signed certificate for 127.0.0.1 per test process: (certificate PEM, private key PEM).
    fn test_cert() -> &'static (String, String) {
        static C: std::sync::OnceLock<(String, String)> = std::sync::OnceLock::new();
        C.get_or_init(|| {
            let k = rcgen::generate_simple_self_signed(vec!["127.0.0.1".to_string()]).unwrap();
            (k.cert.pem(), k.key_pair.serialize_pem())
        })
    }

    #[allow(deprecated)] // the plain ring provider is what the rest of the build (reqwest) uses
    fn provider() -> Arc<rustls::crypto::CryptoProvider> {
        Arc::new(rustls::crypto::ring::default_provider())
    }

    /// A local TLS WebSocket echo server (self-signed certificate for 127.0.0.1). Returns its port.
    async fn tls_echo() -> u16 {
        let cert = CertificateDer::from_pem_slice(test_cert().0.as_bytes()).unwrap();
        let key = PrivateKeyDer::from_pem_slice(test_cert().1.as_bytes()).unwrap();
        let cfg = rustls::ServerConfig::builder_with_provider(provider())
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(vec![cert], key)
            .unwrap();
        let acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(cfg));
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = l.local_addr().unwrap().port();
        tokio::spawn(async move {
            while let Ok((tcp, _)) = l.accept().await {
                let acceptor = acceptor.clone();
                tokio::spawn(async move {
                    let Ok(tls) = acceptor.accept(tcp).await else { return };
                    let Ok(mut ws) = tokio_tungstenite::accept_async(tls).await else { return };
                    while let Some(Ok(m)) = ws.next().await {
                        if m.is_text() || m.is_binary() {
                            let _ = ws.send(m).await;
                        }
                    }
                });
            }
        });
        port
    }

    fn client_cfg(trust_test_cert: bool) -> tokio_tungstenite::Connector {
        let mut roots = rustls::RootCertStore::empty();
        if trust_test_cert {
            roots.add(CertificateDer::from_pem_slice(test_cert().0.as_bytes()).unwrap()).unwrap();
        }
        tokio_tungstenite::Connector::Rustls(Arc::new(
            rustls::ClientConfig::builder_with_provider(provider())
                .with_safe_default_protocol_versions()
                .unwrap()
                .with_root_certificates(roots)
                .with_no_client_auth(),
        ))
    }

    fn req(port: u16) -> tokio_tungstenite::tungstenite::http::Request<()> {
        format!("wss://127.0.0.1:{port}/realtime?model=m").into_client_request().unwrap()
    }

    #[tokio::test]
    async fn wss_upstream_handshakes_and_relays_when_the_certificate_is_trusted() {
        let port = tls_echo().await;
        let mut up = connect_with(req(port), Some(client_cfg(true))).await.expect("wss handshake");
        up.send(UMsg::text("ping-over-tls")).await.unwrap();
        let m = tokio::time::timeout(Duration::from_secs(5), up.next()).await.unwrap().unwrap().unwrap();
        assert_eq!(m.into_text().unwrap().as_str(), "ping-over-tls");
    }

    #[tokio::test]
    async fn wss_upstream_with_an_untrusted_certificate_is_refused_by_default_roots() {
        let port = tls_echo().await;
        // The default connector (webpki roots only) must reject the self-signed test certificate: proves TLS is really compiled in
        // and verified, rather than "TLS support not compiled in" or an unverified connection.
        let e = connect_with(req(port), None).await.expect_err("self-signed certificate must be refused");
        assert!(!e.contains("not compiled"), "TLS connector missing: {e}");
        assert!(
            e.to_lowercase().contains("certificate") || e.to_lowercase().contains("tls") || e.to_lowercase().contains("unknown"),
            "{e}"
        );
        let e2 = connect_with(req(port), Some(client_cfg(false))).await.expect_err("empty root store must refuse");
        assert!(!e2.is_empty());
    }
}
