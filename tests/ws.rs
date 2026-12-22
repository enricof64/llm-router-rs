mod rigx;
use axum::Router;
use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::routing::get;
use futures_util::{SinkExt, StreamExt};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::Message as C;

#[derive(Clone)]
struct Eng {
    name: String,
    refuse: bool,
    hits: Arc<AtomicUsize>,
    closed: mpsc::UnboundedSender<String>,
}

/// Echo engine: text "x" -> "<name>:x"; binary echoed verbatim; "bye" -> engine closes with code 4001.
async fn echo(State(e): State<Eng>, ws: WebSocketUpgrade) -> axum::response::Response {
    e.hits.fetch_add(1, Ordering::SeqCst);
    if e.refuse {
        return axum::response::IntoResponse::into_response((axum::http::StatusCode::INTERNAL_SERVER_ERROR, "no"));
    }
    ws.on_upgrade(move |s| session(s, e))
}
async fn session(mut s: WebSocket, e: Eng) {
    while let Some(Ok(m)) = s.next().await {
        match m {
            Message::Text(t) if t.as_str() == "bye" => {
                let _ = s.send(Message::Close(Some(axum::extract::ws::CloseFrame { code: 4001, reason: "done".into() }))).await;
            }
            Message::Text(t) => {
                let _ = s.send(Message::text(format!("{}:{}", e.name, t.as_str()))).await;
            }
            Message::Binary(b) => {
                let _ = s.send(Message::Binary(b)).await;
            }
            Message::Close(_) => {
                let _ = e.closed.send(format!("{}:close-frame", e.name));
                return;
            }
            _ => {}
        }
    }
    let _ = e.closed.send(format!("{}:dropped", e.name));
}

struct World {
    rig: rigx::XRig,
    hits: Arc<AtomicUsize>,
    closed: mpsc::UnboundedReceiver<String>,
}

async fn world(refuse_whisper: bool) -> World {
    world_refusing(if refuse_whisper { &["whisper"] } else { &[] }).await
}

async fn world_refusing(refuse: &'static [&'static str]) -> World {
    let (tx, rx) = mpsc::unbounded_channel();
    let hits = Arc::new(AtomicUsize::new(0));
    let h2 = hits.clone();
    let rig = rigx::rig(rigx::CFG, move |n| {
        let e = Eng { name: n.into(), refuse: refuse.contains(&n), hits: h2.clone(), closed: tx.clone() };
        Router::new().route("/realtime", get(echo)).route("/audio/stream", get(echo)).with_state(e)
    })
    .await;
    World { rig, hits, closed: rx }
}

async fn connect(
    w: &World,
    path: &str,
    model: &str,
) -> Result<
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>,
    tokio_tungstenite::tungstenite::Error,
> {
    tokio_tungstenite::connect_async(format!("ws://{}{path}?model={model}", w.rig.addr)).await.map(|(s, _)| s)
}

async fn next_msg<S: futures_util::Stream<Item = Result<C, tokio_tungstenite::tungstenite::Error>> + Unpin>(s: &mut S) -> C {
    tokio::time::timeout(Duration::from_secs(5), s.next()).await.expect("timeout").expect("eof").expect("err")
}

#[tokio::test]
async fn relays_text_and_binary_both_ways() {
    let w = world(false).await;
    let mut c = connect(&w, "/v1/realtime", "whisper-1").await.unwrap();
    c.send(C::text("hi")).await.unwrap();
    assert_eq!(next_msg(&mut c).await, C::text("whisper:hi"));
    let bin: Vec<u8> = (0..=255u8).cycle().take(100_000).collect();
    c.send(C::binary(bin.clone())).await.unwrap();
    assert_eq!(next_msg(&mut c).await, C::binary(bin));
    c.send(C::text("again")).await.unwrap();
    assert_eq!(next_msg(&mut c).await, C::text("whisper:again"));
    // second route of the family
    let mut c2 = connect(&w, "/v1/audio/stream", "whisper").await.unwrap();
    c2.send(C::text("s")).await.unwrap();
    assert_eq!(next_msg(&mut c2).await, C::text("whisper:s"));
}

#[tokio::test]
async fn client_close_propagates_to_engine() {
    let mut w = world(false).await;
    let mut c = connect(&w, "/v1/realtime", "whisper-1").await.unwrap();
    c.send(C::text("x")).await.unwrap();
    next_msg(&mut c).await;
    c.close(None).await.unwrap();
    let ev = tokio::time::timeout(Duration::from_secs(5), w.closed.recv()).await.unwrap().unwrap();
    assert_eq!(ev, "whisper:close-frame");
}

#[tokio::test]
async fn engine_close_frame_reaches_client_with_code() {
    let w = world(false).await;
    let mut c = connect(&w, "/v1/realtime", "whisper-1").await.unwrap();
    c.send(C::text("bye")).await.unwrap();
    match next_msg(&mut c).await {
        C::Close(Some(f)) => assert_eq!(u16::from(f.code), 4001),
        other => panic!("expected close, got {other:?}"),
    }
}

#[tokio::test]
async fn client_disconnect_closes_upstream_and_releases_guard() {
    let mut w = world(false).await;
    let mut c = connect(&w, "/v1/realtime", "whisper").await.unwrap();
    c.send(C::text("x")).await.unwrap();
    next_msg(&mut c).await;
    assert_eq!(w.rig.sched.backend("whisper").unwrap().in_flight(), 1);
    drop(c); // no close frame
    let ev = tokio::time::timeout(Duration::from_secs(5), w.closed.recv()).await.unwrap().unwrap();
    assert!(ev.starts_with("whisper:"), "{ev}");
    for _ in 0..100 {
        if w.rig.sched.backend("whisper").unwrap().in_flight() == 0 {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("in-flight guard not released");
}

#[tokio::test]
async fn unknown_model_and_missing_model_rejected_before_upgrade() {
    let w = world(false).await;
    for (q, code) in [("?model=nope", 404u16), ("", 400)] {
        let r = tokio_tungstenite::connect_async(format!("ws://{}/v1/realtime{q}", w.rig.addr)).await;
        match r {
            Err(tokio_tungstenite::tungstenite::Error::Http(resp)) => assert_eq!(resp.status().as_u16(), code),
            other => panic!("expected HTTP rejection, got {:?}", other.map(|_| ())),
        }
    }
    assert_eq!(w.hits.load(Ordering::SeqCst), 0, "no engine contacted");
}

#[tokio::test]
async fn fallback_before_first_frame() {
    let w = world(true).await; // whisper refuses the upgrade
    let mut c = connect(&w, "/v1/realtime", "whisper-1").await.unwrap();
    c.send(C::text("x")).await.unwrap();
    assert_eq!(next_msg(&mut c).await, C::text("stt-fallback:x"));
}

#[tokio::test]
async fn swap_waits_for_open_session() {
    let w = world(false).await;
    let mut c = connect(&w, "/v1/realtime", "qwen").await.unwrap();
    c.send(C::text("x")).await.unwrap();
    next_msg(&mut c).await;
    // Another exclusive model needs the GPU: the swap must drain behind the open session.
    let sched = w.rig.sched.clone();
    let swap = tokio::spawn(async move { sched.ensure_hot("coder", vram_router::config::Priority::Interactive).await });
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert!(!swap.is_finished(), "swap finished while a session was open");
    assert!(!w.rig.events().contains(&"stop:qwen".to_string()), "{:?}", w.rig.events());
    c.close(None).await.unwrap();
    drop(c);
    tokio::time::timeout(Duration::from_secs(8), swap).await.expect("swap should finish after the session ends").unwrap().unwrap();
    assert!(w.rig.events().contains(&"stop:qwen".to_string()));
}

#[tokio::test]
async fn idle_timeout_closes_session() {
    let cfg = rigx::CFG.replace("ws_idle_timeout_s = 300", "ws_idle_timeout_s = 1");
    let (tx, _rx) = mpsc::unbounded_channel();
    let hits = Arc::new(AtomicUsize::new(0));
    let rig = rigx::rig(&cfg, move |n| {
        let e = Eng { name: n.into(), refuse: false, hits: hits.clone(), closed: tx.clone() };
        Router::new().route("/realtime", get(echo)).with_state(e)
    })
    .await;
    let (mut c, _) = tokio_tungstenite::connect_async(format!("ws://{}/v1/realtime?model=whisper", rig.addr)).await.unwrap();
    let mut saw_close = false;
    while let Ok(Some(m)) = tokio::time::timeout(Duration::from_secs(6), c.next()).await {
        match m {
            Ok(C::Close(Some(f))) => {
                assert_eq!(u16::from(f.code), 1001);
                saw_close = true;
                break;
            }
            Ok(_) => {} // keep-alive pings
            Err(_) => break,
        }
    }
    assert!(saw_close, "expected idle close");
}

#[tokio::test]
async fn all_candidates_failing_is_recorded_as_an_error_not_a_cancel() {
    let w = world_refusing(&["whisper", "stt-fallback"]).await;
    let err = connect(&w, "/v1/realtime", "whisper-1").await.unwrap_err();
    assert!(err.to_string().contains("502"), "{err}");
    let t = w.rig.sched.metrics.traffic(10);
    let e = t.iter().find(|e| e.alias == "whisper-1").expect("trace recorded");
    assert_eq!(e.status, 502);
    assert!(!e.cancelled);
}

#[tokio::test]
async fn ws_session_records_fallback_metric_and_bytes() {
    let w = world(true).await;
    let mut c = connect(&w, "/v1/realtime", "whisper-1").await.unwrap();
    c.send(C::text("x")).await.unwrap();
    assert_eq!(next_msg(&mut c).await, C::text("stt-fallback:x"));
    c.close(None).await.unwrap();
    drop(c);
    let m = &w.rig.sched.metrics;
    let t0 = std::time::Instant::now();
    let e = loop {
        if let Some(e) = m.traffic(10).into_iter().find(|e| e.alias == "whisper-1") {
            break e;
        }
        assert!(t0.elapsed() < Duration::from_secs(8), "trace never recorded");
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    assert!(e.fallback_used);
    assert!(e.bytes > 0, "relayed bytes not accounted");
    assert!(e.ttfb_ms.is_some());
    assert!(m.render(&w.rig.sched).contains("fallbacks_total{from=\"whisper\",to=\"stt-fallback\"} 1"));
}
