//! Session-affinity headers on WebSocket upgrades (ARCHITECTURE §20, "Session affinity"): same rules as the HTTP path.
mod rigx;
use axum::Router;
use axum::extract::State;
use axum::extract::ws::{Message, WebSocketUpgrade};
use axum::http::HeaderMap;
use axum::routing::get;
use futures_util::StreamExt;
use sha2::{Digest, Sha256};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;

const SESSION_HEADERS: [&str; 6] =
    ["x-llm-flow-id", "x-claude-code-session-id", "x-session-id", "x-session-affinity", "x-grok-conv-id", "x-grok-session-id"];

type Seen = Arc<Mutex<Vec<HeaderMap>>>;

async fn eng(State(seen): State<Seen>, headers: HeaderMap, ws: WebSocketUpgrade) -> axum::response::Response {
    seen.lock().unwrap().push(headers);
    ws.on_upgrade(|mut s| async move {
        while let Some(Ok(m)) = s.next().await {
            if matches!(m, Message::Close(_)) {
                break;
            }
        }
    })
}

async fn world() -> (rigx::XRig, Seen) {
    let seen: Seen = Default::default();
    let s2 = seen.clone();
    let rig = rigx::rig(rigx::CFG, move |_| Router::new().route("/realtime", get(eng)).with_state(s2.clone())).await;
    (rig, seen)
}

async fn open(rig: &rigx::XRig, hdrs: &[(&str, &[u8])]) {
    let mut req = format!("ws://{}/v1/realtime?model=whisper", rig.addr).into_client_request().unwrap();
    for (k, v) in hdrs {
        req.headers_mut()
            .insert(axum::http::HeaderName::from_bytes(k.as_bytes()).unwrap(), axum::http::HeaderValue::from_bytes(v).unwrap());
    }
    let (mut c, _) = tokio_tungstenite::connect_async(req).await.unwrap();
    c.close(None).await.unwrap();
    while tokio::time::timeout(Duration::from_secs(2), c.next()).await.ok().flatten().is_some() {}
}

#[tokio::test]
async fn every_session_header_reaches_a_local_engine_over_ws() {
    let (rig, seen) = world().await;
    for h in SESSION_HEADERS {
        open(&rig, &[(h, b"ws-sess")]).await;
        let got = seen.lock().unwrap().last().cloned().unwrap();
        assert_eq!(got[h], "ws-sess", "{h} must reach the engine");
        for other in SESSION_HEADERS.iter().filter(|o| **o != h) {
            assert!(!got.contains_key(*other), "{other} was not sent");
        }
    }
}

#[tokio::test]
async fn invalid_values_are_dropped_and_the_traffic_entry_has_the_hash() {
    let (rig, seen) = world().await;
    let long = "a".repeat(257);
    open(&rig, &[("x-session-id", long.as_bytes()), ("x-grok-conv-id", b"ok-sess")]).await;
    let got = seen.lock().unwrap().last().cloned().unwrap();
    assert!(!got.contains_key("x-session-id"));
    assert_eq!(got["x-grok-conv-id"], "ok-sess");
    let want = hex::encode(Sha256::digest(b"ok-sess"))[..8].to_string();
    for _ in 0..200 {
        if let Some(e) = rig.sched.metrics.traffic(50).into_iter().find(|e| e.alias == "whisper") {
            assert_eq!((e.session.as_str(), e.key.as_str()), (want.as_str(), "none"));
            let j = serde_json::to_string(&e).unwrap();
            assert!(!j.contains("ok-sess"), "{j}");
            return;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    panic!("no traffic entry");
}
