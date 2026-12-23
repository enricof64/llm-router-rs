//! Listener hardening: a client that never finishes its request head is dropped (slowloris), graceful shutdown still works.
mod common;
use common::*;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

#[tokio::test]
async fn slow_request_head_is_dropped_after_the_header_read_timeout() {
    let r = rig().await;
    let st = vram_router::gateway::AppState::new(r.sched.cfg.clone(), r.sched.clone());
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    let (tx, rx) = tokio::sync::watch::channel(false);
    let srv =
        tokio::spawn(vram_router::serve::serve(l, vram_router::gateway::public_router(st), Some(Duration::from_millis(500)), async move {
            let mut rx = rx;
            let _ = rx.wait_for(|v| *v).await;
        }));
    let mut c = tokio::net::TcpStream::connect(addr).await.unwrap();
    c.write_all(b"GET /health HTTP/1.1\r\nHost: x\r\nX-Slow: ").await.unwrap(); // head never completes
    let mut buf = [0u8; 256];
    let n = tokio::time::timeout(Duration::from_secs(5), c.read(&mut buf)).await.expect("server kept the half-open request forever");
    // 408 or a plain close: either way the connection is over
    assert!(matches!(n, Ok(0) | Ok(_) | Err(_)));
    let n2 = tokio::time::timeout(Duration::from_secs(5), c.read(&mut buf)).await.expect("connection still open").unwrap_or(0);
    assert_eq!(n2, 0, "connection must be closed");
    // a normal request still works
    let ok = reqwest::get(format!("http://{addr}/health")).await.unwrap();
    assert_eq!(ok.status(), 200);
    // graceful shutdown: the loop returns
    tx.send(true).unwrap();
    tokio::time::timeout(Duration::from_secs(5), srv).await.expect("serve did not stop").unwrap();
}

struct Guard(std::sync::Arc<std::sync::atomic::AtomicBool>);
impl Drop for Guard {
    fn drop(&mut self) {
        self.0.store(true, std::sync::atomic::Ordering::SeqCst);
    }
}

/// S4: a connection that never finishes is aborted AND awaited at the force deadline, so what it owns (the spend meters of a live
/// stream) is dropped by the time `serve_with_force` returns, not by runtime teardown.
#[tokio::test]
async fn forced_shutdown_aborts_and_awaits_stuck_connections() {
    let dropped = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let d2 = dropped.clone();
    let app = axum::Router::new().route(
        "/hang",
        axum::routing::get(move || {
            let g = Guard(d2.clone());
            async move {
                let _g = g;
                std::future::pending::<&'static str>().await
            }
        }),
    );
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    let (stop_tx, stop_rx) = tokio::sync::watch::channel(false);
    let (force_tx, force_rx) = tokio::sync::watch::channel(false);
    let srv = tokio::spawn(vram_router::serve::serve_with_force(
        l,
        app,
        None,
        async move {
            let mut rx = stop_rx;
            let _ = rx.wait_for(|v| *v).await;
        },
        async move {
            let mut rx = force_rx;
            let _ = rx.wait_for(|v| *v).await;
        },
    ));
    let mut c = tokio::net::TcpStream::connect(addr).await.unwrap();
    c.write_all(b"GET /hang HTTP/1.1\r\nHost: x\r\n\r\n").await.unwrap();
    tokio::time::sleep(Duration::from_millis(300)).await; // handler is running and holds its guard
    stop_tx.send(true).unwrap();
    // graceful phase: the stuck connection keeps serve() from returning
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert!(!srv.is_finished(), "serve returned while a connection was still in flight");
    assert!(!dropped.load(std::sync::atomic::Ordering::SeqCst));
    force_tx.send(true).unwrap();
    tokio::time::timeout(Duration::from_secs(5), srv).await.expect("serve did not finish after force").unwrap();
    assert!(dropped.load(std::sync::atomic::Ordering::SeqCst), "the connection's state must be dropped before serve returns");
}
