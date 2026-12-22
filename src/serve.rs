//! Listener loop (ARCHITECTURE §20): `axum::serve` offers no hyper connection settings, so the router's own accept loop sets the
//! header-read timeout (slowloris: a client that trickles or never finishes its request head is dropped) and keeps the graceful
//! shutdown semantics of `axum::serve` (stop accepting, let connections in flight finish).
use axum::Router;
use futures_util::FutureExt;
use hyper_util::rt::{TokioExecutor, TokioIo, TokioTimer};
use hyper_util::server::conn::auto::Builder;
use hyper_util::service::TowerToHyperService;
use std::future::Future;
use std::pin::pin;
use std::time::Duration;
use tokio::net::TcpListener;
use tokio::sync::watch;

/// Serve `app` on `listener` until `shutdown` completes, then wait for the connections in flight.
/// `header_read` = time allowed to receive a complete request head (also bounds an idle keep-alive wait); `None` = off.
pub async fn serve(listener: TcpListener, app: Router, header_read: Option<Duration>, shutdown: impl Future<Output = ()> + Send + 'static) {
    let (signal_tx, signal_rx) = watch::channel(());
    tokio::spawn(async move {
        shutdown.await;
        drop(signal_rx);
    });
    let (close_tx, close_rx) = watch::channel(());
    loop {
        let io = tokio::select! {
            c = listener.accept() => match c {
                Ok((io, _)) => io,
                Err(e) => {
                    // EMFILE and friends: back off instead of spinning.
                    tracing::warn!("accept failed: {e}");
                    tokio::time::sleep(Duration::from_millis(100)).await;
                    continue;
                }
            },
            _ = signal_tx.closed() => break,
        };
        let svc = TowerToHyperService::new(app.clone());
        let signal_tx = signal_tx.clone();
        let close_rx = close_rx.clone();
        tokio::spawn(async move {
            let mut b = Builder::new(TokioExecutor::new());
            if let Some(d) = header_read {
                b.http1().timer(TokioTimer::new()).header_read_timeout(d);
            }
            let mut conn = pin!(b.serve_connection_with_upgrades(TokioIo::new(io), svc));
            let mut closed = pin!(signal_tx.closed().fuse());
            loop {
                tokio::select! {
                    r = conn.as_mut() => {
                        if let Err(e) = r {
                            tracing::debug!("connection ended: {e}");
                        }
                        break;
                    }
                    _ = &mut closed => conn.as_mut().graceful_shutdown(),
                }
            }
            drop(close_rx);
        });
    }
    drop(close_rx);
    drop(listener);
    close_tx.closed().await;
}
