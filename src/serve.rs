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
use tokio::task::JoinSet;

/// Serve `app` on `listener` until `shutdown` completes, then wait for the connections in flight.
/// `header_read` = time allowed to receive a complete request head (also bounds an idle keep-alive wait); `None` = off.
pub async fn serve(listener: TcpListener, app: Router, header_read: Option<Duration>, shutdown: impl Future<Output = ()> + Send + 'static) {
    serve_with_force(listener, app, header_read, shutdown, std::future::pending()).await
}

/// Like [`serve`], plus a `force` future: once it completes, every connection task still alive is aborted AND awaited before this
/// function returns, so the request bodies (and the spend meters they own) are dropped by then and not by runtime teardown.
pub async fn serve_with_force(
    listener: TcpListener,
    app: Router,
    header_read: Option<Duration>,
    shutdown: impl Future<Output = ()> + Send + 'static,
    force: impl Future<Output = ()>,
) {
    let mut conns: JoinSet<()> = JoinSet::new();
    let mut force = pin!(force);
    let (signal_tx, signal_rx) = watch::channel(());
    tokio::spawn(async move {
        shutdown.await;
        drop(signal_rx);
    });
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
            // reap finished connection tasks so the set does not grow with every request served
            Some(_) = conns.join_next(), if !conns.is_empty() => continue,
        };
        let svc = TowerToHyperService::new(app.clone());
        let signal_tx = signal_tx.clone();
        conns.spawn(async move {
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
        });
    }
    drop(listener);
    // Graceful phase: wait for the connections in flight; on `force` abort them and still wait until they are really gone.
    let mut forced = false;
    loop {
        tokio::select! {
            r = conns.join_next() => if r.is_none() { break },
            _ = &mut force, if !forced => {
                forced = true;
                conns.abort_all();
            }
        }
    }
}
