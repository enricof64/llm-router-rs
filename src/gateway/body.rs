//! Guarded response bodies (ARCHITECTURE §19, §20): every non-SSE response that holds an admission guard (JSON, audio, compat
//! passthrough) is pumped by a task through a bounded channel, like the SSE path. The task owns the guards and ends when the
//! upstream finishes, goes silent for `idle` (`server.body_idle_timeout_s`), the client stops reading for `write`
//! (`server.stream_write_timeout_s`; hyper only polls a body while the socket accepts data, so a deadline inside a `Stream`
//! impl would never fire) or the client leaves. Ending drops the upstream body and the guards.
use crate::config::Config;
use crate::metrics::Trace;
use axum::body::{Body, Bytes};
use futures_util::{Stream, StreamExt};
use std::time::Duration;

#[derive(Debug, Clone, Copy)]
pub struct Deadlines {
    /// Max silence between two upstream chunks (None = off).
    pub idle: Option<Duration>,
    /// Max time a chunk may wait for the client to take it (None = off).
    pub write: Option<Duration>,
}

impl Deadlines {
    pub fn from_cfg(cfg: &Config) -> Self {
        let s = |v: u64| (v > 0).then(|| Duration::from_secs(v));
        Self { idle: s(cfg.server.body_idle_timeout_s), write: s(cfg.server.stream_write_timeout_s) }
    }
}

type Chunk = Result<Bytes, std::io::Error>;

async fn send(tx: &tokio::sync::mpsc::Sender<Chunk>, c: Chunk, wt: Option<Duration>) -> bool {
    match wt {
        None => tx.send(c).await.is_ok(),
        Some(d) => matches!(tokio::time::timeout(d, tx.send(c)).await, Ok(Ok(()))),
    }
}

/// Body that forwards `inner` while holding `guards` (dropped when the pump ends, whatever the reason).
pub fn guarded<S, G>(inner: S, guards: G, tr: Option<Trace>, d: Deadlines) -> Body
where
    S: Stream<Item = Result<Bytes, reqwest::Error>> + Send + Unpin + 'static,
    G: Send + 'static,
{
    let (tx, rx) = tokio::sync::mpsc::channel::<Chunk>(8);
    let span = tracing::Span::current();
    tokio::spawn(tracing::Instrument::instrument(
        async move {
            let _guards = guards;
            let mut tr = tr;
            let mut inner = inner;
            loop {
                let next = tokio::select! {
                    _ = tx.closed() => return,
                    n = async {
                        match d.idle {
                            Some(i) => tokio::time::timeout(i, inner.next()).await.map_err(|_| ()),
                            None => Ok(inner.next().await),
                        }
                    } => n,
                };
                match next {
                    Err(()) => {
                        let e = std::io::Error::new(std::io::ErrorKind::TimedOut, "upstream body idle timeout");
                        let _ = send(&tx, Err(e), d.write).await;
                        if let Some(t) = tr.as_mut() {
                            t.set_status(504);
                            t.complete();
                        }
                        return;
                    }
                    Ok(None) => {
                        if let Some(t) = tr.as_mut() {
                            t.complete();
                        }
                        return;
                    }
                    Ok(Some(Ok(b))) => {
                        if let Some(t) = tr.as_mut() {
                            t.chunk(&b);
                        }
                        if !send(&tx, Ok(b), d.write).await {
                            return;
                        }
                    }
                    Ok(Some(Err(e))) => {
                        let _ = send(&tx, Err(std::io::Error::other(e)), d.write).await;
                        if let Some(t) = tr.as_mut() {
                            t.complete();
                        }
                        return;
                    }
                }
            }
        },
        span,
    ));
    Body::from_stream(futures_util::stream::unfold(rx, |mut rx| async move { rx.recv().await.map(|c| (c, rx)) }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct Flag(Arc<AtomicBool>);
    impl Drop for Flag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    async fn upstream(app: axum::Router) -> reqwest::Response {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/", l.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
        reqwest::get(&url).await.unwrap()
    }

    async fn dropped(f: &Arc<AtomicBool>) -> bool {
        for _ in 0..200 {
            if f.load(Ordering::SeqCst) {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        false
    }

    /// Headers sent, then the upstream goes silent: the pump must end on its own and release the guards.
    #[tokio::test]
    async fn silent_upstream_body_releases_guards() {
        let app = axum::Router::new().route(
            "/",
            axum::routing::get(|| async {
                let s = futures_util::stream::once(async { Ok::<_, std::io::Error>(Bytes::from_static(b"x")) })
                    .chain(futures_util::stream::pending());
                Body::from_stream(s)
            }),
        );
        let up = upstream(app).await;
        let flag = Arc::new(AtomicBool::new(false));
        let d = Deadlines { idle: Some(Duration::from_millis(300)), write: None };
        let body = guarded(Box::pin(up.bytes_stream()), Flag(flag.clone()), None, d);
        assert!(dropped(&flag).await, "guards kept by a silent upstream body");
        let r = axum::body::to_bytes(body, 1024).await;
        assert!(r.is_err(), "the client must see an aborted body, not a clean end");
    }

    /// A client that never reads: the write deadline releases the guards.
    #[tokio::test]
    async fn client_that_stops_reading_releases_guards() {
        let app = axum::Router::new().route(
            "/",
            axum::routing::get(|| async {
                Body::from_stream(futures_util::stream::unfold(0u32, |i| async move {
                    Some((Ok::<_, std::io::Error>(Bytes::from(format!("{i}"))), i + 1))
                }))
            }),
        );
        let up = upstream(app).await;
        let flag = Arc::new(AtomicBool::new(false));
        let d = Deadlines { idle: Some(Duration::from_secs(30)), write: Some(Duration::from_millis(300)) };
        let _body = guarded(Box::pin(up.bytes_stream()), Flag(flag.clone()), None, d);
        assert!(dropped(&flag).await, "guards kept by a client that does not read");
    }
}
