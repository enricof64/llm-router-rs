//! First-byte budgets, the sticky-engine tracker and the `Upstream` wrapper (a response whose first body chunk may already
//! have been read to prove the engine is alive before any byte reaches the client).
use crate::config::Model;
use axum::body::Bytes;
use futures_util::{Stream, StreamExt};
use std::collections::HashMap;
use std::pin::Pin;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Last successful answer per `(alias, engine)`: drives the sticky window.
#[derive(Default)]
pub struct AudioState {
    last_ok: Mutex<HashMap<(String, String), Instant>>,
}

impl AudioState {
    /// An engine answered (2xx, first byte received) for this alias.
    pub fn note_success(&self, alias: &str, engine: &str) {
        self.last_ok.lock().unwrap().insert((alias.to_string(), engine.to_string()), Instant::now());
    }

    /// True while `engine` served `alias` less than `sticky_s` seconds ago (`sticky_s = 0` disables stickiness).
    pub fn is_sticky(&self, alias: &str, engine: &str, sticky_s: u64) -> bool {
        sticky_s > 0
            && self
                .last_ok
                .lock()
                .unwrap()
                .get(&(alias.to_string(), engine.to_string()))
                .is_some_and(|t| t.elapsed() < Duration::from_secs(sticky_s))
    }

    /// Time of the last success, for tests and the admin view.
    pub fn last_success(&self, alias: &str, engine: &str) -> Option<Instant> {
        self.last_ok.lock().unwrap().get(&(alias.to_string(), engine.to_string())).copied()
    }
}

/// How long to wait for the response of `m`: the smaller of the first-byte budget (sticky variant while sticky) and the
/// duration-aware request timeout `base + per_audio * secs`. `None` = wait without a limit.
pub fn budget_for(m: &Model, sticky: bool, audio_secs: f64) -> Option<Duration> {
    let fb = if sticky && m.sticky_first_byte_ms > 0 { m.sticky_first_byte_ms } else { m.first_byte_timeout_ms };
    let fb = (fb > 0).then(|| Duration::from_millis(fb));
    let rt = (m.request_timeout_base_s > 0.0 || m.request_timeout_per_audio_s > 0.0)
        .then(|| Duration::from_secs_f64((m.request_timeout_base_s + m.request_timeout_per_audio_s * audio_secs.max(0.0)).max(0.001)));
    match (fb, rt) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

pub enum FirstByteError {
    Timeout(Duration),
    /// No response headers within `server.upstream_header_timeout_s`.
    HeaderTimeout(Duration),
    Net(reqwest::Error),
}

type ByteStream = Pin<Box<dyn Stream<Item = Result<Bytes, reqwest::Error>> + Send>>;

/// An upstream response with its first body chunk possibly already consumed.
pub struct Upstream {
    resp: reqwest::Response,
    first: Option<Bytes>,
}

impl Upstream {
    pub fn status(&self) -> reqwest::StatusCode {
        self.resp.status()
    }
    pub fn headers(&self) -> &reqwest::header::HeaderMap {
        self.resp.headers()
    }
    pub fn bytes_stream(self) -> ByteStream {
        let first = futures_util::stream::iter(self.first.map(Ok));
        Box::pin(first.chain(self.resp.bytes_stream()))
    }
    pub async fn text(self) -> String {
        let mut out = Vec::new();
        let mut s = self.bytes_stream();
        while let Some(Ok(b)) = s.next().await {
            out.extend_from_slice(&b);
            if out.len() > 64 * 1024 {
                break;
            }
        }
        String::from_utf8_lossy(&out).into_owned()
    }
}

/// Send `rb` and, when a budget is set, wait for the response headers **and** the first body chunk within it. Dropping the
/// timed-out future closes the upstream connection, so the engine stops working for a request nobody waits for.
pub async fn send(
    rb: reqwest::RequestBuilder,
    budget: Option<Duration>,
    header_timeout: Option<Duration>,
) -> Result<Upstream, FirstByteError> {
    let work = async {
        let mut resp = match header_timeout {
            Some(h) => match tokio::time::timeout(h, rb.send()).await {
                Ok(r) => r.map_err(FirstByteError::Net)?,
                Err(_) => return Err(FirstByteError::HeaderTimeout(h)),
            },
            None => rb.send().await.map_err(FirstByteError::Net)?,
        };
        let first = if budget.is_some() { resp.chunk().await.map_err(FirstByteError::Net)? } else { None };
        Ok::<_, FirstByteError>(Upstream { resp, first })
    };
    match budget {
        Some(d) => match tokio::time::timeout(d, work).await {
            Ok(r) => r,
            Err(_) => Err(FirstByteError::Timeout(d)),
        },
        None => work.await,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(extra: &str) -> Model {
        let t = format!("tier=\"remote\"\ndriver=\"remote_http\"\nbase_url=\"http://x/v1\"\nupstream_model=\"m\"\n{extra}");
        toml::from_str(&t).unwrap()
    }

    #[test]
    fn budget_prefers_sticky_and_takes_the_smaller_limit() {
        let m = model("first_byte_timeout_ms=100\nsticky_first_byte_ms=900");
        assert_eq!(budget_for(&m, false, 0.0), Some(Duration::from_millis(100)));
        assert_eq!(budget_for(&m, true, 0.0), Some(Duration::from_millis(900)));
        let m = model("request_timeout_base_s=2.0\nrequest_timeout_per_audio_s=0.5");
        assert_eq!(budget_for(&m, false, 10.0), Some(Duration::from_secs(7)));
        let m = model("first_byte_timeout_ms=1000\nrequest_timeout_base_s=5");
        assert_eq!(budget_for(&m, false, 0.0), Some(Duration::from_secs(1)));
        assert_eq!(budget_for(&model(""), false, 99.0), None);
    }

    #[test]
    fn sticky_window_expires() {
        let s = AudioState::default();
        assert!(!s.is_sticky("a", "e", 10));
        s.note_success("a", "e");
        assert!(s.is_sticky("a", "e", 10));
        assert!(!s.is_sticky("a", "e", 0));
        assert!(!s.is_sticky("a", "other", 10));
        assert!(!s.is_sticky("b", "e", 10));
    }
}
