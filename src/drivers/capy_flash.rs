//! capy-flash: a ProcessDriver plus the engine's own `POST /unload` and `POST /load` (started with `--unload-endpoints`).
//! The process and its port stay; only the weights leave VRAM.
use super::process::ProcessDriver;
use super::*;
use crate::config::Model;
use std::time::{Duration, Instant};

pub struct CapyFlashDriver {
    name: String,
    inner: ProcessDriver,
    http: reqwest::Client,
    root: String,
    park_timeout: Duration,
    load_timeout: Duration,
    /// `unloaded_json` is configured, so health can confirm an unload.
    confirm_unload: bool,
}

impl CapyFlashDriver {
    pub fn new(name: &str, m: &Model, reserve: Arc<AtomicU64>) -> Self {
        let inner = ProcessDriver::new(name, m, reserve);
        Self {
            name: name.into(),
            root: format!("http://127.0.0.1:{}", inner.port()),
            inner,
            http: reqwest::Client::new(),
            park_timeout: Duration::from_secs(m.park_timeout_s.max(1)),
            load_timeout: Duration::from_secs(m.ready_timeout_s.max(1)),
            confirm_unload: m.unloaded_json.is_some() && m.health_path.is_some(),
        }
    }

    /// 409 = a request is still running (drain not finished), 503 = not enough free VRAM for the load.
    async fn post(&self, path: &str, timeout: Duration) -> DriverResult<()> {
        let r = self
            .http
            .post(format!("{}{path}", self.root))
            .timeout(timeout)
            .send()
            .await
            .map_err(|e| DriverError::Failed(format!("{} POST {path}: {e}", self.name)))?;
        let code = r.status().as_u16();
        match code {
            200..=299 => Ok(()),
            409 => Err(DriverError::Busy(format!("{} POST {path}: a request is still running", self.name))),
            503 => Err(DriverError::Insufficient(format!("{} POST {path}: not enough free VRAM", self.name))),
            _ => Err(DriverError::Failed(format!("{} POST {path}: http {code}", self.name))),
        }
    }

    async fn wait_for(&self, want: Health, timeout: Duration) -> DriverResult<()> {
        let deadline = Instant::now() + timeout;
        loop {
            let h = self.inner.health().await;
            if h == want {
                return Ok(());
            }
            if let Health::Down(why) = h {
                return Err(DriverError::Failed(format!("{} went down: {why}", self.name)));
            }
            if Instant::now() >= deadline {
                return Err(DriverError::Failed(format!("{} did not reach {want:?} in time", self.name)));
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }
}

#[async_trait]
impl RuntimeDriver for CapyFlashDriver {
    async fn start(&self) -> DriverResult<()> {
        self.inner.start().await
    }
    async fn stop(&self) -> DriverResult<()> {
        self.inner.stop().await
    }
    async fn unload(&self) -> DriverResult<()> {
        self.post("/unload", self.park_timeout).await?;
        if self.confirm_unload { self.wait_for(Health::Unloaded, self.park_timeout).await } else { Ok(()) }
    }
    async fn load(&self) -> DriverResult<()> {
        self.post("/load", self.load_timeout).await?;
        self.wait_for(Health::Ready, self.load_timeout).await
    }
    async fn health(&self) -> Health {
        self.inner.health().await
    }
    async fn exited(&self) -> String {
        self.inner.exited().await
    }
    fn endpoint(&self) -> Endpoint {
        self.inner.endpoint()
    }
    fn capabilities(&self) -> DriverCaps {
        DriverCaps { unload: true, ..self.inner.capabilities() }
    }
}
