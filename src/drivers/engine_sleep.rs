//! Engine-commanded sleep: a [`ProcessDriver`] plus the engine's own `POST /sleep` and `POST /wake` (ARCHITECTURE §20).
//! The process, its port and its host RAM stay; only the VRAM is given back. After an explicit sleep the engine answers
//! inference with 503 until it is woken, so the router must wake it itself before admitting a request.
//!
//! The engine's `/health` is not a reliable witness of the sleep (a measured engine kept reporting `loaded: true` while asleep),
//! so the wake is confirmed by the 200 of `/wake` (JSON `status` `awake`) and then by a Ready health probe.
//! The sleeping state is the driver's own belief (`asleep`): the engine's `/health` keeps saying "ok" while it sleeps.
//! The flag is raised *before* the sleep call is sent (the call may reach the engine even if its answer is lost) and only
//! cleared by a definite refusal, a confirmed wake, `start()` or `stop()`; a caller that sees an error therefore stops the
//! process, which is the one state it can always trust.
use super::process::ProcessDriver;
use super::*;
use crate::config::{Model, SleepEndpoints};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

pub struct EngineSleepDriver {
    name: String,
    inner: ProcessDriver,
    http: reqwest::Client,
    root: String,
    ep: SleepEndpoints,
    park_timeout: Duration,
    wake_timeout: Duration,
    asleep: AtomicBool,
}

impl EngineSleepDriver {
    pub fn new(name: &str, m: &Model, reserve: Arc<AtomicU64>) -> Self {
        let inner = ProcessDriver::new(name, m, reserve);
        Self {
            name: name.into(),
            root: format!("http://127.0.0.1:{}", inner.port()),
            inner,
            http: reqwest::Client::new(),
            ep: m.sleep_endpoints.clone().unwrap_or_default(),
            park_timeout: Duration::from_secs(m.park_timeout_s.max(1)),
            wake_timeout: Duration::from_secs(m.ready_timeout_s.max(1)),
            asleep: AtomicBool::new(false),
        }
    }

    /// POST `body` to `path`. 409 = a request or transition is running, 503 = no RAM / not loaded / engine failure,
    /// 501 = the engine cannot suspend. A 200 is only accepted when its JSON carries exactly `status == want`; anything else is a failure.
    async fn post(&self, path: &str, body: &serde_json::Value, want: &str, timeout: Duration) -> DriverResult<()> {
        let r = self
            .http
            .post(format!("{}{path}", self.root))
            .timeout(timeout)
            .json(body)
            .send()
            .await
            .map_err(|e| DriverError::Failed(format!("{} POST {path}: {e}", self.name)))?;
        let code = r.status().as_u16();
        match code {
            200..=299 => {
                // Only an explicit, exactly matching acknowledgement counts. An empty body, invalid JSON, `{}` or a non-string
                // `status` leaves the engine in an unknown state (it may still hold its VRAM): an ambiguous failure, which the
                // scheduler resolves by stopping the process.
                let v = r.json::<serde_json::Value>().await.ok();
                match v.as_ref().and_then(|v| v.get("status")).and_then(|s| s.as_str()) {
                    Some(s) if s == want => Ok(()),
                    Some(s) => Err(DriverError::Failed(format!("{} POST {path}: status {s:?}, expected {want:?}", self.name))),
                    None => {
                        Err(DriverError::Failed(format!("{} POST {path}: no valid `status` acknowledgement, expected {want:?}", self.name)))
                    }
                }
            }
            409 => Err(DriverError::Busy(format!("{} POST {path}: busy", self.name))),
            503 => Err(DriverError::Insufficient(format!("{} POST {path}: not enough RAM or VRAM, or not loaded", self.name))),
            _ => Err(DriverError::Failed(format!("{} POST {path}: http {code}", self.name))),
        }
    }

    async fn wait_ready(&self, timeout: Duration) -> DriverResult<()> {
        let deadline = Instant::now() + timeout;
        loop {
            match self.inner.health().await {
                Health::Ready => return Ok(()),
                Health::Down(why) => return Err(DriverError::Failed(format!("{} went down: {why}", self.name))),
                _ => {}
            }
            if Instant::now() >= deadline {
                return Err(DriverError::Failed(format!("{} did not become ready after wake in time", self.name)));
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }
}

#[async_trait]
impl RuntimeDriver for EngineSleepDriver {
    async fn start(&self) -> DriverResult<()> {
        self.asleep.store(false, Ordering::SeqCst);
        self.inner.start().await
    }
    async fn stop(&self) -> DriverResult<()> {
        let r = self.inner.stop().await;
        if r.is_ok() {
            self.asleep.store(false, Ordering::SeqCst);
        }
        r
    }
    async fn sleep(&self) -> DriverResult<()> {
        self.asleep.store(true, Ordering::SeqCst);
        match self.post(&self.ep.sleep, &self.ep.sleep_body, "asleep", self.park_timeout).await {
            Ok(()) => Ok(()),
            // A definite refusal: the engine did not sleep.
            Err(e @ (DriverError::Busy(_) | DriverError::Insufficient(_))) => {
                self.asleep.store(false, Ordering::SeqCst);
                Err(e)
            }
            // Transport error, timeout or odd answer: the engine may or may not be asleep. Stay "asleep" so health never
            // claims a Ready it cannot vouch for; the scheduler stops the process.
            Err(e) => Err(e),
        }
    }
    async fn wake(&self) -> DriverResult<()> {
        let deadline = Instant::now() + self.wake_timeout;
        loop {
            let left = deadline.saturating_duration_since(Instant::now()).max(Duration::from_millis(1));
            match self.post(&self.ep.wake, &self.ep.wake_body, "awake", left).await {
                Ok(()) => break,
                // The engine is mid-transition: retry until the deadline.
                Err(DriverError::Busy(_)) if Instant::now() < deadline => tokio::time::sleep(Duration::from_millis(50)).await,
                // A 503 on wake means no RAM, "not loaded" or an engine failure, never a plain "not enough VRAM right now"
                // (the router already waited for the VRAM): it must not leave the model parked forever, so it is a failure
                // and the scheduler stops and cold-starts the process.
                Err(DriverError::Insufficient(m)) => return Err(DriverError::Failed(m)),
                Err(e) => return Err(e),
            }
        }
        self.asleep.store(false, Ordering::SeqCst);
        self.wait_ready(deadline.saturating_duration_since(Instant::now()).max(Duration::from_secs(1))).await
    }
    async fn health(&self) -> Health {
        match self.inner.health().await {
            // Whatever the engine's own probe says while it (maybe) sleeps, it is not Ready; only a dead process stays Down.
            Health::Down(why) => Health::Down(why),
            _ if self.asleep.load(Ordering::SeqCst) => Health::Sleeping,
            h => h,
        }
    }
    async fn exited(&self) -> String {
        self.inner.exited().await
    }
    fn endpoint(&self) -> Endpoint {
        self.inner.endpoint()
    }
    fn capabilities(&self) -> DriverCaps {
        DriverCaps { sleep: true, sleep_cmd: true, ..self.inner.capabilities() }
    }
}
