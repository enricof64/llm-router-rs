//! Scriptable driver for tests (no processes, no GPU). Public so integration tests can use it.
use super::*;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

pub type EventLog = Arc<Mutex<Vec<String>>>;

pub struct MockDriver {
    pub name: String,
    pub base_url: String,
    pub log: EventLog,
    start_delay_ms: AtomicU64,
    pub fail_start: AtomicBool,
    up: AtomicBool,
    crashed: tokio::sync::Notify,
}

impl MockDriver {
    pub fn new(name: &str, base_url: &str, log: EventLog) -> Self {
        Self {
            name: name.into(),
            base_url: base_url.into(),
            log,
            start_delay_ms: AtomicU64::new(0),
            fail_start: AtomicBool::new(false),
            up: AtomicBool::new(false),
            crashed: tokio::sync::Notify::new(),
        }
    }
    pub fn with_start_delay(self, d: Duration) -> Self {
        self.set_start_delay(d);
        self
    }
    pub fn set_start_delay(&self, d: Duration) {
        self.start_delay_ms.store(d.as_millis() as u64, Ordering::SeqCst);
    }
    pub fn set_fail_start(&self, v: bool) {
        self.fail_start.store(v, Ordering::SeqCst);
    }
    /// Simulate the engine dying on its own.
    pub fn crash(&self) {
        self.ev("crash");
        self.up.store(false, Ordering::SeqCst);
        self.crashed.notify_waiters();
    }
    fn ev(&self, s: &str) {
        self.log.lock().unwrap().push(format!("{s}:{}", self.name));
    }
}

#[async_trait]
impl RuntimeDriver for MockDriver {
    async fn start(&self) -> DriverResult<()> {
        self.ev("start");
        tokio::time::sleep(Duration::from_millis(self.start_delay_ms.load(Ordering::SeqCst))).await;
        if self.fail_start.load(Ordering::SeqCst) {
            self.ev("start_failed");
            return Err(DriverError::Failed("mock start failure".into()));
        }
        self.up.store(true, Ordering::SeqCst);
        self.ev("ready");
        Ok(())
    }
    async fn stop(&self) -> DriverResult<()> {
        self.ev("stop");
        self.up.store(false, Ordering::SeqCst);
        Ok(())
    }
    async fn health(&self) -> Health {
        if self.up.load(Ordering::SeqCst) { Health::Ready } else { Health::Down("stopped".into()) }
    }
    async fn exited(&self) -> String {
        self.crashed.notified().await;
        format!("{} crashed", self.name)
    }
    fn endpoint(&self) -> Endpoint {
        Endpoint { base_url: self.base_url.clone(), auth_header: None }
    }
}
