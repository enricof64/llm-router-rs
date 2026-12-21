//! Scriptable driver for tests (no processes, no GPU). Public so integration tests can use it.
use super::*;
use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::time::Duration;

pub type EventLog = Arc<Mutex<Vec<String>>>;

/// Failure to inject into the next call of a park operation (`"unload"`, `"load"`, `"checkpoint"`, `"restore"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Inject {
    Busy,
    Insufficient,
    Failed,
}

const NOT_PARKED: u8 = 0;
const UNLOADED: u8 = 1;
const CHECKPOINTED: u8 = 2;

pub struct MockDriver {
    pub name: String,
    pub base_url: String,
    pub log: EventLog,
    start_delay_ms: AtomicU64,
    pub fail_start: AtomicBool,
    up: AtomicBool,
    parked: AtomicU8,
    sleeping: AtomicBool,
    caps: Mutex<DriverCaps>,
    inject: Mutex<HashMap<&'static str, VecDeque<Inject>>>,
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
            parked: AtomicU8::new(NOT_PARKED),
            sleeping: AtomicBool::new(false),
            caps: Mutex::new(DriverCaps::default()),
            inject: Mutex::new(HashMap::new()),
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
    /// Which park operations this mock claims to support (default: none, like a plain process).
    pub fn set_caps(&self, unload: bool, checkpoint: bool, sleep: bool) {
        *self.caps.lock().unwrap() = DriverCaps { unload, checkpoint, sleep };
    }
    /// Make the next calls of `op` fail in this order; afterwards calls succeed again.
    pub fn inject(&self, op: &'static str, errs: impl IntoIterator<Item = Inject>) {
        self.inject.lock().unwrap().entry(op).or_default().extend(errs);
    }
    /// The engine reports itself asleep (VRAM freed, process alive) until cleared.
    pub fn set_sleeping(&self, v: bool) {
        self.sleeping.store(v, Ordering::SeqCst);
    }
    fn op(&self, op: &'static str, to: u8, from: u8) -> DriverResult<()> {
        self.ev(op);
        let injected = self.inject.lock().unwrap().get_mut(op).and_then(|q| q.pop_front());
        match injected {
            Some(Inject::Busy) => return Err(DriverError::Busy(format!("mock {op} busy"))),
            Some(Inject::Insufficient) => return Err(DriverError::Insufficient(format!("mock {op}: no vram"))),
            Some(Inject::Failed) => return Err(DriverError::Failed(format!("mock {op} failed"))),
            None => {}
        }
        if !self.up.load(Ordering::SeqCst) || self.parked.load(Ordering::SeqCst) != from {
            return Err(DriverError::Failed(format!("mock {op}: wrong state")));
        }
        self.parked.store(to, Ordering::SeqCst);
        Ok(())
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
        self.parked.store(NOT_PARKED, Ordering::SeqCst);
        self.ev("ready");
        Ok(())
    }
    async fn stop(&self) -> DriverResult<()> {
        self.ev("stop");
        self.up.store(false, Ordering::SeqCst);
        self.parked.store(NOT_PARKED, Ordering::SeqCst);
        Ok(())
    }
    async fn unload(&self) -> DriverResult<()> {
        self.op("unload", UNLOADED, NOT_PARKED)
    }
    async fn load(&self) -> DriverResult<()> {
        self.op("load", NOT_PARKED, UNLOADED)
    }
    async fn checkpoint(&self) -> DriverResult<()> {
        self.op("checkpoint", CHECKPOINTED, NOT_PARKED)
    }
    async fn restore(&self) -> DriverResult<()> {
        self.op("restore", NOT_PARKED, CHECKPOINTED)
    }
    async fn health(&self) -> Health {
        if !self.up.load(Ordering::SeqCst) {
            Health::Down("stopped".into())
        } else if self.parked.load(Ordering::SeqCst) != NOT_PARKED {
            Health::Unloaded
        } else if self.sleeping.load(Ordering::SeqCst) {
            Health::Sleeping
        } else {
            Health::Ready
        }
    }
    fn capabilities(&self) -> DriverCaps {
        self.caps.lock().unwrap().clone()
    }
    async fn exited(&self) -> String {
        self.crashed.notified().await;
        format!("{} crashed", self.name)
    }
    fn endpoint(&self) -> Endpoint {
        Endpoint { base_url: self.base_url.clone(), auth_header: None }
    }
}
