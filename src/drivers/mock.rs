//! Scriptable driver for tests (no processes, no GPU). Public so integration tests can use it.
use super::*;
use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::time::Duration;

pub type EventLog = Arc<Mutex<Vec<String>>>;

/// Failure to inject into the next call of a park operation (`"unload"`, `"load"`, `"checkpoint"`, `"restore"`, `"sleep"`, `"wake"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Inject {
    Busy,
    Insufficient,
    Failed,
}

const NOT_PARKED: u8 = 0;
const UNLOADED: u8 = 1;
const CHECKPOINTED: u8 = 2;
const ASLEEP: u8 = 3;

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
    fail_stop: AtomicBool,
    unresponsive: AtomicBool,
    health_delay_ms: AtomicU64,
    stop_gate: Mutex<Option<Arc<tokio::sync::Semaphore>>>,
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
            fail_stop: AtomicBool::new(false),
            unresponsive: AtomicBool::new(false),
            health_delay_ms: AtomicU64::new(0),
            stop_gate: Mutex::new(None),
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
    /// `stop()` fails (the process is left running), like a helper that rejects or times out `/stop`.
    pub fn set_fail_stop(&self, v: bool) {
        self.fail_stop.store(v, Ordering::SeqCst);
    }
    /// `health()` reports `Down` while the process is still up (a hung engine).
    pub fn set_unresponsive(&self, v: bool) {
        self.unresponsive.store(v, Ordering::SeqCst);
    }
    /// `health()` answers only after this long (a slow probe).
    pub fn set_health_delay(&self, d: Duration) {
        self.health_delay_ms.store(d.as_millis() as u64, Ordering::SeqCst);
    }
    /// The next `stop()` calls log `stop:<name>` and then block until [`release_stop`](Self::release_stop).
    pub fn arm_stop_gate(&self) {
        *self.stop_gate.lock().unwrap() = Some(Arc::new(tokio::sync::Semaphore::new(0)));
    }
    pub fn release_stop(&self) {
        if let Some(g) = self.stop_gate.lock().unwrap().take() {
            g.add_permits(1 << 20);
        }
    }
    /// Whether the simulated engine process is running.
    pub fn is_up(&self) -> bool {
        self.up.load(Ordering::SeqCst)
    }
    /// Which park operations this mock claims to support (default: none, like a plain process).
    pub fn set_caps(&self, unload: bool, checkpoint: bool, sleep: bool) {
        *self.caps.lock().unwrap() = DriverCaps { unload, checkpoint, sleep, sleep_cmd: false };
    }
    /// The mock can be commanded to sleep and wake (`sleep()` / `wake()`), like an `engine_sleep` driver.
    pub fn set_sleep_cmd(&self, v: bool) {
        let mut c = self.caps.lock().unwrap();
        c.sleep_cmd = v;
        c.sleep |= v;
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
        let gate = self.stop_gate.lock().unwrap().clone();
        if let Some(g) = gate {
            let _ = g.acquire().await;
        }
        if self.fail_stop.load(Ordering::SeqCst) {
            self.ev("stop_failed");
            return Err(DriverError::Failed("mock stop failure".into()));
        }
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
    async fn sleep(&self) -> DriverResult<()> {
        self.op("sleep", ASLEEP, NOT_PARKED)
    }
    async fn wake(&self) -> DriverResult<()> {
        self.op("wake", NOT_PARKED, ASLEEP)
    }
    async fn health(&self) -> Health {
        let delay = self.health_delay_ms.load(Ordering::SeqCst);
        if delay > 0 {
            tokio::time::sleep(Duration::from_millis(delay)).await;
        }
        if self.unresponsive.load(Ordering::SeqCst) {
            return Health::Down("unresponsive".into());
        }
        if !self.up.load(Ordering::SeqCst) {
            Health::Down("stopped".into())
        } else if self.parked.load(Ordering::SeqCst) == ASLEEP {
            Health::Sleeping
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
