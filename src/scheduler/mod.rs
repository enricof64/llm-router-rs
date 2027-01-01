//! Pool scheduler (ARCHITECTURE §2, §3, §17.1): scheduler-owned transactions, singleflight, admission with slot
//! reservation, drain, resident eviction/restore, priority gating. Parking beyond `stop`: see `park.rs`.
use crate::config::{Config, Tier};
use crate::drivers::RuntimeDriver;
use crate::hardware::HardwareMonitor;
use serde::Serialize;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};
use tokio::sync::{Notify, watch};

mod deps;
mod hang;
mod housekeeping;
mod park;
pub mod reload;
mod test_mode;
mod warmup;

#[cfg(test)]
mod audit2_tests;
#[cfg(test)]
mod cancel_tests;
#[cfg(test)]
mod hard5_tests;
#[cfg(test)]
mod harden_tests;
#[cfg(test)]
mod rv1_tests;
#[cfg(test)]
mod rv3_tests;

pub use crate::config::Priority;

/// Longest wait for the pool in the final stop of `shutdown()` (after the drain deadline); on expiry the stops run anyway.
const SHUTDOWN_POOL_MARGIN: Duration = if cfg!(test) { Duration::from_secs(1) } else { Duration::from_secs(10) };
pub use test_mode::{MAX_TTL_S as TEST_MODE_MAX_TTL_S, TestModeInfo};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum BackendState {
    Stopped,
    Starting,
    Hot,
    Draining,
    Unloaded,
    Checkpointed,
    Sleeping,
    Stopping,
    Failed,
}

#[derive(Debug, Clone, thiserror::Error)]
pub enum SchedError {
    #[error("unknown backend {0}")]
    Unknown(String),
    #[error("background request rejected: interactive traffic active")]
    BackgroundBusy,
    #[error("drain timeout waiting for in-flight requests on {0}")]
    DrainTimeout(String),
    #[error("insufficient resources: {0}")]
    Insufficient(String),
    #[error("start failed for {0}: {1}")]
    StartFailed(String, String),
    #[error("resident {0} is evicted by an exclusive model")]
    ResidentEvicted(String),
    #[error("no free slot on the hot model")]
    SlotsFull,
    #[error("backend is not hot (ride requests never swap)")]
    NotHot,
    #[error("backend {0} kept changing state")]
    Unstable(String),
    #[error("dependency {0} not healthy after {1} s")]
    DependencyUnhealthy(String, u64),
    #[error("the pool did not become available in time (a transaction or stop is stuck)")]
    PoolBusy,
    #[error("could not stop {0}: {1}")]
    StopFailed(String, String),
    #[error("test mode is on: the router does not start, swap, load or unpark models until it is turned off or expires")]
    TestMode,
}

pub struct Backend {
    pub name: String,
    /// Active model config (what is running, or will start next). Swapped by `reload`; read through `cfg()`.
    model: RwLock<Arc<crate::config::Model>>,
    driver: RwLock<Arc<dyn RuntimeDriver>>,
    state: Mutex<BackendState>,
    in_flight: AtomicUsize,
    notify: Notify,
    suppressed: AtomicBool,
    /// Admissions since the last transaction started: lets the transaction hold the pool until its waiters got in.
    claims: AtomicUsize,
    /// Requests currently inside `acquire_for` (waiting for the transaction or a slot): when this drops to zero the claim
    /// grace has nobody left to wait for (every waiter claimed or disconnected), so the pool is released at once.
    seekers: AtomicUsize,
    /// Bumped on every intentional start/stop so a crash supervisor can tell its own generation is over.
    epoch: AtomicU64,
    epoch_notify: Notify,
    last_error: Mutex<Option<String>>,
    /// `waiting for <dep>` while a transaction of this backend waits for a dependency to report Ready (`deps.rs`).
    waiting_for: Mutex<Option<String>>,
    /// Last admission or completion of a request; drives the idle TTL (ARCHITECTURE §6, §12).
    last_activity: Mutex<Instant>,
    /// When the backend entered a parked state (oldest retained is reclaimed first, I6).
    parked_at: Mutex<Option<Instant>>,
    /// Hot-reload bookkeeping (see `reload.rs`).
    reload: reload::BackendReload,
    /// A stop failed or could not be confirmed: the engine may still hold VRAM. The backend is `Failed` but stays visible
    /// to victim selection until a stop succeeds.
    unconfirmed: AtomicBool,
    /// Hang detection (`hang.rs`): consecutive failed health probes and the alert flag. Never acted upon automatically.
    probe_fails: AtomicU32,
    unhealthy: AtomicBool,
}

/// Which slot limit an admission is held to.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Slots {
    /// None: the caller manages its own concurrency (warm-up, compat metadata).
    Off,
    /// `ride` requests: `max_concurrency` (unset = 1).
    Ride,
    /// Ordinary requests: only an explicit non-zero `max_concurrency`.
    Ordinary,
}

pub enum Admit {
    Admitted(InFlightGuard),
    NotHot,
    SlotsFull,
}

pub struct InFlightGuard {
    backend: Arc<Backend>,
    /// Whether finishing this request refreshes the idle-TTL clock (a ride-alias request does not, see [`Backend::try_admit_opts`]).
    touch: bool,
}

/// Per-request options of [`Scheduler::acquire_opts`].
#[derive(Clone, Copy, Debug)]
pub struct AcquireOpts {
    /// Admission and completion refresh the backend's idle-TTL clock (default). False for requests admitted through a `ride`
    /// alias unless the model sets `ride_refreshes_ttl`.
    pub touch: bool,
    /// Upper bound on how long a swap started for this request waits for in-flight work of the model(s) in its way to drain,
    /// applied only when this request creates the transaction. Shorter than `scheduler.drain_timeout_s` wins (same error).
    pub drain_bound: Option<Duration>,
}

impl Default for AcquireOpts {
    fn default() -> Self {
        Self { touch: true, drain_bound: None }
    }
}

impl InFlightGuard {
    pub fn backend_name(&self) -> &str {
        &self.backend.name
    }
}

/// Counts a request inside `acquire_for`; dropped on every exit, a cancelled (disconnected) request included.
struct Seeker(Arc<Backend>);

impl Seeker {
    fn new(b: &Arc<Backend>) -> Self {
        b.seekers.fetch_add(1, Ordering::SeqCst);
        Self(b.clone())
    }
}

impl Drop for Seeker {
    fn drop(&mut self) {
        self.0.seekers.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.backend.in_flight.fetch_sub(1, Ordering::SeqCst);
        if self.touch {
            self.backend.touch();
        }
        self.backend.notify.notify_waiters();
    }
}

impl Backend {
    fn new(name: &str, cfg: crate::config::Model, driver: Arc<dyn RuntimeDriver>) -> Arc<Self> {
        let initial = if cfg.tier == Tier::Remote { BackendState::Hot } else { BackendState::Stopped };
        Arc::new(Self {
            name: name.into(),
            model: RwLock::new(Arc::new(cfg)),
            driver: RwLock::new(driver),
            state: Mutex::new(initial),
            in_flight: AtomicUsize::new(0),
            notify: Notify::new(),
            suppressed: AtomicBool::new(false),
            claims: AtomicUsize::new(0),
            seekers: AtomicUsize::new(0),
            epoch: AtomicU64::new(0),
            epoch_notify: Notify::new(),
            last_error: Mutex::new(None),
            waiting_for: Mutex::new(None),
            last_activity: Mutex::new(Instant::now()),
            parked_at: Mutex::new(None),
            reload: Default::default(),
            unconfirmed: AtomicBool::new(false),
            probe_fails: AtomicU32::new(0),
            unhealthy: AtomicBool::new(false),
        })
    }

    /// Active model config. A snapshot: it does not change under the caller; a reload swaps it for later callers.
    pub fn cfg(&self) -> Arc<crate::config::Model> {
        self.model.read().unwrap().clone()
    }
    pub fn driver(&self) -> Arc<dyn RuntimeDriver> {
        self.driver.read().unwrap().clone()
    }

    fn touch(&self) {
        *self.last_activity.lock().unwrap() = Instant::now();
    }

    /// Atomically claim an idle Hot backend for parking: Hot, nothing in flight, idle for longer than `ttl`.
    /// Flips it to Draining under the state lock so no request can be admitted afterwards.
    fn try_begin_park(&self, ttl: Duration) -> bool {
        let mut st = self.state.lock().unwrap();
        if *st != BackendState::Hot || self.in_flight.load(Ordering::SeqCst) != 0 {
            return false;
        }
        if self.last_activity.lock().unwrap().elapsed() <= ttl {
            return false;
        }
        *st = BackendState::Draining;
        true
    }

    pub fn state(&self) -> BackendState {
        *self.state.lock().unwrap()
    }
    /// Hang-detection alert (see `hang.rs`).
    pub fn is_unhealthy(&self) -> bool {
        self.unhealthy.load(Ordering::SeqCst)
    }
    pub fn in_flight(&self) -> usize {
        self.in_flight.load(Ordering::SeqCst)
    }
    /// A crash of generation `epoch` was observed: close admission and start a new generation, but only if that generation
    /// is still the live one (an intentional start/stop bumps the epoch before it changes the state). Returns the new epoch.
    fn close_on_crash(&self, epoch: u64) -> Option<u64> {
        let mut st = self.state.lock().unwrap();
        if self.epoch.load(Ordering::SeqCst) != epoch
            || matches!(*st, BackendState::Stopped | BackendState::Failed | BackendState::Stopping)
        {
            return None;
        }
        let e = self.bump_epoch();
        *st = BackendState::Stopping;
        drop(st);
        self.notify.notify_waiters();
        Some(e)
    }
    fn bump_epoch(&self) -> u64 {
        let e = self.epoch.fetch_add(1, Ordering::SeqCst) + 1;
        self.epoch_notify.notify_waiters();
        e
    }
    fn set_state(&self, s: BackendState) {
        *self.state.lock().unwrap() = s;
        self.notify.notify_waiters();
    }

    /// Atomic check-and-reserve: state is Hot and (if `enforce_slots`) a slot is free (ARCHITECTURE I3).
    pub fn try_admit(self: &Arc<Self>, enforce_slots: bool) -> Admit {
        self.try_admit_slots(if enforce_slots { Slots::Ride } else { Slots::Off })
    }

    pub fn try_admit_slots(self: &Arc<Self>, slots: Slots) -> Admit {
        self.try_admit_opts(slots, true)
    }

    /// [`try_admit_slots`](Self::try_admit_slots); with `touch = false` neither the admission nor the request's completion
    /// refreshes the idle-TTL clock. While the request is in flight the backend is never parked (in-flight > 0).
    pub fn try_admit_opts(self: &Arc<Self>, slots: Slots, touch: bool) -> Admit {
        let st = self.state.lock().unwrap();
        // A removed backend takes no new work (the flag is set under this same lock, see `reload.rs`).
        if *st != BackendState::Hot || self.reload.removed() {
            return Admit::NotHot;
        }
        let cfg = self.cfg();
        let limit = match slots {
            Slots::Off => None,
            Slots::Ride => Some(cfg.slots()),
            Slots::Ordinary => cfg.slot_limit(),
        };
        if limit.is_some_and(|l| self.in_flight.load(Ordering::SeqCst) >= l) {
            return Admit::SlotsFull;
        }
        self.in_flight.fetch_add(1, Ordering::SeqCst);
        if touch {
            self.touch();
        }
        Admit::Admitted(InFlightGuard { backend: self.clone(), touch })
    }

    /// Wait (up to `timeout`) for a free slot on a Hot backend. Used by `ride` aliases: never touches the swap path.
    pub async fn admit_wait(self: &Arc<Self>, enforce_slots: bool, timeout: Duration) -> Admit {
        self.admit_wait_slots(if enforce_slots { Slots::Ride } else { Slots::Off }, timeout).await
    }

    pub async fn admit_wait_slots(self: &Arc<Self>, slots: Slots, timeout: Duration) -> Admit {
        self.admit_wait_opts(slots, timeout, true).await
    }

    pub async fn admit_wait_opts(self: &Arc<Self>, slots: Slots, timeout: Duration, touch: bool) -> Admit {
        let deadline = Instant::now() + timeout;
        loop {
            let fut = self.notify.notified();
            tokio::pin!(fut);
            fut.as_mut().enable();
            match self.try_admit_opts(slots, touch) {
                Admit::SlotsFull => {}
                other => return other,
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() || tokio::time::timeout(left, fut).await.is_err() {
                return Admit::SlotsFull;
            }
        }
    }

    /// Close admission and wait for in-flight work to finish. Returns false on timeout (state is left Draining).
    async fn drain(&self, timeout: Duration) -> bool {
        {
            let mut st = self.state.lock().unwrap();
            if *st == BackendState::Hot {
                *st = BackendState::Draining;
            }
        }
        let deadline = Instant::now() + timeout;
        loop {
            let fut = self.notify.notified();
            tokio::pin!(fut);
            fut.as_mut().enable();
            if self.in_flight.load(Ordering::SeqCst) == 0 {
                return true;
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() || tokio::time::timeout(left, fut).await.is_err() {
                return false;
            }
        }
    }
}

type TxnResult = Result<(), SchedError>;

/// Bookkeeping of one spawned transaction (`ensure_hot`): its entry in `txns` and, for interactive ones, the pending
/// count. Released by [`run`](Self::run) on the normal path and by `Drop` on any other (a panic unwinding the task).
/// The result sender dies with the task, so joiners then see "transaction dropped" instead of waiting.
struct TxnCleanup {
    s: Arc<Scheduler>,
    name: String,
    interactive: bool,
    done: bool,
    /// The `txns` entry was already removed by a cancel (a newer transaction of the same name may own the slot now).
    entry_removed: bool,
}

impl TxnCleanup {
    fn run(&mut self) {
        if std::mem::replace(&mut self.done, true) {
            return;
        }
        if !self.entry_removed {
            self.s.txns.lock().unwrap_or_else(|e| e.into_inner()).remove(&self.name);
        }
        if self.interactive {
            self.s.interactive_pending.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

impl Drop for TxnCleanup {
    fn drop(&mut self) {
        self.run();
    }
}

pub struct Scheduler {
    /// Shared handle to the active config; `cfg.current()` is the snapshot for one decision/request.
    pub cfg: crate::config::ConfigHandle,
    backends: RwLock<HashMap<String, Arc<Backend>>>,
    /// Builds the driver of a model added or changed by a reload (default: the real drivers).
    driver_factory: Mutex<Option<reload::DriverFactory>>,
    hw: Arc<dyn HardwareMonitor>,
    pool: tokio::sync::Mutex<()>,
    txns: Mutex<HashMap<String, watch::Receiver<Option<TxnResult>>>>,
    txns_cancelled: AtomicU64,
    interactive_active: AtomicUsize,
    interactive_pending: AtomicUsize,
    evicted: Mutex<Vec<String>>,
    reserve: Arc<AtomicU64>,
    pub last_swap_ms: AtomicU64,
    pub swap_count: AtomicU64,
    shutting_down: AtomicBool,
    hk_stop: watch::Sender<bool>,
    hk_handle: Mutex<Vec<tokio::task::JoinHandle<()>>>,
    /// Scheduler-owned tasks (transactions, crash handlers): shutdown joins them with a deadline, then aborts the rest.
    tasks: Mutex<Vec<tokio::task::JoinHandle<()>>>,
    /// Last hang-detection round (`hang.rs`).
    last_probe: Mutex<Option<Instant>>,
    home_busy: AtomicBool,
    /// (consecutive failed home restores, no restore attempt before this instant)
    home_backoff: Mutex<(u32, Option<Instant>)>,
    /// Same, for housekeeping retries of residents whose restore failed (`restore_pool`).
    restore_backoff: Mutex<(u32, Option<Instant>)>,
    /// Test mode (hold the pool), see `test_mode.rs`.
    test_mode: Mutex<Option<test_mode::TestModeState>>,
    /// Shared metrics/tracing handle (cheap clone); the gateway and admin API use the same one.
    pub metrics: crate::metrics::Metrics,
}

pub struct ActivityGuard {
    sched: Arc<Scheduler>,
    interactive: bool,
}
impl Drop for ActivityGuard {
    fn drop(&mut self) {
        if self.interactive {
            self.sched.interactive_active.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

#[derive(Serialize)]
pub struct BackendStatus {
    pub name: String,
    pub tier: Tier,
    pub state: BackendState,
    pub in_flight: usize,
    pub suppressed: bool,
    pub last_error: Option<String>,
    /// `waiting for <dep>` while the backend's start transaction waits for a dependency health probe (ARCHITECTURE §3).
    pub waiting_for: Option<String>,
    /// Running with an older launch config than the active one; picks the new one up at its next start (ARCHITECTURE §18).
    pub config_stale: bool,
    /// No longer in the config; stopped once idle.
    pub removed: bool,
    /// A stop failed or was not confirmed: the engine may still hold VRAM (the backend is `Failed` but still a swap victim).
    pub stop_unconfirmed: bool,
    /// Hang detection alert: health probes kept failing while the backend is Hot (never acted upon automatically).
    pub unhealthy: bool,
}

/// What starting a backend would do right now (see `Scheduler::plan_preview`).
#[derive(Debug, Clone, Serialize)]
pub struct PlanPreview {
    pub state: BackendState,
    pub suppressed: bool,
    pub needs_start: bool,
    pub victims: Vec<String>,
    pub dependencies_to_start: Vec<String>,
    pub restores: Vec<String>,
}

impl Scheduler {
    pub fn new(
        cfg: Arc<Config>,
        hw: Arc<dyn HardwareMonitor>,
        drivers: HashMap<String, Arc<dyn RuntimeDriver>>,
        reserve: Arc<AtomicU64>,
    ) -> Arc<Self> {
        let cfg_traffic = cfg.server.traffic_buffer;
        let backends: HashMap<String, Arc<Backend>> = cfg
            .models
            .iter()
            .map(|(n, m)| (n.clone(), Backend::new(n, m.clone(), drivers.get(n).expect("driver for every model").clone())))
            .collect();
        Arc::new(Self {
            cfg: crate::config::ConfigHandle::new(cfg),
            backends: RwLock::new(backends),
            driver_factory: Mutex::new(None),
            hw,
            pool: tokio::sync::Mutex::new(()),
            txns: Mutex::new(HashMap::new()),
            txns_cancelled: AtomicU64::new(0),
            interactive_active: AtomicUsize::new(0),
            interactive_pending: AtomicUsize::new(0),
            evicted: Mutex::new(Vec::new()),
            reserve,
            last_swap_ms: AtomicU64::new(0),
            swap_count: AtomicU64::new(0),
            shutting_down: AtomicBool::new(false),
            hk_stop: watch::channel(false).0,
            hk_handle: Mutex::new(Vec::new()),
            tasks: Mutex::new(Vec::new()),
            last_probe: Mutex::new(None),
            home_busy: AtomicBool::new(false),
            home_backoff: Mutex::new((0, None)),
            restore_backoff: Mutex::new((0, None)),
            test_mode: Mutex::new(None),
            metrics: crate::metrics::Metrics::new(cfg_traffic),
        })
    }

    pub fn hw(&self) -> &Arc<dyn HardwareMonitor> {
        &self.hw
    }

    pub fn is_suppressed(&self, n: &str) -> bool {
        self.backend(n).map(|b| b.suppressed.load(Ordering::SeqCst)).unwrap_or(false)
    }

    pub fn backend(&self, n: &str) -> Option<Arc<Backend>> {
        self.backends.read().unwrap().get(n).cloned()
    }

    /// Every backend (a snapshot of the pool membership; new models appear after a reload).
    pub fn all_backends(&self) -> Vec<Arc<Backend>> {
        self.backends.read().unwrap().values().cloned().collect()
    }

    /// Backend that must exist (callers validated the name against the config/pool).
    fn bk(&self, n: &str) -> Arc<Backend> {
        self.backend(n).unwrap_or_else(|| panic!("backend {n} not in the pool"))
    }

    /// Tracks a request for priority gating; hold it for the whole request (incl. streamed body). Counts every interactive
    /// request: use [`begin_request_for`](Self::begin_request_for) when the candidate backends are known.
    pub fn begin_request(self: &Arc<Self>, prio: Priority) -> ActivityGuard {
        self.guard(prio == Priority::Interactive)
    }

    /// Like `begin_request`, but an interactive request counts as activity (it blocks background swaps and the home restore)
    /// only if one of its candidate backends can contend for a GPU swap, i.e. is `gpu_exclusive`. Remote tiers, residents and
    /// CPU helpers never swap, so their traffic must not starve background work. Unknown names count as non-contending.
    pub fn begin_request_for<'a>(self: &Arc<Self>, prio: Priority, candidates: impl IntoIterator<Item = &'a str>) -> ActivityGuard {
        let contends = prio == Priority::Interactive
            && candidates.into_iter().any(|n| self.backend(n).is_some_and(|b| b.cfg().tier == Tier::GpuExclusive));
        self.guard(contends)
    }

    /// A guard that never counts as interactive activity (metadata polls, WebSocket sessions: the session's in-flight guard
    /// already keeps its model from being swapped away, and a session open for hours must not hold off the home restore).
    pub fn begin_untracked(self: &Arc<Self>) -> ActivityGuard {
        self.guard(false)
    }

    fn guard(self: &Arc<Self>, interactive: bool) -> ActivityGuard {
        if interactive {
            self.interactive_active.fetch_add(1, Ordering::SeqCst);
        }
        ActivityGuard { sched: self.clone(), interactive }
    }

    /// Start every `autostart` backend (restore_order first), then remote ones are already Hot.
    pub async fn boot(self: &Arc<Self>) {
        let mut order: Vec<String> = self.cfg.current().scheduler.restore_order.clone();
        for (n, m) in &self.cfg.current().models {
            if m.autostart && !order.contains(n) {
                order.push(n.clone());
            }
        }
        for n in order {
            if self.cfg.current().models.get(&n).map(|m| m.autostart).unwrap_or(false) {
                if let Err(e) = self.ensure_hot(&n, Priority::Interactive).await {
                    tracing::error!(model = %n, "boot start failed: {e}");
                }
            }
        }
    }

    /// Make `name` Hot, swapping if needed. Returns the wait in ms (0 if it was already Hot).
    pub async fn ensure_hot(self: &Arc<Self>, name: &str, prio: Priority) -> Result<u64, SchedError> {
        self.ensure_hot_opts(name, prio, false).await
    }

    /// `home` marks a housekeeping home restore: it is gated by the caller (no interactive traffic when it starts),
    /// re-checks right before it takes the pool, never waits for claims, and aborts if the router is shutting down.
    async fn ensure_hot_opts(self: &Arc<Self>, name: &str, prio: Priority, home: bool) -> Result<u64, SchedError> {
        self.ensure_hot_inner(name, prio, home, false, None).await
    }

    /// `operator` marks an explicit admin start: it is the one path that still works while test mode is on.
    async fn ensure_hot_inner(
        self: &Arc<Self>,
        name: &str,
        prio: Priority,
        home: bool,
        operator: bool,
        drain_bound: Option<Duration>,
    ) -> Result<u64, SchedError> {
        let b = self.backend(name).ok_or_else(|| SchedError::Unknown(name.into()))?;
        let t0 = Instant::now();
        b.touch();
        for _round in 0..8 {
            if b.reload.removed() {
                return Err(SchedError::Unknown(format!("{name} was removed from the config")));
            }
            if b.state() == BackendState::Hot {
                return Ok(t0.elapsed().as_millis() as u64);
            }
            if self.shutting_down.load(Ordering::SeqCst) {
                return Err(SchedError::StartFailed(name.into(), "router is shutting down".into()));
            }
            if !operator && self.test_mode_on() {
                return Err(SchedError::TestMode);
            }
            if b.suppressed.load(Ordering::SeqCst) {
                return Err(SchedError::ResidentEvicted(name.into()));
            }
            if prio == Priority::Background && !home {
                self.wait_no_interactive().await?;
            }
            let mut rx = {
                let mut t = self.txns.lock().unwrap();
                if let Some(rx) = t.get(name) {
                    rx.clone()
                } else {
                    let (tx, rx) = watch::channel(None);
                    t.insert(name.to_string(), rx.clone());
                    if prio == Priority::Interactive {
                        self.interactive_pending.fetch_add(1, Ordering::SeqCst);
                    }
                    let s = self.clone();
                    let n = name.to_string();
                    // Scheduler-owned: survives the requester being dropped (client disconnect).
                    let h = tokio::spawn(async move {
                        // Cleanup runs on every exit, a panic in the transaction included: otherwise the entry stays in
                        // `txns` (later callers join a dead receiver) and `interactive_pending` never comes back down.
                        let mut cleanup = TxnCleanup {
                            s: s.clone(),
                            name: n.clone(),
                            interactive: prio == Priority::Interactive,
                            done: false,
                            entry_removed: false,
                        };
                        // Queueing phase (waiting for interactive traffic to clear, then for the pool): nothing has been touched
                        // yet, so if every requester goes away meanwhile the transaction is cancelled instead of run for nobody.
                        let queued = async {
                            let pre = match prio {
                                Priority::Background if !home => s.wait_no_interactive().await.err(),
                                _ => None,
                            };
                            // The pool stays locked until the waiters of this transaction have been admitted (grace-bounded):
                            // otherwise a queued transaction for another model drains the backend before anyone used it.
                            (pre, s.lock_pool().await)
                        };
                        tokio::pin!(queued);
                        let outcome = loop {
                            tokio::select! {
                                q = &mut queued => break Some(q),
                                _ = s.no_requesters(&tx) => {
                                    if s.cancel_unwanted(&tx, &mut cleanup) {
                                        break None;
                                    }
                                }
                            }
                        };
                        let Some((pre, pool)) = outcome else {
                            cleanup.run();
                            return;
                        };
                        // Last look before acting (the first victim is selected inside `run_txn`): nobody left means no action.
                        if s.cancel_unwanted(&tx, &mut cleanup) {
                            cleanup.run();
                            drop(pool);
                            return;
                        }
                        // Everything the requester checked before queuing may have changed while it waited (a resident
                        // evicted, a model removed, test mode turned on, shutdown): revalidate before any lifecycle action.
                        // Interactive traffic that showed up while we queued wins over a background transaction.
                        let r = match (&pre, &pool) {
                            (Some(e), _) => Err(e.clone()),
                            (None, Err(e)) => Err(e.clone()),
                            (None, Ok(_)) => match s.txn_gate(&s.bk(&n), operator) {
                                Err(e) => Err(e),
                                Ok(()) if prio == Priority::Background && s.interactive_busy() => Err(SchedError::BackgroundBusy),
                                Ok(()) => s.run_txn(&n, drain_bound).await,
                            },
                        };
                        cleanup.run();
                        let waiters = tx.receiver_count();
                        let ok = r.is_ok();
                        let _ = tx.send(Some(r));
                        if ok && !home {
                            let b = s.bk(&n);
                            let deadline = Instant::now() + Duration::from_millis(1500);
                            // Waiters beyond an explicit slot limit queue for a slot after the transaction: not awaited here.
                            let waiters = b.cfg().slot_limit().map_or(waiters, |l| waiters.min(l));
                            // Nobody left inside `acquire_for` (all claimed or disconnected): nothing to wait for.
                            while b.claims.load(Ordering::SeqCst) < waiters
                                && b.seekers.load(Ordering::SeqCst) > 0
                                && Instant::now() < deadline
                            {
                                tokio::time::sleep(Duration::from_millis(5)).await;
                            }
                        }
                        drop(pool);
                    });
                    self.track(h);
                    rx
                }
            };
            let wait = async {
                loop {
                    if let Some(r) = rx.borrow().clone() {
                        break r;
                    }
                    if rx.changed().await.is_err() {
                        break Err(SchedError::StartFailed(name.into(), "transaction dropped".into()));
                    }
                }
            };
            // A joiner never waits unboundedly: pool wait + drain + a start, then it gives up (the transaction goes on).
            let res = match tokio::time::timeout(self.txn_wait_bound(&b), wait).await {
                Ok(r) => r,
                Err(_) => Err(SchedError::PoolBusy),
            };
            match res {
                // The background transaction we joined yielded to interactive traffic: run our own.
                Err(SchedError::BackgroundBusy) if prio == Priority::Interactive => continue,
                // The transaction we joined was created by a non-operator caller and test mode came on meanwhile.
                Err(SchedError::TestMode) if operator => continue,
                other => other?,
            }
        }
        Err(SchedError::Unstable(name.into()))
    }

    /// Resolves once no requester is waiting on the transaction's result any more (only the registry's own receiver is left).
    /// Polled, because a `watch` sender is not told when receivers go away while another receiver is still alive.
    async fn no_requesters(&self, tx: &watch::Sender<Option<TxnResult>>) {
        while tx.receiver_count() > 1 {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    /// Cancel a transaction that has not acted yet if no requester is left. The check and the removal from `txns` happen under
    /// the registry lock, so a requester either joined before (it is counted, nothing is cancelled) or finds no entry and
    /// starts a fresh transaction. Never called once a victim was selected or anything was stopped.
    fn cancel_unwanted(&self, tx: &watch::Sender<Option<TxnResult>>, cleanup: &mut TxnCleanup) -> bool {
        let mut t = self.txns.lock().unwrap_or_else(|e| e.into_inner());
        if tx.receiver_count() > 1 {
            return false;
        }
        t.remove(&cleanup.name);
        cleanup.entry_removed = true;
        drop(t);
        self.txns_cancelled.fetch_add(1, Ordering::SeqCst);
        tracing::info!(model = %cleanup.name, "queued transaction cancelled: every requester went away before it started");
        true
    }

    /// Number of queued transactions cancelled because their last requester left before they acted.
    pub fn txns_cancelled(&self) -> u64 {
        self.txns_cancelled.load(Ordering::SeqCst)
    }

    /// How long anything may wait for the pool: twice the swap ready timeout.
    fn pool_wait(&self) -> Duration {
        Duration::from_secs(self.cfg.current().scheduler.swap_ready_timeout_s.max(1) * 2)
    }

    /// Bound on a joiner waiting for a transaction it did not start. Derived from the target's own timeouts so a slow but
    /// healthy cold start is never cut off: pool wait + drain + VRAM wait + the target's start + each dependency (start +
    /// health wait) + the restart of every resident (an evict_all transaction brings them back).
    fn txn_wait_bound(&self, target: &Backend) -> Duration {
        let c = self.cfg.current();
        let t = target.cfg();
        let start = |m: &crate::config::Model| m.ready_timeout_s.max(1) + 5;
        let dep_wait = |m: &crate::config::Model| m.dependency_ready_timeout_s.unwrap_or(c.scheduler.dependency_ready_timeout_s);
        let mut secs = start(&t);
        for d in &t.depends_on {
            if let Some(dm) = c.models.get(d) {
                secs += start(dm) + dep_wait(&t);
            }
        }
        // Only evicted residents are restarted by a transaction (`restore_residents`); CPU helpers are never evicted.
        for m in c.models.values().filter(|m| m.tier == Tier::GpuResident) {
            secs += start(m) + dep_wait(m);
        }
        self.pool_wait() + Duration::from_secs(c.scheduler.drain_timeout_s + c.scheduler.vram_wait_s + secs)
    }

    /// Take the pool within `pool_wait`, else `PoolBusy` (a stuck stop or transaction must not freeze every caller).
    async fn lock_pool(&self) -> Result<tokio::sync::MutexGuard<'_, ()>, SchedError> {
        tokio::time::timeout(self.pool_wait(), self.pool.lock()).await.map_err(|_| SchedError::PoolBusy)
    }

    /// Remember a scheduler-owned task so `shutdown` can join it.
    fn track(&self, h: tokio::task::JoinHandle<()>) {
        let mut t = self.tasks.lock().unwrap();
        t.retain(|h| !h.is_finished());
        t.push(h);
    }

    /// Runs with the pool held, right before a transaction acts: the world may have changed while it queued.
    fn txn_gate(&self, b: &Backend, operator: bool) -> TxnResult {
        if b.state() == BackendState::Hot {
            return Ok(()); // nothing to start
        }
        if self.shutting_down.load(Ordering::SeqCst) {
            return Err(SchedError::StartFailed(b.name.clone(), "router is shutting down".into()));
        }
        if !operator && self.test_mode_on() {
            return Err(SchedError::TestMode);
        }
        if b.suppressed.load(Ordering::SeqCst) {
            return Err(SchedError::ResidentEvicted(b.name.clone()));
        }
        if b.reload.removed() {
            return Err(SchedError::Unknown(format!("{} was removed from the config", b.name)));
        }
        Ok(())
    }

    /// Make `name` Hot (unless `ride`) and reserve an in-flight slot. A ride request never swaps: it waits for a slot
    /// on a backend that is already Hot, or fails with `NotHot` so the caller can re-resolve.
    pub async fn acquire(
        self: &Arc<Self>,
        name: &str,
        prio: Priority,
        ride: bool,
        slot_wait: Duration,
    ) -> Result<(InFlightGuard, u64), SchedError> {
        self.acquire_for(name, prio, ride, slot_wait, "-").await
    }

    /// [`acquire`](Self::acquire) on behalf of request `req` (joins the transaction's requester list in the logs).
    pub async fn acquire_for(
        self: &Arc<Self>,
        name: &str,
        prio: Priority,
        ride: bool,
        slot_wait: Duration,
        req: &str,
    ) -> Result<(InFlightGuard, u64), SchedError> {
        self.acquire_opts(name, prio, ride, slot_wait, req, AcquireOpts::default()).await
    }

    /// [`acquire_for`](Self::acquire_for) with per-request [`AcquireOpts`].
    pub async fn acquire_opts(
        self: &Arc<Self>,
        name: &str,
        prio: Priority,
        ride: bool,
        slot_wait: Duration,
        req: &str,
        opts: AcquireOpts,
    ) -> Result<(InFlightGuard, u64), SchedError> {
        let b = self.backend(name).ok_or_else(|| SchedError::Unknown(name.into()))?;
        let _queued = self.metrics.queue_guard(name, prio == Priority::Interactive);
        let _seeker = Seeker::new(&b);
        let mut total = 0;
        for _ in 0..8 {
            if ride {
                return match b.admit_wait_opts(Slots::Ride, slot_wait, opts.touch).await {
                    Admit::Admitted(g) => {
                        self.metrics.admission("admitted");
                        Ok((g, 0))
                    }
                    Admit::SlotsFull => {
                        self.metrics.admission("slots_full");
                        Err(SchedError::SlotsFull)
                    }
                    Admit::NotHot => {
                        self.metrics.admission("not_hot");
                        Err(SchedError::NotHot)
                    }
                };
            }
            if b.state() != BackendState::Hot {
                self.metrics.note_joiner(name, req);
            }
            total += self.ensure_hot_inner(name, prio, false, false, opts.drain_bound).await?;
            // An explicit `max_concurrency` holds ordinary requests too: wait (bounded) for a slot on the Hot backend. The wait
            // never swaps; if the backend stopped being Hot meanwhile the loop makes it Hot again.
            match b.admit_wait_opts(Slots::Ordinary, slot_wait, opts.touch).await {
                Admit::Admitted(g) => {
                    b.claims.fetch_add(1, Ordering::SeqCst);
                    self.metrics.admission("admitted");
                    return Ok((g, total));
                }
                Admit::SlotsFull => {
                    self.metrics.admission("slots_full");
                    return Err(SchedError::SlotsFull);
                }
                Admit::NotHot => {}
            }
        }
        Err(SchedError::Unstable(name.into()))
    }

    async fn wait_no_interactive(&self) -> Result<(), SchedError> {
        let deadline = Instant::now() + Duration::from_secs(self.cfg.current().scheduler.background_max_wait_s);
        while self.interactive_active.load(Ordering::SeqCst) > 0 || self.interactive_pending.load(Ordering::SeqCst) > 0 {
            if Instant::now() > deadline {
                return Err(SchedError::BackgroundBusy);
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        Ok(())
    }

    /// Runs with `pool` held by the caller (the spawned transaction task).
    async fn run_txn(self: &Arc<Self>, name: &str, drain_bound: Option<Duration>) -> TxnResult {
        let txn_id = self.metrics.next_txn_id();
        let t0 = Instant::now();
        let target = self.bk(name);
        target.claims.store(0, Ordering::SeqCst);
        // One model/driver snapshot for the whole transaction: reloads stage from here on (reload.rs).
        let _hold = self.hold_target(&target);
        if matches!(target.state(), BackendState::Stopped | BackendState::Failed) {
            if target.unconfirmed.load(Ordering::SeqCst) && target.driver().stop().await.is_ok() {
                // The leftover engine is gone now: the staged launch config may replace the driver.
                target.unconfirmed.store(false, Ordering::SeqCst);
            }
            self.apply_pending(&target);
        } else if target.state().is_parked() && target.reload.stale() {
            // A parked engine runs with the old launch config and is cold-started with the new one anyway: do it now, before planning.
            self.stop_backend(&target).await?;
            self.apply_pending(&target);
        }
        let mut from: Vec<String> = self.select_victims(&target).iter().map(|v| v.name.clone()).collect();
        from.sort();
        let from = if from.is_empty() { "none".to_string() } else { from.join("+") };
        if target.state() == BackendState::Hot {
            return Ok(());
        }
        tracing::info!(%txn_id, phase = "start", model = name, %from, requesters = ?self.metrics.take_joiners(name), "transaction");
        let res = self.run_txn_phases(name, &txn_id, drain_bound).await;
        let requesters = self.metrics.take_joiners(name);
        match &res {
            Ok(()) => {
                let secs = t0.elapsed().as_secs_f64();
                self.metrics.swap_done(&from, name, secs);
                tracing::info!(%txn_id, phase = "done", model = name, secs, ?requesters, "transaction");
            }
            Err(e) => {
                self.metrics.swap_failed(name, e.reason());
                tracing::warn!(%txn_id, phase = "failed", model = name, error = %e, ?requesters, "transaction");
            }
        }
        res
    }

    async fn run_txn_phases(self: &Arc<Self>, name: &str, txn_id: &str, drain_bound: Option<Duration>) -> TxnResult {
        let t0 = Instant::now();
        let target = self.bk(name);
        target.claims.store(0, Ordering::SeqCst);
        if target.state() == BackendState::Hot {
            return Ok(());
        }
        let mut drain_to = Duration::from_secs(self.cfg.current().scheduler.drain_timeout_s);
        if let Some(bound) = drain_bound {
            drain_to = drain_to.min(bound);
        }
        let ev = self.metrics.events();
        ev.txn_begin(name);

        // ---- plan: who must leave
        let victims = self.select_victims(&target);
        tracing::debug!(%txn_id, phase = "drain", victims = victims.len(), "transaction");
        // ---- drain every victim first (I2: nothing stops with work in flight)
        for v in &victims {
            if !v.drain(drain_to).await {
                for r in &victims {
                    if r.state() == BackendState::Draining {
                        r.set_state(BackendState::Hot);
                    }
                }
                return Err(SchedError::DrainTimeout(v.name.clone()));
            }
        }
        ev.phase(name, "drain");
        tracing::debug!(%txn_id, phase = "park", "transaction");
        // ---- park (the model's strategy when verified and possible, else stop; scheduler/park.rs)
        let mut left_evict_all = false;
        let mut park_err: Option<SchedError> = None;
        for v in &victims {
            if park_err.is_some() {
                // The swap is aborted: victims not touched yet go back to serving.
                if v.state() == BackendState::Draining {
                    v.set_state(BackendState::Hot);
                }
                continue;
            }
            if let Err(e) = self.park_victim(v).await {
                // `v` may still run and hold VRAM: it stays visible (Failed + unconfirmed), nothing is launched over it.
                park_err = Some(e);
                continue;
            }
            if v.cfg().tier == Tier::GpuResident {
                v.suppressed.store(true, Ordering::SeqCst);
                let mut ev = self.evicted.lock().unwrap();
                if !ev.contains(&v.name) {
                    ev.push(v.name.clone()); // a resident whose earlier restore failed is still listed
                }
            }
            if v.cfg().evict_all {
                left_evict_all = true;
            }
        }
        ev.phase(name, "park");
        // ---- everything after parking: any error must bring evicted residents back (no stranded suppression)
        // Never next to an engine that took the GPU for itself (a running `evict_all` model, an unconfirmed exclusive stop).
        let must_restore =
            !target.cfg().evict_all && (left_evict_all || !self.evicted.lock().unwrap().is_empty()) && !self.restore_blocked(&[]);
        tracing::debug!(%txn_id, phase = "start_backend", model = name, "transaction");
        let restore_tried = AtomicBool::new(false);
        let res: TxnResult = if let Some(e) = park_err {
            Err(e)
        } else {
            async {
                if must_restore {
                    restore_tried.store(true, Ordering::SeqCst);
                    // A resident that did not come back keeps its VRAM claim: the exclusive target does not start over it.
                    self.restore_residents().await?;
                }
                self.recompute_reserve();
                self.make_ram_room(&target).await;
                let was_parked = target.state().is_parked();
                let pre: TxnResult = async {
                    self.prepare_dependencies(&target, !victims.is_empty(), &mut vec![target.name.clone()]).await?;
                    self.wait_resources(&target, !victims.is_empty()).await
                }
                .await;
                if let Err(e) = pre {
                    if !(was_parked && target.state().is_parked()) {
                        return Err(e);
                    }
                    // Never leave a parked target wedged: every later request would hit the same wall. Drop the park
                    // (stop) and retry as a plain cold start, which reclaims retained RAM and checks its full footprint.
                    tracing::warn!(model = name, "wake preconditions failed ({e}): stopping the parked backend for a cold start");
                    self.metrics.events().park_fallback(&target.name, &format!("wake preconditions failed ({e}): cold start"));
                    self.stop_backend(&target).await?;
                    self.make_ram_room(&target).await;
                    self.wait_resources(&target, true).await?;
                }
                self.activate_backend(&target).await
            }
            .await
        };
        ev.phase(name, "start");
        if res.is_err() && !restore_tried.load(Ordering::SeqCst) && !self.evicted.lock().unwrap().is_empty() && !self.restore_blocked(&[]) {
            let _ = self.restore_residents().await; // best effort: the transaction already failed; failures stay tracked
        }
        if res.is_ok() {
            self.last_swap_ms.store(t0.elapsed().as_millis() as u64, Ordering::Relaxed);
            if !victims.is_empty() {
                self.swap_count.fetch_add(1, Ordering::Relaxed);
            }
        }
        res
    }

    /// Residents may only come back when no engine holds the GPU against them: a running (or still unconfirmed) `evict_all`
    /// model, or any exclusive engine whose stop was not confirmed (it may still hold VRAM). Starting an on-demand helper
    /// while an `evict_all` model is Hot, or aborting a swap after a failed stop, must leave the residents evicted.
    /// `leaving` = backends about to be stopped by the plan being previewed (they no longer count).
    pub(super) fn restore_blocked(&self, leaving: &[String]) -> bool {
        self.all_backends().iter().filter(|b| !leaving.contains(&b.name)).any(|b| {
            let c = b.cfg();
            let unconfirmed = b.unconfirmed.load(Ordering::SeqCst);
            (c.tier == Tier::GpuExclusive && unconfirmed)
                || (c.evict_all
                    && (unconfirmed
                        || matches!(
                            b.state(),
                            BackendState::Starting | BackendState::Hot | BackendState::Draining | BackendState::Stopping
                        )))
        })
    }

    /// Victim selection shared by `run_txn` and `plan_preview`: which running backends must leave for `target` to start.
    fn select_victims(&self, target: &Arc<Backend>) -> Vec<Arc<Backend>> {
        let mut victims: Vec<Arc<Backend>> = Vec::new();
        if target.cfg().tier == Tier::GpuExclusive {
            for b in self.all_backends() {
                if b.name != target.name
                    && b.cfg().tier == Tier::GpuExclusive
                    && (!matches!(b.state(), BackendState::Stopped | BackendState::Failed) || b.unconfirmed.load(Ordering::SeqCst))
                    && !b.state().is_parked()
                {
                    victims.push(b.clone());
                }
            }
            if target.cfg().evict_all && target.cfg().allow_evict_resident {
                for b in self.all_backends() {
                    if b.cfg().tier == Tier::GpuResident
                        && b.name != target.name
                        && (!matches!(b.state(), BackendState::Stopped | BackendState::Failed) || b.unconfirmed.load(Ordering::SeqCst))
                    {
                        victims.push(b.clone());
                    }
                }
            }
        }
        victims
    }

    /// Pure dry-run of what `ensure_hot(name)` would do right now. No side effects, never starts or stops anything.
    pub fn plan_preview(&self, name: &str) -> Option<PlanPreview> {
        let target = self.backend(name)?;
        let state = target.state();
        let suppressed = target.suppressed.load(Ordering::SeqCst);
        if state == BackendState::Hot {
            return Some(PlanPreview {
                state,
                suppressed,
                needs_start: false,
                victims: vec![],
                dependencies_to_start: vec![],
                restores: vec![],
            });
        }
        let victims = self.select_victims(&target);
        let mut victim_names: Vec<String> = victims.iter().map(|v| v.name.clone()).collect();
        victim_names.sort();
        // Mirrors run_txn: dependencies are started when not Hot (victims are about to stop) and not suppressed
        // (a resident evicted by this very transaction is suppressed afterwards).
        let evicted_now = |d: &str| {
            let b = self.bk(d);
            victims.iter().any(|v| v.name == d) && b.cfg().tier == Tier::GpuResident
        };
        let target_cfg = target.cfg();
        let dependencies_to_start: Vec<String> = target_cfg
            .depends_on
            .iter()
            .filter(|d| {
                let b = self.bk(d);
                let will_be_hot = b.state() == BackendState::Hot && !victims.iter().any(|v| &v.name == *d);
                !will_be_hot && !b.suppressed.load(Ordering::SeqCst) && !evicted_now(d)
            })
            .cloned()
            .collect();
        let evicted = self.evicted.lock().unwrap().clone();
        let left_evict_all = victims.iter().any(|v| v.cfg().evict_all);
        let restores = if !target.cfg().evict_all && (left_evict_all || !evicted.is_empty()) && !self.restore_blocked(&victim_names) {
            evicted
        } else {
            Vec::new()
        };
        Some(PlanPreview { state, suppressed, needs_start: true, victims: victim_names, dependencies_to_start, restores })
    }

    pub fn interactive_busy(&self) -> bool {
        self.interactive_active.load(Ordering::SeqCst) > 0 || self.interactive_pending.load(Ordering::SeqCst) > 0
    }

    /// Engines release VRAM ~2 s after exit: poll real free memory (as the old wrapper scripts did) before giving up.
    async fn wait_resources(&self, t: &Backend, poll: bool) -> TxnResult {
        let deadline = Instant::now() + Duration::from_secs(if poll { self.cfg.current().scheduler.vram_wait_s } else { 0 });
        loop {
            match self.check_resources(t) {
                Ok(()) => return Ok(()),
                Err(e) if Instant::now() >= deadline => return Err(e),
                Err(_) => tokio::time::sleep(Duration::from_millis(250)).await,
            }
        }
    }

    /// Bring every `depends_on` entry of `owner` up (pool held). A dependency that is not Hot goes through the same admission
    /// as a direct request (`admit_and_activate`: its own dependencies, host-RAM room, resource check), then must report
    /// Ready (deps.rs). `stack` = the backends being activated on this path, for cycle detection.
    fn prepare_dependencies<'a>(
        self: &'a Arc<Self>,
        owner: &'a Arc<Backend>,
        poll: bool,
        stack: &'a mut Vec<String>,
    ) -> futures_util::future::BoxFuture<'a, TxnResult> {
        Box::pin(async move {
            for d in &owner.cfg().depends_on {
                let db = self.bk(d);
                if db.suppressed.load(Ordering::SeqCst) {
                    continue;
                }
                if db.state() != BackendState::Hot {
                    // Wakes a parked dependency (load/restore/sleep) instead of starting a second process over it.
                    if stack.contains(&db.name) {
                        return Err(SchedError::StartFailed(owner.name.clone(), format!("dependency cycle through {}", db.name)));
                    }
                    stack.push(db.name.clone());
                    let r = self.admit_and_activate(&db, poll, stack).await;
                    stack.pop();
                    r?;
                }
                // Engines that take all free VRAM at launch need their dependencies holding memory first (deps.rs).
                self.wait_healthy(owner, &db).await?;
            }
            Ok(())
        })
    }

    /// The one activation routine for a backend that is not the transaction's target (a dependency, a resident being
    /// restored); the pool is held. Same admission as the target gets: its dependencies first (recursively), then room in the
    /// host RAM (reclaiming retained backends), then the resource check, then the wake/start. A failed check leaves the backend
    /// untouched and returns the error; callers that must keep retrying (residents) keep it tracked.
    async fn admit_and_activate(self: &Arc<Self>, b: &Arc<Backend>, poll: bool, stack: &mut Vec<String>) -> TxnResult {
        self.prepare_dependencies(b, poll, stack).await?;
        self.make_ram_room(b).await;
        self.wait_resources(b, poll).await?;
        self.activate_backend(b).await
    }

    /// Bring evicted residents back. Every one is attempted; the first failure is returned so the caller never launches an
    /// exclusive model over VRAM a resident still needs. A resident that failed to start or to become healthy stays in
    /// `evicted` (retried by the next restore), one that came back (or was removed from the config) leaves it.
    async fn restore_residents(self: &Arc<Self>) -> TxnResult {
        let (order, evicted) = self.restore_plan();
        let mut first_err: Option<SchedError> = None;
        for n in order {
            if let Err(e) = self.restore_one(&n, &evicted, true).await {
                first_err.get_or_insert(e);
            }
        }
        first_err.map_or(Ok(()), Err)
    }

    /// Housekeeping variant: the pool is taken (never waited for) and released again around every single resident, so a
    /// swap that queued meanwhile gets it between two restores instead of waiting for the whole list, and the restore loop
    /// never holds the pool across more than one bounded start. Stops quietly as soon as the pool is no longer quiet.
    async fn restore_residents_stepwise(self: &Arc<Self>) -> TxnResult {
        let (order, evicted) = self.restore_plan();
        let mut first_err: Option<SchedError> = None;
        for n in order {
            {
                let Ok(_pool) = self.pool.try_lock() else { break };
                if !self.pool_quiet() || self.shutting_down.load(Ordering::SeqCst) {
                    break;
                }
                if let Err(e) = self.restore_one(&n, &evicted, false).await {
                    first_err.get_or_insert(e);
                }
                self.recompute_reserve();
            }
            tokio::task::yield_now().await; // let a queued (FIFO) pool waiter in
        }
        first_err.map_or(Ok(()), Err)
    }

    /// restore_order first (evicted residents, plus remote services with a health probe: they are waited for in place),
    /// then any other evicted resident.
    fn restore_plan(&self) -> (Vec<String>, Vec<String>) {
        let evicted: Vec<String> = self.evicted.lock().unwrap().clone();
        let cfg = self.cfg.current();
        let mut order: Vec<String> = cfg
            .scheduler
            .restore_order
            .iter()
            .filter(|n| evicted.contains(n) || cfg.models.get(*n).is_some_and(|m| m.tier == Tier::Remote && m.health_path.is_some()))
            .cloned()
            .collect();
        for e in &evicted {
            if !order.contains(e) {
                order.push(e.clone());
            }
        }
        (order, evicted)
    }

    /// One step of the restore list; the caller holds the pool.
    /// `poll` = wait for VRAM still being released by what was just stopped (inside a swap); housekeeping steps do not wait.
    async fn restore_one(self: &Arc<Self>, n: &str, evicted: &[String], poll: bool) -> TxnResult {
        let b = self.bk(n);
        if !evicted.iter().any(|e| e == n) {
            // an external service in restore_order: nothing to start, but the next step waits for its probe
            if let Err(e) = self.wait_healthy(&b, &b).await {
                tracing::error!(model = %n, "restore wait failed: {e}");
            }
            return Ok(());
        }
        b.suppressed.store(false, Ordering::SeqCst);
        if b.reload.removed() {
            // removed from the config while evicted: it must not come back
            self.evicted.lock().unwrap().retain(|x| x != n);
            return Ok(());
        }
        // A resident that already started but never became healthy is only waited for again: restarting a running
        // engine would kill it.
        // Through the normal admission (its dependencies, RAM room, resource check): a failed check keeps it tracked for retry.
        let started =
            if b.state() == BackendState::Hot { Ok(()) } else { self.admit_and_activate(&b, poll, &mut vec![b.name.clone()]).await };
        // each step waits for real readiness before the next one (a no-op for engines whose start already did)
        let r = match started {
            Ok(()) => self.wait_healthy(&b, &b).await,
            Err(e) => Err(e),
        };
        match r {
            Ok(()) => {
                self.evicted.lock().unwrap().retain(|x| x != n);
                Ok(())
            }
            Err(e) => {
                tracing::error!(model = %n, "resident restore failed (kept for retry): {e}");
                Err(e)
            }
        }
    }

    async fn start_backend(self: &Arc<Self>, b: &Arc<Backend>) -> TxnResult {
        b.bump_epoch();
        b.set_state(BackendState::Starting);
        if !b.reload.held() {
            self.apply_pending(b); // a config reload staged launch changes for this backend: they apply now
        }
        let to = Duration::from_secs(b.cfg().ready_timeout_s.max(1) + 5);
        match tokio::time::timeout(to, b.driver().start()).await {
            Ok(Ok(())) => {
                *b.last_error.lock().unwrap() = None;
                b.unconfirmed.store(false, Ordering::SeqCst);
                b.set_state(BackendState::Hot);
                if b.cfg().tier != Tier::Remote {
                    self.supervise(b.clone());
                }
                self.fire_warmup(b);
                Ok(())
            }
            other => {
                let msg = match other {
                    Ok(Err(e)) => e.to_string(),
                    _ => "start timeout".into(),
                };
                b.bump_epoch();
                let stopped = b.driver().stop().await;
                b.unconfirmed.store(stopped.is_err(), Ordering::SeqCst);
                let msg = match stopped {
                    Ok(()) => msg,
                    Err(e) => format!("{msg}; cleanup stop failed: {e}"),
                };
                *b.last_error.lock().unwrap() = Some(msg.clone());
                self.metrics.events().backend_failed(&b.name, &msg);
                b.set_state(BackendState::Failed);
                Err(SchedError::StartFailed(b.name.clone(), msg))
            }
        }
    }

    /// A requirement the model declares but that cannot be measured is a failure, never an approval: an unreadable GPU
    /// monitor, a configured GPU that is not in the measurement, an unreadable RAM budget. A model that declares nothing
    /// on a resource is never blocked by its monitor. A `min_free_mib` id with no `[[hardware.gpus]]` entry has no device
    /// to look up (hosts without a GPU map, mock setups): it is skipped with a warning, as before.
    fn check_resources(&self, t: &Backend) -> TxnResult {
        let tcfg = t.cfg();
        if !tcfg.min_free_mib.is_empty() {
            let cfg = self.cfg.current();
            let mapped: Vec<(&String, &u64, &str)> = tcfg
                .min_free_mib
                .iter()
                .filter_map(|(gid, min)| match cfg.hardware.gpus.iter().find(|g| &g.id == gid) {
                    Some(g) => Some((gid, min, g.uuid.as_str())),
                    None => {
                        tracing::warn!(model = %t.name, gpu = %gid, "min_free_mib names a GPU with no [[hardware.gpus]] entry: not checked");
                        None
                    }
                })
                .collect();
            if !mapped.is_empty() {
                let gpus = self.hw.gpus().map_err(|e| SchedError::Insufficient(format!("GPU monitoring failed: {e}")))?;
                for (gid, min, uuid) in mapped {
                    let Some(g) = gpus.iter().find(|x| x.uuid == uuid) else {
                        return Err(SchedError::Insufficient(format!("{gid}: GPU {uuid} not found by the monitor")));
                    };
                    if g.free_mib < *min {
                        return Err(SchedError::Insufficient(format!("{gid}: free {} MiB < required {min} MiB", g.free_mib)));
                    }
                }
            }
        }
        // A Sleeping engine already holds its RSS (the live budget excludes it): waking it needs no host RAM again.
        if tcfg.host_ram_mib > 0 && t.state() != BackendState::Sleeping {
            let b = self.hw.mem_budget_mib().map_err(|e| SchedError::Insufficient(format!("host RAM monitoring failed: {e}")))?;
            let need = tcfg.host_ram_mib.checked_add(self.cfg.current().hardware.ram_safety_margin_mib);
            if need.is_none_or(|n| b < n) {
                return Err(SchedError::Insufficient(format!("host RAM budget {b} MiB < {} + margin", tcfg.host_ram_mib)));
            }
        }
        Ok(())
    }

    /// `{vram_reserve_mib}` = what running, non-evicted residents hold on the busiest GPU + safety margin.
    fn recompute_reserve(&self) {
        let mut per_gpu: HashMap<&str, u64> = HashMap::new();
        let all = self.all_backends();
        // A resident removed by a reload stops counting once it is down (until then it still holds its VRAM).
        let cfgs: Vec<_> = all
            .iter()
            .map(|b| {
                (
                    b.cfg(),
                    b.suppressed.load(Ordering::SeqCst)
                        || (b.removed() && matches!(b.state(), BackendState::Stopped | BackendState::Failed)),
                )
            })
            .collect();
        for (c, suppressed) in &cfgs {
            if c.tier == Tier::GpuResident && !suppressed {
                for (g, v) in &c.reserved_vram_mib {
                    *per_gpu.entry(g.as_str()).or_default() += v;
                }
            }
        }
        let max = per_gpu.values().copied().max().unwrap_or(0);
        self.reserve.store(max + self.cfg.current().hardware.safety_margin_mib, Ordering::Relaxed);
    }

    /// Operator action: drain, then stop one backend. Takes the pool lock; refuses remote backends.
    /// Aborts (backend stays Hot) if in-flight work does not finish within `drain_timeout_s`.
    pub async fn stop_model(self: &Arc<Self>, name: &str) -> Result<(), SchedError> {
        let b = self.backend(name).ok_or_else(|| SchedError::Unknown(name.into()))?;
        if b.cfg().tier == Tier::Remote {
            return Err(SchedError::Unknown(format!("{name} is remote and cannot be stopped")));
        }
        let _pool = self.lock_pool().await?;
        if matches!(b.state(), BackendState::Stopped) {
            return Ok(());
        }
        if !b.drain(Duration::from_secs(self.cfg.current().scheduler.drain_timeout_s)).await {
            if b.state() == BackendState::Draining {
                b.set_state(BackendState::Hot);
            }
            return Err(SchedError::DrainTimeout(name.into()));
        }
        self.stop_backend(&b).await
    }

    /// Operator action: make a backend Hot (same path as a request, interactive priority).
    pub async fn start_model(self: &Arc<Self>, name: &str) -> Result<u64, SchedError> {
        self.ensure_hot_inner(name, Priority::Interactive, false, true, None).await
    }

    /// Crash supervision (ARCHITECTURE §17.1): the exit event is delivered independently of `pool`.
    fn supervise(self: &Arc<Self>, b: Arc<Backend>) {
        let epoch = b.epoch.load(Ordering::SeqCst);
        let s = self.clone();
        tokio::spawn(async move {
            loop {
                let driver = b.driver();
                let wake = b.epoch_notify.notified();
                tokio::pin!(wake);
                wake.as_mut().enable();
                if b.epoch.load(Ordering::SeqCst) != epoch {
                    return;
                }
                tokio::select! {
                    reason = driver.exited() => {
                        // The handler is scheduler-owned (shutdown joins it) and works on what was observed here.
                        let (s2, b2) = (s.clone(), b.clone());
                        let h = tokio::spawn(async move { s2.on_crash(&b2, driver, epoch, reason).await });
                        s.track(h);
                        return;
                    }
                    _ = &mut wake => {}
                }
            }
        });
    }

    /// `driver` and `epoch` are what the supervisor observed. Admission closes at once; the cleanup `stop()` runs under the
    /// pool (so a replacement start cannot interleave with it) on that very driver, and the backend becomes restartable
    /// (`Failed`) only after it.
    async fn on_crash(self: &Arc<Self>, b: &Arc<Backend>, driver: Arc<dyn RuntimeDriver>, epoch: u64, reason: String) {
        let Some(epoch) = b.close_on_crash(epoch) else { return };
        tracing::error!(model = %b.name, "backend died: {reason}");
        self.metrics.crash(&b.name);
        self.metrics.events().crash(&b.name, &reason);
        *b.last_error.lock().unwrap() = Some(reason);
        let pool = loop {
            match self.lock_pool().await {
                Ok(g) => break g,
                Err(_) if self.shutting_down.load(Ordering::SeqCst) => return,
                Err(_) => tracing::error!(model = %b.name, "crash cleanup is waiting for the pool"),
            }
        };
        // Someone else (operator stop, shutdown, a restart) took over this backend while we waited: nothing left to do.
        if b.epoch.load(Ordering::SeqCst) != epoch {
            return;
        }
        match driver.stop().await {
            Ok(()) => {
                b.unconfirmed.store(false, Ordering::SeqCst);
                b.set_state(BackendState::Failed);
            }
            Err(e) => self.mark_stop_failed(b, &e.to_string()),
        }
        drop(pool);
        // Residents and CPU helpers come back by themselves; exclusive models restart on the next request.
        let hold = self.test_mode_on() && !self.cfg.current().scheduler.test_mode_restart_crashed;
        if hold {
            tracing::warn!(model = %b.name, "test mode: crashed backend is not restarted");
        } else if matches!(b.cfg().tier, Tier::GpuResident | Tier::AlwaysOnCpu) && !b.reload.removed() {
            for attempt in 0..5u32 {
                tokio::time::sleep(Duration::from_millis(self.cfg.current().scheduler.restart_backoff_ms << attempt.min(5))).await;
                if b.suppressed.load(Ordering::SeqCst) || b.state() != BackendState::Failed || self.shutting_down.load(Ordering::SeqCst) {
                    return;
                }
                // Restart is allowed here only if test mode is off or `test_mode_restart_crashed` is set: bypass the gate.
                match self.ensure_hot_inner(&b.name, Priority::Interactive, false, true, None).await {
                    Ok(_) => {
                        self.metrics.restart(&b.name);
                        return;
                    }
                    Err(e) => tracing::warn!(model = %b.name, attempt, "restart after crash failed: {e}"),
                }
            }
        }
    }

    /// A stop failed or could not be confirmed: do not record `Stopped`. The backend is `Failed` with the reason, and stays
    /// visible to victim selection (`unconfirmed`) so no conflicting launch is authorised while the engine may still run.
    fn mark_stop_failed(&self, b: &Backend, msg: &str) {
        let m = format!("stop failed: {msg}");
        tracing::error!(model = %b.name, "{m}");
        *b.last_error.lock().unwrap() = Some(m.clone());
        b.unconfirmed.store(true, Ordering::SeqCst);
        self.metrics.events().backend_failed(&b.name, &m);
        b.set_state(BackendState::Failed);
    }

    /// Stop `v`'s engine for good: `Stopped` only when the driver confirmed it, else `Failed` + unconfirmed and an error.
    pub(super) async fn stop_backend(&self, v: &Backend) -> TxnResult {
        v.bump_epoch();
        v.set_state(BackendState::Stopping);
        match v.driver().stop().await {
            Ok(()) => {
                v.unconfirmed.store(false, Ordering::SeqCst);
                v.set_state(BackendState::Stopped);
                Ok(())
            }
            Err(e) => {
                self.mark_stop_failed(v, &e.to_string());
                Err(SchedError::StopFailed(v.name.clone(), e.to_string()))
            }
        }
    }

    pub fn hot_exclusive(&self) -> Vec<String> {
        let mut v: Vec<String> = self
            .all_backends()
            .into_iter()
            .filter(|b| b.cfg().tier == Tier::GpuExclusive && b.state() == BackendState::Hot)
            .map(|b| b.name.clone())
            .collect();
        v.sort();
        v
    }

    /// Drain and stop everything. Residents and CPU helpers included.
    pub async fn shutdown(&self) {
        // Close the door first: from now on no transaction, crash restart or housekeeping pass may start a backend
        // (each re-checks the flag under the pool).
        self.shutting_down.store(true, Ordering::SeqCst);
        let _ = self.hk_stop.send(true);
        let to = Duration::from_secs(self.cfg.current().server.shutdown_drain_s);
        let deadline = Instant::now() + to;
        let hk: Vec<_> = std::mem::take(&mut *self.hk_handle.lock().unwrap());
        for mut h in hk {
            let left = deadline.saturating_duration_since(Instant::now());
            if tokio::time::timeout(left, &mut h).await.is_err() {
                tracing::error!("housekeeping did not stop within the shutdown deadline: aborting it");
                h.abort();
            }
        }
        while self.home_busy.load(Ordering::SeqCst) && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        // Join what the scheduler spawned (transactions, crash handlers); whatever is still running at the deadline is aborted.
        let tasks: Vec<_> = std::mem::take(&mut *self.tasks.lock().unwrap());
        for mut h in tasks {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() || tokio::time::timeout(left, &mut h).await.is_err() {
                h.abort();
            }
        }
        // One shared deadline for every drain, run side by side: N stuck backends must not cost N * shutdown_drain_s
        // (the container runtime's stop timeout would SIGKILL us before the stops below ran, leaving orphan GPU processes).
        let local: Vec<_> = self.all_backends().into_iter().filter(|b| b.cfg().tier != Tier::Remote).collect();
        futures_util::future::join_all(local.iter().map(|b| async move {
            let _ = b.drain(deadline.saturating_duration_since(Instant::now())).await;
        }))
        .await;
        // Final stop under the pool, so nothing can be mid-start while we tear down.
        // The wait is bounded by `SHUTDOWN_POOL_MARGIN`, not by `pool_wait()` (up to 600 s): the whole shutdown must fit
        // `shutdown_drain_s` + margin + the drivers' own stop grace, below the container runtime's stop timeout.
        let pool = tokio::time::timeout(SHUTDOWN_POOL_MARGIN, self.pool.lock()).await;
        if pool.is_err() {
            tracing::error!("shutdown: the pool is still held, stopping backends anyway");
        }
        // Stops are independent (each has its own TERM grace): run them side by side as well.
        let local: Vec<_> = self.all_backends().into_iter().filter(|b| b.cfg().tier != Tier::Remote).collect();
        futures_util::future::join_all(local.iter().map(|b| async move {
            if let Err(e) = self.stop_backend(b).await {
                tracing::error!(model = %b.name, "shutdown: {e}");
            }
        }))
        .await;
        drop(pool);
    }

    pub fn status(&self) -> serde_json::Value {
        let mut bs: Vec<BackendStatus> = self
            .all_backends()
            .iter()
            .map(|b| BackendStatus {
                name: b.name.clone(),
                tier: b.cfg().tier,
                state: b.state(),
                in_flight: b.in_flight(),
                suppressed: b.suppressed.load(Ordering::SeqCst),
                last_error: b.last_error.lock().unwrap().clone(),
                waiting_for: b.waiting_for.lock().unwrap().clone(),
                config_stale: b.config_stale(),
                removed: b.reload.removed(),
                stop_unconfirmed: b.unconfirmed.load(Ordering::SeqCst),
                unhealthy: b.unhealthy.load(Ordering::SeqCst),
            })
            .collect();
        bs.sort_by(|a, b| a.name.cmp(&b.name));
        serde_json::json!({
            "backends": bs,
            "gpus": self.hw.gpus().unwrap_or_default(),
            "mem_available_mib": self.hw.mem_available_mib().ok(),
            "mem_budget_mib": self.hw.mem_budget_mib().ok(),
            "vram_reserve_mib": self.reserve.load(Ordering::Relaxed),
            "safety_margin_mib": self.cfg.current().hardware.safety_margin_mib,
            "last_swap_ms": self.last_swap_ms.load(Ordering::Relaxed),
            "swap_count": self.swap_count.load(Ordering::Relaxed),
            "test_mode": self.test_mode_info(),
            "config": { "restart_required": self.cfg.meta.restart_required.lock().unwrap().clone() },
        })
    }
}

impl SchedError {
    /// Short stable label for `swap_failures_total{reason}`.
    pub fn reason(&self) -> &'static str {
        match self {
            SchedError::Unknown(_) => "unknown",
            SchedError::BackgroundBusy => "background_busy",
            SchedError::DrainTimeout(_) => "drain_timeout",
            SchedError::Insufficient(_) => "insufficient_resources",
            SchedError::StartFailed(..) => "start_failed",
            SchedError::ResidentEvicted(_) => "resident_evicted",
            SchedError::SlotsFull => "slots_full",
            SchedError::NotHot => "not_hot",
            SchedError::Unstable(_) => "unstable",
            SchedError::DependencyUnhealthy(..) => "dependency_unhealthy",
            SchedError::TestMode => "test_mode",
            SchedError::PoolBusy => "pool_busy",
            SchedError::StopFailed(..) => "stop_failed",
        }
    }
}

impl crate::resolver::PoolView for Scheduler {
    fn state(&self, m: &str) -> BackendState {
        self.backend(m).map(|b| b.state()).unwrap_or(BackendState::Stopped)
    }
    fn free_slot(&self, m: &str) -> bool {
        self.backend(m).map(|b| b.in_flight() < b.cfg().slots()).unwrap_or(false)
    }
    fn hot_exclusive(&self) -> Vec<String> {
        // A model removed by a reload keeps running until drained but takes no new traffic.
        Scheduler::hot_exclusive(self).into_iter().filter(|n| self.backend(n).is_some_and(|b| !b.reload.removed())).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drivers::mock::{EventLog, MockDriver};
    use crate::hardware::MockMonitor;

    const CFG: &str = r#"
[server]
listen="x"
admin_listen="y"
[hardware]
backend="mock"
[models.res]
tier="gpu_resident"
driver="process"
command="x"
port=1
upstream_model="r"
autostart = true
[models.a]
tier="gpu_exclusive"
driver="process"
command="x"
port=2
upstream_model="a"
depends_on = ["res"]
[models.b]
tier="gpu_exclusive"
driver="process"
command="x"
port=3
upstream_model="b"
[models.big]
tier="gpu_exclusive"
driver="process"
command="x"
port=4
upstream_model="big"
evict_all = true
allow_evict_resident = true
"#;

    async fn sched() -> (Arc<Scheduler>, EventLog) {
        let cfg = Arc::new(Config::parse(CFG).unwrap());
        let log: EventLog = Arc::new(Mutex::new(vec![]));
        let drivers = cfg
            .models
            .keys()
            .map(|n| (n.clone(), Arc::new(MockDriver::new(n, "http://127.0.0.1:1/v1", log.clone())) as Arc<dyn RuntimeDriver>))
            .collect();
        let s = Scheduler::new(cfg, Arc::new(MockMonitor::new(vec![], 1 << 20)), drivers, Arc::new(Default::default()));
        s.boot().await;
        (s, log)
    }

    #[tokio::test]
    async fn preview_mirrors_victim_selection_without_acting() {
        let (s, log) = sched().await;
        let before = log.lock().unwrap().len();
        let p = s.plan_preview("a").unwrap();
        assert!(p.needs_start && p.victims.is_empty() && p.dependencies_to_start.is_empty());
        s.start_model("a").await.unwrap();
        let after_start = log.lock().unwrap().len();
        assert!(after_start > before);

        let p = s.plan_preview("b").unwrap();
        assert_eq!(p.victims, vec!["a"]);
        let p = s.plan_preview("a").unwrap();
        assert!(!p.needs_start && p.victims.is_empty());
        let p = s.plan_preview("big").unwrap();
        assert_eq!(p.victims, vec!["a", "res"]);
        assert!(p.dependencies_to_start.is_empty());
        assert!(s.plan_preview("nope").is_none());
        // previews never touch the pool
        assert_eq!(log.lock().unwrap().len(), after_start);
        assert_eq!(s.bk("a").state(), BackendState::Hot);
    }

    #[tokio::test]
    async fn suppressed_dependency_is_skipped_and_never_waited_for() {
        let (s, log) = sched().await;
        let res = s.bk("res");
        res.driver().stop().await.unwrap();
        res.set_state(BackendState::Stopped);
        res.suppressed.store(true, Ordering::SeqCst);
        let t0 = Instant::now();
        s.ensure_hot("a", Priority::Interactive).await.unwrap();
        assert!(t0.elapsed() < Duration::from_secs(3), "{:?} {:?}", t0.elapsed(), log.lock().unwrap());
        assert_eq!(log.lock().unwrap().iter().filter(|e| *e == "start:res").count(), 1, "only the boot start");
        assert_eq!(res.state(), BackendState::Stopped);
    }
}
