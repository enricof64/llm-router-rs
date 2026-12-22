//! Operations event ring (ARCHITECTURE §18 "Operations"): swap history with phase timings, crashes/restarts, config
//! applies/rollbacks, park fallbacks, backend start failures and maintenance toggles.
//!
//! Content-free by construction: an event carries model names, timings and short machine-written reasons, never request
//! or response content. The ring is bounded and lives in memory per router instance (it hangs off `Metrics`).
use crate::metrics::now_ms;
use serde::Serialize;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Events kept in memory; the oldest one is dropped when the ring is full.
pub const RING_CAP: usize = 1000;
/// Longest `detail` text stored on an event.
const MAX_DETAIL: usize = 300;

#[derive(Debug, Clone, Serialize)]
pub struct Event {
    pub seq: u64,
    pub time_ms: u64,
    /// `swap`, `swap_failed`, `crash`, `restart`, `park_fallback`, `park`, `wake`, `backend_failed`, `config_apply`, `config_reload`,
    /// `config_rollback`, `config_edit`, `dependency_wait`, `maintenance`, `test_mode` (on/off/expired), `unhealthy` (hang detection).
    pub kind: &'static str,
    pub model: Option<String>,
    pub ok: Option<bool>,
    /// Models that left the GPU for this swap (`+`-joined, `none` when nothing had to leave).
    pub from: Option<String>,
    pub total_ms: Option<u64>,
    /// Swap phase timings in milliseconds (`drain`, `park`, `start`).
    pub phases_ms: Option<BTreeMap<String, u64>>,
    pub detail: Option<String>,
    /// `dependency_wait`: the dependency the transaction of `model` waited for.
    pub dependency: Option<String>,
}

#[derive(Default)]
struct Pending {
    last: Option<Instant>,
    phases: BTreeMap<String, u64>,
}

pub struct Hub {
    ring: Mutex<VecDeque<Event>>,
    seq: AtomicU64,
    maintenance: AtomicBool,
    pending: Mutex<HashMap<String, Pending>>,
}

impl Default for Hub {
    fn default() -> Self {
        Self::new()
    }
}

fn clip(s: &str) -> String {
    s.chars().filter(|c| !c.is_control()).take(MAX_DETAIL).collect()
}

impl Hub {
    pub fn new() -> Self {
        Self {
            ring: Mutex::new(VecDeque::new()),
            seq: AtomicU64::new(0),
            maintenance: AtomicBool::new(false),
            pending: Mutex::new(HashMap::new()),
        }
    }

    fn push(&self, mut e: Event) {
        e.seq = self.seq.fetch_add(1, Ordering::Relaxed) + 1;
        let mut r = self.ring.lock().unwrap();
        if r.len() >= RING_CAP {
            r.pop_front();
        }
        r.push_back(e);
    }

    fn base(kind: &'static str, model: Option<&str>) -> Event {
        Event {
            seq: 0,
            time_ms: now_ms(),
            kind,
            model: model.map(str::to_string),
            ok: None,
            from: None,
            total_ms: None,
            phases_ms: None,
            detail: None,
            dependency: None,
        }
    }

    /// Newest first, optionally only events of `kind`.
    pub fn list(&self, limit: usize, kind: Option<&str>) -> Vec<Event> {
        let r = self.ring.lock().unwrap();
        r.iter().rev().filter(|e| kind.is_none_or(|k| e.kind == k)).take(limit).cloned().collect()
    }

    /// Generic event (config applies, maintenance toggles, ...).
    pub fn note(&self, kind: &'static str, model: Option<&str>, ok: bool, detail: &str) {
        let mut e = Self::base(kind, model);
        e.ok = Some(ok);
        e.detail = Some(clip(detail));
        self.push(e);
    }

    // ---- swap phases -----------------------------------------------------------------------------------------------

    /// A transaction for `model` starts now: phase marks are measured from here.
    pub fn txn_begin(&self, model: &str) {
        self.pending.lock().unwrap().insert(model.to_string(), Pending { last: Some(Instant::now()), phases: BTreeMap::new() });
    }

    /// Close phase `label` (time since the previous mark).
    pub fn phase(&self, model: &str, label: &str) {
        let mut p = self.pending.lock().unwrap();
        if let Some(e) = p.get_mut(model) {
            let now = Instant::now();
            let ms = e.last.map(|l| now.duration_since(l).as_millis() as u64).unwrap_or(0);
            *e.phases.entry(label.to_string()).or_insert(0) += ms;
            e.last = Some(now);
        }
    }

    fn take_phases(&self, model: &str) -> Option<BTreeMap<String, u64>> {
        self.pending.lock().unwrap().remove(model).map(|p| p.phases)
    }

    pub fn swap_done(&self, from: &str, to: &str, secs: f64) {
        let mut e = Self::base("swap", Some(to));
        e.ok = Some(true);
        e.from = Some(from.to_string());
        e.total_ms = Some(Duration::from_secs_f64(secs.max(0.0)).as_millis() as u64);
        e.phases_ms = self.take_phases(to);
        self.push(e);
    }

    pub fn swap_failed(&self, model: &str, reason: &str) {
        let mut e = Self::base("swap_failed", Some(model));
        e.ok = Some(false);
        e.detail = Some(clip(reason));
        e.phases_ms = self.take_phases(model);
        self.push(e);
    }

    // ---- backend lifecycle -----------------------------------------------------------------------------------------

    pub fn crash(&self, model: &str, reason: &str) {
        let mut e = Self::base("crash", Some(model));
        e.ok = Some(false);
        e.detail = Some(clip(reason));
        self.push(e);
    }

    pub fn restart(&self, model: &str) {
        let mut e = Self::base("restart", Some(model));
        e.ok = Some(true);
        self.push(e);
    }

    pub fn park_fallback(&self, model: &str, why: &str) {
        let mut e = Self::base("park_fallback", Some(model));
        e.ok = Some(false);
        e.detail = Some(clip(why));
        self.push(e);
    }

    /// `model` was parked by `strategy` (`unload`, `checkpoint`, `sleep`) in `secs`.
    pub fn park_done(&self, model: &str, strategy: &str, secs: f64) {
        let mut e = Self::base("park", Some(model));
        e.ok = Some(true);
        e.total_ms = Some(Duration::from_secs_f64(secs.max(0.0)).as_millis() as u64);
        e.detail = Some(strategy.to_string());
        self.push(e);
    }

    /// `model` came back from `strategy` in `secs`.
    pub fn wake_done(&self, model: &str, strategy: &str, secs: f64) {
        let mut e = Self::base("wake", Some(model));
        e.ok = Some(true);
        e.total_ms = Some(Duration::from_secs_f64(secs.max(0.0)).as_millis() as u64);
        e.detail = Some(strategy.to_string());
        self.push(e);
    }

    pub fn backend_failed(&self, model: &str, why: &str) {
        let mut e = Self::base("backend_failed", Some(model));
        e.ok = Some(false);
        e.detail = Some(clip(why));
        self.push(e);
    }

    /// A start transaction (or a restore step) of `model` waited `waited_ms` for `dependency` to report Ready.
    /// Only recorded when a wait really happened (the first probe was not Ready) or timed out.
    pub fn dependency_wait(&self, model: &str, dependency: &str, waited_ms: u64, ok: bool) {
        let mut e = Self::base("dependency_wait", Some(model));
        e.ok = Some(ok);
        e.total_ms = Some(waited_ms);
        e.dependency = Some(dependency.to_string());
        e.detail = Some(clip(&format!("dependency {dependency} {} after {waited_ms} ms", if ok { "ready" } else { "not healthy" })));
        self.push(e);
    }

    // ---- maintenance mode ------------------------------------------------------------------------------------------

    /// While on, the gateway answers new `background` requests with 503 (`maintenance`). Interactive traffic is unaffected.
    pub fn maintenance(&self) -> bool {
        self.maintenance.load(Ordering::SeqCst)
    }

    pub fn set_maintenance(&self, on: bool) {
        self.maintenance.store(on, Ordering::SeqCst);
        self.note("maintenance", None, true, if on { "on" } else { "off" });
    }
}

// ---- API key last-seen (in memory, never persisted) ------------------------------------------------------------------

static LAST_SEEN: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

/// Record that the key called `name` authenticated just now.
pub fn key_seen(name: &str) {
    LAST_SEEN.lock().unwrap().get_or_insert_with(HashMap::new).insert(name.to_string(), now_ms());
}

/// Last authenticated use (Unix ms) of the key called `name`, if seen since the process started.
pub fn key_last_seen(name: &str) -> Option<u64> {
    LAST_SEEN.lock().unwrap().as_ref().and_then(|m| m.get(name).copied())
}

/// Forget a key (it was deleted), so a later key with the same name does not inherit the old timestamp.
pub fn key_forget(name: &str) {
    if let Some(m) = LAST_SEEN.lock().unwrap().as_mut() {
        m.remove(name);
    }
}
