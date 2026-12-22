//! Park strategies beyond `stop` (ARCHITECTURE §2, §3 I6, §4): `unload`, `checkpoint`, engine-managed `sleep`.
//!
//! * Evicting a victim uses the model's `park` (default `scheduler.default_park`) only when `park_verified = true`.
//!   Otherwise, or when a precondition fails (driver capability, I6 RAM guard, busy past the timeout, error), it stops.
//! * A parked backend (Unloaded / Checkpointed / Sleeping) keeps its process, so the crash supervisor keeps watching it
//!   (a real crash while parked is still a crash) but no intentional park/unpark bumps the epoch: they never look like crashes.
//! * Parked backends hold no VRAM, so they are never victims of a VRAM swap; they do hold host RAM, which is what
//!   `make_ram_room` reclaims (oldest first) before a RAM-hungry model starts.
use super::*;
use crate::config::Park;
use crate::drivers::{DriverError, Health};

impl BackendState {
    /// Process alive, VRAM released, host RAM possibly retained.
    pub fn is_parked(self) -> bool {
        matches!(self, BackendState::Unloaded | BackendState::Checkpointed | BackendState::Sleeping)
    }
}

#[derive(Clone, Copy)]
enum Op {
    Unload,
    Load,
    Checkpoint,
    Restore,
    /// Engine-commanded sleep / wake (`driver.sleep()` / `driver.wake()`).
    Sleep,
    Wake,
}

fn strategy_of(s: BackendState) -> &'static str {
    match s {
        BackendState::Unloaded => "unload",
        BackendState::Checkpointed => "checkpoint",
        _ => "sleep",
    }
}

impl Backend {
    async fn driver_op(&self, op: Op) -> Result<(), DriverError> {
        match op {
            Op::Unload => self.driver().unload().await,
            Op::Load => self.driver().load().await,
            Op::Checkpoint => self.driver().checkpoint().await,
            Op::Restore => self.driver().restore().await,
            Op::Sleep => self.driver().sleep().await,
            Op::Wake => self.driver().wake().await,
        }
    }

    fn mark_parked(&self, s: BackendState) {
        *self.parked_at.lock().unwrap() = Some(Instant::now());
        self.set_state(s);
    }
}

impl Scheduler {
    /// Which strategy an eviction of `v` will actually try (never fails: `Stop` is the floor).
    fn park_plan(&self, v: &Backend) -> Park {
        let requested = v.cfg().park.unwrap_or(self.cfg.current().scheduler.default_park);
        if requested == Park::Stop || v.cfg().tier != Tier::GpuExclusive {
            return Park::Stop;
        }
        let why = if !v.cfg().park_verified {
            Some("park_verified = false (no measured spike)")
        } else {
            let caps = v.driver().capabilities();
            let supported = match requested {
                Park::Unload => caps.unload,
                Park::Checkpoint => caps.checkpoint,
                Park::Sleep => caps.sleep,
                Park::Stop => true,
            };
            if !supported {
                Some("driver does not support it")
            } else if !self.ram_guard_ok(v) {
                Some("RAM guard: not enough host RAM to retain it (I6)")
            } else {
                None
            }
        };
        match why {
            None => requested,
            Some(why) => {
                // A configured strategy that cannot be used deserves a warning; the global default only a note.
                if v.cfg().park.is_some() {
                    tracing::warn!(model = %v.name, park = ?requested, "park falls back to stop: {why}");
                    self.metrics.events().park_fallback(&v.name, why);
                } else {
                    tracing::debug!(model = %v.name, park = ?requested, "default park falls back to stop: {why}");
                }
                Park::Stop
            }
        }
    }

    /// I6: parking requires `budget >= retained_size_estimate + ram_safety_margin`, where the estimate is the model's
    /// `park_extra_ram_mib` when set (the growth of its footprint while parked: the awake footprint is already out of
    /// the live budget) and its whole `host_ram_mib` otherwise.
    fn ram_guard_ok(&self, v: &Backend) -> bool {
        let c = v.cfg();
        let need = c.park_extra_ram_mib.unwrap_or(c.host_ram_mib).saturating_add(self.cfg.current().hardware.ram_safety_margin_mib);
        self.hw.mem_budget_mib().map(|b| b >= need).unwrap_or(false)
    }

    /// Run a park op, retrying while the engine answers "busy" (a request is still running), bounded by `park_timeout_s`.
    async fn timed_op(&self, v: &Backend, op: Op) -> Result<(), String> {
        let deadline = Instant::now() + Duration::from_secs(v.cfg().park_timeout_s.max(1));
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            match tokio::time::timeout(left, v.driver_op(op)).await {
                Ok(Ok(())) => return Ok(()),
                Ok(Err(DriverError::Busy(m))) if Instant::now() < deadline => {
                    tracing::debug!(model = %v.name, "park op busy, retrying: {m}");
                    tokio::time::sleep(Duration::from_millis(50).min(deadline.saturating_duration_since(Instant::now()))).await;
                }
                Ok(Err(e)) => return Err(e.to_string()),
                Err(_) => return Err("timeout".into()),
            }
        }
    }

    /// Take `v` (already Draining, nothing in flight: I2) off the GPU by its park strategy, falling back to `stop`.
    pub(super) async fn park_victim(&self, v: &Arc<Backend>) -> TxnResult {
        let parked = match self.park_plan(v) {
            Park::Stop => None,
            Park::Unload => self.try_park(v, Op::Unload, BackendState::Unloaded).await,
            Park::Checkpoint => self.try_park(v, Op::Checkpoint, BackendState::Checkpointed).await,
            // The driver can command the sleep itself (`driver = "engine_sleep"`).
            Park::Sleep if v.driver().capabilities().sleep_cmd => self.try_park(v, Op::Sleep, BackendState::Sleeping).await,
            Park::Sleep => {
                // The engine sleeps by itself; the router can only observe it.
                if v.driver().health().await == Health::Sleeping {
                    Some(BackendState::Sleeping)
                } else {
                    tracing::warn!(model = %v.name, "park = sleep but the engine is not asleep, stopping instead");
                    self.metrics.events().park_fallback(&v.name, "park = sleep but the engine is not asleep");
                    None
                }
            }
        };
        match parked {
            Some(s) => {
                v.mark_parked(s);
                Ok(())
            }
            None => self.stop_backend(v).await,
        }
    }

    async fn try_park(&self, v: &Backend, op: Op, to: BackendState) -> Option<BackendState> {
        let t0 = Instant::now();
        match self.timed_op(v, op).await {
            Ok(()) => {
                let strategy = strategy_of(to);
                self.metrics.park_done(&v.name, strategy, t0.elapsed().as_secs_f64());
                Some(to)
            }
            Err(e) => {
                tracing::warn!(model = %v.name, "park to {to:?} failed, stopping instead: {e}");
                self.metrics.events().park_fallback(&v.name, &format!("park to {to:?} failed: {e}"));
                None
            }
        }
    }

    /// Bring a non-Hot target to Hot: wake a parked one without restarting its process, start a stopped one.
    pub(super) async fn activate_backend(self: &Arc<Self>, b: &Arc<Backend>) -> TxnResult {
        // A parked process still runs with the launch config it started with. If a reload staged a new one, never wake
        // or restore it: stop it and cold-start with the new config (`start_backend` applies the pending config).
        if b.state().is_parked() && b.reload.stale() && !b.reload.held() {
            tracing::info!(model = %b.name, "parked backend has a staged config: cold start instead of restore");
            self.stop_backend(b).await?;
            return self.start_backend(b).await;
        }
        let (op, back) = match b.state() {
            // The engine wakes itself on the request that is about to be admitted.
            // An engine that must be commanded awake (`sleep_cmd`) answers 503 until it is woken.
            BackendState::Sleeping if b.driver().capabilities().sleep_cmd => (Op::Wake, BackendState::Sleeping),
            BackendState::Sleeping => {
                b.set_state(BackendState::Hot);
                return Ok(());
            }
            BackendState::Unloaded => (Op::Load, BackendState::Unloaded),
            BackendState::Checkpointed => (Op::Restore, BackendState::Checkpointed),
            _ => return self.start_backend(b).await,
        };
        b.set_state(BackendState::Starting);
        let to = Duration::from_secs(b.cfg().ready_timeout_s.max(1) + 5);
        let t0 = Instant::now();
        let r = tokio::time::timeout(to, b.driver_op(op)).await;
        match r {
            Ok(Ok(())) => {
                self.metrics.wake_done(&b.name, strategy_of(back), t0.elapsed().as_secs_f64());
                *b.last_error.lock().unwrap() = None;
                b.set_state(BackendState::Hot);
                self.fire_warmup(b);
                Ok(())
            }
            // Not enough VRAM right now: the engine is untouched and stays parked.
            Ok(Err(DriverError::Insufficient(e))) => {
                b.set_state(back);
                Err(SchedError::Insufficient(format!("{}: {e}", b.name)))
            }
            // Anything else: the parked state cannot be trusted, cold-start it.
            other => {
                let e = other.map_or_else(|_| "timeout".to_string(), |r| r.map_or_else(|e| e.to_string(), |_| String::new()));
                tracing::warn!(model = %b.name, "unpark failed ({e}), restarting the process");
                self.metrics.events().park_fallback(&b.name, &format!("wake from {back:?} failed ({e}): restarting the process"));
                b.bump_epoch();
                if let Err(e) = b.driver().stop().await {
                    // The old process could not be confirmed gone: never start a second one over it.
                    self.mark_stop_failed(b, &e.to_string());
                    return Err(SchedError::StopFailed(b.name.clone(), e.to_string()));
                }
                self.start_backend(b).await
            }
        }
    }

    /// I6 on the start side: a model that does not fit the host RAM budget first stops retained (parked) backends,
    /// oldest first, until it does. Whatever still does not fit is reported by `check_resources`. Whether it fits is the
    /// only criterion: the budget is live (`MemAvailable`), so a parked model's retained RSS is already out of it, and
    /// `hardware.ram_evict_threshold_mib` (a target-size gate that left a 14 GiB start unable to reclaim a 33 GiB sleeper)
    /// no longer decides anything. A parked target is being woken, not started: it needs no extra host RAM (see `check_resources`).
    pub(super) async fn make_ram_room(&self, target: &Arc<Backend>) {
        let need = target.cfg().host_ram_mib;
        if need == 0 || target.state().is_parked() {
            return;
        }
        let fits = || {
            self.hw.mem_budget_mib().map(|b| b >= need.saturating_add(self.cfg.current().hardware.ram_safety_margin_mib)).unwrap_or(true)
        };
        while !fits() {
            let oldest = self
                .all_backends()
                .into_iter()
                .filter(|b| b.name != target.name && b.state().is_parked())
                .min_by_key(|b| b.parked_at.lock().unwrap().unwrap_or_else(Instant::now));
            let Some(old) = oldest else { return };
            tracing::info!(model = %old.name, "stopping retained backend to make host RAM room for {}", target.name);
            if let Err(e) = self.stop_backend(&old).await {
                tracing::warn!(model = %old.name, "could not free host RAM: {e}");
            }
            let deadline = Instant::now() + Duration::from_secs(self.cfg.current().scheduler.vram_wait_s);
            while !fits() && Instant::now() < deadline {
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        }
    }

    /// Housekeeping: reflect engine-managed sleep. An idle Hot backend whose health reports Sleeping becomes `Sleeping`
    /// (its host RAM stays accounted by I6); a Sleeping one that is awake again (hit directly) becomes Hot.
    ///
    /// Probes are bounded like every other probe (`probe_once`). The verdict is only a hint taken without locks: it is
    /// committed under the pool (ARCHITECTURE §3: only the pool holder changes the state of an exclusive backend), waiting
    /// at most a moment for it (a running transaction means the state is about to change anyway: the pass is skipped), and only if the backend is still in
    /// the same generation. A Sleeping engine that woke up on its own really holds VRAM again, so it is recorded as Hot even
    /// when another exclusive model is Hot (the next swap then drains it) and the discrepancy is logged.
    pub(super) async fn sync_sleeping(&self) {
        for b in self.all_backends().into_iter() {
            if b.cfg().sleeping_json.is_none() || b.cfg().tier == Tier::Remote {
                continue;
            }
            let from = b.state();
            if !(from == BackendState::Sleeping || (from == BackendState::Hot && b.in_flight() == 0)) {
                continue;
            }
            let epoch = b.epoch.load(Ordering::SeqCst);
            let h = Self::probe_once(&b, Duration::from_secs(b.cfg().health_timeout_s.max(1) + 1)).await;
            let to = match (from, h) {
                (BackendState::Hot, Health::Sleeping) => BackendState::Sleeping,
                (BackendState::Sleeping, Health::Ready) => BackendState::Hot,
                _ => continue,
            };
            // A transaction that just finished keeps the pool for a short claim grace: give it a moment, never wait longer.
            let Ok(_pool) = tokio::time::timeout(Duration::from_millis(250), self.pool.lock()).await else { continue };
            if b.epoch.load(Ordering::SeqCst) != epoch || self.shutting_down.load(Ordering::SeqCst) {
                continue;
            }
            if to == BackendState::Hot && b.cfg().tier == Tier::GpuExclusive {
                let other = self
                    .all_backends()
                    .into_iter()
                    .find(|o| o.name != b.name && o.cfg().tier == Tier::GpuExclusive && o.state() == BackendState::Hot);
                if let Some(o) = other {
                    tracing::warn!(model = %b.name, other = %o.name, "sleeping engine woke up on its own while another exclusive model is Hot");
                }
            }
            let mut st = b.state.lock().unwrap();
            if *st == from && (to == BackendState::Hot || b.in_flight.load(Ordering::SeqCst) == 0) {
                *st = to;
                if to == BackendState::Sleeping {
                    *b.parked_at.lock().unwrap() = Some(Instant::now());
                }
            }
        }
    }
}
