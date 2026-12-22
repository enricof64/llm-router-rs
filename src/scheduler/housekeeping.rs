//! Built-in watchdog (ARCHITECTURE §12): idle-TTL parking of exclusive models and home-model auto-restore.
//!
//! One periodic task (`scheduler.housekeeping_ms`). Every pass it
//! 1. parks `gpu_exclusive` backends that are Hot, idle past `ttl_idle_s`, with nothing in flight and no transaction pending;
//! 2. if no exclusive model is Starting/Hot/Draining and no transaction is pending: restores evicted residents in
//!    `restore_order` (each waiting for real Ready), then starts `home_model` through the normal transaction path with
//!    background semantics, so interactive traffic always wins and the home restore never fights it.
//!
//! A failing home model backs off exponentially (`restart_backoff_ms * 2^n`, capped) instead of restarting in a loop.
use super::*;

/// Upper bound of the home-restore backoff.
const MAX_HOME_BACKOFF: Duration = Duration::from_secs(300);

impl Scheduler {
    /// Spawn the housekeeping tasks: a fast loop (sleep sync, hang probes, idle parking) and a restore loop (residents, home
    /// model). They are separate so one slow resident restore can never starve hang detection or TTL parking (review finding
    /// 11). `shutdown()` stops both and waits for them. Calling it twice adds a second pair that keeps running until shutdown,
    /// so call it once.
    pub fn start_housekeeping(self: &Arc<Self>) {
        let period = Duration::from_millis(self.cfg.current().scheduler.housekeeping_ms.max(1));
        let fast = self.spawn_hk_loop(period, true);
        let slow = self.spawn_hk_loop(period, false);
        self.hk_handle.lock().unwrap().extend([fast, slow]);
    }

    fn spawn_hk_loop(self: &Arc<Self>, period: Duration, fast: bool) -> tokio::task::JoinHandle<()> {
        let s = self.clone();
        let mut stop = self.hk_stop.subscribe();
        tokio::spawn(async move {
            let mut iv = tokio::time::interval(period);
            iv.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                tokio::select! {
                    _ = iv.tick() => if fast { s.fast_pass().await } else { s.restore_pass().await },
                    _ = async { let _ = stop.wait_for(|v| *v).await; } => break,
                }
            }
        })
    }

    /// One full housekeeping pass (both halves in sequence). Public so tests and operators can drive it deterministically.
    pub async fn housekeeping_pass(self: &Arc<Self>) {
        self.fast_pass().await;
        self.restore_pass().await;
    }

    /// Sleep sync, hang probes, idle parking: every step is time-bounded and never waits for the pool.
    async fn fast_pass(self: &Arc<Self>) {
        if self.shutting_down.load(Ordering::SeqCst) {
            return;
        }
        self.sync_sleeping().await;
        self.health_probe_tick().await;
        // Test mode holds the pool: no idle parking, no restore of residents or the home model (ARCHITECTURE §12).
        if self.test_mode_on() {
            return;
        }
        self.park_idle_models().await;
    }

    async fn restore_pass(self: &Arc<Self>) {
        if self.shutting_down.load(Ordering::SeqCst) || self.test_mode_on() {
            return;
        }
        self.restore_pool().await;
    }

    pub(super) fn pool_quiet(&self) -> bool {
        let busy = self.all_backends().iter().any(|b| {
            b.cfg().tier == Tier::GpuExclusive
                && (b.unconfirmed.load(Ordering::SeqCst)
                    || matches!(b.state(), BackendState::Starting | BackendState::Hot | BackendState::Draining | BackendState::Stopping))
        });
        !busy && self.txns.lock().unwrap().is_empty()
    }

    async fn park_idle_models(self: &Arc<Self>) {
        let cfg = self.cfg.current();
        let home = cfg.scheduler.home_model.as_deref();
        let mut all = self.all_backends();
        all.sort_by(|a, b| a.name.cmp(&b.name));
        for b in all {
            let n = &b.name;
            // Eligible: exclusive models, and on-demand helpers (non-exclusive, not `autostart`, not remote: a CPU fallback
            // engine, a container-driver model). Those are started by `ensure_hot` on first use and stopped here after the
            // idle TTL. "Never while in use" holds as for exclusive models: `ensure_hot` touches `last_activity` on entry,
            // every admitted request holds an in-flight slot, and `try_begin_park` re-checks both under the state lock.
            let cfg_b = b.cfg();
            let on_demand = !matches!(cfg_b.tier, Tier::GpuExclusive | Tier::Remote) && !cfg_b.autostart;
            // The home model is what the pool falls back to: parking it would only make the restore start it again.
            if !(cfg_b.tier == Tier::GpuExclusive || on_demand) || cfg_b.ttl_idle_s == 0 || Some(n.as_str()) == home {
                continue;
            }
            let ttl = Duration::from_secs(b.cfg().ttl_idle_s);
            if b.state() != BackendState::Hot || b.in_flight() != 0 || b.last_activity.lock().unwrap().elapsed() <= ttl {
                continue;
            }
            // Never wait for the pool: a running transaction means the model is (or is about to be) wanted.
            let Ok(_pool) = self.pool.try_lock() else { continue };
            if self.shutting_down.load(Ordering::SeqCst) {
                return;
            }
            if !self.txns.lock().unwrap().is_empty() || self.interactive_pending.load(Ordering::SeqCst) > 0 {
                continue;
            }
            if !b.try_begin_park(ttl) {
                continue;
            }
            tracing::info!(model = %b.name, idle_s = b.cfg().ttl_idle_s, "idle TTL reached, parking");
            if let Err(e) = self.park_victim(&b).await {
                tracing::warn!(model = %b.name, "idle park failed: {e}");
            }
        }
    }

    async fn restore_pool(self: &Arc<Self>) {
        if !self.pool_quiet() {
            return;
        }
        // 1. residents an evict_all model pushed out, in restore_order, each waiting for Ready.
        let backed_off = self.restore_backoff.lock().unwrap().1.is_some_and(|until| Instant::now() < until);
        if !backed_off && !self.evicted.lock().unwrap().is_empty() {
            let r = self.restore_residents_stepwise().await;
            self.recompute_reserve();
            let mut bo = self.restore_backoff.lock().unwrap();
            match r {
                Ok(()) => *bo = (0, None),
                Err(e) => {
                    // Failed residents stay tracked and are retried, but not on every pass.
                    bo.0 = bo.0.saturating_add(1);
                    let base = Duration::from_millis(self.cfg.current().scheduler.restart_backoff_ms.max(1));
                    let delay = base.saturating_mul(1u32 << bo.0.min(16)).min(MAX_HOME_BACKOFF);
                    bo.1 = Some(Instant::now() + delay);
                    tracing::warn!(failures = bo.0, retry_in_ms = delay.as_millis() as u64, "resident restore failed: {e}");
                }
            }
        }
        // 2. the home model, as a background transaction.
        let Some(home) = self.cfg.current().scheduler.home_model.clone() else { return };
        let Some(hb) = self.backend(&home) else { return };
        if hb.state() == BackendState::Hot || self.interactive_busy() || !self.pool_quiet() {
            return;
        }
        if let Some(until) = self.home_backoff.lock().unwrap().1 {
            if Instant::now() < until {
                return;
            }
        }
        if self.home_busy.compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst).is_err() {
            return;
        }
        let s = self.clone();
        tokio::spawn(async move {
            let r = s.ensure_hot_opts(&home, Priority::Background, true).await;
            s.note_home_result(&home, r);
            s.home_busy.store(false, Ordering::SeqCst);
        });
    }

    fn note_home_result(&self, home: &str, r: Result<u64, SchedError>) {
        let mut bo = self.home_backoff.lock().unwrap();
        match r {
            Ok(_) => *bo = (0, None),
            // Yielded to interactive traffic or to shutdown: not a failure of the model, retry on a later pass.
            Err(SchedError::BackgroundBusy) => {}
            Err(_) if self.shutting_down.load(Ordering::SeqCst) => {}
            Err(e) => {
                bo.0 = bo.0.saturating_add(1);
                let base = Duration::from_millis(self.cfg.current().scheduler.restart_backoff_ms.max(1));
                let delay = base.saturating_mul(1u32 << bo.0.min(16)).min(MAX_HOME_BACKOFF);
                bo.1 = Some(Instant::now() + delay);
                tracing::warn!(model = %home, failures = bo.0, retry_in_ms = delay.as_millis() as u64, "home restore failed: {e}");
            }
        }
    }
}
