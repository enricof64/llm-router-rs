//! Hang detection (ARCHITECTURE §12): an engine process can be alive and still stop answering. Every
//! `scheduler.health_probe_interval_s` (0 = off) housekeeping probes each Hot local backend with `driver.health()`; after
//! `scheduler.health_probe_failures` consecutive failures the backend is flagged `unhealthy` (status, event, metric).
//!
//! **Alert only:** nothing here ever restarts or stops a backend. A flag clears on the first good probe, or when the backend
//! leaves Hot (a restart starts fresh). Probes are time-bounded, run concurrently and never touch the pool lock; they skip
//! test mode, shutdown and every backend in a transition (anything but Hot). Only `Down` and a probe timeout count as a
//! failure: `Loading`, `Unloaded` or `Sleeping` mean the engine answers.
use super::*;
use crate::drivers::Health;

impl Scheduler {
    /// Housekeeping hook: runs a round when `health_probe_interval_s` has elapsed since the last one.
    pub(super) async fn health_probe_tick(self: &Arc<Self>) {
        let every = self.cfg.current().scheduler.health_probe_interval_s;
        if every == 0 {
            return;
        }
        {
            let mut last = self.last_probe.lock().unwrap();
            if last.is_some_and(|t| t.elapsed() < Duration::from_secs(every)) {
                return;
            }
            *last = Some(Instant::now());
        }
        self.health_probe_pass().await;
    }

    /// One probe round over every Hot local backend (public so tests and operators can drive it deterministically).
    pub async fn health_probe_pass(self: &Arc<Self>) {
        let threshold = self.cfg.current().scheduler.health_probe_failures.max(1);
        if self.shutting_down.load(Ordering::SeqCst) || self.test_mode_on() {
            return;
        }
        let mut probes = Vec::new();
        for b in self.all_backends() {
            if b.cfg().tier == Tier::Remote {
                continue;
            }
            if b.state() != BackendState::Hot {
                // A transition (or a stop) ends the previous generation's verdict.
                b.probe_fails.store(0, Ordering::SeqCst);
                b.unhealthy.store(false, Ordering::SeqCst);
                continue;
            }
            let epoch = b.epoch.load(Ordering::SeqCst);
            probes.push(async move {
                let h = Self::probe_once(&b, Duration::from_secs(b.cfg().health_timeout_s.max(1) + 1)).await;
                (b, epoch, h)
            });
        }
        for (b, epoch, h) in futures_util::future::join_all(probes).await {
            // Stale verdict: the backend changed generation or left Hot while the probe ran.
            if b.epoch.load(Ordering::SeqCst) != epoch || b.state() != BackendState::Hot || self.test_mode_on() {
                continue;
            }
            if matches!(h, Health::Down(_)) {
                let n = b.probe_fails.fetch_add(1, Ordering::SeqCst).saturating_add(1);
                if n >= threshold && !b.unhealthy.swap(true, Ordering::SeqCst) {
                    let why = format!("{n} consecutive failed health probes ({h:?})");
                    tracing::warn!(model = %b.name, "unhealthy: {why} (alert only, not restarting)");
                    self.metrics.events().note("unhealthy", Some(&b.name), false, &why);
                }
            } else {
                b.probe_fails.store(0, Ordering::SeqCst);
                if b.unhealthy.swap(false, Ordering::SeqCst) {
                    tracing::info!(model = %b.name, "healthy again");
                    self.metrics.events().note("unhealthy", Some(&b.name), true, "recovered");
                }
            }
        }
    }
}
