//! Dependency health gating (ARCHITECTURE §3, §12): before a target starts, every `depends_on` entry (local, container or
//! remote) must report Ready, so an engine that takes all free VRAM at launch never starts before the services that must
//! keep theirs (embedder, reranker, speech) hold their memory.
//!
//! The wait is a plain poll of `RuntimeDriver::health()` every 250 ms with a deadline (`dependency_ready_timeout_s`):
//! it takes no lock besides the pool the transaction already holds, a probe is bounded by its own HTTP timeout, and
//! dropping the future (or a shutdown) ends it. A `remote` dependency without `health_path` is Ready at once.
use super::*;
use crate::drivers::Health;

const POLL: Duration = Duration::from_millis(250);

/// Clears `waiting_for` however the wait ends (including the future being dropped).
struct Waiting<'a>(&'a Backend);
impl Drop for Waiting<'_> {
    fn drop(&mut self) {
        *self.0.waiting_for.lock().unwrap() = None;
    }
}

/// Parked engines (Sleeping/Unloaded) hold no VRAM and wake on demand, so they count as satisfied; only a probe that
/// says Loading or Down keeps the wait going.
fn satisfied(h: &Health) -> bool {
    matches!(h, Health::Ready | Health::Sleeping | Health::Unloaded)
}

impl Scheduler {
    async fn probe_once(dep: &Backend) -> Health {
        let cap = Duration::from_secs(dep.cfg().health_timeout_s.max(1) + 1);
        tokio::time::timeout(cap, dep.driver().health()).await.unwrap_or_else(|_| Health::Down("probe timeout".into()))
    }

    /// Wait until `dep` reports Ready, on behalf of `waiter` (the target of a transaction, or the backend itself when a
    /// restore step waits for what it just started). Timeout: `waiter`'s `dependency_ready_timeout_s`, else
    /// `scheduler.dependency_ready_timeout_s`.
    pub(super) async fn wait_healthy(&self, waiter: &Arc<Backend>, dep: &Arc<Backend>) -> TxnResult {
        if satisfied(&Self::probe_once(dep).await) {
            return Ok(());
        }
        let secs = waiter.cfg().dependency_ready_timeout_s.unwrap_or(self.cfg.current().scheduler.dependency_ready_timeout_s);
        let t0 = Instant::now();
        let deadline = t0 + Duration::from_secs(secs);
        *waiter.waiting_for.lock().unwrap() = Some(format!("waiting for {}", dep.name));
        let _clear = Waiting(waiter);
        let ev = self.metrics.events();
        loop {
            tokio::time::sleep(POLL).await;
            if self.shutting_down.load(Ordering::SeqCst) {
                return Err(SchedError::StartFailed(waiter.name.clone(), "router is shutting down".into()));
            }
            if satisfied(&Self::probe_once(dep).await) {
                ev.dependency_wait(&waiter.name, &dep.name, t0.elapsed().as_millis() as u64, true);
                return Ok(());
            }
            if Instant::now() >= deadline {
                ev.dependency_wait(&waiter.name, &dep.name, t0.elapsed().as_millis() as u64, false);
                return Err(SchedError::DependencyUnhealthy(dep.name.clone(), secs));
            }
        }
    }
}
