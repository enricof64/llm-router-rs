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

/// Does `dep` have to hold GPU memory while its dependent starts? Those must be truly Ready: a Sleeping/Unloaded engine
/// holds none, and waking it later can run out of VRAM the target already took. CPU and remote dependencies hold no GPU
/// memory, so a parked one counts as satisfied (it wakes on demand); only a probe that says Loading or Down keeps the wait going.
fn holds_gpu(dep: &Backend) -> bool {
    matches!(dep.cfg().tier, Tier::GpuResident | Tier::GpuExclusive)
}

pub(super) fn satisfied(h: &Health, dep: &Backend) -> bool {
    match h {
        Health::Ready => true,
        Health::Sleeping | Health::Unloaded => !holds_gpu(dep),
        _ => false,
    }
}

impl Scheduler {
    /// One health probe of `dep`, bounded by its own probe cap and by `left` (the time the caller still has).
    pub(super) async fn probe_once(dep: &Backend, left: Duration) -> Health {
        let cap = Duration::from_secs(dep.cfg().health_timeout_s.max(1) + 1).min(left);
        tokio::time::timeout(cap, dep.driver().health()).await.unwrap_or_else(|_| Health::Down("probe timeout".into()))
    }

    /// Verdict of one probe. A Sleeping GPU dependency of an observe-only engine (`sleeping_json`, no `sleep_cmd`) cannot be commanded awake: it is woken once with its `warmup` request
    /// when it has one, otherwise the wait fails right away with that reason instead of timing out silently.
    async fn dep_settled(
        &self,
        waiter: &Backend,
        dep: &Arc<Backend>,
        h: &Health,
        woke: &mut bool,
        left: Duration,
    ) -> Result<bool, SchedError> {
        if satisfied(h, dep) {
            return Ok(true);
        }
        if matches!(h, Health::Sleeping) && holds_gpu(dep) {
            if dep.cfg().warmup.is_none() {
                return Err(SchedError::StartFailed(
                    waiter.name.clone(),
                    format!(
                        "dependency {} is sleeping and cannot be woken (no warmup configured): it must hold its GPU memory first",
                        dep.name
                    ),
                ));
            }
            if !*woke {
                *woke = true;
                let _ = tokio::time::timeout(left, super::warmup::run_warmup(dep)).await;
            }
        }
        Ok(false)
    }

    /// Wait until `dep` reports Ready, on behalf of `waiter` (the target of a transaction, or the backend itself when a
    /// restore step waits for what it just started). Timeout: `waiter`'s `dependency_ready_timeout_s`, else
    /// `scheduler.dependency_ready_timeout_s`. The deadline starts before the first probe and bounds every probe.
    pub(super) async fn wait_healthy(&self, waiter: &Arc<Backend>, dep: &Arc<Backend>) -> TxnResult {
        let secs = waiter.cfg().dependency_ready_timeout_s.unwrap_or(self.cfg.current().scheduler.dependency_ready_timeout_s);
        let t0 = Instant::now();
        let deadline = t0 + Duration::from_secs(secs);
        let left = || deadline.saturating_duration_since(Instant::now());
        let ev = self.metrics.events();
        let mut woke = false;
        let h = Self::probe_once(dep, left()).await;
        if self.dep_settled(waiter, dep, &h, &mut woke, left()).await? && Instant::now() <= deadline {
            return Ok(());
        }
        if Instant::now() >= deadline {
            ev.dependency_wait(&waiter.name, &dep.name, t0.elapsed().as_millis() as u64, false);
            return Err(SchedError::DependencyUnhealthy(dep.name.clone(), secs));
        }
        *waiter.waiting_for.lock().unwrap() = Some(format!("waiting for {}", dep.name));
        let _clear = Waiting(waiter);
        loop {
            tokio::time::sleep(POLL.min(left())).await;
            if self.shutting_down.load(Ordering::SeqCst) {
                return Err(SchedError::StartFailed(waiter.name.clone(), "router is shutting down".into()));
            }
            let h = Self::probe_once(dep, left()).await;
            if self.dep_settled(waiter, dep, &h, &mut woke, left()).await? && Instant::now() <= deadline {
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
