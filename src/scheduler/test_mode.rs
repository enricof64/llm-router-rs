//! Test mode ("hold the pool", ARCHITECTURE §12): while on, the router never starts, swaps, loads, restores or unparks a
//! model on its own. Meant for benchmarking or debugging other engines on the same GPUs.
//!
//! The flag lives in memory on the scheduler (so it is gone after a restart) and always carries an expiry so it cannot be
//! forgotten. Expiry is lazy (every check compares against the deadline) and eager (a timer task logs the `expired` event).
//! Turning it off reloads nothing by itself: the watchdog restores the home model on its next housekeeping tick.
use super::*;
use tokio::time::Instant as TokioInstant;

/// Hard upper bound of a test-mode TTL (24 h).
pub const MAX_TTL_S: u64 = 86_400;

/// What `/admin/status` reports under `test_mode`.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct TestModeInfo {
    pub on: bool,
    pub since_ms: Option<u64>,
    pub expires_ms: Option<u64>,
    pub reason: Option<String>,
    pub actor: Option<String>,
}

pub(super) struct TestModeState {
    since_ms: u64,
    expires_ms: u64,
    expires_at: TokioInstant,
    reason: String,
    actor: String,
}

fn clean(s: &str, max: usize) -> String {
    s.chars().filter(|c| !c.is_control()).take(max).collect::<String>().trim().to_string()
}

impl Scheduler {
    /// Whether test mode is on right now (an elapsed TTL turns it off here and logs the `expired` event).
    pub fn test_mode_on(&self) -> bool {
        self.expire_test_mode();
        self.test_mode.lock().unwrap().is_some()
    }

    /// Snapshot for the status API and the UI.
    pub fn test_mode_info(&self) -> TestModeInfo {
        self.expire_test_mode();
        match &*self.test_mode.lock().unwrap() {
            Some(s) => TestModeInfo {
                on: true,
                since_ms: Some(s.since_ms),
                expires_ms: Some(s.expires_ms),
                reason: Some(s.reason.clone()),
                actor: Some(s.actor.clone()),
            },
            None => TestModeInfo { on: false, since_ms: None, expires_ms: None, reason: None, actor: None },
        }
    }

    /// Turn test mode on (or renew it). `ttl_s` defaults to `scheduler.test_mode_default_ttl_s` and is capped at
    /// [`MAX_TTL_S`]; zero is rejected.
    pub fn test_mode_enable(self: &Arc<Self>, ttl_s: Option<u64>, reason: &str, actor: &str) -> Result<TestModeInfo, String> {
        let ttl = ttl_s.unwrap_or(self.cfg.current().scheduler.test_mode_default_ttl_s);
        if ttl == 0 {
            return Err("ttl_s must be greater than 0".into());
        }
        let ttl = ttl.min(MAX_TTL_S);
        let now = crate::metrics::now_ms();
        let st = TestModeState {
            since_ms: now,
            expires_ms: now + ttl * 1000,
            expires_at: TokioInstant::now() + Duration::from_secs(ttl),
            reason: clean(reason, 200),
            actor: clean(actor, 64),
        };
        let at = st.expires_at;
        let detail = format!("on ttl_s={ttl} actor={} reason={}", st.actor, st.reason);
        *self.test_mode.lock().unwrap() = Some(st);
        self.metrics.events().note("test_mode", None, true, &detail);
        let weak = Arc::downgrade(self);
        tokio::spawn(async move {
            tokio::time::sleep_until(at).await;
            if let Some(s) = weak.upgrade() {
                s.expire_test_mode();
            }
        });
        Ok(self.test_mode_info())
    }

    /// Turn test mode off. Returns whether it was on.
    pub fn test_mode_disable(&self, actor: &str) -> bool {
        self.expire_test_mode();
        let was = self.test_mode.lock().unwrap().take().is_some();
        if was {
            self.metrics.events().note("test_mode", None, true, &format!("off actor={}", clean(actor, 64)));
        }
        was
    }

    /// Clear the flag if its deadline passed; the thread that clears it logs the event, so it is logged once.
    fn expire_test_mode(&self) {
        let mut g = self.test_mode.lock().unwrap();
        if g.as_ref().is_some_and(|s| TokioInstant::now() >= s.expires_at) {
            *g = None;
            drop(g);
            self.metrics.events().note("test_mode", None, true, "expired");
            tracing::info!("test mode expired, back to normal");
        }
    }
}
