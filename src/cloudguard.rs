//! Cloud spend guard for static `remote` models (ARCHITECTURE §20): an opt-in daily request cap (rolling 24 h) and a
//! "never for background work" switch. Applied in the gateway's `prepare`, i.e. to the primary and to every fallback
//! candidate of every request path. Counters live in memory only: they reset when the router restarts, so the cap is a
//! guard against runaway spillover traffic, not a billing-grade quota. API models (`apimodels`) have their own budgets.
use crate::config::{Config, Model, Priority};
use std::collections::{HashMap, VecDeque};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

const WINDOW: Duration = Duration::from_secs(24 * 3600);

#[derive(Default)]
struct State {
    times: VecDeque<Instant>,
    refused_cap: u64,
    refused_background: u64,
}

fn reg() -> &'static Mutex<HashMap<String, State>> {
    static R: OnceLock<Mutex<HashMap<String, State>>> = OnceLock::new();
    R.get_or_init(Default::default)
}

fn lock() -> std::sync::MutexGuard<'static, HashMap<String, State>> {
    reg().lock().unwrap_or_else(|e| e.into_inner())
}

fn prune(s: &mut State, now: Instant) {
    while s.times.front().is_some_and(|t| now.duration_since(*t) >= WINDOW) {
        s.times.pop_front();
    }
}

pub fn guarded(m: &Model) -> bool {
    m.daily_request_cap.is_some() || m.block_background
}

#[derive(Debug, PartialEq, Eq)]
pub enum Refusal {
    DailyCap { cap: u64, retry_after_s: u64 },
    Background,
}

impl Refusal {
    pub fn code(&self) -> &'static str {
        match self {
            Refusal::DailyCap { .. } => "daily_cap_exceeded",
            Refusal::Background => "background_blocked",
        }
    }
}

/// Decide whether `name` may take a request now and, if so, count it (reserve). Unguarded models always pass untouched.
pub fn admit(name: &str, m: &Model, prio: Priority) -> Result<(), Refusal> {
    admit_at(name, m, prio, Instant::now())
}

fn admit_at(name: &str, m: &Model, prio: Priority, now: Instant) -> Result<(), Refusal> {
    if !guarded(m) {
        return Ok(());
    }
    let mut g = lock();
    let s = g.entry(name.to_string()).or_default();
    if m.block_background && prio == Priority::Background {
        s.refused_background += 1;
        return Err(Refusal::Background);
    }
    if let Some(cap) = m.daily_request_cap {
        prune(s, now);
        if s.times.len() as u64 >= cap {
            s.refused_cap += 1;
            let retry = s.times.front().map_or(1, |t| WINDOW.saturating_sub(now.duration_since(*t)).as_secs().max(1));
            return Err(Refusal::DailyCap { cap, retry_after_s: retry });
        }
    }
    s.times.push_back(now);
    Ok(())
}

/// Give back the slot reserved by `admit` when the request never reached the model (it could not be made ready).
pub fn unreserve(name: &str) {
    if let Some(s) = lock().get_mut(name) {
        s.times.pop_back();
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct Snapshot {
    pub daily_request_cap: Option<u64>,
    pub block_background: bool,
    pub requests_24h: u64,
    pub refused_cap_total: u64,
    pub refused_background_total: u64,
}

pub fn snapshot(name: &str, m: &Model) -> Option<Snapshot> {
    if !guarded(m) {
        return None;
    }
    let mut g = lock();
    let s = g.entry(name.to_string()).or_default();
    prune(s, Instant::now());
    Some(Snapshot {
        daily_request_cap: m.daily_request_cap,
        block_background: m.block_background,
        requests_24h: s.times.len() as u64,
        refused_cap_total: s.refused_cap,
        refused_background_total: s.refused_background,
    })
}

/// Prometheus text for every guarded model of `cfg` (appended to `/metrics`).
pub fn render(cfg: &Config) -> String {
    let rows: Vec<(&String, Snapshot)> = cfg.models.iter().filter_map(|(n, m)| snapshot(n, m).map(|s| (n, s))).collect();
    if rows.is_empty() {
        return String::new();
    }
    let mut o = String::new();
    o.push_str("# HELP vram_router_cloud_guard_requests_24h Requests admitted to a guarded remote model in the last 24 h (in memory, reset on restart).\n# TYPE vram_router_cloud_guard_requests_24h gauge\n");
    for (n, s) in &rows {
        o.push_str(&format!("vram_router_cloud_guard_requests_24h{{model=\"{n}\"}} {}\n", s.requests_24h));
    }
    o.push_str("# HELP vram_router_cloud_guard_daily_cap Configured daily request cap (absent when none).\n# TYPE vram_router_cloud_guard_daily_cap gauge\n");
    for (n, s) in &rows {
        if let Some(c) = s.daily_request_cap {
            o.push_str(&format!("vram_router_cloud_guard_daily_cap{{model=\"{n}\"}} {c}\n"));
        }
    }
    o.push_str("# HELP vram_router_cloud_guard_refused_total Requests refused by the guard.\n# TYPE vram_router_cloud_guard_refused_total counter\n");
    for (n, s) in &rows {
        o.push_str(&format!("vram_router_cloud_guard_refused_total{{model=\"{n}\",reason=\"daily_cap\"}} {}\n", s.refused_cap_total));
        o.push_str(&format!(
            "vram_router_cloud_guard_refused_total{{model=\"{n}\",reason=\"background\"}} {}\n",
            s.refused_background_total
        ));
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(extra: &str) -> Model {
        let t = format!(
            "[server]\nlisten=\"x\"\nadmin_listen=\"y\"\n[hardware]\nbackend=\"mock\"\n[models.m]\ntier=\"remote\"\ndriver=\"remote_http\"\nupstream_model=\"u\"\nbase_url=\"http://h/v1\"\n{extra}\n"
        );
        Config::parse(&t).unwrap().models.remove("m").unwrap()
    }

    #[test]
    fn unguarded_model_is_untouched() {
        let m = model("");
        assert!(admit("cg-unguarded", &m, Priority::Background).is_ok());
        assert!(snapshot("cg-unguarded", &m).is_none());
    }

    #[test]
    fn cap_rolls_over_24h() {
        let m = model("daily_request_cap = 2");
        let t0 = Instant::now();
        assert!(admit_at("cg-roll", &m, Priority::Interactive, t0).is_ok());
        assert!(admit_at("cg-roll", &m, Priority::Interactive, t0 + Duration::from_secs(10)).is_ok());
        let r = admit_at("cg-roll", &m, Priority::Interactive, t0 + Duration::from_secs(20)).unwrap_err();
        assert!(matches!(r, Refusal::DailyCap { cap: 2, retry_after_s } if retry_after_s > 86000 && retry_after_s <= 86400));
        // the first request leaves the window
        assert!(admit_at("cg-roll", &m, Priority::Interactive, t0 + WINDOW + Duration::from_secs(1)).is_ok());
    }

    #[test]
    fn background_is_blocked_without_consuming_cap() {
        let m = model("daily_request_cap = 1\nblock_background = true");
        assert_eq!(admit("cg-bg", &m, Priority::Background), Err(Refusal::Background));
        assert!(admit("cg-bg", &m, Priority::Interactive).is_ok());
        let s = snapshot("cg-bg", &m).unwrap();
        assert_eq!((s.requests_24h, s.refused_background_total, s.refused_cap_total), (1, 1, 0));
        unreserve("cg-bg");
        assert_eq!(snapshot("cg-bg", &m).unwrap().requests_24h, 0);
    }
}
