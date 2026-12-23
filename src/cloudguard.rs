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
    /// `(reservation id, admission time)`, only kept while a daily cap is configured (a background-only guard has nothing to count).
    times: VecDeque<(u64, Instant)>,
    next_id: u64,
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
    while s.times.front().is_some_and(|(_, t)| now.duration_since(*t) >= WINDOW) {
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

/// A counted slot of the daily cap. Dropped without [`Reservation::commit`] (the request was cancelled while waiting for the
/// model, a spillover timeout fired, the model could not be made ready) it gives back its own entry. The gateway commits when
/// the upstream attempt starts: from then on the spend may have happened and the entry stays.
#[must_use = "a dropped reservation is given back"]
#[derive(Debug)]
pub struct Reservation {
    name: String,
    id: Option<u64>,
}

impl Reservation {
    /// The upstream attempt starts: keep the count.
    pub fn commit(mut self) {
        self.id = None;
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        if let Some(id) = self.id.take() {
            if let Some(s) = lock().get_mut(&self.name) {
                if let Some(i) = s.times.iter().position(|(x, _)| *x == id) {
                    s.times.remove(i);
                }
            }
        }
    }
}

/// Decide whether `name` may take a request now and, if so, count it (reserve). Unguarded models always pass untouched.
pub fn admit(name: &str, m: &Model, prio: Priority) -> Result<Reservation, Refusal> {
    admit_at(name, m, prio, Instant::now())
}

fn admit_at(name: &str, m: &Model, prio: Priority, now: Instant) -> Result<Reservation, Refusal> {
    let mut res = Reservation { name: name.to_string(), id: None };
    if !guarded(m) {
        return Ok(res);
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
            let retry = s.times.front().map_or(1, |(_, t)| WINDOW.saturating_sub(now.duration_since(*t)).as_secs().max(1));
            return Err(Refusal::DailyCap { cap, retry_after_s: retry });
        }
        s.next_id += 1;
        s.times.push_back((s.next_id, now));
        res.id = Some(s.next_id);
    }
    Ok(res)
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
        admit_at("cg-roll", &m, Priority::Interactive, t0).unwrap().commit();
        admit_at("cg-roll", &m, Priority::Interactive, t0 + Duration::from_secs(10)).unwrap().commit();
        let r = admit_at("cg-roll", &m, Priority::Interactive, t0 + Duration::from_secs(20)).unwrap_err();
        assert!(matches!(r, Refusal::DailyCap { cap: 2, retry_after_s } if retry_after_s > 86000 && retry_after_s <= 86400));
        // the first request leaves the window
        assert!(admit_at("cg-roll", &m, Priority::Interactive, t0 + WINDOW + Duration::from_secs(1)).is_ok());
    }

    #[test]
    fn background_is_blocked_without_consuming_cap() {
        let m = model("daily_request_cap = 1\nblock_background = true");
        assert_eq!(admit("cg-bg", &m, Priority::Background).unwrap_err(), Refusal::Background);
        let r = admit("cg-bg", &m, Priority::Interactive).unwrap();
        let s = snapshot("cg-bg", &m).unwrap();
        assert_eq!((s.requests_24h, s.refused_background_total, s.refused_cap_total), (1, 1, 0));
        drop(r);
        assert_eq!(snapshot("cg-bg", &m).unwrap().requests_24h, 0, "an uncommitted reservation is given back on drop");
    }

    #[test]
    fn committed_reservation_stays_and_a_drop_removes_only_its_own_entry() {
        let m = model("daily_request_cap = 5");
        let t0 = Instant::now();
        let a = admit_at("cg-own", &m, Priority::Interactive, t0).unwrap();
        let b = admit_at("cg-own", &m, Priority::Interactive, t0 + Duration::from_secs(1)).unwrap();
        let c = admit_at("cg-own", &m, Priority::Interactive, t0 + Duration::from_secs(2)).unwrap();
        // the OLDEST request fails: its own entry goes, not the newest one
        drop(a);
        {
            let g = lock();
            let ts: Vec<_> = g["cg-own"].times.iter().map(|(_, t)| t.duration_since(t0).as_secs()).collect();
            assert_eq!(ts, [1, 2]);
        }
        b.commit();
        drop(c);
        assert_eq!(snapshot("cg-own", &m).unwrap().requests_24h, 1, "committed entry survives");
    }

    #[test]
    fn cancelled_request_does_not_leak_a_cap_slot() {
        let m = model("daily_request_cap = 1");
        for _ in 0..10 {
            // a request that reserved and was cancelled before its upstream attempt
            let _r = admit("cg-cancel", &m, Priority::Interactive).unwrap();
        }
        assert_eq!(snapshot("cg-cancel", &m).unwrap().requests_24h, 0);
        admit("cg-cancel", &m, Priority::Interactive).unwrap().commit();
        assert!(admit("cg-cancel", &m, Priority::Interactive).is_err());
    }

    #[test]
    fn background_only_guard_keeps_no_timestamps() {
        let m = model("block_background = true");
        for _ in 0..1000 {
            admit("cg-bgonly", &m, Priority::Interactive).unwrap().commit();
        }
        assert!(lock()["cg-bgonly"].times.is_empty());
    }
}
