//! Daily aggregates that survive a restart (ARCHITECTURE §20).
//!
//! The hot path only adds into a small in-memory map of deltas (one short mutex hold per finished request or swap). A
//! background task swaps the map out every `metrics.flush_interval_s` and writes it with one SQLite transaction on the
//! blocking pool (`ON CONFLICT DO UPDATE SET x = x + excluded.x`), so a restart loses at most one interval. Rows are keyed
//! `(day UTC, dim, name)` with `dim` = `alias` or `backend`; only sums and counts are stored, means are computed on read.
//! Content-free: names, counters and timings only. File: `<state_dir>/metrics.sqlite`, mode 0600.
use rusqlite::{Connection, params};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

pub const DB_FILE: &str = "metrics.sqlite";
const MS_DAY: u64 = 86_400_000;

/// UTC day (`YYYY-MM-DD`) of a Unix time in milliseconds.
pub fn day_of(ms: u64) -> String {
    let z = (ms / MS_DAY) as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}")
}

/// First day that is still kept when `retention_days` days (today included) are retained.
pub fn cutoff_day(now_ms: u64, retention_days: u32) -> String {
    day_of(now_ms.saturating_sub(u64::from(retention_days.max(1) - 1) * MS_DAY))
}

/// Sums for one `(day, dim, name)`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Row {
    pub requests: u64,
    pub client_4xx: u64,
    pub cancelled: u64,
    pub unavailable_503: u64,
    pub timeout_504: u64,
    pub server_5xx: u64,
    pub fallbacks: u64,
    pub tokens_in: u64,
    pub tokens_out: u64,
    /// Prompt tokens served from the engine's cache (0 when not reported).
    pub tokens_cached: u64,
    pub ttft_ms_sum: u64,
    pub ttft_n: u64,
    pub swaps: u64,
    pub swap_ms_sum: u64,
    pub swap_failures: u64,
}

impl Row {
    fn add(&mut self, o: &Row) {
        self.requests += o.requests;
        self.client_4xx += o.client_4xx;
        self.cancelled += o.cancelled;
        self.unavailable_503 += o.unavailable_503;
        self.timeout_504 += o.timeout_504;
        self.server_5xx += o.server_5xx;
        self.fallbacks += o.fallbacks;
        self.tokens_in += o.tokens_in;
        self.tokens_out += o.tokens_out;
        self.tokens_cached += o.tokens_cached;
        self.ttft_ms_sum += o.ttft_ms_sum;
        self.ttft_n += o.ttft_n;
        self.swaps += o.swaps;
        self.swap_ms_sum += o.swap_ms_sum;
        self.swap_failures += o.swap_failures;
    }

    fn json(&self, name: Option<&str>) -> Value {
        let mut v = json!({
            "requests": self.requests,
            "errors": {
                "client_4xx": self.client_4xx, "cancelled": self.cancelled, "unavailable_503": self.unavailable_503,
                "timeout_504": self.timeout_504, "server_5xx": self.server_5xx,
            },
            "fallbacks": self.fallbacks,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "tokens_cached": self.tokens_cached,
            "mean_ttft_ms": (self.ttft_n > 0).then_some(self.ttft_ms_sum as f64 / self.ttft_n as f64),
            "swaps": self.swaps,
            "mean_swap_s": (self.swaps > 0).then_some(self.swap_ms_sum as f64 / 1000.0 / self.swaps as f64),
            "swap_failures": self.swap_failures,
        });
        if let Some(n) = name {
            v["name"] = json!(n);
        }
        v
    }
}

/// What one finished request contributes.
pub struct ReqSample<'a> {
    pub alias: &'a str,
    pub backend: &'a str,
    pub status: u16,
    pub fallback: bool,
    pub tokens_in: u64,
    pub tokens_out: u64,
    pub tokens_cached: u64,
    pub ttft_ms: Option<u64>,
    /// API key NAME (`none` when the request had no key). Becomes a `key` row; never the secret.
    pub key: &'a str,
}

type Key = (String, &'static str, String);

#[derive(Default)]
pub struct Daily {
    pending: Mutex<HashMap<Key, Row>>,
    store: OnceLock<Arc<Store>>,
    retention_days: Mutex<u32>,
}

fn merge(into: &mut HashMap<Key, Row>, from: HashMap<Key, Row>) {
    for (k, r) in from {
        into.entry(k).or_default().add(&r);
    }
}

impl Daily {
    pub fn record_request(&self, day: &str, s: &ReqSample) {
        let mut base = Row {
            requests: 1,
            fallbacks: u64::from(s.fallback),
            tokens_in: s.tokens_in,
            tokens_out: s.tokens_out,
            tokens_cached: s.tokens_cached,
            ..Row::default()
        };
        match s.status {
            499 => base.cancelled = 1,
            503 => base.unavailable_503 = 1,
            504 => base.timeout_504 = 1,
            400..=498 => base.client_4xx = 1,
            500..=599 => base.server_5xx = 1,
            _ => {}
        }
        if let Some(t) = s.ttft_ms {
            base.ttft_ms_sum = t;
            base.ttft_n = 1;
        }
        let mut p = self.pending.lock().unwrap();
        p.entry((day.to_string(), "alias", s.alias.to_string())).or_default().add(&base);
        p.entry((day.to_string(), "backend", s.backend.to_string())).or_default().add(&base);
        p.entry((day.to_string(), "key", s.key.to_string())).or_default().add(&base);
    }

    pub fn record_swap(&self, day: &str, to: &str, secs: f64) {
        let r = Row { swaps: 1, swap_ms_sum: (secs.max(0.0) * 1000.0) as u64, ..Row::default() };
        self.pending.lock().unwrap().entry((day.to_string(), "backend", to.to_string())).or_default().add(&r);
    }

    pub fn record_swap_failure(&self, day: &str, model: &str) {
        let r = Row { swap_failures: 1, ..Row::default() };
        self.pending.lock().unwrap().entry((day.to_string(), "backend", model.to_string())).or_default().add(&r);
    }

    /// Attach the SQLite store (once). Rows already pending are kept and flushed with the next write.
    pub fn attach(&self, store: Arc<Store>, retention_days: u32) -> bool {
        *self.retention_days.lock().unwrap() = retention_days;
        self.store.set(store).is_ok()
    }

    pub fn persisted(&self) -> bool {
        self.store.get().is_some()
    }

    pub fn retention_days(&self) -> u32 {
        match *self.retention_days.lock().unwrap() {
            0 => 90,
            n => n,
        }
    }

    /// Write the pending deltas (blocking pool) and prune old days. A failed *write* puts the deltas back; a failed prune does
    /// not (the deltas are already committed: putting them back would count them twice on the next flush).
    pub async fn flush(self: &Arc<Self>, now_ms: u64) {
        let Some(store) = self.store.get().cloned() else { return };
        let rows = std::mem::take(&mut *self.pending.lock().unwrap());
        let cutoff = cutoff_day(now_ms, self.retention_days());
        let me = self.clone();
        let res = tokio::task::spawn_blocking(move || match store.upsert(&rows) {
            Ok(()) => (None, store.prune_before(&cutoff).err()),
            Err(e) => (Some(rows), Some(e)),
        })
        .await;
        match res {
            Ok((None, None)) => {}
            Ok((None, Some(e))) => tracing::warn!("metrics persistence: pruning old days failed (counters were written): {e}"),
            Ok((Some(rows), e)) => {
                tracing::warn!("metrics persistence: flush failed, keeping the counters in memory: {}", e.unwrap_or_default());
                merge(&mut me.pending.lock().unwrap(), rows);
            }
            Err(e) => tracing::warn!("metrics persistence: flush task failed: {e}"),
        }
    }

    /// Daily view of the last `days` days (newest first): stored rows plus whatever is still pending in memory.
    pub async fn report(self: &Arc<Self>, now_ms: u64, days: u32) -> Value {
        self.flush(now_ms).await;
        let days = days.clamp(1, self.retention_days());
        let from = cutoff_day(now_ms, days);
        let mut all: HashMap<Key, Row> = HashMap::new();
        if let Some(store) = self.store.get().cloned() {
            let f = from.clone();
            match tokio::task::spawn_blocking(move || store.query_from(&f)).await {
                Ok(Ok(rows)) => merge(&mut all, rows),
                Ok(Err(e)) => tracing::warn!("metrics persistence: query failed: {e}"),
                Err(e) => tracing::warn!("metrics persistence: query task failed: {e}"),
            }
        }
        let pend: HashMap<Key, Row> =
            self.pending.lock().unwrap().iter().filter(|(k, _)| k.0 >= from).map(|(k, r)| (k.clone(), r.clone())).collect();
        merge(&mut all, pend);
        render(all, self.persisted(), self.retention_days())
    }
}

/// Group rows by day: totals (requests from the alias rows, swaps from the backend rows) plus both breakdowns.
fn render(all: HashMap<Key, Row>, persisted: bool, retention_days: u32) -> Value {
    #[derive(Default)]
    struct Day {
        total: Row,
        by_alias: BTreeMap<String, Row>,
        by_backend: BTreeMap<String, Row>,
        by_key: BTreeMap<String, Row>,
    }
    let mut days: BTreeMap<String, Day> = BTreeMap::new();
    for ((day, dim, name), r) in all {
        let d = days.entry(day).or_default();
        if dim == "alias" {
            d.total.add(&Row { swaps: 0, swap_ms_sum: 0, swap_failures: 0, ..r.clone() });
            d.by_alias.insert(name, r);
        } else if dim == "key" {
            d.by_key.insert(name, r);
        } else {
            d.total.swaps += r.swaps;
            d.total.swap_ms_sum += r.swap_ms_sum;
            d.total.swap_failures += r.swap_failures;
            d.by_backend.insert(name, r);
        }
    }
    let list = |m: &BTreeMap<String, Row>| m.iter().map(|(n, r)| r.json(Some(n))).collect::<Vec<_>>();
    let out: Vec<Value> = days
        .iter()
        .rev()
        .map(|(day, d)| {
            let mut v = d.total.json(None);
            v["day"] = json!(day);
            v["by_alias"] = json!(list(&d.by_alias));
            v["by_backend"] = json!(list(&d.by_backend));
            v["by_key"] = json!(list(&d.by_key));
            v
        })
        .collect();
    json!({"persisted": persisted, "retention_days": retention_days, "days": out})
}

pub struct Store {
    conn: Mutex<Connection>,
    /// Test hook: make `prune_before` fail.
    #[cfg(test)]
    fail_prune: std::sync::atomic::AtomicBool,
}

fn e<T: std::fmt::Display>(x: T) -> String {
    x.to_string()
}

const COLS: [&str; 15] = [
    "requests",
    "client_4xx",
    "cancelled",
    "unavailable_503",
    "timeout_504",
    "server_5xx",
    "fallbacks",
    "tokens_in",
    "tokens_out",
    "ttft_ms_sum",
    "ttft_n",
    "swaps",
    "swap_ms_sum",
    "swap_failures",
    "tokens_cached",
];

impl Store {
    /// `dir = None` keeps everything in memory (tests).
    pub fn open(dir: Option<&Path>) -> Result<Store, String> {
        let conn = match dir {
            Some(d) => {
                std::fs::create_dir_all(d).map_err(|x| format!("cannot create state dir {}: {x}", d.display()))?;
                let f = d.join(DB_FILE);
                let c = Connection::open(&f).map_err(e)?;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let _ = std::fs::set_permissions(&f, std::fs::Permissions::from_mode(0o600));
                }
                c
            }
            None => Connection::open_in_memory().map_err(e)?,
        };
        let cols: String = COLS.iter().map(|c| format!("{c} INTEGER NOT NULL DEFAULT 0")).collect::<Vec<_>>().join(", ");
        conn.execute_batch(&format!(
            "PRAGMA journal_mode=WAL; CREATE TABLE IF NOT EXISTS daily (day TEXT NOT NULL, dim TEXT NOT NULL, name TEXT NOT NULL, {cols}, \
             PRIMARY KEY (day, dim, name)) WITHOUT ROWID;"
        ))
        .map_err(e)?;
        // A database made before a column existed gets it added (CREATE TABLE IF NOT EXISTS leaves an old table alone).
        for c in COLS {
            let has: i64 =
                conn.query_row("SELECT COUNT(*) FROM pragma_table_info('daily') WHERE name = ?1", params![c], |r| r.get(0)).map_err(e)?;
            if has == 0 {
                conn.execute_batch(&format!("ALTER TABLE daily ADD COLUMN {c} INTEGER NOT NULL DEFAULT 0")).map_err(e)?;
            }
        }
        Ok(Store {
            conn: Mutex::new(conn),
            #[cfg(test)]
            fail_prune: Default::default(),
        })
    }

    /// Add `rows` to the stored sums in one transaction.
    pub fn upsert(&self, rows: &HashMap<Key, Row>) -> Result<(), String> {
        if rows.is_empty() {
            return Ok(());
        }
        let set: String = COLS.iter().map(|c| format!("{c} = {c} + excluded.{c}")).collect::<Vec<_>>().join(", ");
        let ph: String = (0..COLS.len() + 3).map(|i| format!("?{}", i + 1)).collect::<Vec<_>>().join(", ");
        let sql = format!(
            "INSERT INTO daily (day, dim, name, {}) VALUES ({ph}) ON CONFLICT(day, dim, name) DO UPDATE SET {set}",
            COLS.join(", ")
        );
        let mut c = self.conn.lock().unwrap();
        let tx = c.transaction().map_err(e)?;
        {
            let mut st = tx.prepare_cached(&sql).map_err(e)?;
            for ((day, dim, name), r) in rows {
                let v = [
                    r.requests,
                    r.client_4xx,
                    r.cancelled,
                    r.unavailable_503,
                    r.timeout_504,
                    r.server_5xx,
                    r.fallbacks,
                    r.tokens_in,
                    r.tokens_out,
                    r.ttft_ms_sum,
                    r.ttft_n,
                    r.swaps,
                    r.swap_ms_sum,
                    r.swap_failures,
                    r.tokens_cached,
                ]
                .map(|x| x as i64);
                let mut p: Vec<&dyn rusqlite::ToSql> = vec![day, dim, name];
                p.extend(v.iter().map(|x| x as &dyn rusqlite::ToSql));
                st.execute(p.as_slice()).map_err(e)?;
            }
        }
        tx.commit().map_err(e)
    }

    /// Delete every row of a day before `cutoff` (`YYYY-MM-DD`, compared as text).
    pub fn prune_before(&self, cutoff: &str) -> Result<(), String> {
        #[cfg(test)]
        if self.fail_prune.load(std::sync::atomic::Ordering::SeqCst) {
            return Err("injected prune failure".into());
        }
        self.conn.lock().unwrap().execute("DELETE FROM daily WHERE day < ?1", params![cutoff]).map(|_| ()).map_err(e)
    }

    pub fn query_from(&self, from: &str) -> Result<HashMap<Key, Row>, String> {
        let c = self.conn.lock().unwrap();
        let mut st = c.prepare(&format!("SELECT day, dim, name, {} FROM daily WHERE day >= ?1", COLS.join(", "))).map_err(e)?;
        let it = st
            .query_map(params![from], |r| {
                let g = |i: usize| r.get::<_, i64>(i).map(|x| x.max(0) as u64);
                let dim: String = r.get(1)?;
                let row = Row {
                    requests: g(3)?,
                    client_4xx: g(4)?,
                    cancelled: g(5)?,
                    unavailable_503: g(6)?,
                    timeout_504: g(7)?,
                    server_5xx: g(8)?,
                    fallbacks: g(9)?,
                    tokens_in: g(10)?,
                    tokens_out: g(11)?,
                    ttft_ms_sum: g(12)?,
                    ttft_n: g(13)?,
                    swaps: g(14)?,
                    swap_ms_sum: g(15)?,
                    swap_failures: g(16)?,
                    tokens_cached: g(17)?,
                };
                Ok((
                    r.get::<_, String>(0)?,
                    match dim.as_str() {
                        "alias" => "alias",
                        "key" => "key",
                        _ => "backend",
                    },
                    r.get::<_, String>(2)?,
                    row,
                ))
            })
            .map_err(e)?;
        let mut out = HashMap::new();
        for x in it {
            let (d, dim, n, row) = x.map_err(e)?;
            out.insert((d, dim, n), row);
        }
        Ok(out)
    }
}

/// Background flusher: every `interval` seconds until the process ends.
pub fn spawn_flusher(d: Arc<Daily>, interval_s: u64) {
    tokio::spawn(async move {
        let mut t = tokio::time::interval(std::time::Duration::from_secs(interval_s.clamp(1, 3600)));
        t.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        t.tick().await;
        loop {
            t.tick().await;
            d.flush(super::now_ms()).await;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    const D1: u64 = 1_766_000_000_000; // 2025-12-17

    fn sample(alias: &'static str, status: u16) -> ReqSample<'static> {
        ReqSample {
            alias,
            backend: "b1",
            status,
            fallback: false,
            tokens_in: 10,
            tokens_out: 20,
            tokens_cached: 4,
            ttft_ms: Some(100),
            key: "k1",
        }
    }

    /// A prune that fails after a successful upsert must not put the committed deltas back (they would be counted twice).
    #[tokio::test]
    async fn failed_prune_does_not_double_count() {
        let store = Arc::new(Store::open(None).unwrap());
        let d = Arc::new(Daily::default());
        assert!(d.attach(store.clone(), 90));
        let day = day_of(D1);
        d.record_request(&day, &sample("a1", 200));
        store.fail_prune.store(true, std::sync::atomic::Ordering::SeqCst);
        d.flush(D1).await;
        assert!(d.pending.lock().unwrap().is_empty(), "committed deltas were requeued");
        store.fail_prune.store(false, std::sync::atomic::Ordering::SeqCst);
        d.record_request(&day, &sample("a1", 200));
        d.flush(D1).await;
        let rows = store.query_from(&day).unwrap();
        let a1 = rows.iter().find(|(k, _)| k.1 == "alias" && k.2 == "a1").unwrap().1;
        assert_eq!(a1.requests, 2, "each request counted exactly once");
    }

    #[test]
    fn day_math() {
        assert_eq!(day_of(0), "1970-01-01");
        assert_eq!(day_of(D1), "2025-12-17");
        assert_eq!(cutoff_day(D1, 1), "2025-12-17");
        assert_eq!(cutoff_day(D1, 90), "2025-09-19");
    }

    #[test]
    fn persists_across_reopen_and_accumulates() {
        let dir = std::env::temp_dir().join(format!("vr-daily-{}-{}", std::process::id(), super::super::now_ms()));
        let day = day_of(D1);
        for round in 1..=2u64 {
            let s = Arc::new(Store::open(Some(&dir)).unwrap());
            let d = Daily::default();
            d.record_request(&day, &sample("a1", 200));
            d.record_request(&day, &sample("a1", 504));
            d.record_swap(&day, "b1", 2.0);
            let rows = std::mem::take(&mut *d.pending.lock().unwrap());
            s.upsert(&rows).unwrap();
            drop(s);
            let s = Store::open(Some(&dir)).unwrap();
            let got = s.query_from(&day).unwrap();
            let a = &got[&(day.clone(), "alias", "a1".to_string())];
            assert_eq!((a.requests, a.timeout_504, a.tokens_out, a.ttft_n), (2 * round, round, 40 * round, 2 * round));
            let b = &got[&(day.clone(), "backend", "b1".to_string())];
            assert_eq!((b.swaps, b.swap_ms_sum), (round, 2000 * round));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn retention_prunes_old_days() {
        let s = Store::open(None).unwrap();
        let d = Daily::default();
        for k in 0..5u64 {
            d.record_request(&day_of(D1 - k * MS_DAY), &sample("a1", 200));
        }
        s.upsert(&std::mem::take(&mut *d.pending.lock().unwrap())).unwrap();
        s.prune_before(&cutoff_day(D1, 3)).unwrap();
        let mut days: Vec<String> = s.query_from("0000").unwrap().keys().map(|k| k.0.clone()).collect();
        days.sort();
        days.dedup();
        assert_eq!(days, ["2025-12-15", "2025-12-16", "2025-12-17"]);
    }

    #[test]
    fn render_totals_and_means() {
        let d = Daily::default();
        let day = day_of(D1);
        d.record_request(&day, &sample("a1", 200));
        d.record_request(&day, &sample("a2", 499));
        d.record_swap(&day, "b1", 4.0);
        d.record_swap_failure(&day, "b1");
        let v = render(std::mem::take(&mut *d.pending.lock().unwrap()), false, 90);
        let x = &v["days"][0];
        assert_eq!((x["requests"].as_u64(), x["errors"]["cancelled"].as_u64(), x["swaps"].as_u64()), (Some(2), Some(1), Some(1)));
        assert_eq!(x["mean_swap_s"].as_f64(), Some(4.0));
        assert_eq!(x["mean_ttft_ms"].as_f64(), Some(100.0));
        assert_eq!(x["by_alias"].as_array().unwrap().len(), 2);
    }
}
