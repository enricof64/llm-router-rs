//! Metrics, request tracing and the traffic ring buffer (ARCHITECTURE §17.5, §19 rule 8, §18 Traffic page).
//!
//! Hand-rolled Prometheus text exposition (no extra dependency). Hot-path recording is lock-free once a series exists:
//! series are `Arc<atomic>` values found through a read-locked map (the write lock is only taken to create a series, and
//! label cardinality is bounded by the config). Gauges that mirror scheduler/hardware state are computed on scrape.
//! No prompt or response content is ever recorded: only ids, names, sizes and timings.
pub mod daily;
use crate::scheduler::{BackendState, Scheduler};
use serde::Serialize;
use std::collections::{HashMap, VecDeque};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

tokio::task_local! {
    /// Name of the configured API key the current request authenticated with (`none` when it has none), set by the gateway
    /// middleware only while `metrics.per_key_labels` is on. Read by [`Metrics::begin`].
    pub static REQUEST_KEY: String;
    /// Name of the configured API key of the current request (`none` when it has none), always set by the gateway
    /// middleware. Only the NAME is carried, never the secret. Used for the traffic record and the daily per-key rows.
    pub static REQUEST_KEY_NAME: String;
}
/// Distinct key names that get their own series per process; later ones collapse to `other`.
const MAX_KEY_SERIES: usize = 256;
/// Bytes of a JSON body's tail kept to find the `usage` counters of a non-stream response.
const TAIL: usize = 4096;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const SEP: char = '\u{1f}';
const SECONDS: &[f64] = &[0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0];
const GAPS: &[f64] = &[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 120.0];
const SWAPS: &[f64] = &[0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0, 300.0];
const RATES: &[f64] = &[1.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0];
const MAX_JOINERS: usize = 64;

#[derive(Default)]
struct Counter(AtomicU64);
impl Counter {
    fn inc(&self, n: u64) {
        self.0.fetch_add(n, Ordering::Relaxed);
    }
}

#[derive(Default)]
struct Gauge(AtomicI64);

struct Histogram {
    bounds: &'static [f64],
    buckets: Vec<AtomicU64>,
    sum_micros: AtomicU64,
    count: AtomicU64,
}
impl Histogram {
    fn new(bounds: &'static [f64]) -> Self {
        Self {
            bounds,
            buckets: (0..bounds.len()).map(|_| AtomicU64::new(0)).collect(),
            sum_micros: AtomicU64::new(0),
            count: AtomicU64::new(0),
        }
    }
    fn observe(&self, v: f64) {
        if let Some(i) = self.bounds.iter().position(|b| v <= *b) {
            self.buckets[i].fetch_add(1, Ordering::Relaxed);
        }
        self.sum_micros.fetch_add((v.max(0.0) * 1e6) as u64, Ordering::Relaxed);
        self.count.fetch_add(1, Ordering::Relaxed);
    }
}

/// Labelled series set. The key is the label values joined by an unprintable separator.
struct Family<T> {
    map: RwLock<HashMap<String, Arc<T>>>,
    make: fn() -> T,
}
impl<T> Family<T> {
    fn new(make: fn() -> T) -> Self {
        Self { map: RwLock::new(HashMap::new()), make }
    }
    fn get(&self, vals: &[&str]) -> Arc<T> {
        let key = vals.join(&SEP.to_string());
        if let Some(s) = self.map.read().unwrap().get(&key) {
            return s.clone();
        }
        self.map.write().unwrap().entry(key).or_insert_with(|| Arc::new((self.make)())).clone()
    }
    fn snapshot(&self) -> Vec<(String, Arc<T>)> {
        let mut v: Vec<_> = self.map.read().unwrap().iter().map(|(k, s)| (k.clone(), s.clone())).collect();
        v.sort_by(|a, b| a.0.cmp(&b.0));
        v
    }
}

fn esc(v: &str) -> String {
    v.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n")
}
fn labels(names: &[&str], key: &str, extra: Option<(&str, &str)>) -> String {
    let mut parts: Vec<String> = names.iter().zip(key.split(SEP)).map(|(n, v)| format!("{n}=\"{}\"", esc(v))).collect();
    if let Some((n, v)) = extra {
        parts.push(format!("{n}=\"{v}\""));
    }
    if parts.is_empty() { String::new() } else { format!("{{{}}}", parts.join(",")) }
}
fn header(out: &mut String, name: &str, help: &str, kind: &str) {
    let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}");
}
fn render_counters(out: &mut String, name: &str, help: &str, names: &[&str], f: &Family<Counter>) {
    header(out, name, help, "counter");
    for (k, c) in f.snapshot() {
        let _ = writeln!(out, "{name}{} {}", labels(names, &k, None), c.0.load(Ordering::Relaxed));
    }
}
fn render_hist(out: &mut String, name: &str, help: &str, names: &[&str], f: &Family<Histogram>) {
    header(out, name, help, "histogram");
    for (k, h) in f.snapshot() {
        let mut cum = 0;
        for (i, b) in h.bounds.iter().enumerate() {
            cum += h.buckets[i].load(Ordering::Relaxed);
            let _ = writeln!(out, "{name}_bucket{} {cum}", labels(names, &k, Some(("le", &b.to_string()))));
        }
        let count = h.count.load(Ordering::Relaxed);
        let _ = writeln!(out, "{name}_bucket{} {count}", labels(names, &k, Some(("le", "+Inf"))));
        let _ = writeln!(out, "{name}_sum{} {}", labels(names, &k, None), h.sum_micros.load(Ordering::Relaxed) as f64 / 1e6);
        let _ = writeln!(out, "{name}_count{} {count}", labels(names, &k, None));
    }
}

/// One finished request, as shown on the Traffic page. Never contains prompt or response content.
#[derive(Debug, Clone, Serialize)]
pub struct TrafficEntry {
    pub id: String,
    /// Unix time (ms) when the request arrived.
    pub time_ms: u64,
    pub alias: String,
    pub backend: String,
    pub priority: String,
    pub queue_wait_ms: u64,
    pub swap_ms: u64,
    pub ttfb_ms: Option<u64>,
    pub duration_ms: u64,
    pub status: u16,
    pub bytes: u64,
    /// True when the answering backend was a fallback candidate, not the first choice.
    pub fallback_used: bool,
    pub cancelled: bool,
    /// Name of the API key the request authenticated with (`none` = no key). Never the secret.
    pub key: String,
    /// First 8 hex of sha256 of the effective session id; empty when the request named no session. Never the id itself.
    pub session: String,
    /// Prompt tokens as the engine reported them (`usage`), when it did. For Anthropic-style usage this is the whole prompt
    /// (input + cache read + cache creation).
    pub prompt_tokens: Option<u64>,
    /// Prompt tokens served from the engine's cache (`prompt_tokens_details.cached_tokens` or `cache_read_input_tokens`).
    pub cached_tokens: Option<u64>,
    /// Anthropic-style `cache_creation_input_tokens`, when reported.
    pub cache_creation_tokens: Option<u64>,
    /// Engine slot, only when the response body carries one (`id_slot` / `slot_id`); never inferred.
    pub slot: Option<u64>,
}

struct Inner {
    requests: Family<Counter>,
    duration: Family<Histogram>,
    ttfb: Family<Histogram>,
    gap: Family<Histogram>,
    stream_bytes: Family<Counter>,
    tokens_per_s: Family<Histogram>,
    cancellations: Family<Counter>,
    fallbacks: Family<Counter>,
    swap_duration: Family<Histogram>,
    park_duration: Family<Histogram>,
    wake_duration: Family<Histogram>,
    swaps: Family<Counter>,
    swap_failures: Family<Counter>,
    crashes: Family<Counter>,
    restarts: Family<Counter>,
    admission: Family<Counter>,
    tokens_per_s_nonstream: Family<Histogram>,
    queue_waiting: Family<Gauge>,
    queue_wait: Family<Histogram>,
    key_requests: Family<Counter>,
    key_duration: Family<Histogram>,
    key_tokens: Family<Counter>,
    key_names: Mutex<std::collections::HashSet<String>>,
    prompt_tokens: Family<Counter>,
    with_session: Family<Counter>,
    slots: crate::slotstats::Store,
    daily: Arc<daily::Daily>,
    keepalives: Counter,
    queue_interactive: AtomicI64,
    queue_background: AtomicI64,
    ring: Mutex<VecDeque<TrafficEntry>>,
    ring_cap: usize,
    seq: AtomicU64,
    txn_seq: AtomicU64,
    joiners: Mutex<HashMap<String, Vec<String>>>,
    events: crate::events::Hub,
}

/// Cheap-to-clone handle (an `Arc`), shared by the scheduler, the gateway and the admin API.
#[derive(Clone)]
pub struct Metrics(Arc<Inner>);

pub fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

impl Metrics {
    pub fn new(traffic_buffer: usize) -> Self {
        Self(Arc::new(Inner {
            requests: Family::new(Counter::default),
            duration: Family::new(|| Histogram::new(SECONDS)),
            ttfb: Family::new(|| Histogram::new(SECONDS)),
            gap: Family::new(|| Histogram::new(GAPS)),
            stream_bytes: Family::new(Counter::default),
            tokens_per_s: Family::new(|| Histogram::new(RATES)),
            cancellations: Family::new(Counter::default),
            fallbacks: Family::new(Counter::default),
            swap_duration: Family::new(|| Histogram::new(SWAPS)),
            park_duration: Family::new(|| Histogram::new(SECONDS)),
            wake_duration: Family::new(|| Histogram::new(SECONDS)),
            swaps: Family::new(Counter::default),
            swap_failures: Family::new(Counter::default),
            crashes: Family::new(Counter::default),
            restarts: Family::new(Counter::default),
            admission: Family::new(Counter::default),
            tokens_per_s_nonstream: Family::new(|| Histogram::new(RATES)),
            queue_waiting: Family::new(Gauge::default),
            queue_wait: Family::new(|| Histogram::new(SECONDS)),
            key_requests: Family::new(Counter::default),
            key_duration: Family::new(|| Histogram::new(SECONDS)),
            key_tokens: Family::new(Counter::default),
            key_names: Mutex::new(Default::default()),
            prompt_tokens: Family::new(Counter::default),
            with_session: Family::new(Counter::default),
            slots: Default::default(),
            daily: Arc::new(daily::Daily::default()),
            keepalives: Counter::default(),
            queue_interactive: AtomicI64::new(0),
            queue_background: AtomicI64::new(0),
            ring: Mutex::new(VecDeque::new()),
            ring_cap: traffic_buffer.max(1),
            seq: AtomicU64::new(0),
            txn_seq: AtomicU64::new(0),
            joiners: Mutex::new(HashMap::new()),
            events: crate::events::Hub::new(),
        }))
    }

    /// Fresh request id: nanosecond clock + process-wide sequence (unique, not secret).
    pub fn new_request_id(&self) -> String {
        let n = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        format!("req-{:x}{:04x}", n, self.0.seq.fetch_add(1, Ordering::Relaxed) & 0xffff)
    }
    pub fn next_txn_id(&self) -> String {
        format!("txn-{}", self.0.txn_seq.fetch_add(1, Ordering::Relaxed) + 1)
    }

    pub fn keepalive_sent(&self) {
        self.0.keepalives.inc(1);
    }
    pub fn admission(&self, outcome: &str) {
        self.0.admission.get(&[outcome]).inc(1);
    }
    pub fn fallback(&self, from: &str, to: &str) {
        self.0.fallbacks.get(&[from, to]).inc(1);
    }
    /// Operations event ring and maintenance flag (per router instance).
    pub fn events(&self) -> &crate::events::Hub {
        &self.0.events
    }
    pub fn crash(&self, backend: &str) {
        self.0.crashes.get(&[backend]).inc(1);
    }
    pub fn restart(&self, backend: &str) {
        self.0.restarts.get(&[backend]).inc(1);
        self.0.events.restart(backend);
    }
    pub fn swap_done(&self, from: &str, to: &str, secs: f64) {
        self.0.swaps.get(&[from, to]).inc(1);
        self.0.swap_duration.get(&[from, to]).observe(secs);
        self.0.events.swap_done(from, to, secs);
        self.0.daily.record_swap(&daily::day_of(now_ms()), to, secs);
    }
    /// A model was parked (`strategy` = unload | checkpoint | sleep) in `secs`.
    pub fn park_done(&self, model: &str, strategy: &str, secs: f64) {
        self.0.park_duration.get(&[model, strategy]).observe(secs);
        self.0.events.park_done(model, strategy, secs);
    }
    /// A parked model was brought back (woken, loaded or restored) in `secs`.
    pub fn wake_done(&self, model: &str, strategy: &str, secs: f64) {
        self.0.wake_duration.get(&[model, strategy]).observe(secs);
        self.0.events.wake_done(model, strategy, secs);
    }
    pub fn swap_failed(&self, model: &str, reason: &str) {
        self.0.swap_failures.get(&[reason]).inc(1);
        self.0.events.swap_failed(model, reason);
        self.0.daily.record_swap_failure(&daily::day_of(now_ms()), model);
    }

    /// Counts a request as waiting for admission (slot, start or swap of `model`) until the guard drops; the time spent
    /// waiting is observed then. `model` must be a configured backend name (bounded label).
    pub fn queue_guard(&self, model: &str, interactive: bool) -> QueueGuard {
        self.lane(interactive).fetch_add(1, Ordering::Relaxed);
        let lane = if interactive { "interactive" } else { "background" };
        let waiting = self.0.queue_waiting.get(&[model, lane]);
        waiting.0.fetch_add(1, Ordering::Relaxed);
        QueueGuard { m: self.clone(), interactive, model: model.to_string(), waiting, since: Instant::now() }
    }

    /// Series label for an API key name: configured names only (the gateway guarantees it), capped per process.
    fn key_label(&self, name: &str) -> String {
        let mut set = self.0.key_names.lock().unwrap();
        if set.contains(name) || (set.len() < MAX_KEY_SERIES && set.insert(name.to_string())) { name.to_string() } else { "other".into() }
    }

    /// Daily aggregates (persisted when a store is attached).
    pub fn daily(&self) -> &Arc<daily::Daily> {
        &self.0.daily
    }

    /// Open `<state_dir>/metrics.sqlite` and start the periodic flush, when `server.state_dir` is set and `metrics.persist`
    /// is not false. `Ok(false)` = persistence is off (daily statistics stay in memory only). Call once at startup.
    pub fn start_persistence(&self, cfg: &crate::config::Config) -> Result<bool, String> {
        let Some(dir) = cfg.server.state_dir.as_deref().filter(|_| cfg.metrics.persist != Some(false)) else { return Ok(false) };
        let store = Arc::new(daily::Store::open(Some(std::path::Path::new(dir)))?);
        let retention = cfg.metrics.retention_days.clamp(1, 3650);
        if !self.0.daily.attach(store, retention) {
            return Ok(true);
        }
        daily::spawn_flusher(self.0.daily.clone(), cfg.metrics.flush_interval_s);
        Ok(true)
    }

    /// Write pending daily aggregates now (shutdown, tests).
    pub async fn flush_persistence(&self) {
        self.0.daily.flush(now_ms()).await;
    }
    fn lane(&self, interactive: bool) -> &AtomicI64 {
        if interactive { &self.0.queue_interactive } else { &self.0.queue_background }
    }

    /// Remember that request `req` waits on the transaction for `model` (logged with the txn id).
    pub fn note_joiner(&self, model: &str, req: &str) {
        let mut j = self.0.joiners.lock().unwrap();
        let v = j.entry(model.to_string()).or_default();
        if v.len() < MAX_JOINERS && !v.iter().any(|r| r == req) {
            v.push(req.to_string());
        }
    }
    pub fn take_joiners(&self, model: &str) -> Vec<String> {
        self.0.joiners.lock().unwrap().remove(model).unwrap_or_default()
    }

    /// Start tracing one request. `alias` must already be a bounded label (see `Trace::label_alias`).
    pub fn begin(&self, id: String, alias: &str, priority: &str) -> Trace {
        Trace {
            m: self.clone(),
            id,
            start: Instant::now(),
            time_ms: now_ms(),
            alias: alias.to_string(),
            backend: "none".into(),
            priority: priority.to_string(),
            status: 0,
            queue_ms: 0,
            swap_ms: 0,
            first_byte: None,
            last_chunk: None,
            max_gap: 0.0,
            bytes: 0,
            fallback_used: false,
            completed: false,
            stream: false,
            tokens: None,
            tokens_in: None,
            attached: None,
            json_body: None,
            tail: Vec::new(),
            key: REQUEST_KEY.try_with(|k| self.key_label(k)).ok(),
            key_name: REQUEST_KEY_NAME.try_with(|k| k.clone()).unwrap_or_else(|_| "none".into()),
            session: String::new(),
            cached: None,
            cache_read: None,
            cache_creation: None,
            slot: None,
        }
    }

    /// Per-slot snapshots polled from engines that set `slots_stats_path` (see `slotstats`).
    pub fn slot_stats(&self) -> &crate::slotstats::Store {
        &self.0.slots
    }

    /// Last `limit` finished requests, newest first.
    pub fn traffic(&self, limit: usize) -> Vec<TrafficEntry> {
        self.0.ring.lock().unwrap().iter().rev().take(limit).cloned().collect()
    }

    fn finish(&self, t: &Trace) {
        let i = &*self.0;
        let cancelled = !t.completed && t.status < 400;
        let status = if cancelled { 499 } else { t.status };
        let st = status.to_string();
        i.requests.get(&[&t.alias, &t.backend, &st, &t.priority]).inc(1);
        let dur = t.start.elapsed();
        i.duration.get(&[&t.alias, &t.backend]).observe(dur.as_secs_f64());
        if cancelled {
            i.cancellations.get(&[&t.alias, &t.backend]).inc(1);
        }
        let ttfb = t.first_byte.map(|f| f.duration_since(t.start));
        if t.stream {
            if let Some(d) = ttfb {
                i.ttfb.get(&[&t.alias, &t.backend]).observe(d.as_secs_f64());
            }
            i.gap.get(&[&t.alias, &t.backend]).observe(t.max_gap);
            i.stream_bytes.get(&[&t.alias, &t.backend]).inc(t.bytes);
            if let (Some(n), Some(f), Some(l)) = (t.tokens, t.first_byte, t.last_chunk) {
                let secs = l.duration_since(f).as_secs_f64();
                if secs > 0.001 {
                    i.tokens_per_s.get(&[&t.backend]).observe(n as f64 / secs);
                }
            }
        } else if let (Some(n), Some(a), Some(l), true) = (t.tokens, t.attached, t.last_chunk, status < 400) {
            // Non-stream: completion tokens over the time from the backend being attached (queue and swap are over) to the
            // last body byte. It includes prefill, so it has its own histogram (not comparable to the stream rate).
            let secs = l.saturating_duration_since(a).as_secs_f64();
            if n > 0 && secs > 0.001 {
                i.tokens_per_s_nonstream.get(&[&t.backend]).observe(n as f64 / secs);
            }
        }
        if let Some(k) = &t.key {
            let class = format!("{}xx", status / 100);
            i.key_requests.get(&[k, &t.alias, &class]).inc(1);
            i.key_duration.get(&[k]).observe(dur.as_secs_f64());
            if let Some(n) = t.tokens_in {
                i.key_tokens.get(&[k, "in"]).inc(n);
            }
            if let Some(n) = t.tokens {
                i.key_tokens.get(&[k, "out"]).inc(n);
            }
        }
        let split = t.prompt_split();
        if status < 400 {
            if let Some((_, cached, new)) = split {
                i.prompt_tokens.get(&[&t.alias, "new"]).inc(new);
                i.prompt_tokens.get(&[&t.alias, "cached"]).inc(cached);
            }
        }
        i.with_session.get(&[&t.alias, if t.session.is_empty() { "false" } else { "true" }]).inc(1);
        i.daily.record_request(
            &daily::day_of(t.time_ms),
            &daily::ReqSample {
                key: &t.key_name,
                tokens_cached: split.map_or(0, |s| s.1),
                alias: &t.alias,
                backend: &t.backend,
                status,
                fallback: t.fallback_used,
                tokens_in: t.tokens_in.unwrap_or(0),
                tokens_out: t.tokens.unwrap_or(0),
                ttft_ms: if t.stream { ttfb.map(|d| d.as_millis() as u64) } else { None },
            },
        );
        let e = TrafficEntry {
            id: t.id.clone(),
            time_ms: t.time_ms,
            alias: t.alias.clone(),
            backend: t.backend.clone(),
            priority: t.priority.clone(),
            queue_wait_ms: t.queue_ms,
            swap_ms: t.swap_ms,
            ttfb_ms: ttfb.map(|d| d.as_millis() as u64),
            duration_ms: dur.as_millis() as u64,
            status,
            bytes: t.bytes,
            fallback_used: t.fallback_used,
            cancelled,
            key: t.key_name.clone(),
            session: t.session.clone(),
            prompt_tokens: split.map(|s| s.0),
            cached_tokens: t.cache_read.or(t.cached),
            cache_creation_tokens: t.cache_creation,
            slot: t.slot,
        };
        let mut r = i.ring.lock().unwrap();
        if r.len() >= i.ring_cap {
            r.pop_front();
        }
        r.push_back(e);
    }

    /// Prometheus text exposition. Gauges are read from the scheduler and hardware monitor at scrape time.
    pub fn render(&self, sched: &Scheduler) -> String {
        let i = &*self.0;
        let mut o = String::new();
        let pre = "vram_router_";
        render_counters(
            &mut o,
            &format!("{pre}requests_total"),
            "Finished requests.",
            &["alias", "backend", "status", "priority"],
            &i.requests,
        );
        render_hist(&mut o, &format!("{pre}request_duration_seconds"), "Total request duration.", &["alias", "backend"], &i.duration);
        render_hist(&mut o, &format!("{pre}stream_ttfb_seconds"), "Time to first streamed byte.", &["alias", "backend"], &i.ttfb);
        render_hist(
            &mut o,
            &format!("{pre}stream_max_chunk_gap_seconds"),
            "Largest gap between two chunks of one stream.",
            &["alias", "backend"],
            &i.gap,
        );
        render_counters(&mut o, &format!("{pre}stream_bytes_total"), "Bytes streamed to clients.", &["alias", "backend"], &i.stream_bytes);
        render_hist(
            &mut o,
            &format!("{pre}tokens_per_second"),
            "Generation rate for streams that carried a usage chunk.",
            &["backend"],
            &i.tokens_per_s,
        );
        render_counters(
            &mut o,
            &format!("{pre}cancellations_total"),
            "Requests abandoned by the client.",
            &["alias", "backend"],
            &i.cancellations,
        );
        render_counters(
            &mut o,
            &format!("{pre}fallbacks_total"),
            "Fallbacks taken before the first response byte.",
            &["from", "to"],
            &i.fallbacks,
        );
        render_hist(&mut o, &format!("{pre}swap_duration_seconds"), "Scheduler transaction duration.", &["from", "to"], &i.swap_duration);
        render_hist(
            &mut o,
            &format!("{pre}park_duration_seconds"),
            "Time to park a model (unload, checkpoint, sleep).",
            &["model", "strategy"],
            &i.park_duration,
        );
        render_hist(
            &mut o,
            &format!("{pre}wake_duration_seconds"),
            "Time to bring a parked model back to Ready.",
            &["model", "strategy"],
            &i.wake_duration,
        );
        render_counters(&mut o, &format!("{pre}swaps_total"), "Completed scheduler transactions.", &["from", "to"], &i.swaps);
        render_counters(&mut o, &format!("{pre}swap_failures_total"), "Failed scheduler transactions.", &["reason"], &i.swap_failures);
        render_counters(&mut o, &format!("{pre}backend_crashes_total"), "Backends that died on their own.", &["backend"], &i.crashes);
        render_counters(
            &mut o,
            &format!("{pre}backend_restarts_total"),
            "Successful automatic restarts after a crash.",
            &["backend"],
            &i.restarts,
        );
        render_counters(&mut o, &format!("{pre}admission_total"), "Admission outcomes.", &["outcome"], &i.admission);
        header(&mut o, &format!("{pre}keepalive_frames_total"), "SSE keep-alive frames sent.", "counter");
        let _ = writeln!(o, "{pre}keepalive_frames_total {}", i.keepalives.0.load(Ordering::Relaxed));

        header(&mut o, &format!("{pre}queue_depth"), "Requests waiting for admission, per priority lane.", "gauge");
        let _ = writeln!(o, "{pre}queue_depth{{lane=\"interactive\"}} {}", i.queue_interactive.load(Ordering::Relaxed).max(0));
        let _ = writeln!(o, "{pre}queue_depth{{lane=\"background\"}} {}", i.queue_background.load(Ordering::Relaxed).max(0));

        header(
            &mut o,
            &format!("{pre}queue_waiting"),
            "Requests waiting for admission (slot, start or swap), per model and lane.",
            "gauge",
        );
        for (k, g) in i.queue_waiting.snapshot() {
            let _ = writeln!(o, "{pre}queue_waiting{} {}", labels(&["model", "lane"], &k, None), g.0.load(Ordering::Relaxed).max(0));
        }
        render_hist(
            &mut o,
            &format!("{pre}queue_wait_seconds"),
            "Time a request waited for admission (slot, start or swap), per model and lane.",
            &["model", "lane"],
            &i.queue_wait,
        );
        render_hist(
            &mut o,
            &format!("{pre}tokens_per_second_nonstream"),
            "Completion tokens over backend-attached to last byte, non-stream responses that carried usage (includes prefill).",
            &["backend"],
            &i.tokens_per_s_nonstream,
        );
        render_counters(
            &mut o,
            &format!("{pre}prompt_tokens_total"),
            "Prompt tokens of finished requests whose engine reported usage: kind=cached (served from the engine's cache) or new.",
            &["alias", "kind"],
            &i.prompt_tokens,
        );
        render_counters(
            &mut o,
            &format!("{pre}requests_with_session_total"),
            "Finished requests by whether they named a session (affinity header or body session_id).",
            &["alias", "has_session"],
            &i.with_session,
        );
        i.slots.render(&mut o);
        if !i.key_requests.snapshot().is_empty() {
            render_counters(
                &mut o,
                &format!("{pre}key_requests_total"),
                "Finished requests per API key name (metrics.per_key_labels).",
                &["key", "alias", "status_class"],
                &i.key_requests,
            );
            render_hist(
                &mut o,
                &format!("{pre}key_request_duration_seconds"),
                "Request duration per API key name.",
                &["key"],
                &i.key_duration,
            );
            render_counters(&mut o, &format!("{pre}key_tokens_total"), "Usage tokens per API key name.", &["key", "kind"], &i.key_tokens);
        }

        header(&mut o, &format!("{pre}test_mode"), "1 while test mode (hold the pool) is on.", "gauge");
        let _ = writeln!(o, "{pre}test_mode {}", u8::from(sched.test_mode_on()));

        let mut bs = sched.all_backends();
        bs.sort_by(|a, b| a.name.cmp(&b.name));
        header(&mut o, &format!("{pre}in_flight"), "Requests in flight per backend.", "gauge");
        for b in &bs {
            let _ = writeln!(o, "{pre}in_flight{{backend=\"{}\"}} {}", esc(&b.name), b.in_flight());
        }
        header(&mut o, &format!("{pre}backend_unhealthy"), "1 while a Hot backend keeps failing its health probes (alert only).", "gauge");
        for b in &bs {
            let _ = writeln!(o, "{pre}backend_unhealthy{{model=\"{}\"}} {}", esc(&b.name), u8::from(b.is_unhealthy()));
        }
        header(&mut o, &format!("{pre}backend_state"), "One-hot backend state.", "gauge");
        const STATES: [BackendState; 9] = [
            BackendState::Stopped,
            BackendState::Starting,
            BackendState::Hot,
            BackendState::Draining,
            BackendState::Unloaded,
            BackendState::Checkpointed,
            BackendState::Sleeping,
            BackendState::Stopping,
            BackendState::Failed,
        ];
        for b in &bs {
            let (n, cur) = (&b.name, b.state());
            for s in STATES {
                let _ = writeln!(
                    o,
                    "{pre}backend_state{{backend=\"{}\",state=\"{}\"}} {}",
                    esc(n),
                    format!("{s:?}").to_lowercase(),
                    u8::from(s == cur)
                );
            }
        }
        let mib = 1024.0 * 1024.0;
        header(&mut o, &format!("{pre}gpu_memory_free_bytes"), "Free VRAM per GPU.", "gauge");
        let gpus = sched.hw().gpus().unwrap_or_default();
        let cfg = sched.cfg.current();
        let gname = |uuid: &str, idx: u32| {
            cfg.hardware.gpus.iter().find(|g| g.uuid == uuid).map(|g| g.id.clone()).unwrap_or_else(|| idx.to_string())
        };
        for g in &gpus {
            let _ = writeln!(o, "{pre}gpu_memory_free_bytes{{gpu=\"{}\"}} {}", esc(&gname(&g.uuid, g.index)), g.free_mib as f64 * mib);
        }
        header(&mut o, &format!("{pre}gpu_memory_used_bytes"), "Used VRAM per GPU.", "gauge");
        for g in &gpus {
            let _ = writeln!(o, "{pre}gpu_memory_used_bytes{{gpu=\"{}\"}} {}", esc(&gname(&g.uuid, g.index)), g.used_mib as f64 * mib);
        }
        header(
            &mut o,
            &format!("{pre}host_ram_budget_bytes"),
            "Effective host RAM budget (min of MemAvailable and cgroup headroom).",
            "gauge",
        );
        if let Ok(b) = sched.hw().mem_budget_mib() {
            let _ = writeln!(o, "{pre}host_ram_budget_bytes {}", b as f64 * mib);
        }
        header(&mut o, &format!("{pre}host_ram_available_bytes"), "Host MemAvailable.", "gauge");
        if let Ok(b) = sched.hw().mem_available_mib() {
            let _ = writeln!(o, "{pre}host_ram_available_bytes {}", b as f64 * mib);
        }
        sched.cfg.api_models().render_metrics(&mut o);
        o
    }
}

pub struct QueueGuard {
    m: Metrics,
    interactive: bool,
    model: String,
    waiting: Arc<Gauge>,
    since: Instant,
}
impl Drop for QueueGuard {
    fn drop(&mut self) {
        self.m.lane(self.interactive).fetch_sub(1, Ordering::Relaxed);
        self.waiting.0.fetch_sub(1, Ordering::Relaxed);
        let lane = if self.interactive { "interactive" } else { "background" };
        self.m.0.queue_wait.get(&[&self.model, lane]).observe(self.since.elapsed().as_secs_f64());
    }
}

/// Last unsigned integer value of `"<key>":<n>` in `hay`.
fn last_num(hay: &[u8], key: &str) -> Option<u64> {
    let needle = format!("\"{key}\"");
    let n = needle.as_bytes();
    let at = hay.windows(n.len()).rposition(|w| w == n)?;
    let rest = hay[at + n.len()..].trim_ascii_start().strip_prefix(b":")?.trim_ascii_start();
    let end = rest.iter().position(|c| !c.is_ascii_digit()).unwrap_or(rest.len());
    std::str::from_utf8(&rest[..end]).ok()?.parse().ok()
}

/// Accumulates what one request did; recorded exactly once when it drops (so a client that disconnects mid-stream
/// is counted as cancelled without any extra bookkeeping at the call sites).
pub struct Trace {
    m: Metrics,
    pub id: String,
    start: Instant,
    time_ms: u64,
    alias: String,
    backend: String,
    priority: String,
    status: u16,
    queue_ms: u64,
    swap_ms: u64,
    first_byte: Option<Instant>,
    last_chunk: Option<Instant>,
    max_gap: f64,
    bytes: u64,
    fallback_used: bool,
    completed: bool,
    stream: bool,
    /// Completion/output tokens from a `usage` object (stream chunk or the tail of a non-stream JSON body).
    tokens: Option<u64>,
    tokens_in: Option<u64>,
    /// When the backend was attached (queue and swap are over): start of the non-stream generation time.
    attached: Option<Instant>,
    /// Non-stream: does the body look like JSON (first non-blank byte `{`)? Audio and other bodies are never scanned.
    json_body: Option<bool>,
    tail: Vec<u8>,
    key: Option<String>,
    key_name: String,
    /// Short hash of the effective session id (empty = none).
    session: String,
    /// OpenAI-style `cached_tokens` and Anthropic-style cache read/creation counters from `usage`.
    cached: Option<u64>,
    cache_read: Option<u64>,
    cache_creation: Option<u64>,
    slot: Option<u64>,
}

impl Trace {
    pub fn set_stream(&mut self) {
        self.stream = true;
    }
    /// Record the effective session id of the request (only its short hash is kept).
    pub fn set_session(&mut self, id: Option<&str>) {
        self.session = id.map(crate::gateway::session::short_hash).unwrap_or_default();
    }
    pub fn set_alias(&mut self, alias: &str) {
        self.alias = alias.to_string();
    }
    pub fn set_backend(&mut self, backend: &str, queue_ms: u64, swap_ms: u64, fallback: bool) {
        self.backend = backend.to_string();
        self.queue_ms = queue_ms;
        self.swap_ms = swap_ms;
        self.fallback_used = fallback;
        self.attached = Some(Instant::now());
    }
    pub fn set_status(&mut self, s: u16) {
        self.status = s;
    }
    /// The response ended normally from the client's point of view (an error event also counts: it was delivered).
    pub fn complete(&mut self) {
        self.completed = true;
    }
    /// A body chunk was handed to the client.
    pub fn chunk(&mut self, b: &[u8]) {
        let now = Instant::now();
        match self.last_chunk {
            None => self.first_byte = Some(now),
            Some(l) => self.max_gap = self.max_gap.max(now.duration_since(l).as_secs_f64()),
        }
        self.last_chunk = Some(now);
        self.bytes += b.len() as u64;
        const NEEDLES: [&[u8]; 4] = [b"\"completion_tokens\"", b"\"output_tokens\"", b"\"id_slot\"", b"\"slot_id\""];
        if self.stream {
            if NEEDLES.iter().any(|n| b.windows(n.len()).any(|w| w == *n)) {
                for line in b.split(|c| *c == b'\n') {
                    if let Some(rest) = line.strip_prefix(b"data:") {
                        if let Ok(v) = serde_json::from_slice::<serde_json::Value>(rest.trim_ascii()) {
                            self.absorb(&v);
                        }
                    }
                }
            }
        } else {
            if self.json_body.is_none() {
                self.json_body = b.iter().find(|c| !c.is_ascii_whitespace()).map(|c| *c == b'{');
            }
            if self.json_body == Some(true) {
                self.tail.extend_from_slice(&b[b.len().saturating_sub(TAIL)..]);
                if self.tail.len() > TAIL {
                    self.tail.drain(..self.tail.len() - TAIL);
                }
            }
        }
    }

    /// Take the usage counters (and the engine slot, when present) of one streamed JSON event. A field that is absent in
    /// this event never clears one found earlier.
    fn absorb(&mut self, v: &serde_json::Value) {
        for u in [&v["usage"], &v["response"]["usage"], &v["message"]["usage"]] {
            if let Some(n) = u["completion_tokens"].as_u64().or_else(|| u["output_tokens"].as_u64()) {
                self.tokens = Some(n);
            }
            if let Some(n) = u["prompt_tokens"].as_u64().or_else(|| u["input_tokens"].as_u64()) {
                self.tokens_in = Some(n);
            }
            let d = u["prompt_tokens_details"]["cached_tokens"].as_u64().or_else(|| u["input_tokens_details"]["cached_tokens"].as_u64());
            self.cached = d.or(self.cached);
            self.cache_read = u["cache_read_input_tokens"].as_u64().or(self.cache_read);
            self.cache_creation = u["cache_creation_input_tokens"].as_u64().or(self.cache_creation);
        }
        self.slot = v["id_slot"].as_u64().or_else(|| v["slot_id"].as_u64()).or(self.slot);
    }

    /// `(prompt total, cached, new)` from the usage counters. Anthropic style (cache read/creation present): the input count
    /// excludes the cache, so total = input + read + creation, cached = read, new = input + creation. Otherwise the prompt
    /// count includes the cached tokens (OpenAI convention): new = prompt - cached; an engine that reports no cached count
    /// is treated as having cached none.
    fn prompt_split(&self) -> Option<(u64, u64, u64)> {
        let input = self.tokens_in?;
        if self.cache_read.is_some() || self.cache_creation.is_some() {
            let (r, c) = (self.cache_read.unwrap_or(0), self.cache_creation.unwrap_or(0));
            return Some((input + r + c, r, input + c));
        }
        let cached = self.cached.unwrap_or(0).min(input);
        Some((input, cached, input - cached))
    }

    /// Non-stream bodies: read the `usage` counters from the kept tail.
    fn resolve_tokens(&mut self) {
        if self.stream || self.tail.is_empty() {
            return;
        }
        self.tokens = last_num(&self.tail, "completion_tokens").or_else(|| last_num(&self.tail, "output_tokens"));
        self.tokens_in = last_num(&self.tail, "prompt_tokens").or_else(|| last_num(&self.tail, "input_tokens"));
        self.cached = last_num(&self.tail, "cached_tokens");
        self.cache_read = last_num(&self.tail, "cache_read_input_tokens");
        self.cache_creation = last_num(&self.tail, "cache_creation_input_tokens");
        self.slot = last_num(&self.tail, "id_slot").or_else(|| last_num(&self.tail, "slot_id"));
    }
}
impl Drop for Trace {
    fn drop(&mut self) {
        self.resolve_tokens();
        self.m.clone().finish(self);
    }
}

/// Request id from the client when it is a sane token, otherwise a fresh one.
pub fn accept_or_generate(m: &Metrics, client: Option<&str>) -> String {
    match client {
        Some(c) if !c.is_empty() && c.len() <= 128 && c.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_.:".contains(&b)) => c.to_string(),
        _ => m.new_request_id(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn last_num_reads_the_final_usage_value() {
        let t = br#"{"x":"completion_tokens 5","usage":{"prompt_tokens": 12,"completion_tokens":34,"total_tokens":46},"timings":{}}"#;
        assert_eq!(last_num(t, "completion_tokens"), Some(34));
        assert_eq!(last_num(t, "prompt_tokens"), Some(12));
        assert_eq!(last_num(t, "output_tokens"), None);
    }

    #[test]
    fn key_label_cardinality_is_capped() {
        let m = Metrics::new(10);
        for i in 0..(MAX_KEY_SERIES + 50) {
            m.key_label(&format!("key{i}"));
        }
        assert_eq!(m.0.key_names.lock().unwrap().len(), MAX_KEY_SERIES);
        assert_eq!(m.key_label("brand-new"), "other");
        assert_eq!(m.key_label("key0"), "key0");
    }

    #[tokio::test]
    async fn non_stream_usage_is_read_across_chunks_and_gives_a_rate() {
        let m = Metrics::new(10);
        let mut tr = m.begin("r1".into(), "a", "interactive");
        tr.set_backend("b", 0, 0, false);
        tokio::time::sleep(Duration::from_millis(20)).await;
        let body =
            format!("{{\"choices\":[{}],\"usage\":{{\"prompt_tokens\":3,\"completion_tokens\":40}}}}", "\"x\",".repeat(3000) + "\"y\"");
        let b = body.as_bytes();
        let cut = b.len() - 30; // the needle is split by the chunk boundary
        tr.chunk(&b[..cut]);
        tr.chunk(&b[cut..]);
        tr.set_status(200);
        tr.complete();
        drop(tr);
        let h = m.0.tokens_per_s_nonstream.get(&["b"]);
        assert_eq!(h.count.load(Ordering::Relaxed), 1);
        let e = m.traffic(1);
        assert_eq!(e[0].status, 200);
        // audio-like bodies are never scanned
        let mut tr = m.begin("r2".into(), "a", "interactive");
        tr.chunk(b"RIFF....\"completion_tokens\":9");
        assert!(tr.tail.is_empty());
    }
}
