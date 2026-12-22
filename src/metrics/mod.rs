//! Metrics, request tracing and the traffic ring buffer (ARCHITECTURE §17.5, §19 rule 8, §18 Traffic page).
//!
//! Hand-rolled Prometheus text exposition (no extra dependency). Hot-path recording is lock-free once a series exists:
//! series are `Arc<atomic>` values found through a read-locked map (the write lock is only taken to create a series, and
//! label cardinality is bounded by the config). Gauges that mirror scheduler/hardware state are computed on scrape.
//! No prompt or response content is ever recorded: only ids, names, sizes and timings.
use crate::scheduler::{BackendState, Scheduler};
use serde::Serialize;
use std::collections::{HashMap, VecDeque};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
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
    swaps: Family<Counter>,
    swap_failures: Family<Counter>,
    crashes: Family<Counter>,
    restarts: Family<Counter>,
    admission: Family<Counter>,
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
            swaps: Family::new(Counter::default),
            swap_failures: Family::new(Counter::default),
            crashes: Family::new(Counter::default),
            restarts: Family::new(Counter::default),
            admission: Family::new(Counter::default),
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
    }
    pub fn swap_failed(&self, model: &str, reason: &str) {
        self.0.swap_failures.get(&[reason]).inc(1);
        self.0.events.swap_failed(model, reason);
    }

    /// Counts a request as waiting in its lane until the guard drops.
    pub fn queue_guard(&self, interactive: bool) -> QueueGuard {
        self.lane(interactive).fetch_add(1, Ordering::Relaxed);
        QueueGuard { m: self.clone(), interactive }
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
        }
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
        }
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
}
impl Drop for QueueGuard {
    fn drop(&mut self) {
        self.m.lane(self.interactive).fetch_sub(1, Ordering::Relaxed);
    }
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
    tokens: Option<u64>,
}

impl Trace {
    pub fn set_stream(&mut self) {
        self.stream = true;
    }
    pub fn set_alias(&mut self, alias: &str) {
        self.alias = alias.to_string();
    }
    pub fn set_backend(&mut self, backend: &str, queue_ms: u64, swap_ms: u64, fallback: bool) {
        self.backend = backend.to_string();
        self.queue_ms = queue_ms;
        self.swap_ms = swap_ms;
        self.fallback_used = fallback;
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
        const NEEDLE: &[u8] = b"\"completion_tokens\"";
        if self.stream && b.windows(NEEDLE.len()).any(|w| w == NEEDLE) {
            for line in b.split(|c| *c == b'\n') {
                if let Some(rest) = line.strip_prefix(b"data:") {
                    if let Ok(v) = serde_json::from_slice::<serde_json::Value>(rest.trim_ascii()) {
                        if let Some(n) = v["usage"]["completion_tokens"].as_u64() {
                            self.tokens = Some(n);
                        }
                    }
                }
            }
        }
    }
}
impl Drop for Trace {
    fn drop(&mut self) {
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
