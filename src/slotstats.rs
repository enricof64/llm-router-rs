//! Optional per-slot poll of an engine's own slot view (ARCHITECTURE §20, "Session affinity").
//!
//! A model that sets `slots_stats_path = "/slots"` is polled every [`POLL`] seconds while Hot (local tiers only). The engine
//! documents `/slots` as one row per engine slot but only some fields of a row (`started`, `path`, `prompt_ms` of the running
//! request); the field that carries the tokens a slot holds is not named in the engine's docs, so the parser is tolerant: it
//! accepts a top-level array or `{"slots": [...]}`, reads only a whitelist of numeric fields, and exposes whatever it finds.
//! Nothing else of a row (it may carry session ids or prompts) is stored or shown.
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Seconds between two polls of one engine.
pub const POLL: Duration = Duration::from_secs(5);
/// More rows than this in one answer are ignored (bounds metric cardinality).
const MAX_SLOTS: usize = 64;
/// Field names tried (in order) for the tokens a slot holds. None is documented by the engine: the first numeric one wins.
const TOKEN_KEYS: [&str; 8] = ["n_tokens", "tokens", "held_tokens", "tokens_held", "n_past", "n_cached", "cached_tokens", "context"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotRow {
    pub slot: usize,
    pub busy: bool,
    /// Tokens the slot holds, when the row carries a recognised numeric field.
    pub tokens: Option<u64>,
    /// Prompt read time of the running request (ms), when reported.
    pub prompt_ms: Option<u64>,
}

#[derive(Debug, Clone, Default)]
pub struct Snapshot {
    pub at_ms: u64,
    pub rows: Vec<SlotRow>,
}

/// Parse an engine `/slots` answer. Anything that is not an array of objects (or `{"slots": [..]}`) yields no rows.
pub fn parse(v: &Value) -> Vec<SlotRow> {
    let arr = match v {
        Value::Array(a) => Some(a),
        Value::Object(o) => o.get("slots").and_then(Value::as_array),
        _ => None,
    };
    let Some(arr) = arr else { return Vec::new() };
    arr.iter()
        .take(MAX_SLOTS)
        .enumerate()
        .filter_map(|(i, r)| {
            let o = r.as_object()?;
            let num = |k: &str| o.get(k).and_then(|x| x.as_u64().or_else(|| x.as_f64().filter(|f| *f >= 0.0).map(|f| f as u64)));
            // A running request is shown with its start time; engines in the llama.cpp family say `is_processing`.
            let busy = o.get("is_processing").and_then(Value::as_bool).unwrap_or(false) || num("started").is_some_and(|s| s > 0);
            let slot = o.get("id").and_then(Value::as_u64).map_or(i, |x| x as usize);
            Some(SlotRow { slot, busy, tokens: TOKEN_KEYS.iter().find_map(|k| num(k)), prompt_ms: num("prompt_ms") })
        })
        .collect()
}

#[derive(Default)]
pub struct Store(Mutex<BTreeMap<String, Snapshot>>);

impl Store {
    pub fn set(&self, model: &str, rows: Vec<SlotRow>, at_ms: u64) {
        self.0.lock().unwrap().insert(model.to_string(), Snapshot { at_ms, rows });
    }
    pub fn remove(&self, model: &str) {
        self.0.lock().unwrap().remove(model);
    }
    /// For `/admin/api/status`: occupancy and the whitelisted per-slot numbers per polled model.
    pub fn json(&self) -> Value {
        let g = self.0.lock().unwrap();
        let mut m = serde_json::Map::new();
        for (name, s) in g.iter() {
            let rows: Vec<Value> =
                s.rows.iter().map(|r| json!({"slot": r.slot, "busy": r.busy, "tokens": r.tokens, "prompt_ms": r.prompt_ms})).collect();
            m.insert(
                name.clone(),
                json!({"polled_ms": s.at_ms, "total": s.rows.len(), "busy": s.rows.iter().filter(|r| r.busy).count(), "slots": rows}),
            );
        }
        Value::Object(m)
    }
    pub fn render(&self, o: &mut String) {
        let g = self.0.lock().unwrap();
        let esc = |v: &str| v.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n");
        o.push_str("# HELP vram_router_engine_slots Engine slots seen by the optional slots_stats_path poll, by state.\n# TYPE vram_router_engine_slots gauge\n");
        for (n, s) in g.iter() {
            let busy = s.rows.iter().filter(|r| r.busy).count();
            let _ = writeln!(o, "vram_router_engine_slots{{model=\"{}\",state=\"busy\"}} {busy}", esc(n));
            let _ = writeln!(o, "vram_router_engine_slots{{model=\"{}\",state=\"idle\"}} {}", esc(n), s.rows.len() - busy);
        }
        o.push_str("# HELP vram_router_engine_slot_tokens Tokens an engine slot holds, when its row reports them.\n# TYPE vram_router_engine_slot_tokens gauge\n");
        for (n, s) in g.iter() {
            for r in &s.rows {
                if let Some(t) = r.tokens {
                    let _ = writeln!(o, "vram_router_engine_slot_tokens{{model=\"{}\",slot=\"{}\"}} {t}", esc(n), r.slot);
                }
            }
        }
    }
}

/// Poll every Hot, non-remote model that sets `slots_stats_path`, for the life of the process. Reads the live config each pass.
pub fn spawn(sched: Arc<crate::scheduler::Scheduler>, metrics: crate::metrics::Metrics) {
    tokio::spawn(async move {
        let http = reqwest::Client::builder().timeout(Duration::from_secs(2)).build().unwrap_or_default();
        let mut iv = tokio::time::interval(POLL);
        iv.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            iv.tick().await;
            poll_once(&sched, &metrics, &http).await;
        }
    });
}

/// One pass over all models (public for tests).
pub async fn poll_once(sched: &Arc<crate::scheduler::Scheduler>, metrics: &crate::metrics::Metrics, http: &reqwest::Client) {
    let cfg = sched.cfg.current();
    for (name, m) in &cfg.models {
        let Some(path) = m.slots_stats_path.as_deref().filter(|_| m.tier != crate::config::Tier::Remote) else {
            metrics.slot_stats().remove(name);
            continue;
        };
        let Some(b) = sched.backend(name).filter(|b| b.state() == crate::scheduler::BackendState::Hot) else {
            metrics.slot_stats().remove(name);
            continue;
        };
        let ep = b.driver().endpoint();
        let mut rb = http.get(format!("{}{path}", crate::gateway::audio::form_tts::origin(&ep.base_url)));
        if let Some((k, v)) = &ep.auth_header {
            rb = rb.header(k, v);
        }
        let rows = match rb.send().await {
            Ok(r) if r.status().is_success() => r.json::<Value>().await.ok().map(|v| parse(&v)),
            _ => None,
        };
        match rows {
            Some(rows) => metrics.slot_stats().set(name, rows, crate::metrics::now_ms()),
            None => metrics.slot_stats().remove(name),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_array_and_wrapped_and_ignores_the_rest() {
        let a = json!([
            {"id": 0, "started": 1700000000, "path": "/v1/chat/completions", "prompt_ms": 120, "n_tokens": 4096, "secret": "x"},
            {"id": 1, "n_tokens": 10.0},
            "junk"
        ]);
        let r = parse(&a);
        assert_eq!(r.len(), 2);
        assert_eq!(r[0], SlotRow { slot: 0, busy: true, tokens: Some(4096), prompt_ms: Some(120) });
        assert_eq!(r[1], SlotRow { slot: 1, busy: false, tokens: Some(10), prompt_ms: None });
        assert_eq!(
            parse(&json!({"slots": [{"is_processing": true}]})),
            vec![SlotRow { slot: 0, busy: true, tokens: None, prompt_ms: None }]
        );
        assert!(parse(&json!({"error": "no"})).is_empty());
        assert!(parse(&json!(5)).is_empty());
    }

    #[test]
    fn json_and_metrics_expose_only_whitelisted_numbers() {
        let s = Store::default();
        s.set("m", parse(&json!([{"id": 0, "started": 5, "n_tokens": 7, "session": "sensitive"}, {"id": 1}])), 1);
        let j = s.json().to_string();
        assert!(!j.contains("sensitive"));
        assert_eq!(s.json()["m"]["busy"], 1);
        assert_eq!(s.json()["m"]["total"], 2);
        let mut o = String::new();
        s.render(&mut o);
        assert!(o.contains("vram_router_engine_slots{model=\"m\",state=\"busy\"} 1"));
        assert!(o.contains("vram_router_engine_slot_tokens{model=\"m\",slot=\"0\"} 7"));
        assert!(!o.contains("slot=\"1\""));
    }
}
