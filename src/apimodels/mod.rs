//! API models: remote (cloud) deployments managed at runtime through a LiteLLM-compatible subset of the management API
//! (ARCHITECTURE "API models and the management API"). A deployment is a `remote` backend that lives next to the config
//! models, is always Hot, takes no pool lock and never swaps or evicts anything.
pub mod mgmt;
pub mod policy;
pub mod serve;
pub mod store;

use crate::config::{Config, ConfigHandle};
use crate::providers::Provider;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use store::{Row, Store};

/// How long the spend history of a DELETED deployment is kept (by id) so that adding the same id again restores it:
/// the longest budget window an admin can configure (366 days). After that the row is purged and the id starts at zero.
pub const SPEND_RETENTION_MS: u64 = MAX_WINDOW_S * 1000;

pub const REDACTED: &str = "***redacted***";
/// Computed on output; never stored from the client's `model_info`.
const COMPUTED_INFO: [&str; 6] = ["spend", "spend_total", "budget_reset_at", "last_error", "max_budget", "provider"];

/// Runtime key permissions (`POST /key/update`), keyed by the sha256 (hex) of the key. Lives inside the `Config` snapshot so
/// every authorization site sees it; a reload hands it over to the new snapshot.
#[derive(Clone, Default, Debug)]
pub struct KeyOverlay(Arc<RwLock<OverlayMap>>);
type OverlayMap = Arc<HashMap<String, Vec<String>>>;

impl KeyOverlay {
    pub fn get(&self, hash: &str) -> Option<Vec<String>> {
        self.0.read().unwrap().get(&hash.to_ascii_lowercase()).cloned()
    }
    pub fn set(&self, hash: &str, models: Vec<String>) {
        let mut g = self.0.write().unwrap();
        let mut m = (**g).clone();
        m.insert(hash.to_ascii_lowercase(), models);
        *g = Arc::new(m);
    }
    pub fn remove(&self, hash: &str) -> bool {
        let mut g = self.0.write().unwrap();
        let h = hash.to_ascii_lowercase();
        if !g.contains_key(&h) {
            return false;
        }
        let mut m = (**g).clone();
        m.remove(&h);
        *g = Arc::new(m);
        true
    }
    pub fn set_all(&self, all: Vec<(String, Vec<String>)>) {
        *self.0.write().unwrap() = Arc::new(all.into_iter().map(|(h, m)| (h.to_ascii_lowercase(), m)).collect());
    }
    /// Take over another overlay's current content (used when a reload swaps the config snapshot).
    pub fn adopt(&self, from: &KeyOverlay) {
        let snap = { from.0.read().unwrap().clone() };
        *self.0.write().unwrap() = snap;
    }
}

/// Per-token prices in USD. `cache_*` are `None` when not configured: those tokens are then billed as ordinary input.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Prices {
    pub input: f64,
    pub output: f64,
    pub cache_read: Option<f64>,
    pub cache_creation: Option<f64>,
}

fn tok(usage: &Value, keys: &[&[&str]]) -> Option<u64> {
    keys.iter().find_map(|path| {
        let mut v = usage;
        for p in *path {
            v = v.get(p)?;
        }
        v.as_u64()
    })
}

/// Cost of one request from a provider `usage` object. `prompt_tokens` (or `input_tokens`) is assumed to INCLUDE the cached
/// tokens (the OpenAI convention): cache reads/creations are billed at their own price when one is configured and are taken
/// out of the ordinary input count; without a configured price they stay in it.
pub fn cost_usd(p: &Prices, usage: &Value) -> f64 {
    let prompt = tok(usage, &[&["prompt_tokens"], &["input_tokens"]]).unwrap_or(0);
    let completion = tok(usage, &[&["completion_tokens"], &["output_tokens"]]).unwrap_or(0);
    let read = tok(
        usage,
        &[&["prompt_tokens_details", "cached_tokens"], &["cache_read_input_tokens"], &["input_tokens_details", "cached_tokens"]],
    )
    .unwrap_or(0)
    .min(prompt);
    let creation = tok(usage, &[&["cache_creation_input_tokens"], &["prompt_tokens_details", "cache_creation_tokens"]]).unwrap_or(0);
    let mut plain = prompt;
    let mut cost = 0.0;
    if let Some(pr) = p.cache_read {
        plain = plain.saturating_sub(read);
        cost += read as f64 * pr;
    }
    if let Some(pr) = p.cache_creation {
        let c = creation.min(plain);
        plain -= c;
        cost += c as f64 * pr;
    }
    cost + plain as f64 * p.input + completion as f64 * p.output
}

/// `"30d"`, `"24h"`, `"90m"`, `"45s"`, `"1mo"` (= 30 days) -> seconds.
pub fn parse_duration(s: &str) -> Option<u64> {
    let s = s.trim();
    let (num, unit) = s.split_at(s.find(|c: char| !c.is_ascii_digit())?);
    let n: u64 = num.parse().ok().filter(|n| *n > 0)?;
    let mult = match unit {
        "s" => 1,
        "m" => 60,
        "h" => 3600,
        "d" => 86_400,
        "mo" => 30 * 86_400,
        _ => return None,
    };
    n.checked_mul(mult).filter(|s| *s <= MAX_WINDOW_S)
}

/// Longest accepted budget window: 366 days. Keeps every millisecond/timestamp computation far from overflow.
pub const MAX_WINDOW_S: u64 = 366 * 86_400;

fn secret_like(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    ["key", "token", "secret", "password", "passwd", "credential", "auth"].iter().any(|w| n.contains(w))
}

/// Spend and in-flight reservations of one deployment id. Shared (`Arc`) by every revision of the deployment, so a
/// `PATCH /model/{id}/update` can neither lose nor duplicate what a request still in flight charges, and by the deployment's
/// tombstone after a delete (see `ApiModels::remove`).
pub type Ledger = Arc<Mutex<DepState>>;

#[derive(Debug, Clone, Default)]
pub struct DepState {
    pub window_start_ms: u64,
    pub spend_window: f64,
    pub spend_total: f64,
    pub last_error: Option<String>,
    pub dirty: bool,
    /// Estimated cost of requests admitted and not settled yet (memory only, never persisted, never reset by a window roll).
    pub reserved: f64,
}

fn roll(window_s: Option<u64>, st: &mut DepState, now: u64) {
    if let Some(w) = window_s {
        if now >= st.window_start_ms.saturating_add(w.saturating_mul(1000)) {
            st.window_start_ms = now;
            st.spend_window = 0.0;
            st.dirty = true;
        }
    }
}

/// A claim on a deployment's budget held while a request is in flight. Dropping it without `settle` releases the claim and
/// charges nothing (request refused, provider unreachable, error status).
pub struct Reservation {
    ledger: Ledger,
    window_s: Option<u64>,
    amount: f64,
    open: bool,
}

impl Reservation {
    pub fn amount(&self) -> f64 {
        self.amount
    }
    /// Release the claim and charge `cost` in one critical section, so the budget never shows both or neither.
    pub fn settle(mut self, now: u64, cost: f64) {
        self.open = false;
        let mut st = self.ledger.lock().unwrap();
        st.reserved = (st.reserved - self.amount).max(0.0);
        if cost.is_finite() && cost > 0.0 {
            roll(self.window_s, &mut st, now);
            st.spend_window += cost;
            st.spend_total += cost;
            st.dirty = true;
        }
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        if self.open {
            let mut st = self.ledger.lock().unwrap();
            st.reserved = (st.reserved - self.amount).max(0.0);
        }
    }
}

pub struct Dep {
    pub id: String,
    pub model_name: String,
    pub provider: Provider,
    pub upstream: String,
    pub api_base: Option<String>,
    pub(crate) key: String,
    pub max_budget: Option<f64>,
    pub budget_window_s: Option<u64>,
    pub prices: Prices,
    pub access_groups: Vec<String>,
    /// `litellm_params` as stored (never contains the API key).
    pub params: Map<String, Value>,
    /// `model_info` as stored (always has `id` and `access_groups`).
    pub info: Map<String, Value>,
    pub created_ms: u64,
    ledger: Ledger,
}

fn num_field(params: &Map<String, Value>, info: &Map<String, Value>, name: &str) -> Result<Option<f64>, String> {
    match params.get(name).or_else(|| info.get(name)) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => match v.as_f64() {
            Some(x) if x.is_finite() && x >= 0.0 => Ok(Some(x)),
            _ => Err(format!("{name} must be a non-negative number")),
        },
    }
}

fn valid_id(s: &str) -> bool {
    !s.is_empty() && s.len() <= 128 && s.chars().all(|c| c.is_ascii_alphanumeric() || "._:-".contains(c))
}

impl Dep {
    /// Validate and assemble a deployment. `params` must not contain `api_key` (it is passed separately).
    pub fn build(
        model_name: &str,
        mut params: Map<String, Value>,
        mut info: Map<String, Value>,
        key: String,
        created_ms: u64,
        ledger: Ledger,
    ) -> Result<Dep, String> {
        if model_name.is_empty() || model_name.len() > 256 || model_name.chars().any(|c| c.is_control()) {
            return Err("model_name must be 1-256 printable characters".into());
        }
        if key.is_empty() {
            return Err("litellm_params.api_key is required".into());
        }
        let model =
            params.get("model").and_then(Value::as_str).ok_or("litellm_params.model is required (\"<provider>/<upstream model>\")")?;
        let (provider, upstream) = Provider::parse(model).ok_or(
            "litellm_params.model must be \"<provider>/<model>\" with provider one of openai, openrouter, mistral, gemini, anthropic",
        )?;
        let api_base = match params.get("api_base") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) if s.starts_with("http://") || s.starts_with("https://") => Some(s.trim_end_matches('/').to_string()),
            Some(_) => return Err("litellm_params.api_base must be an http(s) URL".into()),
        };
        let known = [
            "model",
            "api_base",
            "max_budget",
            "budget_duration",
            "input_cost_per_token",
            "output_cost_per_token",
            "cache_read_input_token_cost",
            "cache_creation_input_token_cost",
            policy::CONFIRM_FIELD,
        ];
        for k in params.keys() {
            if !known.contains(&k.as_str()) && secret_like(k) {
                return Err(format!("litellm_params.{k}: secret-looking parameters other than api_key are not supported"));
            }
        }
        params.retain(|_, v| !v.is_null());
        let max_budget = num_field(&params, &Map::new(), "max_budget")?;
        let budget_window_s = match params.get("budget_duration") {
            None => None,
            Some(Value::String(s)) => Some(parse_duration(s).ok_or("budget_duration must look like 30d, 24h, 90m, 45s or 1mo")?),
            Some(_) => return Err("budget_duration must be a string like \"30d\"".into()),
        };
        let prices = Prices {
            input: num_field(&params, &info, "input_cost_per_token")?.unwrap_or(0.0),
            output: num_field(&params, &info, "output_cost_per_token")?.unwrap_or(0.0),
            cache_read: num_field(&params, &info, "cache_read_input_token_cost")?,
            cache_creation: num_field(&params, &info, "cache_creation_input_token_cost")?,
        };
        let id = match info.get("id") {
            Some(Value::String(s)) if valid_id(s) => s.clone(),
            _ => return Err("model_info.id must be 1-128 characters of [A-Za-z0-9._:-]".into()),
        };
        let access_groups: Vec<String> = match info.get("access_groups") {
            None | Some(Value::Null) => vec![],
            Some(Value::Array(a)) => a
                .iter()
                .map(|x| x.as_str().filter(|s| !s.is_empty()).map(str::to_string).ok_or("access_groups must be non-empty strings"))
                .collect::<Result<_, _>>()?,
            Some(_) => return Err("model_info.access_groups must be an array of strings".into()),
        };
        match info.get("anthropic_thinking") {
            None | Some(Value::Null) => {}
            Some(Value::String(t)) if ["budget", "adaptive", "off"].contains(&t.as_str()) => {}
            Some(_) => return Err("model_info.anthropic_thinking must be \"budget\", \"adaptive\" or \"off\"".into()),
        }
        for k in COMPUTED_INFO {
            info.remove(k);
        }
        info.insert("access_groups".into(), json!(access_groups));
        Ok(Dep {
            id,
            model_name: model_name.to_string(),
            provider,
            upstream,
            api_base,
            key,
            max_budget,
            budget_window_s,
            prices,
            access_groups,
            params,
            info,
            created_ms,
            ledger,
        })
    }

    pub fn base_url(&self) -> String {
        self.api_base.clone().unwrap_or_else(|| self.provider.default_base().to_string()).trim_end_matches('/').to_string()
    }

    fn roll(&self, st: &mut DepState, now: u64) {
        roll(self.budget_window_s, st, now);
    }

    pub fn state_copy(&self, now: u64) -> DepState {
        let mut st = self.ledger.lock().unwrap();
        self.roll(&mut st, now);
        st.clone()
    }

    pub fn ledger(&self) -> Ledger {
        self.ledger.clone()
    }

    pub fn reset_at_ms(&self, st: &DepState) -> Option<u64> {
        self.budget_window_s.map(|w| st.window_start_ms.saturating_add(w.saturating_mul(1000)))
    }

    /// Admission control: atomically check the budget against recorded spend PLUS what requests in flight may still cost, and
    /// reserve `est` USD for this one. Rule: a request is admitted only when `spend + reserved + est` fits the budget (the estimate is
    /// the request's output cap times its choices, so a lone request cannot be admitted on a nearly exhausted budget and
    /// overshoot by its declared limit; it can overshoot only by what the provider returns beyond the cap). N concurrent requests therefore cannot all pass on the same remaining budget. `Err(message)` otherwise.
    pub fn reserve(&self, now: u64, est: f64) -> Result<Reservation, String> {
        let est = if est.is_finite() && est > 0.0 { est } else { 0.0 };
        let mut st = self.ledger.lock().unwrap();
        self.roll(&mut st, now);
        if let Some(max) = self.max_budget {
            // Even a lone request must fit what is left: only what the provider actually returns may overshoot.
            let fits = st.spend_window + st.reserved + est <= max;
            let open = st.spend_window < max;
            if !(open && fits) {
                let reset = self.reset_at_ms(&st).map(|r| format!(" Resets at {}.", crate::admin::audit::iso(r))).unwrap_or_default();
                let held = if st.reserved > 1e-12 && open {
                    format!(" (+{:.6} reserved by requests in flight)", st.reserved)
                } else {
                    String::new()
                };
                return Err(format!(
                    "Budget has been exceeded! Model: {} Current spend: {:.6}{held}, Max budget: {:.6}.{reset}",
                    self.model_name, st.spend_window, max
                ));
            }
        }
        st.reserved += est;
        Ok(Reservation { ledger: self.ledger.clone(), window_s: self.budget_window_s, amount: est, open: true })
    }

    pub fn note_error(&self, msg: &str) {
        let m: String = msg.chars().filter(|c| !c.is_control()).take(200).collect();
        self.ledger.lock().unwrap().last_error = Some(m);
    }
    pub fn clear_error(&self) {
        self.ledger.lock().unwrap().last_error = None;
    }

    pub fn public_json(&self, now: u64) -> Value {
        let st = self.state_copy(now);
        let mut params = self.params.clone();
        params.insert("api_key".into(), json!(REDACTED));
        let mut info = self.info.clone();
        info.insert("id".into(), json!(self.id));
        info.insert("provider".into(), json!(self.provider.name()));
        info.insert("spend".into(), json!(st.spend_window));
        info.insert("spend_total".into(), json!(st.spend_total));
        info.insert("max_budget".into(), json!(self.max_budget));
        info.insert("budget_reset_at".into(), json!(self.reset_at_ms(&st).map(crate::admin::audit::iso)));
        info.insert("last_error".into(), json!(st.last_error));
        json!({"model_name": self.model_name, "litellm_params": params, "model_info": info})
    }

    fn row(&self) -> Row {
        let st = self.ledger.lock().unwrap();
        Row {
            id: self.id.clone(),
            model_name: self.model_name.clone(),
            params: self.params.clone(),
            info: self.info.clone(),
            key: self.key.clone(),
            created_ms: self.created_ms,
            window_start_ms: st.window_start_ms,
            spend_window: st.spend_window,
            spend_total: st.spend_total,
        }
    }
}

pub struct ApiModels {
    store: Option<Store>,
    /// Why the management API cannot work (missing or wrong secret, unreadable store). `None` when fine or not in use.
    init_error: Option<String>,
    deps: RwLock<BTreeMap<String, Arc<Dep>>>,
    /// Ledgers of deleted deployments that may still be charged by requests in flight (and are re-adopted when the same id
    /// is added again before they are written out). Dropped by `flush` once nothing references them and they are persisted.
    retired: Mutex<HashMap<String, (String, Ledger)>>,
    clock_offset_ms: AtomicI64,
    /// Serialises read-modify-write sequences of the management API (never held across an await).
    pub mgmt: Mutex<()>,
}

#[derive(Debug, PartialEq)]
pub enum PutError {
    Conflict,
    Store(String),
}

impl ApiModels {
    fn disabled(err: Option<String>) -> Self {
        ApiModels {
            store: None,
            init_error: err,
            deps: Default::default(),
            retired: Default::default(),
            clock_offset_ms: AtomicI64::new(0),
            mgmt: Mutex::new(()),
        }
    }

    /// Opens the store when the feature is in use: an admin key exists in the config, or a store file already exists.
    pub fn init(handle: &ConfigHandle) -> ApiModels {
        let cfg = handle.current();
        let dir: Option<PathBuf> = cfg
            .server
            .state_dir
            .as_ref()
            .map(PathBuf::from)
            .or_else(|| handle.meta.path.lock().unwrap().as_ref().and_then(|p| p.parent().map(|d| d.join("state"))));
        let has_admin = cfg.server.api_keys.iter().any(|k| k.admin);
        let exists = dir.as_ref().is_some_and(|d| d.join(store::DB_FILE).exists());
        if !has_admin && !exists {
            return Self::disabled(None);
        }
        let secret = cfg.server.secret_key_env.as_deref().and_then(|n| std::env::var(n).ok()).filter(|s| !s.is_empty());
        let Some(secret) = secret else {
            return Self::disabled(Some(
                "API models need a master secret: set server.secret_key_env to the name of an env var that holds it (and export it)".into(),
            ));
        };
        let store = match Store::open(dir.as_deref(), &secret) {
            Ok(s) => s,
            Err(e) => return Self::disabled(Some(e)),
        };
        let mut deps = BTreeMap::new();
        let load = store.load_models().and_then(|rows| {
            for r in rows {
                let st = DepState {
                    window_start_ms: r.window_start_ms,
                    spend_window: r.spend_window,
                    spend_total: r.spend_total,
                    ..Default::default()
                };
                match Dep::build(&r.model_name, r.params, r.info, r.key, r.created_ms, Arc::new(Mutex::new(st))) {
                    Ok(d) => {
                        deps.insert(d.id.clone(), Arc::new(d));
                    }
                    Err(e) => tracing::error!(id = %r.id, "stored API model skipped: {e}"),
                }
            }
            store.load_overlay()
        });
        let _ = store.purge_spend(crate::metrics::now_ms().saturating_sub(SPEND_RETENTION_MS));
        match load {
            Ok(ov) => cfg.overlay.set_all(ov),
            Err(e) => return Self::disabled(Some(e)),
        }
        ApiModels {
            store: Some(store),
            init_error: None,
            deps: RwLock::new(deps),
            retired: Default::default(),
            clock_offset_ms: AtomicI64::new(0),
            mgmt: Mutex::new(()),
        }
    }

    pub fn enabled(&self) -> bool {
        self.store.is_some()
    }
    pub fn init_error(&self) -> Option<&str> {
        self.init_error.as_deref()
    }

    pub fn now_ms(&self) -> u64 {
        (crate::metrics::now_ms() as i64 + self.clock_offset_ms.load(Ordering::SeqCst)).max(0) as u64
    }
    /// Test hook: move this instance's clock forward (budget windows).
    pub fn advance_clock(&self, ms: u64) {
        self.clock_offset_ms.fetch_add(ms as i64, Ordering::SeqCst);
    }

    pub fn lookup(&self, model_name: &str) -> Vec<Arc<Dep>> {
        self.deps.read().unwrap().values().filter(|d| d.model_name == model_name).cloned().collect()
    }
    pub fn get(&self, id: &str) -> Option<Arc<Dep>> {
        self.deps.read().unwrap().get(id).cloned()
    }
    pub fn list(&self) -> Vec<Arc<Dep>> {
        let mut v: Vec<Arc<Dep>> = self.deps.read().unwrap().values().cloned().collect();
        v.sort_by(|a, b| (&a.model_name, &a.id).cmp(&(&b.model_name, &b.id)));
        v
    }

    /// The ledger a deployment with this id must use: the live tombstone of a recently deleted deployment (in-memory, may hold
    /// unflushed spend), else the persisted history (within `SPEND_RETENTION_MS`), else a fresh one. Call under `mgmt`.
    pub fn ledger_for(&self, id: &str, name: &str, now: u64) -> Ledger {
        if let Some((_, l)) = self.retired.lock().unwrap().get(id) {
            return l.clone();
        }
        let hist =
            self.store.as_ref().and_then(|s| s.load_spend(id, crate::metrics::now_ms().saturating_sub(SPEND_RETENTION_MS)).ok().flatten());
        let _ = name;
        let st = match hist {
            Some((ws, sw, tot)) => DepState { window_start_ms: ws, spend_window: sw, spend_total: tot, dirty: true, ..Default::default() },
            None => DepState { window_start_ms: now, dirty: true, ..Default::default() },
        };
        Arc::new(Mutex::new(st))
    }

    /// The id of the single recently deleted deployment called `name`, when a new one is created without an explicit id: the
    /// spend history carries over a delete-and-re-add of the same name. `None` when there is none or it is ambiguous.
    pub fn reusable_id(&self, name: &str) -> Option<String> {
        let store = self.store.as_ref()?;
        let ids = store.tombstones_named(name, crate::metrics::now_ms().saturating_sub(SPEND_RETENTION_MS)).ok()?;
        (ids.len() == 1 && self.get(&ids[0]).is_none()).then(|| ids[0].clone())
    }

    pub fn insert(&self, d: Dep) -> Result<Arc<Dep>, PutError> {
        let store = self.store.as_ref().ok_or_else(|| PutError::Store("API models are not enabled".into()))?;
        let mut g = self.deps.write().unwrap();
        if g.contains_key(&d.id) {
            return Err(PutError::Conflict);
        }
        store.put_model(&d.row(), false).map_err(PutError::Store)?;
        self.retired.lock().unwrap().remove(&d.id);
        let d = Arc::new(d);
        g.insert(d.id.clone(), d.clone());
        Ok(d)
    }

    /// Replace an existing deployment (partial update). The revision shares the old one's ledger (`Dep::build` is given
    /// `old.ledger()`), and the store write touches only the editable columns, never the spend.
    pub fn replace(&self, d: Dep) -> Result<Arc<Dep>, PutError> {
        let store = self.store.as_ref().ok_or_else(|| PutError::Store("API models are not enabled".into()))?;
        let mut g = self.deps.write().unwrap();
        store.put_model(&d.row(), true).map_err(PutError::Store)?;
        let d = Arc::new(d);
        g.insert(d.id.clone(), d.clone());
        Ok(d)
    }

    pub fn remove(&self, id: &str) -> Result<bool, String> {
        let store = self.store.as_ref().ok_or("API models are not enabled")?;
        let mut g = self.deps.write().unwrap();
        let Some(d) = g.get(id).cloned() else { return Ok(false) };
        let (ws, sw, tot) = {
            let mut st = d.ledger.lock().unwrap();
            roll(d.budget_window_s, &mut st, self.now_ms());
            st.dirty = false;
            (st.window_start_ms, st.spend_window, st.spend_total)
        };
        // the spend history stays (tombstoned, purged after SPEND_RETENTION_MS); only the editable record goes
        if let Err(e) = store.delete_model(id, &d.model_name, crate::metrics::now_ms(), (ws, sw, tot)) {
            d.ledger.lock().unwrap().dirty = true;
            return Err(e);
        }
        g.remove(id);
        self.retired.lock().unwrap().insert(id.to_string(), (d.model_name.clone(), d.ledger.clone()));
        Ok(true)
    }

    fn drop_overlay(&self, cfg: &Config, k: &crate::config::ApiKey) -> bool {
        let Some(hash) = key_hash(k) else { return false };
        let had = cfg.overlay.remove(&hash);
        if let Some(store) = &self.store {
            if let Err(e) = store.delete_overlay(&hash) {
                tracing::error!("API model store error while dropping an overlay: {e}");
            }
        }
        if had {
            tracing::warn!(key = %k.name, "key overlay dropped: allowed_aliases, public or admin changed in the config file");
        }
        had
    }

    /// Drop the persisted `/key/update` overlay of every key whose `allowed_aliases` differ between two config snapshots (or
    /// that is new), so a restriction written in the file cannot be silently overridden. Returns the names of the keys affected.
    pub fn drop_stale_overlays(&self, old: &Config, new: &Config) -> Vec<String> {
        let _g = self.mgmt.lock().unwrap(); // serialise with `/key/update`
        let mut dropped = Vec::new();
        for k in &new.server.api_keys {
            // A change of `public` or `admin` also voids the overlay: it was granted under the old trust level.
            let same = old
                .server
                .api_keys
                .iter()
                .any(|o| o.name == k.name && o.allowed_aliases == k.allowed_aliases && o.public == k.public && o.admin == k.admin);
            if !same && self.drop_overlay(new, k) {
                dropped.push(k.name.clone());
            }
        }
        // a key removed from the file must not leave its overlay behind (SQLite row + in-memory entry)
        for o in &old.server.api_keys {
            if !new.server.api_keys.iter().any(|k| k.name == o.name) && self.drop_overlay(new, o) {
                dropped.push(o.name.clone());
            }
        }
        dropped
    }

    /// An explicit edit of one key's `allowed_aliases` in the file always supersedes its runtime overlay.
    pub fn drop_overlay_of(&self, cfg: &Config, name: &str) -> bool {
        let _g = self.mgmt.lock().unwrap();
        cfg.server.api_keys.iter().find(|k| k.name == name).is_some_and(|k| self.drop_overlay(cfg, k))
    }

    pub fn put_overlay(&self, hash: &str, models: &[String]) -> Result<(), String> {
        self.store.as_ref().ok_or("API models are not enabled")?.put_overlay(hash, models)
    }

    /// Write the spend of every deployment that changed since the last flush (batched; also called on shutdown). Includes the
    /// tombstones of deleted deployments until no request references them any more.
    pub fn flush(&self) {
        let Some(store) = &self.store else { return };
        let mut all: Vec<(String, String, Ledger)> =
            self.list().iter().map(|d| (d.id.clone(), d.model_name.clone(), d.ledger.clone())).collect();
        all.extend(self.retired.lock().unwrap().iter().map(|(id, (n, l))| (id.clone(), n.clone(), l.clone())));
        let mut rows = Vec::new();
        let mut touched = Vec::new();
        for (id, name, l) in &all {
            let mut st = l.lock().unwrap();
            if st.dirty {
                rows.push((id.clone(), name.clone(), st.window_start_ms, st.spend_window, st.spend_total));
                st.dirty = false;
                touched.push(l.clone());
            }
        }
        if !rows.is_empty() {
            if let Err(e) = store.save_spend(&rows) {
                tracing::warn!("API model spend flush failed (will retry): {e}");
                for l in touched {
                    l.lock().unwrap().dirty = true;
                }
                return;
            }
        }
        // a tombstone nobody references (besides `all` and the map itself) and that is persisted can go
        drop(all);
        self.retired.lock().unwrap().retain(|_, (_, l)| Arc::strong_count(l) > 1 || l.lock().unwrap().dirty);
        let _ = store.purge_spend(crate::metrics::now_ms().saturating_sub(SPEND_RETENTION_MS));
    }

    pub fn spawn_flusher(self: &Arc<Self>) {
        if !self.enabled() || tokio::runtime::Handle::try_current().is_err() {
            return;
        }
        let weak = Arc::downgrade(self);
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(std::time::Duration::from_secs(5)).await;
                let Some(a) = weak.upgrade() else { break };
                // SQLite is synchronous: keep it off the async workers
                let _ = tokio::task::spawn_blocking(move || a.flush()).await;
            }
        });
    }

    /// `vram_router_api_spend_usd{model}`: total recorded spend per model name.
    pub fn render_metrics(&self, out: &mut String) {
        use std::fmt::Write;
        if !self.enabled() {
            return;
        }
        let mut by: BTreeMap<String, f64> = BTreeMap::new();
        for d in self.list() {
            *by.entry(d.model_name.clone()).or_default() += d.ledger.lock().unwrap().spend_total;
        }
        let _ = writeln!(
            out,
            "# HELP vram_router_api_spend_usd Recorded spend of API models (USD, since creation).\n# TYPE vram_router_api_spend_usd gauge"
        );
        for (m, v) in by {
            let m = m.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n");
            let _ = writeln!(out, "vram_router_api_spend_usd{{model=\"{m}\"}} {v}");
        }
    }
}

/// sha256 (hex) of a configured key, from `key_sha256` or the current value of `key_env`.
pub fn key_hash(k: &crate::config::ApiKey) -> Option<String> {
    use sha2::{Digest, Sha256};
    if let Some(h) = &k.key_sha256 {
        return Some(h.to_ascii_lowercase());
    }
    let v = k.key_env.as_ref().and_then(|e| std::env::var(e).ok()).filter(|v| !v.is_empty())?;
    Some(hex::encode(Sha256::digest(v.as_bytes())))
}

/// Effective allowed list of a config key: the runtime overlay wins over the file.
///
/// A `public` key never has a wildcard, and a runtime overlay can only narrow its file list (the intersection is used), so a
/// stale or hostile overlay cannot widen what the Internet edge may call.
pub fn effective_models(cfg: &Config, key: &crate::config::ApiKey, hash: &str) -> Vec<String> {
    let file = &key.allowed_aliases;
    match (cfg.overlay.get(hash), key.public) {
        (Some(o), true) => o.into_iter().filter(|m| m != "*" && file.contains(m)).collect(),
        (Some(o), false) => o,
        (None, true) => file.iter().filter(|m| *m != "*").cloned().collect(),
        (None, false) => file.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn durations() {
        assert_eq!(parse_duration("30d"), Some(30 * 86400));
        assert_eq!(parse_duration("24h"), Some(86400));
        assert_eq!(parse_duration("1mo"), Some(30 * 86400));
        assert_eq!(parse_duration("0d"), None);
        assert_eq!(parse_duration("d"), None);
        assert_eq!(parse_duration("5x"), None);
        assert_eq!(parse_duration("5"), None);
        assert_eq!(parse_duration("366d"), Some(366 * 86400));
        assert_eq!(parse_duration("367d"), None);
        assert_eq!(parse_duration("13mo"), None);
        assert_eq!(parse_duration("20000000000000000s"), None, "would overflow milliseconds");
        assert_eq!(parse_duration("99999999999999999999999d"), None);
    }

    #[test]
    fn cost_math() {
        let p = Prices { input: 1e-6, output: 2e-6, cache_read: Some(1e-7), cache_creation: Some(1.25e-6) };
        let u = json!({"prompt_tokens": 1000, "completion_tokens": 100, "prompt_tokens_details": {"cached_tokens": 400}, "cache_creation_input_tokens": 100});
        // plain = 1000-400-100 = 500
        let want = 400.0 * 1e-7 + 100.0 * 1.25e-6 + 500.0 * 1e-6 + 100.0 * 2e-6;
        assert!((cost_usd(&p, &u) - want).abs() < 1e-12);
        // without cache prices every prompt token is ordinary input
        let q = Prices { input: 1e-6, output: 2e-6, ..Default::default() };
        assert!((cost_usd(&q, &u) - (1000.0 * 1e-6 + 100.0 * 2e-6)).abs() < 1e-12);
        assert_eq!(cost_usd(&q, &json!({})), 0.0);
        // Responses-API naming
        assert!((cost_usd(&q, &json!({"input_tokens": 10, "output_tokens": 5})) - (10e-6 + 10e-6)).abs() < 1e-12);
    }

    #[test]
    fn anthropic_cache_usage_is_priced_once() {
        // Anthropic reports input_tokens EXCLUDING cache tokens; map_usage makes prompt_tokens inclusive.
        let a = json!({"input_tokens": 100, "cache_read_input_tokens": 700, "cache_creation_input_tokens": 200, "output_tokens": 50});
        let u = crate::providers::anthropic::map_usage(&a);
        assert_eq!(u["prompt_tokens"], 1000);
        let p = Prices { input: 3e-6, output: 15e-6, cache_read: Some(0.3e-6), cache_creation: Some(3.75e-6) };
        let want = 100.0 * 3e-6 + 700.0 * 0.3e-6 + 200.0 * 3.75e-6 + 50.0 * 15e-6;
        assert!((cost_usd(&p, &u) - want).abs() < 1e-12, "{} vs {want}", cost_usd(&p, &u));
        // without cache prices every token (100 + 700 + 200) is billed as ordinary input
        let q = Prices { input: 3e-6, output: 15e-6, ..Default::default() };
        assert!((cost_usd(&q, &u) - (1000.0 * 3e-6 + 50.0 * 15e-6)).abs() < 1e-12);
    }
}
