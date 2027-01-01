//! Structured, comment-preserving config edits (ARCHITECTURE §18): aliases, models and API keys.
//!
//! Every endpoint edits the active config text with `toml_edit` (comments, key order and formatting of everything it does
//! not touch survive), then goes through the normal validate -> diff -> backup -> atomic write -> reload path under the
//! reload lock (`Scheduler::edit_text`). `?dry_run=1` stops after validation and returns the validator report with the diff
//! of the would-be config, which is what the UI shows before the user confirms. A rejected edit leaves the old file and the
//! active config untouched. Secrets are never read, shown or written here: model `env` values whose names look like
//! secrets are redacted on read and refused on write, and API keys are stored as sha256 only.
use super::config_api::reload_err;
use super::{Admin, audit, jerr};
use crate::config::Config;
use crate::scheduler::reload::{EditOutcome, ReloadError};
use axum::Json;
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use toml_edit::{Array, ArrayOfTables, DocumentMut, InlineTable, Item, Table, TableLike};

type Q = Query<HashMap<String, String>>;

/// Placeholder shown instead of values of secret-looking `env` entries; sending it back keeps the stored value.
pub const REDACTED: &str = "<redacted>";

fn bad(msg: impl ToString) -> ReloadError {
    ReloadError::Invalid(vec![msg.to_string()])
}

fn is_dry(q: &HashMap<String, String>) -> bool {
    q.get("dry_run").is_some_and(|v| matches!(v.as_str(), "1" | "true" | "yes"))
}

/// Does an env var name look like it holds a secret? Such values are never shown nor edited through the API.
pub fn secret_name(k: &str) -> bool {
    let u = k.to_ascii_uppercase();
    ["KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL", "AUTH"].iter().any(|w| u.contains(w))
}

fn valid_name(n: &str, what: &str) -> Result<(), ReloadError> {
    if n.is_empty() || n.len() > 128 || n.chars().any(|c| c.is_control() || c == '"' || c == '\\') {
        return Err(bad(format!("invalid {what} name")));
    }
    Ok(())
}

// ---- JSON <-> toml_edit -------------------------------------------------------------------------------------------------

fn to_value(v: &Value) -> Result<toml_edit::Value, ReloadError> {
    Ok(match v {
        Value::Null => return Err(bad("null is not representable in TOML")),
        Value::Bool(b) => (*b).into(),
        Value::Number(n) => match n.as_i64() {
            Some(i) => i.into(),
            None => n.as_f64().ok_or_else(|| bad("number out of range"))?.into(),
        },
        Value::String(s) => s.as_str().into(),
        Value::Array(a) => {
            let mut arr = Array::new();
            for x in a {
                arr.push(to_value(x)?);
            }
            toml_edit::Value::Array(arr)
        }
        Value::Object(o) => {
            let mut t = InlineTable::new();
            for (k, x) in o {
                t.insert(k, to_value(x)?);
            }
            toml_edit::Value::InlineTable(t)
        }
    })
}

fn item_json(it: &Item) -> Option<Value> {
    let mut v = it.clone().into_value().ok()?;
    v.decor_mut().clear();
    let t: toml::Table = toml::from_str(&format!("v = {v}")).ok()?;
    serde_json::to_value(t.get("v")?).ok()
}

/// Set `key` to `new`, in place: the key keeps its comments and position, the value keeps its trailing comment, and nothing
/// is rewritten when the value is already semantically equal.
fn set_json(t: &mut dyn TableLike, key: &str, new: &Value) -> Result<(), ReloadError> {
    if let Some(old) = t.get_mut(key) {
        if item_json(old).as_ref() == Some(new) {
            return Ok(());
        }
        // Tables and objects merge recursively so `[x.sub]` sections and their comments survive.
        if let (Some(sub), Value::Object(o)) = (old.as_table_like_mut(), new) {
            return merge_map(sub, o);
        }
        let mut v = to_value(new)?;
        if let Some(ov) = old.as_value() {
            *v.decor_mut() = ov.decor().clone();
        }
        *old = Item::Value(v);
        return Ok(());
    }
    t.insert(key, Item::Value(to_value(new)?));
    Ok(())
}

/// Make table `t` equal to `m`, touching only what differs.
fn merge_map(t: &mut dyn TableLike, m: &Map<String, Value>) -> Result<(), ReloadError> {
    let stale: Vec<String> = t.iter().map(|(k, _)| k.to_string()).filter(|k| !m.contains_key(k)).collect();
    for k in stale {
        t.remove(&k);
    }
    for (k, v) in m {
        set_json(t, k, v)?;
    }
    Ok(())
}

fn parse_doc(base: &str) -> Result<DocumentMut, ReloadError> {
    base.parse::<DocumentMut>().map_err(|e| ReloadError::Io(super::config_api::scrub(&format!("active config is not editable: {e}"))))
}

fn section<'a>(doc: &'a mut DocumentMut, name: &str) -> Result<&'a mut dyn TableLike, ReloadError> {
    if doc.get(name).is_none() {
        let mut t = Table::new();
        t.set_implicit(true);
        doc.insert(name, Item::Table(t));
    }
    doc.get_mut(name).and_then(Item::as_table_like_mut).ok_or_else(|| bad(format!("`{name}` is not a table in the config file")))
}

fn entry<'a>(doc: &'a mut DocumentMut, sec: &str, name: &str) -> Result<Option<&'a mut dyn TableLike>, ReloadError> {
    Ok(section(doc, sec)?.get_mut(name).and_then(Item::as_table_like_mut))
}

/// Run an edit through the reload path and shape the response; audits applied and rejected edits (not dry runs).
#[allow(clippy::too_many_arguments)]
async fn run(
    a: &Admin,
    h: &HeaderMap,
    dry: bool,
    action: &str,
    subject: &str,
    extra: Option<(&str, Value)>,
    f: impl FnOnce(&mut DocumentMut) -> Result<(), ReloadError>,
) -> Response {
    let before = a.st.cfg.current();
    let res =
        a.st.sched
            .edit_text(
                |base| {
                    let mut doc = parse_doc(base)?;
                    f(&mut doc)?;
                    Ok(doc.to_string())
                },
                dry,
            )
            .await;
    let who = audit::actor(h);
    match res {
        Ok(EditOutcome::Preview(v)) => {
            let mut j = serde_json::to_value(v).unwrap_or(Value::Null);
            j["dry_run"] = json!(true);
            Json(j).into_response()
        }
        Ok(EditOutcome::Applied(rep)) => {
            super::config_api::reconcile_overlays(a, &before, &who);
            audit::record(a, &who, action, &format!("{subject}: {}", rep.diff.summary()), "applied");
            let mut j = serde_json::to_value(&rep).unwrap_or(Value::Null);
            j["dry_run"] = json!(false);
            if let Some((k, v)) = extra {
                j[k] = v;
            }
            Json(j).into_response()
        }
        Err(e) => {
            let e = match e {
                ReloadError::Invalid(v) => ReloadError::Invalid(super::config_api::scrub_all(&v)),
                o => o,
            };
            if !dry {
                audit::record(a, &who, action, subject, &format!("rejected: {e}"));
            }
            reload_err(e)
        }
    }
}

// ---- aliases ---------------------------------------------------------------------------------------------------------------

/// Same shape as `GET /admin/api/aliases` entries, so a GET round-trips into a PUT.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct AliasBody {
    #[serde(default)]
    name: Option<String>,
    strategy: String,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    targets: Vec<String>,
    #[serde(default)]
    fallbacks: Vec<String>,
    #[serde(default)]
    preferred: Option<String>,
    #[serde(default)]
    defaults: Option<Map<String, Value>>,
    #[serde(default)]
    defaults_profile: Option<String>,
    #[serde(default)]
    overflow_context_tokens: Option<u64>,
    #[serde(default)]
    queue_timeout_ms: Option<u64>,
    #[serde(default)]
    vision_target: Option<String>,
    #[serde(default)]
    swap_wait_ms: Option<u64>,
}

const ALIAS_KEYS: &[&str] = &[
    "strategy",
    "mode",
    "fallback",
    "defaults_profile",
    "candidates",
    "preferred",
    "target",
    "fallbacks",
    "primary",
    "overflow_target",
    "overflow_context_tokens",
    "queue_timeout_ms",
    "vision_target",
    "swap_wait_ms",
    "defaults",
];

fn strs(v: &[String]) -> Value {
    json!(v)
}

/// The TOML keys an alias body stands for, per strategy. Keys of other strategies are removed from the table.
fn alias_fields(b: &AliasBody) -> Result<Vec<(&'static str, Value)>, ReloadError> {
    let one = |v: &[String], what: &str| v.first().cloned().ok_or_else(|| bad(format!("{what} is required")));
    let mut f: Vec<(&'static str, Value)> = vec![("strategy", json!(b.strategy))];
    match b.strategy.as_str() {
        "active" => {
            f.push(("fallback", json!(one(&b.fallbacks, "fallbacks[0] (the fallback model)")?)));
            if let Some(m) = &b.mode {
                if !matches!(m.as_str(), "hot" | "ride") {
                    return Err(bad("mode must be hot or ride"));
                }
                f.push(("mode", json!(m)));
            }
            if let Some(p) = &b.defaults_profile {
                f.push(("defaults_profile", json!(p)));
            }
            if let Some(t) = &b.vision_target {
                f.push(("vision_target", json!(t)));
            }
            if let Some(n) = b.swap_wait_ms {
                f.push(("swap_wait_ms", json!(n)));
            }
        }
        "affinity" => {
            f.push(("candidates", strs(&b.targets)));
            f.push(("preferred", json!(b.preferred.clone().ok_or_else(|| bad("preferred is required"))?)));
        }
        "pinned" => {
            f.push(("target", json!(one(&b.targets, "targets[0]")?)));
            if !b.fallbacks.is_empty() {
                f.push(("fallbacks", strs(&b.fallbacks)));
            }
        }
        "spillover" => {
            f.push(("primary", json!(one(&b.targets, "targets[0] (the primary)")?)));
            f.push(("overflow_target", json!(one(&b.fallbacks, "fallbacks[0] (the overflow target)")?)));
            if let Some(n) = b.overflow_context_tokens {
                f.push(("overflow_context_tokens", json!(n)));
            }
            if let Some(n) = b.queue_timeout_ms {
                f.push(("queue_timeout_ms", json!(n)));
            }
        }
        o => return Err(bad(format!("unknown strategy {o}: expected active, affinity, pinned or spillover"))),
    }
    if let Some(d) = &b.defaults {
        if !d.is_empty() {
            f.push(("defaults", Value::Object(d.clone())));
        }
    }
    Ok(f)
}

pub(super) async fn put_alias(
    State(a): State<Admin>,
    h: HeaderMap,
    Path(name): Path<String>,
    Query(q): Q,
    Json(b): Json<AliasBody>,
) -> Response {
    if let Err(e) = valid_name(&name, "alias") {
        return reload_err(e);
    }
    if b.name.as_ref().is_some_and(|n| *n != name) {
        return jerr(StatusCode::BAD_REQUEST, "body `name` differs from the alias in the path");
    }
    let fields = match alias_fields(&b) {
        Ok(f) => f,
        Err(e) => return reload_err(e),
    };
    run(&a, &h, is_dry(&q), "alias.put", &format!("alias {name}"), None, move |doc| {
        let aliases = section(doc, "aliases")?;
        if aliases.get(&name).is_none() {
            aliases.insert(&name, Item::Table(Table::new()));
        }
        let t = aliases
            .get_mut(&name)
            .and_then(Item::as_table_like_mut)
            .ok_or_else(|| bad(format!("aliases.{name} is not a table in the config file")))?;
        let keep: Vec<&str> = fields.iter().map(|(k, _)| *k).collect();
        for k in ALIAS_KEYS.iter().filter(|k| !keep.contains(k)) {
            t.remove(k);
        }
        for (k, v) in &fields {
            set_json(t, k, v)?;
        }
        Ok(())
    })
    .await
}

pub(super) async fn delete_alias(State(a): State<Admin>, h: HeaderMap, Path(name): Path<String>, Query(q): Q) -> Response {
    run(&a, &h, is_dry(&q), "alias.delete", &format!("alias {name}"), None, move |doc| {
        let aliases = section(doc, "aliases")?;
        aliases.remove(&name).map(|_| ()).ok_or_else(|| ReloadError::NotFound(format!("unknown alias {name}")))
    })
    .await
}

// ---- models ----------------------------------------------------------------------------------------------------------------

/// Editable subset of a model. Absent key = unchanged, `null` = remove the key (back to its default).
const MODEL_FIELDS: &[&str] = &[
    "capabilities",
    "max_concurrency",
    "rideable",
    "ttl_idle_s",
    "ride_refreshes_ttl",
    "park",
    "park_verified",
    "listed",
    "min_free_mib",
    "reserved_vram_mib",
    "host_ram_mib",
    "profiles",
    "depends_on",
    "upstream_model",
    "args",
    "env",
];

fn check_model_field(k: &str, v: &Value) -> Result<(), ReloadError> {
    let str_list = |v: &Value| v.as_array().is_some_and(|a| a.iter().all(Value::is_string));
    let ok = match k {
        "capabilities" | "depends_on" | "args" => str_list(v),
        "max_concurrency" => v.as_u64().is_some_and(|n| (1..=u32::MAX as u64).contains(&n)),
        "ttl_idle_s" | "host_ram_mib" => v.is_u64(),
        "rideable" | "park_verified" | "listed" | "ride_refreshes_ttl" => v.is_boolean(),
        "park" => v.as_str().is_some_and(|s| matches!(s, "sleep" | "unload" | "checkpoint" | "stop")),
        "min_free_mib" | "reserved_vram_mib" => v.as_object().is_some_and(|o| o.values().all(Value::is_u64)),
        "profiles" => v.as_object().is_some_and(|o| o.values().all(Value::is_object)),
        "upstream_model" => v.as_str().is_some_and(|s| !s.is_empty()),
        "env" => v.as_object().is_some_and(|o| o.values().all(Value::is_string)),
        _ => false,
    };
    if ok { Ok(()) } else { Err(bad(format!("invalid value for `{k}`"))) }
}

/// Resolve the requested `env` against the stored one: `<redacted>` keeps the stored value, and a secret-looking name may
/// not receive a new value through this API.
fn resolve_env(want: &Map<String, Value>, current: Option<Value>) -> Result<Value, ReloadError> {
    let cur = current.and_then(|v| v.as_object().cloned()).unwrap_or_default();
    let mut out = Map::new();
    for (k, v) in want {
        let s = v.as_str().unwrap_or_default();
        if s == REDACTED {
            let old = cur.get(k).ok_or_else(|| bad(format!("env {k}: nothing stored to keep")))?;
            out.insert(k.clone(), old.clone());
        } else if secret_name(k) && cur.get(k) != Some(v) {
            return Err(bad(format!("env {k} looks like a secret: edit it in the config file text, not through the structured editor")));
        } else {
            out.insert(k.clone(), v.clone());
        }
    }
    Ok(Value::Object(out))
}

pub(super) async fn put_model(
    State(a): State<Admin>,
    h: HeaderMap,
    Path(name): Path<String>,
    Query(q): Q,
    Json(body): Json<Map<String, Value>>,
) -> Response {
    for (k, v) in &body {
        if !MODEL_FIELDS.contains(&k.as_str()) {
            return reload_err(bad(format!("`{k}` is not editable here (editable: {})", MODEL_FIELDS.join(", "))));
        }
        if !v.is_null() {
            if let Err(e) = check_model_field(k, v) {
                return reload_err(e);
            }
        }
    }
    run(&a, &h, is_dry(&q), "model.put", &format!("model {name}"), None, move |doc| {
        let t = entry(doc, "models", &name)?
            .ok_or_else(|| ReloadError::NotFound(format!("unknown model {name} (only existing models can be edited)")))?;
        for (k, v) in &body {
            if v.is_null() {
                if k == "upstream_model" {
                    return Err(bad("upstream_model cannot be removed"));
                }
                t.remove(k);
            } else if k == "env" {
                let cur = t.get("env").and_then(item_json);
                let resolved = resolve_env(v.as_object().unwrap(), cur)?;
                set_json(t, k, &resolved)?;
            } else {
                set_json(t, k, v)?;
            }
        }
        Ok(())
    })
    .await
}

pub(super) async fn delete_model(State(a): State<Admin>, h: HeaderMap, Path(name): Path<String>, Query(q): Q) -> Response {
    run(&a, &h, is_dry(&q), "model.delete", &format!("model {name}"), None, move |doc| {
        let models = section(doc, "models")?;
        models.remove(&name).map(|_| ()).ok_or_else(|| ReloadError::NotFound(format!("unknown model {name}")))
    })
    .await
}

// ---- API keys --------------------------------------------------------------------------------------------------------------

/// `server.api_keys` can be `[[server.api_keys]]` or an inline array of tables; both are handled.
fn keys_item(doc: &mut DocumentMut) -> Result<&mut Item, ReloadError> {
    let server = section(doc, "server")?;
    if server.get("api_keys").is_none() {
        server.insert("api_keys", Item::ArrayOfTables(ArrayOfTables::new()));
    }
    server.get_mut("api_keys").ok_or_else(|| bad("server.api_keys is missing"))
}

fn key_len(it: &Item) -> usize {
    match it {
        Item::ArrayOfTables(a) => a.len(),
        Item::Value(toml_edit::Value::Array(a)) => a.len(),
        _ => 0,
    }
}

fn key_at(it: &mut Item, i: usize) -> Option<&mut dyn TableLike> {
    match it {
        Item::ArrayOfTables(a) => a.get_mut(i).map(|t| t as &mut dyn TableLike),
        Item::Value(toml_edit::Value::Array(a)) => a.get_mut(i).and_then(|v| v.as_inline_table_mut()).map(|t| t as &mut dyn TableLike),
        _ => None,
    }
}

fn key_index(it: &mut Item, name: &str) -> Option<usize> {
    (0..key_len(it)).find(|&i| key_at(it, i).and_then(|t| t.get("name").and_then(|n| n.as_str()).map(|n| n == name)).unwrap_or(false))
}

/// Names an allowed list may use besides config aliases/models: API model names and their access groups (what `/v1` requests
/// are authorized against, see `gateway::authorize_groups`).
fn api_names(a: &Admin) -> Vec<String> {
    a.st.api.list().iter().flat_map(|d| std::iter::once(d.model_name.clone()).chain(d.access_groups.iter().cloned())).collect()
}

fn check_allowed(text: &str, allowed: &[String], api: &[String]) -> Result<(), ReloadError> {
    let cfg = Config::parse(text).map_err(|e| bad(format!("parse error: {e}")))?;
    for al in allowed {
        if al != "*" && !cfg.aliases.contains_key(al) && !cfg.models.contains_key(al) && !api.contains(al) {
            return Err(bad(format!("allowed_aliases: unknown alias or model {al}")));
        }
    }
    Ok(())
}

fn valid_key_name(n: &str) -> Result<(), ReloadError> {
    if n.is_empty() || n.len() > 64 || !n.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-')) {
        return Err(bad("key name must be 1-64 characters of A-Z a-z 0-9 _ . -"));
    }
    Ok(())
}

fn random_key() -> std::io::Result<String> {
    use std::io::Read;
    let mut b = [0u8; 32];
    std::fs::File::open("/dev/urandom")?.read_exact(&mut b)?;
    Ok(format!("sk-{}", hex::encode(b)))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct KeyCreate {
    name: String,
    #[serde(default)]
    allowed_aliases: Vec<String>,
    /// Usable through the public edge (`X-Edge: public`); needs explicit aliases (no `*`).
    #[serde(default)]
    public: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct KeyUpdate {
    allowed_aliases: Vec<String>,
    /// Absent = unchanged.
    #[serde(default)]
    public: Option<bool>,
}

/// A public key must name its aliases explicitly (the router also ignores `*` on the edge, but the config says what it means).
fn check_public(public: bool, allowed: &[String]) -> Result<(), ReloadError> {
    if public && allowed.iter().any(|a| a == "*") {
        return Err(bad("a public key needs explicit allowed_aliases (no \"*\")"));
    }
    Ok(())
}

/// Generates a key, stores ONLY its sha256 in the config and returns the plaintext in this one response. Nothing else keeps it.
pub(super) async fn create_key(State(a): State<Admin>, h: HeaderMap, Query(q): Q, Json(b): Json<KeyCreate>) -> Response {
    if let Err(e) = valid_key_name(&b.name) {
        return reload_err(e);
    }
    let dry = is_dry(&q);
    let plain = match random_key() {
        Ok(k) => k,
        Err(e) => return jerr(StatusCode::INTERNAL_SERVER_ERROR, format!("no randomness source: {e}")),
    };
    let hash = hex::encode(Sha256::digest(plain.as_bytes()));
    let (name, allowed, api, public) = (b.name.clone(), b.allowed_aliases.clone(), api_names(&a), b.public);
    let subject = format!("key {name} (allowed_aliases: {}{})", allowed.join(","), if public { "; public" } else { "" });
    let extra = (!dry).then(|| ("key", json!(plain)));
    run(&a, &h, dry, "key.create", &subject, extra, move |doc| {
        let item = keys_item(doc)?;
        if key_index(item, &name).is_some() {
            return Err(bad(format!("a key named {name} already exists")));
        }
        check_public(public, &allowed)?;
        let mut aliases = Array::new();
        for s in &allowed {
            aliases.push(s.as_str());
        }
        match item {
            Item::ArrayOfTables(aot) => {
                let mut t = Table::new();
                t.insert("name", toml_edit::value(name.as_str()));
                t.insert("key_sha256", toml_edit::value(hash.as_str()));
                t.insert("allowed_aliases", toml_edit::value(aliases));
                if public {
                    t.insert("public", toml_edit::value(true));
                }
                aot.push(t);
            }
            Item::Value(toml_edit::Value::Array(arr)) => {
                let mut t = InlineTable::new();
                t.insert("name", name.as_str().into());
                t.insert("key_sha256", hash.as_str().into());
                t.insert("allowed_aliases", toml_edit::Value::Array(aliases));
                if public {
                    t.insert("public", true.into());
                }
                arr.push(toml_edit::Value::InlineTable(t));
            }
            _ => return Err(bad("server.api_keys is not an array of tables")),
        }
        check_allowed(&doc.to_string(), &allowed, &api)
    })
    .await
}

pub(super) async fn update_key(
    State(a): State<Admin>,
    h: HeaderMap,
    Path(name): Path<String>,
    Query(q): Q,
    Json(b): Json<KeyUpdate>,
) -> Response {
    let (allowed, api, public) = (b.allowed_aliases, api_names(&a), b.public);
    let subject =
        format!("key {name} (allowed_aliases: {}{})", allowed.join(","), public.map(|p| format!("; public={p}")).unwrap_or_default());
    let (dry, n2) = (is_dry(&q), name.clone());
    let r = run(&a, &h, dry, "key.update", &subject, None, move |doc| {
        let item = keys_item(doc)?;
        let i = key_index(item, &name).ok_or_else(|| ReloadError::NotFound(format!("unknown key {name}")))?;
        let t = key_at(item, i).ok_or_else(|| bad("malformed key entry"))?;
        set_json(t, "allowed_aliases", &json!(allowed))?;
        if let Some(p) = public {
            set_json(t, "public", &json!(p))?;
        }
        // The effective flag after this edit (an absent field keeps the file's value).
        let eff = t.get("public").and_then(|v| v.as_bool()).unwrap_or(false);
        if eff && t.get("admin").and_then(|v| v.as_bool()).unwrap_or(false) {
            return Err(bad("a public key cannot be an admin key"));
        }
        check_public(eff, &allowed)?;
        check_allowed(&doc.to_string(), &allowed, &api)
    })
    .await;
    if !dry && r.status().is_success() && a.st.api.drop_overlay_of(&a.st.cfg.current(), &n2) {
        audit::record(&a, &audit::actor(&h), "key.overlay_dropped", &n2, "allowed_aliases edited in the config file");
    }
    r
}

pub(super) async fn delete_key(State(a): State<Admin>, h: HeaderMap, Path(name): Path<String>, Query(q): Q) -> Response {
    let dry = is_dry(&q);
    let n2 = name.clone();
    let r = run(&a, &h, dry, "key.delete", &format!("key {name}"), None, move |doc| {
        let item = keys_item(doc)?;
        let i = key_index(item, &name).ok_or_else(|| ReloadError::NotFound(format!("unknown key {name}")))?;
        match item {
            Item::ArrayOfTables(aot) => aot.remove(i),
            Item::Value(toml_edit::Value::Array(arr)) => {
                arr.remove(i);
            }
            _ => {}
        }
        Ok(())
    })
    .await;
    if !dry && r.status().is_success() {
        crate::events::key_forget(&n2);
    }
    r
}

/// `GET /admin/api/keys`: names, kind and allowed aliases of the ACTIVE config plus in-memory last-seen. Never a secret.
pub(super) async fn list_keys(State(a): State<Admin>) -> Json<Value> {
    let cfg = a.st.cfg.current();
    let keys: Vec<Value> = cfg
        .server
        .api_keys
        .iter()
        .map(|k| {
            let kind = match (k.key_env.is_some(), k.key_sha256.is_some()) {
                (true, true) => "env+sha256",
                (true, false) => "env",
                (false, true) => "sha256",
                _ => "none",
            };
            // The EFFECTIVE list (a `/key/update` overlay wins over the file), with a marker when an overlay is active.
            let overlay = crate::apimodels::key_hash(k).and_then(|h| cfg.overlay.get(&h));
            let mut j = json!({"name": k.name, "kind": kind, "public": k.public, "admin": k.admin, "allowed_aliases": overlay.clone().unwrap_or_else(|| k.allowed_aliases.clone()), "last_seen_ms": crate::events::key_last_seen(&k.name)});
            if overlay.is_some() {
                j["overlay_active"] = json!(true);
                j["file_allowed_aliases"] = json!(k.allowed_aliases);
            }
            j
        })
        .collect();
    Json(json!({"keys": keys, "auth_enabled": !cfg.server.api_keys.is_empty()}))
}
