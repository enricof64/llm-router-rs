//! LiteLLM-compatible subset of the management API, served on the main listener and authorized by an admin key
//! (`[[server.api_keys]]` with `admin = true`). Ordinary keys keep working for inference only (403 here).
//!
//! * `POST /model/new`, `POST /model/delete`, `PATCH /model/{id}/update`, `GET /model/info` (also `/v1/model/info`)
//! * `GET /key/info` (the caller's own key; any valid key), `POST /key/update` (admin)
//!
//! Choices where LiteLLM leaves room: a duplicate `model_info.id` is refused with 409 (never a silent replace: use
//! `PATCH /model/{id}/update`); a `model_name` that is also a config alias or model is refused with 409 (the config always
//! wins at routing time, so the deployment would be unreachable). Errors use LiteLLM's body shape
//! `{"error":{"message","type","param","code"}}`. API keys are never returned: `litellm_params.api_key` reads as
//! `***redacted***`, and nothing secret reaches logs or the audit log.
use super::{Dep, PutError, policy};
use crate::admin::audit;
use crate::gateway::{AppState, find_key, find_token};
use axum::body::Bytes;
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, patch, post};
use axum::{Json, Router};
use serde_json::{Map, Value, json};

pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/model/new", post(model_new))
        .route("/model/delete", post(model_delete))
        .route("/model/{id}/update", patch(model_update))
        .route("/model/info", get(model_info))
        .route("/v1/model/info", get(model_info))
        .route("/key/info", get(key_info))
        .route("/key/update", post(key_update))
}

pub(crate) fn lerr(status: StatusCode, kind: &str, msg: impl ToString) -> Response {
    (status, Json(json!({"error": {"message": msg.to_string(), "type": kind, "param": null, "code": status.as_u16().to_string()}})))
        .into_response()
}
/// Name of the admin key behind the request, or the error response to give.
fn require_admin(st: &AppState, h: &HeaderMap) -> Result<String, Response> {
    let cfg = st.cfg.current();
    let Some((k, _)) = find_key(&cfg, h) else {
        return Err(lerr(StatusCode::UNAUTHORIZED, "invalid_api_key", "invalid or missing bearer token"));
    };
    if !k.admin {
        return Err(lerr(StatusCode::FORBIDDEN, "admin_required", "this endpoint needs an admin key"));
    }
    if !st.api.enabled() {
        let why = st
            .api
            .init_error()
            .unwrap_or("the API model store was not initialised at startup: restart the router after adding an admin key");
        return Err(lerr(StatusCode::SERVICE_UNAVAILABLE, "management_unavailable", why));
    }
    Ok(k.name.clone())
}

fn parse_obj(body: &Bytes) -> Result<Map<String, Value>, Response> {
    match serde_json::from_slice::<Value>(body) {
        Ok(Value::Object(o)) => Ok(o),
        Ok(_) => Err(lerr(StatusCode::BAD_REQUEST, "invalid_request", "body must be a JSON object")),
        Err(e) => Err(lerr(StatusCode::BAD_REQUEST, "invalid_json", e)),
    }
}

fn obj(v: Option<&Value>) -> Result<Map<String, Value>, Response> {
    match v {
        None | Some(Value::Null) => Ok(Map::new()),
        Some(Value::Object(o)) => Ok(o.clone()),
        Some(_) => Err(lerr(StatusCode::BAD_REQUEST, "invalid_request", "litellm_params and model_info must be objects")),
    }
}

fn random_id() -> String {
    use chacha20poly1305::aead::{OsRng, rand_core::RngCore};
    let mut b = [0u8; 16];
    OsRng.fill_bytes(&mut b);
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    let h = hex::encode(b);
    format!("{}-{}-{}-{}-{}", &h[..8], &h[8..12], &h[12..16], &h[16..20], &h[20..])
}

fn name_taken_by_config(st: &AppState, name: &str) -> bool {
    let cfg = st.cfg.current();
    cfg.aliases.contains_key(name) || cfg.models.contains_key(name)
}

fn put_err(e: PutError) -> Response {
    match e {
        PutError::Conflict => {
            lerr(StatusCode::CONFLICT, "conflict", "a deployment with this model_info.id already exists (use PATCH /model/{id}/update)")
        }
        PutError::Store(m) => {
            tracing::error!("API model store error: {m}");
            lerr(StatusCode::INTERNAL_SERVER_ERROR, "store_error", "the API model store failed (see the router log)")
        }
    }
}

/// Runs a synchronous management section (SQLite write under the `mgmt` std mutex) off the async workers. The closure takes
/// and drops the guard entirely inside the blocking thread: a std guard is never held across an await.
async fn blocking(f: impl FnOnce() -> Response + Send + 'static) -> Response {
    tokio::task::spawn_blocking(f).await.unwrap_or_else(|e| {
        tracing::error!("management task failed: {e}");
        lerr(StatusCode::INTERNAL_SERVER_ERROR, "internal_error", "the management task failed (see the router log)")
    })
}

/// DNS half of the destination policy (`policy::check_resolved`) for the params a deployment would end up with. Malformed
/// params are left to `Dep::build`, which reports them.
async fn resolve_check(params: &Map<String, Value>) -> Result<(), String> {
    let Some((provider, _)) = params.get("model").and_then(Value::as_str).and_then(crate::providers::Provider::parse) else {
        return Ok(());
    };
    let base = params.get("api_base").and_then(Value::as_str).map(|s| s.trim_end_matches('/').to_string());
    policy::check_resolved(provider, base.as_deref(), params).await
}

async fn model_new(State(st): State<AppState>, headers: HeaderMap, body: Bytes) -> Response {
    let actor = match require_admin(&st, &headers) {
        Ok(a) => a,
        Err(r) => return r,
    };
    let b = match parse_obj(&body) {
        Ok(b) => b,
        Err(r) => return r,
    };
    let Some(name) = b.get("model_name").and_then(Value::as_str) else {
        return lerr(StatusCode::BAD_REQUEST, "invalid_request", "model_name is required");
    };
    let (mut params, mut info) = match (obj(b.get("litellm_params")), obj(b.get("model_info"))) {
        (Ok(p), Ok(i)) => (p, i),
        (Err(r), _) | (_, Err(r)) => return r,
    };
    let key = match params.remove("api_key") {
        Some(Value::String(s)) if s.starts_with("os.environ/") => {
            return lerr(StatusCode::BAD_REQUEST, "invalid_request", "os.environ/ references are not supported: send the key itself");
        }
        Some(Value::String(s)) => s,
        _ => return lerr(StatusCode::BAD_REQUEST, "invalid_request", "litellm_params.api_key is required"),
    };
    // Resolution check first, without holding the std mutex across the lookup (the locked section re-checks the literal rules).
    if let Err(e) = resolve_check(&params).await {
        return lerr(StatusCode::BAD_REQUEST, "invalid_request", e);
    }
    let name_owned = name.to_string();
    blocking(move || {
        let name = name_owned.as_str();
        // Held until the deployment is inserted: the id choice and the ledger adoption must not race another create or delete.
        let _g = st.api.mgmt.lock().unwrap();
        if !info.contains_key("id") {
            // a re-created deployment of the same name picks up the spend history of the one deleted before (when unambiguous)
            let id = st.api.reusable_id(name).unwrap_or_else(random_id);
            info.insert("id".into(), json!(id));
        }
        if name_taken_by_config(&st, name) {
            return lerr(
                StatusCode::CONFLICT,
                "conflict",
                format!("{name} is already a config alias or model; config names win at routing time"),
            );
        }
        let now = st.api.now_ms();
        let id = info.get("id").and_then(Value::as_str).unwrap_or_default().to_string();
        let ledger = st.api.ledger_for(&id, name, now);
        let dep = match Dep::build(name, params, info, key, now, ledger) {
            Ok(d) => d,
            Err(e) => return lerr(StatusCode::BAD_REQUEST, "invalid_request", e),
        };
        if let Err(e) = policy::check(dep.provider, dep.api_base.as_deref(), &dep.params) {
            return lerr(StatusCode::BAD_REQUEST, "invalid_request", e);
        }
        match st.api.insert(dep) {
            Ok(d) => {
                audit::record_in(
                    &st.cfg,
                    &format!("key:{actor}"),
                    "api_model_create",
                    &format!("{} id={} provider={}", d.model_name, d.id, d.provider.name()),
                    "ok",
                );
                Json(d.public_json(now)).into_response()
            }
            Err(e) => put_err(e),
        }
    })
    .await
}

async fn model_delete(State(st): State<AppState>, headers: HeaderMap, body: Bytes) -> Response {
    let actor = match require_admin(&st, &headers) {
        Ok(a) => a,
        Err(r) => return r,
    };
    let b = match parse_obj(&body) {
        Ok(b) => b,
        Err(r) => return r,
    };
    let Some(id) = b.get("id").and_then(Value::as_str) else {
        return lerr(StatusCode::BAD_REQUEST, "invalid_request", "id is required");
    };
    let (id, actor) = (id.to_string(), format!("key:{actor}"));
    blocking(move || delete_by_id(&st, &id, &actor)).await
}

/// Shared by `POST /model/delete` and the admin UI.
pub fn delete_by_id(st: &AppState, id: &str, actor: &str) -> Response {
    let name = st.api.get(id).map(|d| d.model_name.clone());
    let res = {
        let _g = st.api.mgmt.lock().unwrap();
        st.api.remove(id)
    };
    match res {
        Ok(true) => {
            audit::record_in(&st.cfg, actor, "api_model_delete", &format!("{} id={id}", name.unwrap_or_default()), "ok");
            Json(json!({"id": id, "message": "Model deleted successfully"})).into_response()
        }
        Ok(false) => lerr(StatusCode::NOT_FOUND, "not_found", format!("no deployment with id {id}")),
        Err(e) => {
            tracing::error!("API model store error: {e}");
            lerr(StatusCode::INTERNAL_SERVER_ERROR, "store_error", "the API model store failed (see the router log)")
        }
    }
}

async fn model_update(State(st): State<AppState>, headers: HeaderMap, Path(id): Path<String>, body: Bytes) -> Response {
    let actor = match require_admin(&st, &headers) {
        Ok(a) => a,
        Err(r) => return r,
    };
    let b = match parse_obj(&body) {
        Ok(b) => b,
        Err(r) => return r,
    };
    let (lp, mi) = match (obj(b.get("litellm_params")), obj(b.get("model_info"))) {
        (Ok(p), Ok(i)) => (p, i),
        (Err(r), _) | (_, Err(r)) => return r,
    };
    if let Some(old) = st.api.get(&id) {
        let mut eff = old.params.clone();
        for (k, v) in &lp {
            if v.is_null() {
                eff.remove(k)
            } else {
                eff.insert(k.clone(), v.clone())
            };
        }
        if let Err(e) = resolve_check(&eff).await {
            return lerr(StatusCode::BAD_REQUEST, "invalid_request", e);
        }
    }
    blocking(move || {
    let _g = st.api.mgmt.lock().unwrap();
    let Some(old) = st.api.get(&id) else {
        return lerr(StatusCode::NOT_FOUND, "not_found", format!("no deployment with id {id}"));
    };
    let asked_confirm = lp.get(policy::CONFIRM_FIELD) == Some(&Value::Bool(true));
    let mut params = old.params.clone();
    let mut key = old.key.clone();
    let mut changed: Vec<String> = Vec::new();
    for (k, v) in lp {
        changed.push(format!("litellm_params.{k}"));
        match (k.as_str(), v) {
            ("api_key", Value::String(s)) if !s.is_empty() && !s.starts_with("os.environ/") => key = s,
            ("api_key", _) => return lerr(StatusCode::BAD_REQUEST, "invalid_request", "api_key must be a non-empty string"),
            ("model", Value::Null) => return lerr(StatusCode::BAD_REQUEST, "invalid_request", "litellm_params.model cannot be removed"),
            (_, Value::Null) => {
                params.remove(&k);
            }
            (_, v) => {
                params.insert(k, v);
            }
        }
    }
    let mut info = old.info.clone();
    for (k, v) in mi {
        if k == "id" {
            if v.as_str() != Some(id.as_str()) {
                return lerr(StatusCode::BAD_REQUEST, "invalid_request", "model_info.id cannot be changed");
            }
            continue;
        }
        changed.push(format!("model_info.{k}"));
        if v.is_null() {
            info.remove(&k);
        } else {
            info.insert(k, v);
        }
    }
    let name = match b.get("model_name") {
        None | Some(Value::Null) => old.model_name.clone(),
        Some(Value::String(s)) => {
            changed.push("model_name".into());
            s.clone()
        }
        Some(_) => return lerr(StatusCode::BAD_REQUEST, "invalid_request", "model_name must be a string"),
    };
    if name != old.model_name && name_taken_by_config(&st, &name) {
        return lerr(StatusCode::CONFLICT, "conflict", format!("{name} is already a config alias or model"));
    }
    let now = st.api.now_ms();
    // The revision shares the old one's ledger: spend, in-flight reservations and requests still being served stay one thing.
    old.ledger.lock().unwrap().dirty = true;
    let dep = match Dep::build(&name, params, info, key, old.created_ms, old.ledger()) {
        Ok(d) => d,
        Err(e) => return lerr(StatusCode::BAD_REQUEST, "invalid_request", e),
    };
    if let Err(e) = policy::check(dep.provider, dep.api_base.as_deref(), &dep.params) {
        return lerr(StatusCode::BAD_REQUEST, "invalid_request", e);
    }
    // The stored key must not follow a change of destination that nobody confirmed in this request.
    let new_key = changed.iter().any(|c| c == "litellm_params.api_key");
    if !new_key {
        if dep.provider != old.provider {
            return lerr(
                StatusCode::BAD_REQUEST,
                "invalid_request",
                "changing the provider keeps the stored API key of another provider: send a new litellm_params.api_key",
            );
        }
        let moved = policy::origin_of(dep.provider, dep.api_base.as_deref()) != policy::origin_of(old.provider, old.api_base.as_deref());
        let default_dest = policy::origin_of(dep.provider, dep.api_base.as_deref()) == policy::origin_of(dep.provider, None);
        if moved && !default_dest && !asked_confirm {
            return lerr(
                StatusCode::BAD_REQUEST,
                "invalid_request",
                format!(
                    "changing api_base sends the stored API key to the new endpoint: send a new litellm_params.api_key, or repeat litellm_params.{} = true in this request",
                    policy::CONFIRM_FIELD
                ),
            );
        }
    }
    match st.api.replace(dep) {
        Ok(d) => {
            audit::record_in(
                &st.cfg,
                &format!("key:{actor}"),
                "api_model_update",
                &format!("{} id={} fields={}", d.model_name, d.id, changed.join(",")),
                "ok",
            );
            Json(d.public_json(now)).into_response()
        }
        Err(e) => put_err(e),
    }
    })
    .await
}

async fn model_info(
    State(st): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<std::collections::HashMap<String, String>>,
) -> Response {
    if let Err(r) = require_admin(&st, &headers) {
        return r;
    }
    let now = st.api.now_ms();
    let want = q.get("litellm_model_id");
    let mut data: Vec<Value> = st.api.list().iter().filter(|d| want.is_none_or(|w| *w == d.id)).map(|d| d.public_json(now)).collect();
    // Config aliases and listed models follow the API deployments (they have no deployment id, so an id filter skips them).
    if want.is_none() {
        data.extend(config_entries(&st.cfg.current()));
    }
    Json(json!({"data": data})).into_response()
}

/// `{model_name, litellm_params:{model}, model_info}` for every alias and listed model of the config.
fn config_entries(cfg: &crate::config::Config) -> Vec<Value> {
    use crate::config::Alias;
    fn upstream(cfg: &crate::config::Config, name: &str, depth: u8) -> String {
        if let Some(m) = cfg.models.get(name) {
            return m.upstream_model.clone();
        }
        let next = match cfg.aliases.get(name) {
            Some(Alias::Active { fallback, .. }) => fallback,
            Some(Alias::Affinity { preferred, .. }) => preferred,
            Some(Alias::Pinned { target, .. }) => target,
            Some(Alias::Spillover { primary, .. }) => primary,
            None => return name.to_string(),
        };
        if depth > 3 { name.to_string() } else { upstream(cfg, next, depth + 1) }
    }
    let entry = |name: &str, info: &std::collections::BTreeMap<String, Value>| json!({"model_name": name, "litellm_params": {"model": upstream(cfg, name, 0)}, "model_info": info});
    let mut out: Vec<Value> = cfg
        .aliases
        .iter()
        .map(|(n, a)| {
            let (Alias::Active { io, .. } | Alias::Affinity { io, .. } | Alias::Pinned { io, .. } | Alias::Spillover { io, .. }) = a;
            entry(n, &io.model_info)
        })
        .collect();
    out.extend(cfg.models.iter().filter(|(n, m)| m.listed && !cfg.aliases.contains_key(*n)).map(|(n, m)| entry(n, &m.model_info)));
    out
}

async fn key_info(State(st): State<AppState>, headers: HeaderMap) -> Response {
    let cfg = st.cfg.current();
    if cfg.server.api_keys.is_empty() {
        return Json(json!({"info": {"key_alias": "anonymous", "key_name": "anonymous", "models": ["*"]}})).into_response();
    }
    let Some((k, hash)) = find_key(&cfg, &headers) else {
        return lerr(StatusCode::UNAUTHORIZED, "invalid_api_key", "invalid or missing bearer token");
    };
    let models = crate::apimodels::effective_models(&cfg, k, &hash);
    Json(json!({"info": {"key_alias": k.name, "key_name": k.name, "models": models, "admin": k.admin, "public": k.public}})).into_response()
}

async fn key_update(State(st): State<AppState>, headers: HeaderMap, body: Bytes) -> Response {
    let actor = match require_admin(&st, &headers) {
        Ok(a) => a,
        Err(r) => return r,
    };
    let b = match parse_obj(&body) {
        Ok(b) => b,
        Err(r) => return r,
    };
    let Some(plain) = b.get("key").and_then(Value::as_str).filter(|s| !s.is_empty()) else {
        return lerr(StatusCode::BAD_REQUEST, "invalid_request", "key (the key itself) is required");
    };
    let models: Vec<String> = match b.get("models").and_then(Value::as_array) {
        Some(a) if !a.is_empty() => {
            match a.iter().map(|x| x.as_str().filter(|s| !s.is_empty()).map(str::to_string)).collect::<Option<Vec<_>>>() {
                Some(v) => v,
                None => return lerr(StatusCode::BAD_REQUEST, "invalid_request", "models must be non-empty strings"),
            }
        }
        _ => {
            return lerr(
                StatusCode::BAD_REQUEST,
                "invalid_request",
                "models must be a non-empty array (an empty list is refused: it must never mean \"all\")",
            );
        }
    };
    let cfg = st.cfg.current();
    let Some((k, hash)) = find_token(&cfg, plain) else {
        return lerr(StatusCode::NOT_FOUND, "key_not_found", "no configured key matches this key");
    };
    // A public key (usable on the Internet edge) may never get a wildcard, not even through the runtime overlay.
    if k.public && models.iter().any(|m| m == "*") {
        return lerr(StatusCode::BAD_REQUEST, "invalid_request", "a public key needs explicit models (no \"*\")");
    }
    let stored = {
        let (st, hash, models) = (st.clone(), hash.clone(), models.clone());
        let plain_owned = plain.to_string();
        blocking(move || {
            let _g = st.api.mgmt.lock().unwrap();
            // Re-check under the write lock against the CURRENT config: a reload may have made the key public meanwhile.
            let now = st.cfg.current();
            if find_token(&now, &plain_owned).is_some_and(|(k, _)| k.public && models.iter().any(|m| m == "*")) {
                return lerr(StatusCode::BAD_REQUEST, "invalid_request", "a public key needs explicit models (no \"*\")");
            }
            if let Err(e) = st.api.put_overlay(&hash, &models) {
                tracing::error!("API model store error: {e}");
                return lerr(StatusCode::INTERNAL_SERVER_ERROR, "store_error", "the API model store failed (see the router log)");
            }
            now.overlay.set(&hash, models);
            Json(Value::Null).into_response()
        })
        .await
    };
    if stored.status() != StatusCode::OK {
        return stored;
    }
    audit::record_in(&st.cfg, &format!("key:{actor}"), "key_update", &format!("key {} models={}", k.name, models.join(",")), "ok");
    Json(json!({"key_alias": k.name, "models": models, "message": "key permissions updated"})).into_response()
}

/// Admin UI listing (`GET /admin/api/api-models`): the same redacted deployments plus whether the feature is usable.
pub fn admin_list(st: &AppState) -> Value {
    let now = st.api.now_ms();
    json!({
        "enabled": st.api.enabled(),
        "error": st.api.init_error(),
        "data": st.api.list().iter().map(|d| d.public_json(now)).collect::<Vec<_>>(),
    })
}
