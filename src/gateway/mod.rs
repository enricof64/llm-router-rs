//! axum OpenAI-compatible gateway (ARCHITECTURE §6, §19). Responses stream without buffering; fallback/retry happens only
//! before the first response byte. Multipart audio is buffered up to `max_retryable_body_bytes` (replayable on fallback) and
//! streamed above it (`upload`, no retry); WebSocket proxying lives in `ws`.
pub mod audio;
pub mod body;
pub mod edge;
pub mod guards;
pub mod headers;
pub mod limits;
pub mod preauth;
pub mod responses;
pub mod rewrite;
pub mod session;
pub mod stream;
pub mod upload;
pub mod upload_scan;
pub mod ws;

use crate::config::{Config, ConfigHandle, Priority};
use crate::drivers::Endpoint;
use crate::metrics::{Metrics, Trace};
use crate::resolver::{ResolveError, Resolver, RouteCtx, apply_defaults};
use crate::scheduler::{ActivityGuard, InFlightGuard, Scheduler};
use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Multipart, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::{Stream, StreamExt};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

#[derive(Clone)]
pub struct AppState {
    /// The scheduler's config handle (shared: a reload is visible to every listener). Take `cfg.current()` once per request.
    pub cfg: ConfigHandle,
    pub sched: Arc<Scheduler>,
    pub http: reqwest::Client,
    /// Client for API-model (remote provider) calls: same settings, plus the guarded resolver (`apimodels::policy`).
    pub api_http: reqwest::Client,
    /// Same handle as `sched.metrics`.
    pub metrics: Metrics,
    /// Sticky-engine tracker of the audio pipeline (`gateway/audio`).
    pub audio: Arc<audio::AudioState>,
    /// API models (remote deployments managed at runtime); shared with every other `AppState` of the same scheduler.
    pub api: Arc<crate::apimodels::ApiModels>,
    /// Per-key in-flight counters (`limits`).
    pub limiter: Arc<limits::Limiter>,
}

impl AppState {
    /// `_cfg` is accepted for call-site compatibility; the scheduler's handle is the single source of truth so that a
    /// hot reload reaches the gateway too. The resolver is built per request from the request's snapshot.
    pub fn new(_cfg: impl Into<ConfigHandle>, sched: Arc<Scheduler>) -> Self {
        // No total timeout: streams can be long. Connect timeout only (per-phase timeouts: ARCHITECTURE §19 rule 3).
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            // Provider/engine redirects are never followed: a 3xx must not move a request (and its credential headers) elsewhere.
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap();
        let api = sched.cfg.api_models();
        let api_http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .redirect(reqwest::redirect::Policy::none())
            .dns_resolver(Arc::new(crate::apimodels::policy::GuardedResolver { api: api.clone() }))
            .build()
            .unwrap();
        Self {
            cfg: sched.cfg.clone(),
            metrics: sched.metrics.clone(),
            api,
            sched,
            http,
            api_http,
            audio: Default::default(),
            limiter: Default::default(),
        }
    }
}

pub fn public_router(st: AppState) -> Router {
    let boot = st.cfg.current();
    let limit = boot.server.max_json_body_bytes as usize;
    let mut r = Router::new()
        .route("/v1/chat/completions", post(|s, h, b| json_route(s, h, b, "/chat/completions")))
        .route("/v1/completions", post(|s, h, b| json_route(s, h, b, "/completions")))
        .route("/v1/responses", post(|s, h, b| json_route(s, h, b, "/responses")))
        .route("/v1/embeddings", post(|s, h, b| json_route(s, h, b, "/embeddings")))
        .route("/v1/rerank", post(|s, h, b| json_route(s, h, b, "/rerank")))
        .route("/v1/reranking", post(|s, h, b| json_route(s, h, b, "/rerank")))
        .route("/rerank", post(|s, h, b| json_route(s, h, b, "/rerank")))
        .route("/reranking", post(|s, h, b| json_route(s, h, b, "/rerank")))
        .route("/v1/audio/speech", post(audio::speech))
        .route("/assets/{file}", get(audio::assets::serve))
        .route("/v1/audio/transcriptions", post(upload::transcriptions).layer(DefaultBodyLimit::max(boot.server.max_upload_bytes as usize)))
        .merge(ws::routes())
        .route("/v1/models", get(models))
        .merge(crate::apimodels::mgmt::routes())
        .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
        .layer(DefaultBodyLimit::max(limit))
        .layer(axum::middleware::from_fn_with_state(st.clone(), preauth::pre_auth))
        .layer(axum::middleware::from_fn_with_state(st.clone(), limits::key_inflight));
    if boot.server.metrics_public {
        r = r.route("/metrics", get(|State(st): State<AppState>| async move { metrics_response(&st) }));
    }
    r.layer(axum::middleware::from_fn_with_state(st.clone(), request_id)).with_state(st)
}

/// The dedicated public-edge listener's router (`server.edge_listen`): the public gateway routes only, every request treated as
/// an edge request whatever headers it carries (admin, management, compat, upstream and metrics paths answer 404).
pub fn edge_router(st: AppState) -> Router {
    public_router(st).layer(axum::middleware::from_fn(limits::force_edge))
}

/// Prometheus text exposition of the shared registry (also served by the admin listener).
pub fn metrics_response(st: &AppState) -> Response {
    let mut body = st.metrics.render(&st.sched);
    body.push_str(&crate::cloudguard::render(&st.cfg.current()));
    ([(header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")], body).into_response()
}

/// Accepts a sane client `x-request-id` or generates one, exposes it to handlers (request header), tracing spans and the response.
async fn request_id(State(st): State<AppState>, mut req: axum::extract::Request, next: axum::middleware::Next) -> Response {
    use tracing::Instrument;
    // Public edge: admin/management paths are 404 for every route, also those added after `pre_auth` (`/metrics`).
    if let Some(r) = edge::path_gate(req.headers(), req.uri().path()) {
        return r;
    }
    let id = crate::metrics::accept_or_generate(&st.metrics, req.headers().get("x-request-id").and_then(|v| v.to_str().ok()));
    // Maintenance mode (admin API): new background work is refused up front; interactive traffic and probes still pass.
    let probe = matches!(req.uri().path(), "/health" | "/metrics" | "/v1/models");
    if st.metrics.events().maintenance() && !probe && priority(req.headers()) == Priority::Background {
        let mut r = err(StatusCode::SERVICE_UNAVAILABLE, "maintenance", "router is in maintenance mode: background requests are refused");
        r.headers_mut().insert(header::RETRY_AFTER, HeaderValue::from_static("30"));
        return r;
    }
    let hv = HeaderValue::from_str(&id).unwrap();
    let edge_req = edge::is_edge(req.headers());
    // Per-key metrics labels (`metrics.per_key_labels`): the configured key NAME of the bearer token, or `none`. Never the token.
    let key = st.cfg.current();
    let key_name = find_key(&key, req.headers()).map(|(k, _)| k.name.clone()).unwrap_or_else(|| "none".into());
    let key = key.metrics.per_key_labels.then(|| key_name.clone());
    req.headers_mut().insert("x-request-id", hv.clone());
    // Trusted-internal marker: only the compat listener's middleware sets the request extension; a client-sent header is dropped.
    req.headers_mut().remove(TRUSTED_HDR);
    // An edge request never counts as trusted-internal, whatever listener it reached.
    if req.extensions().get::<TrustedInternal>().is_some() && !edge::is_edge(req.headers()) {
        req.headers_mut().insert(TRUSTED_HDR, HeaderValue::from_static("1"));
    }
    let run = next.run(req).instrument(tracing::info_span!("request", request_id = %id));
    let run = crate::metrics::REQUEST_KEY_NAME.scope(key_name, run);
    let mut resp = match key {
        Some(k) => crate::metrics::REQUEST_KEY.scope(k, run).await,
        None => run.await,
    };
    if edge_req {
        resp = limits::sanitize_edge(resp);
    }
    resp.headers_mut().insert("x-request-id", hv);
    resp
}

/// Request extension set by the compat listener when `compat_auth = "none"`: the caller is an internal client of the old
/// launcher, which needed no key. See [`authorize`] for what it lets through.
#[derive(Clone, Copy, Debug)]
pub struct TrustedInternal;
/// Internal header carrying [`TrustedInternal`] to the handlers (always stripped from client input in `request_id`).
const TRUSTED_HDR: &str = "x-vr-trusted-internal";

pub(crate) fn req_id(h: &HeaderMap) -> &str {
    h.get("x-request-id").and_then(|v| v.to_str().ok()).unwrap_or("-")
}

/// Bounded label: client-supplied model names that are not configured collapse to `unknown`.
fn alias_label(cfg: &Config, model: &str) -> String {
    if cfg.aliases.contains_key(model) || cfg.models.contains_key(model) { model.to_string() } else { "unknown".into() }
}

/// Record an early error response on the trace and hand the response back.
fn fail(mut tr: Trace, r: Response) -> Response {
    tr.set_status(r.status().as_u16());
    tr.complete();
    r
}

/// Admin listener router; lives in `crate::admin` (management API + UI).
pub fn admin_router(st: AppState) -> Router {
    crate::admin::router(st)
}

fn err(status: StatusCode, kind: &str, msg: impl ToString) -> Response {
    let mut r = (status, Json(json!({"error": {"type": kind, "message": msg.to_string()}}))).into_response();
    r.extensions_mut().insert(limits::RouterErr(kind.to_string()));
    r
}

pub(crate) fn priority(h: &HeaderMap) -> Priority {
    match h.get("x-priority").and_then(|v| v.to_str().ok()) {
        Some("background") => Priority::Background,
        _ => Priority::Interactive,
    }
}

/// The bearer token of the `Authorization` header (scheme matched case-insensitively, RFC 7235), if any.
fn bearer(h: &HeaderMap) -> Option<String> {
    let v = h.get(header::AUTHORIZATION)?.to_str().ok()?;
    let (scheme, tok) = v.split_once(' ')?;
    scheme.eq_ignore_ascii_case("bearer").then(|| tok.trim().to_string())
}

/// Constant-time equality of two secrets (compares their SHA-256 digests, so length does not leak either).
fn secret_eq(a: &str, b: &str) -> bool {
    let (x, y) = (Sha256::digest(a.as_bytes()), Sha256::digest(b.as_bytes()));
    x.iter().zip(y.iter()).fold(0u8, |acc, (p, q)| acc | (p ^ q)) == 0
}

/// The configured key a request authenticates with, and the sha256 (hex) of the presented token.
pub(crate) fn find_key<'a>(cfg: &'a Config, h: &HeaderMap) -> Option<(&'a crate::config::ApiKey, String)> {
    // No bearer token at all: nothing to hash or compare.
    find_token(cfg, &bearer(h)?)
}

pub(crate) fn find_token<'a>(cfg: &'a Config, tok: &str) -> Option<(&'a crate::config::ApiKey, String)> {
    let hash = hex::encode(Sha256::digest(tok.as_bytes()));
    cfg.server.api_keys.iter().find_map(|k| {
        let ok = k.key_env.as_ref().and_then(|e| std::env::var(e).ok()).map(|v| !v.is_empty() && secret_eq(&v, tok)).unwrap_or(false)
            || k.key_sha256.as_ref().map(|s| s.eq_ignore_ascii_case(&hash)).unwrap_or(false);
        ok.then(|| (k, hash.clone()))
    })
}

/// None = allowed.
pub(crate) fn authorize(cfg: &Config, h: &HeaderMap, alias: &str) -> Option<Response> {
    // Public edge: only `public` keys, never the keyless trusted-internal shortcut below.
    if let Some(r) = edge::check(cfg, h) {
        return Some(r);
    }
    // Keyless trusted-internal callers (compat listener, `compat_auth = "none"`) may use LOCAL config aliases/models only (never remote models or aliases reaching one), never API
    // models (they go through `authorize_groups`), never management routes. A presented key is validated normally.
    if h.contains_key(TRUSTED_HDR) && bearer(h).is_none() && preauth::local_only(cfg, alias) {
        return None;
    }
    authorize_groups(cfg, h, alias, &[])
}

/// Like [`authorize`]; the key may also use `alias` when its allowed list names one of `groups` (access groups of an API
/// model). The allowed list is the runtime overlay (`POST /key/update`) when there is one, else the config file's.
pub(crate) fn authorize_groups(cfg: &Config, h: &HeaderMap, alias: &str, groups: &[String]) -> Option<Response> {
    if let Some(r) = edge::check(cfg, h) {
        return Some(r);
    }
    let edge = edge::is_edge(h);
    if cfg.server.api_keys.is_empty() {
        return None;
    }
    let Some((k, hash)) = find_key(cfg, h) else {
        return Some(err(StatusCode::UNAUTHORIZED, "invalid_api_key", "invalid or missing bearer token"));
    };
    crate::events::key_seen(&k.name);
    let allowed = crate::apimodels::effective_models(cfg, k, &hash).iter().any(|a| (a == "*" && !edge) || a == alias || groups.contains(a));
    if allowed { None } else { Some(err(StatusCode::FORBIDDEN, "alias_not_allowed", format!("key not allowed for {alias}"))) }
}

/// Rough routing hint (not a tokenizer): characters of all string content / 3.5.
fn estimate_tokens(v: &Value) -> u64 {
    fn chars(v: &Value) -> usize {
        match v {
            Value::String(s) => s.len(),
            Value::Array(a) => a.iter().map(chars).sum(),
            Value::Object(o) => o.iter().filter(|(k, _)| k.as_str() != "model").map(|(_, v)| chars(v)).sum(),
            _ => 0,
        }
    }
    (chars(v) as f64 / 3.5).ceil() as u64
}

async fn models(State(st): State<AppState>, headers: HeaderMap) -> Response {
    let cfg = st.cfg.current();
    let mut ids: Vec<&String> = cfg.aliases.keys().chain(cfg.models.iter().filter(|(_, m)| m.listed).map(|(n, _)| n)).collect();
    ids.sort();
    ids.dedup();
    // Public edge: a key is required and only the names that key may call are listed (no wildcard on the edge).
    if edge::is_edge(&headers) {
        if let Some(r) = edge::check(&cfg, &headers) {
            return r;
        }
        let Some((k, hash)) = find_key(&cfg, &headers) else {
            return err(StatusCode::UNAUTHORIZED, "invalid_api_key", "invalid or missing bearer token");
        };
        let allowed = crate::apimodels::effective_models(&cfg, k, &hash);
        ids.retain(|i| allowed.contains(i));
    }
    Json(
        json!({"object": "list", "data": ids.iter().map(|i| json!({"id": i, "object": "model", "owned_by": "vram-router"})).collect::<Vec<_>>()}),
    )
    .into_response()
}

type BodyStream = Pin<Box<dyn Stream<Item = Result<Bytes, reqwest::Error>> + Send>>;

struct Attempt {
    backend: String,
    swap_ms: u64,
    guard: InFlightGuard,
    queue_ms: u64,
    fallback: bool,
    ep: Endpoint,
    upstream_model: String,
    /// `/v1/responses` served by a chat-only engine: request and response are translated (`responses.rs`).
    translate_responses: bool,
    /// Cloud-cap reservation of a guarded remote model: given back if this attempt is dropped before [`Attempt::commit`].
    res: Option<crate::cloudguard::Reservation>,
}

impl Attempt {
    /// The upstream request is about to be sent: from here the cloud-cap count stays.
    fn commit(&mut self) {
        if let Some(r) = self.res.take() {
            r.commit();
        }
    }
}

/// How a request may be admitted: an alias `ride` or an edge request (`server.edge_ride_only`) never starts or swaps a model.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Ride {
    No,
    /// The resolved alias rides the hot model.
    Alias,
    /// An edge request: rides what is Hot, else 503 `model_not_loaded`.
    Edge,
}

impl From<bool> for Ride {
    fn from(b: bool) -> Self {
        if b { Ride::Alias } else { Ride::No }
    }
}

impl Ride {
    pub(crate) fn on(self) -> bool {
        self != Ride::No
    }
}

/// True when this request must not start or swap a model (edge request, `server.edge_ride_only`).
pub(crate) fn edge_ride(cfg: &Config, h: &HeaderMap) -> bool {
    cfg.server.edge_ride_only && edge::is_edge(h)
}

/// The admission mode of a request whose alias resolved to `alias_ride`.
pub(crate) fn ride_for(cfg: &Config, h: &HeaderMap, alias_ride: bool) -> Ride {
    if alias_ride {
        Ride::Alias
    } else if edge_ride(cfg, h) {
        Ride::Edge
    } else {
        Ride::No
    }
}

/// Whether admitting/finishing a request on `cand` refreshes its idle-TTL clock: not when the request came through a `ride`
/// alias (it would keep a guest alive forever), unless the model sets `ride_refreshes_ttl`. Edge and ordinary requests do.
pub(crate) fn touches_ttl(cfg: &Config, cand: &str, ride: Ride) -> bool {
    ride != Ride::Alias || cfg.models.get(cand).is_some_and(|m| m.ride_refreshes_ttl)
}

fn not_loaded(cand: &str) -> Response {
    tracing::info!(model = cand, "edge request refused: model is not loaded (edge_ride_only)");
    let mut r = err(StatusCode::SERVICE_UNAVAILABLE, "model_not_loaded", "the model is not loaded right now, retry shortly");
    r.headers_mut().insert(header::RETRY_AFTER, HeaderValue::from_static("5"));
    r
}

enum Prep {
    /// Ride request found its model gone: re-resolve instead of swapping.
    Retry,
    Fail(Response),
}

/// Make `cand` Hot, admit (slot reservation for ride aliases), and return what is needed to call it.
async fn prepare(st: &AppState, cfg: &Config, cand: &str, prio: Priority, ride: impl Into<Ride>, req: &str) -> Result<Attempt, Prep> {
    prepare_with(st, cfg, cand, prio, ride.into(), req, None, None).await
}

/// [`prepare`] with an optional slot already claimed by the caller (the stream fast path claims before it commits to the
/// no-keep-alive route, so two requests cannot both pass a free-slot check for one slot). A claim for another backend is dropped.
#[allow(clippy::too_many_arguments)]
async fn prepare_with(
    st: &AppState,
    cfg: &Config,
    cand: &str,
    prio: Priority,
    ride: impl Into<Ride>,
    req: &str,
    pre: Option<InFlightGuard>,
    drain_bound: Option<Duration>,
) -> Result<Attempt, Prep> {
    let ride: Ride = ride.into();
    // Cloud spend guard (opt-in per remote model): refused as primary, skipped as fallback (the caller tries the next one).
    let guard = cfg.models.get(cand).filter(|m| crate::cloudguard::guarded(m));
    let mut reservation = None;
    if let Some(m) = guard {
        match crate::cloudguard::admit(cand, m, prio) {
            Ok(r) => reservation = Some(r),
            Err(r) => {
                let (status, msg) = match &r {
                    crate::cloudguard::Refusal::DailyCap { cap, .. } => {
                        (StatusCode::TOO_MANY_REQUESTS, format!("{cand}: daily request cap of {cap} reached (rolling 24 h)"))
                    }
                    crate::cloudguard::Refusal::Background => {
                        (StatusCode::FORBIDDEN, format!("{cand} does not serve background requests (block_background)"))
                    }
                };
                let mut resp = err(status, r.code(), msg);
                if let crate::cloudguard::Refusal::DailyCap { retry_after_s, .. } = r {
                    resp.headers_mut().insert(header::RETRY_AFTER, HeaderValue::from(retry_after_s));
                }
                return Err(Prep::Fail(resp));
            }
        }
    }
    let t0 = std::time::Instant::now();
    // The reservation is a local of this future: a cancelled wait (client gone, spillover timeout) or any failure drops it and
    // gives the count back. On success it travels in the `Attempt` and is committed when the upstream request starts.
    let mut a = prepare_inner(st, cfg, cand, prio, ride, req, t0, pre.filter(|g| g.backend_name() == cand), drain_bound).await?;
    a.res = reservation;
    Ok(a)
}

#[allow(clippy::too_many_arguments)]
async fn prepare_inner(
    st: &AppState,
    cfg: &Config,
    cand: &str,
    prio: Priority,
    ride: Ride,
    req: &str,
    t0: std::time::Instant,
    pre: Option<InFlightGuard>,
    drain_bound: Option<Duration>,
) -> Result<Attempt, Prep> {
    if let Some(guard) = pre {
        st.sched.metrics.admission("admitted");
        let b = st.sched.backend(cand).unwrap();
        return Ok(Attempt {
            backend: cand.into(),
            swap_ms: 0,
            guard,
            queue_ms: t0.elapsed().as_millis() as u64,
            fallback: false,
            ep: b.driver().endpoint(),
            upstream_model: b.cfg().upstream_model.clone(),
            translate_responses: false,
            res: None,
        });
    }
    // `ride` never swaps and keeps the short spillover wait. An ordinary request queues for a slot of a model held by
    // `max_concurrency` up to the model's own budget (`queue_timeout_s`, default the request timeout), not the ride wait.
    let slot_wait = match cfg.models.get(cand) {
        Some(m) if !ride.on() => m.queue_wait(cfg.server.request_timeout_s),
        _ => Duration::from_millis(ride_wait_ms(cfg)),
    };
    let opts = crate::scheduler::AcquireOpts { touch: touches_ttl(cfg, cand, ride), drain_bound };
    match st.sched.acquire_opts(cand, prio, ride.on(), slot_wait, req, opts).await {
        Ok((guard, swap_ms)) => {
            let b = st.sched.backend(cand).unwrap();
            Ok(Attempt {
                backend: cand.into(),
                swap_ms,
                guard,
                queue_ms: t0.elapsed().as_millis() as u64,
                fallback: false,
                ep: b.driver().endpoint(),
                upstream_model: b.cfg().upstream_model.clone(),
                translate_responses: false,
                res: None,
            })
        }
        Err(crate::scheduler::SchedError::NotHot) if ride == Ride::Edge => Err(Prep::Fail(not_loaded(cand))),
        Err(crate::scheduler::SchedError::NotHot) => Err(Prep::Retry),
        Err(crate::scheduler::SchedError::SlotsFull) => {
            let mut r = err(
                StatusCode::SERVICE_UNAVAILABLE,
                "slots_full",
                format!("{cand} has no free slot (waited {} ms); retry shortly", slot_wait.as_millis()),
            );
            r.headers_mut().insert(header::RETRY_AFTER, HeaderValue::from_static("5"));
            Err(Prep::Fail(r))
        }
        Err(crate::scheduler::SchedError::DrainTimeout(busy)) => {
            let mut r = err(
                StatusCode::SERVICE_UNAVAILABLE,
                "backend_busy",
                format!("the queue is busy: {busy} is in use and could not be released for {cand}; retry later"),
            );
            r.headers_mut().insert(header::RETRY_AFTER, HeaderValue::from_static("10"));
            Err(Prep::Fail(r))
        }
        Err(e @ crate::scheduler::SchedError::TestMode) => {
            st.metrics.admission("test_mode");
            let mut r = err(StatusCode::SERVICE_UNAVAILABLE, "test_mode", format!("{cand} is not hot: {e}"));
            r.headers_mut().insert(header::RETRY_AFTER, HeaderValue::from_static("30"));
            Err(Prep::Fail(r))
        }
        Err(e @ crate::scheduler::SchedError::PoolBusy) => {
            Err(Prep::Fail(err(StatusCode::SERVICE_UNAVAILABLE, "pool_busy", format!("{cand} could not be started: {e}"))))
        }
        Err(e) => Err(Prep::Fail(err(StatusCode::SERVICE_UNAVAILABLE, "backend_unavailable", e))),
    }
}

fn ride_wait_ms(cfg: &Config) -> u64 {
    cfg.aliases
        .values()
        .filter_map(|a| if let crate::config::Alias::Spillover { queue_timeout_ms: Some(q), .. } = a { Some(*q) } else { None })
        .max()
        .unwrap_or(5000)
}

fn resolve_err(e: ResolveError) -> Response {
    match e {
        ResolveError::Unknown(m) => err(StatusCode::NOT_FOUND, "model_not_found", format!("unknown model {m}")),
        ResolveError::NoRideable => err(StatusCode::SERVICE_UNAVAILABLE, "no_rideable_model", e.to_string()),
        other => err(StatusCode::INTERNAL_SERVER_ERROR, "config_error", other),
    }
}

fn finish(up: reqwest::Response, a: Attempt, alias: &str, act: ActivityGuard, mut tr: Trace, cfg: &Config) -> Response {
    tr.set_backend(&a.backend, a.queue_ms, a.swap_ms, a.fallback);
    tr.set_status(up.status().as_u16());
    let rb = Response::builder().status(up.status().as_u16());
    let mut rb = headers::copy_response_headers(rb, up.headers(), a.upstream_model != alias || a.translate_responses, &[]);
    rb = rb
        .header("x-resolved-model", HeaderValue::from_str(&a.backend).unwrap_or(HeaderValue::from_static("")))
        .header("x-router-model", HeaderValue::from_str(&a.backend).unwrap_or(HeaderValue::from_static("")))
        .header("x-swap-duration-ms", a.swap_ms.to_string())
        .header("x-alias", HeaderValue::from_str(alias).unwrap_or(HeaderValue::from_static("")));
    let ct = up.headers().get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).map(str::to_string);
    let ok = up.status().is_success();
    let inner = rewrite::wrap(Box::pin(up.bytes_stream()), ct.as_deref(), &a.upstream_model, alias);
    let inner: BodyStream = if a.translate_responses && ok {
        Box::pin(responses::ResponsesStream::with_cap(inner, false, cfg.server.responses_max_output_bytes as usize))
    } else {
        Box::pin(inner)
    };
    let body = body::guarded(inner, (a.guard, act), Some(tr), body::Deadlines::from_cfg(cfg));
    rb.body(body).unwrap()
}

async fn json_route(State(st): State<AppState>, headers: HeaderMap, body: Bytes, path: &'static str) -> Response {
    let v: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return err(StatusCode::BAD_REQUEST, "invalid_json", e),
    };
    let Some(model) = v.get("model").and_then(|m| m.as_str()).map(str::to_string) else {
        return err(StatusCode::BAD_REQUEST, "missing_model", "request has no `model`");
    };
    // Config snapshot for the whole life of this request: a reload only affects later requests.
    let cfg = st.cfg.current();
    // API models (remote deployments added at runtime) sit beside the config models; a config name always wins.
    if !cfg.aliases.contains_key(&model) && !cfg.models.contains_key(&model) {
        let deps = st.api.lookup(&model);
        if !deps.is_empty() {
            return crate::apimodels::serve::handle(&st, &cfg, &headers, v, path, &model, deps).await;
        }
    }
    let prio = priority(&headers);
    let mut tr = st.metrics.begin(req_id(&headers).to_string(), &alias_label(&cfg, &model), prio.label());
    tr.set_session(session::effective(&headers, Some(&v)).as_deref());
    if let Some(r) = authorize(&cfg, &headers, &model) {
        return fail(tr, r);
    }
    let est = estimate_tokens(&v);
    // Only a request that can reach a swappable (gpu_exclusive) backend counts as interactive activity.
    let act = match crate::resolver::Resolver::new(cfg.clone()).resolve(
        &model,
        &RouteCtx { est_tokens: est, has_image: crate::resolver::has_image(&v) },
        &*st.sched,
    ) {
        // An edge request never swaps (`edge_ride_only`): it is not interactive activity either.
        Ok(_) if edge_ride(&cfg, &headers) => st.sched.begin_untracked(),
        Ok(r) => st.sched.begin_request_for(prio, r.candidate_names()),
        Err(_) => st.sched.begin_untracked(), // dispatch fails the same way right away
    };
    if stream::wants_stream(path, &v) {
        return stream::route(st, cfg, headers, v, path, model, prio, est, act, tr).await;
    }
    match dispatch(&st, &cfg, &headers, &v, path, &model, prio, est, None).await {
        Ok((up, att, alias)) => {
            tr.set_alias(&alias);
            finish(up, att, &alias, act, tr, &cfg)
        }
        Err(r) => fail(tr, r),
    }
}

/// Resolve, make a candidate Hot and send the request; fallback only before any response byte. Returns the upstream response
/// (status line received) with its admission guard, or the error response to give the client.
#[allow(clippy::too_many_arguments)]
async fn dispatch(
    st: &AppState,
    cfg: &Arc<Config>,
    headers: &HeaderMap,
    v: &Value,
    path: &'static str,
    model: &str,
    prio: Priority,
    est: u64,
    mut pre: Option<InFlightGuard>,
) -> Result<(reqwest::Response, Attempt, String), Response> {
    let mut last = err(StatusCode::SERVICE_UNAVAILABLE, "backend_unavailable", "no backend");
    for _round in 0..3 {
        let resolved = match Resolver::new(cfg.clone()).resolve(
            model,
            &RouteCtx { est_tokens: est, has_image: crate::resolver::has_image(v) },
            &*st.sched,
        ) {
            Ok(r) => r,
            Err(e) => return Err(resolve_err(e)),
        };
        // The client's body is copied only when something changes it (guard, alias defaults/overrides/appends, token cap, model
        // name): a plain request is sent from the parsed value as it is.
        let mut body: std::borrow::Cow<Value> = std::borrow::Cow::Borrowed(v);
        if path == "/responses" {
            guards::normalize_responses_input(body.to_mut());
        }
        // For a chat-only engine the Responses body is translated first and alias defaults/overrides are applied to the chat
        // body (so profile keys such as `chat_template_kwargs` reach the engine); `raw` is the body before any alias edits.
        let raw: Option<Value> = (path == "/responses").then(|| body.as_ref().clone());
        let chat_only =
            |c: &str| path == "/responses" && st.sched.backend(c).is_some_and(|b| b.cfg().api == crate::config::ModelApi::ChatOnly);
        // A request that cannot be translated is refused before any model is started or swapped in for it.
        if chat_only(&resolved.backend) {
            if let Err(m) = responses::to_chat(raw.as_ref().unwrap_or(v)) {
                return Err(err(StatusCode::BAD_REQUEST, "invalid_request", m));
            }
        }
        if !resolved.defaults.is_empty() {
            apply_defaults(body.to_mut(), &resolved.defaults);
        }
        if !resolved.overrides.is_empty() || !resolved.appends.is_empty() {
            audio::edit::apply_json(body.to_mut(), &resolved.overrides, &resolved.appends);
        }
        if needs_max_tokens(&body, path, cfg.server.default_max_tokens) {
            inject_default_max_tokens(body.to_mut(), path, cfg.server.default_max_tokens);
        }
        let ride = ride_for(cfg, headers, resolved.ride);
        let drain_bound = resolved.swap_wait_ms.map(Duration::from_millis);
        let mut retry = false;
        let cands: Vec<String> = std::iter::once(resolved.backend.clone()).chain(resolved.fallbacks.iter().cloned()).collect();
        let n = cands.len();
        for (i, cand) in cands.into_iter().enumerate() {
            // `spillover` queue_timeout_ms: an interactive request does not wait longer than that for the primary to become
            // ready; the overflow target (next candidate) takes over. The primary's transaction keeps running without us.
            let wait = resolved.primary_wait_ms.filter(|_| i == 0 && n > 1 && prio == Priority::Interactive);
            let claim = if i == 0 { pre.take() } else { None };
            let prepared = match wait {
                Some(ms) => {
                    match tokio::time::timeout(
                        Duration::from_millis(ms),
                        prepare_with(st, cfg, &cand, prio, ride, req_id(headers), claim, drain_bound),
                    )
                    .await
                    {
                        Ok(p) => p,
                        Err(_) => {
                            last = err(StatusCode::SERVICE_UNAVAILABLE, "queue_timeout", format!("{cand} not ready within {ms} ms"));
                            continue;
                        }
                    }
                }
                None => prepare_with(st, cfg, &cand, prio, ride, req_id(headers), claim, drain_bound).await,
            };
            let mut att = match prepared {
                Ok(a) => a,
                Err(Prep::Retry) => {
                    retry = true;
                    break;
                }
                Err(Prep::Fail(r)) => {
                    last = r;
                    continue;
                }
            };
            if i > 0 {
                att.fallback = true;
                st.metrics.fallback(&resolved.backend, &cand);
            }
            if body.get("model").and_then(Value::as_str) != Some(att.upstream_model.as_str()) {
                body.to_mut()["model"] = json!(att.upstream_model);
            }
            // A chat-only engine gets `/v1/responses` as chat/completions; the reply is translated back on the way out.
            att.translate_responses = chat_only(&cand);
            let mut translated: Option<Value> = None;
            let (up_path, up_body): (&str, &Value) = if att.translate_responses {
                match responses::to_chat(raw.as_ref().unwrap_or(v)) {
                    Ok(mut c) => {
                        c["model"] = json!(att.upstream_model);
                        apply_defaults(&mut c, &resolved.defaults);
                        audio::edit::apply_json(&mut c, &resolved.overrides, &resolved.appends);
                        inject_default_max_tokens(&mut c, "/chat/completions", cfg.server.default_max_tokens);
                        ("/chat/completions", translated.insert(c))
                    }
                    Err(m) => {
                        last = err(StatusCode::BAD_REQUEST, "invalid_request", m);
                        continue;
                    }
                }
            } else {
                (path, body.as_ref())
            };
            att.commit();
            let mut rb = st.http.post(format!("{}{}", att.ep.base_url, up_path)).json(up_body);
            if let Some((k, val)) = &att.ep.auth_header {
                rb = rb.header(k, val);
            }
            rb = headers::forward_request_headers(rb, headers);
            rb = session::forward(rb, headers, backend_is_local(st, &cand));
            // Total timeout for non-streaming requests only (streams have per-phase idle timeouts).
            if cfg.server.request_timeout_s > 0 && !stream::wants_stream(path, v) {
                rb = rb.timeout(Duration::from_secs(cfg.server.request_timeout_s));
            }
            let hdr = Duration::from_secs(cfg.server.upstream_header_timeout_s);
            let sent = if hdr.is_zero() {
                rb.send().await
            } else {
                match tokio::time::timeout(hdr, rb.send()).await {
                    Ok(r) => r,
                    Err(_) => {
                        last = err(
                            StatusCode::GATEWAY_TIMEOUT,
                            "upstream_timeout",
                            format!("{cand}: no response headers within {} s", hdr.as_secs()),
                        );
                        continue;
                    }
                }
            };
            match sent {
                // Fallback only while no byte has reached the client: a connect error or a 5xx status line.
                Ok(up) if up.status().is_server_error() && i + 1 < n => {
                    last = err(StatusCode::BAD_GATEWAY, "upstream_error", format!("{cand} returned {}", up.status()));
                }
                Ok(up) => return Ok((up, att, resolved.alias.clone())),
                Err(e) if e.is_timeout() => {
                    last = err(StatusCode::GATEWAY_TIMEOUT, "upstream_timeout", format!("{cand}: no response within request_timeout_s"))
                }
                Err(e) => last = err(StatusCode::BAD_GATEWAY, "upstream_unreachable", format!("{cand}: {}", e.without_url())),
            }
        }
        if !retry {
            break;
        }
    }
    Err(last)
}

/// Session headers go to local engines only: a `tier = "remote"` model is another party's server.
fn backend_is_local(st: &AppState, backend: &str) -> bool {
    st.sched.backend(backend).is_some_and(|b| b.cfg().tier != crate::config::Tier::Remote)
}

/// Gateway policy: chat/completions requests of config models without any output cap get `server.default_max_tokens`.
fn needs_max_tokens(body: &Value, path: &str, default: u64) -> bool {
    if default == 0 || !matches!(path, "/chat/completions" | "/completions") {
        return false;
    }
    let set = |k: &str| body.get(k).is_some_and(|v| !v.is_null());
    !set("max_tokens") && !set("max_completion_tokens")
}

fn inject_default_max_tokens(body: &mut Value, path: &str, default: u64) {
    if default == 0 || !matches!(path, "/chat/completions" | "/completions") {
        return;
    }
    let set = |k: &str| body.get(k).is_some_and(|v| !v.is_null());
    if !set("max_tokens") && !set("max_completion_tokens") {
        body["max_tokens"] = json!(default);
    }
}

/// Most form fields accepted on the buffered transcription path.
const MAX_FORM_FIELDS: usize = 64;

struct Field {
    name: String,
    filename: Option<String>,
    content_type: Option<String>,
    data: Bytes,
}

pub(crate) async fn transcriptions_buffered(st: AppState, headers: HeaderMap, mut mp: Multipart) -> Response {
    let cfg = st.cfg.current();
    let mut fields = Vec::new();
    let mut total = 0u64;
    loop {
        let f = match mp.next_field().await {
            Ok(Some(f)) => f,
            Ok(None) => break,
            Err(e) => return err(StatusCode::BAD_REQUEST, "bad_multipart", format!("malformed multipart body: {e}")),
        };
        let name = f.name().unwrap_or("").to_string();
        let filename = f.file_name().map(str::to_string);
        let content_type = f.content_type().map(str::to_string);
        let Ok(data) = f.bytes().await else { return err(StatusCode::BAD_REQUEST, "bad_multipart", "unreadable field") };
        total += data.len() as u64;
        if total > cfg.server.max_retryable_body_bytes {
            // Phase 3: pure streaming above the threshold. Until then, refuse instead of silently buffering.
            return err(
                StatusCode::PAYLOAD_TOO_LARGE,
                "audio_too_large",
                "streaming upload above max_retryable_body_bytes arrives in Phase 3",
            );
        }
        fields.push(Field { name, filename, content_type, data });
        if fields.len() > MAX_FORM_FIELDS {
            return err(StatusCode::BAD_REQUEST, "bad_multipart", format!("more than {MAX_FORM_FIELDS} form fields"));
        }
    }
    // Singleton fields: a second `model` or `file` would let the engine pick a different one than the router authorised.
    for singleton in ["model", "file"] {
        if fields.iter().filter(|f| f.name == singleton).count() > 1 {
            return err(StatusCode::BAD_REQUEST, "duplicate_field", format!("the `{singleton}` field appears more than once"));
        }
    }
    let Some(model) = fields.iter().find(|f| f.name == "model").and_then(|f| String::from_utf8(f.data.to_vec()).ok()) else {
        return err(StatusCode::BAD_REQUEST, "missing_model", "multipart has no `model` field");
    };
    let prio = priority(&headers);
    let mut tr = st.metrics.begin(req_id(&headers).to_string(), &alias_label(&cfg, &model), prio.label());
    tr.set_session(session::effective(&headers, None).as_deref());
    if let Some(r) = authorize(&cfg, &headers, &model) {
        return fail(tr, r);
    }
    let resolved = match Resolver::new(cfg.clone()).resolve(&model, &RouteCtx::default(), &*st.sched) {
        Ok(r) => r,
        Err(e) => return fail(tr, resolve_err(e)),
    };
    let act = st.sched.begin_request_for(prio, resolved.candidate_names());
    audio::stt_buffered(st, cfg, headers, resolved, fields, prio, act, tr).await
}

#[allow(dead_code)]
fn _assert_stream<S: StreamExt>(_: S) {}
