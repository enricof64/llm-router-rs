//! Audio pipeline (ARCHITECTURE "Audio pipeline"): what a speech proxy in front of STT/TTS engines normally does, as generic
//! config-driven features of the gateway.
//!
//! * per-candidate first-byte budgets, a sticky window per `(alias, engine)` and one 503 retry while sticky (`first_byte`);
//! * alias `overrides` / `appends` for JSON bodies and multipart fields (`edit`);
//! * `ffmpeg` normalization of buffered STT uploads and duration-aware timeouts / fallback gate (`normalize`);
//! * a form-POST adapter for non-OpenAI TTS engines and the read-only `GET /assets/{file}` route (`form_tts`, `assets`).
//!
//! `run_candidates` is the shared candidate loop of `/v1/audio/speech` and the buffered `/v1/audio/transcriptions` path: it
//! falls to the next candidate only before any byte reached the client (ARCHITECTURE §17.2, §19 rule 6).
pub mod assets;
pub mod edit;
pub mod first_byte;
pub mod form_tts;
pub mod normalize;

pub use first_byte::{AudioState, Upstream};

use super::{AppState, Attempt, Field, Prep, alias_label, authorize, err, fail, prepare, priority, req_id, resolve_err, rewrite};
use crate::config::{Config, Model, ModelApi, Priority};
use crate::metrics::Trace;
use crate::resolver::{Resolved, Resolver, RouteCtx, apply_defaults};
use crate::scheduler::ActivityGuard;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::Response;
use first_byte::{FirstByteError, budget_for};
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::Duration;

/// The winning candidate: its response, admission and what to add to the client response.
pub(super) struct Won {
    pub(super) up: Upstream,
    pub(super) att: Attempt,
    headers: Vec<(String, String)>,
    ct_default: Option<String>,
}

/// Wrap a response for `finish_up`: records the sticky success and collects alias + model `response_headers`.
pub(super) fn won(st: &AppState, resolved: &Resolved, cand: &str, mcfg: &Model, up: Upstream, att: Attempt) -> Won {
    if up.status().is_success() {
        st.audio.note_success(&resolved.alias, cand);
    }
    let mut headers: Vec<(String, String)> = resolved.response_headers.clone().into_iter().collect();
    headers.extend(mcfg.response_headers.clone());
    let ct_default = (mcfg.api == ModelApi::FormTts).then(|| mcfg.form_tts.as_ref().and_then(|f| f.content_type.clone())).flatten();
    Won { up, att, headers, ct_default }
}

pub(super) fn gate_error(secs: f64, limit: f64, engine: &str) -> Response {
    err(
        StatusCode::SERVICE_UNAVAILABLE,
        "audio_too_long_for_fallback",
        format!("the main engine failed and the fallback engine {engine} accepts at most {limit} s of audio (this request: {secs:.1} s)"),
    )
}

/// Try the alias' candidates in order. `secs_for` gives the audio length as seen by a candidate (normalization may change
/// the estimate); `build` makes the upstream request for a candidate (it can fail, which fails only that candidate).
pub(super) async fn run_candidates(
    st: &AppState,
    cfg: &Arc<Config>,
    req_headers: &HeaderMap,
    prio: Priority,
    resolved: &Resolved,
    secs_for: &(dyn Fn(&Model) -> f64 + Sync),
    build: &mut (dyn FnMut(&Attempt, &Model) -> Result<reqwest::RequestBuilder, Response> + Send),
) -> Result<Won, Response> {
    let cands: Vec<String> = std::iter::once(resolved.backend.clone()).chain(resolved.fallbacks.iter().cloned()).collect();
    // The fallback gate: a fallback candidate (index > 0) refuses audio above its `fallback_max_audio_s`.
    let mut skipped: Option<(f64, f64, String)> = None;
    let viable: Vec<bool> = cands
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let Some(b) = st.sched.backend(c) else { return false };
            let m = b.cfg();
            let secs = secs_for(&m);
            if i > 0 && m.fallback_max_audio_s > 0.0 && secs > m.fallback_max_audio_s {
                skipped.get_or_insert((secs, m.fallback_max_audio_s, c.clone()));
                return false;
            }
            true
        })
        .collect();
    let mut last = err(StatusCode::SERVICE_UNAVAILABLE, "backend_unavailable", "no backend");
    for (i, cand) in cands.iter().enumerate() {
        if !viable[i] {
            continue;
        }
        let later = viable[i + 1..].iter().any(|v| *v);
        let mut att = match prepare(st, cfg, cand, prio, super::ride_for(cfg, req_headers, false), req_id(req_headers)).await {
            Ok(a) => a,
            Err(Prep::Retry) => continue,
            Err(Prep::Fail(r)) => {
                last = r;
                continue;
            }
        };
        let mcfg = st.sched.backend(cand).map(|b| b.cfg()).expect("prepared backend exists");
        if i > 0 {
            att.fallback = true;
            st.metrics.fallback(&resolved.backend, cand);
        }
        let secs = secs_for(&mcfg);
        // Sticky: this engine served a piece of the reply a moment ago. Wait longer for it (and retry a 503 once) instead of
        // switching to another engine, which would change the voice mid-reply. If it still fails the request falls back.
        let sticky = st.audio.is_sticky(&resolved.alias, cand, mcfg.sticky_s);
        let budget = budget_for(&mcfg, sticky, secs);
        let tries = if sticky && mcfg.retry_503_once_when_sticky { 2 } else { 1 };
        let mut attempt = 0;
        loop {
            let rb = match build(&att, &mcfg) {
                Ok(rb) => rb,
                Err(r) => {
                    last = r;
                    break;
                }
            };
            att.commit();
            let hdr = (cfg.server.upstream_header_timeout_s > 0).then(|| Duration::from_secs(cfg.server.upstream_header_timeout_s));
            match first_byte::send(rb, budget, hdr).await {
                Ok(up) if up.status().as_u16() == 503 && attempt + 1 < tries => attempt += 1,
                Ok(up) if up.status().is_server_error() && later => {
                    last = err(StatusCode::BAD_GATEWAY, "upstream_error", format!("{cand} returned {}", up.status()));
                    break;
                }
                Ok(up) => {
                    if up.status().is_server_error() {
                        if let Some((s, l, n)) = &skipped {
                            return Err(gate_error(*s, *l, n));
                        }
                    }
                    return Ok(won(st, resolved, cand, &mcfg, up, att));
                }
                Err(FirstByteError::Timeout(d)) => {
                    last =
                        err(StatusCode::GATEWAY_TIMEOUT, "first_byte_timeout", format!("{cand} sent nothing within {} ms", d.as_millis()));
                    break;
                }
                Err(FirstByteError::HeaderTimeout(d)) => {
                    last = err(
                        StatusCode::GATEWAY_TIMEOUT,
                        "upstream_timeout",
                        format!("{cand}: no response headers within {} s", d.as_secs()),
                    );
                    break;
                }
                Err(FirstByteError::Net(e)) => {
                    last = err(StatusCode::BAD_GATEWAY, "upstream_unreachable", format!("{cand}: {}", e.without_url()));
                    break;
                }
            }
        }
    }
    Err(match skipped {
        Some((s, l, n)) => gate_error(s, l, &n),
        None => last,
    })
}

/// Names that are never added from `response_headers`: they describe the body or belong to the router itself.
fn protected(name: &str) -> bool {
    name.starts_with("content-")
        || matches!(
            name,
            "transfer-encoding"
                | "connection"
                | "keep-alive"
                | "x-resolved-model"
                | "x-router-model"
                | "x-swap-duration-ms"
                | "x-alias"
                | "x-request-id"
        )
}

/// Build the client response from the winning candidate (streams the body, holding the guards until it ends).
pub(super) fn finish_up(w: Won, alias: &str, act: ActivityGuard, mut tr: Trace, cfg: &Config) -> Response {
    let Won { up, att, headers, ct_default } = w;
    tr.set_backend(&att.backend, att.queue_ms, att.swap_ms, att.fallback);
    tr.set_status(up.status().as_u16());
    let up_ct = up.headers().get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).map(str::to_string);
    let force_ct = ct_default.filter(|_| up_ct.as_deref().is_none_or(|c| c.starts_with("application/octet-stream")));
    let rb = Response::builder().status(up.status().as_u16());
    let skip: &[&axum::http::HeaderName] = if force_ct.is_some() { &[&header::CONTENT_TYPE] } else { &[] };
    let mut rb = super::headers::copy_response_headers(rb, up.headers(), att.upstream_model != alias, skip);
    if let Some(c) = force_ct.as_deref().and_then(|c| HeaderValue::from_str(c).ok()) {
        rb = rb.header(header::CONTENT_TYPE, c);
    }
    rb = rb
        .header("x-resolved-model", HeaderValue::from_str(&att.backend).unwrap_or(HeaderValue::from_static("")))
        .header("x-router-model", HeaderValue::from_str(&att.backend).unwrap_or(HeaderValue::from_static("")))
        .header("x-swap-duration-ms", att.swap_ms.to_string())
        .header("x-alias", HeaderValue::from_str(alias).unwrap_or(HeaderValue::from_static("")));
    for (k, v) in &headers {
        let lower = k.to_ascii_lowercase();
        if protected(&lower) || rb.headers_ref().is_some_and(|h| h.contains_key(lower.as_str())) {
            continue;
        }
        if let (Ok(n), Ok(val)) = (axum::http::HeaderName::from_bytes(lower.as_bytes()), HeaderValue::from_str(v)) {
            rb = rb.header(n, val);
        }
    }
    let ct = up.headers().get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).map(str::to_string);
    let inner = rewrite::wrap(up.bytes_stream(), ct.as_deref(), &att.upstream_model, alias);
    rb.body(super::body::guarded(Box::pin(inner), (att.guard, act), Some(tr), super::body::Deadlines::from_cfg(cfg))).unwrap()
}

/// `POST /v1/audio/speech`: JSON in, audio streamed out, with forced voice, per-candidate first-byte budget and sticky engine.
pub(crate) async fn speech(State(st): State<AppState>, headers: HeaderMap, body: Bytes) -> Response {
    let v: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return err(StatusCode::BAD_REQUEST, "invalid_json", e),
    };
    let Some(model) = v.get("model").and_then(|m| m.as_str()).map(str::to_string) else {
        return err(StatusCode::BAD_REQUEST, "missing_model", "request has no `model`");
    };
    let cfg = st.cfg.current();
    let prio = priority(&headers);
    let mut tr = st.metrics.begin(req_id(&headers).to_string(), &alias_label(&cfg, &model), prio.label());
    tr.set_session(super::session::effective(&headers, Some(&v)).as_deref());
    if let Some(r) = authorize(&cfg, &headers, &model) {
        return fail(tr, r);
    }
    let resolved = match Resolver::new(cfg.clone()).resolve(&model, &RouteCtx::default(), &*st.sched) {
        Ok(r) => r,
        Err(e) => return fail(tr, resolve_err(e)),
    };
    let act = st.sched.begin_request_for(prio, resolved.candidate_names());
    let mut body = v;
    apply_defaults(&mut body, &resolved.defaults);
    edit::apply_json(&mut body, &resolved.overrides, &resolved.appends);
    let http = st.http.clone();
    let server = cfg.server.clone();
    let mut build = |att: &Attempt, m: &Model| -> Result<reqwest::RequestBuilder, Response> {
        let mut rb = if m.api == ModelApi::FormTts {
            let f = m.form_tts.as_ref().ok_or_else(|| err(StatusCode::INTERNAL_SERVER_ERROR, "config_error", "form_tts table missing"))?;
            let fields = form_tts::fields(f, &server, &body).map_err(|(code, e)| err(StatusCode::BAD_REQUEST, code, e))?;
            form_tts::request(&http, &format!("{}{}", form_tts::origin(&att.ep.base_url), f.path), f, fields)
        } else {
            // An OpenAI-style engine may read `voice` as a path or URL (voice cloning): never forward one.
            if body.get("voice").and_then(Value::as_str).is_some_and(form_tts::unsafe_voice) {
                return Err(err(StatusCode::BAD_REQUEST, "unknown_voice", "voice must be a plain name, not a URL or path"));
            }
            let mut b = body.clone();
            b["model"] = json!(att.upstream_model);
            http.post(format!("{}/audio/speech", att.ep.base_url)).json(&b)
        };
        if let Some((k, val)) = &att.ep.auth_header {
            rb = rb.header(k, val);
        }
        Ok(super::session::forward(super::headers::forward_request_headers(rb, &headers), &headers, m.tier != crate::config::Tier::Remote))
    };
    match run_candidates(&st, &cfg, &headers, prio, &resolved, &|_| 0.0, &mut build).await {
        Ok(w) => {
            let mut tr = tr;
            tr.set_alias(&resolved.alias);
            finish_up(w, &resolved.alias, act, tr, &cfg)
        }
        Err(r) => fail(tr, r),
    }
}

/// Buffered `/v1/audio/transcriptions`: field edits, per-model normalization, duration-aware timeouts, fallback replay.
#[allow(clippy::too_many_arguments)]
pub(super) async fn stt_buffered(
    st: AppState,
    cfg: Arc<Config>,
    headers: HeaderMap,
    resolved: Resolved,
    mut fields: Vec<Field>,
    prio: Priority,
    act: ActivityGuard,
    tr: Trace,
) -> Response {
    // Field edits (`overrides` / `appends`): a missing field is created, `model` is never touched here.
    for name in edit::touched_names(&resolved.overrides, &resolved.appends) {
        let cur = fields.iter().position(|f| f.name == name && f.filename.is_none());
        let cur_text = cur.map(|i| String::from_utf8_lossy(&fields[i].data).into_owned());
        if let Some(nv) = edit::field_value(name, cur_text.as_deref(), &resolved.overrides, &resolved.appends) {
            match cur {
                Some(i) => fields[i].data = Bytes::from(nv),
                None => fields.push(Field { name: name.to_string(), filename: None, content_type: None, data: Bytes::from(nv) }),
            }
        }
    }
    let raw = fields.iter().find(|f| f.name == "file").map(|f| f.data.clone()).unwrap_or_default();
    // One normalization run serves every candidate that asks for it.
    let wants_norm = std::iter::once(&resolved.backend)
        .chain(resolved.fallbacks.iter())
        .any(|c| st.sched.backend(c).is_some_and(|b| b.cfg().audio_normalize.is_some()));
    let norm = if wants_norm {
        Some(
            normalize::wav16k_mono(
                &cfg.server.ffmpeg_bin,
                raw.clone(),
                Duration::from_secs(cfg.server.ffmpeg_timeout_s.max(1)),
                cfg.server.ffmpeg_max_output_bytes,
            )
            .await,
        )
    } else {
        None
    };
    let raw_secs = normalize::estimate_secs(&raw, false);
    let norm_for = |m: &Model| -> Result<Option<&Bytes>, Response> {
        if m.audio_normalize.is_none() {
            return Ok(None);
        }
        match norm.as_ref().expect("normalization ran") {
            Ok(b) => Ok(Some(b)),
            Err(normalize::NormErr::Unavailable(_)) if m.audio_normalize_optional => Ok(None),
            Err(normalize::NormErr::Unavailable(e)) => Err(err(StatusCode::INTERNAL_SERVER_ERROR, "normalize_unavailable", e)),
            Err(normalize::NormErr::Failed(e)) => Err(err(StatusCode::BAD_REQUEST, "normalize_failed", e)),
        }
    };
    let secs_for = |m: &Model| match norm_for(m) {
        Ok(Some(b)) => normalize::estimate_secs(b, true),
        _ => raw_secs,
    };
    let http = st.http.clone();
    let mut build = |att: &Attempt, m: &Model| -> Result<reqwest::RequestBuilder, Response> {
        let normalized = norm_for(m)?;
        let mut form = reqwest::multipart::Form::new();
        for f in &fields {
            let part = if f.name == "model" {
                reqwest::multipart::Part::text(att.upstream_model.clone())
            } else if f.name == "file" {
                let (data, name, ct) = match normalized {
                    Some(b) => (b.clone(), Some("audio.wav".to_string()), Some("audio/wav".to_string())),
                    None => (f.data.clone(), f.filename.clone(), f.content_type.clone()),
                };
                let mut p =
                    reqwest::multipart::Part::stream_with_length(data.clone(), data.len() as u64).file_name(name.unwrap_or_default());
                if let Some(c) = ct {
                    p = p.mime_str(&c).unwrap_or_else(|_| reqwest::multipart::Part::stream_with_length(data.clone(), data.len() as u64));
                }
                p
            } else if let Some(name) = &f.filename {
                let mut p = reqwest::multipart::Part::stream_with_length(f.data.clone(), f.data.len() as u64).file_name(name.clone());
                if let Some(c) = &f.content_type {
                    p = p.mime_str(c).unwrap_or_else(|_| reqwest::multipart::Part::stream_with_length(f.data.clone(), f.data.len() as u64));
                }
                p
            } else {
                reqwest::multipart::Part::text(String::from_utf8_lossy(&f.data).to_string())
            };
            form = form.part(f.name.clone(), part);
        }
        let mut rb = http.post(format!("{}/audio/transcriptions", att.ep.base_url)).multipart(form);
        if let Some((k, val)) = &att.ep.auth_header {
            rb = rb.header(k, val);
        }
        Ok(super::session::forward(super::headers::forward_request_headers(rb, &headers), &headers, m.tier != crate::config::Tier::Remote))
    };
    match run_candidates(&st, &cfg, &headers, prio, &resolved, &secs_for, &mut build).await {
        Ok(w) => {
            let mut tr = tr;
            tr.set_alias(&resolved.alias);
            finish_up(w, &resolved.alias, act, tr, &cfg)
        }
        Err(r) => fail(tr, r),
    }
}
