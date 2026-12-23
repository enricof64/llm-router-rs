//! `/v1/audio/transcriptions` request-body strategy (ARCHITECTURE §6, §19).
//!
//! * Body known to fit `max_retryable_body_bytes`: the existing buffered path (replayable, so fallback works).
//! * Larger (Content-Length above the threshold, or a chunked body that grows past it): **pure streaming**. Every plain
//!   multipart field up to the first file part is read (at most 32 fields, 16 KiB each, 64 KiB in total) and `model` must be
//!   among them exactly once (the client must send it before the file, else 400; a duplicate `model` is a 400), the
//!   backend is resolved and acquired (a `ride` alias takes a free slot and never swaps), and the body is forwarded as a
//!   stream. The `model` value is replaced by the upstream id and alias `overrides`/`appends` are applied to the plain
//!   fields; every other byte passes through untouched. Memory stays bounded to a few chunks (see `peak_buffered_bytes`).
//!   **No retry or fallback once the upload started**: a stream cannot be replayed. Fallback candidates are only tried while
//!   acquiring the backend, before the first body byte is sent. Total size is capped by `server.max_upload_bytes`.
use super::audio::{self, edit, first_byte, normalize};
use super::{AppState, Attempt, Prep, alias_label, authorize, err, prepare, priority, req_id, resolve_err, transcriptions_buffered};
use crate::resolver::RouteCtx;
use axum::body::{Body, Bytes};
use axum::extract::{FromRequest, Multipart, Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::Response;
use futures_util::{Stream, StreamExt, stream};
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Duration;

/// Largest preamble (everything before the file part) we are willing to hold in memory.
const MAX_HEAD: usize = 64 * 1024;
/// Most plain form fields accepted before the file part of a streamed upload.
const MAX_FIELDS: usize = 32;
/// Largest value of one plain form field (`prompt` is the biggest legitimate one).
const MAX_FIELD_BYTES: usize = 16 * 1024;
/// Largest header block of one part.
const MAX_PART_HEADERS: usize = 4 * 1024;

static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

/// Peak number of upload body bytes held in the proxy at once on the streaming path since the last `reset_peak` (test hook).
pub fn peak_buffered_bytes() -> usize {
    PEAK.load(Ordering::SeqCst)
}
pub fn reset_peak() {
    CURRENT.store(0, Ordering::SeqCst);
    PEAK.store(0, Ordering::SeqCst);
}

/// An early error must not be recorded as a client cancellation (499): stamp the status on the trace first.
pub(super) fn rec(mut tr: crate::metrics::Trace, r: Response) -> Response {
    tr.set_status(r.status().as_u16());
    tr.complete();
    r
}

type BodyStream = Pin<Box<dyn Stream<Item = Result<Bytes, std::io::Error>> + Send>>;

pub(crate) async fn transcriptions(State(st): State<AppState>, headers: HeaderMap, req: Request) -> Response {
    let cfg = st.cfg.current();
    let threshold = cfg.server.max_retryable_body_bytes;
    let cl = headers.get(header::CONTENT_LENGTH).and_then(|v| v.to_str().ok()).and_then(|v| v.parse::<u64>().ok());
    if cl.is_some_and(|n| n > cfg.server.max_upload_bytes) {
        return err(StatusCode::PAYLOAD_TOO_LARGE, "upload_too_large", "upload exceeds server.max_upload_bytes");
    }
    let (parts, body) = req.into_parts();
    let mut prefix: Vec<Bytes> = Vec::new();
    let mut rest: Option<BodyStream> = None;
    let buffered_body = match cl {
        Some(n) if n <= threshold => Some(body),
        _ => {
            // Unknown length (chunked) or known-large. Known-large streams straight away; unknown is read up to the
            // threshold: if it ends before, it is a small request after all and takes the buffered path.
            let mut s: BodyStream = Box::pin(body.into_data_stream().map(|r| r.map_err(std::io::Error::other)));
            let mut total = 0u64;
            let mut finished = cl.is_none();
            if cl.is_none() {
                finished = false;
                loop {
                    match s.next().await {
                        None => {
                            finished = true;
                            break;
                        }
                        Some(Ok(b)) => {
                            total += b.len() as u64;
                            prefix.push(b);
                            if total > threshold {
                                break;
                            }
                        }
                        Some(Err(_)) => return err(StatusCode::BAD_REQUEST, "bad_body", "unreadable request body"),
                    }
                }
            }
            if finished && cl.is_none() {
                Some(Body::from(prefix.concat()))
            } else {
                rest = Some(s);
                None
            }
        }
    };
    if let Some(body) = buffered_body {
        let req = Request::from_parts(parts, body);
        return match Multipart::from_request(req, &()).await {
            Ok(mp) => transcriptions_buffered(st, headers, mp).await,
            Err(e) => err(StatusCode::BAD_REQUEST, "bad_multipart", e),
        };
    }
    let Some(boundary) = headers.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).and_then(boundary_of) else {
        return err(StatusCode::BAD_REQUEST, "bad_multipart", "Content-Type must be multipart/form-data with a boundary");
    };
    let ct = headers.get(header::CONTENT_TYPE).cloned().unwrap();
    let incoming: BodyStream = Box::pin(stream::iter(prefix.into_iter().map(Ok)).chain(rest.unwrap()));
    stream_upload(st, headers, ct, boundary, cl, incoming).await
}

fn boundary_of(ct: &str) -> Option<String> {
    if !ct.trim_start().to_ascii_lowercase().starts_with("multipart/") {
        return None;
    }
    ct.split(';').skip(1).find_map(|p| {
        let p = p.trim();
        let (k, v) = p.split_once('=')?;
        k.trim().eq_ignore_ascii_case("boundary").then(|| v.trim().trim_matches('"').to_string())
    })
}

fn find(h: &[u8], n: &[u8], from: usize) -> Option<usize> {
    if from > h.len() {
        return None;
    }
    h[from..].windows(n.len()).position(|w| w == n).map(|p| p + from)
}

pub(super) fn part_name(hdrs: &str) -> (Option<String>, bool) {
    let mut name = None;
    let mut file = false;
    for line in hdrs.split("\r\n") {
        if !line.to_ascii_lowercase().starts_with("content-disposition:") {
            continue;
        }
        for seg in line.split(';').skip(1) {
            let Some((k, v)) = seg.split_once('=') else { continue };
            let k = k.trim().to_ascii_lowercase();
            if k == "name" {
                name = Some(v.trim().trim_matches('"').to_string());
            } else if k == "filename" || k == "filename*" {
                file = true;
            }
        }
    }
    (name, file)
}

/// A plain (non-file) multipart field found in the head: its name and the byte range of its value.
struct PartLoc {
    name: String,
    vs: usize,
    ve: usize,
}

enum Walk {
    NeedMore,
    Bad(&'static str),
    /// Every plain field before the first file part, and where that file part's boundary line starts.
    Done(Vec<PartLoc>, usize),
}

/// Walk the leading parts of a multipart body: every plain field up to the first file part, with caps on the number and size of
/// fields and part headers. The file must not be read ahead, so a head without a file part yet is `NeedMore`.
fn walk_parts(head: &[u8], boundary: &str) -> Walk {
    let delim = format!("--{boundary}");
    let delim = delim.as_bytes();
    let nl_delim = [b"\r\n", delim].concat();
    if head.len() < delim.len() {
        return Walk::NeedMore;
    }
    if !head.starts_with(delim) {
        return Walk::Bad("multipart body must start with the boundary");
    }
    let (mut pos, mut parts) = (0usize, Vec::new());
    loop {
        let at = pos;
        pos += delim.len();
        if head.len() < pos + 2 {
            return Walk::NeedMore;
        }
        if &head[pos..pos + 2] == b"--" {
            return Walk::Bad("multipart has no file part");
        }
        if &head[pos..pos + 2] != b"\r\n" {
            return Walk::Bad("malformed multipart boundary line");
        }
        pos += 2;
        if head.len() < pos + 2 {
            return Walk::NeedMore;
        }
        if &head[pos..pos + 2] == b"\r\n" {
            return Walk::Bad("multipart part has no headers");
        }
        let Some(he) = find(head, b"\r\n\r\n", pos) else {
            if head.len() - pos > MAX_PART_HEADERS {
                return Walk::Bad("multipart part headers are too large");
            }
            return Walk::NeedMore;
        };
        if he - pos > MAX_PART_HEADERS {
            return Walk::Bad("multipart part headers are too large");
        }
        let (name, is_file) = part_name(&String::from_utf8_lossy(&head[pos..he]));
        if is_file || name.as_deref() == Some("file") {
            return Walk::Done(parts, at);
        }
        if parts.len() >= MAX_FIELDS {
            return Walk::Bad("too many form fields before the file part");
        }
        let vs = he + 4;
        let Some(ve) = find(head, &nl_delim, vs) else {
            if head.len() - vs > MAX_FIELD_BYTES + nl_delim.len() {
                return Walk::Bad("a form field before the file part is too large");
            }
            return Walk::NeedMore;
        };
        if ve - vs > MAX_FIELD_BYTES {
            return Walk::Bad("a form field before the file part is too large");
        }
        parts.push(PartLoc { name: name.unwrap_or_default(), vs, ve });
        pos = ve + 2;
    }
}

/// New head with the model value replaced, alias overrides/appends applied to the plain fields and missing forced fields
/// inserted right before the file part.
fn rebuild_head(head: &[u8], parts: &[PartLoc], file_at: usize, boundary: &str, upstream: &str, r: &crate::resolver::Resolved) -> Vec<u8> {
    let mut out = Vec::with_capacity(head.len() + 128);
    let mut cursor = 0usize;
    for p in parts {
        out.extend_from_slice(&head[cursor..p.vs]);
        let cur = String::from_utf8_lossy(&head[p.vs..p.ve]).into_owned();
        if p.name == "model" {
            out.extend_from_slice(upstream.as_bytes());
        } else {
            out.extend_from_slice(edit::field_value(&p.name, Some(&cur), &r.overrides, &r.appends).unwrap_or(cur).as_bytes());
        }
        cursor = p.ve;
    }
    out.extend_from_slice(&head[cursor..file_at]);
    for name in edit::touched_names(&r.overrides, &r.appends) {
        if parts.iter().any(|p| p.name == name) {
            continue;
        }
        if let Some(v) = edit::field_value(name, None, &r.overrides, &r.appends) {
            out.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{v}\r\n").as_bytes());
        }
    }
    out.extend_from_slice(&head[file_at..]);
    out
}

/// Counts bytes in flight (current chunk until the consumer asks for the next) and enforces the byte cap.
struct Counted {
    inner: BodyStream,
    held: usize,
    sent: u64,
    cap: u64,
    first: Option<Bytes>,
    /// Late-part scanner over the streamed remainder; `tripped` records why it aborted the stream (read after a send error).
    scan: Option<super::upload_scan::LateScan>,
    tripped: Arc<Mutex<Option<String>>>,
    /// Idle gap allowed between two incoming chunks (`server.upload_idle_timeout_s`) and the deadline for the whole upload
    /// (`server.upload_total_timeout_s`). Both only run while this stream waits on the client, never while the engine is slow
    /// to take data (then nobody polls us). `timed_out` records which one fired (read after a send error).
    idle: Option<Duration>,
    idle_sleep: Option<Pin<Box<tokio::time::Sleep>>>,
    total_sleep: Option<Pin<Box<tokio::time::Sleep>>>,
    timed_out: Arc<Mutex<Option<&'static str>>>,
    /// Notified when the client's body ended: the post-upload response-header wait starts from there.
    done: Arc<tokio::sync::Notify>,
}
impl Counted {
    fn hold(&mut self, n: usize) {
        self.held = n;
        let cur = CURRENT.fetch_add(n, Ordering::SeqCst) + n;
        PEAK.fetch_max(cur, Ordering::SeqCst);
    }
}
impl Stream for Counted {
    type Item = Result<Bytes, std::io::Error>;
    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let held = std::mem::take(&mut self.held);
        CURRENT.fetch_sub(held, Ordering::SeqCst);
        // The rewritten preamble is ours (already validated and used to seed the scanner): only the client's remainder is scanned.
        let from_client = self.first.is_none();
        let item = if let Some(h) = self.first.take() { Poll::Ready(Some(Ok(h))) } else { self.inner.as_mut().poll_next(cx) };
        match &item {
            Poll::Pending => {
                // Waiting on the client: arm the idle clock for this wait (once) and check both deadlines.
                if let Some(d) = self.idle {
                    if self.idle_sleep.is_none() {
                        self.idle_sleep = Some(Box::pin(tokio::time::sleep(d)));
                    }
                }
                let idle_hit = self.idle_sleep.as_mut().is_some_and(|t| t.as_mut().poll(cx).is_ready());
                let total_hit = self.total_sleep.as_mut().is_some_and(|t| t.as_mut().poll(cx).is_ready());
                if idle_hit || total_hit {
                    let why = if total_hit { "upload_total_timeout_s" } else { "upload_idle_timeout_s" };
                    *self.timed_out.lock().unwrap() = Some(why);
                    return Poll::Ready(Some(Err(std::io::Error::new(std::io::ErrorKind::TimedOut, why))));
                }
            }
            Poll::Ready(Some(_)) => self.idle_sleep = None,
            Poll::Ready(None) => {
                self.idle_sleep = None;
                self.total_sleep = None;
                self.done.notify_one();
            }
        }
        if let Poll::Ready(Some(Ok(b))) = &item {
            if let Some(why) = from_client.then(|| self.scan.as_mut().and_then(|s| s.feed(b).err())).flatten() {
                *self.tripped.lock().unwrap() = Some(why.clone());
                self.scan = None;
                return Poll::Ready(Some(Err(std::io::Error::other(why))));
            }
            self.sent += b.len() as u64;
            if self.sent > self.cap {
                return Poll::Ready(Some(Err(std::io::Error::other("upload exceeds server.max_upload_bytes"))));
            }
            self.hold(b.len());
        }
        item
    }
}
impl Drop for Counted {
    fn drop(&mut self) {
        CURRENT.fetch_sub(self.held, Ordering::SeqCst);
    }
}

async fn stream_upload(
    st: AppState,
    headers: HeaderMap,
    content_type: header::HeaderValue,
    boundary: String,
    content_length: Option<u64>,
    mut incoming: BodyStream,
) -> Response {
    let (idle, total) = {
        let c = st.cfg.current();
        let s = |v: u64| (v > 0).then(|| Duration::from_secs(v));
        (s(c.server.upload_idle_timeout_s), s(c.server.upload_total_timeout_s))
    };
    let total_at = total.map(|d| tokio::time::Instant::now() + d);
    let timeout_resp = |what: &str| err(StatusCode::REQUEST_TIMEOUT, "upload_timeout", format!("upload stalled: {what}"));
    // Walk every plain field up to the first file part: `model` must be among them (exactly once), the count and size of the
    // fields are capped, and the edits below need the whole preamble anyway.
    let mut head: Vec<u8> = Vec::new();
    let (parts, file_at) = loop {
        match walk_parts(&head, &boundary) {
            Walk::Done(p, at) => break (p, at),
            Walk::Bad(m) => return err(StatusCode::BAD_REQUEST, "bad_multipart", m),
            Walk::NeedMore => {}
        }
        if head.len() > MAX_HEAD {
            return err(
                StatusCode::BAD_REQUEST,
                "bad_multipart",
                "form fields must be small and precede the file when the upload is streamed",
            );
        }
        // The head is read before any backend is acquired, but a client that stalls here still holds a connection: same deadlines.
        let next = async {
            match idle {
                Some(d) => tokio::time::timeout(d, incoming.next()).await.map_err(|_| "no data within upload_idle_timeout_s"),
                None => Ok(incoming.next().await),
            }
        };
        let next = match total_at {
            Some(t) => match tokio::time::timeout_at(t, next).await {
                Ok(r) => r,
                Err(_) => Err("upload exceeded upload_total_timeout_s"),
            },
            None => next.await,
        };
        let next = match next {
            Ok(n) => n,
            Err(w) => return timeout_resp(w),
        };
        match next {
            Some(Ok(b)) => head.extend_from_slice(&b),
            _ => return err(StatusCode::BAD_REQUEST, "model_not_first", "body ended before the file part: `model` must precede it"),
        }
    };
    let models: Vec<&PartLoc> = parts.iter().filter(|p| p.name == "model").collect();
    let vs_ve = match models.as_slice() {
        [] => {
            return err(
                StatusCode::BAD_REQUEST,
                "model_not_first",
                "`model` must be sent before the file part when the upload is streamed",
            );
        }
        [m] => (m.vs, m.ve),
        _ => return err(StatusCode::BAD_REQUEST, "duplicate_field", "the `model` field appears more than once"),
    };
    let Ok(model) = String::from_utf8(head[vs_ve.0..vs_ve.1].to_vec()) else {
        return err(StatusCode::BAD_REQUEST, "bad_multipart", "`model` is not valid UTF-8");
    };
    let model = model.trim().to_string();
    let cfg = st.cfg.current();
    if let Some(r) = authorize(&cfg, &headers, &model) {
        return r;
    }
    let prio = priority(&headers);
    let mut tr = st.metrics.begin(req_id(&headers).to_string(), &alias_label(&cfg, &model), prio.label());
    tr.set_session(super::session::effective(&headers, None).as_deref());
    let resolver = crate::resolver::Resolver::new(cfg.clone());
    let mut resolved = match resolver.resolve(&model, &RouteCtx { est_tokens: 0 }, &*st.sched) {
        Ok(r) => r,
        Err(e) => return rec(tr, resolve_err(e)),
    };
    let act = st.sched.begin_request_for(prio, resolved.candidate_names());
    let mut last = err(StatusCode::SERVICE_UNAVAILABLE, "backend_unavailable", "no backend");
    let mut chosen: Option<Attempt> = None;
    // Audio length as far as it is known (Content-Length only: the body is not held). Chunked uploads count as 0 here.
    let secs = content_length.map(normalize::estimate_secs_from_len).unwrap_or(0.0);
    let mut skipped: Option<(f64, f64, String)> = None;
    // Like the JSON path: a ride alias admits into a free slot of the hot model and never swaps; a model that went away
    // between resolution and admission (`Prep::Retry`) means resolving again.
    for round in 0..3 {
        if round > 0 {
            resolved = match resolver.resolve(&model, &RouteCtx { est_tokens: 0 }, &*st.sched) {
                Ok(r) => r,
                Err(e) => return rec(tr, resolve_err(e)),
            };
        }
        let mut retry = false;
        let cands: Vec<String> = std::iter::once(resolved.backend.clone()).chain(resolved.fallbacks.iter().cloned()).collect();
        for (i, cand) in cands.into_iter().enumerate() {
            // Same fallback gate as the buffered path: a fallback candidate refuses audio above its `fallback_max_audio_s`.
            if i > 0 {
                if let Some(b) = st.sched.backend(&cand) {
                    let lim = b.cfg().fallback_max_audio_s;
                    if lim > 0.0 && secs > lim {
                        skipped.get_or_insert((secs, lim, cand.clone()));
                        continue;
                    }
                }
            }
            match prepare(&st, &cfg, &cand, prio, super::ride_for(&cfg, &headers, resolved.ride), req_id(&headers)).await {
                Ok(mut a) => {
                    if i > 0 {
                        a.fallback = true;
                        st.metrics.fallback(&resolved.backend, &cand);
                    }
                    chosen = Some(a);
                    break;
                }
                Err(Prep::Fail(r)) => last = r,
                Err(Prep::Retry) => {
                    retry = true;
                    break;
                }
            }
        }
        if chosen.is_some() || !retry {
            break;
        }
    }
    let Some(mut att) = chosen else {
        return rec(
            tr,
            match skipped {
                Some((s, l, n)) => audio::gate_error(s, l, &n),
                None => last,
            },
        );
    };
    let new_head = rebuild_head(&head, &parts, file_at, &boundary, &att.upstream_model, &resolved);
    // A Content-Length smaller than what was already read is a lying client: refuse instead of wrapping.
    let new_len = match content_length.map(|n| n.checked_sub(head.len() as u64).map(|r| r + new_head.len() as u64)) {
        Some(None) => return rec(tr, err(StatusCode::BAD_REQUEST, "bad_multipart", "Content-Length smaller than the body received")),
        Some(Some(n)) => Some(n),
        None => None,
    };
    // The rewritten preamble may be longer than the original: the cap applies to what the client sent, so give the delta back.
    let grow = (new_head.len() as u64).saturating_sub(head.len() as u64);
    // Everything after the first file part is passed through untouched; watch it for a late `model`, a second file part or a field
    // the alias forces (the original head from the file's boundary line on seeds the scanner).
    let mut forbidden: Vec<String> = edit::touched_names(&resolved.overrides, &resolved.appends).into_iter().map(String::from).collect();
    forbidden.push("model".into());
    let mut scan = super::upload_scan::LateScan::new(&boundary, forbidden);
    let seed = [b"\r\n".as_slice(), &head[file_at..]].concat();
    if let Err(why) = scan.feed(&seed) {
        return rec(tr, err(StatusCode::BAD_REQUEST, "duplicate_field", why));
    }
    let tripped: Arc<Mutex<Option<String>>> = Default::default();
    let timed_out: Arc<Mutex<Option<&'static str>>> = Default::default();
    let done: Arc<tokio::sync::Notify> = Default::default();
    drop(head);
    let mut counted = Counted {
        inner: incoming,
        held: 0,
        sent: 0,
        cap: cfg.server.max_upload_bytes.saturating_add(grow),
        first: Some(Bytes::from(new_head)),
        scan: Some(scan),
        tripped: tripped.clone(),
        idle,
        idle_sleep: None,
        total_sleep: total_at.map(|t| Box::pin(tokio::time::sleep_until(t))),
        timed_out: timed_out.clone(),
        done: done.clone(),
    };
    // The head is accounted as soon as it exists, not when first polled.
    if let Some(h) = &counted.first {
        let n = h.len();
        counted.hold(n);
        counted.held = 0;
        CURRENT.fetch_sub(n, Ordering::SeqCst);
    }
    att.commit();
    let local = super::backend_is_local(&st, &att.backend);
    let mut rb = super::headers::forward_request_headers(st.http.post(format!("{}/audio/transcriptions", att.ep.base_url)), &headers);
    rb = super::session::forward(rb, &headers, local).header(header::CONTENT_TYPE, content_type).body(reqwest::Body::wrap_stream(counted));
    if let Some(n) = new_len {
        rb = rb.header(header::CONTENT_LENGTH, n);
    }
    if let Some((k, val)) = &att.ep.auth_header {
        rb = rb.header(k, val);
    }
    // No fallback past this point: the upload cannot be replayed. The duration-aware timeout still applies.
    let mcfg = st.sched.backend(&att.backend).map(|b| b.cfg());
    let budget = mcfg.as_ref().and_then(|m| first_byte::budget_for(m, false, secs));
    // No header timeout here: the clock would include the time the client takes to upload (see ARCHITECTURE §15).
    // Once the client's body is complete the engine owes its response headers within `upstream_header_timeout_s`. Without a
    // first-byte budget `send` returns at the headers, so that bound covers exactly the header wait.
    let hdr_wait =
        (budget.is_none() && cfg.server.upstream_header_timeout_s > 0).then(|| Duration::from_secs(cfg.server.upstream_header_timeout_s));
    let sent = async {
        match hdr_wait {
            Some(h) => {
                let after_upload = async {
                    done.notified().await;
                    tokio::time::sleep(h).await;
                };
                tokio::select! {
                    r = first_byte::send(rb, budget, None) => r,
                    _ = after_upload => Err(first_byte::FirstByteError::HeaderTimeout(h)),
                }
            }
            None => first_byte::send(rb, budget, None).await,
        }
    };
    match sent.await {
        Err(first_byte::FirstByteError::Net(_)) if timed_out.lock().unwrap().is_some() => {
            let w = timed_out.lock().unwrap().unwrap_or("upload timeout");
            rec(tr, timeout_resp(&format!("{w} exceeded")))
        }
        Ok(up) => match mcfg {
            Some(m) => {
                let backend = att.backend.clone();
                let mut tr = tr;
                tr.set_alias(&resolved.alias);
                audio::finish_up(audio::won(&st, &resolved, &backend, &m, up, att), &resolved.alias, act, tr, &cfg)
            }
            None => rec(tr, err(StatusCode::BAD_GATEWAY, "upstream_error", "backend vanished")),
        },
        Err(first_byte::FirstByteError::Timeout(d)) => rec(
            tr,
            err(StatusCode::GATEWAY_TIMEOUT, "first_byte_timeout", format!("{} sent nothing within {} ms", att.backend, d.as_millis())),
        ),
        Err(first_byte::FirstByteError::HeaderTimeout(_)) => {
            rec(tr, err(StatusCode::GATEWAY_TIMEOUT, "upstream_timeout", "no response headers"))
        }
        Err(first_byte::FirstByteError::Net(_)) if tripped.lock().unwrap().is_some() => {
            // The scanner aborted the upload: the engine got an incomplete body, never the late field.
            let why = tripped.lock().unwrap().clone().unwrap_or_default();
            rec(tr, err(StatusCode::BAD_REQUEST, "duplicate_field", why))
        }
        Err(first_byte::FirstByteError::Net(e)) => {
            rec(tr, err(StatusCode::BAD_GATEWAY, "upstream_unreachable", format!("{}: {}", att.backend, e.without_url())))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(name: &str, v: &str) -> String {
        format!("--XX\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{v}\r\n")
    }
    const FILE: &str = "--XX\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\nDATA";

    #[test]
    fn walks_plain_fields_up_to_the_file() {
        let body = format!("{}{}{FILE}", field("language", "it"), field("model", "whisper-1"));
        let Walk::Done(parts, at) = walk_parts(body.as_bytes(), "XX") else { panic!() };
        assert_eq!(parts.iter().map(|p| p.name.as_str()).collect::<Vec<_>>(), ["language", "model"]);
        assert_eq!(&body[parts[1].vs..parts[1].ve], "whisper-1");
        assert!(body[at..].starts_with("--XX\r\nContent-Disposition: form-data; name=\"file\""));
        assert!(matches!(walk_parts(&body.as_bytes()[..30], "XX"), Walk::NeedMore));
        // no file part yet: keep reading
        assert!(matches!(walk_parts(field("model", "m").as_bytes(), "XX"), Walk::NeedMore));
    }

    #[test]
    fn file_before_model_has_no_fields() {
        let body = format!("{FILE}\r\n--XX\r\n");
        let Walk::Done(parts, _) = walk_parts(body.as_bytes(), "XX") else { panic!() };
        assert!(parts.is_empty());
    }

    #[test]
    fn field_count_and_size_are_capped() {
        let many: String = (0..=MAX_FIELDS).map(|i| field(&format!("f{i}"), "v")).collect::<String>() + FILE;
        assert!(matches!(walk_parts(many.as_bytes(), "XX"), Walk::Bad(m) if m.contains("too many")));
        let fine: String = (0..MAX_FIELDS).map(|i| field(&format!("f{i}"), "v")).collect::<String>() + FILE;
        assert!(matches!(walk_parts(fine.as_bytes(), "XX"), Walk::Done(..)));
        // oversized value is refused as soon as it is too long, without waiting for its end
        let big = format!("--XX\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\n{}", "a".repeat(MAX_FIELD_BYTES + 100));
        assert!(matches!(walk_parts(big.as_bytes(), "XX"), Walk::Bad(m) if m.contains("too large")));
        let hdr = format!("--XX\r\nContent-Disposition: form-data; name=\"p\"; x=\"{}", "a".repeat(MAX_PART_HEADERS + 10));
        assert!(matches!(walk_parts(hdr.as_bytes(), "XX"), Walk::Bad(_)));
    }

    #[test]
    fn malformed_heads_never_panic() {
        let heads: &[&[u8]] = &[
            b"--XX\r\n\r\n",
            b"--XX\r\n\r\nabc",
            b"--XX\r\n\r\n\r\n\r\n",
            b"--XX\r\n\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nx\r\n--XX--",
            b"--XX\r\nContent-Disposition: form-data; name=\"a\"\r\n\r\n",
            b"--XX\r\nContent-Disposition: form-data; name=\"a\"\r\n\r\n\r\n--XX\r\n\r\nzz",
            b"--XX\r\n\r\n--XX\r\n\r\n",
            b"--XX\r\n\xff\xfe\r\n\r\n",
            b"--XX\n\n",
            b"--XX",
            b"--X",
            b"",
            b"--XX--",
            b"--XX\r\nA: b\r\n\r\n--XX\r\n\r\n--XX\r\n\r\n",
        ];
        for h in heads {
            for n in 0..=h.len() {
                let _ = walk_parts(&h[..n], "XX");
            }
        }
        assert!(matches!(walk_parts(b"--XX\r\n\r\nabc", "XX"), Walk::Bad(_)));
    }

    #[test]
    fn part_name_is_case_and_space_tolerant() {
        let (n, f) = part_name("Content-Disposition: form-data; NAME = \"model\"");
        assert_eq!((n.as_deref(), f), (Some("model"), false));
        let (n, f) = part_name("content-disposition: form-data; name=\"file\"; FileName = \"a.wav\"");
        assert_eq!((n.as_deref(), f), (Some("file"), true));
    }

    #[test]
    fn boundary_parsing() {
        assert_eq!(boundary_of("multipart/form-data; boundary=abc").as_deref(), Some("abc"));
        assert_eq!(boundary_of("multipart/form-data; boundary=\"a b\"").as_deref(), Some("a b"));
        assert_eq!(boundary_of("application/json"), None);
    }
}
