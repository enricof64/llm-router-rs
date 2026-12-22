//! `/v1/audio/transcriptions` request-body strategy (ARCHITECTURE §6, §19).
//!
//! * Body known to fit `max_retryable_body_bytes`: the existing buffered path (replayable, so fallback works).
//! * Larger (Content-Length above the threshold, or a chunked body that grows past it): **pure streaming**. Only the leading
//!   multipart parts up to and including `model` are read (the client must send `model` before the file, else 400), the
//!   backend is resolved and acquired, and the body is forwarded as a stream. The `model` value is replaced by the upstream
//!   id; every other byte passes through untouched. Memory stays bounded to a few chunks (see `peak_buffered_bytes`).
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
use std::task::{Context, Poll};

/// Largest preamble (everything before the end of the `model` part) we are willing to hold in memory.
const MAX_HEAD: usize = 64 * 1024;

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

#[derive(Debug, PartialEq)]
enum Locate {
    NeedMore,
    /// Byte range of the `model` value inside the head.
    Found(usize, usize),
    Bad(&'static str),
}

fn find(h: &[u8], n: &[u8], from: usize) -> Option<usize> {
    if from > h.len() {
        return None;
    }
    h[from..].windows(n.len()).position(|w| w == n).map(|p| p + from)
}

fn part_name(hdrs: &str) -> (Option<String>, bool) {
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

/// Walk the leading parts of a multipart body. Parts before `model` are allowed if they are plain fields; a file part
/// before `model` is an error (the file must not be read ahead).
fn locate_model(head: &[u8], boundary: &str) -> Locate {
    let delim = format!("--{boundary}");
    let delim = delim.as_bytes();
    let nl_delim = [b"\r\n", delim].concat();
    if head.len() < delim.len() {
        return Locate::NeedMore;
    }
    if !head.starts_with(delim) {
        return Locate::Bad("multipart body must start with the boundary");
    }
    let mut pos = 0;
    loop {
        pos += delim.len();
        if head.len() < pos + 2 {
            return Locate::NeedMore;
        }
        if &head[pos..pos + 2] == b"--" {
            return Locate::Bad("multipart has no `model` field");
        }
        if &head[pos..pos + 2] != b"\r\n" {
            return Locate::Bad("malformed multipart boundary line");
        }
        pos += 2;
        // A part with no headers (`--X\r\n\r\n`) is malformed; the header block ends at the first blank line after `pos`.
        if head.len() < pos + 2 {
            return Locate::NeedMore;
        }
        if &head[pos..pos + 2] == b"\r\n" {
            return Locate::Bad("multipart part has no headers");
        }
        let Some(he) = find(head, b"\r\n\r\n", pos) else { return Locate::NeedMore };
        let (name, is_file) = part_name(&String::from_utf8_lossy(&head[pos..he]));
        let vs = he + 4;
        if is_file || name.as_deref() == Some("file") {
            return Locate::Bad("`model` must be sent before the file part when the upload is streamed");
        }
        let Some(ve) = find(head, &nl_delim, vs) else { return Locate::NeedMore };
        if name.as_deref() == Some("model") {
            return Locate::Found(vs, ve);
        }
        pos = ve + 2;
    }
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

/// Like `locate_model`, but collects every plain field up to the first file part (needed to edit fields other than `model`).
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
        let Some(he) = find(head, b"\r\n\r\n", pos) else { return Walk::NeedMore };
        let (name, is_file) = part_name(&String::from_utf8_lossy(&head[pos..he]));
        if is_file || name.as_deref() == Some("file") {
            return Walk::Done(parts, at);
        }
        let vs = he + 4;
        let Some(ve) = find(head, &nl_delim, vs) else { return Walk::NeedMore };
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
        let item = if let Some(h) = self.first.take() { Poll::Ready(Some(Ok(h))) } else { self.inner.as_mut().poll_next(cx) };
        if let Poll::Ready(Some(Ok(b))) = &item {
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
    let mut head: Vec<u8> = Vec::new();
    let (vs, ve) = loop {
        match locate_model(&head, &boundary) {
            Locate::Found(a, b) => break (a, b),
            Locate::Bad(m) => return err(StatusCode::BAD_REQUEST, "model_not_first", m),
            Locate::NeedMore => {}
        }
        if head.len() > MAX_HEAD {
            return err(StatusCode::BAD_REQUEST, "model_not_first", "`model` must be one of the first multipart fields");
        }
        match incoming.next().await {
            Some(Ok(b)) => head.extend_from_slice(&b),
            _ => return err(StatusCode::BAD_REQUEST, "bad_multipart", "body ended before the `model` field"),
        }
    };
    let Ok(model) = String::from_utf8(head[vs..ve].to_vec()) else {
        return err(StatusCode::BAD_REQUEST, "bad_multipart", "`model` is not valid UTF-8");
    };
    let model = model.trim().to_string();
    let cfg = st.cfg.current();
    if let Some(r) = authorize(&cfg, &headers, &model) {
        return r;
    }
    let prio = priority(&headers);
    let tr = st.metrics.begin(req_id(&headers).to_string(), &alias_label(&cfg, &model), prio.label());
    let resolved = match crate::resolver::Resolver::new(cfg.clone()).resolve(&model, &RouteCtx { est_tokens: 0 }, &*st.sched) {
        Ok(r) => r,
        Err(e) => return rec(tr, resolve_err(e)),
    };
    // Field edits need the whole plain-field preamble (up to the first file part), not only `model`.
    let edits = !resolved.overrides.is_empty() || !resolved.appends.is_empty();
    let mut walked: Option<(Vec<PartLoc>, usize)> = None;
    if edits {
        loop {
            match walk_parts(&head, &boundary) {
                Walk::Done(p, at) => {
                    walked = Some((p, at));
                    break;
                }
                Walk::Bad(m) => return rec(tr, err(StatusCode::BAD_REQUEST, "bad_multipart", m)),
                Walk::NeedMore => {}
            }
            if head.len() > MAX_HEAD {
                return rec(
                    tr,
                    err(StatusCode::BAD_REQUEST, "model_not_first", "form fields must precede the file when the upload is streamed"),
                );
            }
            match incoming.next().await {
                Some(Ok(b)) => head.extend_from_slice(&b),
                _ => return rec(tr, err(StatusCode::BAD_REQUEST, "bad_multipart", "body ended before the file part")),
            }
        }
    }
    let act = st.sched.begin_request(prio);
    let mut last = err(StatusCode::SERVICE_UNAVAILABLE, "backend_unavailable", "no backend");
    let cands: Vec<String> = std::iter::once(resolved.backend.clone()).chain(resolved.fallbacks.iter().cloned()).collect();
    let mut chosen: Option<Attempt> = None;
    // Audio length as far as it is known (Content-Length only: the body is not held). Chunked uploads count as 0 here.
    let secs = content_length.map(normalize::estimate_secs_from_len).unwrap_or(0.0);
    let mut skipped: Option<(f64, f64, String)> = None;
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
        match prepare(&st, &cfg, &cand, prio, false, req_id(&headers)).await {
            Ok(mut a) => {
                if i > 0 {
                    a.fallback = true;
                    st.metrics.fallback(&resolved.backend, &cand);
                }
                chosen = Some(a);
                break;
            }
            Err(Prep::Fail(r)) => last = r,
            Err(Prep::Retry) => {}
        }
    }
    let Some(att) = chosen else {
        return rec(
            tr,
            match skipped {
                Some((s, l, n)) => audio::gate_error(s, l, &n),
                None => last,
            },
        );
    };
    let new_head = match &walked {
        Some((parts, at)) => rebuild_head(&head, parts, *at, &boundary, &att.upstream_model, &resolved),
        None => {
            let mut h = Vec::with_capacity(head.len() + att.upstream_model.len());
            h.extend_from_slice(&head[..vs]);
            h.extend_from_slice(att.upstream_model.as_bytes());
            h.extend_from_slice(&head[ve..]);
            h
        }
    };
    // A Content-Length smaller than what was already read is a lying client: refuse instead of wrapping.
    let new_len = match content_length.map(|n| n.checked_sub(head.len() as u64).map(|r| r + new_head.len() as u64)) {
        Some(None) => return rec(tr, err(StatusCode::BAD_REQUEST, "bad_multipart", "Content-Length smaller than the body received")),
        Some(Some(n)) => Some(n),
        None => None,
    };
    // The rewritten preamble may be longer than the original: the cap applies to what the client sent, so give the delta back.
    let grow = (new_head.len() as u64).saturating_sub(head.len() as u64);
    drop(head);
    let mut counted = Counted {
        inner: incoming,
        held: 0,
        sent: 0,
        cap: cfg.server.max_upload_bytes.saturating_add(grow),
        first: Some(Bytes::from(new_head)),
    };
    // The head is accounted as soon as it exists, not when first polled.
    if let Some(h) = &counted.first {
        let n = h.len();
        counted.hold(n);
        counted.held = 0;
        CURRENT.fetch_sub(n, Ordering::SeqCst);
    }
    let mut rb = st
        .http
        .post(format!("{}/audio/transcriptions", att.ep.base_url))
        .header(header::CONTENT_TYPE, content_type)
        .body(reqwest::Body::wrap_stream(counted));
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
    match first_byte::send(rb, budget, None).await {
        Ok(up) => match mcfg {
            Some(m) => {
                let backend = att.backend.clone();
                let mut tr = tr;
                tr.set_alias(&resolved.alias);
                audio::finish_up(audio::won(&st, &resolved, &backend, &m, up, att), &resolved.alias, act, tr)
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
        Err(first_byte::FirstByteError::Net(e)) => {
            rec(tr, err(StatusCode::BAD_GATEWAY, "upstream_unreachable", format!("{}: {e}", att.backend)))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locates_model_after_plain_fields() {
        let b = "XX";
        let body = "--XX\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\nit\r\n--XX\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-1\r\n--XX\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\nDATA";
        let Locate::Found(s, e) = locate_model(body.as_bytes(), b) else { panic!() };
        assert_eq!(&body[s..e], "whisper-1");
        assert_eq!(locate_model(&body.as_bytes()[..30], b), Locate::NeedMore);
    }

    #[test]
    fn file_before_model_is_bad() {
        let body = "--XX\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\nDATA\r\n--XX\r\n";
        assert!(matches!(locate_model(body.as_bytes(), "XX"), Locate::Bad(_)));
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
                let _ = locate_model(&h[..n], "XX");
                let _ = walk_parts(&h[..n], "XX");
            }
        }
        assert!(matches!(locate_model(b"--XX\r\n\r\nabc", "XX"), Locate::Bad(_)));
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
