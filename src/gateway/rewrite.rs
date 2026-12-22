//! Response `model` rewrite: LiteLLM-style drop-in behaviour. Clients that asked for an alias get the alias back in the
//! response `model` field (the engine reports its own model id). Streams are rewritten line by line (SSE `data:` frames);
//! small JSON bodies are buffered and rewritten once. Everything else (audio, binary) passes through untouched.
use bytes::{Bytes, BytesMut};
use futures_util::Stream;
use serde_json::Value;
use std::pin::Pin;
use std::task::{Context, Poll};

/// Rewrite a top-level `"model": <upstream>` to `<alias>` in a JSON object. Returns None when nothing matches.
pub fn rewrite_json(body: &[u8], upstream: &str, alias: &str) -> Option<Vec<u8>> {
    let mut v: Value = serde_json::from_slice(body).ok()?;
    let m = v.get_mut("model")?;
    if m.as_str()? != upstream {
        return None;
    }
    *m = Value::String(alias.to_string());
    serde_json::to_vec(&v).ok()
}

fn rewrite_sse_line(line: &[u8], upstream: &str, alias: &str) -> Option<Vec<u8>> {
    let rest = line.strip_prefix(b"data:")?;
    let payload = rest.strip_prefix(b" ").unwrap_or(rest);
    let out = rewrite_json(payload, upstream, alias)?;
    let mut s = b"data: ".to_vec();
    s.extend(out);
    Some(s)
}

/// A JSON body above this is no longer buffered for rewriting: it is passed through unchanged from then on.
pub const JSON_BUFFER_CAP: usize = 8 * 1024 * 1024;
/// An SSE line longer than this (no newline yet) is passed through unchanged, up to its end.
pub const SSE_LINE_CAP: usize = 1024 * 1024;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Sse,
    Json,
    Off,
}

fn mode_of(content_type: Option<&str>) -> Mode {
    match content_type.unwrap_or("") {
        c if c.starts_with("text/event-stream") => Mode::Sse,
        c if c.starts_with("application/json") => Mode::Json,
        _ => Mode::Off,
    }
}

/// Wraps an upstream byte stream. `None` rewrite (alias == upstream) or a non-text content type is a pass-through.
pub struct RewriteStream<S> {
    inner: S,
    mode: Mode,
    upstream: String,
    alias: String,
    buf: BytesMut,
    done: bool,
    json_cap: usize,
    line_cap: usize,
    /// SSE: inside an over-long line that is being passed through unchanged until its newline.
    raw_line: bool,
}

pub fn wrap<S>(inner: S, content_type: Option<&str>, upstream: &str, alias: &str) -> RewriteStream<S> {
    wrap_with_caps(inner, content_type, upstream, alias, JSON_BUFFER_CAP, SSE_LINE_CAP)
}

pub fn wrap_with_caps<S>(
    inner: S,
    content_type: Option<&str>,
    upstream: &str,
    alias: &str,
    json_cap: usize,
    line_cap: usize,
) -> RewriteStream<S> {
    let mode = if upstream == alias { Mode::Off } else { mode_of(content_type) };
    RewriteStream {
        inner,
        mode,
        upstream: upstream.to_string(),
        alias: alias.to_string(),
        buf: BytesMut::new(),
        done: false,
        json_cap,
        line_cap,
        raw_line: false,
    }
}

impl<S> RewriteStream<S> {
    /// Emit every complete line in the buffer (rewritten); keep the partial tail.
    fn drain_lines(&mut self) -> Bytes {
        let mut out = BytesMut::new();
        while let Some(i) = self.buf.iter().position(|b| *b == b'\n') {
            let line = self.buf.split_to(i + 1);
            let body = &line[..line.len() - 1];
            let (body, cr) = match body.strip_suffix(b"\r") {
                Some(b) => (b, true),
                None => (body, false),
            };
            match rewrite_sse_line(body, &self.upstream, &self.alias) {
                Some(r) => out.extend_from_slice(&r),
                None => out.extend_from_slice(body),
            }
            if cr {
                out.extend_from_slice(b"\r");
            }
            out.extend_from_slice(b"\n");
        }
        out.freeze()
    }
}

impl<S: Stream<Item = Result<Bytes, reqwest::Error>> + Unpin> Stream for RewriteStream<S> {
    type Item = Result<Bytes, reqwest::Error>;
    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.mode == Mode::Off {
            return Pin::new(&mut self.inner).poll_next(cx);
        }
        loop {
            if self.done {
                return Poll::Ready(None);
            }
            match Pin::new(&mut self.inner).poll_next(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(Some(Err(e))) => return Poll::Ready(Some(Err(e))),
                Poll::Ready(Some(Ok(b))) => {
                    if self.mode == Mode::Sse && self.raw_line {
                        match b.iter().position(|c| *c == b'\n') {
                            None => return Poll::Ready(Some(Ok(b))),
                            Some(i) => {
                                self.raw_line = false;
                                self.buf.extend_from_slice(&b[i + 1..]);
                                let mut out = BytesMut::from(&b[..=i]);
                                out.extend_from_slice(&self.drain_lines());
                                return Poll::Ready(Some(Ok(out.freeze())));
                            }
                        }
                    }
                    self.buf.extend_from_slice(&b);
                    if self.mode == Mode::Sse {
                        let mut out = BytesMut::from(&self.drain_lines()[..]);
                        if self.buf.len() > self.line_cap {
                            out.extend_from_slice(&self.buf.split());
                            self.raw_line = true;
                        }
                        if !out.is_empty() {
                            return Poll::Ready(Some(Ok(out.freeze())));
                        }
                    } else if self.buf.len() > self.json_cap {
                        // Too big to buffer for a rewrite: give up rewriting and pass everything through unchanged.
                        self.mode = Mode::Off;
                        return Poll::Ready(Some(Ok(self.buf.split().freeze())));
                    }
                    // Json mode keeps buffering until the body ends (or the cap).
                }
                Poll::Ready(None) => {
                    self.done = true;
                    let rest = self.buf.split().freeze();
                    let out = if self.mode == Mode::Json {
                        match rewrite_json(&rest, &self.upstream, &self.alias) {
                            Some(r) => Bytes::from(r),
                            None => rest,
                        }
                    } else {
                        // trailing partial SSE line without newline: rewrite it too
                        match rewrite_sse_line(&rest, &self.upstream, &self.alias) {
                            Some(r) => Bytes::from(r),
                            None => rest,
                        }
                    };
                    if out.is_empty() {
                        return Poll::Ready(None);
                    }
                    return Poll::Ready(Some(Ok(out)));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::StreamExt;

    fn chunks(parts: &[&str]) -> impl Stream<Item = Result<Bytes, reqwest::Error>> + Unpin + use<> {
        futures_util::stream::iter(parts.iter().map(|p| Ok(Bytes::from(p.to_string()))).collect::<Vec<_>>())
    }

    async fn collect(s: impl Stream<Item = Result<Bytes, reqwest::Error>> + Unpin) -> String {
        let v: Vec<Bytes> = s.map(|r| r.unwrap()).collect().await;
        String::from_utf8(v.concat()).unwrap()
    }

    #[tokio::test]
    async fn json_body_is_rewritten_once() {
        let s = wrap(chunks(&["{\"model\":\"up\",", "\"x\":1}"]), Some("application/json"), "up", "my-alias");
        let out: Value = serde_json::from_str(&collect(s).await).unwrap();
        assert_eq!(out["model"], "my-alias");
        assert_eq!(out["x"], 1);
    }

    #[tokio::test]
    async fn sse_frames_split_across_chunks_are_rewritten() {
        let s = wrap(
            chunks(&["data: {\"model\":\"up\",\"i\":0}\n\nda", "ta: {\"model\":\"up\",\"i\":1}\n\n", "data: [DONE]\n\n"]),
            Some("text/event-stream"),
            "up",
            "my-alias",
        );
        let out = collect(s).await;
        assert_eq!(out.matches("\"model\":\"my-alias\"").count(), 2, "{out}");
        assert!(out.ends_with("data: [DONE]\n\n"), "{out}");
        assert!(!out.contains("\"up\""));
    }

    #[tokio::test]
    async fn json_above_cap_passes_through_unchanged() {
        let body = "{\"model\":\"up\",\"pad\":\"xxxxxxxxxxxxxxxxxxxxxxxx\"}";
        let (a, b) = body.split_at(20);
        let s = wrap_with_caps(chunks(&[a, b]), Some("application/json"), "up", "al", 16, 1024);
        assert_eq!(collect(s).await, body);
    }

    #[tokio::test]
    async fn long_sse_line_passes_through_then_rewrite_resumes() {
        let long = format!("data: {{\"model\":\"up\",\"pad\":\"{}\"}}\n", "y".repeat(100));
        let (a, b) = long.split_at(60);
        let next = "data: {\"model\":\"up\"}\n\n";
        let s = wrap_with_caps(chunks(&[a, b, next]), Some("text/event-stream"), "up", "al", 1 << 20, 32);
        let out = collect(s).await;
        assert!(out.starts_with(&long), "long line unchanged: {out}");
        assert!(out.ends_with("data: {\"model\":\"al\"}\n\n"), "{out}");
    }

    #[tokio::test]
    async fn other_models_and_binary_pass_through() {
        let s = wrap(chunks(&["{\"model\":\"someone-else\"}"]), Some("application/json"), "up", "a");
        assert_eq!(collect(s).await, "{\"model\":\"someone-else\"}");
        let s = wrap(chunks(&["RIFF....{\"model\":\"up\"}"]), Some("audio/wav"), "up", "a");
        assert_eq!(collect(s).await, "RIFF....{\"model\":\"up\"}");
        let s = wrap(chunks(&["{\"model\":\"up\"}"]), Some("application/json"), "same", "same");
        assert_eq!(collect(s).await, "{\"model\":\"up\"}");
    }
}
