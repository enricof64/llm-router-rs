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
}

pub fn wrap<S>(inner: S, content_type: Option<&str>, upstream: &str, alias: &str) -> RewriteStream<S> {
    let mode = if upstream == alias { Mode::Off } else { mode_of(content_type) };
    RewriteStream { inner, mode, upstream: upstream.to_string(), alias: alias.to_string(), buf: BytesMut::new(), done: false }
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
                    self.buf.extend_from_slice(&b);
                    if self.mode == Mode::Sse {
                        let out = self.drain_lines();
                        if !out.is_empty() {
                            return Poll::Ready(Some(Ok(out)));
                        }
                    }
                    // Json mode keeps buffering until the body ends.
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
    async fn other_models_and_binary_pass_through() {
        let s = wrap(chunks(&["{\"model\":\"someone-else\"}"]), Some("application/json"), "up", "a");
        assert_eq!(collect(s).await, "{\"model\":\"someone-else\"}");
        let s = wrap(chunks(&["RIFF....{\"model\":\"up\"}"]), Some("audio/wav"), "up", "a");
        assert_eq!(collect(s).await, "RIFF....{\"model\":\"up\"}");
        let s = wrap(chunks(&["{\"model\":\"up\"}"]), Some("application/json"), "same", "same");
        assert_eq!(collect(s).await, "{\"model\":\"up\"}");
    }
}
