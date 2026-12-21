//! Minimal HTTP/1.1 client over a Unix socket (one request per connection, `Connection: close`).
//! Deliberately tiny: the helper protocol is a handful of small JSON calls, so no extra dependency is justified.
use std::path::Path;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixStream;

#[derive(Debug)]
pub struct Reply {
    pub status: u16,
    pub body: String,
}

impl Reply {
    pub fn json(&self) -> serde_json::Value {
        serde_json::from_str(&self.body).unwrap_or(serde_json::Value::Null)
    }
}

/// Send one request and read the whole response. `path_and_query` is sent verbatim (callers build it from validated parts).
pub async fn request(socket: &Path, method: &str, path_and_query: &str, token: Option<&str>, timeout: Duration) -> std::io::Result<Reply> {
    let fut = async {
        let mut s = UnixStream::connect(socket).await?;
        let mut req = format!("{method} {path_and_query} HTTP/1.1\r\nHost: helper\r\nConnection: close\r\nContent-Length: 0\r\n");
        if let Some(t) = token {
            req.push_str(&format!("x-helper-token: {t}\r\n"));
        }
        req.push_str("\r\n");
        s.write_all(req.as_bytes()).await?;
        let mut raw = Vec::new();
        s.read_to_end(&mut raw).await?;
        parse(&raw)
    };
    tokio::time::timeout(timeout, fut).await.map_err(|_| std::io::Error::new(std::io::ErrorKind::TimedOut, "helper request timed out"))?
}

fn bad(m: &str) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string())
}

fn parse(raw: &[u8]) -> std::io::Result<Reply> {
    let text = String::from_utf8_lossy(raw);
    let (head, body) = text.split_once("\r\n\r\n").ok_or_else(|| bad("truncated response"))?;
    let status =
        head.lines().next().and_then(|l| l.split_whitespace().nth(1)).and_then(|c| c.parse().ok()).ok_or_else(|| bad("bad status line"))?;
    if head.to_ascii_lowercase().contains("transfer-encoding: chunked") {
        return Err(bad("chunked responses are not supported"));
    }
    Ok(Reply { status, body: body.to_string() })
}
