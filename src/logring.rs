//! Per-backend engine log ring (ARCHITECTURE §18 "Engine log"). The stdout/stderr forwarders of the process drivers push
//! every line here (besides `tracing`); the admin API reads the tail. Memory only: nothing is written to disk, and the
//! rings are lost when the router restarts. A ring survives engine restarts (a separator line marks each start).
//!
//! Lines are scrubbed on the way in (`scrub`), so a stored line never holds a bearer token, an `sk-...` key or an
//! `api_key=...` style value, and are cut to `MAX_LINE` characters.
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

pub const DEFAULT_LINES: usize = 300;
pub const MAX_LINES: usize = 5000;
/// Longest stored line, in characters.
pub const MAX_LINE: usize = 2000;
/// Stream name of the router's own marker lines (engine start separators); shown under every stream filter.
pub const MARKER: &str = "router";

static CAPACITY: AtomicUsize = AtomicUsize::new(DEFAULT_LINES);

/// Set the per-backend capacity (`server.log_ring_lines`); existing rings trim lazily on their next push.
pub fn set_capacity(n: usize) {
    CAPACITY.store(n.clamp(1, MAX_LINES), Ordering::Relaxed);
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct Line {
    pub ts_ms: u64,
    pub stream: &'static str,
    pub text: String,
}

#[derive(Default)]
pub struct LogRing {
    lines: Mutex<VecDeque<Line>>,
    total: std::sync::atomic::AtomicU64,
}

impl LogRing {
    pub fn push(&self, stream: &'static str, text: &str) {
        self.push_clean(stream, sanitize(text));
    }

    /// Store a line that already went through [`sanitize`] (so it is not scrubbed or cut a second time).
    pub fn push_clean(&self, stream: &'static str, text: String) {
        let ts_ms = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0);
        let cap = CAPACITY.load(Ordering::Relaxed);
        let mut q = self.lines.lock().unwrap_or_else(|e| e.into_inner());
        while q.len() >= cap {
            q.pop_front();
        }
        q.push_back(Line { ts_ms, stream, text });
        self.total.fetch_add(1, Ordering::Relaxed);
    }

    /// Separator written at every engine start.
    pub fn mark_start(&self) {
        self.push(MARKER, "--- engine start ---");
    }

    /// Last `n` lines (oldest first). `stream` = "stdout" | "stderr" | "all"; marker lines are always kept.
    pub fn tail(&self, n: usize, stream: &str) -> Vec<Line> {
        let q = self.lines.lock().unwrap_or_else(|e| e.into_inner());
        let mut v: Vec<Line> =
            q.iter().rev().filter(|l| stream == "all" || l.stream == stream || l.stream == MARKER).take(n).cloned().collect();
        v.reverse();
        v
    }

    pub fn len(&self) -> usize {
        self.lines.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Lines ever pushed (including those already rotated out).
    pub fn total(&self) -> u64 {
        self.total.load(Ordering::Relaxed)
    }
}

fn registry() -> &'static Mutex<HashMap<String, Arc<LogRing>>> {
    static R: OnceLock<Mutex<HashMap<String, Arc<LogRing>>>> = OnceLock::new();
    R.get_or_init(Default::default)
}

/// The ring of backend `name`, created on first use.
pub fn ring(name: &str) -> Arc<LogRing> {
    registry().lock().unwrap_or_else(|e| e.into_inner()).entry(name.to_string()).or_default().clone()
}

/// The ring of backend `name` if any engine ever wrote to it.
pub fn get(name: &str) -> Option<Arc<LogRing>> {
    registry().lock().unwrap_or_else(|e| e.into_inner()).get(name).cloned()
}

/// Truncate to `MAX_LINE` characters, then scrub. Done once, at ingestion: the result is what both the ring and `tracing` see.
pub fn sanitize(s: &str) -> String {
    scrub(&truncate(s))
}

/// Most bytes of one engine record kept in memory while it is read; the rest, up to the next newline, is discarded unread.
/// 4 bytes per character is the UTF-8 maximum, so a capped record always exceeds `MAX_LINE` characters.
const MAX_RECORD_BYTES: usize = MAX_LINE * 4 + 4;
const TRUNC_MARK: &str = "... [truncated]";

/// Read the next newline-terminated record from `r` holding at most `MAX_RECORD_BYTES` in memory (a newline-free flood is
/// discarded as it arrives), and return it sanitized (`\r\n` stripped, scrubbed, cut with a truncation marker). `None` at EOF.
pub async fn read_record<R: tokio::io::AsyncBufRead + Unpin>(r: &mut R) -> std::io::Result<Option<String>> {
    use tokio::io::AsyncBufReadExt;
    let mut acc: Vec<u8> = Vec::new();
    let (mut any, mut cut) = (false, false);
    loop {
        let (used, done) = {
            let chunk = r.fill_buf().await?;
            if chunk.is_empty() {
                break;
            }
            any = true;
            let (take, done) = match chunk.iter().position(|b| *b == b'\n') {
                Some(i) => (i, true),
                None => (chunk.len(), false),
            };
            let room = MAX_RECORD_BYTES.saturating_sub(acc.len());
            if take > room {
                cut = true;
            }
            acc.extend_from_slice(&chunk[..take.min(room)]);
            (if done { take + 1 } else { take }, done)
        };
        r.consume(used);
        if done {
            break;
        }
    }
    if !any {
        return Ok(None);
    }
    if acc.last() == Some(&b'\r') {
        acc.pop();
    }
    let mut text = sanitize(&String::from_utf8_lossy(&acc));
    if cut && !text.ends_with(TRUNC_MARK) {
        text.push_str(TRUNC_MARK);
    }
    Ok(Some(text))
}

fn truncate(s: &str) -> String {
    match s.char_indices().nth(MAX_LINE) {
        Some((i, _)) => format!("{}{TRUNC_MARK}", &s[..i]),
        None => s.to_string(),
    }
}

fn is_tok(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b'~' | b'+' | b'/' | b'=')
}

const KEYWORDS: &[&str] = &["api_key", "api-key", "apikey", "token", "secret", "password", "passwd", "authorization", "credential"];
const RED: &str = "<redacted>";

/// Conservative scrub of one log line: `Bearer ...`, `sk-...` keys and `api_key=...`-style assignments (any key whose name
/// contains api_key, token, secret, password, authorization or credential; `*_tokens` counters are left alone).
pub fn scrub(line: &str) -> String {
    scrub_assign(&scrub_sk(&scrub_bearer(line)))
}

fn scrub_bearer(s: &str) -> String {
    let low = s.to_ascii_lowercase();
    let (mut out, mut i) = (String::with_capacity(s.len()), 0);
    while let Some(p) = low[i..].find("bearer ") {
        let start = i + p + 7;
        let end = s[start..].bytes().position(|b| !is_tok(b)).map_or(s.len(), |e| start + e);
        out.push_str(&s[i..start]);
        out.push_str(if end > start { RED } else { "" });
        i = end.max(start);
    }
    out.push_str(&s[i..]);
    out
}

fn scrub_sk(s: &str) -> String {
    let b = s.as_bytes();
    let (mut out, mut i, mut last) = (String::with_capacity(s.len()), 0, 0);
    while i + 3 <= b.len() {
        if &b[i..i + 3] == b"sk-" && (i == 0 || !b[i - 1].is_ascii_alphanumeric()) {
            let end =
                b[i + 3..].iter().position(|c| !(c.is_ascii_alphanumeric() || *c == b'_' || *c == b'-')).map_or(b.len(), |e| i + 3 + e);
            if end - (i + 3) >= 8 {
                out.push_str(&s[last..i]);
                out.push_str("sk-");
                out.push_str(RED);
                last = end;
                i = end;
                continue;
            }
        }
        i += 1;
    }
    out.push_str(&s[last..]);
    out
}

fn scrub_assign(s: &str) -> String {
    let low = s.to_ascii_lowercase();
    let b = s.as_bytes();
    let (mut out, mut last, mut i) = (String::with_capacity(s.len()), 0usize, 0usize);
    'outer: while i < b.len() {
        for k in KEYWORDS {
            if !low.as_bytes()[i..].starts_with(k.as_bytes()) {
                continue;
            }
            // whole key name: back over name characters, forward over them
            let mut ks = i;
            while ks > 0 && (b[ks - 1].is_ascii_alphanumeric() || matches!(b[ks - 1], b'_' | b'-')) {
                ks -= 1;
            }
            let mut j = i + k.len();
            while j < b.len() && (b[j].is_ascii_alphanumeric() || matches!(b[j], b'_' | b'-')) {
                j += 1;
            }
            let name = &low[ks..j];
            if name.ends_with("tokens") {
                i = j;
                continue 'outer;
            }
            let mut p = j;
            if p < b.len() && matches!(b[p], b'"' | b'\'') {
                p += 1;
            }
            while p < b.len() && b[p] == b' ' {
                p += 1;
            }
            if p < b.len() && matches!(b[p], b'=' | b':') {
                p += 1;
                while p < b.len() && b[p] == b' ' {
                    p += 1;
                }
                if p < b.len() && matches!(b[p], b'"' | b'\'') {
                    p += 1;
                }
                let end = b[p..]
                    .iter()
                    .position(|c| c.is_ascii_whitespace() || matches!(c, b'"' | b'\'' | b',' | b';' | b'&' | b'}'))
                    .map_or(b.len(), |e| p + e);
                if end > p && &s[p..end] != RED {
                    out.push_str(&s[last..p]);
                    out.push_str(RED);
                    last = end;
                    i = end;
                    continue 'outer;
                }
            }
            i = j;
            continue 'outer;
        }
        i += 1;
    }
    out.push_str(&s[last..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_is_bounded_and_ordered() {
        set_capacity(5);
        let r = LogRing::default();
        for i in 0..12 {
            r.push("stderr", &format!("line {i}"));
        }
        let t = r.tail(100, "all");
        assert_eq!(t.len(), 5);
        assert_eq!(t[0].text, "line 7");
        assert_eq!(t[4].text, "line 11");
        assert_eq!(r.total(), 12);
        assert_eq!(r.tail(2, "all").iter().map(|l| l.text.as_str()).collect::<Vec<_>>(), ["line 10", "line 11"]);
        set_capacity(DEFAULT_LINES);
    }

    #[test]
    fn stream_filter_keeps_markers_and_separator_survives() {
        let r = LogRing::default();
        r.mark_start();
        r.push("stdout", "out");
        r.push("stderr", "err");
        r.mark_start();
        r.push("stderr", "err2");
        let e = r.tail(10, "stderr");
        assert_eq!(e.iter().map(|l| l.text.as_str()).collect::<Vec<_>>(), ["--- engine start ---", "err", "--- engine start ---", "err2"]);
        assert_eq!(r.tail(10, "stdout").len(), 3);
        assert_eq!(r.tail(10, "all").len(), 5);
    }

    #[test]
    fn long_lines_are_truncated() {
        let r = LogRing::default();
        r.push("stdout", &"é".repeat(5000));
        let l = &r.tail(1, "all")[0];
        assert!(l.text.chars().count() < MAX_LINE + 30 && l.text.ends_with("[truncated]"));
    }

    #[tokio::test]
    async fn read_record_bounds_memory_and_resyncs_at_the_next_newline() {
        use tokio::io::{AsyncWriteExt, BufReader};
        let (mut tx, rx) = tokio::io::duplex(64 * 1024);
        let writer = tokio::spawn(async move {
            tx.write_all(b"first\r\n").await.unwrap();
            // 3 MiB without a newline, token placed past the cut: must never be stored or logged
            for _ in 0..48 {
                tx.write_all(&vec![b'x'; 64 * 1024]).await.unwrap();
            }
            tx.write_all(b" Bearer SECRETTOKEN123\nlast line").await.unwrap();
        });
        let mut r = BufReader::with_capacity(4096, rx);
        assert_eq!(read_record(&mut r).await.unwrap().as_deref(), Some("first"));
        let big = read_record(&mut r).await.unwrap().unwrap();
        assert!(big.chars().count() < MAX_LINE + 30 && big.ends_with("[truncated]"), "{}", big.len());
        assert!(!big.contains("SECRET"));
        assert_eq!(read_record(&mut r).await.unwrap().as_deref(), Some("last line"));
        assert_eq!(read_record(&mut r).await.unwrap(), None);
        writer.await.unwrap();
    }

    #[tokio::test]
    async fn read_record_scrubs_before_anyone_sees_the_line() {
        let mut r = tokio::io::BufReader::new(&b"Authorization: Bearer abc.def-123 sent\n"[..]);
        let l = read_record(&mut r).await.unwrap().unwrap();
        assert!(!l.contains("abc.def-123") && l.contains("<redacted>"));
    }

    #[test]
    fn secrets_are_scrubbed() {
        let cases = [
            ("Authorization: Bearer abc.def-123 sent", "abc.def-123"),
            ("sent header authorization: bearer TOPSECRET99", "TOPSECRET99"),
            ("using key sk-abcdef1234567890XYZ now", "abcdef1234567890XYZ"),
            ("OPENAI_API_KEY=hunter2hunter2 starting", "hunter2hunter2"),
            ("{\"api_key\": \"zzz-secret-value\", \"x\": 1}", "zzz-secret-value"),
            ("HF_TOKEN=hf_aaaabbbb", "hf_aaaabbbb"),
            ("password: p4ss", "p4ss"),
        ];
        for (inp, secret) in cases {
            let o = scrub(inp);
            assert!(!o.contains(secret), "{inp} -> {o}");
            assert!(o.contains("<redacted>"), "{inp} -> {o}");
        }
        // harmless text is untouched, incl. token counters and short sk- words
        for ok in ["n_tokens = 512 prompt_tokens: 7", "loaded model in 3.2s", "risk-assessment ask-me sk-1", "tokenizer ready"] {
            assert_eq!(scrub(ok), ok);
        }
    }
}
