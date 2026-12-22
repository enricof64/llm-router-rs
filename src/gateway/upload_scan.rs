//! Lightweight scanner for the part headers that follow the first file part of a streamed multipart upload.
//!
//! The streaming path (`upload.rs`) validates and rewrites only the preamble up to the first file part; everything after it is
//! passed through byte for byte. Without this scanner a *late* `model` part (or a second file part, or a field that the alias
//! forces through `overrides`/`appends`) would reach the engine unseen, and an engine that keeps the last value of a repeated
//! field would then act on a model the router never authorized or routed.
//!
//! The scanner looks only for `CRLF--boundary CRLF` followed by a part header block. It never parses part bodies and keeps
//! at most one part header block (<= 4 KiB) plus a boundary-sized tail between chunks. It is a heuristic over a streamed
//! body, not a full multipart parser: see "Coverage" in ARCHITECTURE §20.
use super::upload::part_name;

/// Largest header block of one late part; a bigger one is refused rather than skipped.
const MAX_PART_HEADERS: usize = 4 * 1024;

pub struct LateScan {
    delim: Vec<u8>,
    forbidden: Vec<String>,
    buf: Vec<u8>,
    in_hdr: bool,
    files: usize,
    done: bool,
}

fn find(h: &[u8], n: &[u8], from: usize) -> Option<usize> {
    if from > h.len() {
        return None;
    }
    h[from..].windows(n.len()).position(|w| w == n).map(|p| p + from)
}

impl LateScan {
    /// `forbidden`: field names that must not appear after the file part (`model` and every alias-forced field).
    pub fn new(boundary: &str, forbidden: Vec<String>) -> Self {
        Self { delim: format!("\r\n--{boundary}").into_bytes(), forbidden, buf: Vec::new(), in_hdr: false, files: 0, done: false }
    }

    /// Feed the next bytes of the body from (and including) the first file part's boundary line. `Err` carries the reason.
    pub fn feed(&mut self, chunk: &[u8]) -> Result<(), String> {
        if self.done {
            return Ok(());
        }
        self.buf.extend_from_slice(chunk);
        let mut pos = 0usize;
        let dl = self.delim.len();
        let res = loop {
            if self.in_hdr {
                if self.buf[pos..].starts_with(b"\r\n") {
                    pos += 2;
                    self.in_hdr = false;
                    self.check("")?;
                    continue;
                }
                match find(&self.buf, b"\r\n\r\n", pos) {
                    Some(he) => {
                        let hdrs = String::from_utf8_lossy(&self.buf[pos..he]).into_owned();
                        pos = he + 4;
                        self.in_hdr = false;
                        self.check(&hdrs)?;
                    }
                    None if self.buf.len() - pos > MAX_PART_HEADERS => {
                        break Err("a part header block after the file is too large".to_string());
                    }
                    None => break Ok(()),
                }
            } else {
                match find(&self.buf, &self.delim, pos) {
                    Some(p) if self.buf.len() < p + dl + 2 => {
                        pos = p;
                        break Ok(());
                    }
                    Some(p) => match &self.buf[p + dl..p + dl + 2] {
                        b"\r\n" => {
                            pos = p + dl + 2;
                            self.in_hdr = true;
                        }
                        b"--" => {
                            self.done = true;
                            self.buf.clear();
                            return Ok(());
                        }
                        _ => pos = p + 1,
                    },
                    None => {
                        pos = pos.max(self.buf.len().saturating_sub(dl - 1));
                        break Ok(());
                    }
                }
            }
        };
        self.buf.drain(..pos.min(self.buf.len()));
        res
    }

    fn check(&mut self, hdrs: &str) -> Result<(), String> {
        let (name, is_file) = part_name(hdrs);
        if is_file || name.as_deref() == Some("file") {
            self.files += 1;
            if self.files > 1 {
                return Err("the upload has more than one file part".into());
            }
        }
        if let Some(n) = name.filter(|n| self.forbidden.iter().any(|f| f == n)) {
            return Err(format!("the `{n}` field appears after the file part"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FILE: &str = "\r\n--XX\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\nDATA";
    fn field(name: &str) -> String {
        format!("\r\n--XX\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\nv")
    }
    fn scan(body: &str, chunk: usize) -> Result<(), String> {
        let mut s = LateScan::new("XX", vec!["model".into(), "language".into()]);
        body.as_bytes().chunks(chunk).try_for_each(|c| s.feed(c))
    }

    #[test]
    fn clean_bodies_pass_at_every_chunk_size() {
        let body = format!("{FILE}{}\r\n--XX--\r\n", field("prompt"));
        for n in 1..=body.len() {
            assert!(scan(&body, n).is_ok(), "chunk {n}");
        }
    }

    #[test]
    fn late_model_second_file_and_forced_field_are_found_at_every_chunk_size() {
        let cases = [
            (format!("{FILE}{}", field("model")), "model"),
            (format!("{FILE}{}", field("language")), "language"),
            (format!("{FILE}{FILE}"), "more than one file"),
            (
                format!("{FILE}{}\r\n--XX\r\nContent-Disposition: form-data; name=\"x\"; filename=\"b\"\r\n\r\n", field("a")),
                "more than one file",
            ),
        ];
        for (body, why) in cases {
            for n in 1..=body.len() {
                let e = scan(&body, n).expect_err(why);
                assert!(e.contains(why), "{e}");
            }
        }
    }

    #[test]
    fn data_that_only_resembles_a_delimiter_is_ignored_and_the_epilogue_is_not_scanned() {
        let body = format!("{FILE}\r\n--XXtrailing\r\nbinary \r\n--X\r\n--XX\r\n--XX--\r\n{}", field("model"));
        // `\r\n--XX\r\n` followed by `\r\n--XX--`: an empty-header part named nothing, then the closing line
        assert!(scan(&body, 7).is_ok());
    }

    #[test]
    fn oversized_late_header_block_is_refused_and_memory_stays_bounded() {
        let body = format!("{FILE}\r\n--XX\r\nContent-Disposition: form-data; name=\"p\"; x=\"{}", "a".repeat(MAX_PART_HEADERS + 10));
        assert!(scan(&body, 1000).is_err());
        let mut s = LateScan::new("XX", vec![]);
        s.feed(FILE.as_bytes()).unwrap();
        for _ in 0..1000 {
            s.feed(&[7u8; 65536]).unwrap();
            assert!(s.buf.len() < 64);
        }
    }
}
