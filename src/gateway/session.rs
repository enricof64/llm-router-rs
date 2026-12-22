//! Session affinity headers (ARCHITECTURE §20, "Session affinity").
//!
//! An engine that keeps one KV slot per conversation (it pins a conversation to a slot only when the request names a
//! session) reads the session from the first of [`SESSION_HEADERS`] that is set, else from the body field `session_id`.
//! The router forwards these headers to **local** engines only (never to `tier = "remote"` models), after validating the
//! value, and records a short hash of the effective session on the request record. The raw id is never logged or stored.
use axum::http::{HeaderMap, HeaderValue};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// Session headers in the order an engine consults them.
pub const SESSION_HEADERS: [&str; 6] =
    ["x-llm-flow-id", "x-claude-code-session-id", "x-session-id", "x-session-affinity", "x-grok-conv-id", "x-grok-session-id"];
/// Longest accepted session id, bytes.
pub const MAX_LEN: usize = 256;

/// A session id is 1..=256 printable ASCII bytes (0x20..=0x7E); anything else is dropped, never repaired.
pub fn valid(b: &[u8]) -> bool {
    !b.is_empty() && b.len() <= MAX_LEN && b.iter().all(|c| (0x20..=0x7e).contains(c))
}

fn header_id(v: &HeaderValue) -> Option<&str> {
    valid(v.as_bytes()).then(|| std::str::from_utf8(v.as_bytes()).ok()).flatten()
}

/// The session the engine will key on: the first valid session header (its first value), else a valid string `session_id`
/// in the body.
pub fn effective(h: &HeaderMap, body: Option<&Value>) -> Option<String> {
    for n in SESSION_HEADERS {
        if let Some(id) = h.get(n).and_then(header_id) {
            return Some(id.to_string());
        }
    }
    let id = body?.get("session_id")?.as_str()?;
    valid(id.as_bytes()).then(|| id.to_string())
}

/// First 8 hex digits of sha256 of the session id: enough to tell sessions apart on a dashboard, useless as a credential.
pub fn short_hash(id: &str) -> String {
    hex::encode(Sha256::digest(id.as_bytes()))[..8].to_string()
}

/// Add the valid session headers (first value of each) to an upstream request when the target is a local engine.
pub fn forward(mut rb: reqwest::RequestBuilder, h: &HeaderMap, local: bool) -> reqwest::RequestBuilder {
    if !local {
        return rb;
    }
    for n in SESSION_HEADERS {
        if let Some(v) = h.get(n).filter(|v| valid(v.as_bytes())) {
            rb = rb.header(n, v);
        }
    }
    rb
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(pairs: &[(&str, &str)]) -> HeaderMap {
        let mut h = HeaderMap::new();
        for (k, v) in pairs {
            h.append(axum::http::HeaderName::from_bytes(k.as_bytes()).unwrap(), HeaderValue::from_str(v).unwrap());
        }
        h
    }

    #[test]
    fn validation_rules() {
        assert!(valid(b"abc-123 x"));
        assert!(!valid(b""));
        assert!(!valid(&[b'a'; 257]));
        assert!(valid(&[b'a'; 256]));
        assert!(!valid(b"a\tb"));
        assert!(!valid("caf\u{e9}".as_bytes()));
        assert!(!valid(b"a\x7fb"));
    }

    #[test]
    fn effective_follows_engine_order_then_body() {
        let h = map(&[("x-session-id", "s3"), ("x-claude-code-session-id", "s2")]);
        assert_eq!(effective(&h, None).as_deref(), Some("s2"));
        let h = map(&[("x-grok-session-id", "g")]);
        let body = serde_json::json!({"session_id": "b"});
        assert_eq!(effective(&h, Some(&body)).as_deref(), Some("g"));
        assert_eq!(effective(&HeaderMap::new(), Some(&body)).as_deref(), Some("b"));
        assert_eq!(effective(&HeaderMap::new(), Some(&serde_json::json!({"session_id": 5}))), None);
        // an invalid earlier header is skipped, not repaired
        let mut h = HeaderMap::new();
        h.append("x-llm-flow-id", HeaderValue::from_bytes(b"a\tb").unwrap());
        h.append("x-session-id", HeaderValue::from_static("ok"));
        assert_eq!(effective(&h, None).as_deref(), Some("ok"));
    }

    #[test]
    fn hash_is_eight_hex_and_stable() {
        let a = short_hash("session-1");
        assert_eq!(a.len(), 8);
        assert!(a.bytes().all(|c| c.is_ascii_hexdigit()));
        assert_eq!(a, short_hash("session-1"));
        assert_ne!(a, short_hash("session-2"));
    }

    #[test]
    fn forward_is_local_only_and_first_value_only() {
        let mut h = map(&[("x-session-id", "one"), ("x-llm-flow-id", "flow")]);
        h.append("x-session-id", HeaderValue::from_static("two"));
        let build = |local| forward(reqwest::Client::new().post("http://127.0.0.1:1/"), &h, local).build().unwrap();
        assert!(build(false).headers().is_empty());
        let r = build(true);
        assert_eq!(r.headers().get_all("x-session-id").iter().count(), 1);
        assert_eq!(r.headers()["x-session-id"], "one");
        assert_eq!(r.headers()["x-llm-flow-id"], "flow");
    }
}
