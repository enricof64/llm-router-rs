//! Header policy of the gateway (ARCHITECTURE §20, "Header forwarding").
//!
//! **Request side (client -> engine): allowlist.** The router builds every upstream request itself (new body, router-held
//! credentials), so nothing is copied by default. Only these end-to-end headers are forwarded, all of them harmless to an
//! engine and useful for tracing or content negotiation: `accept`, `accept-language`, `user-agent`, `idempotency-key`,
//! `traceparent`, `tracestate`, `x-request-id` (the router's own sanitised id). The client's `authorization`, `cookie`,
//! `proxy-authorization`, `x-api-key`, `host`, `content-*`, `accept-encoding`, `forwarded`/`x-forwarded-*`, hop-by-hop
//! headers and the internal trusted marker are never forwarded; the engine credential comes from the driver's endpoint only.
//!
//! **Response side (engine -> client): denylist.** Hop-by-hop headers (RFC 9110 §7.6.1, and every name listed in the
//! upstream `Connection` header) and `content-length` (the body may be rewritten or re-framed) are dropped. When the body
//! is transformed (alias rewrite, Responses translation) representation validators and digests that describe the original
//! bytes (`etag`, `content-md5`, `digest`, `content-digest`, `repr-digest`) are dropped too.
use axum::http::{HeaderMap, HeaderName, header};

/// End-to-end request headers forwarded to engines.
pub const FORWARDED_REQUEST_HEADERS: &[&str] =
    &["accept", "accept-language", "user-agent", "idempotency-key", "traceparent", "tracestate", "x-request-id"];

const HOP_BY_HOP: &[&str] =
    &["connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer", "transfer-encoding", "upgrade"];
const STALE_WHEN_TRANSFORMED: &[&str] = &["etag", "content-md5", "digest", "content-digest", "repr-digest"];

/// Add the allowlisted client headers to an upstream request.
pub fn forward_request_headers(mut rb: reqwest::RequestBuilder, h: &HeaderMap) -> reqwest::RequestBuilder {
    for name in FORWARDED_REQUEST_HEADERS {
        for v in h.get_all(*name) {
            rb = rb.header(*name, v);
        }
    }
    rb
}

/// Should this upstream response header be copied to the client? `listed` are the names the upstream put in `Connection`.
pub fn keep_response_header(name: &HeaderName, listed: &[String], transformed: bool) -> bool {
    let n = name.as_str();
    if n == "content-length" || HOP_BY_HOP.contains(&n) || listed.iter().any(|l| l == n) {
        return false;
    }
    !(transformed && STALE_WHEN_TRANSFORMED.contains(&n))
}

/// Header names an upstream response lists in `Connection` (lower case).
pub fn connection_listed(h: &HeaderMap) -> Vec<String> {
    h.get_all(header::CONNECTION)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|s| s.split(','))
        .map(|t| t.trim().to_ascii_lowercase())
        .filter(|t| !t.is_empty())
        .collect()
}

/// Copy upstream response headers onto a response builder under the policy above. `skip` names are additionally dropped.
pub fn copy_response_headers(
    mut rb: axum::http::response::Builder,
    up: &HeaderMap,
    transformed: bool,
    skip: &[&HeaderName],
) -> axum::http::response::Builder {
    let listed = connection_listed(up);
    rb = rb.extension(super::limits::Proxied);
    for (k, v) in up {
        if keep_response_header(k, &listed, transformed) && !skip.contains(&k) {
            rb = rb.header(k, v);
        }
    }
    rb
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    #[test]
    fn request_allowlist_drops_credentials_and_hop_by_hop() {
        let mut h = HeaderMap::new();
        for (k, v) in [
            ("authorization", "Bearer secret"),
            ("cookie", "a=b"),
            ("proxy-authorization", "x"),
            ("x-api-key", "k"),
            ("host", "router"),
            ("connection", "close"),
            ("accept-encoding", "gzip"),
            ("x-forwarded-for", "1.2.3.4"),
            ("x-vr-trusted-internal", "1"),
            ("content-type", "text/plain"),
            ("accept", "text/event-stream"),
            ("accept-language", "it"),
            ("user-agent", "t/1"),
            ("idempotency-key", "abc"),
            ("traceparent", "00-aa-bb-01"),
            ("x-request-id", "rid"),
        ] {
            h.append(k, HeaderValue::from_static(v));
        }
        h.append("accept", HeaderValue::from_static("application/json"));
        let rb = forward_request_headers(reqwest::Client::new().post("http://127.0.0.1:1/"), &h);
        let req = rb.build().unwrap();
        let mut got: Vec<String> = req.headers().keys().map(|k| k.as_str().to_string()).collect();
        got.sort();
        got.dedup();
        assert_eq!(got, ["accept", "accept-language", "idempotency-key", "traceparent", "user-agent", "x-request-id"]);
        assert_eq!(req.headers().get_all("accept").iter().count(), 2);
    }

    #[test]
    fn response_policy_strips_hop_by_hop_listed_and_stale() {
        let mut h = HeaderMap::new();
        for (k, v) in [
            ("connection", "x-private, close"),
            ("x-private", "1"),
            ("keep-alive", "timeout=5"),
            ("transfer-encoding", "chunked"),
            ("content-length", "10"),
            ("trailer", "x"),
            ("upgrade", "h2c"),
            ("etag", "\"abc\""),
            ("digest", "sha-256=x"),
            ("x-engine", "e1"),
            ("content-type", "application/json"),
        ] {
            h.append(k, HeaderValue::from_static(v));
        }
        let names = |t: bool| {
            let b = copy_response_headers(axum::http::Response::builder(), &h, t, &[]);
            let r = b.body(()).unwrap();
            let mut v: Vec<String> = r.headers().keys().map(|k| k.as_str().to_string()).collect();
            v.sort();
            v
        };
        assert_eq!(names(false), ["content-type", "digest", "etag", "x-engine"]);
        assert_eq!(names(true), ["content-type", "x-engine"]);
    }
}
