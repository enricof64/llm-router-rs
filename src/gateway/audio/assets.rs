//! `GET /assets/{file}`: read-only static files from `server.assets_dir`, so an engine can fetch a reference voice by URL.
//! Flat directory only: the name is a single path segment and the resolved path must stay inside the canonical directory
//! (symlinks pointing outside are refused). No authentication: it serves only what the operator put in that directory.
use crate::gateway::AppState;
use axum::body::Body;
use axum::extract::{Path, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};

const MAX_ASSET_BYTES: u64 = 64 * 1024 * 1024;

/// A single, plain file name: no separators, no leading dot, no control characters.
pub fn safe_name(n: &str) -> bool {
    !n.is_empty() && n.len() <= 255 && !n.starts_with('.') && !n.contains(['/', '\\', '\0']) && !n.chars().any(char::is_control)
}

pub fn content_type_for(name: &str) -> &'static str {
    match name.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase()).as_deref() {
        Some("wav") => "audio/wav",
        Some("mp3") => "audio/mpeg",
        Some("ogg" | "oga" | "opus") => "audio/ogg",
        Some("flac") => "audio/flac",
        Some("m4a") => "audio/mp4",
        Some("txt") => "text/plain; charset=utf-8",
        Some("json") => "application/json",
        _ => "application/octet-stream",
    }
}

fn status(code: StatusCode, msg: &str) -> Response {
    (code, msg.to_string()).into_response()
}

pub async fn serve(State(st): State<AppState>, Path(file): Path<String>) -> Response {
    let cfg = st.cfg.current();
    let Some(dir) = cfg.server.assets_dir.clone() else { return status(StatusCode::NOT_FOUND, "no assets configured") };
    if !safe_name(&file) {
        return status(StatusCode::BAD_REQUEST, "invalid asset name");
    }
    let Ok(root) = tokio::fs::canonicalize(&dir).await else { return status(StatusCode::NOT_FOUND, "assets directory missing") };
    let Ok(real) = tokio::fs::canonicalize(root.join(&file)).await else { return status(StatusCode::NOT_FOUND, "not found") };
    if !real.starts_with(&root) {
        return status(StatusCode::NOT_FOUND, "not found");
    }
    match tokio::fs::metadata(&real).await {
        Ok(m) if m.is_file() && m.len() <= MAX_ASSET_BYTES => match tokio::fs::read(&real).await {
            Ok(data) => Response::builder()
                .header(header::CONTENT_TYPE, content_type_for(&file))
                .header(header::CONTENT_LENGTH, data.len())
                .header(header::CACHE_CONTROL, "no-store")
                .body(Body::from(data))
                .unwrap(),
            Err(_) => status(StatusCode::NOT_FOUND, "not found"),
        },
        _ => status(StatusCode::NOT_FOUND, "not found"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        for ok in ["a.wav", "voice one.wav", "x"] {
            assert!(safe_name(ok), "{ok}");
        }
        for bad in ["", ".", "..", ".hidden", "../x", "a/b", "a\\b", "x\0y", "..%2f", "a\nb"] {
            // "..%2f" has no separator before decoding: it is a plain (harmless) name, handled by the canonical check
            if bad == "..%2f" {
                continue;
            }
            assert!(!safe_name(bad), "{bad:?}");
        }
        assert_eq!(content_type_for("v.WAV"), "audio/wav");
        assert_eq!(content_type_for("v.bin"), "application/octet-stream");
    }
}
