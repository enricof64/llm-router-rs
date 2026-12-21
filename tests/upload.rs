mod rigx;
use axum::Router;
use axum::extract::{DefaultBodyLimit, Multipart, State};
use axum::response::IntoResponse;
use axum::routing::post;
use futures_util::stream;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use vram_router::gateway::upload::{peak_buffered_bytes, reset_peak};

const MIB: usize = 1024 * 1024;

#[derive(Clone)]
struct Eng {
    name: String,
    fail: Arc<AtomicBool>,
    hits: Arc<AtomicUsize>,
}

/// Reads the multipart body field by field, chunk by chunk (never holds the file), reports what it saw.
async fn transcribe(State(e): State<Eng>, mut mp: Multipart) -> axum::response::Response {
    e.hits.fetch_add(1, Ordering::SeqCst);
    if e.fail.load(Ordering::SeqCst) {
        return (axum::http::StatusCode::INTERNAL_SERVER_ERROR, "boom").into_response();
    }
    let (mut model, mut file_bytes, mut sum, mut lang) = (String::new(), 0usize, 0u64, String::new());
    while let Some(mut f) = mp.next_field().await.unwrap() {
        match f.name().unwrap_or("") {
            "model" => model = f.text().await.unwrap(),
            "language" => lang = f.text().await.unwrap(),
            "file" => {
                while let Some(c) = f.chunk().await.unwrap() {
                    file_bytes += c.len();
                    sum += c.iter().map(|b| *b as u64).sum::<u64>();
                }
            }
            _ => {}
        }
    }
    axum::Json(
        serde_json::json!({"backend": e.name, "model": model, "model_seen": model, "file_bytes": file_bytes, "sum": sum, "language": lang}),
    )
    .into_response()
}

struct World {
    rig: rigx::XRig,
    fail: std::collections::HashMap<String, Arc<AtomicBool>>,
    hits: std::collections::HashMap<String, Arc<AtomicUsize>>,
}

async fn world(cfg: &str) -> World {
    let fail: Arc<Mutex<std::collections::HashMap<String, Arc<AtomicBool>>>> = Default::default();
    let hits: Arc<Mutex<std::collections::HashMap<String, Arc<AtomicUsize>>>> = Default::default();
    let (f2, h2) = (fail.clone(), hits.clone());
    let rig = rigx::rig(cfg, move |n| {
        let e = Eng { name: n.into(), fail: Default::default(), hits: Default::default() };
        f2.lock().unwrap().insert(n.into(), e.fail.clone());
        h2.lock().unwrap().insert(n.into(), e.hits.clone());
        Router::new().route("/audio/transcriptions", post(transcribe)).layer(DefaultBodyLimit::disable()).with_state(e)
    })
    .await;
    let (fail, hits) = (fail.lock().unwrap().clone(), hits.lock().unwrap().clone());
    World { rig, fail, hits }
}

/// Deterministic payload; `n` bytes in 64 KiB chunks. Returns (stream, expected byte sum).
fn payload(n: usize) -> (reqwest::Body, u64) {
    let chunk: Vec<u8> = (0..64 * 1024).map(|i| (i % 251) as u8).collect();
    let per_chunk: u64 = chunk.iter().map(|b| *b as u64).sum();
    let full = n / chunk.len();
    let rem = n % chunk.len();
    let sum = per_chunk * full as u64 + chunk[..rem].iter().map(|b| *b as u64).sum::<u64>();
    let bytes = bytes::Bytes::from(chunk);
    let s = stream::iter(
        (0..full)
            .map(move |_| Ok::<_, std::io::Error>(bytes.clone()))
            .chain(std::iter::once_with(move || Ok(bytes::Bytes::from((0..rem).map(|i| (i % 251) as u8).collect::<Vec<u8>>())))),
    );
    (reqwest::Body::wrap_stream(s), sum)
}

fn form(model: &str, n: usize, known_len: bool, file_first: bool) -> (reqwest::multipart::Form, u64) {
    let (body, sum) = payload(n);
    let part =
        if known_len { reqwest::multipart::Part::stream_with_length(body, n as u64) } else { reqwest::multipart::Part::stream(body) }
            .file_name("a.wav")
            .mime_str("audio/wav")
            .unwrap();
    let f = reqwest::multipart::Form::new();
    let f = if file_first {
        f.part("file", part).text("model", model.to_string())
    } else {
        f.text("language", "it").text("model", model.to_string()).part("file", part)
    };
    (f, sum)
}

async fn post_form(w: &World, f: reqwest::multipart::Form) -> reqwest::Response {
    reqwest::Client::new().post(format!("http://{}/v1/audio/transcriptions", w.rig.addr)).multipart(f).send().await.unwrap()
}

static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[tokio::test]
async fn hundred_mib_upload_streams_with_bounded_memory_and_model_rewritten() {
    let _g = SERIAL.lock().await;
    let w = world(rigx::CFG).await;
    reset_peak();
    let (f, sum) = form("whisper-1", 100 * MIB, true, false);
    let r = post_form(&w, f).await;
    assert_eq!(r.status(), 200);
    let v: serde_json::Value = r.json().await.unwrap();
    assert_eq!(v["backend"], "whisper");
    assert_eq!(v["model_seen"], "whisper-up", "model rewritten to the upstream id");
    assert_eq!(v["language"], "it", "fields before model pass through");
    assert_eq!(v["file_bytes"], 100 * MIB);
    assert_eq!(v["sum"], sum, "file bytes pass through unchanged");
    let peak = peak_buffered_bytes();
    assert!(peak > 0, "streaming path was not used");
    assert!(peak < 4 * MIB, "peak in-flight upload bytes {peak} should stay far below the 100 MiB body");
}

#[tokio::test]
async fn chunked_upload_above_threshold_streams() {
    let _g = SERIAL.lock().await;
    let w = world(rigx::CFG).await;
    reset_peak();
    let (f, sum) = form("whisper-1", 5 * MIB, false, false);
    let v: serde_json::Value = post_form(&w, f).await.json().await.unwrap();
    assert_eq!(v["model_seen"], "whisper-up");
    assert_eq!(v["file_bytes"], 5 * MIB);
    assert_eq!(v["sum"], sum);
    assert!(peak_buffered_bytes() > 0 && peak_buffered_bytes() < 4 * MIB);
}

#[tokio::test]
async fn model_after_file_is_400_and_engine_untouched() {
    let _g = SERIAL.lock().await;
    let cfg = rigx::CFG.replace("max_retryable_body_bytes = 1048576", "max_retryable_body_bytes = 65536");
    let w = world(&cfg).await;
    let (f, _) = form("whisper-1", 300 * 1024, true, true);
    let r = post_form(&w, f).await;
    assert_eq!(r.status(), 400);
    let body = r.text().await.unwrap();
    assert!(body.contains("before the file"), "{body}");
    assert_eq!(w.hits["whisper"].load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn unknown_model_streamed_is_404() {
    let _g = SERIAL.lock().await;
    let w = world(rigx::CFG).await;
    let (f, _) = form("nope", 2 * MIB, true, false);
    assert_eq!(post_form(&w, f).await.status(), 404);
}

#[tokio::test]
async fn streamed_upload_has_no_fallback_after_start() {
    let _g = SERIAL.lock().await;
    let w = world(rigx::CFG).await;
    w.fail["whisper"].store(true, Ordering::SeqCst);
    let (f, _) = form("whisper-1", 3 * MIB, true, false);
    let r = post_form(&w, f).await;
    // 500 as is, or 502 when the engine answered before reading the whole body and reset the connection.
    assert!(matches!(r.status().as_u16(), 500 | 502), "error is returned, got {}", r.status());
    assert_eq!(w.hits["stt-fallback"].load(Ordering::SeqCst), 0, "no replay on a fallback backend");
}

#[tokio::test]
async fn upload_over_max_upload_bytes_is_413() {
    let _g = SERIAL.lock().await;
    let cfg = rigx::CFG.replace("ws_idle_timeout_s = 300", "max_upload_bytes = 2097152");
    let w = world(&cfg).await;
    let (f, _) = form("whisper-1", 3 * MIB, true, false);
    assert_eq!(post_form(&w, f).await.status(), 413);
}

#[tokio::test]
async fn small_upload_stays_buffered_and_falls_back() {
    let _g = SERIAL.lock().await;
    let w = world(rigx::CFG).await;
    w.fail["whisper"].store(true, Ordering::SeqCst);
    reset_peak();
    for known in [true, false] {
        let (f, sum) = form("whisper-1", 200 * 1024, known, false);
        let r = post_form(&w, f).await;
        assert_eq!(r.status(), 200, "buffered path replays on the fallback (known_len={known})");
        let v: serde_json::Value = r.json().await.unwrap();
        assert_eq!(v["backend"], "stt-fallback");
        assert_eq!(v["model_seen"], "stt-fallback-up");
        assert_eq!(v["sum"], sum);
    }
    assert_eq!(peak_buffered_bytes(), 0, "streaming path not used for small bodies");
}

#[tokio::test]
async fn transcription_response_model_is_the_requested_alias() {
    let _g = SERIAL.lock().await;
    let w = world(rigx::CFG).await;
    let (f, _sum) = form("whisper-1", MIB, false, false);
    let v: serde_json::Value = post_form(&w, f).await.json().await.unwrap();
    assert_eq!(v["model"], "whisper-1", "response `model` reports the alias the client asked for");
    assert_eq!(v["model_seen"], "whisper-up", "the engine still received the upstream id");
}
