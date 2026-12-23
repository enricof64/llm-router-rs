//! Audio pipeline tests (ARCHITECTURE "Audio pipeline"): first-byte budgets, sticky engine, forced/appended fields,
//! ffmpeg normalization (fake script), duration gate, on-demand idle stop, form-TTS adapter, assets route, warm-up hooks and
//! response headers. Engines are mock axum routers; all names are generic placeholders.
use axum::extract::{DefaultBodyLimit, Multipart, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Form, Json, Router};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU16, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use vram_router::config::Config;
use vram_router::drivers::RuntimeDriver;
use vram_router::drivers::mock::{EventLog, MockDriver};
use vram_router::gateway::{AppState, public_router};
use vram_router::hardware::{GpuStats, MockMonitor};
use vram_router::scheduler::{BackendState, Scheduler};

// ---------------------------------------------------------------------------------------------------------- mock engine

#[derive(Default)]
struct EngSt {
    /// Real (non warm-up) requests received.
    hits: AtomicUsize,
    warm: AtomicUsize,
    delay_headers_ms: AtomicU64,
    delay_chunk_ms: AtomicU64,
    /// 0 = 200.
    status: AtomicU16,
    fail_503_next: AtomicUsize,
    /// After the first audio chunk the body never continues (headers were sent: the engine hangs mid-reply).
    stall_after_first: std::sync::atomic::AtomicBool,
    seen: Mutex<Vec<Value>>,
}

#[derive(Clone)]
struct Eng {
    name: String,
    st: Arc<EngSt>,
}

impl Eng {
    async fn gate(&self) -> Option<Response> {
        self.st.hits.fetch_add(1, Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(self.st.delay_headers_ms.load(Ordering::SeqCst))).await;
        if self.st.fail_503_next.try_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1)).is_ok() {
            return Some((StatusCode::SERVICE_UNAVAILABLE, "busy").into_response());
        }
        match self.st.status.load(Ordering::SeqCst) {
            0 | 200 => None,
            c => Some((StatusCode::from_u16(c).unwrap(), "forced failure").into_response()),
        }
    }
}

async fn speech(State(e): State<Eng>, Json(v): Json<Value>) -> Response {
    if v["input"] == "warm" {
        e.st.warm.fetch_add(1, Ordering::SeqCst);
        return "ok".into_response();
    }
    e.st.seen.lock().unwrap().push(v);
    if let Some(r) = e.gate().await {
        return r;
    }
    let (name, d) = (e.name.clone(), e.st.delay_chunk_ms.load(Ordering::SeqCst));
    let stall = e.st.stall_after_first.load(Ordering::SeqCst);
    let s = futures_util::stream::unfold(0u8, move |i| {
        let name = name.clone();
        async move {
            if i == 1 && stall {
                futures_util::future::pending::<()>().await;
            }
            match i {
                0 => {
                    tokio::time::sleep(Duration::from_millis(d)).await;
                    Some((Ok::<_, std::io::Error>(bytes::Bytes::from(format!("AUDIO-{name}-1;"))), 1))
                }
                1 => {
                    tokio::time::sleep(Duration::from_millis(20)).await;
                    Some((Ok(bytes::Bytes::from(format!("AUDIO-{name}-2"))), 2))
                }
                _ => None,
            }
        }
    });
    Response::builder().header("content-type", "audio/wav").body(axum::body::Body::from_stream(s)).unwrap()
}

async fn transcribe(State(e): State<Eng>, mut mp: Multipart) -> Response {
    let mut seen = serde_json::Map::new();
    while let Some(f) = mp.next_field().await.unwrap() {
        let name = f.name().unwrap_or("").to_string();
        if name == "file" {
            let data = f.bytes().await.unwrap();
            seen.insert("file_len".into(), json!(data.len()));
            seen.insert("file_head".into(), json!(String::from_utf8_lossy(&data[..data.len().min(4)])));
        } else {
            // `model` is echoed as `model_seen`: the gateway rewrites a response `model` back to the alias
            let key = if name == "model" { "model_seen".to_string() } else { name };
            seen.insert(key, json!(f.text().await.unwrap()));
        }
    }
    seen.insert("engine".into(), json!(e.name));
    let v = Value::Object(seen);
    e.st.seen.lock().unwrap().push(v.clone());
    if let Some(r) = e.gate().await {
        return r;
    }
    Json(v).into_response()
}

async fn form_tts(State(e): State<Eng>, Form(f): Form<HashMap<String, String>>) -> Response {
    e.st.seen.lock().unwrap().push(json!(f));
    if let Some(r) = e.gate().await {
        return r;
    }
    let body = format!("FORM:{}|{}", f.get("text").cloned().unwrap_or_default(), f.get("voice_url").cloned().unwrap_or_default());
    Response::builder().header("content-type", "application/octet-stream").body(axum::body::Body::from(body)).unwrap()
}

// ---------------------------------------------------------------------------------------------------------------- rig

struct W {
    addr: String,
    admin: String,
    sched: Arc<Scheduler>,
    log: EventLog,
    eng: HashMap<String, Arc<EngSt>>,
    http: reqwest::Client,
}

static N: AtomicUsize = AtomicUsize::new(0);

fn tmpdir() -> PathBuf {
    let d = std::env::temp_dir().join(format!("vr-voice-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn model(name: &str, port: u16, extra: &str) -> String {
    format!(
        "[models.{name}]\ntier=\"always_on_cpu\"\ndriver=\"process\"\ncommand=\"x\"\nport={port}\nupstream_model=\"{name}-up\"\n{extra}\n"
    )
}

fn head(dir: &std::path::Path, server_extra: &str) -> String {
    format!(
        r#"
[server]
listen="x"
admin_listen="y"
max_retryable_body_bytes = 1048576
public_base_url = "http://router.test:8080"
assets_dir = "{}"
{server_extra}
[hardware]
backend="mock"
[[hardware.gpus]]
id="gpu0"
uuid="GPU-0"
[scheduler]
drain_timeout_s = 5
vram_wait_s = 1
restart_backoff_ms = 30
"#,
        dir.join("assets").display()
    )
}

async fn world(dir: PathBuf, toml: String) -> W {
    std::fs::create_dir_all(dir.join("assets")).unwrap();
    let cfg = Arc::new(Config::parse(&toml).unwrap());
    let errs = cfg.validate();
    assert!(errs.is_empty(), "{errs:?}\n{toml}");
    let log: EventLog = Arc::new(Mutex::new(vec![]));
    let mut dd: HashMap<String, Arc<dyn RuntimeDriver>> = Default::default();
    let mut eng = HashMap::new();
    for n in cfg.models.keys() {
        let e = Eng { name: n.clone(), st: Arc::new(EngSt::default()) };
        eng.insert(n.clone(), e.st.clone());
        let app = Router::new().nest(
            "/v1",
            Router::new()
                .route("/audio/speech", post(speech))
                .route("/audio/transcriptions", post(transcribe))
                .route("/tts", post(form_tts))
                .layer(DefaultBodyLimit::disable())
                .with_state(e),
        );
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}/v1", l.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
        dd.insert(n.clone(), Arc::new(MockDriver::new(n, &base, log.clone())));
    }
    let hw = Arc::new(MockMonitor::new(
        vec![GpuStats { index: 0, uuid: "GPU-0".into(), total_mib: 16000, used_mib: 0, free_mib: 16000 }],
        1_000_000,
    ));
    let sched = Scheduler::new(cfg.clone(), hw, dd, Arc::new(Default::default()));
    sched.boot().await;
    let st = AppState::new(cfg, sched.clone());
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap().to_string();
    let app = public_router(st.clone());
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    let al = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let admin = format!("http://{}", al.local_addr().unwrap());
    let aapp = vram_router::admin::router_with_token(st, None);
    tokio::spawn(async move { axum::serve(al, aapp).await.unwrap() });
    W { addr, admin, sched, log, eng, http: reqwest::Client::new() }
}

impl W {
    fn e(&self, n: &str) -> &EngSt {
        &self.eng[n]
    }
    fn hits(&self, n: &str) -> usize {
        self.e(n).hits.load(Ordering::SeqCst)
    }
    fn count(&self, ev: &str) -> usize {
        self.log.lock().unwrap().iter().filter(|e| e.as_str() == ev).count()
    }
    fn state(&self, n: &str) -> BackendState {
        self.sched.backend(n).unwrap().state()
    }
    async fn speak(&self, model: &str, voice: &str) -> reqwest::Response {
        self.http
            .post(format!("http://{}/v1/audio/speech", self.addr))
            .json(&json!({"model": model, "input": "hello there", "voice": voice, "response_format": "wav"}))
            .send()
            .await
            .unwrap()
    }
    /// Multipart STT request: plain fields first, then the file.
    async fn stt(&self, model: &str, fields: &[(&str, &str)], file: Vec<u8>) -> reqwest::Response {
        let mut form = reqwest::multipart::Form::new().text("model", model.to_string());
        for (k, v) in fields {
            form = form.text(k.to_string(), v.to_string());
        }
        let part = reqwest::multipart::Part::bytes(file).file_name("a.wav").mime_str("audio/wav").unwrap();
        self.http.post(format!("http://{}/v1/audio/transcriptions", self.addr)).multipart(form.part("file", part)).send().await.unwrap()
    }
}

async fn eventually(what: &str, mut f: impl FnMut() -> bool) {
    let t = Instant::now();
    while t.elapsed() < Duration::from_secs(8) {
        if f() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("timed out waiting for: {what}");
}

fn hdr(r: &reqwest::Response, k: &str) -> String {
    r.headers().get(k).and_then(|v| v.to_str().ok()).unwrap_or("").to_string()
}

// ------------------------------------------------------------------------------------------- fake ffmpeg (made once)

struct Scripts {
    ok: PathBuf,
    /// Like `ok`, and records its arguments in `<script>.args`. Used by ONE test only: a script shared between tests that
    /// writes a fixed file would be truncated by concurrent invocations (the file read back could be empty).
    probe: PathBuf,
    fail: PathBuf,
}

/// Fake `ffmpeg` scripts are written once, before any test spawns a child (avoids "text file busy" races).
fn scripts() -> &'static Scripts {
    static S: OnceLock<Scripts> = OnceLock::new();
    S.get_or_init(|| {
        let d = tmpdir();
        let mk = |name: &str, body: &str| {
            use std::os::unix::fs::PermissionsExt;
            let p = d.join(name);
            std::fs::write(&p, format!("#!/bin/sh\n{body}\n")).unwrap();
            std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
            p
        };
        Scripts {
            // 2 s of "16 kHz mono" (64 044 bytes = 44 header + 64 000 data), recognisable by its first bytes
            ok: mk("ffmpeg-ok", "cat > /dev/null\nprintf NORM\nhead -c 64040 /dev/zero"),
            probe: mk("ffmpeg-probe", "echo \"$@\" > \"$0.args\"\ncat > /dev/null\nprintf NORM\nhead -c 64040 /dev/zero"),
            fail: mk("ffmpeg-fail", "cat > /dev/null\necho 'invalid data found' >&2\nexit 1"),
        }
    })
}

// ------------------------------------------------------------------------------------------------------------ TTS tests

fn tts_cfg(dir: &std::path::Path, main_extra: &str, fb_extra: &str) -> String {
    tts_cfg_raw(
        dir,
        main_extra,
        &model("tts-fallback", 9102, &format!("response_headers = {{ \"X-Engine\" = \"tts-fallback\" }}\n{fb_extra}")),
    )
}

fn tts_cfg_raw(dir: &std::path::Path, main_extra: &str, fallback_model: &str) -> String {
    format!(
        "{}{}{}{}",
        head(dir, ""),
        model(
            "tts-main",
            9101,
            &format!(
                "autostart = true\nresponse_headers = {{ \"X-Engine\" = \"tts-main\", \"Content-Type\" = \"text/plain\" }}\n{main_extra}"
            )
        ),
        fallback_model,
        r#"
[aliases.tts]
strategy = "pinned"
target = "tts-main"
fallbacks = ["tts-fallback"]
overrides = { voice = "forced-voice" }
response_headers = { "X-Alias-Header" = "from-alias" }
"#
    )
}

#[tokio::test]
async fn forced_voice_streamed_body_and_response_headers() {
    let w = world(tmpdir(), tts_cfg(&tmpdir(), "", "")).await;
    let r = w.speak("tts", "client-voice").await;
    assert_eq!(r.status(), 200);
    assert_eq!(hdr(&r, "x-engine"), "tts-main");
    assert_eq!(hdr(&r, "x-alias-header"), "from-alias");
    // a configured header never replaces content headers
    assert_eq!(hdr(&r, "content-type"), "audio/wav");
    assert_eq!(r.text().await.unwrap(), "AUDIO-tts-main-1;AUDIO-tts-main-2");
    // the client asked for another voice; the engine saw the forced one
    assert_eq!(w.e("tts-main").seen.lock().unwrap()[0]["voice"], "forced-voice");
    assert_eq!(w.e("tts-main").seen.lock().unwrap()[0]["model"], "tts-main-up");
    assert_eq!(w.hits("tts-fallback"), 0);
}

#[tokio::test]
async fn first_byte_timeout_before_headers_falls_back() {
    let dir = tmpdir();
    let w = world(dir.clone(), tts_cfg(&dir, "first_byte_timeout_ms = 300", "")).await;
    w.e("tts-main").delay_headers_ms.store(1500, Ordering::SeqCst);
    let t = Instant::now();
    let r = w.speak("tts", "v").await;
    assert_eq!(r.status(), 200);
    assert_eq!(hdr(&r, "x-engine"), "tts-fallback");
    assert_eq!(r.text().await.unwrap(), "AUDIO-tts-fallback-1;AUDIO-tts-fallback-2");
    assert!(t.elapsed() < Duration::from_millis(1400), "did not wait for the slow engine");
    assert_eq!(w.hits("tts-main"), 1);
    // the fallback is an on-demand engine: the request started it
    assert_eq!(w.count("start:tts-fallback"), 1);
}

#[tokio::test]
async fn first_byte_timeout_applies_to_the_first_body_chunk_of_a_stream() {
    let dir = tmpdir();
    let w = world(dir.clone(), tts_cfg(&dir, "first_byte_timeout_ms = 300", "")).await;
    // headers are sent at once, the first audio chunk is late
    w.e("tts-main").delay_chunk_ms.store(1500, Ordering::SeqCst);
    let r = w.speak("tts", "v").await;
    assert_eq!(hdr(&r, "x-engine"), "tts-fallback");
    assert_eq!(r.text().await.unwrap(), "AUDIO-tts-fallback-1;AUDIO-tts-fallback-2");
}

#[tokio::test]
async fn upstream_503_falls_back_with_streaming_body_and_never_mixes_engines() {
    let dir = tmpdir();
    let w = world(dir.clone(), tts_cfg(&dir, "", "")).await;
    w.e("tts-main").status.store(503, Ordering::SeqCst);
    let r = w.speak("tts", "v").await;
    assert_eq!(r.status(), 200);
    assert_eq!(hdr(&r, "x-engine"), "tts-fallback");
    let body = r.text().await.unwrap();
    assert!(!body.contains("tts-main"), "{body}");
    assert_eq!(body, "AUDIO-tts-fallback-1;AUDIO-tts-fallback-2");
    // when everything fails the client gets the last engine's error, not a hang
    w.e("tts-fallback").status.store(503, Ordering::SeqCst);
    assert_eq!(w.speak("tts", "v").await.status(), 503);
}

#[tokio::test]
async fn sticky_engine_waits_longer_retries_503_once_and_keeps_the_voice() {
    let dir = tmpdir();
    let extra = "first_byte_timeout_ms = 300\nsticky_s = 60\nsticky_first_byte_ms = 5000\nretry_503_once_when_sticky = true";
    let w = world(dir.clone(), tts_cfg(&dir, extra, "")).await;
    // piece 1 is served by the main engine: it is now sticky for this alias
    let r = w.speak("tts", "v").await;
    assert_eq!(hdr(&r, "x-engine"), "tts-main");
    r.bytes().await.unwrap();
    assert!(w.sched.backend("tts-main").is_some());

    // pieces 2..4 hit a slow engine (1.2 s, far above the 300 ms plain budget): the sticky wait keeps them on the same engine
    w.e("tts-main").delay_headers_ms.store(1200, Ordering::SeqCst);
    for _ in 0..3 {
        let r = w.speak("tts", "v").await;
        assert_eq!(hdr(&r, "x-engine"), "tts-main", "voice must not change mid-reply");
        r.bytes().await.unwrap();
    }
    assert_eq!(w.hits("tts-fallback"), 0);
    assert_eq!(w.count("start:tts-fallback"), 0);

    // one 503 is retried once on the same engine
    w.e("tts-main").delay_headers_ms.store(0, Ordering::SeqCst);
    let before = w.hits("tts-main");
    w.e("tts-main").fail_503_next.store(1, Ordering::SeqCst);
    let r = w.speak("tts", "v").await;
    assert_eq!(hdr(&r, "x-engine"), "tts-main");
    r.bytes().await.unwrap();
    assert_eq!(w.hits("tts-main") - before, 2);
    assert_eq!(w.hits("tts-fallback"), 0);

    // a persistent 503 is tried twice, then the request falls back
    let before = w.hits("tts-main");
    w.e("tts-main").status.store(503, Ordering::SeqCst);
    let r = w.speak("tts", "v").await;
    assert_eq!(hdr(&r, "x-engine"), "tts-fallback");
    r.bytes().await.unwrap();
    assert_eq!(w.hits("tts-main") - before, 2);
}

#[tokio::test]
async fn not_sticky_means_no_retry_and_no_long_wait() {
    let dir = tmpdir();
    let extra = "sticky_s = 60\nsticky_first_byte_ms = 5000\nretry_503_once_when_sticky = true\nfirst_byte_timeout_ms = 300";
    let w = world(dir.clone(), tts_cfg(&dir, extra, "")).await;
    // no success yet: a single 503 goes straight to the fallback
    w.e("tts-main").fail_503_next.store(1, Ordering::SeqCst);
    let r = w.speak("tts", "v").await;
    assert_eq!(hdr(&r, "x-engine"), "tts-fallback");
    assert_eq!(w.hits("tts-main"), 1);
}

// ------------------------------------------------------------------------------------------------------------ STT tests

fn stt_cfg(dir: &std::path::Path, server_extra: &str, main_extra: &str, fb_extra: &str, alias_extra: &str) -> String {
    format!(
        "{}{}{}\n[aliases.stt]\nstrategy = \"pinned\"\ntarget = \"stt-main\"\nfallbacks = [\"stt-fallback\"]\n{alias_extra}\n",
        head(dir, server_extra),
        model("stt-main", 9111, &format!("autostart = true\n{main_extra}")),
        model("stt-fallback", 9112, fb_extra),
    )
}

const DICT: &str = "appends = { prompt = \"dictionary words\" }\noverrides = { language = \"xx\" }";

#[tokio::test]
async fn multipart_prompt_append_and_forced_field_buffered() {
    let dir = tmpdir();
    let w = world(dir.clone(), stt_cfg(&dir, "", "", "", DICT)).await;
    let r = w.stt("stt", &[("prompt", "client prompt"), ("language", "it")], vec![1; 100]).await;
    assert_eq!(r.status(), 200);
    let v: Value = r.json().await.unwrap();
    assert_eq!(v["prompt"], "client prompt dictionary words");
    assert_eq!(v["language"], "xx");
    assert_eq!(v["model_seen"], "stt-main-up");
    assert_eq!(v["file_len"], 100);
    // no prompt from the client: the field is created
    let v: Value = w.stt("stt", &[], vec![1; 10]).await.json().await.unwrap();
    assert_eq!(v["prompt"], "dictionary words");
    assert_eq!(v["language"], "xx");
}

#[tokio::test]
async fn multipart_edits_in_the_streaming_upload_path() {
    let dir = tmpdir();
    let w = world(
        dir.clone(),
        stt_cfg(&dir, "", "", "", DICT).replace("max_retryable_body_bytes = 1048576", "max_retryable_body_bytes = 4096"),
    )
    .await;
    let big = vec![7u8; 600 * 1024];
    let v: Value = w.stt("stt", &[("language", "it"), ("prompt", "client prompt")], big.clone()).await.json().await.unwrap();
    assert_eq!(v["engine"], "stt-main");
    assert_eq!(v["prompt"], "client prompt dictionary words");
    assert_eq!(v["language"], "xx");
    assert_eq!(v["model_seen"], "stt-main-up");
    assert_eq!(v["file_len"], big.len());
    // missing fields are inserted before the file part
    let v: Value = w.stt("stt", &[], big.clone()).await.json().await.unwrap();
    assert_eq!(v["prompt"], "dictionary words");
    assert_eq!(v["language"], "xx");
    assert_eq!(v["file_len"], big.len());
    // no edits configured: only the model changes (the old behaviour)
    let w2 =
        world(dir.clone(), stt_cfg(&dir, "", "", "", "").replace("max_retryable_body_bytes = 1048576", "max_retryable_body_bytes = 4096"))
            .await;
    let v: Value = w2.stt("stt", &[("language", "it")], big.clone()).await.json().await.unwrap();
    assert_eq!(v["language"], "it");
    assert_eq!(v["file_len"], big.len());
}

#[tokio::test]
async fn ffmpeg_normalization_with_a_fake_binary() {
    let s = scripts();
    let dir = tmpdir();
    let server = format!("ffmpeg_bin = \"{}\"", s.probe.display());
    let w = world(dir.clone(), stt_cfg(&dir, &server, "audio_normalize = \"wav16k_mono\"", "", "")).await;
    let v: Value = w.stt("stt", &[], vec![9; 5000]).await.json().await.unwrap();
    assert_eq!(v["file_head"], "NORM", "the engine got the converter's output");
    assert_eq!(v["file_len"], 64044);
    let args = std::fs::read_to_string(format!("{}.args", s.probe.display())).unwrap();
    for a in ["-nostdin", "pipe:0", "pipe:1", "16000", "-ac 1", "wav"] {
        assert!(args.contains(a), "{a} missing in {args}");
    }
}

#[tokio::test]
async fn missing_ffmpeg_is_a_clear_error_unless_optional() {
    let dir = tmpdir();
    let server = "ffmpeg_bin = \"/nonexistent/ffmpeg\"";
    let w = world(dir.clone(), stt_cfg(&dir, server, "audio_normalize = \"wav16k_mono\"", "", "")).await;
    let r = w.stt("stt", &[], vec![9; 100]).await;
    // stt-main is the only candidate that normalizes; the fallback does not, so it answers... unless gated. Here it answers.
    assert_eq!(r.status(), 200);
    assert_eq!(r.json::<Value>().await.unwrap()["engine"], "stt-fallback");
    // with no other candidate the error is explicit
    let toml = format!(
        "{}{}\n[aliases.solo]\nstrategy = \"pinned\"\ntarget = \"stt-main\"\n",
        head(&dir, server),
        model("stt-main", 9111, "autostart = true\naudio_normalize = \"wav16k_mono\"")
    );
    let w = world(tmpdir(), toml.replace(&dir.join("assets").display().to_string(), "/tmp/none")).await;
    let r = w.stt("solo", &[], vec![9; 100]).await;
    assert_eq!(r.status(), 500);
    let v: Value = r.json().await.unwrap();
    assert_eq!(v["error"]["type"], "normalize_unavailable");
    assert_eq!(w.hits("stt-main"), 0);
    // optional: the original audio is passed through
    let toml = format!(
        "{}{}\n[aliases.solo]\nstrategy = \"pinned\"\ntarget = \"stt-main\"\n",
        head(&dir, server),
        model("stt-main", 9111, "autostart = true\naudio_normalize = \"wav16k_mono\"\naudio_normalize_optional = true")
    );
    let w = world(tmpdir(), toml).await;
    let v: Value = w.stt("solo", &[], vec![b'Q'; 100]).await.json().await.unwrap();
    assert_eq!(v["file_head"], "QQQQ");
    assert_eq!(v["file_len"], 100);
}

#[tokio::test]
async fn failed_conversion_is_a_client_error() {
    let s = scripts();
    let dir = tmpdir();
    let server = format!("ffmpeg_bin = \"{}\"", s.fail.display());
    let toml = format!(
        "{}{}\n[aliases.solo]\nstrategy = \"pinned\"\ntarget = \"stt-main\"\n",
        head(&dir, &server),
        model("stt-main", 9111, "autostart = true\naudio_normalize = \"wav16k_mono\"")
    );
    let w = world(dir, toml).await;
    let r = w.stt("solo", &[], vec![1; 100]).await;
    assert_eq!(r.status(), 400);
    let v: Value = r.json().await.unwrap();
    assert_eq!(v["error"]["type"], "normalize_failed");
    assert!(v["error"]["message"].as_str().unwrap().contains("invalid data"), "{v}");
}

#[tokio::test]
async fn fallback_gate_refuses_long_audio_with_a_clear_503() {
    let s = scripts();
    let dir = tmpdir();
    let server = format!("ffmpeg_bin = \"{}\"", s.ok.display());
    // the fake converter always yields 2 s of audio
    let norm = "audio_normalize = \"wav16k_mono\"";
    let w = world(dir.clone(), stt_cfg(&dir, &server, norm, &format!("{norm}\nfallback_max_audio_s = 1.0"), "")).await;
    w.e("stt-main").status.store(500, Ordering::SeqCst);
    let r = w.stt("stt", &[], vec![1; 100]).await;
    assert_eq!(r.status(), 503);
    let v: Value = r.json().await.unwrap();
    assert_eq!(v["error"]["type"], "audio_too_long_for_fallback");
    let m = v["error"]["message"].as_str().unwrap();
    assert!(m.contains("stt-fallback") && m.contains("2.0"), "{m}");
    assert_eq!(w.hits("stt-fallback"), 0, "the fallback must not even be started");
    assert_eq!(w.count("start:stt-fallback"), 0);
    // main healthy: the gate never matters
    w.e("stt-main").status.store(0, Ordering::SeqCst);
    assert_eq!(w.stt("stt", &[], vec![1; 100]).await.status(), 200);

    // a higher limit lets the fallback answer
    let w = world(dir.clone(), stt_cfg(&dir, &server, norm, &format!("{norm}\nfallback_max_audio_s = 5.0"), "")).await;
    w.e("stt-main").status.store(500, Ordering::SeqCst);
    let v: Value = w.stt("stt", &[], vec![1; 100]).await.json().await.unwrap();
    assert_eq!(v["engine"], "stt-fallback");
}

#[tokio::test]
async fn duration_gate_without_normalization_uses_the_size_heuristic() {
    let dir = tmpdir();
    // 16 000 B/s heuristic: 48 000 B = 3 s, 8 000 B = 0.5 s
    let w = world(dir.clone(), stt_cfg(&dir, "", "", "fallback_max_audio_s = 1.0", "")).await;
    w.e("stt-main").status.store(500, Ordering::SeqCst);
    assert_eq!(w.stt("stt", &[], vec![3; 48_000]).await.status(), 503);
    let v: Value = w.stt("stt", &[], vec![3; 8_000]).await.json().await.unwrap();
    assert_eq!(v["engine"], "stt-fallback");
}

#[tokio::test]
async fn request_timeout_grows_with_the_audio_duration() {
    let dir = tmpdir();
    let main = "request_timeout_base_s = 0.2\nrequest_timeout_per_audio_s = 0.2";
    let w = world(dir.clone(), stt_cfg(&dir, "", main, "", "")).await;
    w.e("stt-main").delay_headers_ms.store(700, Ordering::SeqCst);
    // 0.5 s of audio: 0.2 + 0.1 = 0.3 s, the engine needs 0.7 s -> fallback
    let v: Value = w.stt("stt", &[], vec![3; 8_000]).await.json().await.unwrap();
    assert_eq!(v["engine"], "stt-fallback");
    // 6 s of audio: 0.2 + 1.2 = 1.4 s, the main engine makes it
    let v: Value = w.stt("stt", &[], vec![3; 96_000]).await.json().await.unwrap();
    assert_eq!(v["engine"], "stt-main");
}

// ----------------------------------------------------------------------------------------------- on-demand idle stop

#[tokio::test]
async fn on_demand_fallback_is_idle_stopped_and_restarted_on_demand() {
    let dir = tmpdir();
    // a container-driver style helper: not autostart, stopped after 1 s idle
    let fb = r#"
[models.tts-fallback]
tier = "always_on_cpu"
driver = "container"
container = "fb"
base_url = "http://unused/v1"
helper_socket = "/tmp/none.sock"
upstream_model = "fb"
ttl_idle_s = 1
response_headers = { "X-Engine" = "tts-fallback" }
"#;
    let toml = tts_cfg_raw(&dir, "", fb);
    let w = world(dir, toml).await;
    assert_eq!(w.state("tts-fallback"), BackendState::Stopped);
    // an idle, never-used on-demand model is not touched, and neither is the autostart main engine
    w.sched.housekeeping_pass().await;
    assert_eq!(w.state("tts-main"), BackendState::Hot);

    // main down -> the fallback starts on demand; it is slow, so the request is in flight across the idle window
    w.e("tts-main").status.store(503, Ordering::SeqCst);
    w.e("tts-fallback").delay_chunk_ms.store(1800, Ordering::SeqCst);
    let h = w.http.clone();
    let url = format!("http://{}/v1/audio/speech", w.addr);
    let req = tokio::spawn(async move {
        let r = h.post(url).json(&json!({"model": "tts", "input": "x", "voice": "v"})).send().await.unwrap();
        (r.status(), r.text().await.unwrap())
    });
    eventually("fallback started", || w.state("tts-fallback") == BackendState::Hot).await;
    // passes while a request is in flight (> ttl): never stopped
    let t = Instant::now();
    while t.elapsed() < Duration::from_millis(1500) {
        w.sched.housekeeping_pass().await;
        assert_eq!(w.state("tts-fallback"), BackendState::Hot, "stopped under a running request");
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let (status, body) = req.await.unwrap();
    assert_eq!(status, 200);
    assert!(body.contains("tts-fallback"), "{body}");

    // after the idle TTL it is stopped
    let t = Instant::now();
    loop {
        w.sched.housekeeping_pass().await;
        if w.state("tts-fallback") == BackendState::Stopped {
            break;
        }
        assert!(t.elapsed() < Duration::from_secs(8), "never idle-stopped");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(w.count("stop:tts-fallback"), 1);
    assert_eq!(w.state("tts-main"), BackendState::Hot, "autostart models are never idle-stopped");

    // and started again on the next use
    w.e("tts-fallback").delay_chunk_ms.store(0, Ordering::SeqCst);
    let r = w.speak("tts", "v").await;
    assert_eq!(hdr(&r, "x-engine"), "tts-fallback");
    r.bytes().await.unwrap();
    assert_eq!(w.count("start:tts-fallback"), 2);
}

// ---------------------------------------------------------------------------------------------- form-TTS + assets

fn form_cfg(dir: &std::path::Path) -> String {
    format!(
        "{}{}{}",
        head(dir, ""),
        model(
            "tts-fallback",
            9122,
            "autostart = true\napi = \"form_tts\"\nform_tts = { path = \"/v1/tts\", content_type = \"audio/wav\", voices = { main-voice = \"my ref.wav\" }, default_voice = \"main-voice\", extra_fields = { lang = \"xx\" } }"
        ),
        "\n[aliases.tts]\nstrategy = \"pinned\"\ntarget = \"tts-fallback\"\noverrides = { voice = \"main-voice\" }\n"
    )
}

async fn raw_get(addr: &str, path: &str) -> (u16, Vec<u8>) {
    let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
    s.write_all(format!("GET {path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n").as_bytes()).await.unwrap();
    let mut out = Vec::new();
    s.read_to_end(&mut out).await.unwrap();
    let text = String::from_utf8_lossy(&out).into_owned();
    let code = text.split_whitespace().nth(1).and_then(|c| c.parse().ok()).unwrap_or(0);
    (code, out)
}

#[tokio::test]
async fn form_tts_adapter_converts_the_request_and_streams_the_audio() {
    let dir = tmpdir();
    let w = world(dir.clone(), form_cfg(&dir)).await;
    let r = w
        .http
        .post(format!("http://{}/v1/audio/speech", w.addr))
        .json(&json!({"model": "tts", "input": "good morning", "voice": "anything", "speed": 1.2, "response_format": "wav"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    // the engine answered application/octet-stream: the configured type is advertised
    assert_eq!(hdr(&r, "content-type"), "audio/wav");
    assert_eq!(r.text().await.unwrap(), "FORM:good morning|http://router.test:8080/assets/my%20ref.wav");
    let seen = w.e("tts-fallback").seen.lock().unwrap()[0].clone();
    assert_eq!(seen["text"], "good morning");
    assert_eq!(seen["voice_url"], "http://router.test:8080/assets/my%20ref.wav");
    assert_eq!(seen["lang"], "xx");
    assert!(seen.get("model").is_none(), "OpenAI-only fields are not forwarded");
}

#[tokio::test]
async fn assets_route_serves_files_and_refuses_traversal() {
    let dir = tmpdir();
    let w = world(dir.clone(), form_cfg(&dir)).await;
    std::fs::write(dir.join("assets").join("my ref.wav"), b"RIFFvoice").unwrap();
    std::fs::write(dir.join("secret.txt"), b"TOP-SECRET").unwrap();
    std::os::unix::fs::symlink(dir.join("secret.txt"), dir.join("assets").join("link.wav")).unwrap();
    std::fs::write(dir.join("assets").join(".hidden"), b"x").unwrap();

    let r = w.http.get(format!("http://{}/assets/my%20ref.wav", w.addr)).send().await.unwrap();
    assert_eq!(r.status(), 200);
    assert_eq!(hdr(&r, "content-type"), "audio/wav");
    assert_eq!(r.bytes().await.unwrap().as_ref(), b"RIFFvoice");
    assert_eq!(w.http.get(format!("http://{}/assets/missing.wav", w.addr)).send().await.unwrap().status(), 404);
    // read-only
    assert_eq!(w.http.post(format!("http://{}/assets/my%20ref.wav", w.addr)).body("x").send().await.unwrap().status(), 405);
    assert_eq!(w.http.put(format!("http://{}/assets/new.wav", w.addr)).body("x").send().await.unwrap().status(), 405);

    for p in [
        "/assets/../secret.txt",
        "/assets/..%2fsecret.txt",
        "/assets/%2e%2e%2fsecret.txt",
        "/assets/..%5csecret.txt",
        "/assets/%2e%2e",
        "/assets/sub%2fmy%20ref.wav",
        "/assets/link.wav",
        "/assets/.hidden",
        "/assets/%00",
        "/assets/%2Fetc%2Fpasswd",
    ] {
        let (code, body) = raw_get(&w.addr, p).await;
        assert_ne!(code, 200, "{p} was served");
        assert!(!String::from_utf8_lossy(&body).contains("TOP-SECRET"), "{p} leaked the secret");
    }
}

#[tokio::test]
async fn assets_route_is_off_without_a_directory() {
    let dir = tmpdir();
    let toml = form_cfg(&dir).replace(&format!("assets_dir = \"{}\"", dir.join("assets").display()), "");
    let w = world(dir, toml).await;
    let r = w.http.get(format!("http://{}/assets/x.wav", w.addr)).send().await.unwrap();
    assert_eq!(r.status(), 404);
}

// ----------------------------------------------------------------------------------------------------------- warm-up

#[tokio::test]
async fn warmup_fires_every_time_the_backend_becomes_hot() {
    let dir = tmpdir();
    let wu = "warmup = { path = \"/v1/audio/speech\", method = \"POST\", body = { model = \"x\", input = \"warm\", voice = \"v\" } }";
    let w = world(dir.clone(), tts_cfg(&dir, wu, "")).await;
    eventually("boot warm-up", || w.e("tts-main").warm.load(Ordering::SeqCst) == 1).await;
    assert_eq!(w.hits("tts-main"), 0, "a warm-up is not a client request");
    w.sched.stop_model("tts-main").await.unwrap();
    assert_eq!(w.e("tts-main").warm.load(Ordering::SeqCst), 1);
    w.sched.start_model("tts-main").await.unwrap();
    eventually("warm-up after restart", || w.e("tts-main").warm.load(Ordering::SeqCst) == 2).await;
    // admin API
    let r = w.http.post(format!("{}/admin/api/models/tts-main/warmup", w.admin)).send().await.unwrap();
    assert_eq!(r.status(), 200);
    assert_eq!(w.e("tts-main").warm.load(Ordering::SeqCst), 3);
    // a model without warm-up is a clear 400, an unknown one a 404
    assert_eq!(w.http.post(format!("{}/admin/api/models/tts-fallback/warmup", w.admin)).send().await.unwrap().status(), 400);
    assert_eq!(w.http.post(format!("{}/admin/api/models/nope/warmup", w.admin)).send().await.unwrap().status(), 404);
}

#[tokio::test]
async fn a_failing_warmup_is_only_logged() {
    let dir = tmpdir();
    let wu = "warmup = { path = \"/v1/does-not-exist\", timeout_s = 2 }";
    let w = world(dir.clone(), tts_cfg(&dir, wu, "")).await;
    assert_eq!(w.state("tts-main"), BackendState::Hot);
    assert_eq!(w.speak("tts", "v").await.status(), 200);
}

// ------------------------------------------------------------------------------------------------------ config checks

#[test]
fn config_validation_catches_voice_mistakes() {
    let dir = tmpdir();
    let bad = |m: &str, a: &str| -> Vec<String> {
        Config::parse(&format!("{}{}\n[aliases.x]\nstrategy=\"pinned\"\ntarget=\"m\"\n{a}\n", head(&dir, ""), model("m", 9201, m)))
            .unwrap()
            .validate()
    };
    assert!(bad("", "").is_empty());
    assert!(bad("api = \"form_tts\"", "").iter().any(|e| e.contains("form_tts")));
    assert!(bad("form_tts = { path = \"/t\" }", "").iter().any(|e| e.contains("api is not")));
    assert!(bad("api = \"form_tts\"\nform_tts = { path = \"t\" }", "").iter().any(|e| e.contains("start with /")));
    assert!(bad("response_headers = { \"bad name\" = \"x\" }", "").iter().any(|e| e.contains("invalid header name")));
    assert!(bad("warmup = { path = \"x\" }", "").iter().any(|e| e.contains("warmup.path")));
    assert!(bad("", "overrides = { model = \"z\" }").iter().any(|e| e.contains("`model`")));
    assert!(bad("", "appends = { model = \"z\" }").iter().any(|e| e.contains("`model`")));
    assert!(bad("api = \"form_tts\"\nform_tts = { path = \"/t\", voices = { a = \"f.wav\" } }", "").is_empty());
    let c = Config::parse(&format!("{}\n", head(&dir, "")).replace("public_base_url = \"http://router.test:8080\"", "")).unwrap();
    assert!(c.validate().is_empty());
}

// ------------------------------------------------------------------------------ final review: body deadlines, voices

/// Engine sends headers and one chunk, then hangs: the body is aborted after `body_idle_timeout_s` and the slot is released.
#[tokio::test]
async fn audio_body_that_goes_silent_is_aborted_and_releases_the_slot() {
    let dir = tmpdir();
    let toml = format!("{}{}", head(&dir, "body_idle_timeout_s = 1"), model("tts-main", 9131, "autostart = true\nmax_concurrency = 1"));
    let w = world(dir, toml).await;
    w.e("tts-main").stall_after_first.store(true, Ordering::SeqCst);
    let r = w.speak("tts-main", "v").await;
    assert_eq!(r.status(), 200);
    let body = tokio::time::timeout(Duration::from_secs(10), r.bytes()).await.expect("body never ended: guards held forever");
    assert!(body.is_err(), "the client must see an aborted body");
    // the single slot is free again: a normal request is admitted
    w.e("tts-main").stall_after_first.store(false, Ordering::SeqCst);
    let r = tokio::time::timeout(Duration::from_secs(10), w.speak("tts-main", "v")).await.expect("slot still held");
    assert_eq!(r.status(), 200);
    assert!(r.bytes().await.is_ok());
}

#[tokio::test]
async fn tts_voice_urls_and_paths_never_reach_the_engine() {
    let dir = tmpdir();
    let w = world(dir.clone(), form_cfg(&dir)).await;
    for bad in ["http://169.254.169.254/latest", "/etc/passwd", "../../x", "file:///etc/hosts"] {
        let r = w.speak("tts-fallback", bad).await;
        assert_eq!(r.status(), 400, "{bad}");
        assert_eq!(r.json::<Value>().await.unwrap()["error"]["type"], "unknown_voice", "{bad}");
    }
    assert_eq!(w.hits("tts-fallback"), 0, "the engine was never called");
    // JSON engines get the same refusal
    let toml = format!("{}{}", head(&dir, ""), model("tts-main", 9132, "autostart = true"));
    let w = world(dir, toml).await;
    let r = w.speak("tts-main", "http://internal.example/x").await;
    assert_eq!(r.status(), 400);
    assert_eq!(w.hits("tts-main"), 0);
    assert_eq!(w.speak("tts-main", "alloy").await.status(), 200);
}
