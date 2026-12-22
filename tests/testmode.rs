//! Test mode (hold the pool, ARCHITECTURE §12) and the `ctl` CLI.
mod common;
use common::*;
use serde_json::{Value, json};
use std::time::{Duration, Instant};
use vram_router::scheduler::BackendState;

const DEADLINE: Duration = Duration::from_secs(15);

fn cfg(extra: &[(&str, &str)]) -> String {
    let mut c = CFG.replace("restart_backoff_ms = 30", "restart_backoff_ms = 30\nhousekeeping_ms = 20");
    for (anchor, add) in extra {
        c = c.replace(anchor, &format!("{anchor}\n{add}"));
    }
    c
}

async fn until(what: &str, mut f: impl FnMut() -> bool) {
    let t0 = Instant::now();
    while !f() {
        assert!(t0.elapsed() < DEADLINE, "timed out waiting for: {what}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

fn state(r: &Rig, m: &str) -> BackendState {
    r.sched.backend(m).unwrap().state()
}

fn on(r: &Rig) {
    r.sched.test_mode_enable(Some(600), "bench", "tester").unwrap();
}

async fn json_of(r: reqwest::Response) -> (u16, Value) {
    let st = r.status().as_u16();
    (st, r.json().await.unwrap_or(Value::Null))
}

#[tokio::test]
async fn request_for_a_cold_model_is_refused_with_503_test_mode_and_nothing_starts() {
    let r = rig().await;
    on(&r);
    let resp = r.chat("coder", json!({})).await;
    assert_eq!(resp.status(), 503);
    assert_eq!(resp.headers()["retry-after"], "30");
    let (_, body) = json_of(resp).await;
    assert_eq!(body["error"]["type"], "test_mode");
    assert!(body["error"]["message"].as_str().unwrap().contains("test mode"));
    // streaming requests get the same pre-stream 503
    let resp = r.chat("coder", json!({"stream": true})).await;
    assert_eq!(resp.status(), 503);
    assert_eq!(resp.headers()["retry-after"], "30");
    assert_eq!(r.count("start:coder"), 0);
    assert_eq!(state(&r, "coder"), BackendState::Stopped);
    // off: the very same request now starts the model
    assert!(r.sched.test_mode_disable("tester"));
    assert_eq!(r.chat("coder", json!({})).await.status(), 200);
    assert_eq!(r.count("start:coder"), 1);
}

#[tokio::test]
async fn already_hot_backends_and_fallbacks_still_serve_and_inflight_is_untouched() {
    let r = rig_full(&cfg(&[]), 8, 60).await;
    // the home model is Hot first, with a stream in flight
    assert_eq!(r.chat("qwen", json!({})).await.status(), 200);
    let mut s = r.chat("qwen", json!({"stream": true})).await;
    assert_eq!(s.status(), 200);
    let _ = s.chunk().await.unwrap();
    on(&r);
    // Hot qwen keeps serving new requests
    assert_eq!(r.chat("local-hot", json!({})).await.status(), 200);
    // a resident that is Hot serves too
    assert_eq!(r.chat("whisper-1", json!({})).await.status(), 200);
    // the in-flight stream completes
    let mut n = 0;
    while let Some(c) = s.chunk().await.unwrap() {
        n += c.len();
    }
    assert!(n > 0);
    // pinned whisper stopped by the operator: the Hot remote fallback answers instead of a 503
    r.sched.stop_model("whisper").await.unwrap();
    let (st, body) = json_of(r.chat("whisper-1", json!({})).await).await;
    assert_eq!(st, 200, "{body}");
    assert_eq!(body["backend"], "stt-fallback");
    assert_eq!(r.count("start:whisper"), 1, "whisper was not started again");
}

#[tokio::test]
async fn watchdog_does_not_restore_home_while_on_and_does_after_off() {
    let r = rig_with(&cfg(&[])).await;
    on(&r);
    for _ in 0..10 {
        r.sched.housekeeping_pass().await;
        tokio::task::yield_now().await;
    }
    r.sched.start_housekeeping();
    tokio::time::sleep(Duration::from_millis(300)).await; // ~15 periods
    assert_eq!(state(&r, "qwen"), BackendState::Stopped);
    assert_eq!(r.count("start:qwen"), 0);
    assert!(r.sched.test_mode_disable("tester"));
    until("home model restored by the watchdog", || state(&r, "qwen") == BackendState::Hot).await;
    assert_eq!(r.count("start:qwen"), 1);
    r.sched.shutdown().await;
}

#[tokio::test]
async fn evicted_residents_stay_down_while_on_and_come_back_after_off() {
    let r = rig_with(&cfg(&[])).await;
    assert_eq!(r.chat("big", json!({})).await.status(), 200);
    assert_eq!(state(&r, "embedder"), BackendState::Stopped, "big evicts residents");
    r.sched.stop_model("big").await.unwrap();
    on(&r);
    r.sched.start_housekeeping();
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(state(&r, "embedder"), BackendState::Stopped);
    assert_eq!(state(&r, "whisper"), BackendState::Stopped);
    r.sched.test_mode_disable("tester");
    until("residents restored", || state(&r, "embedder") == BackendState::Hot && state(&r, "whisper") == BackendState::Hot).await;
    r.sched.shutdown().await;
}

#[tokio::test]
async fn idle_models_are_not_parked_while_on() {
    let r = rig_with(&cfg(&[("[models.coder]", "ttl_idle_s = 1")])).await;
    assert_eq!(r.chat("coder", json!({})).await.status(), 200);
    on(&r);
    r.sched.start_housekeeping();
    tokio::time::sleep(Duration::from_millis(1500)).await; // past the TTL
    assert_eq!(state(&r, "coder"), BackendState::Hot);
    assert_eq!(r.count("stop:coder"), 0);
    r.sched.test_mode_disable("tester");
    until("coder parked once test mode is off", || state(&r, "coder") == BackendState::Stopped).await;
    r.sched.shutdown().await;
}

#[tokio::test]
async fn crashed_backend_is_not_restarted_while_on_unless_configured() {
    let r = rig().await;
    assert_eq!(state(&r, "embedder"), BackendState::Hot);
    on(&r);
    r.drivers["embedder"].crash();
    until("embedder Failed", || state(&r, "embedder") == BackendState::Failed).await;
    tokio::time::sleep(Duration::from_millis(400)).await; // many restart backoffs (30 ms base)
    assert_eq!(state(&r, "embedder"), BackendState::Failed);
    assert_eq!(r.count("start:embedder"), 1);

    let r2 = rig_with(&CFG.replace("restart_backoff_ms = 30", "restart_backoff_ms = 30\ntest_mode_restart_crashed = true")).await;
    on(&r2);
    r2.drivers["embedder"].crash();
    until("embedder restarted", || r2.count("start:embedder") == 2 && state(&r2, "embedder") == BackendState::Hot).await;
}

#[tokio::test]
async fn expiry_returns_to_normal_and_logs_an_event() {
    let r = rig().await;
    let info = r.sched.test_mode_enable(Some(1), "short", "tester").unwrap();
    assert!(info.on);
    assert_eq!(r.chat("coder", json!({})).await.status(), 503);
    until("test mode expired", || !r.sched.test_mode_info().on).await;
    let ev = r.sched.metrics.events().list(10, Some("test_mode"));
    assert_eq!(ev.iter().filter(|e| e.detail.as_deref() == Some("expired")).count(), 1, "{ev:?}");
    assert_eq!(r.chat("coder", json!({})).await.status(), 200);
    // zero is rejected, and the TTL is capped at 24 h
    assert!(r.sched.test_mode_enable(Some(0), "", "t").is_err());
    let i = r.sched.test_mode_enable(Some(10_000_000), "", "t").unwrap();
    assert_eq!(i.expires_ms.unwrap() - i.since_ms.unwrap(), 86_400_000);
}

#[tokio::test]
async fn operator_start_and_stop_still_work_in_test_mode() {
    let r = rig().await;
    let base = serve_admin(&r, None).await;
    on(&r);
    let resp = r.http.post(format!("{base}/admin/api/models/coder/start")).send().await.unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(state(&r, "coder"), BackendState::Hot);
    let resp = r.http.post(format!("{base}/admin/api/models/coder/stop")).send().await.unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(state(&r, "coder"), BackendState::Stopped);
    // ... but a client request still cannot start it
    assert_eq!(r.chat("coder", json!({})).await.status(), 503);
}

#[tokio::test]
async fn admin_api_status_events_audit_metrics_and_auth() {
    let r = rig().await;
    let dir = std::env::temp_dir().join(format!("vr-testmode-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("config.toml");
    std::fs::write(&path, CFG).unwrap();
    r.sched.cfg.set_source(path.clone(), CFG.to_string());
    let base = serve_admin(&r, Some("s3cret")).await;
    let call = |m: reqwest::Method, p: &str, tok: bool, b: Option<Value>| {
        let mut rb = r.http.request(m, format!("{base}{p}")).header("x-admin-actor", "alice");
        if tok {
            rb = rb.bearer_auth("s3cret");
        }
        if let Some(b) = b {
            rb = rb.json(&b);
        }
        async move { json_of(rb.send().await.unwrap()).await }
    };
    // auth is enforced like on the rest of the API
    assert_eq!(call(reqwest::Method::GET, "/admin/api/test-mode", false, None).await.0, 401);
    assert_eq!(call(reqwest::Method::POST, "/admin/api/test-mode", false, Some(json!({"on": true}))).await.0, 401);
    assert!(!r.sched.test_mode_on());

    let (_, v) = call(reqwest::Method::GET, "/admin/api/test-mode", true, None).await;
    assert_eq!(v["on"], false);
    let (st, v) =
        call(reqwest::Method::POST, "/admin/api/test-mode", true, Some(json!({"on": true, "ttl_s": 120, "reason": "bench vllm"}))).await;
    assert_eq!(st, 200, "{v}");
    assert_eq!(v["on"], true);
    assert_eq!(v["actor"], "alice");
    assert_eq!(v["reason"], "bench vllm");
    assert_eq!(v["expires_ms"].as_u64().unwrap() - v["since_ms"].as_u64().unwrap(), 120_000);
    // bad bodies
    assert_eq!(call(reqwest::Method::POST, "/admin/api/test-mode", true, Some(json!({"on": true, "ttl_s": 0}))).await.0, 400);
    assert_eq!(call(reqwest::Method::POST, "/admin/api/test-mode", true, Some(json!({"on": true, "bogus": 1}))).await.0, 422);

    for p in ["/admin/status", "/admin/api/status"] {
        let (_, s) = call(reqwest::Method::GET, p, true, None).await;
        assert_eq!(s["test_mode"]["on"], true, "{p}");
        assert_eq!(s["test_mode"]["reason"], "bench vllm");
    }
    let m = r.http.get(format!("{base}/metrics")).bearer_auth("s3cret").send().await.unwrap().text().await.unwrap();
    assert!(m.lines().any(|l| l == "vram_router_test_mode 1"), "{m}");

    let (_, v) = call(reqwest::Method::POST, "/admin/api/test-mode", true, Some(json!({"on": false}))).await;
    assert_eq!(v["on"], false);
    let m = r.http.get(format!("{base}/metrics")).bearer_auth("s3cret").send().await.unwrap().text().await.unwrap();
    assert!(m.lines().any(|l| l == "vram_router_test_mode 0"), "{m}");

    let (_, ev) = call(reqwest::Method::GET, "/admin/api/events?kind=test_mode", true, None).await;
    let details: Vec<&str> = ev["events"].as_array().unwrap().iter().map(|e| e["detail"].as_str().unwrap()).collect();
    assert!(details[0].starts_with("off") && details[1].starts_with("on ttl_s=120"), "{details:?}");
    let (_, au) = call(reqwest::Method::GET, "/admin/api/audit", true, None).await;
    let acts: Vec<(&str, &str)> =
        au["entries"].as_array().unwrap().iter().map(|e| (e["action"].as_str().unwrap(), e["actor"].as_str().unwrap())).collect();
    assert!(acts.iter().all(|a| *a == ("test_mode", "alice")) && acts.len() >= 3, "{acts:?}");
}

#[tokio::test]
async fn ui_has_the_test_mode_chip_card_and_api_marker() {
    let r = rig().await;
    let base = serve_admin(&r, None).await;
    let html = r.http.get(format!("{base}/ui")).send().await.unwrap().text().await.unwrap();
    for m in ["/admin/api/test-mode", "TEST MODE", "Test mode (hold the pool)", "updateTestMode", "tm-card"] {
        assert!(html.contains(m), "missing {m}");
    }
    assert!(!html.contains("innerHTML") && !html.contains("http://") && !html.contains("https://"));
}

// ---- ctl ---------------------------------------------------------------------------------------------------------------

use clap::Parser;
use vram_router::ctl::{CtlArgs, exec};

#[derive(Parser)]
struct W {
    #[command(subcommand)]
    c: Cmd,
}
#[derive(clap::Subcommand)]
enum Cmd {
    Ctl(CtlArgs),
}
fn parse(args: &[&str]) -> Result<CtlArgs, clap::Error> {
    let mut v = vec!["vram-router"];
    v.extend_from_slice(args);
    W::try_parse_from(v).map(|w| match w.c {
        Cmd::Ctl(a) => a,
    })
}

#[test]
fn ctl_cli_parsing() {
    let a = parse(&["ctl", "test-mode", "on", "--ttl", "2h", "--reason", "bench"]).unwrap();
    assert_eq!(a.admin, "http://127.0.0.1:8084");
    assert!(!a.json);
    assert!(parse(&["ctl", "--admin", "http://h:1", "--token-env", "T", "--json", "test-mode", "off"]).is_ok());
    assert!(parse(&["ctl", "test-mode", "status", "--json"]).is_ok(), "global flags work after the subcommand");
    assert!(parse(&["ctl", "status"]).is_ok());
    assert!(parse(&["ctl", "test-mode"]).is_err());
    assert!(parse(&["ctl", "nonsense"]).is_err());
}

#[tokio::test]
async fn ctl_end_to_end_against_an_in_process_admin_server() {
    let r = rig().await;
    let base = serve_admin(&r, Some("tok-123")).await;
    // SAFETY: only this test touches this variable name.
    unsafe { std::env::set_var("VR_TEST_TOKEN_E2E", "tok-123") };
    let run = |extra: &[&str]| {
        let mut v = vec!["ctl", "--admin", base.as_str(), "--token-env", "VR_TEST_TOKEN_E2E"];
        v.extend_from_slice(extra);
        let a = parse(&v).unwrap();
        async move { exec(&a).await }
    };
    let out = run(&["test-mode", "status"]).await.unwrap();
    assert_eq!(out, "test mode: off");
    let out = run(&["test-mode", "on", "--ttl", "30m", "--reason", "bench"]).await.unwrap();
    assert!(
        (out.starts_with("test mode: ON, expires in 29m") || out.starts_with("test mode: ON, expires in 30m"))
            && out.contains("reason: bench")
            && out.contains("set by ctl"),
        "{out}"
    );
    assert!(r.sched.test_mode_on());
    let info = r.sched.test_mode_info();
    assert_eq!(info.expires_ms.unwrap() - info.since_ms.unwrap(), 1_800_000);
    let j: Value = serde_json::from_str(&run(&["--json", "test-mode", "status"]).await.unwrap()).unwrap();
    assert_eq!(j["on"], true);
    let out = run(&["status"]).await.unwrap();
    assert!(out.contains("qwen") && out.contains("test mode: ON"), "{out}");
    assert_eq!(run(&["test-mode", "off"]).await.unwrap(), "test mode: off");
    assert!(!r.sched.test_mode_on());
    // errors: bad ttl, wrong token, unreachable server, missing token variable
    assert!(run(&["test-mode", "on", "--ttl", "soon"]).await.is_err());
    unsafe { std::env::set_var("VR_TEST_TOKEN_E2E", "wrong") };
    let e = run(&["test-mode", "status"]).await.unwrap_err().to_string();
    assert!(e.contains("401"), "{e}");
    let a = parse(&["ctl", "--admin", "http://127.0.0.1:1", "test-mode", "status"]).unwrap();
    assert!(exec(&a).await.is_err());
    let a = parse(&["ctl", "--admin", base.as_str(), "--token-env", "VR_TEST_TOKEN_DEFINITELY_UNSET", "status"]).unwrap();
    assert!(exec(&a).await.unwrap_err().to_string().contains("not set"));
}

#[tokio::test]
async fn ctl_binary_exit_codes() {
    let r = rig().await;
    let base = serve_admin(&r, None).await;
    let bin = env!("CARGO_BIN_EXE_vram-router");
    let ok = tokio::process::Command::new(bin)
        .args(["ctl", "--admin", &base, "--json", "test-mode", "on", "--ttl", "1h"])
        .env_remove("VRAM_ROUTER_ADMIN_TOKEN")
        .output()
        .await
        .unwrap();
    assert_eq!(ok.status.code(), Some(0), "{}", String::from_utf8_lossy(&ok.stderr));
    let v: Value = serde_json::from_slice(&ok.stdout).unwrap();
    assert_eq!(v["on"], true);
    assert!(r.sched.test_mode_on());
    let bad = tokio::process::Command::new(bin).args(["ctl", "--admin", "http://127.0.0.1:1", "status"]).output().await.unwrap();
    assert_eq!(bad.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&bad.stderr).contains("error:"));
}
