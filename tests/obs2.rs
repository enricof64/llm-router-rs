//! Engine log ring API and the cloud spend guard (ARCHITECTURE §20).
mod common;
use common::*;
use serde_json::{Value, json};
use std::sync::atomic::Ordering;
use vram_router::config::Config;

fn cfg_with(extra: &str) -> String {
    format!("{CFG}\n{extra}")
}

async fn jget(rig: &Rig, url: &str) -> Value {
    rig.http.get(url).send().await.unwrap().json().await.unwrap()
}

#[tokio::test]
async fn logs_api_auth_404_filter_and_redaction() {
    let rig = rig().await;
    let base = serve_admin(&rig, Some("tok")).await;
    let url = format!("{base}/admin/api/models/embedder/logs");
    assert_eq!(rig.http.get(&url).send().await.unwrap().status(), 401);
    let get = |u: String| {
        let h = rig.http.clone();
        async move { h.get(u).bearer_auth("tok").send().await.unwrap() }
    };
    // unknown model -> 404; known model without output -> empty list
    assert_eq!(get(format!("{base}/admin/api/models/nope/logs")).await.status(), 404);
    let empty: Value = get(format!("{base}/admin/api/models/whisper/logs")).await.json().await.unwrap();
    assert_eq!(empty["lines"], json!([]));
    assert_eq!(get(format!("{url}?stream=bogus")).await.status(), 400);

    let ring = vram_router::logring::ring("embedder");
    ring.mark_start();
    ring.push("stdout", "loaded in 2s");
    ring.push("stderr", "warn: Authorization: Bearer sekret-token-1");
    ring.push("stderr", &format!("export SOME_KEY={}-0123456789abcdef", "sk"));
    ring.mark_start();
    ring.push("stderr", "second run");

    let all: Value = get(url.clone()).await.json().await.unwrap();
    let lines = all["lines"].as_array().unwrap();
    assert_eq!(lines.len(), 6);
    assert_eq!(lines[0]["text"], "--- engine start ---");
    assert_eq!(lines[0]["stream"], "router");
    let dump = all.to_string();
    for s in ["sekret-token-1", "0123456789abcdef"] {
        assert!(!dump.contains(s), "secret leaked: {dump}");
    }
    let err: Value = get(format!("{url}?stream=stderr&n=3")).await.json().await.unwrap();
    let t: Vec<&str> = err["lines"].as_array().unwrap().iter().map(|l| l["text"].as_str().unwrap()).collect();
    assert_eq!(t.len(), 3);
    assert_eq!(*t.last().unwrap(), "second run");
    let out: Value = get(format!("{url}?stream=stdout")).await.json().await.unwrap();
    assert!(out["lines"].as_array().unwrap().iter().any(|l| l["text"] == "loaded in 2s"));
    assert!(out["lines"].as_array().unwrap().iter().all(|l| l["stream"] != "stderr"));
}

#[tokio::test]
async fn real_process_output_lands_in_the_ring_with_separators() {
    use vram_router::drivers::{RuntimeDriver, process::ProcessDriver};
    let t = r#"
[server]
listen="x"
admin_listen="y"
[hardware]
backend="mock"
[models.ringproc]
tier="gpu_exclusive"
driver="process"
upstream_model="m"
port=1
command="sh"
args=["-c","echo out-line; echo err-line Bearer abc123def >&2; sleep 30"]
"#;
    let m = Config::parse(t).unwrap().models.remove("ringproc").unwrap();
    let d = ProcessDriver::new("ringproc", &m, Default::default());
    d.start().await.unwrap();
    for _ in 0..2 {
        d.stop().await.unwrap();
        d.start().await.unwrap();
    }
    tokio::time::sleep(std::time::Duration::from_millis(300)).await;
    d.stop().await.unwrap();
    let r = vram_router::logring::ring("ringproc");
    let all = r.tail(100, "all");
    assert_eq!(all.iter().filter(|l| l.text == "--- engine start ---").count(), 3);
    assert!(all.iter().any(|l| l.stream == "stdout" && l.text == "out-line"));
    assert!(all.iter().any(|l| l.stream == "stderr" && l.text.contains("err-line") && !l.text.contains("abc123def")));
}

#[test]
fn config_validation_of_ring_and_guard() {
    let base = "[server]\nlisten=\"x\"\nadmin_listen=\"y\"\n[hardware]\nbackend=\"mock\"\n";
    let errs = |extra: &str| Config::parse(&format!("{base}{extra}")).unwrap().validate();
    assert!(errs("").is_empty());
    assert!(errs("").is_empty());
    let c = Config::parse(&format!("{}[models.r]\ntier=\"remote\"\ndriver=\"remote_http\"\nupstream_model=\"u\"\nbase_url=\"http://h/v1\"\ndaily_request_cap = 5\nblock_background = true\n", base)).unwrap();
    assert!(c.validate().is_empty());
    assert!(
        errs(
            "[models.r]\ntier=\"remote\"\ndriver=\"remote_http\"\nupstream_model=\"u\"\nbase_url=\"http://h/v1\"\ndaily_request_cap = 0\n"
        )
        .iter()
        .any(|e| e.contains("daily_request_cap"))
    );
    assert!(
        errs(
            "[models.l]\ntier=\"gpu_exclusive\"\ndriver=\"process\"\nupstream_model=\"u\"\ncommand=\"x\"\nport=1\nblock_background = true\n"
        )
        .iter()
        .any(|e| e.contains("need tier"))
    );
    for bad in ["0", "5001"] {
        let t = format!("[server]\nlisten=\"x\"\nadmin_listen=\"y\"\nlog_ring_lines = {bad}\n[hardware]\nbackend=\"mock\"\n");
        assert!(Config::parse(&t).unwrap().validate().iter().any(|e| e.contains("log_ring_lines")), "{bad}");
    }
    assert_eq!(Config::parse(base).unwrap().server.log_ring_lines, 300);
}

#[tokio::test]
async fn daily_cap_refuses_primary_and_shows_in_metrics_and_status() {
    let extra = r#"
[models.guard-cap-p]
tier="remote"
driver="remote_http"
base_url="http://unused/v1"
upstream_model="gc-up"
daily_request_cap = 2
[aliases.guard-cap-alias]
strategy="pinned"
target="guard-cap-p"
"#;
    let rig = rig_with(&cfg_with(extra)).await;
    for _ in 0..2 {
        assert_eq!(rig.chat("guard-cap-alias", json!({})).await.status(), 200);
    }
    let r = rig.chat("guard-cap-alias", json!({})).await;
    assert_eq!(r.status(), 429);
    assert!(r.headers().contains_key("retry-after"));
    let j: Value = r.json().await.unwrap();
    assert_eq!(j["error"]["type"], "daily_cap_exceeded");
    assert_eq!(rig.mocks["guard-cap-p"].hits.load(Ordering::SeqCst), 2);

    let base = serve_admin(&rig, None).await;
    let st = jget(&rig, &format!("{base}/admin/api/status")).await;
    let g = &st["models"]["guard-cap-p"]["cloud_guard"];
    assert_eq!((g["requests_24h"].as_u64(), g["daily_request_cap"].as_u64(), g["refused_cap_total"].as_u64()), (Some(2), Some(2), Some(1)));
    assert!(st["models"]["qwen"]["cloud_guard"].is_null());
    let m = rig.http.get(format!("{base}/metrics")).send().await.unwrap().text().await.unwrap();
    assert!(m.contains("vram_router_cloud_guard_requests_24h{model=\"guard-cap-p\"} 2"), "{m}");
    assert!(m.contains("vram_router_cloud_guard_daily_cap{model=\"guard-cap-p\"} 2"));
    assert!(m.contains("vram_router_cloud_guard_refused_total{model=\"guard-cap-p\",reason=\"daily_cap\"} 1"));
}

#[tokio::test]
async fn capped_fallback_is_skipped_once_exhausted() {
    let extra = r#"
[models.guard-cap-f]
tier="remote"
driver="remote_http"
base_url="http://unused/v1"
upstream_model="gcf-up"
daily_request_cap = 1
[aliases.guard-fb]
strategy="pinned"
target="qwen"
fallbacks=["guard-cap-f"]
"#;
    let rig = rig_with(&cfg_with(extra)).await;
    rig.mocks["qwen"].fail_500.store(true, Ordering::SeqCst);
    let a = rig.chat("guard-fb", json!({})).await;
    assert_eq!(a.status(), 200);
    assert_eq!(a.headers()["x-resolved-model"], "guard-cap-f");
    // cap used up: the fallback is skipped and the client gets the clear refusal, the mock sees no second request
    let b = rig.chat("guard-fb", json!({})).await;
    assert_eq!(b.status(), 429);
    assert_eq!(b.json::<Value>().await.unwrap()["error"]["type"], "daily_cap_exceeded");
    assert_eq!(rig.mocks["guard-cap-f"].hits.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn block_background_applies_to_primary_and_fallback() {
    let extra = r#"
[models.guard-bg]
tier="remote"
driver="remote_http"
base_url="http://unused/v1"
upstream_model="gbg-up"
block_background = true
[aliases.guard-bg-primary]
strategy="pinned"
target="guard-bg"
[aliases.guard-bg-fb]
strategy="pinned"
target="qwen"
fallbacks=["guard-bg"]
"#;
    let rig = rig_with(&cfg_with(extra)).await;
    let bg = |alias: &'static str| {
        let (h, u) = (rig.http.clone(), rig.url.clone());
        async move {
            h.post(format!("{u}/v1/chat/completions"))
                .header("x-priority", "background")
                .json(&json!({"model": alias, "messages": [{"role": "user", "content": "hi"}]}))
                .send()
                .await
                .unwrap()
        }
    };
    let r = bg("guard-bg-primary").await;
    assert_eq!(r.status(), 403);
    assert_eq!(r.json::<Value>().await.unwrap()["error"]["type"], "background_blocked");
    // interactive traffic still goes through
    assert_eq!(rig.chat("guard-bg-primary", json!({})).await.status(), 200);
    // as fallback: primary fails, the blocked background request is not sent to the cloud model
    rig.mocks["qwen"].fail_500.store(true, Ordering::SeqCst);
    let hits = rig.mocks["guard-bg"].hits.load(Ordering::SeqCst);
    let r = bg("guard-bg-fb").await;
    assert_eq!(r.status(), 403);
    assert_eq!(rig.mocks["guard-bg"].hits.load(Ordering::SeqCst), hits);
    // while an interactive request falls back normally
    assert_eq!(rig.chat("guard-bg-fb", json!({})).await.headers()["x-resolved-model"], "guard-bg");
}
