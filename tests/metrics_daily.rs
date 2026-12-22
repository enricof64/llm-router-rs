//! Per-key labels, token accounting, per-model queue series and the persisted daily statistics.
mod common;
use common::*;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::time::Duration;
use vram_router::metrics::daily::Store;

fn sha(k: &str) -> String {
    hex::encode(Sha256::digest(k.as_bytes()))
}

fn cfg_with(extra_metrics: &str, state: Option<&std::path::Path>) -> String {
    let mut c = CFG.to_string();
    if let Some(d) = state {
        c = c.replace(
            "max_retryable_body_bytes = 1048576",
            &format!("max_retryable_body_bytes = 1048576\nstate_dir = {:?}", d.to_str().unwrap()),
        );
    }
    for (n, k) in [("alice", "alice-secret"), ("bob", "bob-secret")] {
        c += &format!("\n[[server.api_keys]]\nname=\"{n}\"\nkey_sha256=\"{}\"\nallowed_aliases=[\"*\"]\n", sha(k));
    }
    c + extra_metrics
}

fn tmp(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("vr-md-{}-{name}", std::process::id()))
}

async fn scrape_until(rig: &Rig, base: &str, needle: &str) -> String {
    for _ in 0..200 {
        let t = rig.http.get(format!("{base}/metrics")).send().await.unwrap().text().await.unwrap();
        if t.contains(needle) {
            return t;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    panic!("never saw `{needle}`");
}

async fn call(rig: &Rig, key: &str) -> u16 {
    let b = serde_json::json!({"model": "qwen", "messages": [{"role": "user", "content": "hi"}]});
    let r = rig.http.post(format!("{}/v1/chat/completions", rig.url)).bearer_auth(key).json(&b).send().await.unwrap();
    let s = r.status().as_u16();
    r.bytes().await.unwrap();
    s
}

#[tokio::test]
async fn key_labels_tokens_queue_and_daily_end_to_end() {
    let dir = tmp("e2e");
    let _ = std::fs::remove_dir_all(&dir);
    let rig = rig_with(&cfg_with("\n[metrics]\nper_key_labels = true\nflush_interval_s = 3600\n", Some(&dir))).await;
    assert!(rig.sched.metrics.start_persistence(&rig.sched.cfg.current()).unwrap());
    let admin = serve_admin(&rig, None).await;

    assert_eq!(call(&rig, "alice-secret").await, 200);
    assert_eq!(call(&rig, "bob-secret").await, 200);
    for i in 0..5 {
        assert_eq!(call(&rig, &format!("forged-secret-{i}")).await, 401);
    }
    let t = scrape_until(&rig, &admin, "vram_router_key_requests_total{key=\"none\",alias=\"qwen\",status_class=\"4xx\"} 5").await;
    for n in [
        "vram_router_key_requests_total{key=\"alice\",alias=\"qwen\",status_class=\"2xx\"} 1",
        "vram_router_key_tokens_total{key=\"alice\",kind=\"in\"} 7",
        "vram_router_key_tokens_total{key=\"bob\",kind=\"out\"} 11",
        "vram_router_key_request_duration_seconds_count{key=\"alice\"} 1",
        "vram_router_queue_wait_seconds_count{model=\"qwen\",lane=\"interactive\"} 2",
        "vram_router_queue_waiting{model=\"qwen\",lane=\"interactive\"} 0",
    ] {
        assert!(t.contains(n), "missing `{n}` in:\n{t}");
    }
    // Cardinality: only configured names (or `none`) appear, never a presented token or its hash.
    assert!(!t.contains("forged-secret") && !t.contains("alice-secret") && !t.contains(&sha("alice-secret")));
    let keys: std::collections::BTreeSet<&str> =
        t.lines().filter(|l| l.starts_with("vram_router_key_")).filter_map(|l| l.split("key=\"").nth(1)?.split('"').next()).collect();
    assert_eq!(keys, ["alice", "bob", "none"].into_iter().collect());

    // Daily statistics: requests, error class, tokens, per alias and backend; written to SQLite.
    let mut v = Value::Null;
    for _ in 0..200 {
        v = rig.http.get(format!("{admin}/admin/api/stats/daily?days=7")).send().await.unwrap().json().await.unwrap();
        if v["days"][0]["requests"] == 7 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert_eq!(v["persisted"], true);
    let d = &v["days"][0];
    assert_eq!((d["requests"].as_u64(), d["errors"]["client_4xx"].as_u64()), (Some(7), Some(5)));
    assert_eq!((d["tokens_in"].as_u64(), d["tokens_out"].as_u64()), (Some(14), Some(22)));
    assert!(d["swaps"].as_u64().unwrap() >= 1, "qwen and its dependencies were started: {d}");
    let qwen = d["by_alias"].as_array().unwrap().iter().find(|a| a["name"] == "qwen").unwrap();
    assert_eq!(qwen["requests"], 7);
    assert!(d["by_backend"].as_array().unwrap().iter().any(|a| a["name"] == "qwen" && a["swaps"] == 1));

    // A reopened store (a restart) sees the same numbers.
    rig.sched.metrics.flush_persistence().await;
    let s = Store::open(Some(&dir)).unwrap();
    let rows = s.query_from("0000-00-00").unwrap();
    let total: u64 = rows.iter().filter(|(k, _)| k.1 == "alias").map(|(_, r)| r.requests).sum();
    assert_eq!(total, 7);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn defaults_add_no_key_series_and_daily_works_in_memory() {
    let rig = rig_with(&cfg_with("", None)).await;
    assert!(!rig.sched.metrics.start_persistence(&rig.sched.cfg.current()).unwrap(), "no state_dir: persistence off");
    let admin = serve_admin(&rig, None).await;
    assert_eq!(call(&rig, "alice-secret").await, 200);
    let t = scrape_until(&rig, &admin, "vram_router_requests_total{alias=\"qwen\"").await;
    assert!(!t.contains("vram_router_key_"), "per_key_labels is off by default");
    let v: Value = rig.http.get(format!("{admin}/admin/api/stats/daily")).send().await.unwrap().json().await.unwrap();
    assert_eq!(v["persisted"], false);
    assert_eq!(v["days"][0]["requests"], 1);
    assert_eq!(v["days"][0]["tokens_out"], 11);
}

#[tokio::test]
async fn persist_false_keeps_the_file_away() {
    let dir = tmp("off");
    let _ = std::fs::remove_dir_all(&dir);
    let rig = rig_with(&cfg_with("\n[metrics]\npersist = false\n", Some(&dir))).await;
    assert!(!rig.sched.metrics.start_persistence(&rig.sched.cfg.current()).unwrap());
    assert!(!dir.join("metrics.sqlite").exists());
}
