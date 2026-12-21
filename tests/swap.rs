mod common;
use common::*;
use futures_util::StreamExt;
use std::time::Duration;
use vram_router::config::Priority;

#[tokio::test]
async fn swap_waits_for_inflight_sse_then_stops_old_model() {
    let r = rig().await;
    // qwen hot (a cold stream would begin with keep-alive comments, see tests/sse.rs), then a streaming request in flight (7 chunks * 100 ms)
    assert_eq!(r.chat("qwen", serde_json::json!({})).await.status(), 200);
    let resp = r.chat("qwen", serde_json::json!({"stream": true})).await;
    assert_eq!(resp.status(), 200);
    let mut stream = resp.bytes_stream();
    let first = stream.next().await.unwrap().unwrap();
    assert!(String::from_utf8_lossy(&first).contains("data:"));
    // request a different exclusive model: must not stop qwen until the stream ended
    let r2 = std::sync::Arc::new(r);
    let r3 = r2.clone();
    let swap = tokio::spawn(async move { r3.chat("coder", serde_json::json!({})).await });
    tokio::time::sleep(Duration::from_millis(250)).await;
    assert_eq!(r2.count("stop:qwen"), 0, "qwen stopped while a stream was in flight");
    while let Some(c) = stream.next().await {
        c.unwrap();
    }
    let done = swap.await.unwrap();
    assert_eq!(done.status(), 200);
    assert_eq!(done.headers()["x-resolved-model"], "coder");
    let ev = r2.events();
    let stop_q = ev.iter().position(|e| e == "stop:qwen").unwrap();
    let ready_c = ev.iter().position(|e| e == "ready:coder").unwrap();
    assert!(stop_q < ready_c);
}

#[tokio::test]
async fn singleflight_five_concurrent_requests_one_start() {
    let r = std::sync::Arc::new(rig().await);
    let mut hs = vec![];
    for _ in 0..5 {
        let r = r.clone();
        hs.push(tokio::spawn(async move { r.chat("coder", serde_json::json!({})).await.status() }));
    }
    for h in hs {
        assert_eq!(h.await.unwrap(), 200);
    }
    assert_eq!(r.count("start:coder"), 1);
}

#[tokio::test]
async fn residents_survive_a_normal_swap() {
    let r = rig().await;
    r.chat("qwen", serde_json::json!({})).await;
    r.chat("coder", serde_json::json!({})).await;
    assert_eq!(r.count("stop:embedder"), 0);
    assert_eq!(r.count("stop:whisper"), 0);
    assert_eq!(r.count("stop:qwen"), 1);
}

#[tokio::test]
async fn evict_all_stops_residents_then_restores_in_order_before_next_model() {
    let r = rig().await;
    r.chat("qwen", serde_json::json!({})).await;
    let resp = r.chat("big", serde_json::json!({})).await;
    assert_eq!(resp.status(), 200);
    let ev = r.events();
    assert!(ev.contains(&"stop:embedder".to_string()) && ev.contains(&"stop:whisper".to_string()));
    // while `big` is hot, a resident request gets a clean 503, not a hang
    let st = r.sched.ensure_hot("whisper", Priority::Interactive).await;
    assert!(matches!(st, Err(vram_router::scheduler::SchedError::ResidentEvicted(_))));
    // leaving `big` brings residents back (embedder, whisper) before qwen starts
    let pre = ev.len();
    r.chat("qwen", serde_json::json!({})).await;
    let ev = r.events();
    let tail = &ev[pre..];
    let pos = |s: &str| tail.iter().position(|e| e == s).unwrap_or_else(|| panic!("{s} missing in {tail:?}"));
    assert!(pos("stop:big") < pos("ready:embedder"));
    assert!(pos("ready:embedder") < pos("ready:whisper"));
    assert!(pos("ready:whisper") < pos("start:qwen"));
}

#[tokio::test]
async fn start_failure_fails_all_waiters_restores_residents_and_recovers() {
    let r = std::sync::Arc::new(rig().await);
    r.drivers["big"].set_fail_start(true);
    let mut hs = vec![];
    for _ in 0..3 {
        let r = r.clone();
        hs.push(tokio::spawn(async move { r.chat("big", serde_json::json!({})).await.status() }));
    }
    for h in hs {
        assert_eq!(h.await.unwrap(), 503);
    }
    assert_eq!(r.count("start:big"), 1, "all waiters share one failed transaction");
    // residents that big evicted are back
    let st = r.sched.status();
    let states: Vec<(String, String)> = st["backends"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| (b["name"].as_str().unwrap().into(), b["state"].as_str().unwrap().into()))
        .collect();
    assert!(states.contains(&("embedder".into(), "Hot".into())), "{states:?}");
    assert!(states.contains(&("whisper".into(), "Hot".into())), "{states:?}");
    // pool is usable again
    assert_eq!(r.chat("qwen", serde_json::json!({})).await.status(), 200);
}

#[tokio::test]
async fn drain_timeout_aborts_swap_and_keeps_old_model_hot() {
    let cfg = common::CFG.replace("drain_timeout_s = 5", "drain_timeout_s = 1");
    let r = std::sync::Arc::new(rig_full(&cfg, 20, 300).await);
    // mock streams 7 chunks * 100ms; make it slower than the 1 s drain by holding the stream open
    let resp = r.chat("qwen", serde_json::json!({"stream": true})).await;
    let hold = resp; // not consumed: in-flight guard stays alive
    let swap = r.chat("coder", serde_json::json!({})).await;
    assert_eq!(swap.status(), 503);
    assert_eq!(r.count("stop:qwen"), 0);
    drop(hold);
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(r.chat("qwen", serde_json::json!({})).await.status(), 200);
}

#[tokio::test]
async fn insufficient_vram_is_refused_before_start() {
    let r = rig().await;
    r.hw.set_free("GPU-0", 1000); // qwen needs 5000
    let resp = r.chat("qwen", serde_json::json!({})).await;
    assert_eq!(resp.status(), 503);
    assert_eq!(r.count("start:qwen"), 0);
}

#[tokio::test]
async fn background_is_rejected_while_interactive_traffic_active() {
    let r = std::sync::Arc::new(rig_full(common::CFG, 20, 300).await);
    r.chat("qwen", serde_json::json!({})).await;
    let hold = r.chat("qwen", serde_json::json!({"stream": true})).await; // interactive in flight
    let resp = r
        .http
        .post(format!("{}/v1/chat/completions", r.url))
        .header("x-priority", "background")
        .json(&serde_json::json!({"model": "coder", "messages": [{"role":"user","content":"x"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 503);
    assert_eq!(r.count("start:coder"), 0);
    drop(hold);
}

#[tokio::test]
async fn two_clients_on_different_models_both_finish_without_ping_pong() {
    // slow-ish starts make the interleaving real: the second transaction queues while the first is starting
    let r = std::sync::Arc::new(rig_full(common::CFG, 3, 30).await);
    for d in r.drivers.values() {
        let _ = d;
    }
    let mut hs = vec![];
    for model in ["qwen", "coder"] {
        let r = r.clone();
        hs.push(tokio::spawn(async move {
            let mut ok = 0;
            for _ in 0..3 {
                let resp = r.chat(model, serde_json::json!({"stream": true})).await;
                if resp.status() == 200 {
                    let mut s = resp.bytes_stream();
                    while let Some(c) = s.next().await {
                        c.unwrap();
                    }
                    ok += 1;
                }
            }
            ok
        }));
    }
    let res = tokio::time::timeout(Duration::from_secs(30), async {
        let mut v = vec![];
        for h in hs {
            v.push(h.await.unwrap());
        }
        v
    })
    .await
    .expect("clients livelocked");
    assert_eq!(res, vec![3, 3]);
    // each request may force at most one swap; 6 requests => at most 6 swaps (+boot). Ping-pong would blow far past this.
    assert!(
        r.sched.swap_count.load(std::sync::atomic::Ordering::Relaxed) <= 7,
        "swaps: {}",
        r.sched.swap_count.load(std::sync::atomic::Ordering::Relaxed)
    );
}

#[tokio::test]
async fn failed_resource_check_after_evict_all_restores_residents() {
    // `big` needs host RAM it cannot get; residents it already evicted must come back
    let toml = common::CFG.replace("evict_all = true", "evict_all = true\nhost_ram_mib = 5000");
    let r = rig_with(&toml).await;
    r.hw.set_mem(100);
    let resp = r.chat("big", serde_json::json!({})).await;
    assert_eq!(resp.status(), 503);
    let st = r.sched.status();
    let hot = |n: &str| st["backends"].as_array().unwrap().iter().any(|b| b["name"] == n && b["state"] == "Hot");
    assert!(hot("embedder") && hot("whisper"), "residents stranded after failed check: {st}");
}

#[tokio::test]
async fn vram_release_is_polled_after_stopping_the_old_model() {
    let r = std::sync::Arc::new(rig().await);
    r.chat("qwen", serde_json::json!({})).await;
    r.hw.set_free("GPU-0", 1000); // old engine still holds its VRAM
    let hw = r.hw.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(600)).await;
        hw.set_free("GPU-0", 16000);
    });
    let resp = r.chat("coder", serde_json::json!({})).await; // coder needs 5000 free
    assert_eq!(resp.status(), 200);
    let ms: u64 = resp.headers()["x-swap-duration-ms"].to_str().unwrap().parse().unwrap();
    assert!(ms >= 500, "swap did not wait for VRAM release ({ms} ms)");
}

#[tokio::test]
async fn embeddings_use_cpu_copy_while_resident_is_evicted() {
    let r = rig().await;
    r.chat("big", serde_json::json!({})).await; // evicts embedder
    let resp = r.chat("embedder", serde_json::json!({})).await;
    assert_eq!(resp.status(), 200);
    assert_eq!(resp.headers()["x-resolved-model"], "embedder-cpu");
}

#[tokio::test]
async fn ride_request_does_not_swap_the_model_back_in() {
    let r = rig().await;
    r.chat("qwen", serde_json::json!({})).await;
    r.chat("coder", serde_json::json!({})).await; // qwen stopped, coder (not rideable) hot
    let resp = r.chat("tastiera", serde_json::json!({})).await;
    assert_eq!(resp.status(), 503);
    assert_eq!(r.count("start:qwen"), 1, "ride alias swapped qwen back in");
}

fn state_of(r: &Rig, n: &str) -> String {
    r.sched.status()["backends"].as_array().unwrap().iter().find(|b| b["name"] == n).unwrap()["state"].as_str().unwrap().to_string()
}

#[tokio::test]
async fn crashed_resident_is_restarted_automatically() {
    let r = rig().await;
    assert_eq!(r.count("start:whisper"), 1);
    r.drivers["whisper"].crash();
    for _ in 0..100 {
        if r.count("start:whisper") == 2 && state_of(&r, "whisper") == "Hot" {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(r.count("start:whisper"), 2, "{:?}", r.events());
    assert_eq!(state_of(&r, "whisper"), "Hot");
}

#[tokio::test]
async fn crashed_exclusive_model_is_marked_failed_then_restarts_on_next_request() {
    let r = rig().await;
    r.chat("qwen", serde_json::json!({})).await;
    r.drivers["qwen"].crash();
    for _ in 0..100 {
        if state_of(&r, "qwen") == "Failed" {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(state_of(&r, "qwen"), "Failed");
    assert_eq!(r.chat("qwen", serde_json::json!({})).await.status(), 200);
    assert_eq!(r.count("start:qwen"), 2);
}

#[tokio::test]
async fn intentional_stop_is_not_reported_as_a_crash() {
    let r = rig().await;
    r.chat("qwen", serde_json::json!({})).await;
    r.chat("coder", serde_json::json!({})).await; // qwen stopped on purpose
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(state_of(&r, "qwen"), "Stopped");
    assert_eq!(r.count("start:qwen"), 1);
}

#[tokio::test]
async fn operator_stop_and_start_model() {
    let r = rig().await;
    r.chat("qwen", serde_json::json!({})).await;
    r.sched.stop_model("qwen").await.unwrap();
    assert_eq!(state_of(&r, "qwen"), "Stopped");
    assert_eq!(r.count("stop:qwen"), 1);
    r.sched.start_model("qwen").await.unwrap();
    assert_eq!(state_of(&r, "qwen"), "Hot");
    assert!(r.sched.stop_model("stt-fallback").await.is_err(), "remote backends cannot be stopped");
}
