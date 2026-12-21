mod common;
use common::*;
use serde_json::{Value, json};

async fn get(rig: &Rig, url: &str) -> Value {
    rig.http.get(url).send().await.unwrap().json().await.unwrap()
}
async fn route(rig: &Rig, base: &str, alias: &str, prio: &str, est: u64) -> Value {
    rig.http
        .post(format!("{base}/admin/api/route-test"))
        .json(&json!({"alias": alias, "priority": prio, "est_tokens": est}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap()
}
fn starts(rig: &Rig) -> usize {
    rig.events().iter().filter(|e| e.starts_with("start:") || e.starts_with("stop:")).count()
}

#[tokio::test]
async fn status_and_aliases_shape() {
    let rig = rig().await;
    let base = serve_admin(&rig, None).await;
    let old = get(&rig, &format!("{base}/admin/status")).await;
    assert!(old["backends"].is_array());
    let s = get(&rig, &format!("{base}/admin/api/status")).await;
    assert!(s["backends"].is_array() && s["gpus"].is_array());
    let q = &s["models"]["qwen"];
    assert_eq!(q["tier"], "gpu_exclusive");
    assert_eq!(q["max_concurrency"], 2);
    assert_eq!(q["rideable"], true);
    for k in ["capabilities", "ttl_idle_s", "park"] {
        assert!(q.get(k).is_some(), "missing {k}");
    }
    let a = get(&rig, &format!("{base}/admin/api/aliases")).await;
    let list = a["aliases"].as_array().unwrap();
    let by = |n: &str| list.iter().find(|x| x["name"] == n).unwrap().clone();
    assert_eq!(by("tastiera")["strategy"], "active");
    assert_eq!(by("tastiera")["mode"], "ride");
    assert_eq!(by("tastiera")["defaults_profile"], "nothink");
    assert_eq!(by("whisper-1")["fallbacks"], json!(["stt-fallback"]));
    assert_eq!(by("coding")["targets"], json!(["qwen", "coder"]));
    assert_eq!(by("smart")["overflow_context_tokens"], 50);
}

#[tokio::test]
async fn start_stop_actions() {
    let rig = rig().await;
    let base = serve_admin(&rig, None).await;
    let post = |p: String| {
        let h = rig.http.clone();
        async move { h.post(p).send().await.unwrap() }
    };
    let r = post(format!("{base}/admin/api/models/qwen/start")).await;
    assert_eq!(r.status(), 200);
    let j: Value = r.json().await.unwrap();
    assert_eq!(j["state"], "Hot");
    assert_eq!(rig.count("start:qwen"), 1);
    // starting coder swaps qwen out
    assert_eq!(post(format!("{base}/admin/api/models/coder/start")).await.status(), 200);
    assert_eq!(rig.count("stop:qwen"), 1);
    let r = post(format!("{base}/admin/api/models/coder/stop")).await;
    assert_eq!(r.status(), 200);
    assert_eq!(r.json::<Value>().await.unwrap()["state"], "Stopped");
    assert_eq!(rig.count("stop:coder"), 1);
    assert_eq!(post(format!("{base}/admin/api/models/nope/start")).await.status(), 404);
    assert_eq!(post(format!("{base}/admin/api/models/nope/stop")).await.status(), 404);
    assert_eq!(post(format!("{base}/admin/api/models/stt-fallback/stop")).await.status(), 400);
    // start failure -> 503
    rig.drivers["coder"].set_fail_start(true);
    assert_eq!(post(format!("{base}/admin/api/models/coder/start")).await.status(), 503);
}

#[tokio::test]
async fn route_test_is_side_effect_free() {
    let rig = rig().await;
    let base = serve_admin(&rig, None).await;
    let n0 = starts(&rig);

    // active alias, nothing exclusive hot: fallback would be started
    let r = route(&rig, &base, "local-hot", "interactive", 0).await;
    assert_eq!(r["resolved"]["backend"], "qwen");
    assert_eq!(r["verdict"], "start");
    assert_eq!(r["would_start"], true);
    assert_eq!(r["would_swap"], false);

    // affinity: nothing hot -> preferred
    let r = route(&rig, &base, "coding", "interactive", 0).await;
    assert_eq!(r["resolved"]["backend"], "coder");
    assert_eq!(r["verdict"], "start");
    // defaults applied for ride alias with profile
    let r = route(&rig, &base, "tastiera", "interactive", 0).await;
    assert_eq!(r["resolved"]["defaults"]["chat_template_kwargs"]["enable_thinking"], false);

    // qwen hot: affinity serves it now; spillover with large estimate swaps to coder
    rig.sched.start_model("qwen").await.unwrap();
    let n1 = starts(&rig);
    let r = route(&rig, &base, "coding", "interactive", 0).await;
    assert_eq!(r["resolved"]["backend"], "qwen");
    assert_eq!(r["verdict"], "serve_now");
    let r = route(&rig, &base, "smart", "interactive", 10_000).await;
    assert_eq!(r["resolved"]["backend"], "coder");
    assert_eq!(r["verdict"], "swap");
    assert_eq!(r["would_swap"], true);
    assert_eq!(r["would_stop"], json!(["qwen"]));
    let r = route(&rig, &base, "smart", "background", 1).await;
    assert_eq!(r["resolved"]["backend"], "qwen");
    assert_eq!(r["verdict"], "serve_now");

    // ride alias with a hot but non-rideable model: 503-style result
    rig.sched.start_model("big").await.unwrap();
    let n2 = starts(&rig);
    let r = route(&rig, &base, "tastiera", "interactive", 0).await;
    assert_eq!(r["ok"], false);
    assert_eq!(r["http_status"], 503);
    assert_eq!(r["verdict"], "reject");
    assert!(r["error"].as_str().unwrap().contains("rideable"));

    // unknown alias, bad priority
    assert_eq!(route(&rig, &base, "nope", "interactive", 0).await["http_status"], 404);
    let bad =
        rig.http.post(format!("{base}/admin/api/route-test")).json(&json!({"alias": "qwen", "priority": "weird"})).send().await.unwrap();
    assert_eq!(bad.status(), 400);

    assert!(n0 < n1 && n1 < n2);
    // no route-test between snapshots produced events
    let before = rig.events();
    route(&rig, &base, "smart", "interactive", 10_000).await;
    route(&rig, &base, "local-hot", "background", 0).await;
    assert_eq!(rig.events(), before);
}

#[tokio::test]
async fn auth_on_and_off() {
    let rig = rig().await;
    let open = serve_admin(&rig, None).await;
    assert_eq!(rig.http.get(format!("{open}/admin/api/status")).send().await.unwrap().status(), 200);

    let base = serve_admin(&rig, Some("s3cret")).await;
    for p in ["/admin/status", "/admin/api/status", "/admin/api/aliases"] {
        assert_eq!(rig.http.get(format!("{base}{p}")).send().await.unwrap().status(), 401, "{p}");
    }
    let r = rig.http.post(format!("{base}/admin/api/models/qwen/start")).send().await.unwrap();
    assert_eq!(r.status(), 401);
    assert_eq!(rig.count("start:qwen"), 0);
    let bad = rig.http.get(format!("{base}/admin/status")).bearer_auth("wrong").send().await.unwrap();
    assert_eq!(bad.status(), 401);
    let ok = rig.http.get(format!("{base}/admin/status")).bearer_auth("s3cret").send().await.unwrap();
    assert_eq!(ok.status(), 200);
    // the static UI shell carries no data and must load before a token can be typed
    assert_eq!(rig.http.get(format!("{base}/ui")).send().await.unwrap().status(), 200);
}

#[tokio::test]
async fn ui_is_self_contained() {
    let rig = rig().await;
    let base = serve_admin(&rig, None).await;
    let r = rig.http.get(format!("{base}/ui")).send().await.unwrap();
    assert_eq!(r.status(), 200);
    assert!(r.headers()["content-type"].to_str().unwrap().starts_with("text/html"));
    let html = r.text().await.unwrap();
    for marker in
        ["Dashboard", "Models", "Test route", "/admin/api/status", "/admin/api/route-test", "prefers-color-scheme", "sessionStorage"]
    {
        assert!(html.contains(marker), "missing {marker}");
    }
    assert!(!html.contains("http://") && !html.contains("https://"), "UI must not reference external URLs");
    assert!(!html.contains("innerHTML"), "dynamic text must go through textContent");
    assert!(!html.contains("<script src") && !html.contains("<link "));
}
