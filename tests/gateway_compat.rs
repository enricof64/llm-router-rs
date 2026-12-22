//! Production-readiness policy of the gateway: rerank path aliases, request/header timeouts, default `max_tokens`,
//! `/model/info` for config entries, admin exposure, compat passthrough limits, multipart errors.
mod common;
use common::*;
use serde_json::{Value, json};
use std::time::Duration;

fn with_server(extra: &str) -> String {
    CFG.replace("max_retryable_body_bytes = 1048576", &format!("max_retryable_body_bytes = 1048576\n{extra}"))
}

async fn post(r: &Rig, base: &str, path: &str, body: Value) -> reqwest::Response {
    r.http.post(format!("{base}{path}")).json(&body).timeout(Duration::from_secs(8)).send().await.unwrap()
}

#[tokio::test]
async fn rerank_path_aliases_behave_identically_on_both_listeners() {
    let r = rig().await;
    for base in [r.url.clone(), r.compat_url.clone()] {
        for path in ["/rerank", "/reranking", "/v1/rerank", "/v1/reranking"] {
            let resp = post(&r, &base, path, json!({"model": "embedder", "query": "q", "documents": ["a"]})).await;
            assert_eq!(resp.status(), 200, "{base}{path}");
            let v: Value = resp.json().await.unwrap();
            assert_eq!(v["backend"], "embedder", "{path}");
            assert_eq!(v["model_seen"], "bge", "{path}: upstream model id substituted");
        }
    }
}

#[tokio::test]
async fn non_streaming_request_times_out_with_504() {
    let r = rig_with(&with_server("request_timeout_s = 1")).await;
    let t = std::time::Instant::now();
    let resp = r.chat("embedder", json!({"hang": true})).await;
    assert_eq!(resp.status(), 504);
    assert_eq!(resp.json::<Value>().await.unwrap()["error"]["type"], "upstream_timeout");
    assert!(t.elapsed() < Duration::from_secs(6));
    // the slot is released: a normal request right after works
    assert_eq!(r.chat("embedder", json!({})).await.status(), 200);
}

#[tokio::test]
async fn header_timeout_covers_streams_too() {
    let r = rig_with(&with_server("upstream_header_timeout_s = 1\nrequest_timeout_s = 0")).await;
    let t = std::time::Instant::now();
    let resp = r.chat("embedder", json!({"hang": true, "stream": true})).await;
    assert_eq!(resp.status(), 504, "hot stream: dispatch waits for headers only up to the header timeout");
    assert!(t.elapsed() < Duration::from_secs(6));
    let resp = r.chat("embedder", json!({"hang": true})).await;
    assert_eq!(resp.status(), 504);
    assert_eq!(r.chat("embedder", json!({})).await.status(), 200);
}

#[tokio::test]
async fn default_max_tokens_is_injected_only_when_absent() {
    let r = rig_with(&with_server("default_max_tokens = 100")).await;
    let seen = |v: Value| v["max_tokens"].clone();
    assert_eq!(seen(r.chat("embedder", json!({})).await.json().await.unwrap()), json!(100));
    assert_eq!(seen(r.chat("embedder", json!({"max_tokens": 5})).await.json().await.unwrap()), json!(5));
    assert_eq!(seen(r.chat("embedder", json!({"max_completion_tokens": 7})).await.json().await.unwrap()), Value::Null);
    // not for embeddings / rerank
    let e: Value = post(&r, &r.url, "/v1/embeddings", json!({"model": "embedder", "input": "x"})).await.json().await.unwrap();
    assert_eq!(e["max_tokens"], Value::Null);
    let k: Value = post(&r, &r.url, "/rerank", json!({"model": "embedder", "query": "q"})).await.json().await.unwrap();
    assert_eq!(k["max_tokens"], Value::Null);
    // an alias default wins over the gateway default
    let cfg = with_server("default_max_tokens = 100")
        + "\n[aliases.capped]\nstrategy=\"pinned\"\ntarget=\"embedder\"\ndefaults = { max_tokens = 9 }\n";
    let r2 = rig_with(&cfg).await;
    assert_eq!(seen(r2.chat("capped", json!({})).await.json().await.unwrap()), json!(9));
    // 0 = off
    let r3 = rig_with(&with_server("default_max_tokens = 0")).await;
    assert_eq!(seen(r3.chat("embedder", json!({})).await.json().await.unwrap()), Value::Null);
}

#[test]
fn admin_exposure_validation() {
    use vram_router::config::Config;
    let cfg = |listen: &str, extra: &str| {
        Config::parse(&format!("[server]\nlisten=\"x\"\nadmin_listen=\"{listen}\"\n{extra}\n[hardware]\nbackend=\"mock\"\n"))
            .unwrap()
            .server
    };
    for l in ["127.0.0.1:8084", "[::1]:8084", "localhost:8084"] {
        assert_eq!(cfg(l, "").check_admin_exposure(None), Ok(false), "{l}");
    }
    let open = cfg("0.0.0.0:8084", "");
    let e = open.check_admin_exposure(None).unwrap_err();
    assert!(e.contains("admin_token_env"), "{e}");
    assert!(open.check_admin_exposure(Some("")).is_err(), "empty token does not count");
    assert_eq!(open.check_admin_exposure(Some("s3cret")), Ok(false));
    assert!(cfg("198.51.100.5:8084", "").check_admin_exposure(None).is_err());
    assert_eq!(cfg("0.0.0.0:8084", "allow_open_admin = true").check_admin_exposure(None), Ok(true));
}

#[tokio::test]
async fn admin_listener_has_no_cors_and_reports_auth_state() {
    let r = rig().await;
    let admin = serve_admin(&r, None).await;
    let pre = r
        .http
        .request(reqwest::Method::OPTIONS, format!("{admin}/admin/status"))
        .header("origin", "http://evil.example")
        .header("access-control-request-method", "GET")
        .send()
        .await
        .unwrap();
    assert!(pre.headers().get("access-control-allow-origin").is_none());
    let s: Value = r.http.get(format!("{admin}/admin/status")).send().await.unwrap().json().await.unwrap();
    assert_eq!(s["auth_enabled"], json!(false), "no api_keys in CFG");
}

#[tokio::test]
async fn model_info_lists_config_aliases_and_models() {
    let key = "k-admin";
    let cfg = CFG.replace(
        "[aliases.local-hot]\nstrategy=\"active\"\nfallback=\"qwen\"",
        "[aliases.local-hot]\nstrategy=\"active\"\nfallback=\"qwen\"\nmodel_info = { max_input_tokens = 100000, supports_reasoning = true }",
    ) + &format!(
        "\n[[server.api_keys]]\nname=\"root\"\nkey_sha256=\"{}\"\nadmin=true\nallowed_aliases=[\"*\"]\n",
        hex::encode(<sha2::Sha256 as sha2::Digest>::digest(key.as_bytes()))
    );
    let cfg = cfg.replace(
        "max_retryable_body_bytes = 1048576",
        &format!(
            "max_retryable_body_bytes = 1048576\nsecret_key_env = \"VR_GW_SECRET\"\nstate_dir = \"{}\"",
            std::env::temp_dir().join(format!("vr-gw-{}", std::process::id())).display()
        ),
    );
    unsafe { std::env::set_var("VR_GW_SECRET", "test-master-secret-0123456789") };
    let r = rig_with(&cfg).await;
    let v: Value = r.http.get(format!("{}/model/info", r.url)).bearer_auth(key).send().await.unwrap().json().await.unwrap();
    let d = v["data"].as_array().unwrap();
    let e = d.iter().find(|e| e["model_name"] == "local-hot").expect("alias listed");
    assert_eq!(e["model_info"]["max_input_tokens"], 100000);
    assert_eq!(e["model_info"]["supports_reasoning"], true);
    assert_eq!(e["litellm_params"]["model"], "qwen-up");
    assert!(d.iter().any(|e| e["model_name"] == "qwen"), "listed models too");
    // keyless / non-admin stays refused
    assert_eq!(r.http.get(format!("{}/model/info", r.url)).send().await.unwrap().status(), 401);
}

#[tokio::test]
async fn compat_upstream_passthrough_is_read_only_and_limited() {
    let r = rig().await;
    r.chat("qwen", json!({})).await;
    let c = &r.compat_url;
    assert_eq!(r.http.get(format!("{c}/upstream/qwen/slots")).send().await.unwrap().status(), 200);
    for (m, p) in [
        ("POST", "slots"),
        ("DELETE", "slots"),
        ("GET", "v1/chat/completions"),
        ("POST", "v1/chat/completions"),
        ("GET", "admin"),
        ("GET", "slots/../x"),
    ] {
        let resp = r.http.request(m.parse().unwrap(), format!("{c}/upstream/qwen/{p}")).send().await.unwrap();
        assert_eq!(resp.status(), 403, "{m} {p}");
    }
}

#[tokio::test]
async fn buffered_multipart_parse_error_is_400() {
    let r = rig().await;
    let body = "--X\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-1\r\n--X\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\nDATA";
    let resp = r
        .http
        .post(format!("{}/v1/audio/transcriptions", r.url))
        .header("content-type", "multipart/form-data; boundary=X")
        .body(body)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 400);
}
