//! Second audit, routing/admin items: spillover queue timeout and overflow fallback, alias depth validation, admin key
//! allowed lists with API model groups, route-test honouring maintenance and test mode, `[models.x.env]` tables.
mod common;
use common::*;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use vram_router::config::Config;

static N: AtomicUsize = AtomicUsize::new(0);

fn cfg_with(extra: &str) -> String {
    format!(
        "{CFG}\n[models.cloud]\ntier=\"remote\"\ndriver=\"remote_http\"\nbase_url=\"http://unused/v1\"\nupstream_model=\"cloud-up\"\n{extra}\n"
    )
}

// ---- #5 spillover ---------------------------------------------------------------------------------------------------------

#[tokio::test]
async fn spillover_queue_timeout_moves_interactive_requests_to_the_overflow_target() {
    let toml = cfg_with("[aliases.sp]\nstrategy=\"spillover\"\nprimary=\"qwen\"\noverflow_target=\"cloud\"\nqueue_timeout_ms=100\n");
    let r = rig_delays(&toml, 3, 10, &[("qwen", 3000)]).await;
    let t0 = std::time::Instant::now();
    let resp = r.chat("sp", json!({})).await;
    assert_eq!(resp.status(), 200);
    assert_eq!(resp.headers()["x-resolved-model"], "cloud", "primary still starting after queue_timeout_ms");
    assert!(t0.elapsed() < Duration::from_millis(2500));
}

#[tokio::test]
async fn spillover_without_queue_timeout_waits_for_the_primary() {
    let toml = cfg_with("[aliases.sp]\nstrategy=\"spillover\"\nprimary=\"qwen\"\noverflow_target=\"cloud\"\n");
    let r = rig_delays(&toml, 3, 10, &[("qwen", 300)]).await;
    let resp = r.chat("sp", json!({})).await;
    assert_eq!(resp.headers()["x-resolved-model"], "qwen");
}

#[tokio::test]
async fn spillover_overflow_target_is_a_fallback_when_the_primary_answers_5xx() {
    let toml = cfg_with("[aliases.sp]\nstrategy=\"spillover\"\nprimary=\"qwen\"\noverflow_target=\"cloud\"\n");
    let r = rig(&toml).await;
    r.mocks["qwen"].fail_500.store(true, Ordering::SeqCst);
    let resp = r.chat("sp", json!({})).await;
    assert_eq!(resp.status(), 200);
    assert_eq!(resp.headers()["x-resolved-model"], "cloud");
}

async fn rig(toml: &str) -> Rig {
    rig_with(toml).await
}

// ---- #6 alias validation --------------------------------------------------------------------------------------------------

fn alias_cfg(extra: &str) -> Config {
    Config::parse(&format!(
        r#"
[server]
listen="x"
admin_listen="y"
[hardware]
backend="mock"
[models.m]
tier="gpu_exclusive"
driver="process"
command="x"
port=1
upstream_model="m"
{extra}
"#
    ))
    .unwrap()
}

#[test]
fn validation_rejects_cycles_and_deep_chains_through_affinity_and_fallbacks_and_alias_fallback() {
    let cyc = alias_cfg(
        "[aliases.a]\nstrategy=\"affinity\"\ncandidates=[\"b\"]\npreferred=\"b\"\n[aliases.b]\nstrategy=\"pinned\"\ntarget=\"a\"\n",
    );
    assert!(cyc.validate().iter().any(|e| e.contains("cyclic")), "{:?}", cyc.validate());
    let chain = alias_cfg(
        "[aliases.x1]\nstrategy=\"pinned\"\ntarget=\"m\"\nfallbacks=[\"x2\"]\n[aliases.x2]\nstrategy=\"pinned\"\ntarget=\"m\"\nfallbacks=[\"x3\"]\n\
         [aliases.x3]\nstrategy=\"pinned\"\ntarget=\"m\"\nfallbacks=[\"x4\"]\n[aliases.x4]\nstrategy=\"pinned\"\ntarget=\"m\"\n",
    );
    assert!(chain.validate().iter().any(|e| e.starts_with("alias x1: chain")), "{:?}", chain.validate());
    let act = alias_cfg("[aliases.p]\nstrategy=\"pinned\"\ntarget=\"m\"\n[aliases.act]\nstrategy=\"active\"\nfallback=\"p\"\n");
    assert!(act.validate().iter().any(|e| e.contains("active fallback p must be a model")), "{:?}", act.validate());
    // fine: a shallow affinity -> pinned -> model chain
    let ok = alias_cfg(
        "[aliases.a]\nstrategy=\"affinity\"\ncandidates=[\"b\"]\npreferred=\"b\"\n[aliases.b]\nstrategy=\"pinned\"\ntarget=\"m\"\n",
    );
    assert!(ok.validate().is_empty(), "{:?}", ok.validate());
}

// ---- admin harness --------------------------------------------------------------------------------------------------------

struct Env {
    rig: Rig,
    admin: String,
    _path: PathBuf,
}

async fn env(text: &str) -> Env {
    let rig = rig_with(text).await;
    let dir = std::env::temp_dir().join(format!("vr-a2-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("config.toml");
    std::fs::write(&path, text).unwrap();
    rig.sched.cfg.set_source(path.clone(), text.to_string());
    let admin = serve_admin(&rig, None).await;
    Env { rig, admin, _path: path }
}

impl Env {
    async fn send(&self, m: reqwest::Method, p: &str, body: Option<Value>) -> (u16, Value) {
        let mut rb = self.rig.http.request(m, format!("{}{p}", self.admin));
        if let Some(b) = body {
            rb = rb.json(&b);
        }
        let r = rb.send().await.unwrap();
        (r.status().as_u16(), r.json().await.unwrap_or(Value::Null))
    }
    async fn put(&self, p: &str, b: Value) -> (u16, Value) {
        self.send(reqwest::Method::PUT, p, Some(b)).await
    }
    async fn post(&self, p: &str, b: Value) -> (u16, Value) {
        self.send(reqwest::Method::POST, p, Some(b)).await
    }
}

// ---- #7 [models.x.env] as a real table ------------------------------------------------------------------------------------

#[tokio::test]
async fn model_edit_keeps_a_secret_stored_in_a_real_env_table() {
    let text = CFG.replace(
        "min_free_mib = { gpu0 = 5000 }\n[models.coder]",
        "min_free_mib = { gpu0 = 5000 }\n[models.qwen.env]\nLOG_LEVEL = \"info\"\nAPI_TOKEN = \"shh-do-not-show\"\n[models.coder]",
    );
    assert!(text.contains("[models.qwen.env]"));
    let e = env(&text).await;
    let (st, v) = e
        .put("/admin/api/config/models/qwen", json!({"max_concurrency": 3, "env": {"LOG_LEVEL": "debug", "API_TOKEN": "<redacted>"}}))
        .await;
    assert_eq!(st, 200, "{v}");
    let m = e.rig.sched.cfg.current().models["qwen"].clone();
    assert_eq!(m.env["API_TOKEN"], "shh-do-not-show");
    assert_eq!(m.env["LOG_LEVEL"], "debug");
    assert_eq!(m.max_concurrency, Some(3));
}

// ---- #14a allowed_aliases with API model names / access groups ------------------------------------------------------------

#[tokio::test]
async fn admin_key_allowed_list_accepts_api_model_names_and_access_groups() {
    unsafe { std::env::set_var("VR_A2_SECRET", "test-master-secret-0123456789") };
    let dir = std::env::temp_dir().join(format!("vr-a2s-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
    let root = hex::encode(Sha256::digest(b"root-key"));
    let text = format!(
        "{}\n[[server.api_keys]]\nname=\"root\"\nkey_sha256=\"{root}\"\nadmin=true\nallowed_aliases=[\"*\"]\n",
        CFG.replace(
            "max_retryable_body_bytes = 1048576",
            &format!("max_retryable_body_bytes = 1048576\nstate_dir = {:?}\nsecret_key_env = \"VR_A2_SECRET\"", dir.to_str().unwrap())
        )
    );
    let e = env(&text).await;
    let dep = json!({"model_name": "paid-a", "litellm_params": {"model": "openai/up-id", "api_key": "sk-x", "api_base": "http://127.0.0.1:9/v1", "allow_custom_api_base": true},
        "model_info": {"id": "dep-1", "access_groups": ["paid"]}});
    let r = e.rig.http.post(format!("{}/model/new", e.rig.url)).bearer_auth("root-key").json(&dep).send().await.unwrap();
    assert_eq!(r.status(), 200, "{}", r.text().await.unwrap());
    let (st, v) = e.post("/admin/api/keys", json!({"name": "ka", "allowed_aliases": ["paid", "paid-a", "local-hot"]})).await;
    assert_eq!(st, 200, "{v}");
    let (st, v) = e.put("/admin/api/keys/ka", json!({"allowed_aliases": ["paid"]})).await;
    assert_eq!(st, 200, "{v}");
    assert_eq!(e.post("/admin/api/keys", json!({"name": "kb", "allowed_aliases": ["ghost"]})).await.0, 422);
}

// ---- #18b route-test honours maintenance and test mode --------------------------------------------------------------------

#[tokio::test]
async fn route_test_reports_maintenance_and_test_mode() {
    let r = rig_with(CFG).await;
    let base = serve_admin(&r, None).await;
    let rt = |prio: &'static str| {
        let (h, base) = (r.http.clone(), base.clone());
        async move {
            h.post(format!("{base}/admin/api/route-test"))
                .json(&json!({"alias": "local-hot", "priority": prio}))
                .send()
                .await
                .unwrap()
                .json::<Value>()
                .await
                .unwrap()
        }
    };
    assert_eq!(rt("background").await["verdict"], "start");
    // test mode: a cold model would not be started
    r.sched.test_mode_enable(Some(300), "t", "tester").unwrap();
    let v = rt("interactive").await;
    assert_eq!(v["verdict"], "reject", "{v}");
    assert_eq!(v["http_status"], 503);
    assert!(v["reasons"][0].as_str().unwrap().contains("test mode"));
    r.sched.test_mode_disable("tester");
    // maintenance: background is refused, interactive is not
    r.http.post(format!("{base}/admin/api/maintenance")).json(&json!({"on": true})).send().await.unwrap();
    let v = rt("background").await;
    assert_eq!((v["verdict"].as_str(), v["http_status"].as_u64()), (Some("reject"), Some(503)), "{v}");
    assert!(v["error"].as_str().unwrap().contains("maintenance"));
    assert_eq!(rt("interactive").await["verdict"], "start");
}
