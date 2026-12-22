//! Management UI phase 4: structured comment-preserving edits, API keys, events ring, maintenance mode, audit log, UI shell.
mod common;
use common::*;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

const BASE: &str = r#"# top-of-file comment: keep me
[server]
listen="x"
admin_listen="y"
max_retryable_body_bytes = 1048576
# server section comment: keep me
%SERVER_EXTRA%
[hardware]
backend="mock"
safety_margin_mib = 100
[[hardware.gpus]]
id="gpu0"
uuid="GPU-0"
[scheduler]
drain_timeout_s = 5   # scheduler inline comment: keep me
background_max_wait_s = 1
vram_wait_s = 1
restart_backoff_ms = 30

# models header comment: keep me
[models.embedder]
tier="gpu_resident"
driver="process"
command="x"
port=1
upstream_model="bge"
reserved_vram_mib = { gpu0 = 1000 }
autostart = true

# qwen block comment: keep me
[models.qwen]
tier="gpu_exclusive"
driver="process"
command="x"
port=3
upstream_model="qwen-up"
# untouched key comment: keep me
max_concurrency = 2   # slots inline comment: keep me
rideable = true
profiles = { nothink = { cache_prompt = false } }
env = { LOG_LEVEL = "info", API_TOKEN = "shh-do-not-show" }
min_free_mib = { gpu0 = 5000 }

[models.coder]
tier="gpu_exclusive"
driver="process"
command="x"
port=4
upstream_model="coder-up"
min_free_mib = { gpu0 = 5000 }

# aliases header comment: keep me
# the pick alias comment: keep me
[aliases.pick]
strategy="pinned"
target="qwen"   # pick target inline comment: keep me
"#;

fn base(server_extra: &str) -> String {
    BASE.replace("%SERVER_EXTRA%", server_extra)
}

static N: AtomicUsize = AtomicUsize::new(0);

struct Env {
    rig: Rig,
    admin: String,
    path: PathBuf,
}

async fn env(text: &str) -> Env {
    env_tok(text, None).await
}

async fn env_tok(text: &str, token: Option<&str>) -> Env {
    let rig = rig_full(text, 6, 50).await;
    let dir = std::env::temp_dir().join(format!("vr-uied-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("config.toml");
    std::fs::write(&path, text).unwrap();
    rig.sched.cfg.set_source(path.clone(), text.to_string());
    let admin = serve_admin(&rig, token).await;
    Env { rig, admin, path }
}

impl Env {
    fn file(&self) -> String {
        std::fs::read_to_string(&self.path).unwrap()
    }
    fn url(&self, p: &str) -> String {
        format!("{}{p}", self.admin)
    }
    async fn send(&self, m: reqwest::Method, p: &str, body: Option<Value>) -> (u16, Value) {
        let mut rb = self.rig.http.request(m, self.url(p)).header("x-admin-actor", "tester");
        if let Some(b) = body {
            rb = rb.json(&b);
        }
        let r = rb.send().await.unwrap();
        let st = r.status().as_u16();
        (st, r.json().await.unwrap_or(Value::Null))
    }
    async fn put(&self, p: &str, b: Value) -> (u16, Value) {
        self.send(reqwest::Method::PUT, p, Some(b)).await
    }
    async fn post(&self, p: &str, b: Value) -> (u16, Value) {
        self.send(reqwest::Method::POST, p, Some(b)).await
    }
    async fn del(&self, p: &str) -> (u16, Value) {
        self.send(reqwest::Method::DELETE, p, None).await
    }
    async fn get(&self, p: &str) -> Value {
        self.rig.http.get(self.url(p)).send().await.unwrap().json().await.unwrap()
    }
    fn audit(&self) -> Vec<Value> {
        let mut p = self.path.clone().into_os_string();
        p.push(".audit.jsonl");
        std::fs::read_to_string(PathBuf::from(p)).unwrap_or_default().lines().map(|l| serde_json::from_str(l).unwrap()).collect()
    }
    async fn chat_with(&self, model: &str, key: Option<&str>, prio: Option<&str>) -> reqwest::Response {
        let mut rb = self
            .rig
            .http
            .post(format!("{}/v1/chat/completions", self.rig.url))
            .json(&json!({"model": model, "messages": [{"role": "user", "content": "hi"}]}));
        if let Some(k) = key {
            rb = rb.bearer_auth(k);
        }
        if let Some(p) = prio {
            rb = rb.header("x-priority", p);
        }
        rb.send().await.unwrap()
    }
}

fn assert_comments_kept(t: &str, which: &[&str]) {
    for w in which {
        assert!(t.contains(w), "comment lost: {w}\n----\n{t}");
    }
}

const ALL_COMMENTS: &[&str] = &[
    "# top-of-file comment: keep me",
    "# server section comment: keep me",
    "# scheduler inline comment: keep me",
    "# models header comment: keep me",
    "# qwen block comment: keep me",
    "# untouched key comment: keep me",
    "# slots inline comment: keep me",
    "# aliases header comment: keep me",
    "# the pick alias comment: keep me",
    "# pick target inline comment: keep me",
];

#[tokio::test]
async fn alias_edit_round_trips_comments_and_goes_through_validation() {
    let e = env(&base("")).await;
    // dry run: validator + diff, nothing written
    let before = e.file();
    let (st, v) = e.put("/admin/api/config/aliases/pick?dry_run=1", json!({"strategy": "pinned", "targets": ["coder"]})).await;
    assert_eq!(st, 200, "{v}");
    assert_eq!(v["dry_run"], true);
    assert_eq!(v["ok"], true);
    assert_eq!(v["diff"]["aliases_changed"], json!(["pick"]));
    assert_eq!(e.file(), before);

    // real edit: retarget + fallback + defaults
    let (st, v) = e
        .put(
            "/admin/api/config/aliases/pick",
            json!({"strategy": "pinned", "targets": ["coder"], "fallbacks": ["qwen"], "defaults": {"temperature": 0.2}}),
        )
        .await;
    assert_eq!(st, 200, "{v}");
    assert_eq!(v["applied"], true);
    let t = e.file();
    assert_comments_kept(&t, ALL_COMMENTS);
    assert!(t.contains("coder") && t.contains("temperature"), "{t}");
    let cfg = e.rig.sched.cfg.current();
    match &cfg.aliases["pick"] {
        vram_router::config::Alias::Pinned { target, fallbacks, defaults, .. } => {
            assert_eq!(target, "coder");
            assert_eq!(fallbacks, &vec!["qwen".to_string()]);
            assert_eq!(defaults["temperature"], json!(0.2));
        }
        o => panic!("{o:?}"),
    }
    assert_eq!(e.rig.sched.config_history().unwrap().len(), 1, "a backup was made");
    // GET round-trips into PUT
    let al = e.get("/admin/api/aliases").await;
    let cur = al["aliases"].as_array().unwrap().iter().find(|a| a["name"] == "pick").unwrap().clone();
    let (st, _) = e.put("/admin/api/config/aliases/pick?dry_run=1", cur).await;
    assert_eq!(st, 200);

    // new alias (all four strategies reachable), then strategy change drops the old keys
    let (st, v) = e.put("/admin/api/config/aliases/fast", json!({"strategy": "active", "mode": "hot", "fallbacks": ["qwen"]})).await;
    assert_eq!(st, 200, "{v}");
    assert_eq!(v["diff"]["aliases_added"], json!(["fast"]));
    let (st, v) =
        e.put("/admin/api/config/aliases/fast", json!({"strategy": "affinity", "targets": ["qwen", "coder"], "preferred": "coder"})).await;
    assert_eq!(st, 200, "{v}");
    assert!(!e.file().contains("fallback ="), "stale key of the old strategy removed");
    assert_comments_kept(&e.file(), ALL_COMMENTS);

    // delete + unknown
    let (st, v) = e.del("/admin/api/config/aliases/fast").await;
    assert_eq!(st, 200, "{v}");
    assert_eq!(v["diff"]["aliases_removed"], json!(["fast"]));
    assert_eq!(e.del("/admin/api/config/aliases/fast").await.0, 404);
    assert_comments_kept(&e.file(), ALL_COMMENTS);
    assert!(!e.rig.sched.cfg.current().aliases.contains_key("fast"));
}

#[tokio::test]
async fn invalid_structured_edits_are_rejected_and_the_old_config_kept() {
    let e = env(&base("")).await;
    let before = e.file();
    let hist = e.rig.sched.config_history().unwrap().len();
    for (p, b) in [
        ("/admin/api/config/aliases/pick", json!({"strategy": "pinned", "targets": ["nope"]})),
        ("/admin/api/config/aliases/pick", json!({"strategy": "weird", "targets": ["qwen"]})),
        ("/admin/api/config/aliases/pick", json!({"strategy": "pinned"})),
        ("/admin/api/config/models/qwen", json!({"park": "bogus"})),
        ("/admin/api/config/models/qwen", json!({"max_concurrency": 0})),
        ("/admin/api/config/models/qwen", json!({"port": 99})),
        ("/admin/api/config/models/qwen", json!({"depends_on": ["ghost"]})),
        ("/admin/api/config/models/qwen", json!({"env": {"API_TOKEN": "new-secret"}})),
        ("/admin/api/config/models/qwen", json!({"upstream_model": null})),
    ] {
        let (st, v) = e.put(p, b.clone()).await;
        assert_eq!(st, 422, "{p} {b}: {v}");
    }
    assert_eq!(e.put("/admin/api/config/models/ghost", json!({"rideable": true})).await.0, 404);
    // a model an alias points at cannot be deleted
    let (st, v) = e.del("/admin/api/config/models/qwen").await;
    assert_eq!(st, 422, "{v}");
    assert!(v["errors"][0].as_str().unwrap().contains("unknown target qwen"), "{v}");
    assert_eq!(e.file(), before, "file untouched by every rejected edit");
    assert_eq!(e.rig.sched.config_history().unwrap().len(), hist, "no backup for rejected edits");
    assert!(e.rig.sched.cfg.current().models.contains_key("qwen"));
    // rejections are audited
    assert!(e.audit().iter().any(|l| l["action"] == "alias.put" && l["result"].as_str().unwrap().starts_with("rejected")));
}

#[tokio::test]
async fn model_edit_preserves_comments_and_never_exposes_secrets() {
    let e = env(&base("")).await;
    // secrets are redacted on read
    let s = e.get("/admin/api/status").await;
    assert_eq!(s["models"]["qwen"]["env"]["API_TOKEN"], "<redacted>");
    assert_eq!(s["models"]["qwen"]["env"]["LOG_LEVEL"], "info");
    assert!(!s.to_string().contains("shh-do-not-show"));
    assert_eq!(s["models"]["qwen"]["upstream_model"], "qwen-up");
    assert_eq!(s["models"]["qwen"]["removed"], false);

    let (st, v) = e
        .put(
            "/admin/api/config/models/qwen",
            json!({
                "capabilities": ["chat", "vision"], "ttl_idle_s": 90, "rideable": false, "park": "unload", "park_verified": true,
                "listed": false, "host_ram_mib": 2048, "reserved_vram_mib": {"gpu0": 4000}, "min_free_mib": {"gpu0": 4500},
                "profiles": {"nothink": {"cache_prompt": false}, "think": {"chat_template_kwargs": {"enable_thinking": true}}},
                "depends_on": ["embedder"], "upstream_model": "qwen-up2", "args": ["--ctx", "8192"],
                "env": {"LOG_LEVEL": "debug", "API_TOKEN": "<redacted>"}
            }),
        )
        .await;
    assert_eq!(st, 200, "{v}");
    let t = e.file();
    assert_comments_kept(&t, ALL_COMMENTS);
    assert!(t.contains("shh-do-not-show"), "redacted placeholder keeps the stored secret");
    assert!(!t.contains("<redacted>"));
    let m = e.rig.sched.cfg.current().models["qwen"].clone();
    assert_eq!(m.ttl_idle_s, 90);
    assert!(!m.rideable && m.park_verified && !m.listed);
    assert_eq!(m.capabilities, vec!["chat", "vision"]);
    assert_eq!(m.args, vec!["--ctx", "8192"]);
    assert_eq!(m.env["LOG_LEVEL"], "debug");
    assert_eq!(m.env["API_TOKEN"], "shh-do-not-show");
    assert_eq!(m.upstream_model, "qwen-up2");
    assert_eq!(m.min_free_mib["gpu0"], 4500);
    assert!(m.profiles.contains_key("think"));
    // null removes a key (back to the default); max_concurrency comment is still there
    let (st, _) = e.put("/admin/api/config/models/qwen", json!({"park": null, "ttl_idle_s": null})).await;
    assert_eq!(st, 200);
    assert!(e.rig.sched.cfg.current().models["qwen"].park.is_none());
    assert_comments_kept(&e.file(), ALL_COMMENTS);

    // delete an unreferenced model
    let (st, v) = e.del("/admin/api/config/models/coder").await;
    assert_eq!(st, 200, "{v}");
    assert_eq!(v["diff"]["models_removed"], json!(["coder"]));
    assert_comments_kept(&e.file(), ALL_COMMENTS);
    let a = e.audit();
    assert!(!serde_json::to_string(&a).unwrap().contains("shh-do-not-show"));
}

#[tokio::test]
async fn key_create_shows_plaintext_once_stores_only_the_hash_and_authenticates() {
    let e = env(&base("")).await;
    // no keys yet: the gateway is open
    assert_eq!(e.chat_with("pick", None, None).await.status(), 200);
    let (st, v) = e.post("/admin/api/keys", json!({"name": "ci-bot", "allowed_aliases": ["pick"]})).await;
    assert_eq!(st, 200, "{v}");
    let key = v["key"].as_str().unwrap().to_string();
    assert!(key.starts_with("sk-") && key.len() == 3 + 64, "{key}");
    let hash = hex::encode(Sha256::digest(key.as_bytes()));
    let t = e.file();
    assert!(t.contains(&hash), "sha256 stored");
    assert!(!t.contains(&key), "plaintext never written to the config");
    assert_comments_kept(&t, ALL_COMMENTS);
    // not retrievable afterwards: not in the list, not in the config API, not in the audit log, not in events
    let l = e.get("/admin/api/keys").await;
    assert_eq!(l["auth_enabled"], true);
    let list = l["keys"].as_array().unwrap();
    assert_eq!(list.len(), 1);
    assert_eq!(list[0]["name"], "ci-bot");
    assert_eq!(list[0]["kind"], "sha256");
    assert_eq!(list[0]["allowed_aliases"], json!(["pick"]));
    assert!(list[0]["last_seen_ms"].is_null());
    for dump in [
        l.to_string(),
        serde_json::to_string(&e.audit()).unwrap(),
        e.get("/admin/api/events").await.to_string(),
        e.get("/admin/api/audit").await.to_string(),
    ] {
        assert!(!dump.contains(&key) && !dump.contains(&hash), "{dump}");
    }
    // the new key authenticates against the gateway; keyless callers are now refused
    assert_eq!(e.chat_with("pick", Some(&key), None).await.status(), 200);
    assert_eq!(e.chat_with("pick", None, None).await.status(), 401);
    assert_eq!(e.chat_with("pick", Some("sk-wrong"), None).await.status(), 401);
    assert_eq!(e.chat_with("coder", Some(&key), None).await.status(), 403, "alias not allowed");
    let l = e.get("/admin/api/keys").await;
    assert!(l["keys"][0]["last_seen_ms"].as_u64().unwrap() > 0, "last_seen tracked in memory");

    // duplicates and bad input
    assert_eq!(e.post("/admin/api/keys", json!({"name": "ci-bot"})).await.0, 422);
    assert_eq!(e.post("/admin/api/keys", json!({"name": "bad name!"})).await.0, 422);
    assert_eq!(e.post("/admin/api/keys", json!({"name": "x", "allowed_aliases": ["ghost"]})).await.0, 422);
    assert_eq!(e.file().matches("key_sha256").count(), 1);

    // widen the key, then delete it: the gateway opens up again
    let (st, v) = e.put("/admin/api/keys/ci-bot", json!({"allowed_aliases": ["pick", "coder"]})).await;
    assert_eq!(st, 200, "{v}");
    assert_eq!(e.chat_with("coder", Some(&key), None).await.status(), 200);
    assert_eq!(e.put("/admin/api/keys/ghost", json!({"allowed_aliases": []})).await.0, 404);
    let (st, _) = e.del("/admin/api/keys/ci-bot").await;
    assert_eq!(st, 200);
    assert_eq!(e.del("/admin/api/keys/ci-bot").await.0, 404);
    assert!(!e.file().contains(&hash));
    assert_eq!(e.chat_with("pick", None, None).await.status(), 200);
    assert_comments_kept(&e.file(), ALL_COMMENTS);
}

#[tokio::test]
async fn keys_in_an_inline_array_are_edited_in_place() {
    let k0 = hex::encode(Sha256::digest(b"old-key"));
    let extra = format!(
        "api_keys=[{{name=\"k0\", key_sha256=\"{k0}\", allowed_aliases=[\"*\"]}}, {{name=\"envkey\", key_env=\"SOME_ENV_VAR_NOT_SET\"}}]"
    );
    let e = env(&base(&extra)).await;
    let l = e.get("/admin/api/keys").await;
    let kinds: Vec<(&str, &str)> =
        l["keys"].as_array().unwrap().iter().map(|k| (k["name"].as_str().unwrap(), k["kind"].as_str().unwrap())).collect();
    assert_eq!(kinds, vec![("k0", "sha256"), ("envkey", "env")]);
    assert!(!l.to_string().contains("SOME_ENV_VAR_NOT_SET"), "not even the env var name is listed");
    let (st, v) = e.post("/admin/api/keys", json!({"name": "new", "allowed_aliases": ["*"]})).await;
    assert_eq!(st, 200, "{v}");
    let key = v["key"].as_str().unwrap();
    assert_eq!(e.chat_with("pick", Some(key), None).await.status(), 200);
    assert_eq!(e.chat_with("pick", Some("old-key"), None).await.status(), 200, "pre-existing key untouched");
    let (st, _) = e.put("/admin/api/keys/k0", json!({"allowed_aliases": ["pick"]})).await;
    assert_eq!(st, 200);
    assert_eq!(e.chat_with("coder", Some("old-key"), None).await.status(), 403);
    let (st, _) = e.del("/admin/api/keys/envkey").await;
    assert_eq!(st, 200);
    assert_eq!(e.rig.sched.cfg.current().server.api_keys.len(), 2);
    assert_comments_kept(&e.file(), ALL_COMMENTS);
}

#[tokio::test]
async fn audit_log_records_every_change_and_rotates() {
    let e = env(&base("")).await;
    let t = e.file();
    // apply + reload + rollback through the existing endpoints
    let apply = e
        .rig
        .http
        .post(e.url("/admin/api/config/apply"))
        .header("x-admin-actor", "alice\tsmith")
        .header("content-type", "application/toml")
        .body(t.replace("drain_timeout_s = 5", "drain_timeout_s = 6"))
        .send()
        .await
        .unwrap();
    assert_eq!(apply.status(), 200);
    let bad = e
        .rig
        .http
        .post(e.url("/admin/api/config/apply"))
        .header("content-type", "application/toml")
        .body("nope = = =")
        .send()
        .await
        .unwrap();
    assert_eq!(bad.status(), 422);
    let hist = e.get("/admin/api/config/history").await;
    let b = hist["backups"][0]["name"].as_str().unwrap().to_string();
    let (st, _) = e.post(&format!("/admin/api/config/rollback/{b}"), json!(null)).await;
    assert_eq!(st, 200);
    let (st, _) = e.post("/admin/api/config/reload", json!(null)).await;
    assert_eq!(st, 200);
    e.put("/admin/api/config/aliases/pick", json!({"strategy": "pinned", "targets": ["coder"]})).await;
    e.post("/admin/api/keys", json!({"name": "audit-key"})).await;
    e.post("/admin/api/maintenance", json!({"on": true})).await;
    e.post("/admin/api/maintenance", json!({"on": false})).await;

    let a = e.audit();
    let actions: Vec<&str> = a.iter().map(|l| l["action"].as_str().unwrap()).collect();
    assert_eq!(
        actions,
        ["config.apply", "config.apply", "config.rollback", "config.reload", "alias.put", "key.create", "maintenance", "maintenance"]
    );
    for l in &a {
        for k in ["time_ms", "time", "actor", "action", "summary", "result"] {
            assert!(l.get(k).is_some(), "{k} in {l}");
        }
    }
    assert_eq!(a[0]["actor"], "alicesmith", "control characters stripped");
    assert_eq!(a[1]["actor"], "admin", "default actor");
    assert!(a[1]["result"].as_str().unwrap().starts_with("rejected"));
    assert_eq!(a[4]["actor"], "tester");
    assert!(a[0]["summary"].as_str().unwrap().contains("scheduler ~"), "{}", a[0]);
    assert!(a[5]["summary"].as_str().unwrap().starts_with("key audit-key (allowed_aliases: )"), "{}", a[5]);
    // served by the API, newest first
    let api = e.get("/admin/api/audit?limit=3").await;
    assert_eq!(api["entries"].as_array().unwrap().len(), 3);
    assert_eq!(api["entries"][0]["action"], "maintenance");

    // size-capped rotation: one previous generation is kept
    let mut p = e.path.clone().into_os_string();
    p.push(".audit.jsonl");
    std::fs::write(&p, "x".repeat(1024 * 1024 + 10) + "\n").unwrap();
    e.post("/admin/api/maintenance", json!({"on": false})).await;
    let mut old = p.clone();
    old.push(".1");
    assert!(PathBuf::from(&old).exists(), "rotated");
    assert_eq!(e.audit().len(), 1, "fresh file after rotation");
}

#[tokio::test]
async fn events_ring_has_swaps_with_phases_failures_park_fallbacks_and_config_changes() {
    // qwen declares park=unload without a verified spike, so evicting it falls back to stop (and says so)
    let text = base("").replace("# untouched key comment: keep me", "park = \"unload\"");
    let e = env(&text).await;
    assert_eq!(e.rig.chat("qwen", json!({})).await.status(), 200);
    assert_eq!(e.rig.chat("coder", json!({})).await.status(), 200, "evicts qwen");
    let ev = e.get("/admin/api/events").await;
    assert_eq!(ev["maintenance"], false);
    let list = ev["events"].as_array().unwrap();
    let swaps: Vec<&Value> = list.iter().filter(|x| x["kind"] == "swap").collect();
    let cs = swaps.iter().find(|s| s["model"] == "coder").expect("swap to coder");
    assert_eq!(cs["ok"], true);
    assert_eq!(cs["from"], "qwen");
    for ph in ["drain", "park", "start"] {
        assert!(cs["phases_ms"][ph].is_u64(), "phase {ph} in {cs}");
    }
    assert!(cs["total_ms"].is_u64());
    assert!(list.iter().any(|x| x["kind"] == "park_fallback" && x["model"] == "qwen"), "{list:?}");
    // newest first and bounded by `limit`
    assert!(list.windows(2).all(|w| w[0]["seq"].as_u64() > w[1]["seq"].as_u64()));
    assert_eq!(e.get("/admin/api/events?limit=1").await["events"].as_array().unwrap().len(), 1);
    assert!(e.get("/admin/api/events?kind=swap").await["events"].as_array().unwrap().iter().all(|x| x["kind"] == "swap"));

    // start failure -> backend_failed + swap_failed
    e.rig.drivers["qwen"].set_fail_start(true);
    assert_ne!(e.rig.chat("qwen", json!({})).await.status(), 200);
    e.rig.drivers["qwen"].set_fail_start(false);
    // crash -> crash event
    assert_eq!(e.rig.chat("embedder", json!({})).await.status(), 200);
    e.rig.drivers["embedder"].crash();
    // config apply -> event
    e.put("/admin/api/config/aliases/pick", json!({"strategy": "pinned", "targets": ["coder"]})).await;
    let mut kinds = vec![];
    for _ in 0..250 {
        let ev = e.get("/admin/api/events").await;
        kinds = ev["events"].as_array().unwrap().iter().map(|x| x["kind"].as_str().unwrap().to_string()).collect();
        if ["backend_failed", "swap_failed", "crash", "config_edit"].iter().all(|k| kinds.iter().any(|x| x == k)) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    for k in ["backend_failed", "swap_failed", "crash", "config_edit"] {
        assert!(kinds.iter().any(|x| x == k), "{k} missing in {kinds:?}");
    }
    // content-free: no prompt text ("hi") or any request body ever lands in an event
    assert!(!e.get("/admin/api/events").await.to_string().contains("\"hi\""));
}

#[tokio::test]
async fn ring_is_bounded() {
    let hub = vram_router::events::Hub::new();
    for i in 0..(vram_router::events::RING_CAP + 50) {
        hub.note("config_apply", None, true, &format!("n{i}"));
    }
    let l = hub.list(usize::MAX, None);
    assert_eq!(l.len(), vram_router::events::RING_CAP);
    assert_eq!(l[0].detail.as_deref(), Some(format!("n{}", vram_router::events::RING_CAP + 49).as_str()));
}

#[tokio::test]
async fn maintenance_mode_refuses_new_background_requests_and_can_report_drain() {
    let e = env(&base("")).await;
    assert_eq!(e.chat_with("pick", None, Some("background")).await.status(), 200);
    let (st, v) = e.post("/admin/api/maintenance", json!({"on": true})).await;
    assert_eq!(st, 200);
    assert_eq!(v["on"], true);
    assert_eq!(e.get("/admin/api/maintenance").await["on"], true);
    let r = e.chat_with("pick", None, Some("background")).await;
    assert_eq!(r.status(), 503);
    assert_eq!(r.headers()["retry-after"], "30");
    let body: Value = r.json().await.unwrap();
    assert_eq!(body["error"]["type"], "maintenance");
    // interactive traffic and probes are unaffected
    assert_eq!(e.chat_with("pick", None, None).await.status(), 200);
    assert_eq!(e.rig.http.get(format!("{}/health", e.rig.url)).send().await.unwrap().status(), 200);
    assert!(e.get("/admin/api/events?kind=maintenance").await["events"][0]["detail"] == "on");

    // drain: reports in-flight work, never cancels it
    let mut s = e.rig.chat("pick", json!({"stream": true})).await;
    let _ = s.chunk().await.unwrap();
    let (_, v) = e.post("/admin/api/maintenance", json!({"on": true, "drain": true, "drain_timeout_s": 0})).await;
    assert_eq!(v["drained"], false);
    assert!(v["in_flight"].as_u64().unwrap() >= 1);
    let drain = {
        let (http, url) = (e.rig.http.clone(), e.url("/admin/api/maintenance"));
        tokio::spawn(async move {
            http.post(url)
                .json(&json!({"on": true, "drain": true, "drain_timeout_s": 20}))
                .send()
                .await
                .unwrap()
                .json::<Value>()
                .await
                .unwrap()
        })
    };
    // the stream is still served in full while the drain waits
    let rest = s.text().await.unwrap();
    assert!(rest.contains("[DONE]"));
    let v = drain.await.unwrap();
    assert_eq!(v["drained"], true);
    assert_eq!(v["in_flight"], 0);
    // off again
    assert_eq!(e.post("/admin/api/maintenance", json!({"on": false})).await.0, 200);
    assert_eq!(e.chat_with("pick", None, Some("background")).await.status(), 200);
    assert_eq!(e.post("/admin/api/maintenance", json!({"on": false, "drain": true})).await.0, 400);
}

#[tokio::test]
async fn every_new_route_requires_the_admin_token() {
    let e = env_tok(&base(""), Some("s3cret")).await;
    let routes: Vec<(reqwest::Method, &str)> = vec![
        (reqwest::Method::PUT, "/admin/api/config/aliases/pick"),
        (reqwest::Method::DELETE, "/admin/api/config/aliases/pick"),
        (reqwest::Method::PUT, "/admin/api/config/models/qwen"),
        (reqwest::Method::DELETE, "/admin/api/config/models/coder"),
        (reqwest::Method::GET, "/admin/api/keys"),
        (reqwest::Method::POST, "/admin/api/keys"),
        (reqwest::Method::PUT, "/admin/api/keys/x"),
        (reqwest::Method::DELETE, "/admin/api/keys/x"),
        (reqwest::Method::GET, "/admin/api/events"),
        (reqwest::Method::GET, "/admin/api/audit"),
        (reqwest::Method::GET, "/admin/api/maintenance"),
        (reqwest::Method::POST, "/admin/api/maintenance"),
        (reqwest::Method::GET, "/admin/api/traffic"),
    ];
    let before = e.file();
    for (m, p) in routes {
        let r = e.rig.http.request(m.clone(), e.url(p)).json(&json!({})).send().await.unwrap();
        assert_eq!(r.status(), 401, "{m} {p}");
    }
    assert_eq!(e.file(), before);
    assert!(e.audit().is_empty());
    let ok = e.rig.http.get(e.url("/admin/api/keys")).bearer_auth("s3cret").send().await.unwrap();
    assert_eq!(ok.status(), 200);
}

#[tokio::test]
async fn edits_need_a_config_file() {
    // no `set_source`: nothing to edit
    let rig = rig().await;
    let base = serve_admin(&rig, None).await;
    let r = rig
        .http
        .put(format!("{base}/admin/api/config/aliases/x"))
        .json(&json!({"strategy": "pinned", "targets": ["qwen"]}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 409);
}

#[tokio::test]
async fn ui_has_the_new_tabs_and_stays_self_contained() {
    let e = env(&base("")).await;
    let r = e.rig.http.get(e.url("/ui")).send().await.unwrap();
    assert_eq!(r.status(), 200);
    let csp = r.headers()["content-security-policy"].to_str().unwrap().to_string();
    assert!(csp.contains("default-src 'none'") && csp.contains("connect-src 'self'"));
    let html = r.text().await.unwrap();
    for m in [
        "Overview",
        "Models",
        "Test route",
        "Config",
        "Keys",
        "Traffic",
        "Maintenance",
        "Aliases",
        "Events",
        "/admin/api/config",
        "/admin/api/config/validate",
        "/admin/api/config/apply",
        "/admin/api/config/history",
        "/admin/api/config/rollback/",
        "/admin/api/config/aliases/",
        "/admin/api/config/models/",
        "/admin/api/keys",
        "/admin/api/traffic",
        "/admin/api/events",
        "/admin/api/audit",
        "/admin/api/maintenance",
        "restart_required",
        "config_stale",
        "removed",
        "prefers-color-scheme",
        "max-width:560px",
        "b-Checkpointed",
        "b-Sleeping",
        "b-Unloaded",
        "b-Failed",
        "dry_run",
        "exactly once",
        "x-admin-actor",
        "monospace",
        // hash routes, sidebar groups, status bar, design system markers
        "#/overview",
        "#/aliases",
        "#/models",
        "#/traffic",
        "#/events",
        "#/config",
        "#/keys",
        "#/api-models",
        "#/maintenance",
        "#/test",
        "Routing",
        "Activity",
        "statusbar",
        "role=\"status\"",
        "aria-selected",
        "aria-live",
        "prefers-reduced-motion",
        "--st-hot",
        "--st-fail",
        "tabular-nums",
        "hashchange",
    ] {
        assert!(html.contains(m), "missing {m}");
    }
    assert!(!html.contains("http://") && !html.contains("https://"), "no external URLs");
    for bad in [
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "document.write",
        "eval(",
        "new Function",
        "<script src",
        "<link ",
        "@import",
        "url(",
    ] {
        assert!(!html.contains(bad), "forbidden construct {bad}");
    }
    // the document is one self-contained page: exactly one script block, no inline event-handler attributes
    assert_eq!(html.matches("<script").count(), 1);
    for attr in [" onclick=\"", " onload=\"", " onerror=\""] {
        assert!(!html.contains(attr), "inline handler {attr}");
    }
}

#[tokio::test]
async fn structured_edit_refuses_when_the_file_differs_from_the_active_text() {
    let e = env(&base("")).await;
    // a hand edit that was never reloaded
    let hand = e.file().replace("drain_timeout_s = 5", "drain_timeout_s = 7");
    std::fs::write(&e.path, &hand).unwrap();
    let (st, v) = e.put("/admin/api/config/aliases/fast", json!({"strategy": "active", "mode": "hot", "fallbacks": ["qwen"]})).await;
    assert_eq!(st, 409, "{v}");
    assert_eq!(e.file(), hand, "the hand edit must be left alone");
    let (st, _) =
        e.put("/admin/api/config/aliases/fast?dry_run=1", json!({"strategy": "active", "mode": "hot", "fallbacks": ["qwen"]})).await;
    assert_eq!(st, 409);
    // after a reload the same edit goes through and keeps the hand edit
    assert_eq!(e.rig.http.post(e.url("/admin/api/config/reload")).send().await.unwrap().status(), 200);
    let (st, v) = e.put("/admin/api/config/aliases/fast", json!({"strategy": "active", "mode": "hot", "fallbacks": ["qwen"]})).await;
    assert_eq!(st, 200, "{v}");
    assert!(e.file().contains("drain_timeout_s = 7"));
}

#[tokio::test]
async fn admin_refuses_cross_origin_mutations_foreign_hosts_and_untyped_config_bodies() {
    let e = env_tok(&base(""), None).await;
    let host = e.admin.trim_start_matches("http://").to_string();
    let post = |p: &str| e.rig.http.post(e.url(p));
    // same-origin and header-less (curl, ctl) are fine
    assert_eq!(
        post("/admin/api/maintenance")
            .header("origin", format!("http://{host}"))
            .json(&json!({"on": false}))
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    assert_eq!(post("/admin/api/maintenance").json(&json!({"on": false})).send().await.unwrap().status(), 200);
    // another origin, even on a no-body POST (a simple cross-site request)
    for o in ["http://evil.example", "null", "http://127.0.0.1:1"] {
        let r = post("/admin/api/models/qwen/stop").header("origin", o).send().await.unwrap();
        assert_eq!(r.status(), 403, "{o}");
    }
    assert_eq!(e.rig.count("stop:qwen"), 0);
    // DNS rebinding: a domain name in Host with no admin token
    let r = e.rig.http.get(e.url("/admin/api/status")).header("host", "rebind.example").send().await.unwrap();
    assert_eq!(r.status(), 403);
    // config bodies must declare application/json or application/toml
    for ct in ["text/plain", "application/x-www-form-urlencoded", ""] {
        let mut rb = post("/admin/api/config/apply").body(e.file());
        if !ct.is_empty() {
            rb = rb.header("content-type", ct);
        }
        assert_eq!(rb.send().await.unwrap().status(), 415, "{ct:?}");
    }
    for ct in ["application/toml", "application/json; charset=utf-8"] {
        let r = post("/admin/api/config/validate").header("content-type", ct).body(e.file()).send().await.unwrap();
        assert_eq!(r.status(), 200, "{ct}");
    }
    // the allowlist admits a named origin and host
    let cfg = base("admin_allowed_origins = [\"http://ui.internal:8084\"]");
    let e2 = env_tok(&cfg, None).await;
    let r = e2
        .rig
        .http
        .post(e2.url("/admin/api/maintenance"))
        .header("origin", "http://ui.internal:8084")
        .json(&json!({"on": false}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    let r = e2.rig.http.get(e2.url("/admin/api/status")).header("host", "ui.internal:8084").send().await.unwrap();
    assert_eq!(r.status(), 200);
    // with a token the Host rule is off (the token is the secret), the Origin rule stays
    let e3 = env_tok(&base(""), Some("tok")).await;
    let r = e3.rig.http.get(e3.url("/admin/api/status")).header("host", "rebind.example").bearer_auth("tok").send().await.unwrap();
    assert_eq!(r.status(), 200);
    let r = e3
        .rig
        .http
        .post(e3.url("/admin/api/maintenance"))
        .header("origin", "http://evil.example")
        .bearer_auth("tok")
        .json(&json!({"on": false}))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 403);
}
