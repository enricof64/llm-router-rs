//! Atomic validated config hot-reload (ARCHITECTURE §18): snapshots, stale backends, removed/new models, backups, rollback.
mod common;
use common::*;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use vram_router::drivers::RuntimeDriver;
use vram_router::drivers::mock::MockDriver;

#[derive(Clone)]
struct Opts {
    listen: &'static str,
    keep: usize,
    hk_ms: u64,
    qwen_args: &'static str,
    pick: &'static str,
    coder: bool,
    extra_models: &'static str,
    extra_aliases: &'static str,
    server_extra: &'static str,
}
impl Default for Opts {
    fn default() -> Self {
        Opts {
            listen: "x",
            keep: 20,
            hk_ms: 1000,
            qwen_args: "[]",
            pick: "qwen",
            coder: true,
            extra_models: "",
            extra_aliases: "",
            server_extra: "",
        }
    }
}

fn text(o: &Opts) -> String {
    let coder = if o.coder {
        "[models.coder]\ntier=\"gpu_exclusive\"\ndriver=\"process\"\ncommand=\"x\"\nport=4\nupstream_model=\"coder-up\"\n"
    } else {
        ""
    };
    format!(
        r#"[server]
listen="{listen}"
admin_listen="y"
max_retryable_body_bytes = 1048576
config_backups_keep = {keep}
{server_extra}
[hardware]
backend="mock"
safety_margin_mib = 100
[[hardware.gpus]]
id="gpu0"
uuid="GPU-0"
[scheduler]
drain_timeout_s = 5
background_max_wait_s = 1
vram_wait_s = 1
restart_backoff_ms = 30
housekeeping_ms = {hk}

[models.embedder]
tier="gpu_resident"
driver="process"
command="x"
port=1
upstream_model="bge"
reserved_vram_mib = {{ gpu0 = 1000 }}
autostart = true
[models.qwen]
tier="gpu_exclusive"
driver="process"
command="x"
args = {args}
port=3
upstream_model="qwen-up"
{coder}
{extra_models}
[aliases.pick]
strategy="pinned"
target="{pick}"
{extra_aliases}
"#,
        listen = o.listen,
        keep = o.keep,
        hk = o.hk_ms,
        args = o.qwen_args,
        pick = o.pick,
        extra_models = o.extra_models,
        extra_aliases = o.extra_aliases,
        server_extra = o.server_extra,
    )
}

struct Env {
    rig: Rig,
    admin: String,
    path: PathBuf,
    /// Names the driver factory was asked to build (new models and changed launch configs).
    built: Arc<Mutex<Vec<String>>>,
}

static N: AtomicUsize = AtomicUsize::new(0);

async fn env_with(o: &Opts, chunks: usize, delay_ms: u64, extra_bases: &[&str]) -> Env {
    let t = text(o);
    let rig = rig_full(&t, chunks, delay_ms).await;
    let dir = std::env::temp_dir().join(format!("vr-reload-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("config.toml");
    std::fs::write(&path, &t).unwrap();
    rig.sched.cfg.set_source(path.clone(), t);
    // mock upstreams for models a reload may add
    let mut bases: HashMap<String, String> = HashMap::new();
    for n in extra_bases {
        let m = Mock {
            name: n.to_string(),
            hits: Default::default(),
            sse_chunks: chunks,
            chunk_delay: Duration::from_millis(delay_ms),
            fail_500: Default::default(),
            stall_after: Arc::new(AtomicUsize::new(usize::MAX)),
            abort_after: Arc::new(AtomicUsize::new(usize::MAX)),
        };
        bases.insert(n.to_string(), upstream(m).await);
    }
    for (n, d) in &rig.drivers {
        bases.entry(n.clone()).or_insert_with(|| d.base_url.clone());
    }
    let built: Arc<Mutex<Vec<String>>> = Default::default();
    let (b2, log) = (built.clone(), rig.log.clone());
    rig.sched.set_driver_factory(Arc::new(move |_c, n, _m| {
        b2.lock().unwrap().push(n.to_string());
        let d = MockDriver::new(n, bases.get(n).expect("base for model"), log.clone());
        d.set_caps(true, true, true);
        Arc::new(d) as Arc<dyn RuntimeDriver>
    }));
    let admin = serve_admin(&rig, None).await;
    Env { rig, admin, path, built }
}

async fn env(o: &Opts) -> Env {
    env_with(o, 6, 50, &[]).await
}

impl Env {
    async fn apply(&self, t: &str) -> reqwest::Response {
        self.rig
            .http
            .post(format!("{}/admin/api/config/apply", self.admin))
            .header("content-type", "application/toml")
            .body(t.to_string())
            .send()
            .await
            .unwrap()
    }
    async fn apply_ok(&self, t: &str) -> Value {
        let r = self.apply(t).await;
        let st = r.status();
        let v: Value = r.json().await.unwrap();
        assert!(st.is_success(), "apply failed: {v}");
        v
    }
    async fn get_json(&self, p: &str) -> Value {
        self.rig.http.get(format!("{}{p}", self.admin)).send().await.unwrap().json().await.unwrap()
    }
    async fn post(&self, p: &str, body: &str) -> reqwest::Response {
        self.rig
            .http
            .post(format!("{}{p}", self.admin))
            .header("content-type", "application/toml")
            .body(body.to_string())
            .send()
            .await
            .unwrap()
    }
    async fn config_text(&self) -> String {
        self.rig.http.get(format!("{}/admin/api/config", self.admin)).send().await.unwrap().text().await.unwrap()
    }
    async fn backend(&self, name: &str) -> Value {
        let s = self.get_json("/admin/status").await;
        s["backends"].as_array().unwrap().iter().find(|b| b["name"] == name).cloned().unwrap_or(Value::Null)
    }
    async fn resolved(&self, model: &str) -> String {
        let r = self.rig.chat(model, json!({})).await;
        assert!(r.status().is_success(), "{model}: {}", r.status());
        r.headers()["x-resolved-model"].to_str().unwrap().to_string()
    }
}

/// Read chunks until the first real data frame (the stream may open with a keep-alive comment).
async fn first_data(r: &mut reqwest::Response) -> String {
    loop {
        let c = String::from_utf8_lossy(&r.chunk().await.unwrap().expect("stream ended before any data")).to_string();
        if c.contains("data:") {
            return c;
        }
    }
}

async fn wait_until(what: &str, mut f: impl FnMut() -> bool) {
    for _ in 0..250 {
        if f() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("timed out waiting for {what}");
}

#[tokio::test]
async fn alias_change_applies_to_next_request_while_inflight_stream_keeps_snapshot() {
    let e = env_with(&Opts::default(), 20, 50, &[]).await;
    let mut old = e.rig.chat("pick", json!({"stream": true})).await;
    assert_eq!(old.headers()["x-resolved-model"], "qwen");
    assert!(first_data(&mut old).await.contains("qwen"));

    let rep = e.apply_ok(&text(&Opts { pick: "embedder", ..Opts::default() })).await;
    assert_eq!(rep["diff"]["aliases_changed"], json!(["pick"]));

    // the next request sees the new alias target
    assert_eq!(e.resolved("pick").await, "embedder");
    // the stream admitted before the reload keeps going on its original backend
    let rest = old.text().await.unwrap();
    assert!(rest.contains("\"backend\":\"qwen\"") && rest.contains("[DONE]"), "{rest}");
    assert!(!rest.contains("embedder"));
}

#[tokio::test]
async fn invalid_config_is_rejected_and_the_old_one_kept() {
    let e = env(&Opts::default()).await;
    let before = e.config_text().await;
    // syntax error
    let r = e.apply("this is = = not toml").await;
    assert_eq!(r.status(), 422);
    // parses but fails Config::validate()
    let bad = text(&Opts { pick: "nope", ..Opts::default() });
    let r = e.apply(&bad).await;
    assert_eq!(r.status(), 422);
    let v: Value = r.json().await.unwrap();
    assert!(v["errors"][0].as_str().unwrap().contains("unknown target nope"), "{v}");
    assert_eq!(std::fs::read_to_string(&e.path).unwrap(), before, "file untouched");
    assert_eq!(e.config_text().await, before);
    assert_eq!(e.resolved("pick").await, "qwen");
    assert!(e.rig.sched.config_history().unwrap().is_empty(), "no backup for a rejected apply");

    // validate: no side effects, errors + diff
    let v: Value = e.post("/admin/api/config/validate", &bad).await.json().await.unwrap();
    assert_eq!(v["ok"], false);
    assert!(v["errors"][0].as_str().unwrap().contains("unknown target nope"));
    let good = text(&Opts { pick: "embedder", ..Opts::default() });
    let v: Value = e.post("/admin/api/config/validate", &good).await.json().await.unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["diff"]["aliases_changed"], json!(["pick"]));
    assert_eq!(e.resolved("pick").await, "qwen", "validate changed nothing");

    // a file that went bad on disk: reload (the SIGHUP path) fails, the router keeps serving the old config
    std::fs::write(&e.path, "[server]\nlisten = 3").unwrap();
    assert!(e.rig.sched.reload_from_file().await.is_err());
    let r = e.post("/admin/api/config/reload", "").await;
    assert_eq!(r.status(), 422);
    assert_eq!(e.resolved("pick").await, "qwen");
}

#[tokio::test]
async fn args_change_marks_config_stale_without_restarting_and_applies_at_next_start() {
    let e = env(&Opts::default()).await;
    assert_eq!(e.resolved("qwen").await, "qwen");
    let (starts, stops) = (e.rig.count("start:qwen"), e.rig.count("stop:qwen"));
    assert_eq!(e.backend("qwen").await["config_stale"], false);

    let rep = e.apply_ok(&text(&Opts { qwen_args: r#"["--new-flag"]"#, ..Opts::default() })).await;
    assert_eq!(rep["config_stale"], json!(["qwen"]));
    assert_eq!(rep["diff"]["models_changed"][0]["launch"], true);
    let b = e.backend("qwen").await;
    assert_eq!((b["state"].as_str(), b["config_stale"].as_bool()), (Some("Hot"), Some(true)));
    assert_eq!(e.get_json("/admin/api/status").await["models"]["qwen"]["config_stale"], true);
    assert_eq!((e.rig.count("start:qwen"), e.rig.count("stop:qwen")), (starts, stops), "never touched");
    assert!(!e.built.lock().unwrap().contains(&"qwen".to_string()), "no driver rebuilt while running");

    // the next start picks it up: a fresh driver is built from the new config, and nothing is stale any more
    e.rig.sched.stop_model("qwen").await.unwrap();
    assert_eq!(e.backend("qwen").await["config_stale"], false, "a stopped backend is not stale");
    assert!(e.built.lock().unwrap().is_empty(), "driver is built lazily, at the start");
    assert_eq!(e.resolved("qwen").await, "qwen");
    assert_eq!(*e.built.lock().unwrap(), vec!["qwen".to_string()], "new launch config reached the driver factory");
    assert_eq!(e.rig.count("start:qwen"), starts + 1);
    assert_eq!(e.backend("qwen").await["config_stale"], false);
}

#[tokio::test]
async fn stale_is_not_set_for_policy_only_changes_and_idle_backends_take_launch_changes_at_once() {
    let e = env(&Opts::default()).await;
    // qwen is stopped: a launch change applies immediately (nothing runs with the old one)
    let rep = e.apply_ok(&text(&Opts { qwen_args: r#"["--x"]"#, ..Opts::default() })).await;
    assert_eq!(rep["config_stale"], json!([]));
    assert_eq!(*e.built.lock().unwrap(), vec!["qwen".to_string()]);
    // a running backend with a policy-only change (ttl) is not stale
    assert_eq!(e.resolved("qwen").await, "qwen");
    let t = text(&Opts { qwen_args: r#"["--x"]"#, ..Opts::default() }).replace("port=3", "port=3\nttl_idle_s = 77");
    let rep = e.apply_ok(&t).await;
    assert_eq!(rep["config_stale"], json!([]));
    assert_eq!(rep["diff"]["models_changed"][0]["launch"], false);
    assert_eq!(e.rig.sched.backend("qwen").unwrap().cfg().ttl_idle_s, 77, "policy applies immediately");
}

#[tokio::test]
async fn removed_idle_model_is_stopped() {
    let e = env(&Opts::default()).await;
    assert_eq!(e.resolved("coder").await, "coder");
    // qwen/coder are exclusive: the pool holds coder only
    let rep = e.apply_ok(&text(&Opts { coder: false, ..Opts::default() })).await;
    assert_eq!(rep["models_removed"], json!(["coder"]));
    wait_until("coder stopped", || e.rig.count("stop:coder") == 1).await;
    wait_until("coder state", || e.rig.sched.backend("coder").unwrap().state() == vram_router::scheduler::BackendState::Stopped).await;
    let b = e.backend("coder").await;
    assert_eq!(b["removed"], true);
    // unknown to the new snapshot
    let r = e.rig.chat("coder", json!({})).await;
    assert_eq!(r.status(), 404);
    // re-adding clears the flag and the model works again
    e.apply_ok(&text(&Opts::default())).await;
    assert_eq!(e.backend("coder").await["removed"], false);
    assert_eq!(e.resolved("coder").await, "coder");
}

#[tokio::test]
async fn removed_busy_model_is_stopped_only_after_its_stream_drained() {
    let e = env_with(&Opts::default(), 20, 50, &[]).await;
    let mut s = e.rig.chat("coder", json!({"stream": true})).await;
    first_data(&mut s).await;
    e.apply_ok(&text(&Opts { coder: false, ..Opts::default() })).await;
    assert_eq!(e.backend("coder").await["removed"], true);
    assert_eq!(e.rig.count("stop:coder"), 0, "still busy: not stopped");
    // the stream finishes normally
    let rest = s.text().await.unwrap();
    assert!(rest.contains("[DONE]"), "{rest}");
    wait_until("stop after drain", || e.rig.count("stop:coder") == 1).await;
    assert_eq!(e.rig.count("start:coder"), 1, "never restarted");
}

#[tokio::test]
async fn new_model_appears_and_autostarts_when_the_pool_allows() {
    let o = Opts::default();
    let e = env_with(&o, 6, 50, &["extra", "late"]).await;
    let extra = r#"
[models.extra]
tier="always_on_cpu"
driver="process"
command="x"
port=21
upstream_model="extra-up"
autostart = true
[models.late]
tier="gpu_exclusive"
driver="process"
command="x"
port=22
upstream_model="late-up"
"#;
    let rep =
        e.apply_ok(&text(&Opts { extra_models: extra, extra_aliases: "[aliases.ex]\nstrategy=\"pinned\"\ntarget=\"extra\"\n", ..o })).await;
    assert_eq!(rep["models_added"], json!(["extra", "late"]));
    wait_until("extra autostarted", || e.rig.count("ready:extra") == 1).await;
    assert_eq!(e.rig.count("start:late"), 0, "no autostart flag: starts on demand");
    let ids: Value = e.rig.http.get(format!("{}/v1/models", e.rig.url)).send().await.unwrap().json().await.unwrap();
    let ids: Vec<&str> = ids["data"].as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap()).collect();
    assert!(ids.contains(&"extra") && ids.contains(&"late") && ids.contains(&"ex"), "{ids:?}");
    assert_eq!(e.resolved("ex").await, "extra");
    assert_eq!(e.resolved("late").await, "late");
}

#[tokio::test]
async fn backup_history_and_rollback_restore_the_previous_config() {
    let e = env(&Opts::default()).await;
    let v0 = text(&Opts::default());
    let v1 = text(&Opts { pick: "embedder", ..Opts::default() });
    let v2 = text(&Opts { pick: "coder", ..Opts::default() });
    let r1 = e.apply_ok(&v1).await;
    let r2 = e.apply_ok(&v2).await;
    let (b1, b2) = (r1["backup"].as_str().unwrap().to_string(), r2["backup"].as_str().unwrap().to_string());
    assert_ne!(b1, b2, "backups made in the same second must not collide");
    assert!(b1.starts_with("config.toml.bak-"));
    assert_eq!(std::fs::read_to_string(e.path.with_file_name(&b1)).unwrap(), v0);
    assert_eq!(std::fs::read_to_string(e.path.with_file_name(&b2)).unwrap(), v1);
    let h = e.get_json("/admin/api/config/history").await;
    let names: Vec<&str> = h["backups"].as_array().unwrap().iter().map(|b| b["name"].as_str().unwrap()).collect();
    assert_eq!(names, vec![b2.as_str(), b1.as_str()], "newest first");
    assert_eq!(e.resolved("pick").await, "coder");

    let r = e.post(&format!("/admin/api/config/rollback/{b1}"), "").await;
    assert!(r.status().is_success());
    assert_eq!(std::fs::read_to_string(&e.path).unwrap(), v0);
    assert_eq!(e.config_text().await, v0);
    assert_eq!(e.resolved("pick").await, "qwen");
    // rollback itself backed up the config it replaced
    assert_eq!(e.get_json("/admin/api/config/history").await["backups"].as_array().unwrap().len(), 3);

    // only exact backup names of this file are accepted
    for bad in [
        "nope",
        "config.toml.bak-abc",
        "..%2Fconfig.toml.bak-1",
        "other.toml.bak-1",
        "config.toml.bak-1%2F..%2Fx",
        "config.toml.bak-99999999",
    ] {
        let r = e.post(&format!("/admin/api/config/rollback/{bad}"), "").await;
        assert_eq!(r.status(), 404, "{bad}");
    }
}

#[tokio::test]
async fn only_the_newest_n_backups_are_kept() {
    let e = env(&Opts { keep: 2, ..Opts::default() }).await;
    for i in 0..5 {
        let pick = if i % 2 == 0 { "embedder" } else { "qwen" };
        e.apply_ok(&text(&Opts { keep: 2, pick, hk_ms: 1000 + i, ..Opts::default() })).await;
    }
    let h = e.get_json("/admin/api/config/history").await;
    assert_eq!(h["backups"].as_array().unwrap().len(), 2);
}

#[tokio::test]
async fn reload_from_file_is_the_sighup_path() {
    let e = env(&Opts::default()).await;
    assert_eq!(e.resolved("pick").await, "qwen");
    std::fs::write(&e.path, text(&Opts { pick: "embedder", ..Opts::default() })).unwrap();
    // same function main's SIGHUP handler and POST /admin/api/config/reload call
    let rep = e.rig.sched.reload_from_file().await.unwrap();
    assert!(rep.applied);
    assert_eq!(rep.diff.aliases_changed, vec!["pick".to_string()]);
    assert_eq!(e.resolved("pick").await, "embedder");
    std::fs::write(&e.path, text(&Opts::default())).unwrap();
    let r = e.post("/admin/api/config/reload", "").await;
    assert!(r.status().is_success());
    assert_eq!(e.resolved("pick").await, "qwen");
}

#[tokio::test]
async fn listener_and_startup_only_changes_are_reported_as_restart_required() {
    let e = env(&Opts::default()).await;
    let rep = e.apply_ok(&text(&Opts { listen: "0.0.0.0:9", hk_ms: 5000, ..Opts::default() })).await;
    let r: Vec<&str> = rep["restart_required"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    assert_eq!(r, vec!["server.listen", "scheduler.housekeeping_ms"]);
    assert_eq!(e.get_json("/admin/status").await["config"]["restart_required"], rep["restart_required"]);
    // reverting to what the process started with clears it
    let rep = e.apply_ok(&text(&Opts::default())).await;
    assert_eq!(rep["restart_required"], json!([]));
    assert_eq!(e.get_json("/admin/status").await["config"]["restart_required"], json!([]));
}

#[tokio::test]
async fn apply_with_a_toml_body_round_trips() {
    let e = env(&Opts::default()).await;
    let v0 = text(&Opts::default());
    assert_eq!(e.config_text().await, v0);
    // applying the very same text is a no-op diff
    let rep = e.apply_ok(&v0).await;
    assert_eq!(rep["applied"], true);
    assert_eq!(
        rep["diff"],
        json!({
            "models_added": [], "models_removed": [], "models_changed": [], "aliases_added": [], "aliases_removed": [],
            "aliases_changed": [], "scheduler_changed": [], "server_changed": [], "hardware_changed": []
        })
    );
    // a changed text is stored byte for byte, on disk and in the API
    let v1 = format!("# edited through the API\n{}", text(&Opts { pick: "embedder", ..Opts::default() }));
    e.apply_ok(&v1).await;
    assert_eq!(e.config_text().await, v1);
    assert_eq!(std::fs::read_to_string(&e.path).unwrap(), v1);
    assert!(!std::fs::read_dir(e.path.parent().unwrap()).unwrap().any(|f| f.unwrap().file_name().to_string_lossy().contains(".tmp-")));
    assert_eq!(e.resolved("pick").await, "embedder");
}

#[tokio::test]
async fn a_model_removed_while_running_never_panics_the_resolver() {
    // `active` aliases pick from whatever is hot: a removed-but-still-running model must not be indexed in the new snapshot.
    let o = Opts { extra_aliases: "[aliases.hot]\nstrategy=\"active\"\nfallback=\"qwen\"\n", ..Opts::default() };
    let e = env_with(&o, 20, 50, &[]).await;
    let mut s = e.rig.chat("coder", json!({"stream": true})).await;
    first_data(&mut s).await;
    e.apply_ok(&text(&Opts { coder: false, extra_aliases: o.extra_aliases, ..Opts::default() })).await;
    // coder is still Hot but removed: `hot` falls back to its fallback instead of routing to (or panicking on) it
    assert_eq!(e.resolved("hot").await, "qwen");
    drop(s);
}

const PARKABLE: &str = r#"
[models.pk]
tier="gpu_exclusive"
driver="capy_flash"
command="x"
port=31
upstream_model="pk-up"
args=["--unload-endpoints"]
park="unload"
park_verified=true
"#;
const PARKABLE_V2: &str = r#"
[models.pk]
tier="gpu_exclusive"
driver="capy_flash"
command="x"
port=31
upstream_model="pk-up"
args=["--unload-endpoints", "--new-flag"]
park="unload"
park_verified=true
"#;

#[tokio::test]
async fn a_stale_parked_backend_cold_starts_with_the_new_config_instead_of_being_restored() {
    let e = env(&Opts { extra_models: PARKABLE, ..Opts::default() }).await;
    e.rig.drivers["pk"].set_caps(true, true, true);
    assert_eq!(e.resolved("pk").await, "pk");
    assert_eq!(e.resolved("qwen").await, "qwen"); // swap: pk is parked by `unload`, process stays alive
    assert_eq!(e.rig.sched.backend("pk").unwrap().state(), vram_router::scheduler::BackendState::Unloaded);
    assert_eq!(e.rig.count("unload:pk"), 1);

    let rep = e.apply_ok(&text(&Opts { extra_models: PARKABLE_V2, ..Opts::default() })).await;
    assert_eq!(rep["config_stale"], json!(["pk"]), "a parked process still runs the old config");
    assert_eq!(e.backend("pk").await["config_stale"], true);
    assert!(e.built.lock().unwrap().is_empty(), "nothing rebuilt yet");

    // next use: never `load` the old process, stop it and start fresh from the new config
    assert_eq!(e.resolved("pk").await, "pk");
    assert_eq!(e.rig.count("load:pk"), 0, "no restore with the old driver config");
    assert_eq!(e.rig.count("stop:pk"), 1);
    assert_eq!(e.rig.count("start:pk"), 2);
    assert_eq!(*e.built.lock().unwrap(), vec!["pk".to_string()]);
    assert_eq!(e.backend("pk").await["config_stale"], false);
}

#[tokio::test]
async fn container_driver_models_go_stale_when_the_helper_settings_change() {
    let cont = r#"
[models.cont]
tier="gpu_exclusive"
driver="container"
container="c1"
base_url="http://127.0.0.1:1/v1"
port=41
command="x"
upstream_model="cont-up"
"#;
    let o = Opts { extra_models: cont, server_extra: "helper_socket = \"/run/a.sock\"", ..Opts::default() };
    let e = env(&o).await;
    assert_eq!(e.resolved("cont").await, "cont");
    // only server.helper_socket changes: the model block is identical, yet its driver copied the old socket
    let rep = e.apply_ok(&text(&Opts { server_extra: "helper_socket = \"/run/b.sock\"", ..o.clone() })).await;
    assert_eq!(rep["diff"]["server_changed"], json!(["helper_socket"]));
    assert_eq!(rep["config_stale"], json!(["cont"]));
    assert_eq!(rep["diff"]["models_changed"], json!([]));
    e.rig.sched.stop_model("cont").await.unwrap();
    assert_eq!(e.resolved("cont").await, "cont");
    assert_eq!(*e.built.lock().unwrap(), vec!["cont".to_string()]);
}
