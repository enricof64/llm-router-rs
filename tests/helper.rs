mod fake_docker;
use fake_docker::*;
use std::time::Duration;
use vram_router::helper::client::request;

const T: Duration = Duration::from_secs(10);

async fn setup(extra: &str, token: Option<&str>) -> (Fake, std::path::PathBuf) {
    let f = Fake::new();
    let toml = f.helper_toml(&[("speech", "speech-engine")], extra);
    let s = spawn_helper(&f, &toml, token);
    (f, s)
}

#[tokio::test]
async fn status_mapping_and_health() {
    let (f, s) = setup("", None).await;
    for st in ["running", "exited", "restarting"] {
        f.set_state("speech-engine", &format!("{st}|"));
        let r = request(&s, "GET", "/v1/containers/speech", None, T).await.unwrap();
        assert_eq!(r.status, 200);
        assert_eq!(r.json()["status"], st);
        assert!(r.json()["health"].is_null());
    }
    f.set_state("speech-engine", "running|healthy");
    let r = request(&s, "GET", "/v1/containers/speech", None, T).await.unwrap();
    assert_eq!(r.json()["health"], "healthy");
    f.set_state("speech-engine", "weird|");
    let r = request(&s, "GET", "/v1/containers/speech", None, T).await.unwrap();
    assert_eq!(r.json()["status"], "unknown");
    // absent container -> 502, not a crash
    std::fs::remove_file(f.dir.join("state/speech-engine")).unwrap();
    let r = request(&s, "GET", "/v1/containers/speech", None, T).await.unwrap();
    assert_eq!(r.status, 502);
}

#[tokio::test]
async fn start_stop_use_fixed_argv_and_are_idempotent() {
    let (f, s) = setup("", None).await;
    f.set_state("speech-engine", "exited|");
    let r = request(&s, "POST", "/v1/containers/speech/start", None, T).await.unwrap();
    assert_eq!((r.status, r.json()["status"].as_str().unwrap().to_string()), (200, "running".into()));
    let r = request(&s, "POST", "/v1/containers/speech/start", None, T).await.unwrap();
    assert_eq!(r.status, 200, "start on a running container is ok");
    let r = request(&s, "POST", "/v1/containers/speech/stop", None, T).await.unwrap();
    assert_eq!(r.json()["status"], "exited");
    let r = request(&s, "POST", "/v1/containers/speech/stop", None, T).await.unwrap();
    assert_eq!(r.status, 200, "stop on a stopped container is ok");
    let argv = f.argv();
    assert!(argv.contains(&"start speech-engine".to_string()));
    assert!(argv.contains(&"stop -t 30 speech-engine".to_string()));
    assert!(argv.iter().any(|a| a.starts_with("inspect --format ") && a.ends_with(" speech-engine")));
}

#[tokio::test]
async fn allow_list_and_injection_attempts_never_reach_docker() {
    let (f, s) = setup("", None).await;
    for p in [
        "/v1/containers/nope",
        "/v1/containers/speech;id",
        "/v1/containers/speech%3Bid/start",
        "/v1/containers/..%2F..%2Fetc/start",
        "/v1/containers/%2e%2e/stop",
        "/v1/containers/speech%20x/start",
        "/v1/containers/speech-engine", // container name is not the alias
        "/v1/containers/-rf/start",
        "/v1/images",
        "/v1/containers/speech/remove",
    ] {
        for m in ["GET", "POST"] {
            let r = request(&s, m, p, None, T).await.unwrap();
            assert!(r.status == 404 || r.status == 405, "{m} {p} -> {}", r.status);
        }
    }
    assert!(f.argv().is_empty(), "docker must not be invoked: {:?}", f.argv());
}

#[tokio::test]
async fn verbs_are_restricted_per_container() {
    let f = Fake::new();
    let toml = format!("docker_bin = \"{}\"\n[containers.ro]\nname = \"c1\"\nverbs = [\"status\"]\n", f.bin.display());
    let s = spawn_helper(&f, &toml, None);
    f.set_state("c1", "running|");
    assert_eq!(request(&s, "GET", "/v1/containers/ro", None, T).await.unwrap().status, 200);
    assert_eq!(request(&s, "POST", "/v1/containers/ro/start", None, T).await.unwrap().status, 404);
    assert_eq!(request(&s, "POST", "/v1/containers/ro/stop", None, T).await.unwrap().status, 404);
    assert!(f.argv().iter().all(|a| a.starts_with("inspect")));
}

#[tokio::test]
async fn stop_timeout_is_capped_and_validated() {
    let (f, s) = setup("max_stop_timeout_s = 20\ndefault_stop_timeout_s = 5", None).await;
    f.set_state("speech-engine", "running|");
    request(&s, "POST", "/v1/containers/speech/stop?timeout=9999", None, T).await.unwrap();
    request(&s, "POST", "/v1/containers/speech/stop?timeout=3", None, T).await.unwrap();
    request(&s, "POST", "/v1/containers/speech/stop", None, T).await.unwrap();
    let r = request(&s, "POST", "/v1/containers/speech/stop?timeout=1;rm", None, T).await.unwrap();
    assert_eq!(r.status, 400);
    let stops: Vec<String> = f.argv().into_iter().filter(|a| a.starts_with("stop")).collect();
    assert_eq!(stops, ["stop -t 20 speech-engine", "stop -t 3 speech-engine", "stop -t 5 speech-engine"]);
}

#[tokio::test]
async fn token_is_enforced_when_configured() {
    let (f, s) = setup("", Some("s3cret")).await;
    f.set_state("speech-engine", "running|");
    assert_eq!(request(&s, "GET", "/v1/containers/speech", None, T).await.unwrap().status, 401);
    assert_eq!(request(&s, "GET", "/v1/containers/speech", Some("wrong!"), T).await.unwrap().status, 401);
    assert_eq!(request(&s, "POST", "/v1/containers/speech/stop", None, T).await.unwrap().status, 401);
    assert!(f.argv().is_empty());
    assert_eq!(request(&s, "GET", "/v1/containers/speech", Some("s3cret"), T).await.unwrap().status, 200);
}

#[tokio::test]
async fn socket_mode_is_0660() {
    use std::os::unix::fs::PermissionsExt;
    let (_f, s) = setup("", None).await;
    let mode = std::fs::metadata(&s).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o660);
}

#[test]
fn config_rejects_unsafe_names() {
    use vram_router::helper::HelperConfig;
    for bad in ["-rf", "a b", "a;b", "../x", "", "a$(id)"] {
        let t = format!("[containers.x]\nname = {bad:?}\n");
        assert!(HelperConfig::parse(&t).is_err(), "{bad:?} accepted");
    }
    assert!(HelperConfig::parse("[containers.\"a;b\"]\nname = \"ok\"\n").is_err());
    assert!(HelperConfig::parse("[containers.speech]\nname = \"speech_1.v2-x\"\n").is_ok());
    assert!(HelperConfig::parse("default_stop_timeout_s = 90\n").is_err());
}

#[tokio::test]
async fn socket_is_never_wider_than_0660_while_binding() {
    use std::os::unix::fs::PermissionsExt;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    let f = Fake::new();
    let sock = f.socket();
    let stop = std::sync::Arc::new(AtomicBool::new(false));
    let widest = std::sync::Arc::new(AtomicU32::new(0));
    let (s2, w2, p2) = (stop.clone(), widest.clone(), f.dir.clone());
    // Watch the whole directory tree (final path and the private staging dir) while binding repeatedly.
    let watcher = std::thread::spawn(move || {
        while !s2.load(Ordering::SeqCst) {
            let seen = vec![p2.join("h.sock")];
            if let Ok(rd) = std::fs::read_dir(&p2) {
                for e in rd.flatten() {
                    if e.file_name().to_string_lossy().starts_with(".vrh-bind") {
                        // the staging dir itself must stay private
                        if let Ok(m) = std::fs::metadata(e.path()) {
                            w2.fetch_max(m.permissions().mode() & 0o777 & !0o700, Ordering::SeqCst);
                        }
                        // the socket inside is only reachable through that 0700 dir, so its own mode is irrelevant
                    }
                }
            }
            for p in seen {
                if let Ok(m) = std::fs::symlink_metadata(&p) {
                    w2.fetch_max(m.permissions().mode() & 0o777, Ordering::SeqCst);
                }
            }
        }
    });
    for _ in 0..200 {
        let l = vram_router::helper::bind(&sock, None).unwrap();
        drop(l);
    }
    stop.store(true, Ordering::SeqCst);
    watcher.join().unwrap();
    assert_eq!(widest.load(Ordering::SeqCst) & !0o660, 0, "observed mode {:o}", widest.load(Ordering::SeqCst));
    assert!(
        !std::fs::read_dir(&f.dir).unwrap().flatten().any(|e| e.file_name().to_string_lossy().starts_with(".vrh-bind")),
        "staging dir left behind"
    );
}

#[tokio::test]
async fn serve_until_removes_socket_on_shutdown() {
    let f = Fake::new();
    let cfg = vram_router::helper::HelperConfig::parse(&f.helper_toml(&[("speech", "speech-engine")], "")).unwrap();
    let l = vram_router::helper::bind(&f.socket(), None).unwrap();
    let st = vram_router::helper::HelperState::new(cfg, None);
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    let sock = f.socket();
    let h = tokio::spawn(async move {
        vram_router::helper::serve_until(st, l, &sock, async {
            let _ = rx.await;
        })
        .await
    });
    f.set_state("speech-engine", "running|");
    assert_eq!(request(&f.socket(), "GET", "/v1/containers/speech", None, T).await.unwrap().status, 200);
    tx.send(()).unwrap();
    h.await.unwrap().unwrap();
    assert!(!f.socket().exists());
}

#[tokio::test]
async fn binary_exits_cleanly_on_sigterm_and_removes_socket() {
    let f = Fake::new();
    let cfg = f.dir.join("helper.toml");
    std::fs::write(&cfg, f.helper_toml(&[("speech", "speech-engine")], "")).unwrap();
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_vram-router-helper"))
        .args(["--config", cfg.to_str().unwrap(), "--socket", f.socket().to_str().unwrap()])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    f.set_state("speech-engine", "running|");
    // wait until it answers
    let mut up = false;
    for _ in 0..200 {
        if request(&f.socket(), "GET", "/v1/containers/speech", None, T).await.is_ok_and(|r| r.status == 200) {
            up = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(up, "helper binary did not come up");
    nix::sys::signal::kill(nix::unistd::Pid::from_raw(child.id() as i32), nix::sys::signal::Signal::SIGTERM).unwrap();
    let st = tokio::task::spawn_blocking(move || child.wait().unwrap()).await.unwrap();
    assert!(st.success(), "exit status {st:?}");
    assert!(!f.socket().exists(), "socket file left behind");
}

/// S5: a start that outlives its caller's deadline is serialized with the next stop: the stop waits for it and wins, so the
/// container is not left running by a start that completes late.
#[tokio::test]
async fn a_timed_out_start_cannot_complete_after_a_later_stop() {
    let (f, s) = setup("", None).await;
    f.set_state("speech-engine", "exited|");
    let d = f.dir.display();
    let script = format!(
        r#"#!/bin/sh
echo "$@" >> {d}/argv.log
last=
for a; do last=$a; done
case "$1" in
  inspect) cat {d}/state/$last ;;
  start) sleep 1; echo "running|" > {d}/state/$last ;;
  stop) echo "exited|" > {d}/state/$last ;;
esac
"#
    );
    std::fs::write(&f.bin, script).unwrap();
    // the caller gives up after 200 ms (its connection is dropped) while the slow `docker start` is still running
    let r = request(&s, "POST", "/v1/containers/speech/start", None, Duration::from_millis(200)).await;
    assert!(r.is_err());
    let r = request(&s, "POST", "/v1/containers/speech/stop", None, T).await.unwrap();
    assert_eq!((r.status, r.json()["status"].as_str().unwrap().to_string()), (200, "exited".into()));
    tokio::time::sleep(Duration::from_millis(1500)).await; // anything unserialized would flip it to running by now
    assert_eq!(std::fs::read_to_string(f.dir.join("state/speech-engine")).unwrap().trim(), "exited|");
    let argv = f.argv();
    let (a, b) = (argv.iter().position(|x| x.starts_with("start ")), argv.iter().position(|x| x.starts_with("stop ")));
    assert!(a < b, "start must run before the stop: {argv:?}");
}
