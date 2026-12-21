#![allow(dead_code)]
//! A fake `docker` shell script that records its argv and keeps per-container state in files.
//! Contract with the helper: `inspect` prints `<status>|<health>`.
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

static N: AtomicUsize = AtomicUsize::new(0);

pub struct Fake {
    pub dir: PathBuf,
    pub bin: PathBuf,
}

impl Fake {
    pub fn new() -> Self {
        let dir = std::env::temp_dir().join(format!("vrh-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
        std::fs::create_dir_all(dir.join("state")).unwrap();
        let bin = dir.join("docker");
        let d = dir.display();
        let script = format!(
            r#"#!/bin/sh
echo "$@" >> {d}/argv.log
last=
for a; do last=$a; done
case "$1" in
  inspect)
    if [ -f {d}/state/$last ]; then cat {d}/state/$last; else echo "Error: No such object: $last" >&2; exit 1; fi ;;
  start) echo "running|" > {d}/state/$last ;;
  stop) echo "exited|" > {d}/state/$last ;;
  *) echo "unexpected verb $1" >&2; exit 2 ;;
esac
"#
        );
        std::fs::write(&bin, script).unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
        Self { dir, bin }
    }
    pub fn set_state(&self, container: &str, status_health: &str) {
        std::fs::write(self.dir.join("state").join(container), format!("{status_health}\n")).unwrap();
    }
    pub fn argv(&self) -> Vec<String> {
        std::fs::read_to_string(self.dir.join("argv.log")).unwrap_or_default().lines().map(String::from).collect()
    }
    pub fn socket(&self) -> PathBuf {
        self.dir.join("h.sock")
    }
    /// Helper config text for the given containers (`alias=name`).
    pub fn helper_toml(&self, containers: &[(&str, &str)], extra: &str) -> String {
        let mut s = format!("docker_bin = \"{}\"\n{extra}\n", self.bin.display());
        for (a, n) in containers {
            s.push_str(&format!("[containers.{a}]\nname = \"{n}\"\n"));
        }
        s
    }
}

impl Drop for Fake {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Start an in-process helper on `fake.socket()`.
pub fn spawn_helper(fake: &Fake, toml: &str, token: Option<&str>) -> PathBuf {
    let cfg = vram_router::helper::HelperConfig::parse(toml).unwrap();
    let l = vram_router::helper::bind(&fake.socket(), None).unwrap();
    let st = vram_router::helper::HelperState::new(cfg, token.map(String::from));
    tokio::spawn(vram_router::helper::serve(st, l));
    fake.socket()
}

pub fn _unused(_: &Path) {}
