use super::*;
use crate::config::Model;
use std::process::Stdio;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};
use tokio::io::BufReader;
use tokio::process::{Child, Command};
use tokio::sync::Mutex;

/// Managed child process in its own process group. `stop` kills the whole group (no orphan GPU processes).
pub struct ProcessDriver {
    name: String,
    pub(crate) cfg: Model,
    reserve: Arc<AtomicU64>,
    child: Mutex<Option<Child>>,
    /// Process-group id from spawn until `stop()` confirmed the group dead. Kept apart from the `Child`: once the
    /// leader is reaped (crash, early exit) `Child::id()` is gone but descendants (GPU workers) may still run.
    pgid: Mutex<Option<i32>>,
    /// stdout/stderr forwarders of the current group; reaped by `stop()`.
    fwd: Mutex<Vec<tokio::task::JoinHandle<()>>>,
    http: reqwest::Client,
}

impl ProcessDriver {
    pub fn new(name: &str, cfg: &Model, reserve: Arc<AtomicU64>) -> Self {
        Self {
            name: name.into(),
            cfg: cfg.clone(),
            reserve,
            child: Mutex::new(None),
            pgid: Mutex::new(None),
            fwd: Mutex::new(Vec::new()),
            http: reqwest::Client::builder().timeout(Duration::from_secs(cfg.health_timeout_s.max(1))).build().unwrap(),
        }
    }

    pub(crate) fn port(&self) -> u16 {
        self.cfg.port.unwrap_or(0)
    }

    fn render(&self, a: &str) -> String {
        a.replace("{port}", &self.port().to_string())
            .replace("{model_id}", &self.cfg.upstream_model)
            .replace("{sleep_idle_s}", &self.cfg.sleep_idle_s.to_string())
            .replace("{vram_reserve_mib}", &self.reserve.load(Ordering::Relaxed).to_string())
    }

    async fn probe(&self) -> Health {
        let Some(path) = &self.cfg.health_path else { return Health::Ready };
        let url = format!("http://127.0.0.1:{}{}", self.port(), path);
        classify_health(&self.cfg, self.http.get(&url).send().await).await
    }

    /// Child pid while it runs (what `cuda-checkpoint --pid` needs).
    pub(crate) async fn pid(&self) -> Option<u32> {
        self.child.lock().await.as_ref().and_then(|c| c.id())
    }

    /// The forwarders end when the group's pipes close; give them a moment, then abort (a holder outside the group).
    async fn reap_forwarders(&self) {
        let hs: Vec<_> = std::mem::take(&mut *self.fwd.lock().await);
        for mut h in hs {
            if tokio::time::timeout(Duration::from_secs(2), &mut h).await.is_err() {
                h.abort();
            }
        }
    }

    /// Collect the leader's exit status if it is gone (a zombie holds no VRAM, but should not linger).
    async fn reap_leader(&self) {
        if let Some(c) = self.child.lock().await.as_mut() {
            let _ = c.try_wait();
        }
    }

    async fn alive(&self) -> bool {
        match self.child.lock().await.as_mut() {
            Some(c) => matches!(c.try_wait(), Ok(None)),
            None => false,
        }
    }
}

/// Grace between SIGTERM and SIGKILL, and the bound on confirming the group dead after SIGKILL.
const TERM_GRACE: Duration = if cfg!(test) { Duration::from_secs(2) } else { Duration::from_secs(15) };
const KILL_CONFIRM: Duration = Duration::from_secs(10);

/// Whether any non-zombie process is still in process group `pgid` (zombies hold no VRAM and wait for their reaper).
fn group_alive(pgid: i32) -> bool {
    // Fast path: no process in the group at all (ESRCH) means dead, without walking /proc.
    if nix::sys::signal::killpg(nix::unistd::Pid::from_raw(pgid), None) == Err(nix::errno::Errno::ESRCH) {
        return false;
    }
    let Ok(dir) = std::fs::read_dir("/proc") else {
        return nix::sys::signal::killpg(nix::unistd::Pid::from_raw(pgid), None).is_ok();
    };
    dir.flatten().any(|e| {
        let Ok(st) = std::fs::read_to_string(e.path().join("stat")) else { return false };
        let Some(rest) = st.rsplit_once(')').map(|x| x.1.trim().to_string()) else { return false };
        let mut it = rest.split_whitespace();
        let (Some(state), Some(_ppid), Some(Ok(pgrp))) = (it.next(), it.next(), it.next().map(str::parse::<i32>)) else { return false };
        pgrp == pgid && state != "Z"
    })
}

/// `group_alive` on the blocking pool: the /proc walk must not stall a runtime worker.
async fn group_alive_async(pgid: i32) -> bool {
    tokio::task::spawn_blocking(move || group_alive(pgid)).await.unwrap_or(true)
}

async fn signal_group(pgid: i32, sig: nix::sys::signal::Signal) {
    // Only signal a group that still has members: a number nobody holds may be recycled for an unrelated group.
    if group_alive_async(pgid).await {
        let _ = nix::sys::signal::killpg(nix::unistd::Pid::from_raw(pgid), sig);
    }
}

fn forward(name: String, stream: &'static str, r: impl tokio::io::AsyncRead + Unpin + Send + 'static) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let ring = crate::logring::ring(&name);
        let mut r = BufReader::new(r);
        // Bounded read, then scrub + truncate once: the same sanitized line goes to the ring and to `tracing`.
        while let Ok(Some(l)) = crate::logring::read_record(&mut r).await {
            tracing::info!(target: "engine", model = %name, stream, "{l}");
            ring.push_clean(stream, l);
        }
    })
}

#[async_trait]
impl RuntimeDriver for ProcessDriver {
    async fn start(&self) -> DriverResult<()> {
        if self.alive().await {
            return wait_ready(self).await;
        }
        // A previous leader may be gone while its group lives on (crash): clear it before spawning a replacement.
        self.stop().await?;
        let cmd = self.cfg.command.clone().ok_or_else(|| DriverError::Failed("no command".into()))?;
        let mut c = Command::new(&cmd);
        c.args(self.cfg.args.iter().map(|a| self.render(a)))
            .envs(self.cfg.env.iter().map(|(k, v)| (k.clone(), self.render(v))))
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .process_group(0);
        crate::logring::ring(&self.name).mark_start();
        let mut child = c.spawn().map_err(|e| DriverError::Failed(format!("spawn {cmd}: {e}")))?;
        let mut fwd = Vec::new();
        if let Some(o) = child.stdout.take() {
            fwd.push(forward(self.name.clone(), "stdout", o));
        }
        if let Some(e) = child.stderr.take() {
            fwd.push(forward(self.name.clone(), "stderr", e));
        }
        // process_group(0): the group id is the leader's pid
        *self.pgid.lock().await = child.id().map(|p| p as i32);
        *self.fwd.lock().await = fwd;
        *self.child.lock().await = Some(child);
        match wait_ready(self).await {
            Ok(()) => Ok(()),
            Err(e) => {
                let _ = self.stop().await;
                Err(e)
            }
        }
    }

    /// Cancellation-safe: the process-group id and the leader handle stay in `self` until the group is confirmed dead, so
    /// a `stop()` dropped half way (the scheduler's start timeout, a shutdown abort) loses nothing and the next `stop()`
    /// finishes the job. Dropping the leader's handle would kill only the leader (`kill_on_drop`), never the group.
    async fn stop(&self) -> DriverResult<()> {
        let pgid = *self.pgid.lock().await;
        let Some(pg) = pgid else {
            self.child.lock().await.take();
            self.reap_forwarders().await;
            return Ok(());
        };
        // Always signal the group, also when the leader was already reaped by `try_wait` (descendants outlive it).
        signal_group(pg, nix::sys::signal::Signal::SIGTERM).await;
        let grace = Instant::now() + TERM_GRACE;
        // The leader and its children share the grace period to exit on their own SIGTERM (clean GPU teardown).
        while group_alive_async(pg).await && Instant::now() < grace {
            self.reap_leader().await;
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        // grace over (or group empty): make sure no straggler remains in the group
        signal_group(pg, nix::sys::signal::Signal::SIGKILL).await;
        let confirm = Instant::now() + KILL_CONFIRM;
        loop {
            self.reap_leader().await;
            if !group_alive_async(pg).await {
                break;
            }
            if Instant::now() >= confirm {
                // Still owned (pgid and leader were never given up): a later stop() retries.
                tracing::error!(model = %self.name, pgid = pg, "process group still alive {}s after SIGKILL", KILL_CONFIRM.as_secs());
                return Err(DriverError::Failed(format!("{}: process group {pg} not confirmed dead after SIGKILL", self.name)));
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        // Confirmed dead: only now is the group id released.
        let child = self.child.lock().await.take();
        *self.pgid.lock().await = None;
        if let Some(mut c) = child {
            let _ = tokio::time::timeout(Duration::from_secs(1), c.wait()).await;
        }
        self.reap_forwarders().await;
        Ok(())
    }

    async fn exited(&self) -> String {
        // Independent of any scheduler lock: poll the child, report when it is gone.
        loop {
            if !self.alive().await {
                return format!("{} exited", self.name);
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
    }

    async fn health(&self) -> Health {
        if !self.alive().await {
            return Health::Down("not running".into());
        }
        self.probe().await
    }

    fn endpoint(&self) -> Endpoint {
        Endpoint { base_url: format!("http://127.0.0.1:{}/v1", self.port()), auth_header: None }
    }

    fn capabilities(&self) -> DriverCaps {
        DriverCaps { sleep: self.cfg.sleeping_json.is_some(), ..Default::default() }
    }
}

async fn wait_ready(d: &ProcessDriver) -> DriverResult<()> {
    let deadline = Instant::now() + Duration::from_secs(d.cfg.ready_timeout_s);
    let mut alive_since = Instant::now();
    loop {
        if !d.alive().await {
            return Err(DriverError::Failed(format!("{} exited before ready", d.name)));
        }
        if d.cfg.health_path.is_none() {
            // no health endpoint: alive for 100 ms counts as ready
            if alive_since.elapsed() >= Duration::from_millis(100) {
                return Ok(());
            }
        } else if d.probe().await == Health::Ready {
            return Ok(());
        }
        if Instant::now() > deadline {
            return Err(DriverError::Failed(format!("{} not ready after {}s", d.name, d.cfg.ready_timeout_s)));
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
        if d.cfg.health_path.is_none() {
            let _ = &mut alive_since;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;

    fn model(extra: &str) -> Model {
        let t = format!(
            r#"
[server]
listen="x"
admin_listen="y"
[hardware]
backend="mock"
[models.m]
tier="gpu_exclusive"
driver="process"
upstream_model="m"
port=1
{extra}
"#
        );
        Config::parse(&t).unwrap().models.remove("m").unwrap()
    }

    #[tokio::test]
    async fn start_then_stop_kills_group() {
        let m = model("command=\"sh\"\nargs=[\"-c\",\"sleep 30 & sleep 30\"]");
        let d = ProcessDriver::new("m", &m, Arc::new(AtomicU64::new(0)));
        d.start().await.unwrap();
        let pid = d.child.lock().await.as_ref().unwrap().id().unwrap() as i32;
        assert!(d.alive().await);
        d.stop().await.unwrap();
        // no live (non-zombie) process left in the group
        let alive: Vec<String> = std::fs::read_dir("/proc")
            .unwrap()
            .flatten()
            .filter_map(|e| {
                let st = std::fs::read_to_string(e.path().join("stat")).ok()?;
                let rest = st.rsplit_once(')')?.1.trim().to_string();
                let mut it = rest.split_whitespace();
                let state = it.next()?;
                let _ppid = it.next()?;
                let pgrp: i32 = it.next()?.parse().ok()?;
                (pgrp == pid && state != "Z").then_some(st)
            })
            .collect();
        assert!(alive.is_empty(), "group still alive: {alive:?}");
    }

    /// Live (non-zombie) members of process group `pgid`.
    fn live_in_group(pgid: i32) -> Vec<String> {
        std::fs::read_dir("/proc")
            .unwrap()
            .flatten()
            .filter_map(|e| {
                let st = std::fs::read_to_string(e.path().join("stat")).ok()?;
                let rest = st.rsplit_once(')')?.1.trim().to_string();
                let mut it = rest.split_whitespace();
                let state = it.next()?;
                let _ppid = it.next()?;
                let pgrp: i32 = it.next()?.parse().ok()?;
                (pgrp == pgid && state != "Z").then_some(st)
            })
            .collect()
    }

    /// Review #1: the leader exits (and is reaped by `alive()`/`try_wait`) while a worker in the same group keeps running.
    /// `stop()` must still kill the group.
    #[tokio::test]
    async fn stop_kills_group_after_leader_was_reaped() {
        let m = model("command=\"sh\"\nargs=[\"-c\",\"sleep 30 & sleep 0.4; exit 0\"]");
        let d = ProcessDriver::new("m", &m, Arc::new(AtomicU64::new(0)));
        d.start().await.unwrap();
        let pid = d.child.lock().await.as_ref().unwrap().id().unwrap() as i32;
        // the leader exits on its own; `exited()` reaps it through try_wait
        tokio::time::timeout(Duration::from_secs(5), d.exited()).await.unwrap();
        assert!(d.child.lock().await.as_ref().unwrap().id().is_none(), "leader must be reaped for this scenario");
        assert!(!live_in_group(pid).is_empty(), "the worker must still run before stop()");
        d.stop().await.unwrap();
        let alive = live_in_group(pid);
        assert!(alive.is_empty(), "group still alive after stop(): {alive:?}");
    }

    /// Review #4: a `stop()` dropped half way (the scheduler's start timeout, a shutdown abort) must not lose the group id:
    /// the leader ignores SIGTERM, the future is cancelled during the grace period, the next `stop()` still kills the group.
    #[tokio::test]
    async fn cancelled_stop_keeps_the_group_for_the_next_stop() {
        let m = model("command=\"sh\"\nargs=[\"-c\",\"trap '' TERM; sleep 30 & wait\"]");
        let d = ProcessDriver::new("m", &m, Arc::new(AtomicU64::new(0)));
        d.start().await.unwrap();
        let pid = d.child.lock().await.as_ref().unwrap().id().unwrap() as i32;
        tokio::time::sleep(Duration::from_millis(300)).await; // let the trap be installed
        // dropped mid-grace (TERM_GRACE is 2 s in tests)
        assert!(tokio::time::timeout(Duration::from_millis(500), d.stop()).await.is_err(), "stop finished: the leader did not ignore TERM");
        assert_eq!(*d.pgid.lock().await, Some(pid), "the cancelled stop gave up the group id");
        assert!(d.child.lock().await.is_some(), "the cancelled stop dropped the leader handle (kill_on_drop kills only the leader)");
        assert!(!live_in_group(pid).is_empty(), "the group must still be running at this point");
        // the follow-up stop (what the scheduler's cleanup does) finishes the job
        d.stop().await.unwrap();
        let alive = live_in_group(pid);
        assert!(alive.is_empty(), "group survived the second stop: {alive:?}");
        assert_eq!(*d.pgid.lock().await, None);
    }

    /// Same, when the leader dies during readiness polling: the failed start must not leave an orphan group.
    #[tokio::test]
    async fn failed_start_leaves_no_orphan_group() {
        let m = model("command=\"sh\"\nargs=[\"-c\",\"sleep 33 & exit 3\"]\nhealth_path=\"/h\"\nready_timeout_s=5");
        let d = ProcessDriver::new("m", &m, Arc::new(AtomicU64::new(0)));
        assert!(d.start().await.is_err());
        // find the orphaned `sleep 33` of this test by its command line: none may be alive
        let orphans: Vec<String> = std::fs::read_dir("/proc")
            .unwrap()
            .flatten()
            .filter_map(|e| {
                let cmd = std::fs::read(e.path().join("cmdline")).ok()?;
                let cmd = String::from_utf8_lossy(&cmd).replace('\0', " ");
                let st = std::fs::read_to_string(e.path().join("stat")).ok()?;
                let state = st.rsplit_once(')')?.1.split_whitespace().next()?.to_string();
                (cmd.trim() == "sleep 33" && state != "Z").then_some(cmd)
            })
            .collect();
        assert!(orphans.is_empty(), "orphan engine workers survived a failed start: {orphans:?}");
    }

    /// Audit-2 #10: the leader exits on SIGTERM at once, a worker needs a moment to wind down. The group must get the rest of
    /// the grace period before SIGKILL (the straggler is still killed afterwards, see the tests above).
    #[tokio::test]
    async fn children_get_grace_after_leader_exits() {
        let marker = std::env::temp_dir().join(format!("lr-grace-{}", std::process::id()));
        let _ = std::fs::remove_file(&marker);
        let script =
            format!("(trap 'sleep 0.4; touch {m}; exit 0' TERM; sleep 30 & wait) & trap 'exit 0' TERM; wait", m = marker.display());
        let m = model(&format!("command=\"sh\"\nargs=[\"-c\",\"{}\"]", script.replace('"', "\\\"")));
        let d = ProcessDriver::new("m", &m, Arc::new(AtomicU64::new(0)));
        d.start().await.unwrap();
        tokio::time::sleep(Duration::from_millis(300)).await; // let the worker install its trap
        let pid = d.child.lock().await.as_ref().unwrap().id().unwrap() as i32;
        d.stop().await.unwrap();
        assert!(marker.exists(), "worker was SIGKILLed before it could finish its SIGTERM handler");
        assert!(live_in_group(pid).is_empty());
        let _ = std::fs::remove_file(&marker);
    }

    /// Audit-2 #10: `health_timeout_s` bounds the probe (it used to be a fixed 3 s).
    #[tokio::test]
    async fn health_probe_honours_health_timeout() {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = l.local_addr().unwrap().port();
        tokio::spawn(async move {
            loop {
                let Ok((mut s, _)) = l.accept().await else { return };
                tokio::spawn(async move {
                    use tokio::io::{AsyncReadExt, AsyncWriteExt};
                    let mut b = [0u8; 1024];
                    let _ = s.read(&mut b).await;
                    tokio::time::sleep(Duration::from_millis(1500)).await;
                    let _ = s.write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 0\r\n\r\n").await;
                });
            }
        });
        let mut m = model("health_path=\"/h\"\nhealth_timeout_s=1");
        m.port = Some(port);
        let d = ProcessDriver::new("m", &m, Arc::new(AtomicU64::new(0)));
        assert!(matches!(d.probe().await, Health::Down(_)), "1 s health_timeout_s must cut a 1.5 s response");
        let mut m = model("health_path=\"/h\"\nhealth_timeout_s=5");
        m.port = Some(port);
        let d = ProcessDriver::new("m", &m, Arc::new(AtomicU64::new(0)));
        assert_eq!(d.probe().await, Health::Ready);
    }

    #[tokio::test]
    async fn group_alive_false_for_empty_group() {
        // a pgid nobody holds: fast path, no /proc walk
        assert!(!group_alive(0x3fff_fff0));
        assert!(!group_alive_async(0x3fff_fff0).await);
    }

    #[tokio::test]
    async fn exit_before_ready_is_error() {
        let m = model("command=\"sh\"\nargs=[\"-c\",\"exit 3\"]");
        let d = ProcessDriver::new("m", &m, Arc::new(AtomicU64::new(0)));
        assert!(d.start().await.is_err());
    }
}
