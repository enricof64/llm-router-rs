use super::*;
use crate::config::Model;
use std::process::Stdio;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::Mutex;

/// Managed child process in its own process group. `stop` kills the whole group (no orphan GPU processes).
pub struct ProcessDriver {
    name: String,
    pub(crate) cfg: Model,
    reserve: Arc<AtomicU64>,
    child: Mutex<Option<Child>>,
    http: reqwest::Client,
}

impl ProcessDriver {
    pub fn new(name: &str, cfg: &Model, reserve: Arc<AtomicU64>) -> Self {
        Self {
            name: name.into(),
            cfg: cfg.clone(),
            reserve,
            child: Mutex::new(None),
            http: reqwest::Client::builder().timeout(Duration::from_secs(3)).build().unwrap(),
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
        match self.http.get(&url).send().await {
            Ok(r) if r.status().is_success() => {
                let c = &self.cfg;
                if c.ready_json.is_none() && c.unloaded_json.is_none() && c.sleeping_json.is_none() {
                    return Health::Ready;
                }
                let body = r.json::<serde_json::Value>().await.ok();
                let matches = |want: &Option<std::collections::BTreeMap<String, serde_json::Value>>| match (want, &body) {
                    (Some(w), Some(v)) => w.iter().all(|(k, x)| v.get(k) == Some(x)),
                    _ => false,
                };
                if matches(&c.ready_json) {
                    Health::Ready
                } else if matches(&c.unloaded_json) {
                    Health::Unloaded
                } else if matches(&c.sleeping_json) {
                    Health::Sleeping
                } else if c.ready_json.is_none() {
                    // no readiness spec: any 2xx that is neither unloaded nor sleeping counts as ready
                    Health::Ready
                } else {
                    Health::Loading
                }
            }
            Ok(r) => Health::Down(format!("http {}", r.status())),
            Err(e) => Health::Down(e.to_string()),
        }
    }

    /// Child pid while it runs (what `cuda-checkpoint --pid` needs).
    pub(crate) async fn pid(&self) -> Option<u32> {
        self.child.lock().await.as_ref().and_then(|c| c.id())
    }

    async fn alive(&self) -> bool {
        match self.child.lock().await.as_mut() {
            Some(c) => matches!(c.try_wait(), Ok(None)),
            None => false,
        }
    }
}

fn forward(name: String, stream: &'static str, r: impl tokio::io::AsyncRead + Unpin + Send + 'static) {
    tokio::spawn(async move {
        let mut lines = BufReader::new(r).lines();
        while let Ok(Some(l)) = lines.next_line().await {
            tracing::info!(target: "engine", model = %name, stream, "{l}");
        }
    });
}

#[async_trait]
impl RuntimeDriver for ProcessDriver {
    async fn start(&self) -> DriverResult<()> {
        if self.alive().await {
            return wait_ready(self).await;
        }
        let cmd = self.cfg.command.clone().ok_or_else(|| DriverError::Failed("no command".into()))?;
        let mut c = Command::new(&cmd);
        c.args(self.cfg.args.iter().map(|a| self.render(a)))
            .envs(self.cfg.env.iter().map(|(k, v)| (k.clone(), self.render(v))))
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .process_group(0);
        let mut child = c.spawn().map_err(|e| DriverError::Failed(format!("spawn {cmd}: {e}")))?;
        if let Some(o) = child.stdout.take() {
            forward(self.name.clone(), "stdout", o);
        }
        if let Some(e) = child.stderr.take() {
            forward(self.name.clone(), "stderr", e);
        }
        *self.child.lock().await = Some(child);
        match wait_ready(self).await {
            Ok(()) => Ok(()),
            Err(e) => {
                let _ = self.stop().await;
                Err(e)
            }
        }
    }

    async fn stop(&self) -> DriverResult<()> {
        let Some(mut child) = self.child.lock().await.take() else { return Ok(()) };
        if let Some(pid) = child.id() {
            let pg = nix::unistd::Pid::from_raw(pid as i32);
            let _ = nix::sys::signal::killpg(pg, nix::sys::signal::Signal::SIGTERM);
            if tokio::time::timeout(Duration::from_secs(15), child.wait()).await.is_err() {
                let _ = nix::sys::signal::killpg(pg, nix::sys::signal::Signal::SIGKILL);
                let _ = child.wait().await;
            } else {
                // leader exited; make sure no stragglers remain in the group
                let _ = nix::sys::signal::killpg(pg, nix::sys::signal::Signal::SIGKILL);
            }
        }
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

    #[tokio::test]
    async fn exit_before_ready_is_error() {
        let m = model("command=\"sh\"\nargs=[\"-c\",\"exit 3\"]");
        let d = ProcessDriver::new("m", &m, Arc::new(AtomicU64::new(0)));
        assert!(d.start().await.is_err());
    }
}
