//! `cuda-checkpoint` wrapper (ARCHITECTURE §4, §17.3): `--toggle --pid` moves a process's GPU state to host RAM and back.
//! Every call reads `--get-state` first and verifies the result afterwards: the toggle is never issued blindly twice.
use super::process::ProcessDriver;
use super::*;
use crate::config::Model;
use std::path::PathBuf;
use std::time::Duration;
use tokio::process::Command;

/// Resolve a binary given as a path or as a name looked up in `PATH`. `None` = missing or not a file.
pub fn resolve_bin(bin: &str) -> Option<PathBuf> {
    let ok = |p: &PathBuf| p.is_file();
    if bin.contains('/') {
        let p = PathBuf::from(bin);
        return ok(&p).then_some(p);
    }
    std::env::split_paths(&std::env::var_os("PATH")?).map(|d| d.join(bin)).find(ok)
}

pub struct CudaCheckpointDriver {
    name: String,
    inner: ProcessDriver,
    bin: Option<PathBuf>,
    timeout: Duration,
}

impl CudaCheckpointDriver {
    pub fn new(name: &str, m: &Model, reserve: Arc<AtomicU64>) -> Self {
        Self {
            name: name.into(),
            inner: ProcessDriver::new(name, m, reserve),
            bin: resolve_bin(m.checkpoint_bin.as_deref().unwrap_or("cuda-checkpoint")),
            timeout: Duration::from_secs(m.park_timeout_s.max(1)),
        }
    }

    async fn run(&self, args: &[&str], pid: u32) -> DriverResult<String> {
        let bin = self.bin.as_ref().ok_or(DriverError::Unsupported)?;
        let pid = pid.to_string();
        let mut last = None;
        // Freshly written helper scripts can briefly be "text file busy" while another thread forks.
        for _ in 0..5 {
            let mut c = Command::new(bin);
            c.args(args).args(["--pid", &pid]).kill_on_drop(true).stdin(std::process::Stdio::null());
            match tokio::time::timeout(self.timeout, c.output()).await {
                Err(_) => return Err(DriverError::Failed(format!("{}: cuda-checkpoint {} timed out", self.name, args.join(" ")))),
                Ok(Err(e)) if e.kind() == std::io::ErrorKind::ExecutableFileBusy => {
                    last = Some(e);
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
                Ok(Err(e)) => return Err(DriverError::Failed(format!("{}: cuda-checkpoint: {e}", self.name))),
                Ok(Ok(o)) if o.status.success() => return Ok(String::from_utf8_lossy(&o.stdout).trim().to_lowercase()),
                Ok(Ok(o)) => {
                    return Err(DriverError::Failed(format!(
                        "{}: cuda-checkpoint {} failed: {}",
                        self.name,
                        args.join(" "),
                        String::from_utf8_lossy(&o.stderr).trim()
                    )));
                }
            }
        }
        Err(DriverError::Failed(format!("{}: cuda-checkpoint: {}", self.name, last.map(|e| e.to_string()).unwrap_or_default())))
    }

    async fn pid(&self) -> DriverResult<u32> {
        self.inner.pid().await.ok_or_else(|| DriverError::Failed(format!("{} is not running", self.name)))
    }

    /// Drive the process to `want` (`"checkpointed"` or `"running"`): read the state, toggle only when it is the opposite,
    /// then read it again. Any other state (locked, failed, ...) is an error.
    async fn converge(&self, want: &str, other: &str) -> DriverResult<()> {
        let pid = self.pid().await?;
        let st = self.run(&["--get-state"], pid).await?;
        if st == want {
            return Ok(());
        }
        if st != other {
            return Err(DriverError::Failed(format!("{}: unexpected cuda state {st:?}", self.name)));
        }
        self.run(&["--toggle"], pid).await?;
        let after = self.run(&["--get-state"], pid).await?;
        if after == want {
            Ok(())
        } else {
            Err(DriverError::Failed(format!("{}: state is {after:?} after toggle, wanted {want:?}", self.name)))
        }
    }
}

#[async_trait]
impl RuntimeDriver for CudaCheckpointDriver {
    async fn start(&self) -> DriverResult<()> {
        self.inner.start().await
    }
    async fn stop(&self) -> DriverResult<()> {
        // A frozen process may not act on SIGTERM: thaw it first, best effort (SIGKILL follows anyway).
        if self.bin.is_some() && self.inner.pid().await.is_some() {
            let _ = self.converge("running", "checkpointed").await;
        }
        self.inner.stop().await
    }
    async fn checkpoint(&self) -> DriverResult<()> {
        if self.bin.is_none() {
            return Err(DriverError::Unsupported);
        }
        self.converge("checkpointed", "running").await
    }
    async fn restore(&self) -> DriverResult<()> {
        if self.bin.is_none() {
            return Err(DriverError::Unsupported);
        }
        self.converge("running", "checkpointed").await
    }
    async fn health(&self) -> Health {
        self.inner.health().await
    }
    async fn exited(&self) -> String {
        self.inner.exited().await
    }
    fn endpoint(&self) -> Endpoint {
        self.inner.endpoint()
    }
    fn capabilities(&self) -> DriverCaps {
        DriverCaps { checkpoint: self.bin.is_some(), ..self.inner.capabilities() }
    }
}
