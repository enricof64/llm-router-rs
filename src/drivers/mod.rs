//! RuntimeDriver trait + drivers. Park strategies beyond `stop` (unload / checkpoint / engine sleep) are per model
//! opt-in, gated by `park_verified` (ARCHITECTURE §17.3).
use crate::config::{Config, DriverKind, Tier};
use async_trait::async_trait;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Health {
    Ready,
    Loading,
    Unloaded,
    /// The engine put itself to sleep (VRAM freed, host RAM kept); the next request wakes it.
    Sleeping,
    Down(String),
}

#[derive(Debug, Clone, Default)]
pub struct DriverCaps {
    pub unload: bool,
    pub checkpoint: bool,
    /// Engine-managed sleep is observable through `health()` (`sleeping_json`).
    pub sleep: bool,
    /// The router can command the engine to sleep and wake (`sleep()` / `wake()`).
    pub sleep_cmd: bool,
}

#[derive(Debug, Clone)]
pub struct Endpoint {
    /// Ends with `/v1`; the gateway appends the OpenAI path (`/chat/completions`, ...).
    pub base_url: String,
    pub auth_header: Option<(String, String)>,
}

#[derive(Debug, thiserror::Error)]
pub enum DriverError {
    #[error("operation not supported by this driver")]
    Unsupported,
    #[error("busy: {0}")]
    Busy(String),
    #[error("insufficient resources: {0}")]
    Insufficient(String),
    #[error("{0}")]
    Failed(String),
}

pub type DriverResult<T> = Result<T, DriverError>;

#[async_trait]
pub trait RuntimeDriver: Send + Sync {
    /// Spawn / ensure the backend and return once it is Ready (or error).
    async fn start(&self) -> DriverResult<()>;
    /// Terminate everything this driver started (whole process group). Idempotent.
    async fn stop(&self) -> DriverResult<()>;
    async fn unload(&self) -> DriverResult<()> {
        Err(DriverError::Unsupported)
    }
    async fn load(&self) -> DriverResult<()> {
        Err(DriverError::Unsupported)
    }
    async fn checkpoint(&self) -> DriverResult<()> {
        Err(DriverError::Unsupported)
    }
    async fn restore(&self) -> DriverResult<()> {
        Err(DriverError::Unsupported)
    }
    /// Command the engine to free its VRAM (process and host RAM stay). Health then reports `Sleeping`.
    async fn sleep(&self) -> DriverResult<()> {
        Err(DriverError::Unsupported)
    }
    /// Command a sleeping engine awake and return once it is Ready again.
    async fn wake(&self) -> DriverResult<()> {
        Err(DriverError::Unsupported)
    }
    async fn health(&self) -> Health;
    /// Resolves (with a reason) when the backend dies on its own. Pending forever for backends that cannot crash locally.
    async fn exited(&self) -> String {
        std::future::pending().await
    }
    fn endpoint(&self) -> Endpoint;
    fn capabilities(&self) -> DriverCaps {
        DriverCaps::default()
    }
}

/// Classify one HTTP health response of `c` (shared by the process and remote drivers): a 2xx whose JSON body matches
/// `ready_json` is Ready, `unloaded_json` Unloaded, `sleeping_json` Sleeping; without a readiness spec any other 2xx is
/// Ready, with one it is Loading. Non-2xx and transport errors are Down.
pub(crate) async fn classify_health(c: &crate::config::Model, r: reqwest::Result<reqwest::Response>) -> Health {
    match r {
        Ok(r) if r.status().is_success() => {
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

pub mod capy_flash;
pub mod container;
pub mod cuda_checkpoint;
pub mod engine_sleep;
pub mod mock;
pub mod process;
pub mod remote;

/// How the scheduler builds the driver of a model added or changed by a config reload (gets the config it belongs to).
pub type DriverFactoryFn = dyn Fn(&Config, &str, &crate::config::Model) -> Arc<dyn RuntimeDriver> + Send + Sync;

/// Build the real driver of one model. `reserve` is the shared `{vram_reserve_mib}` value the scheduler keeps current.
pub fn build_one(cfg: &Config, n: &str, m: &crate::config::Model, reserve: Arc<AtomicU64>) -> Arc<dyn RuntimeDriver> {
    crate::logring::set_capacity(cfg.server.log_ring_lines);
    match (m.tier, m.driver) {
        (Tier::Remote, _) | (_, DriverKind::RemoteHttp) => Arc::new(remote::RemoteHttpDriver::new(n, m)),
        (_, DriverKind::Container) => Arc::new(container::ContainerDriver::from_config(cfg, n, m)),
        (_, DriverKind::CapyFlash) => Arc::new(capy_flash::CapyFlashDriver::new(n, m, reserve)),
        (_, DriverKind::EngineSleep) => Arc::new(engine_sleep::EngineSleepDriver::new(n, m, reserve)),
        (_, DriverKind::CudaCheckpoint) => Arc::new(cuda_checkpoint::CudaCheckpointDriver::new(n, m, reserve)),
        _ => Arc::new(process::ProcessDriver::new(n, m, reserve)),
    }
}

/// Build the real drivers from config. `reserve` is the shared `{vram_reserve_mib}` value the scheduler keeps current.
pub fn build(cfg: &Config, reserve: Arc<AtomicU64>) -> HashMap<String, Arc<dyn RuntimeDriver>> {
    cfg.models.iter().map(|(n, m)| (n.clone(), build_one(cfg, n, m, reserve.clone()))).collect()
}
