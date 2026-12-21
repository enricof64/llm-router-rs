//! RuntimeDriver trait + drivers. Phase 2 supports start/stop only; unload/checkpoint/sleep are gated (ARCHITECTURE §17.3).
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
    Down(String),
}

#[derive(Debug, Clone, Default)]
pub struct DriverCaps {
    pub unload: bool,
    pub checkpoint: bool,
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

pub mod capy_flash; // Phase 3
pub mod container;
pub mod cuda_checkpoint; // Phase 3
pub mod mock;
pub mod process;
pub mod remote;

/// Build the real drivers from config. `reserve` is the shared `{vram_reserve_mib}` value the scheduler keeps current.
pub fn build(cfg: &Config, reserve: Arc<AtomicU64>) -> HashMap<String, Arc<dyn RuntimeDriver>> {
    cfg.models
        .iter()
        .map(|(n, m)| {
            let d: Arc<dyn RuntimeDriver> = match (m.tier, m.driver) {
                (Tier::Remote, _) | (_, DriverKind::RemoteHttp) => Arc::new(remote::RemoteHttpDriver::new(n, m)),
                (_, DriverKind::Container) => Arc::new(container::ContainerDriver::from_config(cfg, n, m)),
                // CapyFlash/CudaCheckpoint drivers wrap ProcessDriver in Phase 3; until then they behave as plain processes.
                _ => Arc::new(process::ProcessDriver::new(n, m, reserve.clone())),
            };
            (n.clone(), d)
        })
        .collect()
}
