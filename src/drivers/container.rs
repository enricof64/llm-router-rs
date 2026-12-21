//! Backend living in another container, controlled through the host-side helper (ARCHITECTURE §16).
//! The router never touches the Docker socket: it only speaks to `vram-router-helper` over a Unix socket.
use super::*;
use crate::config::Model;
use crate::helper::client;
use std::path::PathBuf;
use std::time::{Duration, Instant};

pub struct ContainerDriver {
    name: String,
    alias: String,
    socket: PathBuf,
    token: Option<String>,
    /// Engine `/v1` base URL (as seen from the router).
    base_url: String,
    cfg: Model,
    http: reqwest::Client,
}

const CALL_TIMEOUT: Duration = Duration::from_secs(10);
/// Client-side bound for `stop`: helper default/max stop timeout plus margin.
const STOP_TIMEOUT: Duration = Duration::from_secs(150);

impl ContainerDriver {
    pub fn new(name: &str, m: &Model, socket: impl Into<PathBuf>, token: Option<String>) -> Self {
        Self {
            name: name.into(),
            alias: m.container.clone().unwrap_or_default(),
            socket: socket.into(),
            token,
            base_url: m.base_url.clone().unwrap_or_default().trim_end_matches('/').to_string(),
            cfg: m.clone(),
            http: reqwest::Client::builder().timeout(Duration::from_secs(3)).build().unwrap(),
        }
    }

    pub fn from_config(cfg: &crate::config::Config, name: &str, m: &Model) -> Self {
        let socket = m.helper_socket.clone().or_else(|| cfg.server.helper_socket.clone()).unwrap_or_default();
        let token = cfg.server.helper_token_env.as_ref().and_then(|e| std::env::var(e).ok());
        Self::new(name, m, socket, token)
    }

    async fn call(&self, method: &str, verb: &str, timeout: Duration) -> DriverResult<serde_json::Value> {
        let path = format!("/v1/containers/{}{}", self.alias, verb);
        let r = client::request(&self.socket, method, &path, self.token.as_deref(), timeout)
            .await
            .map_err(|e| DriverError::Failed(format!("{}: helper unreachable: {e}", self.name)))?;
        if r.status == 200 {
            Ok(r.json())
        } else {
            Err(DriverError::Failed(format!("{}: helper {method} {path} -> {}: {}", self.name, r.status, r.body.trim())))
        }
    }

    async fn container_status(&self) -> DriverResult<String> {
        let v = self.call("GET", "", CALL_TIMEOUT).await?;
        Ok(v["status"].as_str().unwrap_or("unknown").to_string())
    }

    /// The engine's own HTTP health, same semantics as `ProcessDriver` (`health_path`, `ready_json`).
    async fn probe(&self) -> Health {
        let Some(path) = &self.cfg.health_path else { return Health::Ready };
        let origin = self.base_url.strip_suffix("/v1").unwrap_or(&self.base_url);
        match self.http.get(format!("{origin}{path}")).send().await {
            Ok(r) if r.status().is_success() => {
                let Some(want) = &self.cfg.ready_json else { return Health::Ready };
                match r.json::<serde_json::Value>().await {
                    Ok(v) if want.iter().all(|(k, w)| v.get(k) == Some(w)) => Health::Ready,
                    _ => Health::Loading,
                }
            }
            Ok(r) => Health::Down(format!("http {}", r.status())),
            Err(e) => Health::Down(e.to_string()),
        }
    }
}

#[async_trait]
impl RuntimeDriver for ContainerDriver {
    async fn start(&self) -> DriverResult<()> {
        let v = self.call("POST", "/start", CALL_TIMEOUT).await?;
        let mut status = v["status"].as_str().unwrap_or("unknown").to_string();
        let deadline = Instant::now() + Duration::from_secs(self.cfg.ready_timeout_s);
        loop {
            if status != "running" {
                let _ = self.stop().await;
                return Err(DriverError::Failed(format!("{} container is {status}, not running", self.name)));
            }
            if self.probe().await == Health::Ready {
                return Ok(());
            }
            if Instant::now() > deadline {
                let _ = self.stop().await;
                return Err(DriverError::Failed(format!("{} not ready after {}s", self.name, self.cfg.ready_timeout_s)));
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
            status = self.container_status().await.unwrap_or_else(|_| "running".into());
        }
    }

    async fn stop(&self) -> DriverResult<()> {
        self.call("POST", "/stop", STOP_TIMEOUT).await.map(|_| ())
    }

    async fn health(&self) -> Health {
        match self.container_status().await {
            Ok(s) if s == "running" => self.probe().await,
            Ok(s) => Health::Down(format!("container {s}")),
            Err(e) => Health::Down(e.to_string()),
        }
    }

    async fn exited(&self) -> String {
        loop {
            // A helper outage is not a backend death: keep polling.
            if let Ok(s) = self.container_status().await {
                if s != "running" {
                    return format!("{} container is {s}", self.name);
                }
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
    }

    fn endpoint(&self) -> Endpoint {
        Endpoint { base_url: self.base_url.clone(), auth_header: None }
    }
}
