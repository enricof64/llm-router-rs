use super::*;
use crate::config::Model;
use std::time::Duration;

/// External OpenAI-compatible API. Always "Hot" for the scheduler; API key comes from an env var, never from the config file.
///
/// Optional health probe (`health_path`, `ready_json`, `health_timeout_s`): `GET <base_url minus a trailing /v1><health_path>`
/// with the same semantics as a local engine. Without `health_path` the service counts as Ready at once (no probe).
/// The probe is plain HTTP and never touches scheduler locks.
pub struct RemoteHttpDriver {
    base_url: String,
    key_env: Option<String>,
    cfg: Model,
    http: reqwest::Client,
}

impl RemoteHttpDriver {
    pub fn new(_name: &str, m: &Model) -> Self {
        Self {
            base_url: m.base_url.clone().unwrap_or_default().trim_end_matches('/').to_string(),
            key_env: m.api_key_env.clone(),
            cfg: m.clone(),
            http: reqwest::Client::builder().timeout(Duration::from_secs(m.health_timeout_s.max(1))).build().unwrap(),
        }
    }

    /// Probe URL: the service root (base URL without its `/v1` suffix) plus `health_path`.
    fn probe_url(&self, path: &str) -> String {
        let root = self.base_url.strip_suffix("/v1").unwrap_or(&self.base_url);
        format!("{root}{path}")
    }
}

#[async_trait]
impl RuntimeDriver for RemoteHttpDriver {
    async fn start(&self) -> DriverResult<()> {
        Ok(())
    }
    async fn stop(&self) -> DriverResult<()> {
        Ok(())
    }
    async fn health(&self) -> Health {
        let Some(path) = &self.cfg.health_path else { return Health::Ready };
        let mut req = self.http.get(self.probe_url(path));
        if let Some((k, v)) = self.endpoint().auth_header {
            req = req.header(k, v);
        }
        classify_health(&self.cfg, req.send().await).await
    }
    fn endpoint(&self) -> Endpoint {
        let auth = self.key_env.as_ref().and_then(|e| std::env::var(e).ok()).map(|k| ("authorization".to_string(), format!("Bearer {k}")));
        Endpoint { base_url: self.base_url.clone(), auth_header: auth }
    }
}
