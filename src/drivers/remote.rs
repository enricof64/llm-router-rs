use super::*;
use crate::config::Model;

/// External OpenAI-compatible API. Always "Hot"; API key comes from an env var, never from the config file.
pub struct RemoteHttpDriver {
    base_url: String,
    key_env: Option<String>,
}

impl RemoteHttpDriver {
    pub fn new(_name: &str, m: &Model) -> Self {
        Self { base_url: m.base_url.clone().unwrap_or_default().trim_end_matches('/').to_string(), key_env: m.api_key_env.clone() }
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
        Health::Ready
    }
    fn endpoint(&self) -> Endpoint {
        let auth = self.key_env.as_ref().and_then(|e| std::env::var(e).ok()).map(|k| ("authorization".to_string(), format!("Bearer {k}")));
        Endpoint { base_url: self.base_url.clone(), auth_header: auth }
    }
}
