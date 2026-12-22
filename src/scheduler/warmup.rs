//! Warm-up hooks: `warmup = { path, method, body }` is fired (best effort) every time a backend becomes Hot, so the first real
//! request does not pay the engine's lazy initialisation. Failures are only logged; the request holds an in-flight slot so a
//! swap or an idle stop never cuts it short, and it is bounded by `warmup.timeout_s`.
use super::*;
use std::sync::OnceLock;

fn client() -> &'static reqwest::Client {
    static C: OnceLock<reqwest::Client> = OnceLock::new();
    C.get_or_init(|| reqwest::Client::builder().connect_timeout(Duration::from_secs(5)).build().expect("http client"))
}

impl Scheduler {
    /// Fire the warm-up of `b` in the background (no-op without a `warmup` table). Called when a start/unpark succeeded.
    pub(super) fn fire_warmup(self: &Arc<Self>, b: &Arc<Backend>) {
        if b.cfg().warmup.is_none() {
            return;
        }
        let b = b.clone();
        tokio::spawn(async move {
            match run_warmup(&b).await {
                Ok(code) => tracing::info!(model = %b.name, status = code, "warm-up done"),
                Err(e) => tracing::warn!(model = %b.name, "warm-up failed: {e}"),
            }
        });
    }

    /// Run the warm-up of `name` now and wait for it (admin API). Returns the engine's HTTP status.
    pub async fn warmup_now(self: &Arc<Self>, name: &str) -> Result<u16, String> {
        let b = self.backend(name).ok_or_else(|| format!("unknown model {name}"))?;
        run_warmup(&b).await
    }
}

pub(super) async fn run_warmup(b: &Arc<Backend>) -> Result<u16, String> {
    let cfg = b.cfg();
    let w = cfg.warmup.clone().ok_or("model has no warmup")?;
    // Held for the whole request: drain and idle-stop wait for it.
    let Admit::Admitted(_guard) = b.try_admit(false) else { return Err("backend is not hot".into()) };
    let ep = b.driver().endpoint();
    let url = format!("{}{}", crate::gateway::audio::form_tts::origin(&ep.base_url), w.path);
    let method = reqwest::Method::from_bytes(w.method.as_bytes()).map_err(|e| e.to_string())?;
    let mut rb = client().request(method, url).timeout(Duration::from_secs(w.timeout_s.max(1)));
    if let Some((k, v)) = &ep.auth_header {
        rb = rb.header(k, v);
    }
    if let Some(body) = &w.body {
        rb = rb.json(body);
    }
    let resp = rb.send().await.map_err(|e| e.to_string())?;
    let code = resp.status().as_u16();
    // Drain the body (an audio clip, say) so the engine finishes the request it was asked for.
    let _ = resp.bytes().await;
    if (200..300).contains(&code) { Ok(code) } else { Err(format!("engine answered {code}")) }
}
