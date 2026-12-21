//! Config schema (`config.toml`). Parsing is real in Phase 1 so `config.example.toml` stays valid.
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::Path;

mod validate;

pub mod diff;
pub mod files;
pub mod handle;
pub use handle::ConfigHandle;

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    pub server: Server,
    pub hardware: Hardware,
    #[serde(default)]
    pub scheduler: SchedulerCfg,
    #[serde(default)]
    pub models: BTreeMap<String, Model>,
    #[serde(default)]
    pub aliases: BTreeMap<String, Alias>,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Server {
    pub listen: String,
    pub admin_listen: String,
    /// llama-swap-compatible listener (default :8080 alias); auth configurable until scripts migrate.
    pub compat_listen: Option<String>,
    #[serde(default)]
    pub compat_auth: CompatAuth,
    /// Bodies up to this size are buffered so fallback/retry can replay them.
    #[serde(default = "d_retry_body")]
    pub max_retryable_body_bytes: u64,
    /// SSE comment frame (`: keepalive`) cadence while a streamed request waits for a swap/start/slot (ARCHITECTURE §19 rule 4).
    #[serde(default = "d_keepalive_ms")]
    pub keepalive_interval_ms: u64,
    /// A stream that receives nothing from the upstream for this long is closed with an error event (per-phase, not a total timeout).
    #[serde(default = "d_stream_idle")]
    pub stream_idle_timeout_s: u64,
    /// WebSocket sessions (`/v1/realtime`, `/v1/audio/stream`) with no frame in either direction for this long are closed;
    /// a ping goes out at half of it to keep the connection alive.
    #[serde(default = "d_ws_idle")]
    pub ws_idle_timeout_s: u64,
    /// Hard cap for a pure-streaming multipart upload (above `max_retryable_body_bytes`). Default 2 GiB.
    #[serde(default = "d_max_upload")]
    pub max_upload_bytes: u64,
    #[serde(default = "d_log")]
    pub log_level: String,
    #[serde(default = "d_drain")]
    pub shutdown_drain_s: u64,
    /// Timestamped `<file>.bak-<ms>` copies kept by the config API (apply/rollback); older ones are deleted.
    #[serde(default = "d_backups")]
    pub config_backups_keep: usize,
    #[serde(default)]
    pub api_keys: Vec<ApiKey>,
    /// Name of an env var holding the admin bearer token. When set and non-empty, `/admin/*` requires it.
    pub admin_token_env: Option<String>,
    /// How many finished-request summaries the in-memory traffic ring keeps (no prompt/response content).
    #[serde(default = "d_traffic")]
    pub traffic_buffer: usize,
    /// Also serve `/metrics` on the main listener (default: admin listener only).
    #[serde(default)]
    pub metrics_public: bool,
    /// Unix socket of `vram-router-helper`, default for `driver = "container"` models (ARCHITECTURE §16).
    pub helper_socket: Option<String>,
    /// Env var holding the helper's shared secret (sent as `x-helper-token`).
    pub helper_token_env: Option<String>,
}

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum CompatAuth {
    #[default]
    None,
    Bearer,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct ApiKey {
    pub name: String,
    /// Plaintext key read from this env var, or...
    pub key_env: Option<String>,
    /// ...sha256 (hex) of the key, so existing LiteLLM virtual keys can be imported without plaintext.
    pub key_sha256: Option<String>,
    #[serde(default)]
    pub allowed_aliases: Vec<String>,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Hardware {
    pub backend: MonitorKind,
    #[serde(default)]
    pub safety_margin_mib: u64,
    #[serde(default)]
    pub ram_safety_margin_mib: u64,
    #[serde(default)]
    pub ram_evict_threshold_mib: u64,
    #[serde(default)]
    pub gpus: Vec<GpuCfg>,
}

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MonitorKind {
    Nvml,
    Mock,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct GpuCfg {
    pub id: String,
    pub uuid: String,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct SchedulerCfg {
    #[serde(default = "d_ready")]
    pub swap_ready_timeout_s: u64,
    #[serde(default = "d_drain_sw")]
    pub drain_timeout_s: u64,
    #[serde(default = "d_bg")]
    pub background_max_wait_s: u64,
    /// After parking victims, wait up to this long for VRAM to actually be released (engines take ~2 s).
    #[serde(default = "d_vram_wait")]
    pub vram_wait_s: u64,
    /// Base delay before restarting a crashed resident (doubles per attempt, 5 attempts).
    #[serde(default = "d_backoff")]
    pub restart_backoff_ms: u64,
    /// Period of the housekeeping task (idle TTL parking + home-model restore).
    #[serde(default = "d_housekeeping")]
    pub housekeeping_ms: u64,
    #[serde(default = "d_idle")]
    pub idle_window_s: u64,
    #[serde(default)]
    pub default_park: Park,
    /// Model restored when the pool is empty (replaces the external watchdog).
    pub home_model: Option<String>,
    /// Residents/models restored in this order, each waiting for Ready before the next.
    #[serde(default)]
    pub restore_order: Vec<String>,
}
impl Default for SchedulerCfg {
    fn default() -> Self {
        Self {
            swap_ready_timeout_s: d_ready(),
            drain_timeout_s: d_drain_sw(),
            background_max_wait_s: d_bg(),
            vram_wait_s: d_vram_wait(),
            restart_backoff_ms: d_backoff(),
            housekeeping_ms: d_housekeeping(),
            idle_window_s: d_idle(),
            default_park: Park::Unload,
            home_model: None,
            restore_order: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Priority {
    #[default]
    Interactive,
    Background,
}

impl Priority {
    /// Stable lowercase name used in metrics and logs.
    pub fn label(self) -> &'static str {
        match self {
            Priority::Interactive => "interactive",
            Priority::Background => "background",
        }
    }
}

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum ActiveMode {
    #[default]
    Hot,
    Ride,
}

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum Park {
    Sleep,
    #[default]
    Unload,
    Checkpoint,
    Stop,
}

#[derive(Debug, Clone, Copy, Deserialize, serde::Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Tier {
    GpuResident,
    AlwaysOnCpu,
    GpuExclusive,
    Remote,
}

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DriverKind {
    Process,
    CapyFlash,
    CudaCheckpoint,
    RemoteHttp,
    /// Backend living in another container, started/stopped through the host helper.
    Container,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Model {
    pub tier: Tier,
    pub driver: DriverKind,
    #[serde(default)]
    pub capabilities: Vec<String>,
    pub upstream_model: String,
    // local processes
    pub command: Option<String>,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    pub port: Option<u16>,
    #[serde(default)]
    pub depends_on: Vec<String>,
    /// List this model on `/v1/models` (aliases are always listed). Imported aliases keep their internal targets unlisted.
    #[serde(default = "d_true")]
    pub listed: bool,
    pub health_path: Option<String>,
    #[serde(default)]
    pub gpus: Vec<String>,
    #[serde(default)]
    pub reserved_vram_mib: BTreeMap<String, u64>,
    #[serde(default)]
    pub min_free_mib: BTreeMap<String, u64>,
    #[serde(default)]
    pub host_ram_mib: u64,
    #[serde(default)]
    pub autostart: bool,
    #[serde(default = "d_model_ready")]
    pub ready_timeout_s: u64,
    pub park: Option<Park>,
    /// Ready only when the health body contains these JSON fields (basalt: {loaded: true}).
    pub ready_json: Option<BTreeMap<String, serde_json::Value>>,
    /// Health body fields meaning "process alive, weights unloaded from VRAM" (capy-flash after `POST /unload`).
    pub unloaded_json: Option<BTreeMap<String, serde_json::Value>>,
    /// Health body fields meaning "engine put itself to sleep" (VRAM freed, host RAM kept; it wakes on the next request).
    pub sleeping_json: Option<BTreeMap<String, serde_json::Value>>,
    /// Idle seconds after which an engine-managed sleep starts; substituted for `{sleep_idle_s}` in `args`/`env`.
    #[serde(default)]
    pub sleep_idle_s: u64,
    /// Park strategies other than `stop` are used for this model only when this is true. Set it after a measured spike
    /// (ARCHITECTURE §17.3): until then every eviction stops the model, with a warning if a park strategy was configured.
    #[serde(default)]
    pub park_verified: bool,
    /// `cuda-checkpoint` binary for `driver = "cuda_checkpoint"` (name looked up in `PATH`, or a path). Default `cuda-checkpoint`.
    pub checkpoint_bin: Option<String>,
    /// Timeout of every park/unpark driver call (unload, checkpoint, restore, `cuda-checkpoint` invocations) and the
    /// time a busy engine (HTTP 409) is retried before the router falls back to `stop`.
    #[serde(default = "d_park_timeout")]
    pub park_timeout_s: u64,
    /// Later feature: on-demand CPU copy used when this resident's GPU is taken.
    pub cpu_fallback: Option<String>,
    /// Parallel request slots; a `ride` alias needs a free one.
    #[serde(default = "d_one")]
    pub max_concurrency: u32,
    /// May serve `mode = "ride"` aliases (needs per-request thinking control and >1 slot).
    #[serde(default)]
    pub rideable: bool,
    /// Named request-parameter profiles (e.g. "nothink"); the key differs per engine/template.
    #[serde(default)]
    pub profiles: BTreeMap<String, BTreeMap<String, serde_json::Value>>,
    #[serde(default)]
    pub ttl_idle_s: u64,
    #[serde(default)]
    pub evict_all: bool,
    #[serde(default)]
    pub allow_evict_resident: bool,
    // remote
    pub base_url: Option<String>,
    pub api_key_env: Option<String>,
    // container driver
    /// Alias in the helper's allow-list (`[containers.<alias>]`).
    pub container: Option<String>,
    /// Overrides `server.helper_socket` for this model.
    pub helper_socket: Option<String>,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
#[serde(tag = "strategy", rename_all = "snake_case")]
pub enum Alias {
    Active {
        fallback: String,
        /// "hot" (default): resolve to whatever is hot. "ride": additionally require a free slot, never swap.
        #[serde(default)]
        mode: ActiveMode,
        defaults_profile: Option<String>,
        #[serde(default)]
        defaults: BTreeMap<String, serde_json::Value>,
    },
    Affinity {
        candidates: Vec<String>,
        preferred: String,
        #[serde(default)]
        defaults: BTreeMap<String, serde_json::Value>,
    },
    Pinned {
        target: String,
        /// Tried in order when the target is suppressed/evicted/Failed or fails before producing output.
        #[serde(default)]
        fallbacks: Vec<String>,
        #[serde(default)]
        defaults: BTreeMap<String, serde_json::Value>,
    },
    Spillover {
        primary: String,
        overflow_target: String,
        overflow_context_tokens: Option<u64>,
        queue_timeout_ms: Option<u64>,
        #[serde(default)]
        defaults: BTreeMap<String, serde_json::Value>,
    },
}

impl Config {
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(path)?;
        let cfg = Self::parse(&text)?;
        let errs = cfg.validate();
        if !errs.is_empty() {
            anyhow::bail!("invalid config:\n  {}", errs.join("\n  "));
        }
        for w in cfg.warnings() {
            tracing::warn!("config: {w}");
        }
        Ok(cfg)
    }

    pub fn parse(text: &str) -> anyhow::Result<Self> {
        Ok(toml::from_str(text)?)
    }
}

fn d_traffic() -> usize {
    500
}
fn d_ws_idle() -> u64 {
    300
}
fn d_max_upload() -> u64 {
    2 * 1024 * 1024 * 1024
}
fn d_backups() -> usize {
    20
}
fn d_log() -> String {
    "info".into()
}
fn d_drain() -> u64 {
    60
}
fn d_ready() -> u64 {
    300
}
fn d_drain_sw() -> u64 {
    120
}
fn d_bg() -> u64 {
    600
}
fn d_idle() -> u64 {
    5
}
fn d_backoff() -> u64 {
    1000
}
fn d_housekeeping() -> u64 {
    1000
}
fn d_vram_wait() -> u64 {
    15
}
fn d_true() -> bool {
    true
}
fn d_one() -> u32 {
    1
}
fn d_keepalive_ms() -> u64 {
    10_000
}
fn d_stream_idle() -> u64 {
    120
}
fn d_retry_body() -> u64 {
    25 * 1024 * 1024
}
fn d_park_timeout() -> u64 {
    30
}
fn d_model_ready() -> u64 {
    120
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn example_config_parses() {
        let cfg = Config::parse(include_str!("../../config.example.toml")).expect("example must parse");
        for m in ["qwen4-35b", "qwen3-8-27b", "mistral-5-nano", "whisper-cpp", "chatterbox", "embedder", "reranker", "openrouter"] {
            assert!(cfg.models.contains_key(m), "missing model {m}");
        }
        for a in ["local-hot", "coding", "deep-think", "smart-auto"] {
            assert!(cfg.aliases.contains_key(a), "missing alias {a}");
        }
    }
}
