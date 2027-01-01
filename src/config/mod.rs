//! Config schema (`config.toml`). Parsing is real in Phase 1 so `config.example.toml` stays valid.
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::Path;

mod validate;
mod voice;
mod warnings;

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
    /// Metrics extras: per-key labels and the persisted daily statistics (`[metrics]`).
    #[serde(default)]
    pub metrics: MetricsCfg,
    #[serde(default)]
    pub models: BTreeMap<String, Model>,
    #[serde(default)]
    pub aliases: BTreeMap<String, Alias>,
    /// Runtime key permissions set through `POST /key/update` (API models). Not part of the file: carried over on reload.
    #[serde(skip)]
    pub overlay: crate::apimodels::KeyOverlay,
}

/// `[metrics]`: everything optional. `persist` is read at startup only (listed in `restart_required`).
#[derive(Debug, Clone, Deserialize, PartialEq)]
#[serde(deny_unknown_fields, default)]
pub struct MetricsCfg {
    /// Add `vram_router_key_*` series labelled by API key NAME (never by secret or hash). Off by default: it multiplies
    /// series by the number of keys. Only keys that exist in the config get their own label; at most 256 distinct names
    /// are tracked per process, the rest collapse to `other`; unauthenticated callers are `none`.
    pub per_key_labels: bool,
    /// Persist daily aggregates under `server.state_dir` (`metrics.sqlite`). Unset = on when `server.state_dir` is set.
    pub persist: Option<bool>,
    /// Days of daily statistics kept (older rows are pruned). Clamped to 1..=3650.
    pub retention_days: u32,
    /// How often pending aggregates are written to SQLite (seconds, 1..=3600).
    pub flush_interval_s: u64,
}

impl Default for MetricsCfg {
    fn default() -> Self {
        Self { per_key_labels: false, persist: None, retention_days: 90, flush_interval_s: 30 }
    }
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
    /// Engine stdout/stderr lines kept in memory per backend for `GET /admin/api/models/{name}/logs` (1..=5000).
    #[serde(default = "d_log_ring")]
    pub log_ring_lines: usize,
    /// Also serve `/metrics` on the main listener (default: admin listener only).
    #[serde(default)]
    pub metrics_public: bool,
    /// Unix socket of `vram-router-helper`, default for `driver = "container"` models (ARCHITECTURE §16).
    pub helper_socket: Option<String>,
    /// Env var holding the helper's shared secret (sent as `x-helper-token`).
    pub helper_token_env: Option<String>,
    /// `ffmpeg` binary used by `audio_normalize` (name looked up in `PATH`, or a path).
    #[serde(default = "d_ffmpeg")]
    pub ffmpeg_bin: String,
    /// Hard timeout of one normalization run.
    #[serde(default = "d_ffmpeg_timeout")]
    pub ffmpeg_timeout_s: u64,
    /// Output size cap of one normalization run (the process is killed above it).
    #[serde(default = "d_ffmpeg_max")]
    pub ffmpeg_max_output_bytes: u64,
    /// Directory served read-only at `GET /assets/{file}` (flat: no sub-directories). Unset = the route answers 404.
    pub assets_dir: Option<String>,
    /// Externally reachable base URL of this router, used to build the URLs of served assets handed to engines
    /// (`form_tts` voices). Placeholder example: `http://router.internal:8080`.
    pub public_base_url: Option<String>,
    /// Directory of the dynamic store (API models, key overlays, spend). Default: `state` next to the config file.
    pub state_dir: Option<String>,
    /// Name of the env var holding the master secret that encrypts the API keys of API models at rest. Required when an
    /// admin key exists or the store already holds API models.
    pub secret_key_env: Option<String>,
    /// Total timeout (seconds) of a NON-streaming proxied request: a hung engine must not hold a slot forever. Answered
    /// 504 `upstream_timeout`. Streams keep the per-phase idle timeouts. 0 = no total timeout.
    #[serde(default = "d_request_timeout")]
    pub request_timeout_s: u64,
    /// Time from sending a proxied request (JSON, SSE, buffered audio, compat passthrough) to receiving the response
    /// headers. Exceeded = 504 `upstream_timeout` and the slot is released. 0 = off. Not applied to streamed uploads.
    #[serde(default = "d_header_timeout")]
    pub upstream_header_timeout_s: u64,
    /// `max_tokens` injected into chat/completions requests of local config models when the client sends neither
    /// `max_tokens` nor `max_completion_tokens`. 0 = off.
    #[serde(default = "d_default_max_tokens")]
    pub default_max_tokens: u64,
    /// UNSAFE: allow a non-loopback `admin_listen` without `admin_token_env` (the admin API would be open to the network).
    #[serde(default)]
    pub allow_open_admin: bool,
    /// Per-chunk write deadline of a streamed (SSE) response: a client that stops reading for this long is dropped and its
    /// slot / activity guards are released. 0 = off.
    #[serde(default = "d_stream_write")]
    pub stream_write_timeout_s: u64,
    /// Origins (`scheme://host[:port]`) or bare hosts besides the admin listener's own host that may send mutating admin
    /// requests (and, with no admin token, be addressed in `Host`). Default empty = same host only.
    #[serde(default)]
    pub admin_allowed_origins: Vec<String>,
    /// Body cap of requests that carry no valid API key (open gateway, trusted keyless compat clients). Requests with an
    /// invalid or missing key while keys are configured are refused before the body is read.
    #[serde(default = "d_unauth_body")]
    pub max_unauth_body_bytes: u64,
    /// Time a client has to send the complete request head (also bounds an idle keep-alive connection). 0 = off.
    #[serde(default = "d_header_read")]
    pub header_read_timeout_s: u64,
    /// Non-SSE response bodies (JSON, audio, compat passthrough): max silence between two upstream chunks before the body is
    /// aborted and the admission guards released. 0 = off. The client write deadline is `stream_write_timeout_s`.
    #[serde(default = "d_body_idle")]
    pub body_idle_timeout_s: u64,
    /// Streamed (above `max_retryable_body_bytes`) multipart uploads: max silence between two incoming chunks. 0 = off.
    #[serde(default = "d_upload_idle")]
    pub upload_idle_timeout_s: u64,
    /// Streamed uploads: total time allowed for receiving the whole upload. 0 = off.
    #[serde(default = "d_upload_total")]
    pub upload_total_timeout_s: u64,
    /// `/v1/responses` served by a chat-only engine: cap on the cumulative translated output (text + tool arguments).
    #[serde(default = "d_responses_max")]
    pub responses_max_output_bytes: u64,
    /// Body cap of every JSON route (chat, completions, responses, embeddings, rerank, speech, management). Not subject to
    /// the 64 MiB floor that used to follow `max_retryable_body_bytes`; multipart/audio keep their own limits. Boot-time.
    #[serde(default = "d_json_body")]
    pub max_json_body_bytes: u64,
    /// Body cap of a public-edge request (anything but the multipart transcription upload, which keeps its own limits).
    #[serde(default = "d_edge_body")]
    pub edge_max_body_bytes: u64,
    /// Requests in flight at once per key flagged `public` (unless the key sets its own `max_inflight`). 0 = unlimited.
    #[serde(default = "d_edge_inflight")]
    pub edge_max_inflight_per_key: u32,
    /// An edge request never starts or swaps a model: it uses what is Hot, else 503 `model_not_loaded` (ride semantics).
    #[serde(default = "d_true")]
    pub edge_ride_only: bool,
    /// Hard cap on the length of one WebSocket session (seconds). 0 = unlimited.
    #[serde(default = "d_ws_max_session")]
    pub ws_max_session_s: u64,
    /// Optional dedicated listener for the public edge: serves the gateway routes only and treats EVERY request as an edge
    /// request whatever headers it carries. Startup-only.
    pub edge_listen: Option<String>,
}

impl Server {
    /// Startup check: a non-loopback `admin_listen` needs an admin token. `token_env_value` is the current value of the env
    /// var named by `admin_token_env`. `Ok(true)` = the admin API is open to the network on purpose (`allow_open_admin`).
    pub fn check_admin_exposure(&self, token_env_value: Option<&str>) -> Result<bool, String> {
        let host = self.admin_listen.rsplit_once(':').map(|(h, _)| h).unwrap_or(&self.admin_listen).trim_matches(['[', ']']);
        let loopback = host == "localhost" || host.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback());
        if loopback || token_env_value.is_some_and(|v| !v.is_empty()) {
            return Ok(false);
        }
        if self.allow_open_admin {
            return Ok(true);
        }
        Err(format!(
            "admin_listen = {:?} is not a loopback address and no admin token is configured: set server.admin_token_env to the \
             name of an env var holding a non-empty token (or, UNSAFE, server.allow_open_admin = true)",
            self.admin_listen
        ))
    }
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
    /// May call the management API (`/model/*`, `/key/*`). Admin keys still need `allowed_aliases` for inference.
    #[serde(default)]
    pub admin: bool,
    /// May be used through the public edge (requests marked `X-Edge: public` by the Internet-facing proxy). Every other key is
    /// refused there (403 `key_not_public`). Never combined with `admin` or a `*` alias.
    #[serde(default)]
    pub public: bool,
    /// Most requests (and WebSocket sessions) this key may have in flight at once; over the limit = 429 with `Retry-After`.
    /// Unset = no cap, except that a `public` key gets `server.edge_max_inflight_per_key`. 0 = no cap.
    #[serde(default)]
    pub max_inflight: Option<u32>,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Hardware {
    pub backend: MonitorKind,
    #[serde(default)]
    pub safety_margin_mib: u64,
    #[serde(default)]
    pub ram_safety_margin_mib: u64,
    #[serde(default)]
    /// Deprecated no-op (kept so existing configs parse): reclaiming parked models now depends only on whether the target fits.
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
    /// Test mode (hold the pool): TTL used when the request gives none. Hard maximum is 86400.
    #[serde(default = "d_test_ttl")]
    pub test_mode_default_ttl_s: u64,
    /// While test mode is on, still restart crashed resident/CPU backends (default: they just stay Failed).
    #[serde(default)]
    pub test_mode_restart_crashed: bool,
    /// Default for how long a transaction waits for each `depends_on` entry to report Ready (probe every 250 ms) before
    /// it fails without starting the target. A model's own `dependency_ready_timeout_s` wins.
    #[serde(default = "d_dep_ready")]
    pub dependency_ready_timeout_s: u64,
    /// Hang detection: probe each Hot local backend this often (seconds, 0 = off). Alert only, never restarts anything.
    #[serde(default = "d_probe_interval")]
    pub health_probe_interval_s: u64,
    /// Consecutive failed probes before a Hot backend is flagged `unhealthy`.
    #[serde(default = "d_probe_failures")]
    pub health_probe_failures: u32,
}
fn d_probe_interval() -> u64 {
    15
}
fn d_probe_failures() -> u32 {
    3
}
fn d_test_ttl() -> u64 {
    14_400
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
            test_mode_default_ttl_s: d_test_ttl(),
            test_mode_restart_crashed: false,
            dependency_ready_timeout_s: d_dep_ready(),
            health_probe_interval_s: d_probe_interval(),
            health_probe_failures: d_probe_failures(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Priority {
    #[default]
    Interactive,
    Background,
}

impl Model {
    /// Parallel slots a `ride` request counts against (unset = 1).
    pub fn slots(&self) -> usize {
        self.max_concurrency.unwrap_or(1) as usize
    }
    /// Cap on in-flight ordinary requests: only an explicit non-zero `max_concurrency` limits them.
    /// Slot wait of an ordinary request given `server.request_timeout_s`.
    pub fn queue_wait(&self, request_timeout_s: u64) -> std::time::Duration {
        let s = self.queue_timeout_s.unwrap_or(if request_timeout_s == 0 { 3600 } else { request_timeout_s });
        std::time::Duration::from_secs(s)
    }
    pub fn slot_limit(&self) -> Option<usize> {
        self.max_concurrency.filter(|n| *n > 0).map(|n| n as usize)
    }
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

/// Engine endpoints for a commanded sleep (`driver = "engine_sleep"`, `park = "sleep"`): the router POSTs `sleep` to free the
/// VRAM (the process and its host RAM stay) and `wake` to bring the weights back before the next request.
#[derive(Debug, Clone, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SleepEndpoints {
    #[serde(default = "d_sleep_path")]
    pub sleep: String,
    #[serde(default = "d_wake_path")]
    pub wake: String,
    /// JSON body of the sleep call (default `{}`; a `{"model": NAME}` body sleeps one model only).
    #[serde(default = "d_empty_obj")]
    pub sleep_body: serde_json::Value,
    #[serde(default = "d_empty_obj")]
    pub wake_body: serde_json::Value,
}

impl Default for SleepEndpoints {
    fn default() -> Self {
        Self { sleep: d_sleep_path(), wake: d_wake_path(), sleep_body: d_empty_obj(), wake_body: d_empty_obj() }
    }
}

fn d_sleep_path() -> String {
    "/sleep".into()
}
fn d_wake_path() -> String {
    "/wake".into()
}
fn d_empty_obj() -> serde_json::Value {
    serde_json::json!({})
}

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DriverKind {
    Process,
    CapyFlash,
    CudaCheckpoint,
    /// A process whose engine sleeps and wakes on command (`POST /sleep`, `POST /wake`), see [`SleepEndpoints`].
    EngineSleep,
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
    /// Crash detection that follows the engine, not the wrapper shell: after this many consecutive failed health probes while
    /// the leader process is still alive, a Hot backend is treated as crashed (stopped, `Failed`, resident restart path).
    /// 0 = off (default: hang detection stays alert only). Needs `scheduler.health_probe_interval_s` > 0.
    #[serde(default)]
    pub engine_health_fail_fast: u32,
    pub port: Option<u16>,
    #[serde(default)]
    pub depends_on: Vec<String>,
    /// List this model on `/v1/models` (aliases are always listed). Imported aliases keep their internal targets unlisted.
    #[serde(default = "d_true")]
    pub listed: bool,
    pub health_path: Option<String>,
    /// Optional per-slot stats of the engine (e.g. `/slots`), polled while the model is Hot (local tiers only) and shown in
    /// `/admin/api/status` and as `vram_router_engine_slot*` gauges. Default off. Relative to the engine origin (base URL minus `/v1`).
    #[serde(default)]
    pub slots_stats_path: Option<String>,
    /// Per-request timeout of the HTTP health probe (`health_path`) of every driver, seconds.
    #[serde(default = "d_health_timeout")]
    pub health_timeout_s: u64,
    /// How long a transaction waits for each of this model's `depends_on` entries to be Ready before failing
    /// (`dependency X not healthy after N s`). Unset = `scheduler.dependency_ready_timeout_s` (default 180).
    pub dependency_ready_timeout_s: Option<u64>,
    #[serde(default)]
    pub gpus: Vec<String>,
    #[serde(default)]
    pub reserved_vram_mib: BTreeMap<String, u64>,
    #[serde(default)]
    pub min_free_mib: BTreeMap<String, u64>,
    #[serde(default)]
    pub host_ram_mib: u64,
    /// Additional host RAM a *park* of this model needs beyond what it already holds while awake (I6). For an engine whose
    /// process stays resident while parked (`engine_sleep`), the weights are already counted in the live RAM budget, so
    /// the guard only has to cover the growth: `budget >= park_extra_ram_mib + ram_safety_margin_mib`.
    /// Unset = the original rule `budget >= host_ram_mib + ram_safety_margin_mib`. Only meaningful with `park != stop`.
    #[serde(default)]
    pub park_extra_ram_mib: Option<u64>,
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
    /// Commanded sleep/wake endpoints for `driver = "engine_sleep"` (defaults `/sleep` and `/wake`, empty JSON bodies).
    pub sleep_endpoints: Option<SleepEndpoints>,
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
    /// Free-form `model_info` returned by `GET /model/info` when the model is listed (e.g. `max_input_tokens`).
    #[serde(default)]
    pub model_info: BTreeMap<String, serde_json::Value>,
    /// Parallel request slots. A `ride` alias needs a free one (unset = 1). Ordinary requests are held to it only when it
    /// is set explicitly and is not 0 (unset or 0 = no limit on ordinary requests): see [`Model::slot_limit`].
    #[serde(default)]
    pub max_concurrency: Option<u32>,
    /// How long an ordinary request waits for a free slot of this model when `max_concurrency` holds it (then 503
    /// `slots_full`). Unset = `server.request_timeout_s` (the whole-request budget; 0 there = one hour). `ride` requests keep
    /// their own short wait (the largest spillover `queue_timeout_ms`, default 5 s).
    #[serde(default)]
    pub queue_timeout_s: Option<u64>,
    /// May serve `mode = "ride"` aliases (needs per-request thinking control and >1 slot).
    #[serde(default)]
    pub rideable: bool,
    /// Named request-parameter profiles (e.g. "nothink"); the key differs per engine/template.
    #[serde(default)]
    pub profiles: BTreeMap<String, BTreeMap<String, serde_json::Value>>,
    #[serde(default)]
    pub ttl_idle_s: u64,
    /// Requests admitted through a `ride` alias refresh the idle-TTL clock only when this is set (default off: a model kept
    /// alive solely by ride traffic still parks `ttl_idle_s` after its last direct request).
    #[serde(default)]
    pub ride_refreshes_ttl: bool,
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
    // audio pipeline (ARCHITECTURE "Audio pipeline"); every field is optional and off by default
    /// Budget for the first response byte (headers + first body chunk) of this model when it is tried. 0 = none.
    #[serde(default)]
    pub first_byte_timeout_ms: u64,
    /// A model that answered successfully for an alias within this many seconds is "sticky" for that alias. 0 = off.
    #[serde(default)]
    pub sticky_s: u64,
    /// First-byte budget used instead of `first_byte_timeout_ms` while sticky. 0 = keep `first_byte_timeout_ms`.
    #[serde(default)]
    pub sticky_first_byte_ms: u64,
    /// While sticky, a 503 from this model is retried once on the same model before falling back.
    #[serde(default)]
    pub retry_503_once_when_sticky: bool,
    /// Convert STT input before it reaches this model (buffered uploads only).
    pub audio_normalize: Option<AudioNormalize>,
    /// Missing ffmpeg is not an error: the original audio is sent.
    #[serde(default)]
    pub audio_normalize_optional: bool,
    /// Wait for the response = `base + per_audio * audio_seconds` (headers + first chunk). 0 = none.
    #[serde(default)]
    pub request_timeout_base_s: f64,
    #[serde(default)]
    pub request_timeout_per_audio_s: f64,
    /// As a fallback candidate this model is skipped for audio longer than this many seconds. 0 = no limit.
    #[serde(default)]
    pub fallback_max_audio_s: f64,
    /// Cloud spend guard (tier `remote` only, opt-in): at most this many requests per rolling 24 h. Over the cap the model is
    /// skipped as a fallback candidate and refused as primary (`429 daily_cap_exceeded`). Counted in memory (reset on restart).
    pub daily_request_cap: Option<u64>,
    /// Cloud spend guard: requests with `X-Priority: background` are never sent to this model (primary or fallback).
    #[serde(default)]
    pub block_background: bool,
    /// Wire protocol the gateway speaks to this model: `form_tts` for `/v1/audio/speech`, `chat_only` for `/v1/responses`.
    #[serde(default)]
    pub api: ModelApi,
    pub form_tts: Option<FormTts>,
    /// Request fired (best effort) every time the backend becomes Hot.
    pub warmup: Option<Warmup>,
    /// Headers added to every response this model produces (never replacing content headers).
    #[serde(default)]
    pub response_headers: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AudioNormalize {
    /// WAV, 16 kHz, mono, signed 16-bit.
    Wav16kMono,
}

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum ModelApi {
    #[default]
    Openai,
    /// Non-OpenAI TTS engine: `/v1/audio/speech` JSON is converted to a form POST.
    FormTts,
    /// Engine without `/v1/responses`: the gateway translates Responses requests to chat/completions and back
    /// (`gateway/responses.rs`). Everything else behaves as `openai`.
    ChatOnly,
}

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum FormEncoding {
    #[default]
    Urlencoded,
    Multipart,
}

/// Form-POST TTS engine (`api = "form_tts"`). `path` is resolved against the engine origin (`base_url` without its `/v1`).
#[derive(Debug, Clone, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct FormTts {
    pub path: String,
    #[serde(default = "d_text_field")]
    pub text_field: String,
    #[serde(default = "d_voice_field")]
    pub voice_field: String,
    /// Optional form field receiving the OpenAI `speed`.
    pub speed_field: Option<String>,
    /// Content type given to the response when the engine sends none or `application/octet-stream`.
    pub content_type: Option<String>,
    #[serde(default)]
    pub encoding: FormEncoding,
    /// Voice name -> reference file served by `GET /assets/{file}` (or an absolute `http(s)://` URL).
    #[serde(default)]
    pub voices: BTreeMap<String, String>,
    /// Key of `voices` used when the requested voice is not mapped. Without it an unmapped voice is a 400 (see `allow_raw_voice`).
    pub default_voice: Option<String>,
    /// Allow a requested voice that is not a key of `voices` to reach the engine unchanged (engine-native voice names).
    /// Values that look like a URL or a path (`://`, leading `/`, `..`) are refused either way. Default false: an unmapped
    /// voice is a 400 `unknown_voice` (or answered by `default_voice` when one is set).
    #[serde(default)]
    pub allow_raw_voice: bool,
    /// Constant extra form fields.
    #[serde(default)]
    pub extra_fields: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Warmup {
    /// Resolved against the engine origin (`base_url` without its `/v1`).
    pub path: String,
    #[serde(default = "d_post")]
    pub method: String,
    pub body: Option<serde_json::Value>,
    #[serde(default = "d_warm_timeout")]
    pub timeout_s: u64,
}

/// Per-alias request shaping next to `defaults`, flattened into every alias strategy.
#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct AliasIo {
    /// Forced values: replace whatever the client sent (JSON bodies and multipart form fields).
    #[serde(default)]
    pub overrides: BTreeMap<String, serde_json::Value>,
    /// String fields concatenated after the client's value (a single space joins two non-empty values).
    #[serde(default)]
    pub appends: BTreeMap<String, String>,
    /// Added to every response of this alias (never replacing content headers).
    #[serde(default)]
    pub response_headers: BTreeMap<String, String>,
    /// Free-form `model_info` returned by `GET /model/info` (e.g. `max_input_tokens`, `context_window`).
    #[serde(default)]
    pub model_info: BTreeMap<String, serde_json::Value>,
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
        /// `mode = "ride"`: model that serves a request with image input when the model it would ride has no `vision`
        /// capability (default: `fallback`). That request is a normal, swapping one.
        #[serde(default)]
        vision_target: Option<String>,
        /// Bound for the swap of such a redirected request: if the model in the way still has work in flight after this many
        /// ms, the request gets 503 `backend_busy` + `Retry-After` instead of waiting for `scheduler.drain_timeout_s`.
        #[serde(default)]
        swap_wait_ms: Option<u64>,
        #[serde(default)]
        defaults: BTreeMap<String, serde_json::Value>,
        #[serde(flatten, default)]
        io: AliasIo,
    },
    Affinity {
        candidates: Vec<String>,
        preferred: String,
        #[serde(default)]
        defaults: BTreeMap<String, serde_json::Value>,
        #[serde(flatten, default)]
        io: AliasIo,
    },
    Pinned {
        target: String,
        /// Tried in order when the target is suppressed/evicted/Failed or fails before producing output.
        #[serde(default)]
        fallbacks: Vec<String>,
        #[serde(default)]
        defaults: BTreeMap<String, serde_json::Value>,
        #[serde(flatten, default)]
        io: AliasIo,
    },
    Spillover {
        primary: String,
        overflow_target: String,
        overflow_context_tokens: Option<u64>,
        queue_timeout_ms: Option<u64>,
        #[serde(default)]
        defaults: BTreeMap<String, serde_json::Value>,
        #[serde(flatten, default)]
        io: AliasIo,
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

fn d_stream_write() -> u64 {
    60
}
fn d_unauth_body() -> u64 {
    16 * 1024 * 1024
}
fn d_body_idle() -> u64 {
    120
}
fn d_upload_idle() -> u64 {
    60
}
fn d_upload_total() -> u64 {
    1800
}
fn d_responses_max() -> u64 {
    16 * 1024 * 1024
}
fn d_json_body() -> u64 {
    8 * 1024 * 1024
}
fn d_edge_body() -> u64 {
    2 * 1024 * 1024
}
fn d_edge_inflight() -> u32 {
    8
}
fn d_ws_max_session() -> u64 {
    3600
}
fn d_header_read() -> u64 {
    30
}
fn d_header_timeout() -> u64 {
    300
}
fn d_request_timeout() -> u64 {
    900
}
fn d_default_max_tokens() -> u64 {
    32768
}
fn d_traffic() -> usize {
    500
}
fn d_log_ring() -> usize {
    crate::logring::DEFAULT_LINES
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
fn d_ffmpeg() -> String {
    "ffmpeg".into()
}
fn d_ffmpeg_timeout() -> u64 {
    60
}
fn d_ffmpeg_max() -> u64 {
    512 * 1024 * 1024
}
fn d_text_field() -> String {
    "text".into()
}
fn d_voice_field() -> String {
    "voice_url".into()
}
fn d_post() -> String {
    "POST".into()
}
fn d_warm_timeout() -> u64 {
    30
}
fn d_dep_ready() -> u64 {
    180
}
fn d_health_timeout() -> u64 {
    5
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

    #[test]
    fn non_finite_voice_timeouts_are_rejected() {
        for bad in [f64::INFINITY, f64::NAN, -1.0] {
            let mut cfg = Config::parse(include_str!("../../config.example.toml")).unwrap();
            cfg.models.get_mut("whisper-cpp").unwrap().request_timeout_base_s = bad;
            let mut e = Vec::new();
            cfg.validate_voice(&mut e);
            assert!(!e.is_empty(), "{bad} must be rejected");
        }
    }
}
