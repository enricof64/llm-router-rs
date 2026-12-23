//! Host-side helper (ARCHITECTURE §16): lets the router start/stop/inspect a fixed set of *other* containers
//! without ever mounting the Docker socket into the router.
//!
//! Security model: a Unix socket with mode 0660 (and an optional group) plus an optional shared-secret header.
//! Only aliases listed in the allow-list exist; each maps to one container name that was validated at load time.
//! The docker CLI is invoked with fixed argument arrays (`std::process::Command`), never through a shell.
pub mod client;

use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::routing::get;
use axum::{Json, Router};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum Verb {
    Status,
    Start,
    Stop,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContainerRule {
    /// Docker container name (validated: `[A-Za-z0-9][A-Za-z0-9_.-]*`).
    pub name: String,
    #[serde(default = "all_verbs")]
    pub verbs: Vec<Verb>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HelperConfig {
    /// Socket path (the `--socket` CLI flag overrides it).
    pub socket: Option<String>,
    /// Group that owns the socket file (mode is always 0660). Without it the socket keeps the process's group.
    pub socket_group: Option<String>,
    /// Env var holding the shared secret expected in `x-helper-token`. Unset/empty env var with this option set = refuse to start.
    pub token_env: Option<String>,
    #[serde(default = "d_docker")]
    pub docker_bin: String,
    #[serde(default = "d_stop_default")]
    pub default_stop_timeout_s: u64,
    #[serde(default = "d_stop_max")]
    pub max_stop_timeout_s: u64,
    #[serde(default)]
    pub containers: BTreeMap<String, ContainerRule>,
}

fn all_verbs() -> Vec<Verb> {
    vec![Verb::Status, Verb::Start, Verb::Stop]
}
fn d_docker() -> String {
    "docker".into()
}
fn d_stop_default() -> u64 {
    30
}
fn d_stop_max() -> u64 {
    60
}

fn valid_name(n: &str) -> bool {
    let mut c = n.chars();
    matches!(c.next(), Some(f) if f.is_ascii_alphanumeric()) && c.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'))
}

impl HelperConfig {
    pub fn parse(text: &str) -> anyhow::Result<Self> {
        let cfg: Self = toml::from_str(text)?;
        for (alias, rule) in &cfg.containers {
            anyhow::ensure!(valid_name(alias), "alias {alias:?} contains characters outside [A-Za-z0-9_.-]");
            anyhow::ensure!(valid_name(&rule.name), "container name {:?} (alias {alias}) is not a plain docker name", rule.name);
        }
        anyhow::ensure!(cfg.default_stop_timeout_s <= cfg.max_stop_timeout_s, "default_stop_timeout_s exceeds max_stop_timeout_s");
        Ok(cfg)
    }
}

pub struct HelperState {
    cfg: HelperConfig,
    token: Option<String>,
    /// One lock per docker container: `start` and `stop` run one at a time, so a start that outlived its caller's deadline
    /// cannot complete after a later stop and leave the container running.
    locks: std::sync::Mutex<std::collections::HashMap<String, Arc<tokio::sync::Mutex<()>>>>,
}

impl HelperState {
    pub fn new(cfg: HelperConfig, token: Option<String>) -> Arc<Self> {
        Arc::new(Self { cfg, token: token.filter(|t| !t.is_empty()), locks: Default::default() })
    }
}

type Reply = (StatusCode, Json<serde_json::Value>);

fn err(code: StatusCode, msg: impl Into<String>) -> Reply {
    (code, Json(serde_json::json!({"error": msg.into()})))
}

pub fn router(st: Arc<HelperState>) -> Router {
    Router::new()
        .route("/v1/containers/{alias}", get(status))
        .route("/v1/containers/{alias}/start", axum::routing::post(start))
        .route("/v1/containers/{alias}/stop", axum::routing::post(stop))
        .with_state(st)
}

fn authorize(st: &HelperState, h: &HeaderMap) -> Result<(), Reply> {
    let Some(want) = &st.token else { return Ok(()) };
    let got = h.get("x-helper-token").and_then(|v| v.to_str().ok()).unwrap_or("");
    // constant-time compare (length leak is acceptable for a shared secret of fixed length)
    let ok = got.len() == want.len() && got.bytes().zip(want.bytes()).fold(0u8, |a, (x, y)| a | (x ^ y)) == 0;
    if ok { Ok(()) } else { Err(err(StatusCode::UNAUTHORIZED, "bad or missing x-helper-token")) }
}

/// Look up alias + verb. Anything not in the allow-list is a 404 (no hint about what exists).
fn lookup<'a>(st: &'a HelperState, alias: &str, verb: Verb) -> Result<&'a ContainerRule, Reply> {
    match st.cfg.containers.get(alias) {
        Some(r) if r.verbs.contains(&verb) => Ok(r),
        _ => Err(err(StatusCode::NOT_FOUND, "not found")),
    }
}

/// Bound for the quick docker verbs (`inspect`, `start`); `stop` adds its own `-t` seconds on top.
const DOCKER_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

/// Run the docker CLI with a fixed argv. Returns stdout on success, stderr text on failure. A hung daemon cannot pile up
/// blocked threads: the call is async, bounded by `timeout`, and the child is killed when the future is dropped.
async fn docker(bin: &str, args: Vec<String>, timeout: std::time::Duration) -> Result<String, String> {
    let child = tokio::process::Command::new(bin)
        .args(&args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| format!("spawn {bin}: {e}"))?;
    let out = tokio::time::timeout(timeout, child.wait_with_output())
        .await
        .map_err(|_| format!("{bin} timed out after {}s", timeout.as_secs_f32()))?
        .map_err(|e| format!("{bin}: {e}"))?;
    if out.status.success() {
        Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).trim().to_string())
    }
}

impl HelperState {
    fn lock_for(&self, container: &str) -> Arc<tokio::sync::Mutex<()>> {
        self.locks.lock().unwrap_or_else(|e| e.into_inner()).entry(container.to_string()).or_default().clone()
    }
}

/// Run a lifecycle operation (`start`/`stop`) serialized per container. It runs in its own task: when the caller gives up
/// (client deadline, dropped connection) the operation still runs to its end *while holding the lock*, so the next operation on
/// that container starts only after it finished and always sees (and overrides) its outcome.
async fn serialized<F, Fut>(st: &Arc<HelperState>, container: &str, op: F) -> Result<Json<serde_json::Value>, Reply>
where
    F: FnOnce() -> Fut + Send + 'static,
    Fut: std::future::Future<Output = Result<Json<serde_json::Value>, Reply>> + Send + 'static,
{
    let lock = st.lock_for(container);
    let h = tokio::spawn(async move {
        let _g = lock.lock_owned().await;
        op().await
    });
    h.await.unwrap_or_else(|e| Err(err(StatusCode::INTERNAL_SERVER_ERROR, format!("operation task failed: {e}"))))
}

/// `docker inspect` mapped to `{status, health}`. Format output is `<status>|<health or empty>`.
async fn inspect(st: &HelperState, alias: &str, rule: &ContainerRule) -> Result<serde_json::Value, Reply> {
    let args = vec![
        "inspect".to_string(),
        "--format".into(),
        "{{.State.Status}}|{{if .State.Health}}{{.State.Health.Status}}{{end}}".into(),
        rule.name.clone(),
    ];
    let out =
        docker(&st.cfg.docker_bin, args, DOCKER_TIMEOUT).await.map_err(|e| err(StatusCode::BAD_GATEWAY, format!("inspect failed: {e}")))?;
    let (s, h) = out.split_once('|').unwrap_or((out.as_str(), ""));
    let status = match s {
        "running" | "exited" | "restarting" | "created" | "paused" | "removing" | "dead" => s,
        _ => "unknown",
    };
    let health = match h {
        "healthy" | "unhealthy" | "starting" => serde_json::Value::String(h.into()),
        _ => serde_json::Value::Null,
    };
    Ok(serde_json::json!({"alias": alias, "status": status, "health": health}))
}

async fn status(State(st): State<Arc<HelperState>>, h: HeaderMap, Path(alias): Path<String>) -> Result<Json<serde_json::Value>, Reply> {
    authorize(&st, &h)?;
    let rule = lookup(&st, &alias, Verb::Status)?;
    tracing::info!(%alias, container = %rule.name, "status");
    inspect(&st, &alias, rule).await.map(Json)
}

async fn start(State(st): State<Arc<HelperState>>, h: HeaderMap, Path(alias): Path<String>) -> Result<Json<serde_json::Value>, Reply> {
    authorize(&st, &h)?;
    let rule = lookup(&st, &alias, Verb::Start)?;
    tracing::info!(%alias, container = %rule.name, "start");
    // `docker start` on a running container succeeds, so the verb is idempotent.
    let (st2, rule2) = (st.clone(), rule.clone());
    serialized(&st, &rule.name, move || async move {
        docker(&st2.cfg.docker_bin, vec!["start".into(), rule2.name.clone()], DOCKER_TIMEOUT)
            .await
            .map_err(|e| err(StatusCode::BAD_GATEWAY, format!("start failed: {e}")))?;
        inspect(&st2, &alias, &rule2).await.map(Json)
    })
    .await
}

#[derive(Deserialize)]
struct StopQ {
    timeout: Option<String>,
}

async fn stop(
    State(st): State<Arc<HelperState>>,
    h: HeaderMap,
    Path(alias): Path<String>,
    Query(q): Query<StopQ>,
) -> Result<Json<serde_json::Value>, Reply> {
    authorize(&st, &h)?;
    let rule = lookup(&st, &alias, Verb::Stop)?;
    let secs = match q.timeout {
        None => st.cfg.default_stop_timeout_s,
        Some(t) => t.parse::<u64>().map_err(|_| err(StatusCode::BAD_REQUEST, "timeout must be a non-negative integer"))?,
    }
    .min(st.cfg.max_stop_timeout_s);
    tracing::info!(%alias, container = %rule.name, timeout_s = secs, "stop");
    let (st2, rule2) = (st.clone(), rule.clone());
    serialized(&st, &rule.name, move || async move {
        docker(
            &st2.cfg.docker_bin,
            vec!["stop".into(), "-t".into(), secs.to_string(), rule2.name.clone()],
            DOCKER_TIMEOUT + std::time::Duration::from_secs(secs),
        )
        .await
        .map_err(|e| err(StatusCode::BAD_GATEWAY, format!("stop failed: {e}")))?;
        inspect(&st2, &alias, &rule2).await.map(Json)
    })
    .await
}

/// Bind the socket without ever exposing it with wider permissions than the final 0660: it is created inside a
/// private 0700 directory next to the target (unreachable by anyone else), chmod/chown-ed there, then renamed into place.
pub fn bind(path: &std::path::Path, group: Option<&str>) -> anyhow::Result<tokio::net::UnixListener> {
    use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(std::path::Path::new("."));
    let tmp_dir = parent.join(format!(".vrh-bind-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::DirBuilder::new().mode(0o700).create(&tmp_dir)?;
    let result = (|| -> anyhow::Result<tokio::net::UnixListener> {
        let tmp_sock = tmp_dir.join("s");
        let l = tokio::net::UnixListener::bind(&tmp_sock)?;
        std::fs::set_permissions(&tmp_sock, std::fs::Permissions::from_mode(0o660))?;
        if let Some(g) = group {
            let gr = nix::unistd::Group::from_name(g)?.ok_or_else(|| anyhow::anyhow!("unknown group {g}"))?;
            nix::unistd::chown(&tmp_sock, None, Some(gr.gid))?;
        }
        std::fs::rename(&tmp_sock, path)?; // atomically replaces a stale socket file
        Ok(l)
    })();
    let _ = std::fs::remove_dir_all(&tmp_dir);
    result
}

pub async fn serve(st: Arc<HelperState>, listener: tokio::net::UnixListener) -> std::io::Result<()> {
    axum::serve(listener, router(st)).await
}

/// Serve until `shutdown` resolves, finish in-flight requests, then remove the socket file.
pub async fn serve_until(
    st: Arc<HelperState>,
    listener: tokio::net::UnixListener,
    socket: &std::path::Path,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    let r = axum::serve(listener, router(st)).with_graceful_shutdown(shutdown).await;
    let _ = std::fs::remove_file(socket);
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    /// Audit-2 #16: a hung docker CLI is cut by the timeout instead of blocking forever.
    #[tokio::test]
    async fn docker_call_times_out() {
        let t = Instant::now();
        let e = docker("sleep", vec!["30".into()], Duration::from_millis(300)).await.unwrap_err();
        assert!(e.contains("timed out"), "{e}");
        assert!(t.elapsed() < Duration::from_secs(5));
        assert_eq!(docker("echo", vec!["hi".into()], Duration::from_secs(5)).await.unwrap(), "hi");
    }
}
