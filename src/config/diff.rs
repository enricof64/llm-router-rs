//! Structured diff between two configs (ARCHITECTURE §18): what a reload would add/remove/change, and which changes only
//! take effect after a restart of the router itself.
use super::{Config, Model};
use serde::Serialize;

/// One changed model: which fields differ and whether any of them is a launch-time field (a running backend then
/// becomes `config_stale` instead of being touched).
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ModelChange {
    pub name: String,
    pub fields: Vec<String>,
    pub launch: bool,
}

#[derive(Debug, Clone, Default, Serialize, PartialEq, Eq)]
pub struct ConfigDiff {
    pub models_added: Vec<String>,
    pub models_removed: Vec<String>,
    pub models_changed: Vec<ModelChange>,
    pub aliases_added: Vec<String>,
    pub aliases_removed: Vec<String>,
    pub aliases_changed: Vec<String>,
    /// Changed `scheduler.*` keys (all applied immediately except those listed in `restart_required`).
    pub scheduler_changed: Vec<String>,
    /// Changed `server.*` keys.
    pub server_changed: Vec<String>,
    pub hardware_changed: Vec<String>,
}

impl ConfigDiff {
    pub fn is_empty(&self) -> bool {
        *self == ConfigDiff::default()
    }

    /// One-line human summary (names and field names only, never values): used by the audit log and the event ring.
    pub fn summary(&self) -> String {
        fn list(tag: &str, plus: &[String], minus: &[String], changed: Vec<String>, out: &mut Vec<String>) {
            let mut parts: Vec<String> = Vec::new();
            if !plus.is_empty() {
                parts.push(format!("+{}", plus.join(",")));
            }
            if !minus.is_empty() {
                parts.push(format!("-{}", minus.join(",")));
            }
            if !changed.is_empty() {
                parts.push(format!("~{}", changed.join(",")));
            }
            if !parts.is_empty() {
                out.push(format!("{tag} {}", parts.join(" ")));
            }
        }
        let mut out = Vec::new();
        let mc = self.models_changed.iter().map(|m| format!("{}({})", m.name, m.fields.join("/"))).collect();
        list("models", &self.models_added, &self.models_removed, mc, &mut out);
        list("aliases", &self.aliases_added, &self.aliases_removed, self.aliases_changed.clone(), &mut out);
        for (tag, v) in [("scheduler", &self.scheduler_changed), ("server", &self.server_changed), ("hardware", &self.hardware_changed)] {
            if !v.is_empty() {
                out.push(format!("{tag} ~{}", v.join(",")));
            }
        }
        if out.is_empty() { "no changes".into() } else { out.join("; ") }
    }
}

/// Fields that define how a backend process is launched or what it holds while running. Changing one of them never
/// touches a running backend: it is marked `config_stale` and picks the change up at its next start.
pub const LAUNCH_FIELDS: &[&str] = &[
    "tier",
    "driver",
    "upstream_model",
    "command",
    "args",
    "env",
    "port",
    "gpus",
    "reserved_vram_mib",
    "min_free_mib",
    "host_ram_mib",
    "health_path",
    "health_timeout_s",
    "ready_json",
    "base_url",
    "api_key_env",
    // park/container driver inputs: read by the driver, so a running backend keeps its own copy
    "unloaded_json",
    "sleeping_json",
    "sleep_endpoints",
    "sleep_idle_s",
    "checkpoint_bin",
    "container",
    "helper_socket",
];

macro_rules! changed_fields {
    ($a:expr, $b:expr, [$($f:ident),* $(,)?]) => {{
        let mut v: Vec<String> = Vec::new();
        $( if $a.$f != $b.$f { v.push(stringify!($f).to_string()); } )*
        v
    }};
}

/// Names of the `Model` fields that differ. Falls back to `other` if a field this list does not know about differs.
pub fn model_fields_changed(a: &Model, b: &Model) -> Vec<String> {
    let mut v = changed_fields!(
        a,
        b,
        [
            tier,
            driver,
            capabilities,
            upstream_model,
            command,
            args,
            env,
            port,
            depends_on,
            listed,
            health_path,
            slots_stats_path,
            health_timeout_s,
            engine_health_fail_fast,
            dependency_ready_timeout_s,
            gpus,
            reserved_vram_mib,
            min_free_mib,
            host_ram_mib,
            park_extra_ram_mib,
            autostart,
            ready_timeout_s,
            park,
            ready_json,
            cpu_fallback,
            max_concurrency,
            queue_timeout_s,
            rideable,
            profiles,
            ttl_idle_s,
            ride_refreshes_ttl,
            evict_all,
            allow_evict_resident,
            base_url,
            api_key_env,
            unloaded_json,
            sleeping_json,
            sleep_endpoints,
            sleep_idle_s,
            park_verified,
            checkpoint_bin,
            park_timeout_s,
            container,
            helper_socket,
            first_byte_timeout_ms,
            sticky_s,
            sticky_first_byte_ms,
            retry_503_once_when_sticky,
            audio_normalize,
            audio_normalize_optional,
            request_timeout_base_s,
            request_timeout_per_audio_s,
            fallback_max_audio_s,
            daily_request_cap,
            block_background,
            api,
            form_tts,
            warmup,
            response_headers,
            model_info
        ]
    );
    if v.is_empty() && a != b {
        v.push("other".into());
    }
    v
}

/// True when a launch-time field differs (or an unknown field differs: be conservative).
pub fn launch_changed(a: &Model, b: &Model) -> bool {
    let f = model_fields_changed(a, b);
    f.iter().any(|x| LAUNCH_FIELDS.contains(&x.as_str()) || x == "other")
}

pub fn diff(old: &Config, new: &Config) -> ConfigDiff {
    let mut d = ConfigDiff::default();
    for (n, m) in &new.models {
        match old.models.get(n) {
            None => d.models_added.push(n.clone()),
            Some(o) if o != m => {
                let fields = model_fields_changed(o, m);
                let launch = launch_changed(o, m);
                d.models_changed.push(ModelChange { name: n.clone(), fields, launch });
            }
            _ => {}
        }
    }
    d.models_removed = old.models.keys().filter(|n| !new.models.contains_key(*n)).cloned().collect();
    for (n, a) in &new.aliases {
        match old.aliases.get(n) {
            None => d.aliases_added.push(n.clone()),
            Some(o) if o != a => d.aliases_changed.push(n.clone()),
            _ => {}
        }
    }
    d.aliases_removed = old.aliases.keys().filter(|n| !new.aliases.contains_key(*n)).cloned().collect();
    d.scheduler_changed = changed_fields!(
        old.scheduler,
        new.scheduler,
        [
            swap_ready_timeout_s,
            drain_timeout_s,
            background_max_wait_s,
            vram_wait_s,
            restart_backoff_ms,
            housekeeping_ms,
            idle_window_s,
            default_park,
            home_model,
            restore_order,
            test_mode_default_ttl_s,
            test_mode_restart_crashed,
            dependency_ready_timeout_s,
            health_probe_interval_s,
            health_probe_failures
        ]
    );
    d.server_changed = changed_fields!(
        old.server,
        new.server,
        [
            listen,
            admin_listen,
            compat_listen,
            compat_auth,
            max_retryable_body_bytes,
            keepalive_interval_ms,
            stream_idle_timeout_s,
            log_level,
            shutdown_drain_s,
            api_keys,
            admin_token_env,
            config_backups_keep,
            ws_idle_timeout_s,
            max_upload_bytes,
            traffic_buffer,
            log_ring_lines,
            metrics_public,
            helper_socket,
            helper_token_env,
            ffmpeg_bin,
            ffmpeg_timeout_s,
            ffmpeg_max_output_bytes,
            assets_dir,
            public_base_url,
            state_dir,
            secret_key_env,
            request_timeout_s,
            upstream_header_timeout_s,
            default_max_tokens,
            allow_open_admin,
            stream_write_timeout_s,
            admin_allowed_origins,
            max_unauth_body_bytes,
            header_read_timeout_s,
            body_idle_timeout_s,
            upload_idle_timeout_s,
            upload_total_timeout_s,
            responses_max_output_bytes,
            max_json_body_bytes,
            edge_max_body_bytes,
            edge_max_inflight_per_key,
            edge_ride_only,
            ws_max_session_s,
            edge_listen
        ]
    );
    d.hardware_changed =
        changed_fields!(old.hardware, new.hardware, [backend, safety_margin_mib, ram_safety_margin_mib, ram_evict_threshold_mib, gpus]);
    d
}

/// Settings that are read once when the listeners/tasks are built: a reload cannot apply them to the running process.
/// Computed against the config the process *started* with, so reverting a change clears the entry.
pub fn restart_required(boot: &Config, new: &Config) -> Vec<String> {
    let d = diff(boot, new);
    let mut v = Vec::new();
    let server_restart = [
        "listen",
        "admin_listen",
        "compat_listen",
        "max_retryable_body_bytes",
        "log_level",
        "admin_token_env",
        "traffic_buffer",
        "log_ring_lines",
        "metrics_public",
        "state_dir",
        "secret_key_env",
        "allow_open_admin",
        "header_read_timeout_s",
        "max_json_body_bytes",
        "edge_listen",
    ];
    for f in &d.server_changed {
        if server_restart.contains(&f.as_str()) {
            v.push(format!("server.{f}"));
        }
    }
    if d.scheduler_changed.iter().any(|f| f == "housekeeping_ms") {
        v.push("scheduler.housekeeping_ms".into());
    }
    if d.hardware_changed.iter().any(|f| f == "backend") {
        v.push("hardware.backend".into());
    }
    if boot.metrics.persist != new.metrics.persist
        || boot.metrics.retention_days != new.metrics.retention_days
        || boot.metrics.flush_interval_s != new.metrics.flush_interval_s
    {
        v.push("metrics.persist".into());
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    const CFG: &str = r#"
[server]
listen="x"
admin_listen="y"
[hardware]
backend="mock"
[models.m]
tier="gpu_exclusive"
driver="process"
command="x"
port=1
upstream_model="m"
"#;

    #[test]
    fn listed_and_ffmpeg_assets_fields_are_diffed_and_listed_is_not_launch() {
        let old = Config::parse(CFG).unwrap();
        let mut new = old.clone();
        new.models.get_mut("m").unwrap().listed = !old.models["m"].listed;
        let f = model_fields_changed(&old.models["m"], &new.models["m"]);
        assert_eq!(f, vec!["listed".to_string()]);
        assert!(!launch_changed(&old.models["m"], &new.models["m"]), "listed must not mark a running backend stale");
        new.server.ffmpeg_bin = "other-ffmpeg".into();
        new.server.ffmpeg_timeout_s += 1;
        new.server.ffmpeg_max_output_bytes += 1;
        new.server.assets_dir = Some("/a".into());
        new.server.public_base_url = Some("http://x".into());
        let d = diff(&old, &new);
        for k in ["ffmpeg_bin", "ffmpeg_timeout_s", "ffmpeg_max_output_bytes", "assets_dir", "public_base_url"] {
            assert!(d.server_changed.iter().any(|x| x == k), "{k} missing from {:?}", d.server_changed);
        }
    }
}
