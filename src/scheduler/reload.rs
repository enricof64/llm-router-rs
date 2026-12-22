//! Atomic, validated config hot-reload (ARCHITECTURE §18 "Hot-reload semantics on running backends", §17.5).
//!
//! Rules:
//! * a new config is parsed and validated first; any error keeps the active config untouched;
//! * what applies immediately: aliases, resolver rules, API keys, policy/timeouts, restore order, home model, profiles and every
//!   *future* start of a model. In-flight requests keep the snapshot they were admitted with;
//! * a backend that is already running and whose launch fields changed (see [`crate::config::diff::LAUNCH_FIELDS`]) is never
//!   touched: it is marked `config_stale` and takes the new launch config at its next start;
//! * new models are added (autostart honoured when no other model has to leave); removed models are flagged `removed` and
//!   stopped once idle (drained first);
//! * settings only read at startup are reported in `restart_required`.
use super::*;
use crate::config::diff::{self, ConfigDiff};
use crate::config::files;
use crate::drivers::DriverFactoryFn;
use serde::Serialize;
use std::sync::atomic::AtomicBool;

pub type DriverFactory = Arc<DriverFactoryFn>;

/// Per-backend reload bookkeeping.
#[derive(Default)]
pub struct BackendReload {
    pub(super) removed: AtomicBool,
    /// Full new model config waiting for the next start of a running backend.
    pending: Mutex<Option<crate::config::Model>>,
    /// A transaction targeting this backend is running: its model/driver are one immutable snapshot until it ends; reloads
    /// only stage into `pending` (set and cleared under the state lock, see `Scheduler::hold_target`).
    held: AtomicBool,
}

impl BackendReload {
    pub fn removed(&self) -> bool {
        self.removed.load(Ordering::SeqCst)
    }
    pub fn stale(&self) -> bool {
        self.pending.lock().unwrap().is_some()
    }
    pub(super) fn held(&self) -> bool {
        self.held.load(Ordering::SeqCst)
    }
}

impl Backend {
    /// Running with an older launch config than the active one. A stopped backend is not stale: its next start uses the new one.
    pub fn config_stale(&self) -> bool {
        self.reload.stale() && !matches!(self.state(), BackendState::Stopped | BackendState::Failed)
    }
    pub fn removed(&self) -> bool {
        self.reload.removed()
    }
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct ReloadReport {
    pub applied: bool,
    pub diff: ConfigDiff,
    pub models_added: Vec<String>,
    pub models_removed: Vec<String>,
    /// Running backends that keep their old launch config until their next start.
    pub config_stale: Vec<String>,
    /// Settings that need a router restart to take effect (relative to the config the process started with).
    pub restart_required: Vec<String>,
    /// Backup of the previous file made by `apply`/`rollback`.
    pub backup: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ValidateReport {
    pub ok: bool,
    pub errors: Vec<String>,
    /// Diff against the active config (present when the text parsed).
    pub diff: Option<ConfigDiff>,
    pub restart_required: Vec<String>,
    /// Non-fatal advice (`Config::warnings`); never blocks an apply.
    pub warnings: Vec<String>,
}

#[derive(Debug, thiserror::Error)]
pub enum ReloadError {
    #[error("invalid config: {}", .0.join("; "))]
    Invalid(Vec<String>),
    #[error("no config file is attached to this router")]
    NoSource,
    #[error("unknown or malformed backup name")]
    BadBackup,
    #[error("{0}")]
    Io(String),
    /// A structured edit named an alias/model/key that does not exist.
    #[error("{0}")]
    NotFound(String),
    /// A structured edit found the config file different from the active text (hand edit not reloaded yet).
    #[error("{0}")]
    Conflict(String),
}

/// Result of a structured edit: the dry-run preview, or the applied reload report.
#[derive(Debug)]
pub enum EditOutcome {
    Preview(ValidateReport),
    Applied(ReloadReport),
}

impl Scheduler {
    /// Replace how drivers of added/changed models are built (tests inject mock drivers here).
    pub fn set_driver_factory(&self, f: DriverFactory) {
        *self.driver_factory.lock().unwrap() = Some(f);
    }

    /// Driver for `m`, built against the config `cfg` it belongs to (container drivers read `server.helper_*`).
    fn make_driver(&self, cfg: &Config, name: &str, m: &crate::config::Model) -> Arc<dyn RuntimeDriver> {
        let f = self.driver_factory.lock().unwrap().clone();
        match f {
            Some(f) => f(cfg, name, m),
            None => crate::drivers::build_one(cfg, name, m, self.reserve.clone()),
        }
    }

    /// Parse + validate `text` without side effects.
    pub fn validate_text(&self, text: &str) -> ValidateReport {
        match Config::parse(text) {
            Err(e) => ValidateReport {
                ok: false,
                errors: vec![format!("parse error: {e}")],
                diff: None,
                restart_required: vec![],
                warnings: vec![],
            },
            Ok(new) => {
                let errors = new.validate();
                let cur = self.cfg.current();
                ValidateReport {
                    ok: errors.is_empty(),
                    errors,
                    warnings: new.warnings(),
                    diff: Some(diff::diff(&cur, &new)),
                    restart_required: diff::restart_required(&self.cfg.boot, &new),
                }
            }
        }
    }

    fn source_path(&self) -> Result<std::path::PathBuf, ReloadError> {
        self.cfg.meta.path.lock().unwrap().clone().ok_or(ReloadError::NoSource)
    }

    /// Text of the active config (the file content it was loaded from), if a file is attached.
    pub fn config_text(&self) -> Option<String> {
        self.cfg.meta.text.lock().unwrap().clone()
    }

    /// SIGHUP / `POST /admin/api/config/reload`: re-read the config file and apply it.
    pub async fn reload_from_file(self: &Arc<Self>) -> Result<ReloadReport, ReloadError> {
        let path = self.source_path()?;
        let _l = self.cfg.meta.lock.lock().await;
        let text = std::fs::read_to_string(&path).map_err(|e| ReloadError::Io(format!("{}: {e}", path.display())))?;
        let r = self.apply_validated(&text, None).map_err(|e| {
            tracing::error!("config reload rejected, keeping the previous config: {e}");
            e
        });
        self.note_config("config_reload", &r);
        r
    }

    /// Feed the operations event ring with the outcome of a config change.
    fn note_config(&self, kind: &'static str, r: &Result<ReloadReport, ReloadError>) {
        match r {
            Ok(rep) => self.metrics.events().note(kind, None, true, &rep.diff.summary()),
            Err(e) => self.metrics.events().note(kind, None, false, &e.to_string()),
        }
    }

    /// Structured edit: `edit` turns the active config text into the new text while `meta.lock` is held (so two
    /// concurrent edits cannot overwrite each other), then the usual validate -> backup -> atomic write -> reload path runs.
    /// With `dry_run` nothing is written: the caller gets the validator report and the diff of the would-be config.
    pub async fn edit_text<F>(self: &Arc<Self>, edit: F, dry_run: bool) -> Result<EditOutcome, ReloadError>
    where
        F: FnOnce(&str) -> Result<String, ReloadError>,
    {
        let path = self.source_path()?;
        let _l = self.cfg.meta.lock.lock().await;
        let base = self.config_text().ok_or(ReloadError::NoSource)?;
        // An edit rewrites the whole file from the ACTIVE text: a hand edit that was never reloaded would silently vanish
        // (it would survive only in the `.bak-*` copy). Refuse and make the operator reload (or discard) it first.
        match std::fs::read_to_string(&path) {
            Ok(on_disk) if on_disk == base => {}
            Ok(_) => {
                return Err(ReloadError::Conflict(
                    "the config file changed on disk since it was loaded: reload it (POST /admin/api/config/reload or SIGHUP) before editing".into(),
                ));
            }
            Err(e) => return Err(ReloadError::Io(format!("{}: {e}", path.display()))),
        }
        let new_text = edit(&base)?;
        if dry_run {
            return Ok(EditOutcome::Preview(self.validate_text(&new_text)));
        }
        let r = self.apply_text_locked(&path, &new_text);
        self.note_config("config_edit", &r);
        r.map(EditOutcome::Applied)
    }

    /// `POST /admin/api/config/apply`: validate `text`, back up and atomically replace the file, then reload.
    pub async fn apply_text(self: &Arc<Self>, text: &str) -> Result<ReloadReport, ReloadError> {
        let path = self.source_path()?;
        let _l = self.cfg.meta.lock.lock().await;
        let r = self.apply_text_locked(&path, text);
        self.note_config("config_apply", &r);
        r
    }

    fn apply_text_locked(self: &Arc<Self>, path: &std::path::Path, text: &str) -> Result<ReloadReport, ReloadError> {
        let new = Self::parse_valid(text)?;
        let backup = files::make_backup(path).map_err(|e| ReloadError::Io(e.to_string()))?;
        files::write_atomic(path, text).map_err(|e| ReloadError::Io(e.to_string()))?;
        let mut rep = self.apply_config(Arc::new(new), text);
        rep.backup = backup;
        if let Err(e) = files::prune_backups(path, self.cfg.current().server.config_backups_keep) {
            tracing::warn!("config backup pruning failed: {e}");
        }
        Ok(rep)
    }

    /// `GET /admin/api/config/history`.
    pub fn config_history(&self) -> Result<Vec<files::BackupInfo>, ReloadError> {
        let path = self.source_path()?;
        files::list_backups(&path).map_err(|e| ReloadError::Io(e.to_string()))
    }

    /// `POST /admin/api/config/rollback/{backup}`: same as `apply` with the backup's text (so the current file is backed up too).
    pub async fn rollback(self: &Arc<Self>, backup: &str) -> Result<ReloadReport, ReloadError> {
        let path = self.source_path()?;
        let bp = files::backup_path(&path, backup).ok_or(ReloadError::BadBackup)?;
        let _l = self.cfg.meta.lock.lock().await;
        let text = std::fs::read_to_string(&bp).map_err(|_| ReloadError::BadBackup)?;
        let r = self.apply_text_locked(&path, &text);
        self.note_config("config_rollback", &r);
        r
    }

    fn parse_valid(text: &str) -> Result<Config, ReloadError> {
        let new = Config::parse(text).map_err(|e| ReloadError::Invalid(vec![format!("parse error: {e}")]))?;
        let errs = new.validate();
        if errs.is_empty() { Ok(new) } else { Err(ReloadError::Invalid(errs)) }
    }

    fn apply_validated(self: &Arc<Self>, text: &str, backup: Option<String>) -> Result<ReloadReport, ReloadError> {
        let new = Self::parse_valid(text)?;
        let mut rep = self.apply_config(Arc::new(new), text);
        rep.backup = backup;
        Ok(rep)
    }

    /// Infallible once the config is validated. Order matters: models are added to the pool *before* the snapshot is
    /// swapped (nothing resolves to an unknown backend) and removed ones are flagged *after* it.
    pub(super) fn apply_config(self: &Arc<Self>, new: Arc<Config>, text: &str) -> ReloadReport {
        let old = self.cfg.current();
        let d = diff::diff(&old, &new);
        let mut rep = ReloadReport { applied: true, ..Default::default() };

        // Container drivers copy `server.helper_*` at build time: a change there is a launch change for them.
        let helper_changed =
            old.server.helper_socket != new.server.helper_socket || old.server.helper_token_env != new.server.helper_token_env;
        // 1. new models, and launch/limit changes on existing ones
        let mut added = Vec::new();
        for (n, m) in &new.models {
            match self.backend(n) {
                None => {
                    let b = Backend::new(n, m.clone(), self.make_driver(&new, n, m));
                    self.backends.write().unwrap().insert(n.clone(), b);
                    added.push(n.clone());
                }
                Some(b) => {
                    b.reload.removed.store(false, Ordering::SeqCst);
                    self.reconcile(&new, &b, m, helper_changed);
                }
            }
        }
        // 2. swap the snapshot: every later request / decision sees the new config
        self.cfg.store(new.clone());
        *self.cfg.meta.text.lock().unwrap() = Some(text.to_string());
        // 3. removed models: flagged, then stopped when idle
        let mut removed = Vec::new();
        for b in self.all_backends() {
            // Under the state lock: `try_admit` reads the flag under the same lock, so admission closes atomically with it.
            let newly_removed = !new.models.contains_key(&b.name) && {
                let _st = b.state.lock().unwrap();
                !b.reload.removed.swap(true, Ordering::SeqCst)
            };
            if newly_removed {
                removed.push(b.name.clone());
                let s = self.clone();
                // Tracked: shutdown aborts a retire that is still draining at the deadline (dropping the pool guard it holds).
                let h = tokio::spawn(async move { s.retire(b).await });
                self.track(h);
            }
        }
        // The resident set (and their `reserved_vram_mib`) may have changed: `{vram_reserve_mib}` must not wait for the next swap.
        self.recompute_reserve();
        // 4. autostart for new models, only when nothing has to leave for them
        for n in &added {
            if new.models[n].autostart {
                if let Some(p) = self.plan_preview(n) {
                    if p.needs_start && p.victims.is_empty() {
                        let s = self.clone();
                        let n = n.clone();
                        tokio::spawn(async move {
                            if let Err(e) = s.ensure_hot(&n, Priority::Interactive).await {
                                tracing::warn!(model = %n, "autostart of a model added by reload failed: {e}");
                            }
                        });
                    }
                }
            }
        }
        rep.config_stale = self.all_backends().iter().filter(|b| b.config_stale()).map(|b| b.name.clone()).collect();
        rep.config_stale.sort();
        rep.restart_required = diff::restart_required(&self.cfg.boot, &new);
        *self.cfg.meta.restart_required.lock().unwrap() = rep.restart_required.clone();
        rep.models_added = added;
        rep.models_removed = removed;
        tracing::info!(
            diff = %serde_json::to_string(&d).unwrap_or_default(),
            stale = ?rep.config_stale,
            restart_required = ?rep.restart_required,
            "config reloaded"
        );
        rep.diff = d;
        rep
    }

    /// Apply model `m` to an existing backend according to the stale rules.
    fn reconcile(&self, new: &Config, b: &Arc<Backend>, m: &crate::config::Model, helper_changed: bool) {
        let cur = b.cfg();
        let helper = helper_changed && m.driver == crate::config::DriverKind::Container;
        if *cur == *m && !b.reload.stale() && !helper {
            return;
        }
        let launch = helper || diff::launch_changed(&cur, m);
        // The state lock is held across the swap so a start (which sets Starting under the same lock) cannot interleave.
        let st = b.state.lock().unwrap();
        if b.reload.held() {
            // A transaction is planning/launching this backend with the config it started from: stage everything for the next one.
            *b.reload.pending.lock().unwrap() = if *cur == *m && !helper { None } else { Some(m.clone()) };
            return;
        }
        // A failed stop leaves the old engine's process handle in the old driver: it must not be replaced (nothing could kill
        // that engine any more, and the new driver would launch a second one over it). The launch change stays staged.
        let idle =
            matches!(*st, BackendState::Stopped | BackendState::Failed) && b.in_flight() == 0 && !b.unconfirmed.load(Ordering::SeqCst);
        let remote = m.tier == Tier::Remote && cur.tier == Tier::Remote;
        // Parked backends (Unloaded/Checkpointed/Sleeping) keep a live process: they count as running here, and
        // `activate_backend` cold-starts them with the new config instead of restoring the old one.
        if idle || remote || !launch {
            // Nothing is running with the old launch config (or nothing differs there): take it all now.
            if launch || b.reload.stale() {
                *b.driver.write().unwrap() = self.make_driver(new, &b.name, m);
            }
            *b.model.write().unwrap() = Arc::new(m.clone());
            *b.reload.pending.lock().unwrap() = None;
        } else {
            // Running: policy fields now, launch fields at the next start.
            let mut eff = m.clone();
            keep_launch_fields(&mut eff, &cur);
            *b.model.write().unwrap() = Arc::new(eff);
            *b.reload.pending.lock().unwrap() = Some(m.clone());
        }
    }

    /// Start of a transaction for `b` (pool held): from now on reloads only stage. A stopped target takes its pending config
    /// right away, so the whole plan (victims, dependencies, resource check) and the launch see the same one.
    pub(super) fn hold_target(self: &Arc<Self>, b: &Arc<Backend>) -> TargetHold {
        {
            let _st = b.state.lock().unwrap();
            b.reload.held.store(true, Ordering::SeqCst);
        }
        TargetHold { s: self.clone(), b: b.clone() }
    }

    /// End of the transaction: what was staged meanwhile applies as a reload would have (policy fields at once to a running
    /// backend, everything to an idle one).
    fn release_target(&self, b: &Arc<Backend>) {
        let st = b.state.lock().unwrap();
        b.reload.held.store(false, Ordering::SeqCst);
        let Some(m) = b.reload.pending.lock().unwrap().clone() else { return };
        if matches!(*st, BackendState::Stopped | BackendState::Failed) && b.in_flight() == 0 && !b.unconfirmed.load(Ordering::SeqCst) {
            *b.driver.write().unwrap() = self.make_driver(&self.cfg.current(), &b.name, &m);
            *b.model.write().unwrap() = Arc::new(m);
            *b.reload.pending.lock().unwrap() = None;
        } else {
            let mut eff = m;
            keep_launch_fields(&mut eff, &b.cfg());
            *b.model.write().unwrap() = Arc::new(eff);
        }
    }

    /// At the start of a (re)start: swap in the pending launch config. Called with the backend already `Starting`.
    pub(super) fn apply_pending(&self, b: &Arc<Backend>) {
        if b.unconfirmed.load(Ordering::SeqCst) {
            return; // the old driver still owns an engine that may run: it starts (and clears) it first, the change waits
        }
        let Some(m) = b.reload.pending.lock().unwrap().take() else { return };
        *b.driver.write().unwrap() = self.make_driver(&self.cfg.current(), &b.name, &m);
        *b.model.write().unwrap() = Arc::new(m);
        tracing::info!(model = %b.name, "pending config applied at start");
    }

    /// A model removed from the config: stop it once idle (drain first), unless it is re-added meanwhile.
    async fn retire(self: Arc<Self>, b: Arc<Backend>) {
        loop {
            if !b.reload.removed() || self.shutting_down.load(Ordering::SeqCst) {
                return;
            }
            if matches!(b.state(), BackendState::Stopped | BackendState::Failed) || b.cfg().tier == Tier::Remote {
                return;
            }
            let resident = matches!(b.cfg().tier, Tier::GpuResident | Tier::AlwaysOnCpu);
            let Ok(_pool) = self.lock_pool().await else {
                tokio::time::sleep(Duration::from_millis(50)).await;
                continue;
            };
            if !b.reload.removed() || self.shutting_down.load(Ordering::SeqCst) {
                return;
            }
            // Parked-but-alive states (unloaded/sleeping/...) have nothing in flight: stop them straight away.
            if !matches!(b.state(), BackendState::Hot | BackendState::Starting | BackendState::Draining | BackendState::Stopping) {
                if let Err(e) = self.stop_backend(&b).await {
                    tracing::error!(model = %b.name, "removed model could not be stopped: {e}");
                }
                self.recompute_reserve();
                return;
            }
            // Residents are never made to wait in a drain queue: they are stopped only at the exact moment nothing uses them.
            let idle = if resident {
                b.try_begin_park(Duration::ZERO)
            } else {
                let to = Duration::from_secs(self.cfg.current().scheduler.drain_timeout_s);
                let ok = b.drain(to).await;
                if !ok && b.state() == BackendState::Draining {
                    b.set_state(BackendState::Hot);
                }
                ok
            };
            if idle {
                tracing::info!(model = %b.name, "model removed by reload: stopping (idle)");
                if let Err(e) = self.stop_backend(&b).await {
                    tracing::error!(model = %b.name, "removed model could not be stopped: {e}");
                }
                self.recompute_reserve();
                return;
            }
            drop(_pool);
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }
}

/// Held for the duration of a transaction on its target (see [`Scheduler::hold_target`]).
pub(super) struct TargetHold {
    s: Arc<Scheduler>,
    b: Arc<Backend>,
}

impl Drop for TargetHold {
    fn drop(&mut self) {
        self.s.release_target(&self.b);
    }
}

/// Overwrite the launch-time fields of `eff` with those of `from`.
pub(super) fn keep_launch_fields(eff: &mut crate::config::Model, from: &crate::config::Model) {
    eff.tier = from.tier;
    eff.driver = from.driver;
    eff.upstream_model = from.upstream_model.clone();
    eff.command = from.command.clone();
    eff.args = from.args.clone();
    eff.env = from.env.clone();
    eff.port = from.port;
    eff.gpus = from.gpus.clone();
    eff.reserved_vram_mib = from.reserved_vram_mib.clone();
    eff.min_free_mib = from.min_free_mib.clone();
    eff.host_ram_mib = from.host_ram_mib;
    eff.health_path = from.health_path.clone();
    eff.ready_json = from.ready_json.clone();
    eff.base_url = from.base_url.clone();
    eff.api_key_env = from.api_key_env.clone();
    // Everything else in `LAUNCH_FIELDS`: the running driver keeps its own copy of these, `b.model` must say the same.
    eff.health_timeout_s = from.health_timeout_s;
    eff.unloaded_json = from.unloaded_json.clone();
    eff.sleeping_json = from.sleeping_json.clone();
    eff.sleep_endpoints = from.sleep_endpoints.clone();
    eff.sleep_idle_s = from.sleep_idle_s;
    eff.checkpoint_bin = from.checkpoint_bin.clone();
    eff.container = from.container.clone();
    eff.helper_socket = from.helper_socket.clone();
}
