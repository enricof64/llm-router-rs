//! Shared, swappable view of the active [`Config`] (ARCHITECTURE §18 "hot-reload semantics", §17.5).
//!
//! Every request takes one `Arc<Config>` snapshot at admission via [`ConfigHandle::current`] and keeps it for its whole
//! life; a reload only swaps what *later* callers see. Clones of the handle share the same cell.
use super::Config;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, RwLock};

/// State shared by every clone of a handle: where the config lives on disk and the reload serialisation lock.
#[derive(Default)]
pub(crate) struct Meta {
    pub path: Mutex<Option<PathBuf>>,
    /// Source text of the active config (what `GET /admin/api/config` returns).
    pub text: Mutex<Option<String>>,
    /// Only one reload/apply/rollback runs at a time.
    pub lock: tokio::sync::Mutex<()>,
    /// Startup-only settings that differ from the boot config (see `diff::restart_required`).
    pub restart_required: Mutex<Vec<String>>,
    /// API models state (store, deployments, spend), created on first use and shared by every clone of the handle.
    pub api: std::sync::OnceLock<Arc<crate::apimodels::ApiModels>>,
}

#[derive(Clone)]
pub struct ConfigHandle {
    cur: Arc<RwLock<Arc<Config>>>,
    /// The config the process started with: settings that only apply at startup are diffed against this.
    pub(crate) boot: Arc<Config>,
    pub(crate) meta: Arc<Meta>,
}

impl ConfigHandle {
    pub fn new(cfg: Arc<Config>) -> Self {
        Self { cur: Arc::new(RwLock::new(cfg.clone())), boot: cfg, meta: Arc::new(Meta::default()) }
    }

    /// Immutable snapshot of the active config. Cheap (an `Arc` clone); hold it for the whole request.
    pub fn current(&self) -> Arc<Config> {
        self.cur.read().unwrap().clone()
    }

    pub(crate) fn store(&self, cfg: Arc<Config>) {
        // Key permissions set at runtime survive a reload: the new snapshot starts from the old overlay.
        cfg.overlay.adopt(&self.current().overlay);
        *self.cur.write().unwrap() = cfg;
    }

    /// The shared API models state (initialised lazily from the config active at first use).
    pub fn api_models(&self) -> Arc<crate::apimodels::ApiModels> {
        self.meta
            .api
            .get_or_init(|| {
                let a = Arc::new(crate::apimodels::ApiModels::init(self));
                a.spawn_flusher();
                a
            })
            .clone()
    }

    /// Remember the config file path and its text so reload/apply/rollback have something to work on.
    pub fn set_source(&self, path: PathBuf, text: String) {
        *self.meta.path.lock().unwrap() = Some(path);
        *self.meta.text.lock().unwrap() = Some(text);
    }
}

impl From<Arc<Config>> for ConfigHandle {
    fn from(c: Arc<Config>) -> Self {
        Self::new(c)
    }
}
