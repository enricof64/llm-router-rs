//! Alias resolver: active (hot|ride) / affinity / pinned / spillover. Pure: reads pool state through `PoolView`.
use crate::config::{ActiveMode, Alias, Config, Tier};
use crate::scheduler::BackendState;
use serde_json::{Map, Value};
use std::sync::Arc;

pub trait PoolView {
    fn state(&self, model: &str) -> BackendState;
    fn free_slot(&self, model: &str) -> bool;
    fn hot_exclusive(&self) -> Vec<String>;
}

#[derive(Default)]
pub struct RouteCtx {
    pub est_tokens: u64,
    /// The request carries image input (chat `image_url` part, Responses `input_image`). See [`has_image`].
    pub has_image: bool,
}

/// True when a request body carries image input: any `{"type": "image_url" | "input_image" | "image"}` part.
pub fn has_image(v: &Value) -> bool {
    match v {
        Value::Array(a) => a.iter().any(has_image),
        Value::Object(o) => {
            matches!(o.get("type").and_then(Value::as_str), Some("image_url" | "input_image" | "image")) || o.values().any(has_image)
        }
        _ => false,
    }
}

#[derive(Debug, Clone)]
pub struct Resolved {
    pub alias: String,
    pub backend: String,
    /// Tried in order if the backend cannot serve before the first response byte.
    pub fallbacks: Vec<String>,
    /// Alias defaults merged with the backend's profile; applied only for keys the client did not set.
    pub defaults: Map<String, Value>,
    /// Never swap for this request; wait for a slot instead.
    pub ride: bool,
    /// Alias `overrides`: forced request values (outer alias wins over the alias it points at).
    pub overrides: Map<String, Value>,
    /// Alias `appends`: strings concatenated after the client's value.
    pub appends: std::collections::BTreeMap<String, String>,
    /// Alias `response_headers`.
    pub response_headers: std::collections::BTreeMap<String, String>,
    /// `spillover` alias that stayed on its primary: an interactive request waiting longer than this for the primary (a swap or
    /// start in progress) gives up on it and moves on to the next candidate, the overflow target. `None` = wait as long as needed.
    pub primary_wait_ms: Option<u64>,
    /// An image request that cannot ride the hot model and was sent to the alias' `vision_target` (or fallback) as a normal,
    /// swapping request. `Some(ms)` = alias `swap_wait_ms`: bound on how long the swap may wait for in-flight work to drain.
    pub swap_wait_ms: Option<u64>,
}

impl Resolved {
    /// Backends this request may end up on, for activity gating. A `ride` request never swaps, so it names none.
    pub fn candidate_names(&self) -> impl Iterator<Item = &str> {
        let all = (!self.ride).then(|| std::iter::once(self.backend.as_str()).chain(self.fallbacks.iter().map(String::as_str)));
        all.into_iter().flatten()
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ResolveError {
    #[error("unknown model or alias {0}")]
    Unknown(String),
    #[error("alias chain too deep or cyclic at {0}")]
    Cycle(String),
    #[error("no rideable model is hot")]
    NoRideable,
    #[error("model {0} has no profile {1}")]
    MissingProfile(String, String),
}

pub struct Resolver {
    cfg: Arc<Config>,
}

impl Resolver {
    pub fn new(cfg: Arc<Config>) -> Self {
        Self { cfg }
    }

    pub fn resolve(&self, name: &str, ctx: &RouteCtx, view: &dyn PoolView) -> Result<Resolved, ResolveError> {
        self.go(name, ctx, view, 0)
    }

    fn go(&self, name: &str, ctx: &RouteCtx, view: &dyn PoolView, depth: u8) -> Result<Resolved, ResolveError> {
        if depth > 2 {
            return Err(ResolveError::Cycle(name.into()));
        }
        let Some(al) = self.cfg.aliases.get(name) else {
            if let Some(m) = self.cfg.models.get(name) {
                // a resident's CPU copy answers while the resident is evicted/failed
                let fallbacks = m.cpu_fallback.iter().cloned().collect();
                return Ok(Resolved {
                    alias: name.into(),
                    backend: name.into(),
                    fallbacks,
                    defaults: Map::new(),
                    ride: false,
                    overrides: Map::new(),
                    appends: Default::default(),
                    response_headers: Default::default(),
                    primary_wait_ms: None,
                    swap_wait_ms: None,
                });
            }
            return Err(ResolveError::Unknown(name.into()));
        };
        let mut r = match al {
            Alias::Pinned { target, fallbacks, defaults, .. } => {
                let mut r = self.go(target, ctx, view, depth + 1)?;
                for f in fallbacks {
                    r.fallbacks.push(self.go(f, ctx, view, depth + 1)?.backend);
                }
                merge_low(&mut r.defaults, defaults);
                r
            }
            Alias::Active { fallback, mode, defaults_profile, vision_target, swap_wait_ms, defaults, .. } => {
                let hot = view.hot_exclusive();
                let mut vision_redirect = false;
                let chosen = match mode {
                    ActiveMode::Hot => hot.first().cloned().unwrap_or_else(|| fallback.clone()),
                    ActiveMode::Ride => {
                        let mut ok: Vec<&String> = hot.iter().filter(|m| self.cfg.models.get(*m).is_some_and(|x| x.rideable)).collect();
                        if hot.is_empty() {
                            fallback.clone()
                        } else if ok.is_empty() {
                            return Err(ResolveError::NoRideable);
                        } else {
                            // An image request only rides a model that can see; otherwise it leaves the ride lane.
                            if ctx.has_image {
                                ok.retain(|m| self.cfg.models.get(*m).is_some_and(|x| x.capabilities.iter().any(|c| c == "vision")));
                            }
                            if ok.is_empty() {
                                vision_redirect = true;
                                vision_target.clone().unwrap_or_else(|| fallback.clone())
                            } else {
                                ok.iter().find(|m| view.free_slot(m)).unwrap_or(&ok[0]).to_string()
                            }
                        }
                    }
                };
                let mut d = Map::new();
                if let Some(p) = defaults_profile {
                    // `chosen` may be a model this (older) snapshot does not know: a reload can add models while a request lives.
                    let prof = self
                        .cfg
                        .models
                        .get(&chosen)
                        .and_then(|m| m.profiles.get(p))
                        .ok_or_else(|| ResolveError::MissingProfile(chosen.clone(), p.clone()))?;
                    d.extend(prof.iter().map(|(k, v)| (k.clone(), v.clone())));
                }
                merge_low(&mut d, defaults);
                // ride = "never swap": only when it rides an already-hot model; booting the fallback is a normal start
                let ride = *mode == ActiveMode::Ride && !hot.is_empty() && !vision_redirect;
                Resolved {
                    alias: name.into(),
                    backend: chosen,
                    fallbacks: vec![],
                    defaults: d,
                    ride,
                    overrides: Map::new(),
                    appends: Default::default(),
                    response_headers: Default::default(),
                    primary_wait_ms: None,
                    swap_wait_ms: if vision_redirect { *swap_wait_ms } else { None },
                }
            }
            Alias::Affinity { candidates, preferred, defaults, .. } => {
                let pick = candidates
                    .iter()
                    .find(|c| view.state(c) == BackendState::Hot)
                    .or_else(|| {
                        candidates
                            .iter()
                            .find(|c| matches!(view.state(c), BackendState::Unloaded | BackendState::Checkpointed | BackendState::Sleeping))
                    })
                    .unwrap_or(preferred);
                let mut r = self.go(pick, ctx, view, depth + 1)?;
                merge_low(&mut r.defaults, defaults);
                r
            }
            Alias::Spillover { primary, overflow_target, overflow_context_tokens, queue_timeout_ms, defaults, .. } => {
                let p = self.go(primary, ctx, view, depth + 1)?;
                let too_big = overflow_context_tokens.map(|t| ctx.est_tokens > t).unwrap_or(false);
                let failed = view.state(&p.backend) == BackendState::Failed;
                let mut r = if too_big || failed {
                    self.go(overflow_target, ctx, view, depth + 1)?
                } else {
                    // Staying on the primary: the overflow target is also its fallback (primary cannot start, 5xx before the
                    // first byte) and, with `queue_timeout_ms`, the place to go when the primary takes too long to become ready.
                    let mut p = p;
                    if let Ok(o) = self.go(overflow_target, ctx, view, depth + 1) {
                        if o.backend != p.backend && !p.fallbacks.contains(&o.backend) {
                            p.fallbacks.push(o.backend);
                            p.primary_wait_ms = *queue_timeout_ms;
                        }
                    }
                    p
                };
                merge_low(&mut r.defaults, defaults);
                r
            }
        };
        r.alias = name.into();
        let io = match al {
            Alias::Active { io, .. } | Alias::Affinity { io, .. } | Alias::Pinned { io, .. } | Alias::Spillover { io, .. } => io,
        };
        r.overrides.extend(io.overrides.iter().map(|(k, v)| (k.clone(), v.clone())));
        r.appends.extend(io.appends.iter().map(|(k, v)| (k.clone(), v.clone())));
        r.response_headers.extend(io.response_headers.iter().map(|(k, v)| (k.clone(), v.clone())));
        let _ = Tier::Remote;
        Ok(r)
    }
}

/// `low` fills keys missing from `into` (the alias defaults rank below profile/explicit values already present).
fn merge_low(into: &mut Map<String, Value>, low: &std::collections::BTreeMap<String, Value>) {
    for (k, v) in low {
        into.entry(k.clone()).or_insert_with(|| v.clone());
    }
}

/// Merge `defaults` into a request body: only keys the client left out; nested objects are merged key by key.
pub fn apply_defaults(body: &mut Value, defaults: &Map<String, Value>) {
    let Some(obj) = body.as_object_mut() else { return };
    for (k, v) in defaults {
        match obj.get_mut(k) {
            None => {
                obj.insert(k.clone(), v.clone());
            }
            Some(Value::Object(have)) => {
                if let Value::Object(more) = v {
                    for (nk, nv) in more {
                        have.entry(nk.clone()).or_insert_with(|| nv.clone());
                    }
                }
            }
            Some(_) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    struct View {
        hot: Vec<&'static str>,
        full: Vec<&'static str>,
    }
    impl PoolView for View {
        fn state(&self, m: &str) -> BackendState {
            if self.hot.contains(&m) { BackendState::Hot } else { BackendState::Stopped }
        }
        fn free_slot(&self, m: &str) -> bool {
            !self.full.contains(&m)
        }
        fn hot_exclusive(&self) -> Vec<String> {
            self.hot.iter().map(|s| s.to_string()).collect()
        }
    }

    const CFG: &str = r#"
[server]
listen="x"
admin_listen="y"
[hardware]
backend="mock"
[models.drv]
tier="gpu_exclusive"
driver="process"
command="x"
port=1
upstream_model="d"
capabilities=["vision"]
rideable=true
profiles={ p = { a = 1 } }
[models.seer]
tier="gpu_exclusive"
driver="process"
command="x"
port=2
upstream_model="s"
capabilities=["vision"]
rideable=true
profiles={ p = { a = 2 } }
[models.blind]
tier="gpu_exclusive"
driver="process"
command="x"
port=3
upstream_model="b"
rideable=true
profiles={ p = { a = 3 } }
[models.cold]
tier="gpu_exclusive"
driver="process"
command="x"
port=4
upstream_model="c"
capabilities=["vision"]
profiles={ p = { a = 4 } }
[aliases.auto]
strategy="active"
mode="ride"
fallback="drv"
defaults_profile="p"
swap_wait_ms=900
[aliases.auto2]
strategy="active"
mode="ride"
fallback="drv"
vision_target="cold"
defaults_profile="p"
[aliases.hot]
strategy="active"
fallback="drv"
defaults_profile="p"
"#;

    /// (alias, hot, full, has_image) -> (backend, ride, swap_wait_ms, profile `a`)
    #[test]
    fn vision_aware_ride_table() {
        type Row = (&'static str, &'static [&'static str], &'static [&'static str], bool, &'static str, bool, Option<u64>, i64);
        #[rustfmt::skip]
        let rows: &[Row] = &[
            // text rides whatever is hot, with that model's profile
            ("auto",  &["blind"],          &[],        false, "blind", true,  None,      3),
            ("auto",  &["seer"],           &[],        false, "seer",  true,  None,      2),
            // nothing hot: the fallback boots as a normal request
            ("auto",  &[],                 &[],        false, "drv",   false, None,      1),
            ("auto",  &[],                 &[],        true,  "drv",   false, None,      1),
            // image + a guest that cannot see: leaves the ride lane for the fallback, swap bounded
            ("auto",  &["blind"],          &[],        true,  "drv",   false, Some(900), 1),
            // ... or for `vision_target`
            ("auto2", &["blind"],          &[],        true,  "cold",  false, None,      4),
            // image + a guest that can see: rides (even when full: it waits for a slot, never swaps)
            ("auto",  &["seer"],           &[],        true,  "seer",  true,  None,      2),
            ("auto",  &["seer"],           &["seer"],  true,  "seer",  true,  None,      2),
            // two hot models: the one that can see is preferred for an image
            ("auto",  &["blind", "seer"],  &[],        true,  "seer",  true,  None,      2),
            ("auto",  &["blind", "seer"],  &[],        false, "blind", true,  None,      3),
            // `hot` mode alias ignores images and the ride bound
            ("hot",   &["blind"],          &[],        true,  "blind", false, None,      3),
        ];
        let cfg = Arc::new(Config::parse(CFG).unwrap());
        assert!(cfg.validate().is_empty(), "{:?}", cfg.validate());
        let rs = Resolver::new(cfg);
        for (alias, hot, full, img, backend, ride, wait, a) in rows {
            let view = View { hot: hot.to_vec(), full: full.to_vec() };
            let r = rs.resolve(alias, &RouteCtx { est_tokens: 0, has_image: *img }, &view).unwrap();
            let got = (r.backend.as_str(), r.ride, r.swap_wait_ms, r.defaults.get("a").and_then(Value::as_i64).unwrap());
            assert_eq!(got, (*backend, *ride, *wait, *a), "alias {alias} hot {hot:?} full {full:?} image {img}");
        }
    }

    #[test]
    fn image_parts_are_detected_in_chat_and_responses_bodies() {
        let chat = json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "x"}, {"type": "image_url", "image_url": {"url": "u"}}]}]});
        let resp = json!({"input": [{"role": "user", "content": [{"type": "input_image", "image_url": "u"}]}]});
        let text = json!({"messages": [{"role": "user", "content": "an image_url is mentioned here"}]});
        assert!(has_image(&chat) && has_image(&resp) && !has_image(&text));
    }

    #[test]
    fn vision_target_is_validated() {
        let bad = CFG.replace("vision_target=\"cold\"", "vision_target=\"blind\"");
        let e = Config::parse(&bad).unwrap().validate();
        assert!(e.iter().any(|m| m.contains("lacks the `vision` capability")), "{e:?}");
        let bad = CFG.replace("vision_target=\"cold\"", "vision_target=\"auto\"");
        let e = Config::parse(&bad).unwrap().validate();
        assert!(e.iter().any(|m| m.contains("must be a model")), "{e:?}");
        let bad = CFG.replace("[aliases.hot]\nstrategy=\"active\"", "[aliases.hot]\nstrategy=\"active\"\nswap_wait_ms=1");
        let e = Config::parse(&bad).unwrap().validate();
        assert!(e.iter().any(|m| m.contains("alias hot") && m.contains("need mode")), "{e:?}");
    }

    #[test]
    fn defaults_do_not_override_client() {
        let mut b = json!({"temperature": 0.9, "chat_template_kwargs": {"a": 1}});
        let d = json!({"temperature": 0.2, "top_p": 0.5, "chat_template_kwargs": {"a": 2, "b": 3}});
        apply_defaults(&mut b, d.as_object().unwrap());
        assert_eq!(b, json!({"temperature": 0.9, "top_p": 0.5, "chat_template_kwargs": {"a": 1, "b": 3}}));
    }
}
