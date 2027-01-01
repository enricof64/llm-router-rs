//! Load-time validation. Returns every problem found, so the UI/CLI can show them all at once.
use super::*;

impl Config {
    pub fn validate(&self) -> Vec<String> {
        let mut e = Vec::new();
        let has = |n: &str| self.models.contains_key(n) || self.aliases.contains_key(n);
        for k in self.server.api_keys.iter().filter(|k| k.admin) {
            if k.key_env.is_none() && k.key_sha256.is_none() {
                e.push(format!("api key {}: admin = true needs key_env or key_sha256", k.name));
            }
            if self.server.secret_key_env.is_none() {
                e.push(format!(
                    "api key {}: admin = true needs server.secret_key_env (the master secret that encrypts API model keys)",
                    k.name
                ));
            }
        }
        for k in self.server.api_keys.iter().filter(|k| k.public) {
            if k.admin {
                e.push(format!("api key {}: public = true cannot be combined with admin = true", k.name));
            }
            if k.allowed_aliases.iter().any(|a| a == "*") {
                e.push(format!("api key {}: public = true needs explicit allowed_aliases (no \"*\")", k.name));
            }
        }
        if let Some(el) = &self.server.edge_listen {
            let same = |o: &str| el == o;
            if same(&self.server.listen) || same(&self.server.admin_listen) || self.server.compat_listen.as_deref().is_some_and(same) {
                e.push("server.edge_listen must be its own address (not listen, admin_listen or compat_listen)".to_string());
            }
        }
        if !(1..=crate::logring::MAX_LINES).contains(&self.server.log_ring_lines) {
            e.push(format!("server.log_ring_lines must be 1..={}", crate::logring::MAX_LINES));
        }
        for (n, m) in &self.models {
            if let Some(x) = m.park_extra_ram_mib {
                if m.park.unwrap_or(self.scheduler.default_park) == Park::Stop {
                    e.push(format!("model {n}: park_extra_ram_mib needs park != \"stop\" (it sizes the I6 guard of a park)"));
                }
                if x > m.host_ram_mib.saturating_mul(2) {
                    e.push(format!("model {n}: park_extra_ram_mib {x} is more than twice host_ram_mib {}", m.host_ram_mib));
                }
            }
            if m.tier != Tier::Remote && (m.daily_request_cap.is_some() || m.block_background) {
                e.push(format!("model {n}: daily_request_cap and block_background are cloud spend guards and need tier = \"remote\""));
            }
            if m.daily_request_cap == Some(0) {
                e.push(format!("model {n}: daily_request_cap must be >= 1 (omit it for no cap)"));
            }
            match m.tier {
                Tier::Remote => {
                    if m.base_url.is_none() {
                        e.push(format!("model {n}: remote needs base_url"));
                    }
                }
                _ if m.driver == DriverKind::Container => {
                    if m.base_url.is_none() {
                        e.push(format!("model {n}: container driver needs base_url (the engine's /v1 URL)"));
                    }
                    if m.container.is_none() {
                        e.push(format!("model {n}: container driver needs `container` (helper alias)"));
                    }
                    if m.helper_socket.is_none() && self.server.helper_socket.is_none() {
                        e.push(format!("model {n}: container driver needs helper_socket (model or server)"));
                    }
                }
                _ => {
                    if m.command.is_none() {
                        e.push(format!("model {n}: local model needs command"));
                    }
                    if m.port.is_none() {
                        e.push(format!("model {n}: local model needs port"));
                    }
                }
            }
            if let Some(p) = &m.health_path {
                if !p.starts_with('/') {
                    e.push(format!("model {n}: health_path must start with /"));
                }
            } else if m.tier == Tier::Remote && m.ready_json.is_some() {
                e.push(format!("model {n}: ready_json needs health_path"));
            }
            if m.slots_stats_path.as_deref().is_some_and(|p| !p.starts_with('/')) {
                e.push(format!("model {n}: slots_stats_path must start with /"));
            }
            if !(1..=60).contains(&m.health_timeout_s) {
                e.push(format!("model {n}: health_timeout_s must be 1..=60"));
            }
            if m.dependency_ready_timeout_s.is_some_and(|t| !(1..=3600).contains(&t)) {
                e.push(format!("model {n}: dependency_ready_timeout_s must be 1..=3600"));
            }
            for d in &m.depends_on {
                match self.models.get(d) {
                    None => e.push(format!("model {n}: depends_on unknown model {d}")),
                    Some(dm) if m.evict_all && dm.tier == Tier::GpuResident => {
                        e.push(format!("model {n}: evict_all model cannot depend on resident {d} it evicts"))
                    }
                    _ => {}
                }
            }
            if m.evict_all && !m.allow_evict_resident {
                e.push(format!("model {n}: evict_all requires allow_evict_resident"));
            }
            let park = m.park.unwrap_or(self.scheduler.default_park);
            if park == Park::Checkpoint && (m.park.is_some() || m.park_verified) {
                if m.driver != DriverKind::CudaCheckpoint {
                    e.push(format!("model {n}: park = \"checkpoint\" needs driver = \"cuda_checkpoint\""));
                } else if crate::drivers::cuda_checkpoint::resolve_bin(m.checkpoint_bin.as_deref().unwrap_or("cuda-checkpoint")).is_none() {
                    e.push(format!(
                        "model {n}: park = \"checkpoint\" but the checkpoint binary is missing (capabilities.checkpoint = false)"
                    ));
                }
            }
            if m.park == Some(Park::Sleep) && m.sleeping_json.is_none() && m.driver != DriverKind::EngineSleep {
                e.push(format!(
                    "model {n}: park = \"sleep\" needs sleeping_json (how the engine health reports it is asleep) or driver = \"engine_sleep\""
                ));
            }
            if let Some(se) = &m.sleep_endpoints {
                if m.driver != DriverKind::EngineSleep {
                    e.push(format!("model {n}: sleep_endpoints needs driver = \"engine_sleep\""));
                }
                if !se.sleep.starts_with('/') || !se.wake.starts_with('/') {
                    e.push(format!("model {n}: sleep_endpoints.sleep and .wake must start with /"));
                }
                if !se.sleep_body.is_object() || !se.wake_body.is_object() {
                    e.push(format!("model {n}: sleep_endpoints bodies must be JSON objects"));
                }
            }
            if let Some(f) = &m.cpu_fallback {
                if !self.models.contains_key(f) {
                    e.push(format!("model {n}: cpu_fallback {f} unknown"));
                }
            }
        }
        if self.scheduler.health_probe_failures == 0 || self.scheduler.health_probe_failures > 1000 {
            e.push("scheduler: health_probe_failures must be 1..=1000".to_string());
        }
        if self.scheduler.health_probe_interval_s > 86_400 {
            e.push("scheduler: health_probe_interval_s must be 0 (off) or at most 86400".to_string());
        }
        if !(1..=3600).contains(&self.scheduler.dependency_ready_timeout_s) {
            e.push("scheduler: dependency_ready_timeout_s must be 1..=3600".to_string());
        }
        let mut ports = BTreeMap::new();
        for (n, m) in &self.models {
            if let Some(p) = m.port {
                if let Some(o) = ports.insert(p, n.clone()) {
                    e.push(format!("port {p} used by {o} and {n}"));
                }
            }
        }
        for (a, al) in &self.aliases {
            let refs: Vec<&String> = match al {
                Alias::Active { fallback, .. } => vec![fallback],
                Alias::Affinity { candidates, preferred, .. } => candidates.iter().chain([preferred]).collect(),
                Alias::Pinned { target, fallbacks, .. } => [target].into_iter().chain(fallbacks.iter()).collect(),
                Alias::Spillover { primary, overflow_target, .. } => vec![primary, overflow_target],
            };
            for r in refs {
                if !has(r) {
                    e.push(format!("alias {a}: unknown target {r}"));
                }
            }
            if let Alias::Active { vision_target, swap_wait_ms, mode, defaults_profile, .. } = al {
                if (vision_target.is_some() || swap_wait_ms.is_some()) && *mode != crate::config::ActiveMode::Ride {
                    e.push(format!("alias {a}: vision_target / swap_wait_ms need mode = \"ride\""));
                }
                if swap_wait_ms == &Some(0) {
                    e.push(format!("alias {a}: swap_wait_ms must be > 0 (omit it for no bound)"));
                }
                if let Some(t) = vision_target {
                    match self.models.get(t) {
                        None => e.push(format!("alias {a}: vision_target {t} must be a model (unknown or an alias)")),
                        Some(m) => {
                            if !m.capabilities.iter().any(|c| c == "vision") {
                                e.push(format!("alias {a}: vision_target {t} lacks the `vision` capability"));
                            }
                            if defaults_profile.as_ref().is_some_and(|p| !m.profiles.contains_key(p)) {
                                e.push(format!("alias {a}: vision_target {t} lacks profile {}", defaults_profile.as_deref().unwrap_or("")));
                            }
                        }
                    }
                }
            }
            if let Alias::Active { fallback, .. } = al {
                if self.aliases.contains_key(fallback) {
                    e.push(format!("alias {a}: active fallback {fallback} must be a model, not an alias (it is booted directly)"));
                }
            }
            if let Alias::Active { fallback, defaults_profile: Some(pr), .. } = al {
                match self.models.get(fallback) {
                    Some(m) if !m.profiles.contains_key(pr) => e.push(format!("alias {a}: fallback {fallback} lacks profile {pr}")),
                    _ => {}
                }
                for (n, m) in &self.models {
                    if m.rideable && !m.profiles.contains_key(pr) {
                        e.push(format!("alias {a}: rideable model {n} lacks profile {pr}"));
                    }
                }
            }
            if self.alias_depth(a, 0) > 2 {
                e.push(format!("alias {a}: chain deeper than 2 or cyclic"));
            }
        }
        for n in self.scheduler.restore_order.iter().chain(self.scheduler.home_model.iter()) {
            if !self.models.contains_key(n) {
                e.push(format!("scheduler: unknown model {n} in restore_order/home_model"));
            }
        }
        self.validate_voice(&mut e);
        e
    }

    /// Non-fatal findings (logged at load, never block startup).
    pub fn warnings(&self) -> Vec<String> {
        let mut w = Vec::new();
        for (n, m) in &self.models {
            if m.driver == DriverKind::CapyFlash && !m.args.iter().any(|a| a.contains("unload-endpoints")) {
                w.push(format!("model {n}: driver capy_flash but no arg contains `unload-endpoints`: POST /unload and /load are off by default, park will fall back to stop"));
            }
            let park = m.park.unwrap_or(self.scheduler.default_park);
            if m.park_verified && park != Park::Stop && m.host_ram_mib == 0 {
                w.push(format!(
                    "model {n}: park_verified with park = {park:?} but host_ram_mib = 0: the RAM guard (I6) cannot size the retained memory"
                ));
            }
            if m.driver == DriverKind::EngineSleep && park != Park::Sleep {
                w.push(format!(
                    "model {n}: driver engine_sleep but park is {park:?}: the sleep/wake endpoints are never used (set park = \"sleep\")"
                ));
            }
            if m.driver == DriverKind::EngineSleep && m.ready_json.is_none() {
                w.push(format!("model {n}: driver engine_sleep without ready_json: after the wake call the router waits for a Ready health probe, which then says nothing about the weights being loaded"));
            }
            if m.park.is_some_and(|p| p != Park::Stop) && !m.park_verified {
                w.push(format!("model {n}: park = {:?} is ignored (stop is used) until park_verified = true", m.park.unwrap()));
            }
        }
        w.extend(self.ops_warnings());
        w
    }

    fn alias_depth(&self, name: &str, d: usize) -> usize {
        if d > 3 {
            return d;
        }
        let Some(al) = self.aliases.get(name) else { return d };
        let next: Vec<&String> = match al {
            Alias::Active { .. } => vec![],
            Alias::Affinity { candidates, preferred, .. } => candidates.iter().chain([preferred]).collect(),
            Alias::Pinned { target, fallbacks, .. } => [target].into_iter().chain(fallbacks.iter()).collect(),
            Alias::Spillover { primary, overflow_target, .. } => vec![primary, overflow_target],
        };
        next.into_iter().map(|t| self.alias_depth(t, d + 1)).max().unwrap_or(d + 1).max(d + 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn example_validates_clean() {
        let cfg = Config::parse(include_str!("../../config.example.toml")).unwrap();
        let errs = cfg.validate();
        assert!(errs.is_empty(), "{errs:#?}");
    }
    fn base(extra: &str) -> Config {
        Config::parse(&format!(
            r#"
[server]
listen="x"
admin_listen="y"
[hardware]
backend="mock"
[models.m]
tier="gpu_exclusive"
driver="cuda_checkpoint"
command="x"
port=1
upstream_model="m"
{extra}
"#
        ))
        .unwrap()
    }
    #[test]
    fn checkpoint_park_needs_binary_and_driver() {
        let e = base("park=\"checkpoint\"\ncheckpoint_bin=\"/nonexistent/cuda-checkpoint\"").validate();
        assert!(e.iter().any(|x| x.contains("binary is missing")), "{e:?}");
        assert!(base("park=\"checkpoint\"\ncheckpoint_bin=\"/bin/sh\"").validate().is_empty());
        let mut c = base("park=\"checkpoint\"\ncheckpoint_bin=\"/bin/sh\"");
        c.models.get_mut("m").unwrap().driver = DriverKind::Process;
        assert!(c.validate().iter().any(|x| x.contains("needs driver")));
    }
    #[test]
    fn sleep_park_needs_sleeping_json_and_capy_warns_without_flag() {
        assert!(base("park=\"sleep\"").validate().iter().any(|x| x.contains("sleeping_json")));
        assert!(base("park=\"sleep\"\nsleeping_json={state=\"sleeping\"}").validate().is_empty());
        let mut c = base("");
        c.models.get_mut("m").unwrap().driver = DriverKind::CapyFlash;
        assert!(c.warnings().iter().any(|x| x.contains("unload-endpoints")));
        c.models.get_mut("m").unwrap().args = vec!["--unload-endpoints".into()];
        assert!(!c.warnings().iter().any(|x| x.contains("unload-endpoints")));
    }
    #[test]
    fn engine_sleep_park_and_endpoints_are_validated() {
        let mut c = base("park=\"sleep\"\nsleep_endpoints={ sleep=\"/sleep\" }");
        c.models.get_mut("m").unwrap().driver = DriverKind::EngineSleep;
        assert!(c.validate().is_empty(), "{:?}", c.validate());
        c.models.get_mut("m").unwrap().sleep_endpoints.as_mut().unwrap().wake = "wake".into();
        assert!(c.validate().iter().any(|x| x.contains("must start with /")));
        c.models.get_mut("m").unwrap().sleep_endpoints.as_mut().unwrap().wake = "/wake".into();
        c.models.get_mut("m").unwrap().driver = DriverKind::Process;
        assert!(c.validate().iter().any(|x| x.contains("needs driver = \"engine_sleep\"")));
    }
    #[test]
    fn detects_problems() {
        let mut cfg = Config::parse(include_str!("../../config.example.toml")).unwrap();
        cfg.models.get_mut("mistral-5-nano").unwrap().depends_on.push("whisper-cpp".into());
        cfg.aliases.insert(
            "bad".into(),
            Alias::Pinned { target: "nope".into(), fallbacks: vec![], defaults: Default::default(), io: Default::default() },
        );
        let errs = cfg.validate();
        assert!(errs.iter().any(|e| e.contains("cannot depend on resident")));
        assert!(errs.iter().any(|e| e.contains("unknown target nope")));
    }
}
