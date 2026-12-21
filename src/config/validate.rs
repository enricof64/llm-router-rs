//! Load-time validation. Returns every problem found, so the UI/CLI can show them all at once.
use super::*;

impl Config {
    pub fn validate(&self) -> Vec<String> {
        let mut e = Vec::new();
        let has = |n: &str| self.models.contains_key(n) || self.aliases.contains_key(n);
        for (n, m) in &self.models {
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
            if let Some(f) = &m.cpu_fallback {
                if !self.models.contains_key(f) {
                    e.push(format!("model {n}: cpu_fallback {f} unknown"));
                }
            }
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
        e
    }

    fn alias_depth(&self, name: &str, d: usize) -> usize {
        if d > 3 {
            return d;
        }
        let Some(al) = self.aliases.get(name) else { return d };
        let next: Vec<&String> = match al {
            Alias::Active { .. } | Alias::Affinity { .. } => vec![],
            Alias::Pinned { target, .. } => vec![target],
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
    #[test]
    fn detects_problems() {
        let mut cfg = Config::parse(include_str!("../../config.example.toml")).unwrap();
        cfg.models.get_mut("mistral-5-nano").unwrap().depends_on.push("whisper-cpp".into());
        cfg.aliases.insert("bad".into(), Alias::Pinned { target: "nope".into(), fallbacks: vec![], defaults: Default::default() });
        let errs = cfg.validate();
        assert!(errs.iter().any(|e| e.contains("cannot depend on resident")));
        assert!(errs.iter().any(|e| e.contains("unknown target nope")));
    }
}
