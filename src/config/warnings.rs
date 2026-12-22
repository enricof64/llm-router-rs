//! Non-fatal config advice (`Config::warnings`): things that parse and validate but are likely operational mistakes.
//! Surfaced in the validate API response (`warnings`) and the UI config page; never block an apply.
use super::*;

impl Config {
    /// Operational advice, appended to `Config::warnings`.
    pub(super) fn ops_warnings(&self) -> Vec<String> {
        let mut w = Vec::new();
        for (n, m) in &self.models {
            if m.tier == Tier::GpuExclusive && m.min_free_mib.is_empty() {
                w.push(format!(
                    "model {n}: gpu_exclusive without min_free_mib: the router never measures free VRAM before starting it, so a stale or foreign allocation is only found when the engine fails to load"
                ));
            }
            if m.tier != Tier::Remote {
                let hard = m.args.iter().enumerate().any(|(i, a)| {
                    let (flag, val) = match a.split_once('=') {
                        Some((f, v)) => (f, Some(v)),
                        None => (a.as_str(), m.args.get(i + 1).map(String::as_str)),
                    };
                    flag == "--vram-reserve-mib" && !val.is_some_and(|v| v.contains("{vram_reserve_mib}"))
                });
                if hard {
                    w.push(format!(
                        "model {n}: args hard-code --vram-reserve-mib; use {{vram_reserve_mib}} so the value follows the residents' reserved_vram_mib"
                    ));
                }
                if !self.hardware.gpus.is_empty() {
                    if let Some(v) = m.env.get("CUDA_VISIBLE_DEVICES") {
                        if !v.is_empty() && v.split(',').all(|p| !p.trim().is_empty() && p.trim().chars().all(|c| c.is_ascii_digit())) {
                            w.push(format!(
                                "model {n}: env CUDA_VISIBLE_DEVICES pins GPU by numeric index ({v}) but hardware.gpus knows UUIDs: indices can change across boots, prefer the UUID"
                            ));
                        }
                    }
                }
            }
        }
        if self.server.shutdown_drain_s > MAX_DRAIN_FOR_120S_GRACE {
            w.push(format!(
                "server.shutdown_drain_s = {} leaves too little of a 120 s container stop grace for the final backend stops (about 35 s): keep it <= {MAX_DRAIN_FOR_120S_GRACE}",
                self.server.shutdown_drain_s
            ));
        }
        w
    }
}

/// `shutdown_drain_s` + the final pool wait (10 s) + the drivers' stop grace (TERM 15 s + KILL confirm 10 s) must fit 120 s.
const MAX_DRAIN_FOR_120S_GRACE: u64 = 80;

#[cfg(test)]
mod tests {
    use super::*;

    const HEAD: &str =
        "[server]\nlisten=\"x\"\nadmin_listen=\"y\"\n[hardware]\nbackend=\"mock\"\n[[hardware.gpus]]\nid=\"gpu0\"\nuuid=\"GPU-1\"\n";
    fn cfg(model: &str) -> Config {
        Config::parse(&format!("{HEAD}[models.m]\ndriver=\"process\"\ncommand=\"x\"\nport=1\nupstream_model=\"m\"\n{model}")).unwrap()
    }

    #[test]
    fn exclusive_without_min_free_warns_and_with_it_does_not() {
        assert!(cfg("tier=\"gpu_exclusive\"").ops_warnings().iter().any(|w| w.contains("min_free_mib")));
        assert!(cfg("tier=\"gpu_exclusive\"\nmin_free_mib={gpu0=100}").ops_warnings().is_empty());
        assert!(cfg("tier=\"gpu_resident\"").ops_warnings().is_empty());
    }

    #[test]
    fn hardcoded_vram_reserve_warns_template_does_not() {
        let base = "tier=\"gpu_resident\"\n";
        assert!(cfg(&format!("{base}args=[\"--vram-reserve-mib\",\"2048\"]")).ops_warnings().iter().any(|w| w.contains("hard-code")));
        assert!(cfg(&format!("{base}args=[\"--vram-reserve-mib=2048\"]")).ops_warnings().iter().any(|w| w.contains("hard-code")));
        assert!(cfg(&format!("{base}args=[\"--vram-reserve-mib\",\"{{vram_reserve_mib}}\"]")).ops_warnings().is_empty());
        assert!(cfg(&format!("{base}args=[\"--vram-reserve-mib={{vram_reserve_mib}}\"]")).ops_warnings().is_empty());
    }

    #[test]
    fn numeric_cuda_visible_devices_warns_uuid_does_not() {
        let base = "tier=\"gpu_resident\"\n";
        assert!(
            cfg(&format!("{base}env={{CUDA_VISIBLE_DEVICES=\"1\"}}")).ops_warnings().iter().any(|w| w.contains("CUDA_VISIBLE_DEVICES"))
        );
        assert!(cfg(&format!("{base}env={{CUDA_VISIBLE_DEVICES=\"GPU-1\"}}")).ops_warnings().is_empty());
        // no UUIDs known: nothing to prefer
        let t = format!("{HEAD}[models.m]\ntier=\"gpu_resident\"\ndriver=\"process\"\ncommand=\"x\"\nport=1\nupstream_model=\"m\"\nenv={{CUDA_VISIBLE_DEVICES=\"1\"}}\n")
            .replace("[[hardware.gpus]]\nid=\"gpu0\"\nuuid=\"GPU-1\"\n", "");
        assert!(Config::parse(&t).unwrap().ops_warnings().is_empty());
    }
}
