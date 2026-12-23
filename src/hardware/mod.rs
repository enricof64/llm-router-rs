//! Hardware monitor: per-GPU VRAM + host memory budget. NVML impl behind the `nvml` feature.
use serde::Serialize;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Debug, Clone, Serialize)]
pub struct GpuStats {
    pub index: u32,
    pub uuid: String,
    pub total_mib: u64,
    pub used_mib: u64,
    pub free_mib: u64,
}

pub trait HardwareMonitor: Send + Sync {
    fn gpus(&self) -> anyhow::Result<Vec<GpuStats>>;
    fn mem_available_mib(&self) -> anyhow::Result<u64>;
    /// Effective RAM budget: min(MemAvailable, cgroup headroom). Pinned memory counts against the cgroup.
    fn mem_budget_mib(&self) -> anyhow::Result<u64> {
        self.mem_available_mib()
    }
}

/// Scriptable monitor for tests and GPU-less dev machines.
pub struct MockMonitor {
    gpus: Mutex<Vec<GpuStats>>,
    mem_mib: AtomicU64,
}

impl MockMonitor {
    pub fn new(gpus: Vec<GpuStats>, mem_mib: u64) -> Self {
        Self { gpus: Mutex::new(gpus), mem_mib: AtomicU64::new(mem_mib) }
    }
    pub fn set_free(&self, uuid: &str, free_mib: u64) {
        for g in self.gpus.lock().unwrap().iter_mut() {
            if g.uuid == uuid {
                g.free_mib = free_mib;
                g.used_mib = g.total_mib.saturating_sub(free_mib);
            }
        }
    }
    pub fn set_mem(&self, mib: u64) {
        self.mem_mib.store(mib, Ordering::Relaxed);
    }
}

impl HardwareMonitor for MockMonitor {
    fn gpus(&self) -> anyhow::Result<Vec<GpuStats>> {
        Ok(self.gpus.lock().unwrap().clone())
    }
    fn mem_available_mib(&self) -> anyhow::Result<u64> {
        Ok(self.mem_mib.load(Ordering::Relaxed))
    }
}

/// Linux host monitor: /proc/meminfo + cgroup v2 limits; GPUs through NVML when compiled in.
pub struct SystemMonitor;

impl HardwareMonitor for SystemMonitor {
    fn gpus(&self) -> anyhow::Result<Vec<GpuStats>> {
        #[cfg(feature = "nvml")]
        let r = nvml::read_gpus();
        #[cfg(not(feature = "nvml"))]
        let r = Ok(Vec::new());
        r
    }
    fn mem_available_mib(&self) -> anyhow::Result<u64> {
        let t = std::fs::read_to_string("/proc/meminfo")?;
        parse_mem_available_mib(&t).ok_or_else(|| anyhow::anyhow!("MemAvailable missing"))
    }
    fn mem_budget_mib(&self) -> anyhow::Result<u64> {
        let avail = self.mem_available_mib()?;
        let own = std::fs::read_to_string("/proc/self/cgroup");
        let own = match &own {
            Ok(t) => Some(t.as_str()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => anyhow::bail!("/proc/self/cgroup: {e}"),
        };
        Ok(match cgroup_headroom_mib(std::path::Path::new("/sys/fs/cgroup"), own)? {
            Some(h) => avail.min(h),
            None => avail,
        })
    }
}

/// Read one cgroup-v2 counter file: `Ok(None)` when it does not exist (controller not enabled there, or the root cgroup),
/// `Ok(Some(None))` for the literal `max`, `Ok(Some(Some(n)))` for a number; unreadable or malformed content is an error.
fn read_cg_value(path: &std::path::Path) -> anyhow::Result<Option<Option<u64>>> {
    let t = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => anyhow::bail!("{}: {e}", path.display()),
    };
    let t = t.trim();
    if t == "max" {
        return Ok(Some(None));
    }
    t.parse::<u64>().map(|n| Some(Some(n))).map_err(|_| anyhow::anyhow!("{}: malformed value {t:?}", path.display()))
}

/// Smallest memory headroom (MiB) over the process's own cgroup and every ancestor up to the mount root `root`
/// (`memory.max - memory.current`, the nearest tight limit wins). `proc_self_cgroup` is the text of `/proc/self/cgroup`; its
/// unified (`0::`) line names the cgroup, relative to the root of this mount. `None` = no limit anywhere (all `max`, or no
/// v2 membership known, in which case only the mount root is examined). A limit with unreadable or malformed counters is an
/// error rather than "unlimited".
pub fn cgroup_headroom_mib(root: &std::path::Path, proc_self_cgroup: Option<&str>) -> anyhow::Result<Option<u64>> {
    let rel = proc_self_cgroup.and_then(|t| t.lines().find_map(|l| l.strip_prefix("0::"))).map(|p| p.trim().trim_end_matches(" (deleted)"));
    let mut dirs = vec![root.to_path_buf()];
    if let Some(rel) = rel {
        let mut cur = root.to_path_buf();
        for c in rel.split('/').filter(|c| !c.is_empty()) {
            anyhow::ensure!(c != "." && c != "..", "unsafe component in /proc/self/cgroup path {rel:?}");
            cur.push(c);
            dirs.push(cur.clone());
        }
    }
    let mut best: Option<u64> = None;
    for d in dirs {
        let Some(Some(max)) = read_cg_value(&d.join("memory.max"))? else { continue };
        let cur = read_cg_value(&d.join("memory.current"))?
            .and_then(|c| c)
            .ok_or_else(|| anyhow::anyhow!("{}: memory.current missing or max while memory.max is set", d.display()))?;
        let h = max.saturating_sub(cur) / (1024 * 1024);
        best = Some(best.map_or(h, |b| b.min(h)));
    }
    Ok(best)
}

/// Parse `MemAvailable` (kB) out of /proc/meminfo text, return MiB.
pub fn parse_mem_available_mib(meminfo: &str) -> Option<u64> {
    meminfo.lines().find_map(|l| {
        let rest = l.strip_prefix("MemAvailable:")?;
        let kb: u64 = rest.trim().trim_end_matches("kB").trim().parse().ok()?;
        Some(kb / 1024)
    })
}

/// A lazily created handle that is kept between calls and dropped (so the next call re-creates it) after any error,
/// e.g. a driver reload. Generic so the policy is testable without a GPU.
pub struct Cached<T> {
    slot: Mutex<Option<T>>,
}

impl<T> Cached<T> {
    pub const fn new() -> Self {
        Self { slot: Mutex::new(None) }
    }
    pub fn with<R>(&self, init: impl FnOnce() -> anyhow::Result<T>, f: impl FnOnce(&T) -> anyhow::Result<R>) -> anyhow::Result<R> {
        let mut g = self.slot.lock().unwrap_or_else(|p| p.into_inner());
        if g.is_none() {
            *g = Some(init()?);
        }
        let r = f(g.as_ref().expect("just set"));
        if r.is_err() {
            *g = None;
        }
        r
    }
}

impl<T> Default for Cached<T> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "nvml")]
pub mod nvml {
    use super::{Cached, GpuStats};
    /// One NVML instance for the process: `Nvml::init()` per read (UI polling, every scrape, 250 ms during a swap) is wasteful.
    static NVML: Cached<nvml_wrapper::Nvml> = Cached::new();
    pub fn read_gpus() -> anyhow::Result<Vec<GpuStats>> {
        NVML.with(
            || Ok(nvml_wrapper::Nvml::init()?),
            |n| {
                let mut out = Vec::new();
                for i in 0..n.device_count()? {
                    let d = n.device_by_index(i)?;
                    let m = d.memory_info()?;
                    const MIB: u64 = 1024 * 1024;
                    out.push(GpuStats {
                        index: i,
                        uuid: d.uuid()?,
                        total_mib: m.total / MIB,
                        used_mib: m.used / MIB,
                        free_mib: m.free / MIB,
                    });
                }
                Ok(out)
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cached_handle_is_created_once_and_recreated_after_error() {
        use std::sync::atomic::AtomicUsize;
        let inits = AtomicUsize::new(0);
        let c: Cached<usize> = Cached::new();
        let init = || Ok(inits.fetch_add(1, Ordering::SeqCst));
        for _ in 0..5 {
            c.with(init, |_| Ok(())).unwrap();
        }
        assert_eq!(inits.load(Ordering::SeqCst), 1, "handle must be reused across reads");
        assert!(c.with(init, |_| -> anyhow::Result<()> { anyhow::bail!("driver gone") }).is_err());
        c.with(init, |h| {
            assert_eq!(*h, 1);
            Ok(())
        })
        .unwrap();
        assert_eq!(inits.load(Ordering::SeqCst), 2, "an error drops the handle so the next read re-inits");
    }

    fn tree(levels: &[(&str, Option<&str>, Option<&str>)]) -> std::path::PathBuf {
        use std::sync::atomic::AtomicUsize;
        static N: AtomicUsize = AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!("vrcg-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
        for (rel, max, cur) in levels {
            let d = root.join(rel);
            std::fs::create_dir_all(&d).unwrap();
            if let Some(m) = max {
                std::fs::write(d.join("memory.max"), format!("{m}\n")).unwrap();
            }
            if let Some(c) = cur {
                std::fs::write(d.join("memory.current"), format!("{c}\n")).unwrap();
            }
        }
        root
    }
    const GIB: u64 = 1024 * 1024 * 1024;

    #[test]
    fn cgroup_headroom_uses_the_own_cgroup_and_the_tightest_ancestor() {
        let g = |n: u64| (n * GIB).to_string();
        let root = tree(&[
            ("", None, None),                                            // the root cgroup has no memory.max
            ("system.slice", Some(&g(10)), Some(&g(8))),                 // ancestor: 2 GiB left
            ("system.slice/router.service", Some(&g(100)), Some(&g(1))), // own: 99 GiB left
        ]);
        let own = "0::/system.slice/router.service\n";
        assert_eq!(cgroup_headroom_mib(&root, Some(own)).unwrap(), Some(2048), "the tight ancestor wins");
        // own cgroup unlimited, ancestor limited: still the ancestor
        std::fs::write(root.join("system.slice/router.service/memory.max"), "max\n").unwrap();
        assert_eq!(cgroup_headroom_mib(&root, Some(own)).unwrap(), Some(2048));
        // everything unlimited
        std::fs::write(root.join("system.slice/memory.max"), "max\n").unwrap();
        assert_eq!(cgroup_headroom_mib(&root, Some(own)).unwrap(), None);
        // a namespaced process sees "/" as its own cgroup: only the mount root is examined
        let ns = tree(&[("", Some(&g(4)), Some(&g(1)))]);
        assert_eq!(cgroup_headroom_mib(&ns, Some("0::/\n")).unwrap(), Some(3072));
        // no v2 line (v1/hybrid) or no /proc/self/cgroup: mount root only
        assert_eq!(cgroup_headroom_mib(&ns, Some("12:memory:/x\n")).unwrap(), Some(3072));
        assert_eq!(cgroup_headroom_mib(&ns, None).unwrap(), Some(3072));
        // over its limit: zero headroom, no underflow
        std::fs::write(ns.join("memory.current"), g(9)).unwrap();
        assert_eq!(cgroup_headroom_mib(&ns, None).unwrap(), Some(0));
    }

    #[test]
    fn cgroup_headroom_distinguishes_max_from_malformed_or_unreadable() {
        let root = tree(&[("a", Some("garbage"), Some("5"))]);
        assert!(cgroup_headroom_mib(&root, Some("0::/a\n")).is_err(), "malformed limit is not 'unlimited'");
        let root = tree(&[("a", Some("1073741824"), None)]);
        assert!(cgroup_headroom_mib(&root, Some("0::/a\n")).is_err(), "a limit without a usable memory.current is an error");
        let root = tree(&[("a", Some("1073741824"), Some("max"))]);
        assert!(cgroup_headroom_mib(&root, Some("0::/a\n")).is_err());
        let root = tree(&[("a", Some("max"), None)]);
        assert_eq!(cgroup_headroom_mib(&root, Some("0::/a\n")).unwrap(), None, "max = unlimited");
        assert!(cgroup_headroom_mib(&root, Some("0::/../etc\n")).is_err(), "no path escape");
    }

    #[test]
    fn meminfo_parse() {
        assert_eq!(parse_mem_available_mib("MemTotal: 1 kB\nMemAvailable:   2097152 kB\n"), Some(2048));
        assert_eq!(parse_mem_available_mib("nothing"), None);
    }
}
