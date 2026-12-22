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
        let max = std::fs::read_to_string("/sys/fs/cgroup/memory.max").ok();
        let cur = std::fs::read_to_string("/sys/fs/cgroup/memory.current").ok();
        Ok(match (max.as_deref().map(str::trim), cur.as_deref().map(str::trim)) {
            (Some(m), Some(c)) => match (m.parse::<u64>(), c.parse::<u64>()) {
                (Ok(m), Ok(c)) => avail.min(m.saturating_sub(c) / (1024 * 1024)),
                _ => avail, // "max" = unlimited
            },
            _ => avail,
        })
    }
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

    #[test]
    fn meminfo_parse() {
        assert_eq!(parse_mem_available_mib("MemTotal: 1 kB\nMemAvailable:   2097152 kB\n"), Some(2048));
        assert_eq!(parse_mem_available_mib("nothing"), None);
    }
}
