//! Config file handling for the reload API: atomic write, timestamped backups, backup history.
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize)]
pub struct BackupInfo {
    pub name: String,
    pub size_bytes: u64,
    /// Milliseconds since the Unix epoch, taken from the name.
    pub timestamp_ms: u64,
}

fn file_name(path: &Path) -> anyhow::Result<String> {
    path.file_name().and_then(|n| n.to_str()).map(str::to_string).ok_or_else(|| anyhow::anyhow!("config path has no file name"))
}

/// Write `text` next to `path` and rename it over the target, so readers never see a half-written file.
pub fn write_atomic(path: &Path, text: &str) -> anyhow::Result<()> {
    use std::io::Write;
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let tmp = dir.join(format!(".{}.tmp-{}", file_name(path)?, std::process::id()));
    let mut f = std::fs::File::create(&tmp)?;
    f.write_all(text.as_bytes())?;
    f.sync_all()?;
    drop(f);
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e.into());
    }
    if let Ok(d) = std::fs::File::open(dir) {
        let _ = d.sync_all();
    }
    Ok(())
}

fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

/// Copy the current file to `<file>.bak-<ms>` (bumping the stamp until the name is free). `None` if there is no file yet.
pub fn make_backup(path: &Path) -> anyhow::Result<Option<String>> {
    if !path.exists() {
        return Ok(None);
    }
    let name = file_name(path)?;
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let mut ts = now_ms();
    // Never overwrite an older backup, and keep stamps strictly increasing so "newest" is well defined.
    if let Some(last) = list_backups(path)?.first() {
        ts = ts.max(last.timestamp_ms + 1);
    }
    let bak = loop {
        let b = format!("{name}.bak-{ts}");
        if !dir.join(&b).exists() {
            break b;
        }
        ts += 1;
    };
    std::fs::copy(path, dir.join(&bak))?;
    Ok(Some(bak))
}

/// Backups of `path`, newest first.
pub fn list_backups(path: &Path) -> anyhow::Result<Vec<BackupInfo>> {
    let name = file_name(path)?;
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let prefix = format!("{name}.bak-");
    let mut v = Vec::new();
    for e in std::fs::read_dir(dir)? {
        let e = e?;
        let n = e.file_name().to_string_lossy().to_string();
        if let Some(ts) = n.strip_prefix(&prefix).and_then(parse_stamp) {
            v.push(BackupInfo { name: n, size_bytes: e.metadata().map(|m| m.len()).unwrap_or(0), timestamp_ms: ts });
        }
    }
    v.sort_by_key(|a| std::cmp::Reverse(a.timestamp_ms));
    Ok(v)
}

fn parse_stamp(s: &str) -> Option<u64> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse().ok()
}

/// Keep the newest `keep` backups, delete the rest. Returns the deleted names.
pub fn prune_backups(path: &Path, keep: usize) -> anyhow::Result<Vec<String>> {
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let mut gone = Vec::new();
    for b in list_backups(path)?.into_iter().skip(keep) {
        if std::fs::remove_file(dir.join(&b.name)).is_ok() {
            gone.push(b.name);
        }
    }
    Ok(gone)
}

/// Resolve a backup name from the API to a path, accepting only exactly `<file name>.bak-<digits>` in the config directory
/// (no separators, no `..`).
pub fn backup_path(path: &Path, backup: &str) -> Option<PathBuf> {
    let name = file_name(path).ok()?;
    let stamp = backup.strip_prefix(&format!("{name}.bak-"))?;
    parse_stamp(stamp)?;
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    Some(dir.join(backup))
}
