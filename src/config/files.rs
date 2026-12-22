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

/// Create a fresh file in `dir` with `create_new` (O_EXCL: never follows a symlink, never reuses an existing name), under an
/// unpredictable name, mode 0600 at creation. Returns the path and the open handle.
fn create_temp(dir: &Path, name: &str, tag: &str) -> anyhow::Result<(PathBuf, std::fs::File)> {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    use std::os::unix::fs::OpenOptionsExt;
    for _ in 0..32 {
        let mut h = RandomState::new().build_hasher();
        h.write_u128(SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0));
        h.write_u32(std::process::id());
        let tmp = dir.join(format!(".{name}.{tag}-{:016x}", h.finish()));
        match std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&tmp) {
            Ok(f) => return Ok((tmp, f)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    }
    anyhow::bail!("could not create a temporary file next to the config")
}

/// Write `text` next to `path` and rename it over the target, so readers never see a half-written file. The temporary file is
/// created exclusively under a random name; the mode of an existing target is applied before any content is written.
pub fn write_atomic(path: &Path, text: &str) -> anyhow::Result<()> {
    use std::io::Write;
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let (tmp, mut f) = create_temp(dir, &file_name(path)?, "tmp")?;
    let res = (|| -> anyhow::Result<()> {
        if let Ok(m) = std::fs::metadata(path) {
            f.set_permissions(m.permissions())?;
        }
        f.write_all(text.as_bytes())?;
        f.sync_all()?;
        Ok(())
    })();
    drop(f);
    if let Err(e) = res.and_then(|()| std::fs::rename(&tmp, path).map_err(Into::into)) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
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
    // Exclusive creation (never follows a planted symlink); the source's mode is applied before any content is copied.
    let target = dir.join(&bak);
    let mut src = std::fs::File::open(path)?;
    let mut dst = {
        use std::os::unix::fs::OpenOptionsExt;
        std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&target)?
    };
    let copied = (|| -> anyhow::Result<()> {
        dst.set_permissions(src.metadata()?.permissions())?;
        std::io::copy(&mut src, &mut dst)?;
        dst.sync_all()?;
        Ok(())
    })();
    if let Err(e) = copied {
        let _ = std::fs::remove_file(&target);
        return Err(e);
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt, symlink};

    fn dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("vr-files-{tag}-{}-{}", std::process::id(), now_ms()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }
    fn mode(p: &Path) -> u32 {
        std::fs::metadata(p).unwrap().permissions().mode() & 0o777
    }
    fn private_file(p: &Path, text: &str) {
        let mut f = std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(p).unwrap();
        std::io::Write::write_all(&mut f, text.as_bytes()).unwrap();
        std::fs::set_permissions(p, std::fs::Permissions::from_mode(0o600)).unwrap();
    }

    #[test]
    fn write_and_backup_keep_a_private_mode() {
        let d = dir("mode");
        let p = d.join("router.toml");
        private_file(&p, "old");
        let bak = make_backup(&p).unwrap().unwrap();
        assert_eq!(mode(&d.join(&bak)), 0o600, "backup must copy the mode");
        write_atomic(&p, "new").unwrap();
        assert_eq!(std::fs::read_to_string(&p).unwrap(), "new");
        assert_eq!(mode(&p), 0o600, "replacement must keep the original mode");
        // restoring a backup goes through the same path
        write_atomic(&p, &std::fs::read_to_string(d.join(&bak)).unwrap()).unwrap();
        assert_eq!(mode(&p), 0o600);
        // a new file (no original) is never group/world readable
        let q = d.join("fresh.toml");
        write_atomic(&q, "x").unwrap();
        assert_eq!(mode(&q) & 0o077, 0);
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn planted_symlinks_are_not_followed() {
        let d = dir("link");
        let p = d.join("router.toml");
        private_file(&p, "old");
        let victim = d.join("victim.txt");
        std::fs::write(&victim, "precious").unwrap();
        // the old predictable temp name, and a predictable backup name
        symlink(&victim, d.join(format!(".router.toml.tmp-{}", std::process::id()))).unwrap();
        for ms in 0..3u64 {
            symlink(&victim, d.join(format!("router.toml.bak-{}", now_ms() + ms))).unwrap();
        }
        write_atomic(&p, "new").unwrap();
        let _ = make_backup(&p);
        assert_eq!(std::fs::read_to_string(&victim).unwrap(), "precious");
        assert_eq!(std::fs::read_to_string(&p).unwrap(), "new");
        std::fs::remove_dir_all(&d).ok();
    }
}
