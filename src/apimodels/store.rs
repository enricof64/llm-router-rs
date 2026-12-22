//! Persistent store of the dynamic state (SQLite): API model deployments (API keys encrypted at rest), key permission
//! overlays and the spend ledger. One file, `<state_dir>/api-models.sqlite`, mode 0600.
//!
//! Encryption: XChaCha20-Poly1305 with a 256-bit key derived as `SHA-256("vram-router/api-models/v1" || secret)`, a fresh
//! random 192-bit nonce per value, and the deployment id as associated data (a ciphertext cannot be moved to another row).
//! A canary value written on first open proves the secret on every later open, so a wrong secret fails at startup with a
//! clear message instead of failing per request. The derivation is deliberately simple: the secret is expected to be a
//! high-entropy random string, not a human password.
use chacha20poly1305::aead::{Aead, KeyInit, OsRng, Payload, rand_core::RngCore};
use chacha20poly1305::{XChaCha20Poly1305, XNonce};
use rusqlite::{Connection, OptionalExtension, params};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::path::Path;
use std::sync::Mutex;

pub const DB_FILE: &str = "api-models.sqlite";
const CANARY: &[u8] = b"vram-router api-models canary";

pub struct Crypto(XChaCha20Poly1305);

impl Crypto {
    pub fn new(secret: &str) -> Self {
        let mut h = Sha256::new();
        h.update(b"vram-router/api-models/v1");
        h.update(secret.as_bytes());
        let key = h.finalize();
        Crypto(XChaCha20Poly1305::new(&key))
    }
    /// Returns `nonce || ciphertext`.
    pub fn seal(&self, plain: &[u8], aad: &[u8]) -> Vec<u8> {
        let mut nonce = [0u8; 24];
        OsRng.fill_bytes(&mut nonce);
        let ct = self.0.encrypt(XNonce::from_slice(&nonce), Payload { msg: plain, aad }).expect("encryption cannot fail");
        let mut out = nonce.to_vec();
        out.extend(ct);
        out
    }
    pub fn open(&self, sealed: &[u8], aad: &[u8]) -> Option<Vec<u8>> {
        if sealed.len() < 24 + 16 {
            return None;
        }
        let (n, ct) = sealed.split_at(24);
        self.0.decrypt(XNonce::from_slice(n), Payload { msg: ct, aad }).ok()
    }
}

/// A stored deployment before it is turned into a `Dep` (the key is already decrypted).
pub struct Row {
    pub id: String,
    pub model_name: String,
    pub params: Map<String, Value>,
    pub info: Map<String, Value>,
    pub key: String,
    pub created_ms: u64,
    pub window_start_ms: u64,
    pub spend_window: f64,
    pub spend_total: f64,
}

pub struct Store {
    conn: Mutex<Connection>,
    crypto: Crypto,
}

fn e<T: std::fmt::Display>(x: T) -> String {
    x.to_string()
}

impl Store {
    /// `dir = None` keeps everything in memory (tests, config without a file).
    pub fn open(dir: Option<&Path>, secret: &str) -> Result<Store, String> {
        let conn = match dir {
            Some(d) => {
                std::fs::create_dir_all(d).map_err(|x| format!("cannot create state dir {}: {x}", d.display()))?;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let _ = std::fs::set_permissions(d, std::fs::Permissions::from_mode(0o700));
                }
                let f = d.join(DB_FILE);
                let c = Connection::open(&f).map_err(|x| format!("cannot open {}: {x}", f.display()))?;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let _ = std::fs::set_permissions(&f, std::fs::Permissions::from_mode(0o600));
                }
                c
            }
            None => Connection::open_in_memory().map_err(e)?,
        };
        conn.busy_timeout(std::time::Duration::from_secs(5)).map_err(e)?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v BLOB NOT NULL);
             CREATE TABLE IF NOT EXISTS models (
                id TEXT PRIMARY KEY, model_name TEXT NOT NULL, params TEXT NOT NULL, info TEXT NOT NULL,
                key_sealed BLOB NOT NULL, created_ms INTEGER NOT NULL,
                window_start_ms INTEGER NOT NULL, spend_window REAL NOT NULL DEFAULT 0, spend_total REAL NOT NULL DEFAULT 0);
             CREATE TABLE IF NOT EXISTS key_overlay (key_hash TEXT PRIMARY KEY, models TEXT NOT NULL);",
        )
        .map_err(e)?;
        let s = Store { conn: Mutex::new(conn), crypto: Crypto::new(secret) };
        s.check_canary()?;
        Ok(s)
    }

    fn check_canary(&self) -> Result<(), String> {
        let c = self.conn.lock().unwrap();
        let have: Option<Vec<u8>> = c.query_row("SELECT v FROM meta WHERE k='canary'", [], |r| r.get(0)).optional().map_err(e)?;
        match have {
            Some(sealed) => match self.crypto.open(&sealed, b"canary") {
                Some(p) if p == CANARY => Ok(()),
                _ => Err("the API model store was written with a different secret key: check the env var named by server.secret_key_env \
                          (the stored API keys cannot be decrypted with this one)"
                    .into()),
            },
            None => {
                c.execute("INSERT INTO meta (k, v) VALUES ('canary', ?1)", params![self.crypto.seal(CANARY, b"canary")]).map_err(e)?;
                Ok(())
            }
        }
    }

    pub fn load_models(&self) -> Result<Vec<Row>, String> {
        let c = self.conn.lock().unwrap();
        let mut st = c
            .prepare("SELECT id, model_name, params, info, key_sealed, created_ms, window_start_ms, spend_window, spend_total FROM models ORDER BY id")
            .map_err(e)?;
        let rows = st
            .query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, Vec<u8>>(4)?,
                    r.get::<_, i64>(5)?,
                    r.get::<_, i64>(6)?,
                    r.get::<_, f64>(7)?,
                    r.get::<_, f64>(8)?,
                ))
            })
            .map_err(e)?;
        let mut out = Vec::new();
        for r in rows {
            let (id, model_name, params, info, sealed, created, ws, sw, stot) = r.map_err(e)?;
            let key = self
                .crypto
                .open(&sealed, id.as_bytes())
                .and_then(|b| String::from_utf8(b).ok())
                .ok_or_else(|| format!("cannot decrypt the API key of deployment {id}"))?;
            out.push(Row {
                id,
                model_name,
                params: serde_json::from_str(&params).map_err(e)?,
                info: serde_json::from_str(&info).map_err(e)?,
                key,
                created_ms: created as u64,
                window_start_ms: ws as u64,
                spend_window: sw,
                spend_total: stot,
            });
        }
        Ok(out)
    }

    pub fn put_model(&self, r: &Row, replace: bool) -> Result<(), String> {
        let sealed = self.crypto.seal(r.key.as_bytes(), r.id.as_bytes());
        let c = self.conn.lock().unwrap();
        let verb = if replace { "INSERT OR REPLACE" } else { "INSERT" };
        c.execute(
            &format!(
                "{verb} INTO models (id, model_name, params, info, key_sealed, created_ms, window_start_ms, spend_window, spend_total)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)"
            ),
            params![
                r.id,
                r.model_name,
                Value::Object(r.params.clone()).to_string(),
                Value::Object(r.info.clone()).to_string(),
                sealed,
                r.created_ms as i64,
                r.window_start_ms as i64,
                r.spend_window,
                r.spend_total
            ],
        )
        .map_err(e)?;
        Ok(())
    }

    pub fn delete_model(&self, id: &str) -> Result<(), String> {
        self.conn.lock().unwrap().execute("DELETE FROM models WHERE id=?1", params![id]).map_err(e)?;
        Ok(())
    }

    /// `(id, window_start_ms, spend_window, spend_total)` per deployment, one transaction.
    pub fn save_spend(&self, rows: &[(String, u64, f64, f64)]) -> Result<(), String> {
        let mut c = self.conn.lock().unwrap();
        let tx = c.transaction().map_err(e)?;
        for (id, ws, sw, st) in rows {
            tx.execute(
                "UPDATE models SET window_start_ms=?2, spend_window=?3, spend_total=?4 WHERE id=?1",
                params![id, *ws as i64, sw, st],
            )
            .map_err(e)?;
        }
        tx.commit().map_err(e)
    }

    pub fn load_overlay(&self) -> Result<Vec<(String, Vec<String>)>, String> {
        let c = self.conn.lock().unwrap();
        let mut st = c.prepare("SELECT key_hash, models FROM key_overlay").map_err(e)?;
        let rows = st.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))).map_err(e)?;
        let mut out = Vec::new();
        for r in rows {
            let (h, m) = r.map_err(e)?;
            out.push((h, serde_json::from_str(&m).map_err(e)?));
        }
        Ok(out)
    }

    pub fn delete_overlay(&self, hash: &str) -> Result<(), String> {
        self.conn.lock().unwrap().execute("DELETE FROM key_overlay WHERE key_hash = ?1", params![hash.to_ascii_lowercase()]).map_err(e)?;
        Ok(())
    }

    pub fn put_overlay(&self, hash: &str, models: &[String]) -> Result<(), String> {
        self.conn
            .lock()
            .unwrap()
            .execute(
                "INSERT OR REPLACE INTO key_overlay (key_hash, models) VALUES (?1, ?2)",
                params![hash, serde_json::to_string(models).map_err(e)?],
            )
            .map_err(e)?;
        Ok(())
    }
}
