//! `vram-router ctl`: a small client for the admin API, for operators and AI agents (README "AI agent usage").
//!
//! Exit code 0 on success, 1 on any error (connection, auth, API error, bad arguments). `--json` prints the raw API answer.
use anyhow::{Context, Result, bail};
use clap::{Args, Subcommand};
use serde_json::{Value, json};
use std::time::Duration;

/// Environment variable read for the admin token when `--token-env` is not given.
pub const DEFAULT_TOKEN_ENV: &str = "VRAM_ROUTER_ADMIN_TOKEN";

#[derive(Args, Debug, Clone)]
pub struct CtlArgs {
    /// Admin listener base URL.
    #[arg(long, global = true, default_value = "http://127.0.0.1:8084")]
    pub admin: String,
    /// Name of the environment variable holding the admin bearer token (default: VRAM_ROUTER_ADMIN_TOKEN, optional).
    #[arg(long, global = true)]
    pub token_env: Option<String>,
    /// Print the raw JSON answer instead of a human summary.
    #[arg(long, global = true)]
    pub json: bool,
    #[command(subcommand)]
    pub cmd: CtlCmd,
}

#[derive(Subcommand, Debug, Clone)]
pub enum CtlCmd {
    /// Short summary of the pool (backends and states, test mode).
    Status,
    /// Hold the pool: the router starts, swaps, loads and restores nothing on its own while on.
    #[command(subcommand)]
    TestMode(TestModeCmd),
}

#[derive(Subcommand, Debug, Clone)]
pub enum TestModeCmd {
    /// Turn test mode on.
    On {
        /// How long it stays on: 30m, 2h, 1h30m, 90s, 1d (bare number = seconds). Default: scheduler.test_mode_default_ttl_s.
        #[arg(long)]
        ttl: Option<String>,
        /// Free-text reason shown in status, events and the audit log.
        #[arg(long)]
        reason: Option<String>,
    },
    /// Turn test mode off (the watchdog then restores the home model on its next tick).
    Off,
    /// Show whether test mode is on.
    Status,
}

/// `30m`, `2h`, `1h30m`, `90s`, `1d`, or a bare number of seconds.
pub fn parse_duration(s: &str) -> Result<Duration> {
    let s = s.trim();
    if s.is_empty() {
        bail!("empty duration");
    }
    if let Ok(n) = s.parse::<u64>() {
        return Ok(Duration::from_secs(n));
    }
    let (mut total, mut num) = (0u64, String::new());
    for c in s.chars() {
        if c.is_ascii_digit() {
            num.push(c);
            continue;
        }
        let mult = match c.to_ascii_lowercase() {
            's' => 1,
            'm' => 60,
            'h' => 3600,
            'd' => 86_400,
            _ => bail!("bad duration {s:?}: use units s, m, h, d (e.g. 30m, 2h, 1h30m)"),
        };
        if num.is_empty() {
            bail!("bad duration {s:?}: a unit needs a number before it");
        }
        total = total.saturating_add(num.parse::<u64>()?.saturating_mul(mult));
        num.clear();
    }
    if !num.is_empty() {
        bail!("bad duration {s:?}: trailing number without a unit");
    }
    Ok(Duration::from_secs(total))
}

fn human(secs: u64) -> String {
    match (secs / 3600, secs % 3600 / 60, secs % 60) {
        (0, 0, s) => format!("{s}s"),
        (0, m, s) => format!("{m}m{s:02}s"),
        (h, m, _) => format!("{h}h{m:02}m"),
    }
}

/// Human line(s) for a `test_mode` object.
pub fn describe_test_mode(v: &Value) -> String {
    if v["on"] != true {
        return "test mode: off".into();
    }
    let left = v["expires_ms"].as_u64().map(|e| human(e.saturating_sub(crate::metrics::now_ms()) / 1000)).unwrap_or_default();
    let reason = v["reason"].as_str().filter(|r| !r.is_empty()).unwrap_or("(none)");
    format!("test mode: ON, expires in {left}, reason: {reason}, set by {}", v["actor"].as_str().unwrap_or("?"))
}

fn describe_status(v: &Value) -> String {
    let mut out = String::new();
    for b in v["backends"].as_array().into_iter().flatten() {
        out.push_str(&format!(
            "{:<24} {:<12} in_flight={}{}\n",
            b["name"].as_str().unwrap_or("?"),
            b["state"].as_str().unwrap_or("?"),
            b["in_flight"],
            b["last_error"].as_str().map(|e| format!("  error: {e}")).unwrap_or_default()
        ));
    }
    out.push_str(&describe_test_mode(&v["test_mode"]));
    out
}

async fn call(a: &CtlArgs, method: reqwest::Method, path: &str, body: Option<Value>) -> Result<Value> {
    let url = format!("{}{path}", a.admin.trim_end_matches('/'));
    let mut rb = reqwest::Client::new().request(method, &url).timeout(Duration::from_secs(30)).header("x-admin-actor", "ctl");
    let env = a.token_env.as_deref().unwrap_or(DEFAULT_TOKEN_ENV);
    match std::env::var(env) {
        Ok(t) if !t.is_empty() => rb = rb.bearer_auth(t),
        _ if a.token_env.is_some() => bail!("environment variable {env} is not set"),
        _ => {}
    }
    if let Some(b) = body {
        rb = rb.json(&b);
    }
    let resp = rb.send().await.with_context(|| format!("cannot reach the admin API at {url}"))?;
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
    if !status.is_success() {
        let msg = v["error"].as_str().map(String::from).unwrap_or(text);
        bail!("admin API answered {status}: {}", msg.trim());
    }
    Ok(v)
}

/// Run the command and return what to print. Errors become exit code 1 in [`run`].
pub async fn exec(a: &CtlArgs) -> Result<String> {
    let (v, human) = match &a.cmd {
        CtlCmd::Status => {
            let v = call(a, reqwest::Method::GET, "/admin/status", None).await?;
            let h = describe_status(&v);
            (v, h)
        }
        CtlCmd::TestMode(TestModeCmd::Status) => {
            let v = call(a, reqwest::Method::GET, "/admin/api/test-mode", None).await?;
            let h = describe_test_mode(&v);
            (v, h)
        }
        CtlCmd::TestMode(TestModeCmd::Off) => {
            let v = call(a, reqwest::Method::POST, "/admin/api/test-mode", Some(json!({"on": false}))).await?;
            let h = describe_test_mode(&v);
            (v, h)
        }
        CtlCmd::TestMode(TestModeCmd::On { ttl, reason }) => {
            let mut body = json!({"on": true});
            if let Some(t) = ttl {
                body["ttl_s"] = json!(parse_duration(t)?.as_secs());
            }
            if let Some(r) = reason {
                body["reason"] = json!(r);
            }
            let v = call(a, reqwest::Method::POST, "/admin/api/test-mode", Some(body)).await?;
            let h = describe_test_mode(&v);
            (v, h)
        }
    };
    Ok(if a.json { serde_json::to_string_pretty(&v)? } else { human })
}

/// Entry point used by `main`: prints the result or the error and returns the process exit code.
pub async fn run(a: CtlArgs) -> i32 {
    match exec(&a).await {
        Ok(out) => {
            println!("{out}");
            0
        }
        Err(e) => {
            eprintln!("error: {e:#}");
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn durations() {
        assert_eq!(parse_duration("30m").unwrap().as_secs(), 1800);
        assert_eq!(parse_duration("2h").unwrap().as_secs(), 7200);
        assert_eq!(parse_duration("1h30m").unwrap().as_secs(), 5400);
        assert_eq!(parse_duration("90s").unwrap().as_secs(), 90);
        assert_eq!(parse_duration("1d").unwrap().as_secs(), 86_400);
        assert_eq!(parse_duration("45").unwrap().as_secs(), 45);
        for bad in ["", "h", "2x", "1h30", "-5m", "m5"] {
            assert!(parse_duration(bad).is_err(), "{bad} should be rejected");
        }
    }
}
