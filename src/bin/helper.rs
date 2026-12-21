//! `vram-router-helper`: host-side container helper (see src/helper/mod.rs and ARCHITECTURE §16).
use clap::Parser;
use vram_router::helper::{HelperConfig, HelperState, bind, serve_until};

#[derive(Parser)]
#[command(version, about = "Restricted host helper: start/stop/status for an allow-list of containers")]
struct Cli {
    /// Path to helper.toml (the allow-list)
    #[arg(short, long, default_value = "helper.toml")]
    config: std::path::PathBuf,
    /// Unix socket path (overrides `socket` in the config)
    #[arg(short, long)]
    socket: Option<std::path::PathBuf>,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();
    let cli = Cli::parse();
    let cfg = HelperConfig::parse(&std::fs::read_to_string(&cli.config)?)?;
    let socket = cli
        .socket
        .or_else(|| cfg.socket.clone().map(Into::into))
        .ok_or_else(|| anyhow::anyhow!("no socket path (--socket or `socket` in config)"))?;
    let token = match &cfg.token_env {
        Some(e) => {
            let t = std::env::var(e).unwrap_or_default();
            anyhow::ensure!(!t.is_empty(), "token_env {e} is set in the config but the variable is empty");
            Some(t)
        }
        None => None,
    };
    let listener = bind(&socket, cfg.socket_group.as_deref())?;
    tracing::info!(socket = %socket.display(), containers = cfg.containers.len(), "vram-router-helper up");
    let st = HelperState::new(cfg, token);
    let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    let shutdown = async move {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = term.recv() => {}
        }
        tracing::info!("shutting down");
    };
    serve_until(st, listener, &socket, shutdown).await?;
    Ok(())
}
