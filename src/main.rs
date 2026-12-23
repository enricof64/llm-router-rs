use clap::Parser;
use std::sync::{Arc, atomic::AtomicU64};
use vram_router::{compat, config::Config, drivers, gateway, hardware, scheduler::Scheduler, serve::serve_with_force};

#[derive(Parser)]
#[command(version, about = "VRAM-aware model router")]
struct Cli {
    /// Path to config.toml
    #[arg(short, long, default_value = "config.toml")]
    config: std::path::PathBuf,
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[derive(clap::Subcommand)]
enum Cmd {
    /// Talk to a running router's admin API (test mode, status).
    Ctl(vram_router::ctl::CtlArgs),
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    if let Some(Cmd::Ctl(args)) = cli.cmd {
        std::process::exit(vram_router::ctl::run(args).await);
    }
    let cfg = Arc::new(Config::load(&cli.config)?);
    let source_text = std::fs::read_to_string(&cli.config)?;
    tracing_subscriber::fmt().with_env_filter(cfg.server.log_level.as_str()).init();
    let admin_token = cfg.server.admin_token_env.as_deref().and_then(|n| std::env::var(n).ok());
    match cfg.server.check_admin_exposure(admin_token.as_deref()) {
        Ok(true) => tracing::warn!(
            "UNSAFE: admin_listen {} is not loopback and has no admin token (allow_open_admin = true)",
            cfg.server.admin_listen
        ),
        Ok(false) => {}
        Err(e) => anyhow::bail!("{e}"),
    }
    if cfg.server.api_keys.is_empty() {
        tracing::warn!(
            "no [[server.api_keys]] configured: the gateway is OPEN (every client may call every model); API models need a key and are refused"
        );
    }
    let reserve = Arc::new(AtomicU64::new(0));
    let hw: Arc<dyn hardware::HardwareMonitor> = match cfg.hardware.backend {
        vram_router::config::MonitorKind::Mock => Arc::new(hardware::MockMonitor::new(vec![], 1 << 20)),
        vram_router::config::MonitorKind::Nvml => Arc::new(hardware::SystemMonitor),
    };
    let sched = Scheduler::new(cfg.clone(), hw, drivers::build(&cfg, reserve.clone()), reserve);
    sched.cfg.set_source(cli.config.clone(), source_text);
    let st = gateway::AppState::new(cfg.clone(), sched.clone());
    let api = st.api.clone();
    let metrics = st.metrics.clone();
    match metrics.start_persistence(&cfg) {
        Ok(true) => tracing::info!("daily metrics persisted under server.state_dir"),
        Ok(false) => {}
        Err(e) => tracing::warn!("daily metrics persistence disabled: {e}"),
    }
    if cfg.server.api_keys.iter().any(|k| k.admin) {
        if let Some(why) = st.api.init_error() {
            anyhow::bail!("management API (admin key) cannot start: {why}");
        }
    }
    // SIGHUP = reload the config file. A rejected config is logged and the previous one stays active.
    let hup_sched = sched.clone();
    let hup_api = api.clone();
    let mut hup = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::hangup())?;
    tokio::spawn(async move {
        while hup.recv().await.is_some() {
            let before = hup_sched.cfg.current();
            match hup_sched.reload_from_file().await {
                Ok(r) => tracing::info!(stale = ?r.config_stale, restart_required = ?r.restart_required, "SIGHUP: config reloaded"),
                Err(e) => tracing::error!("SIGHUP: reload rejected, keeping the previous config: {e}"),
            }
            // Same reconciliation as the admin reload: a key whose list, `public` or `admin` changed loses its runtime overlay.
            let dropped = hup_api.drop_stale_overlays(&before, &hup_sched.cfg.current());
            if !dropped.is_empty() {
                tracing::warn!(keys = ?dropped, "SIGHUP: key overlays dropped (allowed_aliases/public/admin changed)");
            }
        }
    });

    let main_l = tokio::net::TcpListener::bind(&cfg.server.listen).await?;
    let admin_l = tokio::net::TcpListener::bind(&cfg.server.admin_listen).await?;
    let compat_l = match &cfg.server.compat_listen {
        Some(addr) => Some(tokio::net::TcpListener::bind(addr).await?),
        None => None,
    };
    let edge_l = match &cfg.server.edge_listen {
        Some(addr) => Some(tokio::net::TcpListener::bind(addr).await?),
        None => None,
    };
    tracing::info!(listen = %cfg.server.listen, admin = %cfg.server.admin_listen, "vram-router up");
    vram_router::slotstats::spawn(sched.clone(), metrics.clone());
    let boot = sched.clone();
    // Housekeeping (idle TTL, home restore) only starts once boot has brought the residents up.
    tokio::spawn(async move {
        boot.boot().await;
        boot.start_housekeeping();
    });

    let (stop_tx, stop_rx) = tokio::sync::watch::channel(false);
    let shutdown = |mut rx: tokio::sync::watch::Receiver<bool>| async move {
        let _ = rx.wait_for(|v| *v).await;
    };
    let (force_tx, force_rx) = tokio::sync::watch::channel(false);
    let hr = (cfg.server.header_read_timeout_s > 0).then(|| std::time::Duration::from_secs(cfg.server.header_read_timeout_s));
    let (st_compat, stop_rx_compat, force_rx_compat) = (st.clone(), stop_rx.clone(), force_rx.clone());
    let a = serve_with_force(main_l, gateway::public_router(st.clone()), hr, shutdown(stop_rx.clone()), shutdown(force_rx.clone()));
    let b = serve_with_force(admin_l, gateway::admin_router(st.clone()), hr, shutdown(stop_rx.clone()), shutdown(force_rx.clone()));
    let c = async {
        if let Some(l) = compat_l {
            serve_with_force(l, compat::compat_router(st_compat), hr, shutdown(stop_rx_compat), shutdown(force_rx_compat)).await
        }
    };
    // Dedicated public-edge listener: gateway routes only, every request is an edge request.
    let e = async {
        if let Some(l) = edge_l {
            serve_with_force(l, gateway::edge_router(st), hr, shutdown(stop_rx), shutdown(force_rx)).await
        }
    };
    let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    let mut serving = Box::pin(async { tokio::join!(a, b, c, e) });
    // On a signal the listeners are NOT dropped: they stop accepting (graceful shutdown) and finish the requests in flight
    // while the scheduler drains and stops the backends, so no client is cut off mid-stream.
    let mut served = false;
    tokio::select! {
        _ = tokio::signal::ctrl_c() => {}
        _ = term.recv() => {}
        _ = &mut serving => { served = true; }
    }
    let _ = stop_tx.send(true);
    let drain = std::time::Duration::from_secs(sched.cfg.current().server.shutdown_drain_s);
    let finish_serving = async {
        if !served && tokio::time::timeout(drain + std::time::Duration::from_secs(1), &mut serving).await.is_err() {
            tracing::warn!("connections still open after the shutdown deadline: closing them");
            // abort every remaining connection task and wait until they are really gone (their spend meters settle on drop)
            let _ = force_tx.send(true);
            let _ = tokio::time::timeout(std::time::Duration::from_secs(5), &mut serving).await;
        }
    };
    tokio::join!(sched.shutdown(), finish_serving);
    // The connection tasks own the request bodies and with them the live spend meters of open streams, which settle on drop:
    // they have been aborted and awaited above, so only now is the spend store flushed.
    drop(serving);
    api.flush();
    metrics.flush_persistence().await;
    Ok(())
}
