//! Shared HTTP/UDS server bootstrap used by `sidepull-server`, `unridden-server`, and `sidepull serve`.

use crate::{Engine, NativeConfig, gateway_router, router, snapshot_router, snapshots};
use clap::{Args, ValueEnum};
use std::{path::PathBuf, sync::Arc, time::Duration};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum LogLevel {
    Debug,
    #[default]
    Info,
    Warning,
    Error,
}

impl LogLevel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Debug => "debug",
            Self::Info => "info",
            Self::Warning => "warning",
            Self::Error => "error",
        }
    }
}

#[derive(Args, Clone, Debug)]
pub struct ServerArgs {
    #[arg(long, requires = "no_v1")]
    pub gateway: bool,
    #[arg(long)]
    pub snapshots: bool,
    #[arg(long, requires = "snapshots")]
    pub no_v1: bool,
    #[arg(long)]
    pub snapshot_worker: Option<PathBuf>,
    #[arg(long, default_value = "build/api-snapshot-worker/build.json")]
    pub snapshot_manifest: PathBuf,
    #[arg(long, default_value = "build/snapshots")]
    pub snapshot_store_dir: PathBuf,
    #[arg(long, default_value_t = 2147483648)]
    pub snapshot_host_bytes: u64,
    #[arg(long, default_value_t = 3600)]
    pub snapshot_ttl: u64,
    #[arg(long, default_value = "split18-30-v1")]
    pub snapshot_profile: String,
    #[arg(long)]
    pub snapshot_reference: bool,
    #[arg(long, default_value = "127.0.0.1", overrides_with = "host")]
    pub host: String,
    #[arg(long, default_value_t = 8090, overrides_with = "port")]
    pub port: u16,
    #[cfg(unix)]
    #[arg(long)]
    pub uds: Option<PathBuf>,
    #[arg(long, value_enum, default_value_t = LogLevel::Info)]
    pub log_level: LogLevel,
    #[arg(long, default_value = "build/api-worker/build.json")]
    pub manifest: PathBuf,
    #[arg(long)]
    pub worker: Option<PathBuf>,
    #[arg(
        long,
        default_value = "models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf",
        overrides_with = "model_path"
    )]
    pub model_path: PathBuf,
    /// Expected model SHA-256 hash; pass an empty string to skip the pin.
    #[arg(long)]
    pub model_sha256: Option<String>,
    #[arg(long)]
    pub shard: Option<PathBuf>,
    #[arg(long, overrides_with = "gpu")]
    pub gpu: bool,
    #[arg(long, default_value_t = 2048)]
    pub context: usize,
    #[arg(long, default_value_t = 256)]
    pub batch: usize,
    #[arg(long, default_value_t = 256)]
    pub ubatch: usize,
    #[arg(long, default_value_t = NativeConfig::DEFAULT_THREADS)]
    pub threads: usize,
    #[arg(long)]
    pub batched: bool,
    #[arg(long, default_value_t = 8192)]
    pub batched_context: usize,
    #[arg(long, default_value_t = 120.0)]
    pub request_timeout: f64,
    #[arg(long, default_value_t = 600.0)]
    pub startup_timeout: f64,
    #[arg(long, conflicts_with = "no_v1")]
    pub calibration_table: Option<PathBuf>,
    #[arg(long, requires = "calibration_table")]
    pub gate_config: Option<PathBuf>,
}

pub(crate) async fn shutdown() {
    #[cfg(unix)]
    if let Ok(mut term) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
    {
        tokio::select! { _ = term.recv() => (), _ = tokio::signal::ctrl_c() => () }
        return;
    }
    let _ = tokio::signal::ctrl_c().await;
}

pub async fn run_server(a: ServerArgs) -> Result<(), Box<dyn std::error::Error>> {
    let model_sha256 = a.model_sha256.filter(|s| !s.is_empty());
    let c = NativeConfig {
        manifest: a.manifest,
        worker: a.worker,
        model: a.model_path,
        model_sha256,
        shard: a.shard,
        gpu: a.gpu,
        context_size: a.context,
        batch_size: a.batch,
        ubatch_size: a.ubatch,
        threads: a.threads,
        batched: a.batched,
        batched_context: a.batched_context,
        request_timeout: Duration::try_from_secs_f64(a.request_timeout)?,
        startup_timeout: Duration::try_from_secs_f64(a.startup_timeout)?,
        calibration_table: a.calibration_table,
        gate_config: a.gate_config,
        ..NativeConfig::default()
    };
    let engine = if a.no_v1 {
        None
    } else {
        Some(Arc::new(Engine::start(c.clone()).await?))
    };
    let snap = if a.snapshots {
        let native = NativeConfig {
            manifest: a.snapshot_manifest,
            worker: a.snapshot_worker,
            shard: None,
            calibration_table: None,
            gate_config: None,
            batched: false,
            ..c
        };
        let cfg = snapshots::SnapshotConfig {
            native,
            store: a.snapshot_store_dir,
            host_bytes: a.snapshot_host_bytes,
            default_ttl: a.snapshot_ttl,
            profile: a.snapshot_profile,
            reference: a.snapshot_reference,
        };
        Some(Arc::new(snapshots::Snapshots::start(cfg).await?))
    } else {
        None
    };
    let app = match &snap {
        Some(s) if a.gateway => gateway_router(s.clone()),
        Some(s) => snapshot_router(engine.clone(), s.clone()),
        None => router(engine.clone().ok_or("no enabled backend")?),
    };
    let close = async {
        if let Some(e) = engine {
            e.close().await
        }
        if let Some(s) = snap {
            s.close().await
        }
    };
    #[cfg(unix)]
    if let Some(path) = a.uds {
        if a.log_level == LogLevel::Debug {
            eprintln!("debug: sidepull serving unix socket {}", path.display());
        }
        let socket = tokio::net::UnixListener::bind(&path)?;
        axum::serve(socket, app)
            .with_graceful_shutdown(shutdown())
            .await?;
        close.await;
        return Ok(());
    }
    if a.log_level == LogLevel::Debug {
        eprintln!("debug: sidepull serving {}:{}", a.host, a.port);
    }
    let socket = tokio::net::TcpListener::bind((a.host, a.port)).await?;
    axum::serve(socket, app)
        .with_graceful_shutdown(shutdown())
        .await?;
    close.await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct TestCli {
        #[command(flatten)]
        server: ServerArgs,
    }

    #[test]
    fn server_inherits_the_native_thread_budget_unless_overridden() {
        let parse = |args: &[&str]| TestCli::try_parse_from(args).unwrap().server.threads;
        assert_eq!(parse(&["sidepull-server"]), NativeConfig::default().threads);
        assert_eq!(parse(&["sidepull-server", "--threads", "5"]), 5);
    }

    #[test]
    fn entrypoint_flags_allow_last_value_override() {
        let parsed = TestCli::try_parse_from([
            "sidepull-server",
            "--gpu",
            "--host",
            "0.0.0.0",
            "--port",
            "8090",
            "--model-path",
            "/models/default.gguf",
            "--gpu",
            "--host",
            "127.0.0.1",
            "--port",
            "9090",
            "--model-path",
            "/models/custom.gguf",
        ])
        .unwrap();
        assert!(parsed.server.gpu);
        assert_eq!(parsed.server.host, "127.0.0.1");
        assert_eq!(parsed.server.port, 9090);
        assert_eq!(
            parsed.server.model_path,
            PathBuf::from("/models/custom.gguf")
        );
    }
}
