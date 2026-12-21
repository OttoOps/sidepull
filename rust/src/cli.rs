#![forbid(unsafe_code)]

use clap::{Args, Parser, Subcommand, ValueEnum};
use serde_json::{Value, json};
use sidepull::{
    bundle,
    fetch::{
        self, FetchOptions, RELEASE_REPOSITORY, TESTED_LLAMA_REVISION, TESTED_LLAMA_TAG,
        default_output,
    },
};
use std::{path::PathBuf, process::ExitCode};

#[derive(Parser)]
#[command(
    name = env!("CARGO_BIN_NAME"),
    version,
    about = "Sidepull native worker and bundle CLI"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Manage the native worker install.
    Worker {
        #[command(subcommand)]
        command: WorkerCommand,
    },
    /// Pack, unpack, and verify relocatable worker bundles.
    Bundle {
        #[command(subcommand)]
        command: BundleCommand,
    },
}

#[derive(Subcommand)]
enum WorkerCommand {
    /// Download, verify, and atomically install a published worker bundle.
    Fetch(WorkerFetchArgs),
}

#[derive(Clone, Copy, ValueEnum)]
enum BundleKind {
    Worker,
    #[value(name = "snapshot-worker")]
    SnapshotWorker,
}

impl BundleKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Worker => "worker",
            Self::SnapshotWorker => "snapshot-worker",
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum Flavor {
    Cuda13,
    Cuda12,
    Cpu,
    Metal,
}

impl Flavor {
    fn as_str(self) -> &'static str {
        match self {
            Self::Cuda13 => "cuda13",
            Self::Cuda12 => "cuda12",
            Self::Cpu => "cpu",
            Self::Metal => "metal",
        }
    }
}

#[derive(Args)]
struct WorkerFetchArgs {
    /// Directory to unpack into; must not exist. Defaults to build/api-worker
    /// (or build/api-snapshot-worker for snapshot-worker).
    #[arg(long)]
    output: Option<PathBuf>,

    /// Bundle kind to install.
    #[arg(long, value_enum, default_value_t = BundleKind::Worker)]
    kind: BundleKind,

    /// Worker flavor to install. Defaults to metal on Apple Silicon macOS, or
    /// auto-detected from nvidia-smi on Linux (cpu fallback when absent).
    #[arg(long, value_enum)]
    flavor: Option<Flavor>,

    /// Release tag to install, with or without the leading v. Defaults to this binary's version.
    #[arg(long)]
    version: Option<String>,

    /// GitHub repository publishing the release.
    #[arg(long, default_value = RELEASE_REPOSITORY)]
    repository: String,

    /// Fail instead of warning when GitHub build attestation cannot be verified.
    #[arg(long)]
    require_attestation: bool,
}

#[derive(Subcommand)]
enum BundleCommand {
    /// Archive a built schema 2 bundle.
    Pack {
        #[arg(long)]
        directory: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    /// Extract a bundle archive into a new directory.
    Unpack {
        #[arg(long)]
        archive: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    /// Re-hash a bundle against its manifest.
    Verify {
        #[arg(long)]
        directory: PathBuf,
    },
}

fn run_worker_fetch(args: WorkerFetchArgs) -> Result<(), String> {
    let kind = args.kind.as_str();
    let output = match args.output {
        Some(path) => path,
        None => default_output(kind).map_err(|err| err.to_string())?,
    };
    let options = FetchOptions {
        output,
        kind: kind.to_owned(),
        flavor: args.flavor.map(|flavor| flavor.as_str().to_owned()),
        requested_version: args.version,
        repository: args.repository,
        require_attestation: args.require_attestation,
    };
    let result = fetch::fetch(&options).map_err(|err| err.to_string())?;
    let rendered =
        serde_json::to_string_pretty(&result).map_err(|err| format!("JSON error: {err}"))?;
    println!("{rendered}");
    if result.tested_revision {
        println!(
            "llama.cpp {} is the tested revision ({TESTED_LLAMA_TAG}); the published measurements were taken on it.",
            result.llama_revision
        );
    } else {
        println!(
            "Installed llama.cpp {}. The published Gemma measurements used {TESTED_LLAMA_REVISION} ({TESTED_LLAMA_TAG}).",
            result.llama_revision
        );
    }
    Ok(())
}

fn run_bundle(command: BundleCommand) -> Result<(), String> {
    match command {
        BundleCommand::Pack { directory, output } => {
            let archive = bundle::pack(&directory, &output).map_err(|err| err.to_string())?;
            println!("{}", archive.display());
        }
        BundleCommand::Unpack { archive, output } => {
            let dir = bundle::unpack(&archive, &output).map_err(|err| err.to_string())?;
            println!("{}", dir.display());
        }
        BundleCommand::Verify { directory } => {
            let manifest = bundle::verify(&directory).map_err(|err| err.to_string())?;
            let summary = json!({
                "directory": directory.display().to_string(),
                "backend": manifest.get("backend").cloned().unwrap_or(Value::Null),
                "platform": manifest.get("platform").cloned().unwrap_or(Value::Null),
                "llama_revision": manifest.get("llama_revision").cloned().unwrap_or(Value::Null),
                "runtime_bundle_sha256": manifest
                    .get("runtime_bundle_sha256")
                    .cloned()
                    .unwrap_or(Value::Null),
            });
            let rendered = serde_json::to_string_pretty(&summary)
                .map_err(|err| format!("JSON error: {err}"))?;
            println!("{rendered}");
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let outcome = match cli.command {
        Command::Worker {
            command: WorkerCommand::Fetch(args),
        } => run_worker_fetch(args),
        Command::Bundle { command } => run_bundle(command),
    };
    match outcome {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::from(2)
        }
    }
}
