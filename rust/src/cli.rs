#![forbid(unsafe_code)]

use clap::{ArgAction, Args, Parser, Subcommand, ValueEnum};
use serde_json::{Value, json};
use sidepull::{
    Engine, NativeConfig, Options,
    build_base::{self, BaseBuildOptions, MAX_JOBS, UPSTREAM_REPOSITORY},
    build_worker::{self, SystemCommandRunner, UPSTREAM_LLAMA_REVISION},
    bundle, cache,
    fetch::{
        self, FetchOptions, RELEASE_REPOSITORY, TESTED_LLAMA_REVISION, TESTED_LLAMA_TAG,
        default_output,
    },
    gate,
    semif::{self, SemIfDirection},
};
use std::{
    fs::{self, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
    process::ExitCode,
    time::Duration,
};

#[derive(Parser)]
#[command(
    name = env!("CARGO_BIN_NAME"),
    version,
    about = "Sidepull decision runner, server, SemIf interchange, and native worker CLI"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Evaluate JSON or JSONL decision requests into JSONL.
    Run(RunArgs),
    /// Serve the Sidepull HTTP/UDS API.
    #[cfg(feature = "server")]
    Serve(Box<sidepull::server::ServerArgs>),
    /// Serve the standalone HTTP/UDS context gateway without loading a model.
    #[cfg(feature = "server")]
    Gateway(Box<sidepull::harness::GatewayArgs>),
    /// Run API, gateway, failure-path, and parity validation suites.
    #[cfg(feature = "server")]
    Validate {
        #[command(subcommand)]
        command: sidepull::validate::ValidateCommand,
    },
    /// Convert JSONL between SemIf rows and Sidepull DecisionRequest rows.
    Semif(SemifArgs),
    /// Fetch or build the native worker and its llama.cpp base runtime.
    Worker {
        #[command(subcommand)]
        command: WorkerCommand,
    },
    /// Pack, unpack, and verify relocatable worker bundles.
    Bundle {
        #[command(subcommand)]
        command: BundleCommand,
    },
    /// Evict files from the Linux page cache via posix_fadvise.
    EvictCache(EvictCacheArgs),
    /// Fit a servable per-bucket TemperatureCalibrationTable from suite observations.
    FitCalibration(FitCalibrationArgs),
    /// Offline leave-one-suite-out calibration and paired escalation gate evaluation.
    EvaluateGate(EvaluateGateArgs),
}

#[derive(Args)]
struct RunArgs {
    /// Input JSON or JSONL file of decision requests.
    #[arg(long)]
    input: PathBuf,
    /// Output JSONL file; must not already exist.
    #[arg(long)]
    output: PathBuf,
    /// Include per-question diagnostics in responses.
    #[arg(long)]
    diagnostics: bool,
    /// Re-ask borderline questions with reversed options (requires --diagnostics and --calibration-table).
    #[arg(long)]
    probe: bool,
    #[arg(long, default_value = "models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf")]
    model_path: PathBuf,
    /// Optional secondary GGUF shard (for example Qwen4 CPU engram/PLE shard).
    #[arg(long)]
    shard: Option<PathBuf>,
    #[arg(long)]
    worker: Option<PathBuf>,
    #[arg(long, default_value = "build/api-worker/build.json")]
    manifest: PathBuf,
    /// Expected model SHA-256 hash; pass an empty string to skip the pin.
    #[arg(long)]
    model_sha256: Option<String>,
    #[arg(long)]
    gpu: bool,
    #[arg(long, default_value_t = 2048)]
    context: usize,
    #[arg(long, default_value_t = 256)]
    batch: usize,
    #[arg(long, default_value_t = 256)]
    ubatch: usize,
    /// Evaluate a request's questions in one batched decode (ADR 0004).
    #[arg(long)]
    batched: bool,
    /// KV cells a batched worker reserves.
    #[arg(long, default_value_t = 8192)]
    batched_context: usize,
    #[arg(long, default_value_t = 8)]
    threads: usize,
    #[arg(long, default_value_t = 120.0)]
    request_timeout: f64,
    #[arg(long, default_value_t = 600.0)]
    startup_timeout: f64,
    /// Fitted TemperatureCalibrationTable JSON bound to this model, runtime, and prompt version.
    #[arg(long)]
    calibration_table: Option<PathBuf>,
    /// EscalationGateConfig JSON overriding the gate thresholds.
    #[arg(long, requires = "calibration_table")]
    gate_config: Option<PathBuf>,
}

#[derive(Clone, Copy, ValueEnum)]
enum SemIfDirectionArg {
    #[value(name = "to-api")]
    ToApi,
    #[value(name = "from-api")]
    FromApi,
}

impl From<SemIfDirectionArg> for SemIfDirection {
    fn from(value: SemIfDirectionArg) -> Self {
        match value {
            SemIfDirectionArg::ToApi => Self::ToApi,
            SemIfDirectionArg::FromApi => Self::FromApi,
        }
    }
}

#[derive(Args)]
struct SemifArgs {
    /// Conversion direction between SemIf rows and Sidepull API requests.
    #[arg(value_enum)]
    direction: SemIfDirectionArg,
    /// Input JSONL file.
    #[arg(long)]
    input: PathBuf,
    /// Output JSONL file; must not already exist.
    #[arg(long)]
    output: PathBuf,
}

#[derive(Subcommand)]
enum WorkerCommand {
    /// Download, verify, and atomically install a published worker bundle.
    Fetch(WorkerFetchArgs),
    /// Build the full-only API worker bundle against a llama.cpp base runtime.
    Build(WorkerBuildArgs),
    /// Build the state-snapshot worker bundle against a layer-range llama.cpp base runtime.
    #[command(name = "build-snapshot")]
    BuildSnapshot(WorkerBuildSnapshotArgs),
    /// Build a pinned llama.cpp base runtime directory for worker linking.
    #[command(name = "build-base")]
    BuildBase(WorkerBuildBaseArgs),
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

#[derive(Args)]
struct WorkerBuildArgs {
    /// Base runtime directory produced by `sidepull worker build-base`.
    #[arg(long)]
    base: PathBuf,

    /// New directory to write the relocatable schema 2 worker bundle into.
    #[arg(long)]
    output: PathBuf,

    /// Require a working Muse Glimmer tokenizer in the linked runtime.
    #[arg(long)]
    check_glimmer: bool,

    /// Optional path to the native C++ worker sources (defaults to unridden/api/native).
    #[arg(long)]
    source: Option<PathBuf>,
}

#[derive(Args)]
struct WorkerBuildSnapshotArgs {
    /// Layer-range base runtime directory produced by `sidepull worker build-base --patch ...`.
    #[arg(long)]
    base: PathBuf,

    /// New directory to write the relocatable schema 2 snapshot worker bundle into.
    #[arg(long)]
    output: PathBuf,

    /// Optional path to the native C++ worker sources (defaults to unridden/api/native).
    #[arg(long)]
    source: Option<PathBuf>,
}

#[derive(Args)]
struct WorkerBuildBaseArgs {
    /// New directory to create; becomes --base of the worker build.
    #[arg(long)]
    out: PathBuf,

    /// llama.cpp tag or commit to build.
    #[arg(long, default_value = UPSTREAM_LLAMA_REVISION)]
    revision: String,

    /// Existing llama.cpp clone containing --revision; omitted fetches from --repository.
    #[arg(long)]
    llama_source: Option<PathBuf>,

    /// Upstream git repository URL.
    #[arg(long, default_value = UPSTREAM_REPOSITORY)]
    repository: String,

    /// Build the CUDA backend (requires a CUDA toolkit).
    #[arg(long)]
    cuda: bool,

    /// Build the Metal and Accelerate backends on Apple Silicon macOS.
    #[arg(long)]
    metal: bool,

    /// Value for CMAKE_CUDA_ARCHITECTURES (for example 120).
    #[arg(long)]
    cuda_architectures: Option<String>,

    /// Pass GGML_NATIVE=OFF so libraries do not target only the build host CPU.
    #[arg(long, conflicts_with = "native")]
    no_native: bool,

    /// Leave GGML_NATIVE on (default except with --metal).
    #[arg(long, conflicts_with = "no_native")]
    native: bool,

    /// Skip copying libcudart/libcublas/libcublasLt into the CUDA runtime directory.
    #[arg(long)]
    no_cuda_redist: bool,

    /// Parallel compile jobs, 1 to 4.
    #[arg(long, default_value_t = MAX_JOBS)]
    jobs: usize,

    /// Keep the fetched llama.cpp checkout instead of removing it after export.
    #[arg(long)]
    keep_checkout: bool,

    /// Source patch to apply (patch -p1) in order; repeatable.
    #[arg(long = "patch", action = ArgAction::Append)]
    patches: Vec<PathBuf>,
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

#[derive(Args)]
struct EvictCacheArgs {
    /// One or more files or directories to advise the kernel to drop from page cache.
    #[arg(required = true)]
    paths: Vec<PathBuf>,
}

#[derive(Args)]
struct FitCalibrationArgs {
    /// observations.jsonl from run_usecase_suites.py --diagnostics.
    #[arg(long)]
    observations: PathBuf,
    /// Where to write the TemperatureCalibrationTable JSON (must not exist).
    #[arg(long)]
    out: PathBuf,
    /// Buckets below this fall back to the per-type temperature.
    #[arg(long, default_value_t = 10)]
    min_bucket_samples: usize,
}

#[derive(Args)]
struct EvaluateGateArgs {
    /// Primary model observations.jsonl (e.g. Gemma 4 E4B).
    #[arg(long)]
    primary: PathBuf,
    /// Secondary model observations.jsonl (e.g. Gemma 4 26B-A4B).
    #[arg(long)]
    secondary: PathBuf,
    /// Optional path to write full JSON evaluation report.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Optional path to write fitted TemperatureCalibrationTable JSON.
    #[arg(long)]
    calibration_out: Option<PathBuf>,
}

fn load_requests(path: &Path) -> Result<Vec<Value>, String> {
    let text = fs::read_to_string(path).map_err(|err| err.to_string())?;
    let is_jsonl = path
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("jsonl"));
    let raw = if is_jsonl {
        let mut items = Vec::new();
        for line in text.lines() {
            if line.trim().is_empty() {
                continue;
            }
            items.push(semif::parse_strict_json(line)?);
        }
        items
    } else {
        match semif::parse_strict_json(&text)? {
            Value::Array(items) => items,
            other => vec![other],
        }
    };
    if raw.is_empty() {
        return Err("input contains no requests".to_owned());
    }
    for item in &raw {
        semif::validate_decision_request(item).map_err(|err| err.to_string())?;
    }
    Ok(raw)
}

fn write_responses(path: &Path, responses: &[Value]) -> Result<(), String> {
    let mut file = match OpenOptions::new().write(true).create_new(true).open(path) {
        Ok(file) => file,
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
            return Err("output exists; choose a new file".to_owned());
        }
        Err(err) => return Err(err.to_string()),
    };
    let outcome = (|| -> io::Result<()> {
        for response in responses {
            let line = serde_json::to_string(response)
                .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
            file.write_all(line.as_bytes())?;
            file.write_all(b"\n")?;
        }
        file.flush()
    })();
    if let Err(err) = outcome {
        let _ = fs::remove_file(path);
        return Err(err.to_string());
    }
    Ok(())
}

fn parse_positive_duration(seconds: f64, flag: &str) -> Result<Duration, String> {
    if !seconds.is_finite() || seconds <= 0.0 {
        return Err(format!("{flag} must be a positive finite number"));
    }
    Duration::try_from_secs_f64(seconds).map_err(|err| format!("{flag}: {err}"))
}

fn run_decisions(args: RunArgs) -> Result<(), String> {
    if args.probe && !args.diagnostics {
        return Err("--probe requires --diagnostics".to_owned());
    }
    if fs::symlink_metadata(&args.output).is_ok() {
        return Err("output exists; choose a new file".to_owned());
    }
    let requests = load_requests(&args.input)?;
    let config = NativeConfig {
        manifest: args.manifest,
        worker: args.worker,
        model: args.model_path,
        model_sha256: args.model_sha256.filter(|s| !s.is_empty()),
        shard: args.shard,
        gpu: args.gpu,
        context_size: args.context,
        batch_size: args.batch,
        ubatch_size: args.ubatch,
        threads: args.threads,
        batched: args.batched,
        batched_context: args.batched_context,
        request_timeout: parse_positive_duration(args.request_timeout, "--request-timeout")?,
        startup_timeout: parse_positive_duration(args.startup_timeout, "--startup-timeout")?,
        calibration_table: args.calibration_table,
        gate_config: args.gate_config,
        ..NativeConfig::default()
    };
    let options = Options {
        diagnostics: args.diagnostics,
        probe: args.probe,
    };
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|err| err.to_string())?;
    let responses = runtime.block_on(async move {
        let engine = Engine::start(config).await.map_err(|err| err.to_string())?;
        let mut out = Vec::with_capacity(requests.len());
        let outcome: Result<(), String> = async {
            for request in requests {
                let response = engine
                    .decide(request, options)
                    .await
                    .map_err(|err| err.to_string())?;
                out.push(response);
            }
            Ok(())
        }
        .await;
        engine.close().await;
        outcome.map(|()| out)
    })?;
    write_responses(&args.output, &responses)
}

#[cfg(feature = "server")]
fn run_serve(args: sidepull::server::ServerArgs) -> Result<(), String> {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|err| err.to_string())?;
    runtime
        .block_on(sidepull::server::run_server(args))
        .map_err(|err| err.to_string())
}

#[cfg(feature = "server")]
fn run_gateway(args: sidepull::harness::GatewayArgs) -> Result<(), String> {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|err| err.to_string())?;
    runtime
        .block_on(sidepull::harness::run_gateway(args))
        .map_err(|err| err.to_string())
}

#[cfg(feature = "server")]
fn run_validate(
    command: sidepull::validate::ValidateCommand,
) -> Result<(), sidepull::validate::ValidateError> {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|err| sidepull::validate::ValidateError::config(err.to_string()))?;
    runtime.block_on(sidepull::validate::run_validate_command(command))
}

fn run_semif(args: SemifArgs) -> Result<(), String> {
    semif::convert_jsonl(args.direction.into(), &args.input, &args.output)
        .map(|_| ())
        .map_err(|err| err.to_string())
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

fn run_worker_build(args: WorkerBuildArgs) -> Result<(), String> {
    let runner = SystemCommandRunner;
    let manifest = match args.source {
        Some(source) => build_worker::build_from_source(
            &source,
            &args.base,
            &args.output,
            args.check_glimmer,
            &runner,
        ),
        None => build_worker::build(&args.base, &args.output, args.check_glimmer, &runner),
    }
    .map_err(|err| err.to_string())?;
    let rendered =
        serde_json::to_string_pretty(&manifest).map_err(|err| format!("JSON error: {err}"))?;
    println!("{rendered}");
    Ok(())
}

fn run_worker_build_snapshot(args: WorkerBuildSnapshotArgs) -> Result<(), String> {
    let manifest = match args.source {
        Some(source) => {
            let runner = SystemCommandRunner;
            build_worker::build_snapshot_from_source(&args.base, &args.output, &source, &runner)
        }
        None => build_worker::build_snapshot(&args.base, &args.output),
    }
    .map_err(|err| err.to_string())?;
    let rendered =
        serde_json::to_string_pretty(&manifest).map_err(|err| format!("JSON error: {err}"))?;
    println!("{rendered}");
    Ok(())
}

fn run_worker_build_base(args: WorkerBuildBaseArgs) -> Result<(), String> {
    let native = if args.native {
        Some(true)
    } else if args.no_native {
        Some(false)
    } else {
        None
    };
    let options = BaseBuildOptions {
        out: args.out,
        revision: args.revision,
        llama_source: args.llama_source,
        repository: args.repository,
        cuda: args.cuda,
        cuda_architectures: args.cuda_architectures,
        native,
        cuda_redistributables: !args.no_cuda_redist,
        jobs: args.jobs,
        keep_checkout: args.keep_checkout,
        patches: args.patches,
        metal: args.metal,
        host: None,
    };
    let manifest = build_base::build(&options).map_err(|err| err.to_string())?;
    let rendered =
        serde_json::to_string_pretty(&manifest).map_err(|err| format!("JSON error: {err}"))?;
    println!("{rendered}");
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

fn run_evict_cache(args: EvictCacheArgs) -> Result<(), String> {
    cache::evict_paths(&args.paths)
        .map(|_| ())
        .map_err(|err| err.to_string())
}

fn ensure_parent_dir(path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|err| err.to_string())?;
    }
    Ok(())
}

fn write_json_pretty_exclusive<T: serde::Serialize>(path: &Path, value: &T) -> Result<(), String> {
    ensure_parent_dir(path)?;
    let rendered =
        serde_json::to_string_pretty(value).map_err(|err| format!("JSON error: {err}"))?;
    let mut file = match OpenOptions::new().write(true).create_new(true).open(path) {
        Ok(file) => file,
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
            return Err("output exists; choose a new file".to_owned());
        }
        Err(err) => return Err(err.to_string()),
    };
    let outcome = (|| -> io::Result<()> {
        file.write_all(rendered.as_bytes())?;
        file.write_all(b"\n")?;
        file.flush()
    })();
    if let Err(err) = outcome {
        let _ = fs::remove_file(path);
        return Err(err.to_string());
    }
    Ok(())
}

fn write_json_pretty<T: serde::Serialize>(path: &Path, value: &T) -> Result<(), String> {
    ensure_parent_dir(path)?;
    let rendered =
        serde_json::to_string_pretty(value).map_err(|err| format!("JSON error: {err}"))?;
    fs::write(path, format!("{rendered}\n")).map_err(|err| err.to_string())
}

fn run_fit_calibration(args: FitCalibrationArgs) -> Result<(), String> {
    if fs::symlink_metadata(&args.out).is_ok() {
        return Err("output exists; choose a new file".to_owned());
    }
    let table = gate::fit_from_observations(&args.observations, args.min_bucket_samples)
        .map_err(|err| err.to_string())?;
    write_json_pretty_exclusive(&args.out, &table)?;
    let summary = gate::fit_calibration_summary(&table, &args.out);
    let rendered =
        serde_json::to_string_pretty(&summary).map_err(|err| format!("JSON error: {err}"))?;
    println!("{rendered}");
    Ok(())
}

fn run_evaluate_gate(args: EvaluateGateArgs) -> Result<(), String> {
    let (report, table) =
        gate::evaluate_paired_runs(&args.primary, &args.secondary, gate::DEFAULT_BUDGETS, 10)
            .map_err(|err| err.to_string())?;
    if let Some(out) = &args.out {
        write_json_pretty(out, &report)?;
    }
    if let Some(calibration_out) = &args.calibration_out {
        write_json_pretty(calibration_out, &table)?;
    }
    let rendered = serde_json::to_string_pretty(&report.summary())
        .map_err(|err| format!("JSON error: {err}"))?;
    println!("{rendered}");
    Ok(())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    #[cfg(feature = "server")]
    if let Command::Validate { command } = cli.command {
        return match run_validate(command) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                if !err.message().is_empty() {
                    eprintln!("error: {err}");
                }
                ExitCode::from(err.exit_code())
            }
        };
    }
    let outcome = match cli.command {
        Command::Run(args) => run_decisions(args),
        #[cfg(feature = "server")]
        Command::Serve(args) => run_serve(*args),
        #[cfg(feature = "server")]
        Command::Gateway(args) => run_gateway(*args),
        #[cfg(feature = "server")]
        Command::Validate { .. } => unreachable!(),
        Command::Semif(args) => run_semif(args),
        Command::Worker { command } => match command {
            WorkerCommand::Fetch(args) => run_worker_fetch(args),
            WorkerCommand::Build(args) => run_worker_build(args),
            WorkerCommand::BuildSnapshot(args) => run_worker_build_snapshot(args),
            WorkerCommand::BuildBase(args) => run_worker_build_base(args),
        },
        Command::Bundle { command } => run_bundle(command),
        Command::EvictCache(args) => run_evict_cache(args),
        Command::FitCalibration(args) => run_fit_calibration(args),
        Command::EvaluateGate(args) => run_evaluate_gate(args),
    };
    match outcome {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::from(2)
        }
    }
}
