#![forbid(unsafe_code)]

use clap::{ArgAction, Args, Parser, Subcommand, ValueEnum};
use serde_json::{Value, json};
use sidepull::{
    Engine, NativeConfig, Options,
    bench::{
        self, BenchError, BenchSnapshotsOptions, BenchmarkMicroDeliberationOptions,
        DEFAULT_MICRO_DELIBERATION_SUITES, DEFAULT_SNAPSHOT_PREFIX_TOKENS,
        DEFAULT_SNAPSHOT_REPEATS,
    },
    build_base::{self, BaseBuildOptions, MAX_JOBS, UPSTREAM_REPOSITORY},
    build_worker::{self, SystemCommandRunner, UPSTREAM_LLAMA_REVISION, UPSTREAM_LLAMA_TAG},
    bundle, cache, changelog, compare,
    competitors::{
        self, CompetitorError, CompetitorKevOptions, CompetitorLayaImportOptions,
        CompetitorSo1ImportOptions, So1Mode,
    },
    evidence::{self, Policy},
    fetch::{
        self, FetchOptions, RELEASE_REPOSITORY, TESTED_LLAMA_REVISION, TESTED_LLAMA_TAG,
        default_output,
    },
    gate,
    research::{
        self, QualifySnapshotsOptions, ResearchError, TrainTunedLensOptions, UseCaseSuitesOptions,
    },
    semif::{self, SemIfDirection},
    upgrade,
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
    /// Apply evidence policies to saved answers without loading a worker.
    Evidence {
        /// JSON or JSONL rows with evidence and answers.
        #[arg(long)]
        input: PathBuf,
        /// Write one resolution per line to a new file.
        #[arg(long)]
        output: PathBuf,
    },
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
    /// Offline JSON/JSONL comparators for fallback, suite observations, and competitor outcomes.
    Compare {
        #[command(subcommand)]
        command: CompareCommand,
    },
    /// Research tooling: Tuned Lens training, H18 steering, snapshot qualification, and use-case suites.
    Research {
        #[command(subcommand)]
        command: ResearchCommand,
    },
    /// Benchmark drivers: snapshots, gateway harness, micro-deliberation, and competitor adapters.
    Bench {
        #[command(subcommand)]
        command: BenchCommand,
    },
    /// Play Tetris with typed Sidepull decisions or deterministic baseline controllers.
    #[cfg(feature = "server")]
    #[command(name = "play-tetris")]
    PlayTetris(Box<PlayTetrisArgs>),
    /// Extract release notes for a single version from CHANGELOG.md.
    #[command(name = "changelog-notes")]
    ChangelogNotes(ChangelogNotesArgs),
}

#[derive(Args)]
struct RunArgs {
    /// Input JSON or JSONL file of decision requests.
    #[arg(long)]
    input: PathBuf,
    /// Output JSONL file; must not already exist.
    #[arg(long)]
    output: PathBuf,
    /// Read envelopes containing a decision request and a host-side evidence policy.
    #[arg(long)]
    evidence: bool,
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
    #[arg(long, default_value_t = NativeConfig::DEFAULT_THREADS)]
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

    /// Directory containing the Sidepull worker CMakeLists.txt (defaults to checkout sources).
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

    /// Directory containing the Sidepull worker CMakeLists.txt (defaults to checkout sources).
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
    /// Print compiled bundle defaults and optional release asset metadata as JSON.
    Info {
        /// Version string embedded in asset_name (defaults to crate version).
        #[arg(long)]
        version: Option<String>,
        /// Include the new release filename, executable, platform and backend for this flavor.
        #[arg(long, value_enum)]
        flavor: Option<Flavor>,
        /// Bundle kind when --flavor is provided.
        #[arg(long, value_enum, default_value_t = BundleKind::Worker)]
        kind: BundleKind,
    },
}

#[derive(Args)]
struct EvictCacheArgs {
    /// One or more files or directories to advise the kernel to drop from page cache.
    #[arg(required = true)]
    paths: Vec<PathBuf>,
}

#[derive(Args)]
struct ChangelogNotesArgs {
    /// Path to CHANGELOG.md.
    changelog: PathBuf,
    /// Release version to extract, with or without a leading 'v'.
    version: String,
}

#[derive(Args)]
struct FitCalibrationArgs {
    /// observations.jsonl from `sidepull research run-usecase-suites`.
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

#[derive(Subcommand)]
enum CompareCommand {
    /// Compare batched_fallback records across two validation summary.json runs.
    Fallback(CompareFallbackArgs),
    /// Compare two use-case suite observations.jsonl runs question by question.
    Observations(CompareObservationsArgs),
    /// Compare two use-case suite runs scored by outcome (agreement, AUROC, Brier).
    #[command(name = "competitor-outcomes")]
    CompetitorOutcomes(CompareCompetitorOutcomesArgs),
    /// Compare two `validate upgrade` records; exits 1 on an unexpected change.
    Upgrade(CompareUpgradeArgs),
}

#[derive(Args)]
struct CompareUpgradeArgs {
    /// Record of the release you run now.
    #[arg(long)]
    baseline: PathBuf,
    /// Record of the release you want to move to.
    #[arg(long)]
    candidate: PathBuf,
    /// Largest change of one raw label logit that ADR 0025 may explain.
    #[arg(long, default_value_t = upgrade::DEFAULT_MAX_LOGIT_CHANGE)]
    max_logit_change: f64,
    /// Optional path to write the full JSON report with every question.
    #[arg(long)]
    out: Option<PathBuf>,
}

#[derive(Args)]
struct CompareFallbackArgs {
    /// Sequential run summary.json path.
    #[arg(long)]
    sequential: PathBuf,
    /// Batched run summary.json path.
    #[arg(long)]
    batched: PathBuf,
    /// Optional path to write full JSON report (including by_question).
    #[arg(long)]
    out: Option<PathBuf>,
}

#[derive(Args)]
struct CompareObservationsArgs {
    /// Baseline observations.jsonl path.
    #[arg(long)]
    left: PathBuf,
    /// Candidate observations.jsonl path.
    #[arg(long)]
    right: PathBuf,
    /// Optional path to write full JSON report (including changes).
    #[arg(long)]
    out: Option<PathBuf>,
}

#[derive(Args)]
struct CompareCompetitorOutcomesArgs {
    /// Baseline observations.jsonl path.
    #[arg(long)]
    left: PathBuf,
    /// Candidate observations.jsonl path.
    #[arg(long)]
    right: PathBuf,
    /// Label for the left run.
    #[arg(long, default_value = "left")]
    left_name: String,
    /// Label for the right run.
    #[arg(long, default_value = "right")]
    right_name: String,
    /// Optional path to write full JSON report (including per-question diffs).
    #[arg(long)]
    out: Option<PathBuf>,
}

#[derive(Subcommand)]
enum ResearchCommand {
    /// Fit and evaluate a block-18 Tuned Lens artifact from hidden-state JSONL samples.
    #[command(name = "train-tuned-lens")]
    TrainTunedLens(TrainTunedLensArgs),
    /// Evaluate contrastive H18 steering on guardrail policy gates against a /v2 server.
    #[cfg(feature = "server")]
    #[command(name = "steer-guardrail")]
    SteerGuardrail(SteerGuardrailArgs),
    /// Qualify a native snapshot worker profile (split18-30-v1 or full-v1) against release gates.
    #[command(name = "qualify-snapshots")]
    QualifySnapshots(QualifySnapshotsArgs),
    /// Run use-case evaluation suites against the non-generative v1 engine and score them.
    #[command(name = "run-usecase-suites")]
    RunUsecaseSuites(RunUsecaseSuitesArgs),
}

#[derive(Args)]
struct TrainTunedLensArgs {
    /// JSONL file containing h18, h30, last_normalized, and label_logits rows.
    #[arg(long)]
    samples: PathBuf,
    /// Optional GGUF path to extract exact output_norm and label unembed rows.
    #[arg(long)]
    model: Option<PathBuf>,
    /// 64-hex SHA256 of the target model GGUF.
    #[arg(long)]
    model_sha256: String,
    /// Comma-separated validated label token IDs (A..Z, 0..9, true, false).
    #[arg(long)]
    label_token_ids: String,
    /// Path to write the tuned-lens-v1 JSON artifact.
    #[arg(long)]
    output: PathBuf,
    /// Optional path to write compact release-gate summary JSON.
    #[arg(long)]
    summary_output: Option<PathBuf>,
    #[arg(long, default_value_t = 0.25)]
    val_fraction: f64,
    #[arg(long, default_value_t = 100.0)]
    ridge_alpha: f64,
    #[arg(long, default_value_t = 1e-6)]
    rms_norm_eps: f64,
    #[arg(long, default_value_t = 30.0)]
    softcap: f64,
    #[arg(long, default_value_t = 1.25)]
    min_logit_margin: f64,
    #[arg(long, default_value_t = 0.35)]
    min_entropy_concentration: f64,
    #[arg(long, default_value_t = 0.85)]
    min_top1_agreement: f64,
    #[arg(long, default_value_t = 0.15)]
    max_mean_kl: f64,
    #[arg(long, default_value_t = 0.92)]
    min_gated_agreement: f64,
    #[arg(long, default_value_t = 0.30)]
    min_gated_coverage: f64,
}

#[cfg(feature = "server")]
#[derive(Clone, Copy, ValueEnum)]
enum SteeringScopeArg {
    All,
    Last,
}

#[cfg(feature = "server")]
impl From<SteeringScopeArg> for sidepull::snapshots::steering::SteeringScope {
    fn from(value: SteeringScopeArg) -> Self {
        match value {
            SteeringScopeArg::All => Self::All,
            SteeringScopeArg::Last => Self::Last,
        }
    }
}

#[cfg(feature = "server")]
#[derive(Args)]
struct SteerGuardrailArgs {
    /// Base HTTP(S) origin of the running /v2 snapshot service.
    #[arg(long, default_value = "http://127.0.0.1:18090")]
    url: String,
    /// Optional local Unix domain socket serving the /v2 service.
    #[arg(long)]
    uds: Option<PathBuf>,
    /// Guardrail suite JSON path.
    #[arg(long, default_value = research::DEFAULT_GUARDRAIL_SUITE)]
    suite: PathBuf,
    /// Number of leading cases used to extract the contrastive H18 direction.
    #[arg(long, default_value_t = 12)]
    extract_cases: usize,
    /// Alpha steering scales to evaluate.
    #[arg(
        long,
        num_args = 1..,
        default_values_t = vec![0.5, 1.0, 2.0, 4.0],
        allow_hyphen_values = true
    )]
    alphas: Vec<f64>,
    /// H18 steering scope (all rows or last row only).
    #[arg(long, value_enum, default_value_t = SteeringScopeArg::All)]
    scope: SteeringScopeArg,
    /// Request timeout in seconds.
    #[arg(long, default_value_t = 120.0)]
    timeout: f64,
    /// Optional path to write JSON results report.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Validate suite and print plan without touching the network or GPU.
    #[arg(long)]
    dry_run: bool,
    /// Explicit confirmation required before driving the shared GPU service.
    #[arg(long)]
    allow_gpu: bool,
}

#[derive(Clone, Copy, ValueEnum)]
enum SnapshotProfileArg {
    #[value(name = "split18-30-v1")]
    Split18_30V1,
    #[value(name = "full-v1")]
    FullV1,
}

impl SnapshotProfileArg {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Split18_30V1 => research::SPLIT_PROFILE,
            Self::FullV1 => research::FULL_PROFILE,
        }
    }
}

#[derive(Args)]
struct BenchmarkArgs {
    /// Authorize a real model benchmark on CPU.
    #[arg(long, conflicts_with = "allow_gpu")]
    allow_cpu: bool,
    /// Authorize a real model benchmark with GPU offload.
    #[arg(long)]
    allow_gpu: bool,
    /// CPU inference threads per worker, including with GPU offload.
    #[arg(long, default_value_t = NativeConfig::DEFAULT_THREADS)]
    threads: usize,
}

#[derive(Args)]
struct QualifySnapshotsArgs {
    /// Snapshot worker bundle directory containing build.json.
    #[arg(long)]
    bundle: PathBuf,
    /// Model GGUF path.
    #[arg(long)]
    model: PathBuf,
    /// Frozen cases JSON corpus.
    #[arg(long, default_value = "examples/api-v1-cases.json")]
    cases: PathBuf,
    /// Enable GPU offload (also requires --allow-gpu).
    #[arg(long, requires = "allow_gpu")]
    gpu: bool,
    #[command(flatten)]
    benchmark: BenchmarkArgs,
    /// Snapshot worker profile to qualify.
    #[arg(long, value_enum, default_value_t = SnapshotProfileArg::Split18_30V1)]
    profile: SnapshotProfileArg,
    /// Optional cap on the number of corpus cases (0 = all cases).
    #[arg(long, default_value_t = 0)]
    limit: usize,
    /// Directory where qualification-<timestamp>.json is written.
    #[arg(long, default_value = "outputs/snapshots")]
    out: PathBuf,
}

#[derive(Args)]
struct RunUsecaseSuitesArgs {
    /// One or more suite directories or suite JSON files.
    #[arg(long, num_args = 1.., required = true)]
    suites: Vec<PathBuf>,
    /// New directory to write run.json, observations.jsonl, and summary.json into.
    #[arg(long)]
    out: PathBuf,
    /// Optional native API worker executable path override.
    #[arg(long)]
    worker: Option<PathBuf>,
    /// Worker bundle build.json manifest path.
    #[arg(long, default_value = "build/api-worker/build.json")]
    manifest: PathBuf,
    /// Model GGUF path.
    #[arg(long, default_value = "models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf")]
    model_path: PathBuf,
    /// Optional secondary GGUF shard (for example Qwen4 CPU engram/PLE shard).
    #[arg(long)]
    shard: Option<PathBuf>,
    /// Batch and ubatch size passed to the worker.
    #[arg(long, default_value_t = 256)]
    batch_size: usize,
    /// Disable shared prefix reuse across sibling questions.
    #[arg(long)]
    no_share_prefix: bool,
    /// Evaluate each request's questions in one batched decode.
    #[arg(long)]
    batched: bool,
    /// KV cells a batched worker reserves.
    #[arg(long, default_value_t = 8192)]
    batched_context: usize,
    /// Optional additional file path to append native worker log lines to.
    #[arg(long)]
    extra_log: Option<PathBuf>,
    /// Enable GPU offload (also requires --allow-gpu).
    #[arg(long, requires = "allow_gpu")]
    gpu: bool,
    #[command(flatten)]
    benchmark: BenchmarkArgs,
}

#[derive(Subcommand)]
enum BenchCommand {
    /// Measure snapshot creation, promotion, host/disk restore, and branching timings.
    Snapshots(BenchSnapshotsArgs),
    /// Measure matched front-gateway vs direct /v2 latency over TCP or Unix socket.
    #[cfg(feature = "server")]
    Harness(BenchHarnessArgs),
    /// Benchmark single-pass vs discrete two-stage vs bounded micro-rider deliberation.
    #[command(name = "micro-deliberation")]
    MicroDeliberation(BenchMicroDeliberationArgs),
    /// Run or replay the Kev /v1/systemone competitor benchmark (HTTP mode requires --features server).
    #[command(name = "competitor-kev")]
    CompetitorKev(BenchCompetitorKevArgs),
    /// Import, map, score, and calibrate recorded Laya responses (Python laya runtime stays external).
    #[command(name = "competitor-laya-import")]
    CompetitorLayaImport(BenchCompetitorLayaImportArgs),
    /// Import, map, score, and calibrate recorded SO1 responses in separate or packed layout.
    #[command(name = "competitor-so1-import")]
    CompetitorSo1Import(BenchCompetitorSo1ImportArgs),
}

#[derive(Args)]
struct BenchSnapshotsArgs {
    /// Snapshot worker bundle directory containing build.json.
    #[arg(long)]
    bundle: PathBuf,
    /// Model GGUF path.
    #[arg(long)]
    model: PathBuf,
    /// Enable GPU offload (also requires --allow-gpu).
    #[arg(long, requires = "allow_gpu")]
    gpu: bool,
    #[command(flatten)]
    benchmark: BenchmarkArgs,
    /// Snapshot worker profile to benchmark.
    #[arg(long, value_enum, default_value_t = SnapshotProfileArg::Split18_30V1)]
    profile: SnapshotProfileArg,
    /// Repeats measured per prefix length.
    #[arg(long, default_value_t = DEFAULT_SNAPSHOT_REPEATS)]
    repeats: usize,
    /// Target prefix token lengths to measure.
    #[arg(
        long,
        num_args = 1..,
        default_values_t = DEFAULT_SNAPSHOT_PREFIX_TOKENS.to_vec()
    )]
    prefix_tokens: Vec<usize>,
    /// Output directory where bench-<timestamp>.json is written.
    #[arg(long, default_value = "outputs/snapshots")]
    out: PathBuf,
}

#[cfg(feature = "server")]
#[derive(Clone, Copy, ValueEnum)]
enum BenchHarnessModeArg {
    Automatic,
    Manual,
}

#[cfg(feature = "server")]
impl From<BenchHarnessModeArg> for bench::BenchHarnessMode {
    fn from(value: BenchHarnessModeArg) -> Self {
        match value {
            BenchHarnessModeArg::Automatic => Self::Automatic,
            BenchHarnessModeArg::Manual => Self::Manual,
        }
    }
}

#[cfg(feature = "server")]
#[derive(Args)]
struct BenchHarnessArgs {
    /// Front gateway HTTP(S) origin.
    #[arg(long, default_value = bench::DEFAULT_HARNESS_FRONT_URL)]
    front: String,
    /// Direct /v2 snapshot backend HTTP(S) origin.
    #[arg(long, default_value = bench::DEFAULT_HARNESS_BACKEND_URL)]
    backend: String,
    /// Optional private Unix domain socket path for the direct /v2 backend.
    #[arg(long)]
    backend_uds: Option<PathBuf>,
    /// Number of warm decision pairs to record per case (minimum 10).
    #[arg(long, default_value_t = 100)]
    pairs: usize,
    /// Number of paired capture/delete operations per case (minimum 1).
    #[arg(long, default_value_t = 10)]
    capture_pairs: usize,
    /// Front gateway mode (automatic cookie-scoped vs manual context_id).
    #[arg(long, value_enum, default_value_t = BenchHarnessModeArg::Automatic)]
    mode: BenchHarnessModeArg,
    /// Output JSON path for raw samples and bootstrap statistics.
    #[arg(long)]
    output: PathBuf,
    /// Path to hello.json fixture for the simple case.
    #[arg(long, default_value = bench::DEFAULT_HARNESS_HELLO_PATH)]
    hello: PathBuf,
    /// Path to guardrail-policy-gates.json suite for the complex case.
    #[arg(long, default_value = bench::DEFAULT_HARNESS_GUARDRAIL_SUITE)]
    guardrail_suite: PathBuf,
    /// Per-request HTTP timeout in seconds.
    #[arg(long, default_value_t = 180.0)]
    timeout: f64,
}

#[derive(Args)]
struct BenchMicroDeliberationArgs {
    /// Suite JSON paths or directories to evaluate.
    #[arg(
        long,
        num_args = 1..,
        default_values_t = DEFAULT_MICRO_DELIBERATION_SUITES.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>()
    )]
    suites: Vec<String>,
    /// Optional native snapshot worker executable path override.
    #[arg(long)]
    worker: Option<PathBuf>,
    /// Snapshot worker build.json manifest path.
    #[arg(long, default_value = "build/api-snapshot-worker/build.json")]
    manifest: PathBuf,
    /// Model GGUF path.
    #[arg(long, default_value = "models/gemma-4-E4B-it-UD-Q4_K_XL.gguf")]
    model: PathBuf,
    /// Snapshot worker profile to launch.
    #[arg(long, value_enum, default_value_t = SnapshotProfileArg::FullV1)]
    profile: SnapshotProfileArg,
    /// Context size passed to the native snapshot worker.
    #[arg(long, default_value_t = 2048)]
    context_size: usize,
    /// Batch size passed to the native snapshot worker.
    #[arg(long, default_value_t = 256)]
    batch_size: usize,
    /// Micro-batch size passed to the native snapshot worker.
    #[arg(long, default_value_t = 256)]
    ubatch_size: usize,
    /// Optional path to write the full JSON benchmark report.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Validate suites and report Stage-1/Stage-2 family plans on CPU without touching GPU.
    #[arg(long)]
    dry_run: bool,
    #[command(flatten)]
    benchmark: BenchmarkArgs,
}

#[derive(Args)]
struct BenchCompetitorKevArgs {
    /// One or more suite directories or suite JSON files.
    #[arg(long, num_args = 1.., required = true)]
    suites: Vec<PathBuf>,
    /// New directory to write run.json, observations.jsonl, summary.json, and kev-extras.json into.
    #[arg(long, required_unless_present = "dry_run")]
    out: Option<PathBuf>,
    /// Optional JSONL file of recorded Kev responses for offline replay/scoring (zero network).
    #[arg(long)]
    responses: Option<PathBuf>,
    /// Base URL of a running Kev /v1/systemone server (live HTTP mode requires --features server).
    #[arg(long, default_value = "http://127.0.0.1:8009")]
    base_url: String,
    /// Model identifier sent in Kev /v1/systemone payloads.
    #[arg(long, default_value = "kev-latest")]
    model: String,
    /// Per-request HTTP timeout in seconds.
    #[arg(long, default_value_t = 300.0)]
    timeout: f64,
    /// Retry count on 5xx / transport failures in HTTP mode.
    #[arg(long, default_value_t = 3)]
    retries: usize,
    /// Optional JSON file of weight hashes and revisions copied into run.json.
    #[arg(long)]
    provenance: Option<PathBuf>,
    /// Validate suites and emit request plan without network or output writes.
    #[arg(long)]
    dry_run: bool,
}

#[derive(Args)]
struct BenchCompetitorLayaImportArgs {
    /// One or more suite directories or suite JSON files.
    #[arg(long, num_args = 1.., required = true)]
    suites: Vec<PathBuf>,
    /// Recorded Laya responses JSONL file produced by the external Python laya runtime.
    #[arg(long)]
    responses: PathBuf,
    /// New directory to write run.json, observations.jsonl, summary.json, and laya-extras.json into.
    #[arg(long)]
    out: PathBuf,
    /// Laya checkpoint identifier recorded in run.json.
    #[arg(long, default_value = "typed-decisions")]
    checkpoint: String,
    /// Optional Sidepull observations.jsonl for the reference calibration report.
    #[arg(long)]
    reference: Option<PathBuf>,
    /// Optional JSON file of weight hashes and revisions copied into run.json.
    #[arg(long)]
    provenance: Option<PathBuf>,
}

#[derive(Clone, Copy, ValueEnum)]
enum So1ModeArg {
    Separate,
    Packed,
}

impl From<So1ModeArg> for So1Mode {
    fn from(value: So1ModeArg) -> Self {
        match value {
            So1ModeArg::Separate => Self::Separate,
            So1ModeArg::Packed => Self::Packed,
        }
    }
}

#[derive(Args)]
struct BenchCompetitorSo1ImportArgs {
    /// One or more suite directories or suite JSON files.
    #[arg(long, num_args = 1.., required = true)]
    suites: Vec<PathBuf>,
    /// Recorded SO1 helper calls and decisions JSONL file.
    #[arg(long)]
    responses: PathBuf,
    /// SO1 prompt layout mode (separate or packed).
    #[arg(long, value_enum)]
    mode: So1ModeArg,
    /// New directory to write run.json, observations.jsonl, summary.json, and so1-extras.json into.
    #[arg(long)]
    out: PathBuf,
    /// Optional Sidepull observations.jsonl for the reference calibration report.
    #[arg(long)]
    reference: Option<PathBuf>,
    /// Optional JSON file of weight hashes and revisions copied into run.json.
    #[arg(long)]
    provenance: Option<PathBuf>,
}

#[cfg(feature = "server")]
#[derive(Clone, Copy, ValueEnum)]
enum TetrisAgentArg {
    Choice,
    Strategy,
    Score,
    Heuristic,
    Rules,
    Pruned,
    Random,
}

#[cfg(feature = "server")]
impl From<TetrisAgentArg> for sidepull::tetris::TetrisAgent {
    fn from(value: TetrisAgentArg) -> Self {
        match value {
            TetrisAgentArg::Choice => Self::Choice,
            TetrisAgentArg::Strategy => Self::Strategy,
            TetrisAgentArg::Score => Self::Score,
            TetrisAgentArg::Heuristic => Self::Heuristic,
            TetrisAgentArg::Rules => Self::Rules,
            TetrisAgentArg::Pruned => Self::Pruned,
            TetrisAgentArg::Random => Self::Random,
        }
    }
}

#[cfg(feature = "server")]
#[derive(Clone, Copy, ValueEnum)]
enum TetrisApiArg {
    Gateway,
    V2,
    V1,
}

#[cfg(feature = "server")]
impl From<TetrisApiArg> for sidepull::tetris::TetrisApi {
    fn from(value: TetrisApiArg) -> Self {
        match value {
            TetrisApiArg::Gateway => Self::Gateway,
            TetrisApiArg::V2 => Self::V2,
            TetrisApiArg::V1 => Self::V1,
        }
    }
}

#[cfg(feature = "server")]
#[derive(Clone, Copy, ValueEnum)]
enum TetrisMovementArg {
    Das,
    Charged,
    Tap,
}

#[cfg(feature = "server")]
impl From<TetrisMovementArg> for sidepull::tetris::MovementMode {
    fn from(value: TetrisMovementArg) -> Self {
        match value {
            TetrisMovementArg::Das => Self::Das,
            TetrisMovementArg::Charged => Self::Charged,
            TetrisMovementArg::Tap => Self::Tap,
        }
    }
}

#[cfg(feature = "server")]
#[derive(Args)]
struct PlayTetrisArgs {
    /// Controller policy.
    #[arg(long, value_enum, default_value_t = TetrisAgentArg::Choice)]
    agent: TetrisAgentArg,
    /// Service base URL; defaults depend on --api (:8092 gateway, :8091 v2, :8090 v1).
    #[arg(long)]
    url: Option<String>,
    /// API transport mode: gateway (:8092), native snapshots (:8091), or ordinary v1 (:8090).
    #[arg(long, value_enum, default_value_t = TetrisApiArg::Gateway)]
    api: TetrisApiArg,
    /// Seed for the 7-bag randomizer.
    #[arg(long, default_value_t = 0, allow_hyphen_values = true)]
    seed: i64,
    /// Maximum pieces to place before stopping.
    #[arg(long, default_value_t = 200)]
    max_pieces: usize,
    /// Score agent: append outcome stats to each drawn board.
    #[arg(long)]
    hints: bool,
    /// Strategy agent: apply the strategy's hard rules before asking.
    #[arg(long)]
    rules: bool,
    /// Real-time mode: pieces fall at NES gravity while the agent decides.
    #[arg(long)]
    realtime: bool,
    /// Starting NES level (gravity and scoring).
    #[arg(long, default_value_t = 0)]
    start_level: usize,
    /// Ask only about Pareto non-dominated placements.
    #[arg(long)]
    prune: bool,
    /// Shorter option text for choice descriptions.
    #[arg(long)]
    compact: bool,
    /// Choice/pruned: choose among two-move plans using the visible next-piece preview.
    #[arg(long)]
    lookahead: bool,
    /// Real-time lateral movement model: NES DAS, pre-charged DAS, or tapping.
    #[arg(long, value_enum, default_value_t = TetrisMovementArg::Das)]
    movement: TetrisMovementArg,
    /// Presses per second when --movement tap is selected.
    #[arg(long, default_value_t = 15.0)]
    tap_hz: f64,
    /// Choice agent: keep static rules as state and pass varying board in question instructions.
    #[arg(long)]
    static_state: bool,
    /// Render board rows without spaces between cells.
    #[arg(long)]
    dense_board: bool,
    /// Real-time mode: apply NES entry delay and line-clear pause between pieces.
    #[arg(long)]
    nes_delays: bool,
    /// Real-time mode: plan during entry delay once the board is confirmed (ADR 0010).
    #[arg(long)]
    pipeline: bool,
    /// Redraw the board on stdout after each move.
    #[arg(long)]
    watch: bool,
    /// Seconds to sleep between moves when --watch is enabled.
    #[arg(long, default_value_t = 0.0)]
    delay: f64,
    /// Print one summary line per move.
    #[arg(long)]
    verbose: bool,
    /// Write every move and HTTP exchange as JSONL for tetris_replay.html.
    #[arg(long)]
    trace: Option<PathBuf>,
    /// Per-request HTTP timeout in seconds.
    #[arg(long, default_value_t = 60.0)]
    timeout: f64,
}

fn load_rows(path: &Path, evidence_mode: bool) -> Result<Vec<Value>, String> {
    let parse = if evidence_mode {
        evidence::parse_json
    } else {
        semif::parse_strict_json
    };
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
            items.push(parse(line)?);
        }
        items
    } else {
        match parse(&text)? {
            Value::Array(items) => items,
            other => vec![other],
        }
    };
    if raw.is_empty() {
        return Err("input contains no requests".to_owned());
    }
    Ok(raw)
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct EvidenceRequest {
    request: Value,
    evidence: Policy,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Replay {
    answers: Value,
    evidence: Policy,
}

fn run_evidence(input: &Path, output: &Path) -> Result<(), String> {
    let mut results = Vec::new();
    for row in load_rows(input, true)? {
        let Replay { answers, evidence } =
            serde_json::from_value(row).map_err(|e| e.to_string())?;
        results.push(evidence.resolve(&answers).map_err(|e| e.to_string())?);
    }
    write_responses(output, &results)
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
    let mut requests = Vec::new();
    for row in load_rows(&args.input, args.evidence)? {
        let (request, policy) = if args.evidence {
            let EvidenceRequest { request, evidence } =
                serde_json::from_value(row).map_err(|e| e.to_string())?;
            if args.batched && matches!(evidence, Policy::Presence { .. }) {
                return Err("presence requires sequential evaluation".to_owned());
            }
            evidence.validate(&request).map_err(|e| e.to_string())?;
            (request, Some(evidence))
        } else {
            (row, None)
        };
        semif::validate_decision_request(&request).map_err(|err| err.to_string())?;
        requests.push((request, policy));
    }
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
            for (request, policy) in requests {
                let response = match policy {
                    Some(policy) => engine.decide_with_evidence(request, &policy, options).await,
                    None => engine.decide(request, options).await,
                }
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
                "executable": manifest["executable"],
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
        BundleCommand::Info {
            version,
            flavor,
            kind,
        } => {
            let mut info = serde_json::Map::new();
            info.insert(
                "crate_version".to_owned(),
                Value::String(env!("CARGO_PKG_VERSION").to_owned()),
            );
            info.insert(
                "macos_minimum".to_owned(),
                Value::String(bundle::MACOS_MINIMUM.to_owned()),
            );
            info.insert(
                "upstream_llama_revision".to_owned(),
                Value::String(UPSTREAM_LLAMA_REVISION.to_owned()),
            );
            info.insert(
                "upstream_llama_tag".to_owned(),
                Value::String(UPSTREAM_LLAMA_TAG.to_owned()),
            );
            info.insert(
                "tested_llama_revision".to_owned(),
                Value::String(TESTED_LLAMA_REVISION.to_owned()),
            );
            info.insert(
                "tested_llama_tag".to_owned(),
                Value::String(TESTED_LLAMA_TAG.to_owned()),
            );
            if let Some(flavor) = flavor {
                let ver = match version {
                    Some(v) if !v.trim().is_empty() => v,
                    Some(_) => return Err("--version must not be empty".to_owned()),
                    None => env!("CARGO_PKG_VERSION").to_owned(),
                };
                let flavor_str = flavor.as_str();
                let kind_str = kind.as_str();
                let name = bundle::asset_name(&ver, flavor_str, kind_str)
                    .map_err(|err| err.to_string())?;
                let platform =
                    bundle::flavor_platform(flavor_str).map_err(|err| err.to_string())?;
                let backend = bundle::flavor_backend(flavor_str).map_err(|err| err.to_string())?;
                info.insert("version".to_owned(), Value::String(ver));
                info.insert("kind".to_owned(), Value::String(kind_str.to_owned()));
                info.insert(
                    "executable".to_owned(),
                    json!(bundle::kind_executable(kind_str).map_err(|err| err.to_string())?),
                );
                info.insert("flavor".to_owned(), Value::String(flavor_str.to_owned()));
                info.insert("platform".to_owned(), Value::String(platform.to_owned()));
                info.insert("backend".to_owned(), Value::String(backend.to_owned()));
                info.insert("asset_name".to_owned(), Value::String(name));
            } else if let Some(v) = version {
                if v.trim().is_empty() {
                    return Err("--version must not be empty".to_owned());
                }
                info.insert("version".to_owned(), Value::String(v));
            }
            let rendered = serde_json::to_string_pretty(&Value::Object(info))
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

fn run_changelog_notes(args: ChangelogNotesArgs) -> changelog::Result<()> {
    let notes = changelog::extract_notes_from_file(&args.changelog, &args.version)?;
    let mut stdout = io::stdout().lock();
    stdout.write_all(notes.as_bytes())?;
    stdout.flush()?;
    Ok(())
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

fn run_compare_upgrade(args: &CompareUpgradeArgs) -> Result<bool, String> {
    let read = |path| upgrade::read_record(path).map_err(|err| err.to_string());
    let report = upgrade::compare_records(
        &read(&args.baseline)?,
        &read(&args.candidate)?,
        args.max_logit_change,
    )
    .map_err(|err| err.to_string())?;
    if let Some(out) = &args.out {
        write_json_pretty(out, &report)?;
    }
    let rendered = serde_json::to_string_pretty(&upgrade::summary(&report))
        .map_err(|err| format!("JSON error: {err}"))?;
    println!("{rendered}");
    Ok(report["passed"] == true)
}

fn run_compare(command: CompareCommand) -> Result<ExitCode, String> {
    match command {
        CompareCommand::Upgrade(args) => {
            return Ok(if run_compare_upgrade(&args)? {
                ExitCode::SUCCESS
            } else {
                eprintln!("error: the candidate has changes ADR 0025 doesn't explain");
                ExitCode::from(1)
            });
        }
        CompareCommand::Fallback(args) => {
            let report = compare::compare_fallback(&args.sequential, &args.batched)
                .map_err(|err| err.to_string())?;
            if let Some(out) = &args.out {
                write_json_pretty(out, &report)?;
            }
            let summary = compare::compare_fallback_summary(&report);
            let rendered = serde_json::to_string_pretty(&summary)
                .map_err(|err| format!("JSON error: {err}"))?;
            println!("{rendered}");
        }
        CompareCommand::Observations(args) => {
            let report = compare::compare_observations(&args.left, &args.right)
                .map_err(|err| err.to_string())?;
            if let Some(out) = &args.out {
                write_json_pretty(out, &report)?;
            }
            let summary = compare::compare_observations_summary(&report);
            let rendered = serde_json::to_string_pretty(&summary)
                .map_err(|err| format!("JSON error: {err}"))?;
            println!("{rendered}");
        }
        CompareCommand::CompetitorOutcomes(args) => {
            let report = compare::compare_competitor_outcomes(
                &args.left,
                &args.right,
                &args.left_name,
                &args.right_name,
            )
            .map_err(|err| err.to_string())?;
            if let Some(out) = &args.out {
                write_json_pretty(out, &report)?;
            }
            let summary = compare::compare_competitor_outcomes_summary(&report);
            let rendered = serde_json::to_string_pretty(&summary)
                .map_err(|err| format!("JSON error: {err}"))?;
            println!("{rendered}");
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn run_research(command: ResearchCommand) -> Result<(), ResearchError> {
    match command {
        ResearchCommand::TrainTunedLens(args) => {
            let token_ids = research::parse_label_token_ids(&args.label_token_ids)?;
            let options = TrainTunedLensOptions {
                samples: args.samples,
                model: args.model,
                model_sha256: args.model_sha256,
                label_token_ids: token_ids,
                output: args.output,
                summary_output: args.summary_output,
                val_fraction: args.val_fraction,
                ridge_alpha: args.ridge_alpha,
                rms_norm_eps: args.rms_norm_eps,
                softcap: args.softcap,
                min_logit_margin: args.min_logit_margin,
                min_entropy_concentration: args.min_entropy_concentration,
                min_top1_agreement: args.min_top1_agreement,
                max_mean_kl: args.max_mean_kl,
                min_gated_agreement: args.min_gated_agreement,
                min_gated_coverage: args.min_gated_coverage,
            };
            let _ = research::run_train_tuned_lens(&options)?;
            Ok(())
        }
        #[cfg(feature = "server")]
        ResearchCommand::SteerGuardrail(args) => {
            let options = research::SteerGuardrailOptions {
                url: args.url,
                uds: args.uds,
                suite: args.suite,
                extract_cases: args.extract_cases,
                alphas: args.alphas,
                scope: args.scope.into(),
                timeout_secs: args.timeout,
                out: args.out,
                dry_run: args.dry_run,
                allow_gpu: args.allow_gpu,
            };
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .map_err(|err| ResearchError::config(err.to_string()))?;
            let _ = runtime.block_on(research::run_steer_guardrail(&options))?;
            Ok(())
        }
        ResearchCommand::QualifySnapshots(args) => {
            let options = QualifySnapshotsOptions {
                bundle: args.bundle,
                model: args.model,
                cases: args.cases,
                gpu: args.gpu,
                threads: args.benchmark.threads,
                allow_cpu: args.benchmark.allow_cpu,
                allow_gpu: args.benchmark.allow_gpu,
                profile: args.profile.as_str().to_owned(),
                limit: args.limit,
                out: args.out,
            };
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|err| ResearchError::config(err.to_string()))?;
            let _ = runtime.block_on(research::run_qualify_snapshots(&options))?;
            Ok(())
        }
        ResearchCommand::RunUsecaseSuites(args) => {
            let options = UseCaseSuitesOptions {
                suites: args.suites,
                out: args.out,
                worker: args.worker,
                manifest: args.manifest,
                model_path: args.model_path,
                shard: args.shard,
                batch_size: args.batch_size,
                no_share_prefix: args.no_share_prefix,
                batched: args.batched,
                batched_context: args.batched_context,
                extra_log: args.extra_log,
                gpu: args.gpu,
                threads: args.benchmark.threads,
                allow_cpu: args.benchmark.allow_cpu,
                allow_gpu: args.benchmark.allow_gpu,
            };
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|err| ResearchError::config(err.to_string()))?;
            let _ = runtime.block_on(research::run_usecase_suites(&options))?;
            Ok(())
        }
    }
}

fn run_bench(command: BenchCommand) -> Result<(), BenchError> {
    match command {
        BenchCommand::Snapshots(args) => {
            let options = BenchSnapshotsOptions {
                bundle: args.bundle,
                model: args.model,
                gpu: args.gpu,
                threads: args.benchmark.threads,
                allow_cpu: args.benchmark.allow_cpu,
                allow_gpu: args.benchmark.allow_gpu,
                profile: args.profile.as_str().to_owned(),
                repeats: args.repeats,
                prefix_tokens: args.prefix_tokens,
                out: args.out,
            };
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|err| BenchError::config(err.to_string()))?;
            let _ = runtime.block_on(bench::run_bench_snapshots(&options))?;
            Ok(())
        }
        #[cfg(feature = "server")]
        BenchCommand::Harness(args) => {
            let options = bench::BenchHarnessOptions {
                front: args.front,
                backend: args.backend,
                backend_uds: args.backend_uds,
                pairs: args.pairs,
                capture_pairs: args.capture_pairs,
                mode: args.mode.into(),
                output: args.output,
                hello: args.hello,
                guardrail_suite: args.guardrail_suite,
                timeout_secs: args.timeout,
            };
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .map_err(|err| BenchError::config(err.to_string()))?;
            let _ = runtime.block_on(bench::run_bench_harness(&options))?;
            Ok(())
        }
        BenchCommand::MicroDeliberation(args) => {
            let options = BenchmarkMicroDeliberationOptions {
                suites: args.suites.into_iter().map(PathBuf::from).collect(),
                worker: args.worker,
                manifest: args.manifest,
                model: args.model,
                profile: args.profile.as_str().to_owned(),
                context_size: args.context_size,
                batch_size: args.batch_size,
                ubatch_size: args.ubatch_size,
                out: args.out,
                dry_run: args.dry_run,
                threads: args.benchmark.threads,
                allow_cpu: args.benchmark.allow_cpu,
                allow_gpu: args.benchmark.allow_gpu,
            };
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|err| BenchError::config(err.to_string()))?;
            let _ = runtime.block_on(bench::run_benchmark_micro_deliberation(&options))?;
            Ok(())
        }
        BenchCommand::CompetitorKev(args) => {
            let options = CompetitorKevOptions {
                suites: args.suites,
                out: args.out,
                responses: args.responses,
                base_url: args.base_url,
                model: args.model,
                timeout_secs: args.timeout,
                retries: args.retries,
                retry_base_delay: Duration::from_secs(1),
                provenance: args.provenance,
                dry_run: args.dry_run,
            };
            let outcome = if options.dry_run || options.responses.is_some() {
                competitors::run_competitor_kev_offline(&options)
            } else {
                run_competitor_kev_live(&options)
            };
            outcome.map(|_| ()).map_err(competitor_err_to_bench)
        }
        BenchCommand::CompetitorLayaImport(args) => {
            let options = CompetitorLayaImportOptions {
                suites: args.suites,
                responses: args.responses,
                out: args.out,
                checkpoint: args.checkpoint,
                reference: args.reference,
                provenance: args.provenance,
            };
            competitors::run_competitor_laya_import(&options)
                .map(|_| ())
                .map_err(competitor_err_to_bench)
        }
        BenchCommand::CompetitorSo1Import(args) => {
            let options = CompetitorSo1ImportOptions {
                suites: args.suites,
                responses: args.responses,
                mode: args.mode.into(),
                out: args.out,
                reference: args.reference,
                provenance: args.provenance,
            };
            competitors::run_competitor_so1_import(&options)
                .map(|_| ())
                .map_err(competitor_err_to_bench)
        }
    }
}

fn competitor_err_to_bench(err: CompetitorError) -> BenchError {
    match err {
        CompetitorError::Config(msg) | CompetitorError::RequestFailed(msg) => {
            BenchError::config(msg)
        }
        CompetitorError::Io(io_err) => BenchError::Io(io_err),
    }
}

#[cfg(feature = "server")]
fn run_competitor_kev_live(options: &CompetitorKevOptions) -> competitors::Result<Value> {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|err| CompetitorError::config(err.to_string()))?;
    runtime.block_on(competitors::run_competitor_kev_http(options))
}

#[cfg(not(feature = "server"))]
fn run_competitor_kev_live(_options: &CompetitorKevOptions) -> competitors::Result<Value> {
    Err(CompetitorError::config(
        "live HTTP mode for `bench competitor-kev` requires building with `--features server,cli` (pass `--responses <JSONL>` for offline replay or `--dry-run` in lean `--features cli`)",
    ))
}

#[cfg(feature = "server")]
fn run_play_tetris(args: PlayTetrisArgs) -> Result<(), sidepull::tetris::TetrisError> {
    let options = sidepull::tetris::PlayTetrisOptions {
        agent: args.agent.into(),
        url: args.url,
        api: args.api.into(),
        seed: args.seed,
        max_pieces: args.max_pieces,
        hints: args.hints,
        rules: args.rules,
        realtime: args.realtime,
        start_level: args.start_level,
        prune: args.prune,
        compact: args.compact,
        lookahead: args.lookahead,
        movement: args.movement.into(),
        tap_hz: args.tap_hz,
        static_state: args.static_state,
        dense_board: args.dense_board,
        nes_delays: args.nes_delays,
        pipeline: args.pipeline,
        watch: args.watch,
        delay: args.delay,
        verbose: args.verbose,
        trace: args.trace,
        timeout_secs: args.timeout,
    };
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|err| sidepull::tetris::TetrisError::invalid(err.to_string()))?;
    let result = runtime.block_on(sidepull::tetris::play_tetris(&options))?;
    let rendered = serde_json::to_string(&result)
        .map_err(|err| sidepull::tetris::TetrisError::invalid(format!("JSON error: {err}")))?;
    println!("{rendered}");
    Ok(())
}

fn main() -> ExitCode {
    #[cfg(feature = "server")]
    {
        if sidepull::fake_worker::is_self_parity_worker_invocation() {
            let code = sidepull::fake_worker::run_v1_from_env();
            return ExitCode::from(u8::try_from(code).unwrap_or(1));
        }
        sidepull::validate::enable_self_parity_fixture_worker();
    }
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
    if let Command::Research { command } = cli.command {
        return match run_research(command) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                if let Some(msg) = err.message() {
                    eprintln!("error: {msg}");
                } else if matches!(err, ResearchError::Io(_)) {
                    eprintln!("error: {err}");
                }
                ExitCode::from(err.exit_code())
            }
        };
    }
    if let Command::Bench { command } = cli.command {
        return match run_bench(command) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                if let Some(msg) = err.message() {
                    eprintln!("error: {msg}");
                } else if matches!(err, BenchError::Io(_)) {
                    eprintln!("error: {err}");
                }
                ExitCode::from(err.exit_code())
            }
        };
    }
    #[cfg(feature = "server")]
    if let Command::PlayTetris(args) = cli.command {
        return match run_play_tetris(*args) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("error: {err}");
                ExitCode::from(err.exit_code())
            }
        };
    }
    if let Command::ChangelogNotes(args) = cli.command {
        return match run_changelog_notes(args) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("error: {err}");
                ExitCode::from(1)
            }
        };
    }
    let outcome = match cli.command {
        Command::Run(args) => run_decisions(args),
        Command::Evidence { input, output } => run_evidence(&input, &output),
        #[cfg(feature = "server")]
        Command::Serve(args) => run_serve(*args),
        #[cfg(feature = "server")]
        Command::Gateway(args) => run_gateway(*args),
        #[cfg(feature = "server")]
        Command::Validate { .. } => unreachable!(),
        Command::Research { .. } => unreachable!(),
        Command::Bench { .. } => unreachable!(),
        #[cfg(feature = "server")]
        Command::PlayTetris(_) => unreachable!(),
        Command::ChangelogNotes(_) => unreachable!(),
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
        Command::Compare { command } => {
            return run_compare(command).unwrap_or_else(|message| {
                eprintln!("error: {message}");
                ExitCode::from(2)
            });
        }
    };
    match outcome {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::from(2)
        }
    }
}
