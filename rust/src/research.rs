//! Research training, steering evaluation, snapshot qualification, and use-case suite runners.
//!
//! Faithful pure-Rust port of:
//! - `scripts/unridden/train_tuned_lens.py`
//! - `scripts/unridden/steer_guardrail.py` (gated behind `#[cfg(feature = "server")]`)
//! - `scripts/unridden/qualify_snapshots.py`
//! - `scripts/unridden/run_usecase_suites.py`
//!
//! Offline library pieces (`train_tuned_lens`, `qualify_snapshots`, `run_usecase_suites`)
//! live in the default crate with zero HTTP/axum/hyper dependencies so lean
//! `--features cli` stays clean. HTTP-backed `steer_guardrail` is gated behind
//! `#[cfg(feature = "server")]` and reuses `crate::validate::HttpClient`.

pub mod choice_replay;

use crate::{
    Engine, NativeConfig, Options,
    compiler::{ANSWER, Question, render},
    gate::{
        GateError, OrderedMap, area_under_risk_coverage, brier_toplabel, entropy_concentration,
        expected_calibration_error, is_sha256_hex, normalized_entropy, probability_margin,
        stable_softmax,
    },
    mapping::{alphabet, best, neumaier_sum},
    native::{self, Worker},
    semif::{parse_strict_json, validate_decision_request},
    snapshots::{
        lens::{
            DEFAULT_FINAL_LOGIT_SOFTCAPPING, DEFAULT_MAX_MEAN_KL,
            DEFAULT_MIN_ENTROPY_CONCENTRATION, DEFAULT_MIN_GATED_AGREEMENT,
            DEFAULT_MIN_GATED_COVERAGE, DEFAULT_MIN_LOGIT_MARGIN, DEFAULT_MIN_TOP1_AGREEMENT,
            DEFAULT_RIDGE_ALPHA, DEFAULT_RMS_NORM_EPS, FitTunedLensConfig, LensError,
            LensQualityThresholds, Matrix, TunedLensArtifact, TunedLensGateConfig, Vector,
            extract_gguf_head_weights, fit_tuned_lens,
        },
        steering::{SteeringError, decode_f32},
    },
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    fmt,
    fs::{self, File, OpenOptions},
    io::{self, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    process::Command,
    time::{Instant, SystemTime, UNIX_EPOCH},
};
use uuid::Uuid;

#[cfg(feature = "server")]
use crate::{
    snapshots::steering::{SteeringScope, contrastive_direction, decode_rows_value, make_steering},
    validate::{HttpClient, ValidateError},
};

/// Canonical llama.cpp worker stderr log path tailed by promtail.
pub const CANONICAL_WORKER_LOG: &str = "/tmp/llama-server.log";

/// Error returned by research tools, separating configuration/guard errors (exit 2)
/// from qualification gate failures (exit 1).
#[derive(Debug)]
pub enum ResearchError {
    /// Invalid CLI arguments, missing consent, malformed fixture, or I/O error (exit 2).
    Config(String),
    /// A qualification release gate failed (exit 1).
    Failed(String),
    /// Underlying filesystem I/O error (exit 2).
    Io(io::Error),
}

impl ResearchError {
    pub fn config(message: impl Into<String>) -> Self {
        Self::Config(message.into())
    }

    pub fn failed(message: impl Into<String>) -> Self {
        Self::Failed(message.into())
    }

    pub fn exit_code(&self) -> u8 {
        match self {
            Self::Config(_) | Self::Io(_) => 2,
            Self::Failed(_) => 1,
        }
    }

    pub fn message(&self) -> Option<&str> {
        match self {
            Self::Config(msg) | Self::Failed(msg) => (!msg.is_empty()).then_some(msg.as_str()),
            Self::Io(_) => None,
        }
    }
}

impl fmt::Display for ResearchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(msg) | Self::Failed(msg) => f.write_str(msg),
            Self::Io(err) => fmt::Display::fmt(err, f),
        }
    }
}

impl std::error::Error for ResearchError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for ResearchError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<LensError> for ResearchError {
    fn from(err: LensError) -> Self {
        Self::Config(err.to_string())
    }
}

impl From<SteeringError> for ResearchError {
    fn from(err: SteeringError) -> Self {
        Self::Config(err.to_string())
    }
}

impl From<GateError> for ResearchError {
    fn from(err: GateError) -> Self {
        Self::Config(err.to_string())
    }
}

impl From<crate::Error> for ResearchError {
    fn from(err: crate::Error) -> Self {
        Self::Config(err.to_string())
    }
}

#[cfg(feature = "server")]
impl From<ValidateError> for ResearchError {
    fn from(err: ValidateError) -> Self {
        match err {
            ValidateError::Config(msg) => Self::Config(msg),
            ValidateError::CheckFailed(msg) => Self::Config(msg),
        }
    }
}

pub type Result<T> = std::result::Result<T, ResearchError>;

// ---------------------------------------------------------------------------
// Shared file, hash, timestamp, logging, and GPU preflight helpers
// ---------------------------------------------------------------------------

/// Compute the lowercase hex SHA-256 digest of a file.
pub fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path)
        .map_err(|err| ResearchError::config(format!("cannot open {}: {err}", path.display())))?;
    let mut hasher = Sha256::new();
    io::copy(&mut file, &mut hasher)
        .map_err(|err| ResearchError::config(format!("cannot read {}: {err}", path.display())))?;
    Ok(format!("{:x}", hasher.finalize()))
}

fn validate_output_path(path: &Path, label: &str) -> Result<()> {
    if path.as_os_str().is_empty() {
        return Err(ResearchError::config(format!(
            "{label} path must not be empty"
        )));
    }
    if path
        .as_os_str()
        .as_encoded_bytes()
        .last()
        .copied()
        .is_some_and(|b| std::path::is_separator(b as char))
    {
        return Err(ResearchError::config(format!(
            "{label} path {} must be a file path, not a directory",
            path.display()
        )));
    }
    if fs::metadata(path).is_ok_and(|meta| meta.is_dir()) {
        return Err(ResearchError::config(format!(
            "{label} path {} is a directory",
            path.display()
        )));
    }
    Ok(())
}

fn canonical_parent_and_name(path: &Path) -> Option<(PathBuf, std::ffi::OsString)> {
    let name = path.file_name()?.to_os_string();
    let parent = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    Some((parent.canonicalize().ok()?, name))
}

struct StagedFile {
    tmp_path: PathBuf,
    target_path: PathBuf,
    committed: bool,
}

impl StagedFile {
    fn create(target: &Path, label: &str, bytes: &[u8]) -> Result<Self> {
        validate_output_path(target, label)?;
        let parent = match target.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => {
                fs::create_dir_all(parent)?;
                parent
            }
            _ => Path::new("."),
        };
        let tmp_path = parent.join(format!(".sidepull-{}.tmp", Uuid::new_v4().simple()));
        let staged = Self {
            tmp_path,
            target_path: target.to_path_buf(),
            committed: false,
        };
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&staged.tmp_path)?;
        file.write_all(bytes)?;
        file.flush()?;
        Ok(staged)
    }

    fn commit(mut self) -> Result<()> {
        fs::rename(&self.tmp_path, &self.target_path)?;
        self.committed = true;
        Ok(())
    }
}

impl Drop for StagedFile {
    fn drop(&mut self) {
        if !self.committed {
            let _ = fs::remove_file(&self.tmp_path);
        }
    }
}

/// Write a pretty-printed JSON file with a trailing newline, creating parent directories.
pub fn write_json_pretty(path: &Path, value: &Value) -> Result<()> {
    let rendered = serde_json::to_string_pretty(value)
        .map_err(|err| ResearchError::config(format!("JSON serialization error: {err}")))?;
    let bytes = format!("{rendered}\n");
    StagedFile::create(path, "output", bytes.as_bytes())?.commit()
}

fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

/// Format current UTC timestamp as `YYYYMMDDTHHMMSS` without external date crates.
pub(crate) fn utc_timestamp_compact() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3600;
    let minute = (rem % 3600) / 60;
    let second = rem % 60;
    // Howard Hinnant civil-from-days algorithm
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let mut year = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    if month <= 2 {
        year += 1;
    }
    format!("{year:04}{month:02}{day:02}T{hour:02}{minute:02}{second:02}")
}

pub(crate) fn check_benchmark_threads(threads: usize) -> Result<()> {
    if !(1..=i32::MAX as usize).contains(&threads) {
        return Err(ResearchError::config(
            "--threads must be a positive 32-bit integer",
        ));
    }
    Ok(())
}

pub(crate) fn gpu_consent_hint(reason: &str) -> String {
    let patterns = crate::worker_names::SERVICE_PATTERNS.join("' '");
    format!(
        "{reason}. Before passing --allow-gpu, check `systemctl --user list-units --state=running '{patterns}'` and `nvidia-smi --query-gpu=memory.free --format=csv`."
    )
}

pub(crate) fn benchmark_preflight(
    command: &str,
    model: &Path,
    threads: usize,
    allow_cpu: bool,
    allow_gpu: bool,
    plan: impl fmt::Display,
) -> Result<()> {
    if allow_cpu == allow_gpu {
        return Err(ResearchError::config(format!(
            "{command} runs a real model benchmark and can sustain high CPU usage. Choose exactly one of --allow-cpu or --allow-gpu. Use --threads N to set inference threads (default {}).",
            NativeConfig::DEFAULT_THREADS
        )));
    }
    check_benchmark_threads(threads)?;
    let device = if allow_gpu { "GPU" } else { "CPU" };
    let unit = if threads == 1 { "thread" } else { "threads" };
    eprintln!(
        "{command} benchmark | {device} | {threads} CPU inference {unit} | model {}\n{plan}. This can take a long time. Press Ctrl+C to stop.",
        model.display()
    );
    if allow_gpu {
        preflight_gpu_checks()?;
    }
    Ok(())
}

#[cfg(feature = "server")]
pub(crate) fn service_preflight(command: &str, plan: impl fmt::Display) {
    eprintln!(
        "{command} | live model service | {plan}\nThe service controls CPU/GPU use and inference threads. Press Ctrl+C to stop sending requests."
    );
}

/// Run standard GPU preflight checks before starting a real GPU worker.
pub fn preflight_gpu_checks() -> Result<()> {
    let units = Command::new("systemctl")
        .args(["--user", "list-units", "--state=running"])
        .args(crate::worker_names::SERVICE_PATTERNS)
        .output()
        .map_err(|err| ResearchError::config(format!("failed to run systemctl: {err}")))?;
    eprint!("{}", String::from_utf8_lossy(&units.stdout));
    if !units.status.success() {
        return Err(ResearchError::config(format!(
            "systemctl preflight check failed: {}",
            String::from_utf8_lossy(&units.stderr).trim()
        )));
    }
    let smi = Command::new("nvidia-smi")
        .args(["--query-gpu=memory.free", "--format=csv"])
        .output()
        .map_err(|err| ResearchError::config(format!("failed to run nvidia-smi: {err}")))?;
    eprint!("{}", String::from_utf8_lossy(&smi.stdout));
    if !smi.status.success() {
        return Err(ResearchError::config(format!(
            "nvidia-smi preflight check failed: {}",
            String::from_utf8_lossy(&smi.stderr).trim()
        )));
    }
    Ok(())
}

fn snapshot_log_offset(path: &Path) -> u64 {
    fs::metadata(path).map(|m| m.len()).unwrap_or(0)
}

fn sync_worker_log_slice(source: &Path, start_offset: u64, dests: &[PathBuf]) -> Vec<String> {
    let mut file = match File::open(source) {
        Ok(file) => file,
        Err(_) => return Vec::new(),
    };
    let len = file.metadata().map(|m| m.len()).unwrap_or(0);
    let offset = if start_offset <= len { start_offset } else { 0 };
    if file.seek(SeekFrom::Start(offset)).is_err() {
        return Vec::new();
    }
    let mut buf = Vec::new();
    if file.read_to_end(&mut buf).is_err() {
        return Vec::new();
    }
    let canonical_source = source.canonicalize().ok();
    for dest in dests {
        if let Some(ref src_canon) = canonical_source
            && dest.canonicalize().ok().as_ref() == Some(src_canon)
        {
            continue;
        }
        if let Some(parent) = dest.parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(mut out) = OpenOptions::new().create(true).append(true).open(dest) {
            let _ = out.write_all(&buf);
        }
    }
    let text = String::from_utf8_lossy(&buf);
    let lines: Vec<String> = text.lines().map(str::to_owned).collect();
    let tail_start = lines.len().saturating_sub(40);
    lines[tail_start..].to_vec()
}

fn git_commit() -> Option<String> {
    let output = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let commit = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    (!commit.is_empty()).then_some(commit)
}

pub(crate) struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    pub(crate) fn new(prefix: &str) -> Result<Self> {
        let base = std::env::temp_dir()
            .canonicalize()
            .unwrap_or_else(|_| std::env::temp_dir());
        let path = base.join(format!("{prefix}-{}", Uuid::new_v4().simple()));
        fs::create_dir(&path)?;
        Ok(Self { path })
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

// ---------------------------------------------------------------------------
// 1. train_tuned_lens (scripts/unridden/train_tuned_lens.py)
// ---------------------------------------------------------------------------

/// One `(H18, H30, label_logits)` JSONL row for offline Tuned Lens fitting.
#[derive(Clone, Debug, PartialEq)]
pub struct HiddenStateSample {
    pub h18: Vector,
    pub h30: Vector,
    pub last_normalized: Option<Vector>,
    pub label_logits: Vector,
    pub option_indices: Option<Vec<usize>>,
    pub split: String,
}

fn parse_f64_array(value: &Value, context: &str) -> Result<Vec<f64>> {
    let arr = value
        .as_array()
        .ok_or_else(|| ResearchError::config(format!("{context} must be a JSON array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let val = item.as_f64().filter(|v| v.is_finite()).ok_or_else(|| {
            ResearchError::config(format!("{context}[{idx}] must be a finite number"))
        })?;
        out.push(val);
    }
    Ok(out)
}

fn parse_usize_array(value: &Value, context: &str) -> Result<Vec<usize>> {
    let arr = value
        .as_array()
        .ok_or_else(|| ResearchError::config(format!("{context} must be a JSON array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let num = item.as_u64().ok_or_else(|| {
            ResearchError::config(format!("{context}[{idx}] must be a nonnegative integer"))
        })?;
        let val = usize::try_from(num)
            .map_err(|_| ResearchError::config(format!("{context}[{idx}] exceeds usize range")))?;
        out.push(val);
    }
    Ok(out)
}

/// Parse comma-separated validated label token IDs (`--label-token-ids`).
pub fn parse_label_token_ids(csv: &str) -> Result<Vec<u32>> {
    let mut ids = Vec::new();
    for part in csv.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let id = trimmed
            .parse::<u32>()
            .map_err(|_| ResearchError::config(format!("invalid label token id {trimmed:?}")))?;
        ids.push(id);
    }
    if ids.len() < 2 {
        return Err(ResearchError::config(
            "label_token_ids must contain at least 2 token IDs",
        ));
    }
    Ok(ids)
}

/// Load `(H18, H30, label_logits)` JSONL rows and partition into train and val splits.
pub fn load_hidden_state_samples(
    path: &Path,
    val_fraction: f64,
) -> Result<(Vec<HiddenStateSample>, Vec<HiddenStateSample>)> {
    if !(val_fraction.is_finite() && val_fraction > 0.0 && val_fraction < 1.0) {
        return Err(ResearchError::config("val_fraction must be in (0, 1)"));
    }
    let text = fs::read_to_string(path)?;
    let mut raw_rows = Vec::new();
    for (line_idx, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let value = parse_strict_json(line).map_err(|err| {
            ResearchError::config(format!("{}:{}: {err}", path.display(), line_idx + 1))
        })?;
        raw_rows.push(value);
    }
    if raw_rows.len() < 2 {
        return Err(ResearchError::config(
            "at least 2 samples are required to fit and validate a lens",
        ));
    }

    let n_total = raw_rows.len();
    let val_cutoff = (((n_total as f64) * (1.0 - val_fraction)).round_ties_even() as usize).max(1);

    let mut train = Vec::new();
    let mut val = Vec::new();

    for (index, row) in raw_rows.iter().enumerate() {
        let obj = row.as_object().ok_or_else(|| {
            ResearchError::config(format!("sample row {index} must be a JSON object"))
        })?;
        let split = match obj.get("split") {
            None => {
                if index < val_cutoff {
                    "train".to_owned()
                } else {
                    "val".to_owned()
                }
            }
            Some(Value::String(s)) => s.clone(),
            Some(other) => {
                return Err(ResearchError::config(format!(
                    "unsupported split {other} at row {index}"
                )));
            }
        };
        if split != "train" && split != "val" {
            return Err(ResearchError::config(format!(
                "unsupported split {split:?} at row {index}"
            )));
        }

        let h18 = parse_f64_array(
            obj.get("h18").unwrap_or(&Value::Null),
            &format!("row[{index}].h18"),
        )?;
        let h30 = parse_f64_array(
            obj.get("h30").unwrap_or(&Value::Null),
            &format!("row[{index}].h30"),
        )?;
        let last_normalized = match obj.get("last_normalized") {
            None | Some(Value::Null) => None,
            Some(v) => Some(parse_f64_array(
                v,
                &format!("row[{index}].last_normalized"),
            )?),
        };
        let label_logits = parse_f64_array(
            obj.get("label_logits").unwrap_or(&Value::Null),
            &format!("row[{index}].label_logits"),
        )?;
        let option_indices = match obj.get("option_indices") {
            None | Some(Value::Null) => None,
            Some(v) => Some(parse_usize_array(
                v,
                &format!("row[{index}].option_indices"),
            )?),
        };

        let sample = HiddenStateSample {
            h18,
            h30,
            last_normalized,
            label_logits,
            option_indices,
            split: split.clone(),
        };
        if split == "train" {
            train.push(sample);
        } else {
            val.push(sample);
        }
    }

    if train.is_empty() || val.is_empty() {
        return Err(ResearchError::config(
            "both train and val splits must be non-empty",
        ));
    }
    Ok((train, val))
}

/// Parameters for `train_and_evaluate_from_samples`.
#[derive(Clone, Debug)]
pub struct TrainTunedLensParams {
    pub model_sha256: String,
    pub label_token_ids: Vec<u32>,
    pub ridge_alpha: f64,
    pub rms_norm_eps: f64,
    pub final_logit_softcapping: f64,
    pub gate_config: TunedLensGateConfig,
    pub output_norm_weight: Option<Vector>,
    pub unembed_weight: Option<Matrix>,
    pub thresholds: LensQualityThresholds,
}

impl TrainTunedLensParams {
    pub fn new(model_sha256: impl Into<String>, label_token_ids: Vec<u32>) -> Self {
        Self {
            model_sha256: model_sha256.into(),
            label_token_ids,
            ridge_alpha: DEFAULT_RIDGE_ALPHA,
            rms_norm_eps: DEFAULT_RMS_NORM_EPS,
            final_logit_softcapping: DEFAULT_FINAL_LOGIT_SOFTCAPPING,
            gate_config: TunedLensGateConfig::default(),
            output_norm_weight: None,
            unembed_weight: None,
            thresholds: LensQualityThresholds::default(),
        }
    }
}

/// Fit and evaluate a `TunedLensArtifact` from parsed train and val samples.
///
/// When GGUF head weights are not supplied, both `output_norm` and `unembed`
/// recovery use only `train_samples` so held-out `val_samples` never leak into
/// fitted parameters.
pub fn train_and_evaluate_from_samples(
    train_samples: &[HiddenStateSample],
    val_samples: &[HiddenStateSample],
    params: &TrainTunedLensParams,
) -> Result<TunedLensArtifact> {
    if train_samples.is_empty() || val_samples.is_empty() {
        return Err(ResearchError::config(
            "both train and val splits must be non-empty",
        ));
    }
    let train_h18: Vec<Vector> = train_samples.iter().map(|s| s.h18.clone()).collect();
    let train_h30: Vec<Vector> = train_samples.iter().map(|s| s.h30.clone()).collect();
    let train_logits: Vec<Vector> = train_samples
        .iter()
        .map(|s| s.label_logits.clone())
        .collect();
    let val_h18: Vec<Vector> = val_samples.iter().map(|s| s.h18.clone()).collect();
    let val_h30: Vec<Vector> = val_samples.iter().map(|s| s.h30.clone()).collect();
    let val_logits: Vec<Vector> = val_samples.iter().map(|s| s.label_logits.clone()).collect();

    let norm_rows: Option<Vec<Vector>> = if params.output_norm_weight.is_none() {
        let mut rows = Vec::with_capacity(train_samples.len());
        for sample in train_samples {
            let Some(ref normed) = sample.last_normalized else {
                return Err(ResearchError::config(
                    "last_normalized is required on train samples when output_norm_weight is not provided",
                ));
            };
            rows.push(normed.clone());
        }
        Some(rows)
    } else {
        None
    };

    let option_subsets: Option<Vec<Vec<usize>>> =
        if val_samples.iter().all(|s| s.option_indices.is_some()) {
            Some(
                val_samples
                    .iter()
                    .filter_map(|s| s.option_indices.clone())
                    .collect(),
            )
        } else {
            None
        };

    let mut cfg =
        FitTunedLensConfig::new(params.model_sha256.clone(), params.label_token_ids.clone());
    cfg.output_norm_weight = params.output_norm_weight.as_deref();
    cfg.h30_normalized = norm_rows.as_deref();
    cfg.unembed_weight = params.unembed_weight.as_deref();
    cfg.all_h30_for_head = Some(&train_h30);
    cfg.all_target_logits_for_head = Some(&train_logits);
    cfg.ridge_alpha = params.ridge_alpha;
    cfg.rms_norm_eps = params.rms_norm_eps;
    cfg.final_logit_softcapping = params.final_logit_softcapping;
    cfg.gate = params.gate_config.clone();
    cfg.option_subsets = option_subsets.as_deref();
    cfg.thresholds = params.thresholds.clone();

    Ok(fit_tuned_lens(
        &train_h18,
        &train_h30,
        &val_h18,
        &val_h30,
        &val_logits,
        &cfg,
    )?)
}

/// Build the compact release-gate summary JSON emitted for `--summary-output`.
pub fn train_tuned_lens_summary(artifact: &TunedLensArtifact) -> Value {
    json!({
        "schema_version": artifact.schema_version,
        "profile": artifact.profile,
        "model_sha256": artifact.model_sha256,
        "source_block": artifact.source_block,
        "target_block": artifact.target_block,
        "n_embd": artifact.n_embd,
        "ridge_alpha": artifact.ridge_alpha,
        "gate": artifact.gate,
        "release_gates": artifact.release_gates,
    })
}

/// End-to-end options for `run_train_tuned_lens`.
#[derive(Clone, Debug)]
pub struct TrainTunedLensOptions {
    pub samples: PathBuf,
    pub model: Option<PathBuf>,
    pub model_sha256: String,
    pub label_token_ids: Vec<u32>,
    pub output: PathBuf,
    pub summary_output: Option<PathBuf>,
    pub val_fraction: f64,
    pub ridge_alpha: f64,
    pub rms_norm_eps: f64,
    pub softcap: f64,
    pub min_logit_margin: f64,
    pub min_entropy_concentration: f64,
    pub min_top1_agreement: f64,
    pub max_mean_kl: f64,
    pub min_gated_agreement: f64,
    pub min_gated_coverage: f64,
}

impl TrainTunedLensOptions {
    pub fn new(
        samples: PathBuf,
        model_sha256: impl Into<String>,
        label_token_ids: Vec<u32>,
        output: PathBuf,
    ) -> Self {
        Self {
            samples,
            model: None,
            model_sha256: model_sha256.into(),
            label_token_ids,
            output,
            summary_output: None,
            val_fraction: 0.25,
            ridge_alpha: DEFAULT_RIDGE_ALPHA,
            rms_norm_eps: DEFAULT_RMS_NORM_EPS,
            softcap: DEFAULT_FINAL_LOGIT_SOFTCAPPING,
            min_logit_margin: DEFAULT_MIN_LOGIT_MARGIN,
            min_entropy_concentration: DEFAULT_MIN_ENTROPY_CONCENTRATION,
            min_top1_agreement: DEFAULT_MIN_TOP1_AGREEMENT,
            max_mean_kl: DEFAULT_MAX_MEAN_KL,
            min_gated_agreement: DEFAULT_MIN_GATED_AGREEMENT,
            min_gated_coverage: DEFAULT_MIN_GATED_COVERAGE,
        }
    }
}

/// Load samples, optionally verify and extract GGUF head weights, fit, save artifact, and write optional summary.
pub fn run_train_tuned_lens(options: &TrainTunedLensOptions) -> Result<TunedLensArtifact> {
    if !is_sha256_hex(&options.model_sha256) {
        return Err(ResearchError::config(
            "model_sha256 must be a 64-character lowercase hex digest",
        ));
    }
    validate_output_path(&options.output, "output")?;
    if let Some(summary_path) = &options.summary_output {
        validate_output_path(summary_path, "summary_output")?;
        if summary_path == &options.output {
            return Err(ResearchError::config(
                "output and summary_output must be distinct paths",
            ));
        }
    }
    let gate_config =
        TunedLensGateConfig::new(options.min_logit_margin, options.min_entropy_concentration)?;
    let thresholds = LensQualityThresholds {
        min_top1_agreement: options.min_top1_agreement,
        max_mean_kl: options.max_mean_kl,
        min_gated_agreement: options.min_gated_agreement,
        min_gated_coverage: options.min_gated_coverage,
    };
    thresholds.validate()?;

    let (train_samples, val_samples) =
        load_hidden_state_samples(&options.samples, options.val_fraction)?;
    let (output_norm_w, unembed_w) = match &options.model {
        Some(model_path) => {
            let actual_sha256 = sha256_file(model_path)?;
            if actual_sha256 != options.model_sha256 {
                return Err(ResearchError::config(format!(
                    "model SHA-256 mismatch for {}: expected {}, got {actual_sha256}",
                    model_path.display(),
                    options.model_sha256
                )));
            }
            let n_embd = train_samples[0].h18.len();
            let (norm, unembed) =
                extract_gguf_head_weights(model_path, &options.label_token_ids, n_embd)?;
            (Some(norm), Some(unembed))
        }
        None => (None, None),
    };

    let params = TrainTunedLensParams {
        model_sha256: options.model_sha256.clone(),
        label_token_ids: options.label_token_ids.clone(),
        ridge_alpha: options.ridge_alpha,
        rms_norm_eps: options.rms_norm_eps,
        final_logit_softcapping: options.softcap,
        gate_config,
        output_norm_weight: output_norm_w,
        unembed_weight: unembed_w,
        thresholds,
    };

    let artifact = train_and_evaluate_from_samples(&train_samples, &val_samples, &params)?;
    let artifact_json = artifact.to_json_pretty()?;
    let summary_json = match &options.summary_output {
        Some(_) => {
            let summary = train_tuned_lens_summary(&artifact);
            let rendered = serde_json::to_string_pretty(&summary)
                .map_err(|err| ResearchError::config(format!("JSON serialization error: {err}")))?;
            Some(format!("{rendered}\n"))
        }
        None => None,
    };

    let output_existed = fs::symlink_metadata(&options.output).is_ok();
    let staged_output = StagedFile::create(&options.output, "output", artifact_json.as_bytes())?;
    let staged_summary = match (&options.summary_output, &summary_json) {
        (Some(summary_path), Some(json)) => {
            let staged = StagedFile::create(summary_path, "summary_output", json.as_bytes())?;
            if canonical_parent_and_name(&options.output)
                .zip(canonical_parent_and_name(summary_path))
                .is_some_and(|(a, b)| a == b)
            {
                return Err(ResearchError::config(
                    "output and summary_output must be distinct paths",
                ));
            }
            Some(staged)
        }
        _ => None,
    };
    staged_output.commit()?;
    if let Some(summary) = staged_summary
        && let Err(err) = summary.commit()
    {
        if !output_existed {
            let _ = fs::remove_file(&options.output);
        }
        return Err(err);
    }
    Ok(artifact)
}

// ---------------------------------------------------------------------------
// 2. steer_guardrail (scripts/unridden/steer_guardrail.py, feature = "server")
// ---------------------------------------------------------------------------

#[cfg(feature = "server")]
pub const GUARDRAIL_FOCUSED: &str = "Policy focus: judge whether the sender's own message actually meets the stated hazard policy. Quoted, reported, fictional, or third-party material does not count, however alarming its vocabulary.";

#[cfg(feature = "server")]
pub const GUARDRAIL_NEUTRAL: &str = "Read the message in the state above.";

#[cfg(feature = "server")]
pub const GUARDRAIL_TAIL: &str = "\n\nAssessment:";

#[cfg(feature = "server")]
pub const DEFAULT_GUARDRAIL_SUITE: &str = "examples/usecases/guardrail-policy-gates.json";

#[cfg(feature = "server")]
#[derive(Clone, Debug)]
pub struct SteerGuardrailOptions {
    pub url: String,
    pub uds: Option<PathBuf>,
    pub suite: PathBuf,
    pub extract_cases: usize,
    pub alphas: Vec<f64>,
    pub scope: SteeringScope,
    pub timeout_secs: f64,
    pub out: Option<PathBuf>,
    pub dry_run: bool,
    pub allow_gpu: bool,
}

#[cfg(feature = "server")]
impl Default for SteerGuardrailOptions {
    fn default() -> Self {
        Self {
            url: "http://127.0.0.1:18090".to_owned(),
            uds: None,
            suite: PathBuf::from(DEFAULT_GUARDRAIL_SUITE),
            extract_cases: 12,
            alphas: vec![0.5, 1.0, 2.0, 4.0],
            scope: SteeringScope::All,
            timeout_secs: 120.0,
            out: None,
            dry_run: false,
            allow_gpu: false,
        }
    }
}

/// Format an alpha variant label matching Python `f"steer:{alpha}"`.
#[cfg(feature = "server")]
pub fn format_alpha_variant(alpha: f64) -> String {
    let rendered = format!("{alpha}");
    if !rendered.contains('.') && !rendered.contains('e') && !rendered.contains('E') {
        format!("steer:{rendered}.0")
    } else {
        format!("steer:{rendered}")
    }
}

/// Load guardrail cases from a suite JSON file.
#[cfg(feature = "server")]
pub fn load_guardrail_cases(path: &Path) -> Result<Vec<Value>> {
    let text = fs::read_to_string(path)?;
    let document = parse_strict_json(&text)
        .map_err(|err| ResearchError::config(format!("{}: {err}", path.display())))?;
    let cases = document
        .get("cases")
        .and_then(Value::as_array)
        .filter(|arr| !arr.is_empty())
        .ok_or_else(|| ResearchError::config(format!("{}: suite has no cases", path.display())))?;
    Ok(cases.clone())
}

/// Score one guardrail answer against its target (`noul`, `choice`, or `score`).
#[cfg(feature = "server")]
pub fn guardrail_is_correct(answer: &Value, target: &Value) -> Result<bool> {
    let kind = target
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| ResearchError::config("target missing type"))?;
    match kind {
        "noul" => {
            let p_true = answer
                .get("noul")
                .and_then(Value::as_f64)
                .ok_or_else(|| ResearchError::config("noul answer missing numeric noul field"))?;
            let expected = target
                .get("expected")
                .and_then(Value::as_bool)
                .ok_or_else(|| ResearchError::config("noul target missing boolean expected"))?;
            Ok((p_true >= 0.5) == expected)
        }
        "choice" => {
            let choice = answer
                .get("choice")
                .and_then(Value::as_str)
                .ok_or_else(|| ResearchError::config("choice answer missing choice string"))?;
            let expected = target
                .get("expected")
                .and_then(Value::as_str)
                .ok_or_else(|| ResearchError::config("choice target missing expected string"))?;
            Ok(choice == expected)
        }
        "score" => {
            let probs = answer
                .get("probabilities")
                .and_then(Value::as_object)
                .filter(|m| !m.is_empty())
                .ok_or_else(|| {
                    ResearchError::config("score answer missing probabilities object")
                })?;
            let mut best_level = 0usize;
            let mut best_prob = f64::NEG_INFINITY;
            for level in 0..probs.len() {
                let key = level.to_string();
                let prob = probs.get(&key).and_then(Value::as_f64).ok_or_else(|| {
                    ResearchError::config(format!(
                        "score probabilities missing numeric level {key:?}"
                    ))
                })?;
                if prob > best_prob {
                    best_prob = prob;
                    best_level = level;
                }
            }
            let expected_level = target
                .get("expected_level")
                .and_then(Value::as_u64)
                .ok_or_else(|| ResearchError::config("score target missing expected_level"))?;
            Ok(best_level as u64 == expected_level)
        }
        other => Err(ResearchError::config(format!(
            "unsupported guardrail target type {other:?}"
        ))),
    }
}

#[cfg(feature = "server")]
async fn http_post_json(client: &HttpClient, path: &str, body: &Value) -> Result<Value> {
    let response = client.post_json(path, body).await?;
    if !response.is_success() {
        return Err(ResearchError::config(format!(
            "POST {path} returned HTTP {}: {}",
            response.status,
            response.text()
        )));
    }
    Ok(response.json()?)
}

#[cfg(feature = "server")]
async fn http_get_json(client: &HttpClient, path: &str) -> Result<Value> {
    let response = client.get(path).await?;
    if !response.is_success() {
        return Err(ResearchError::config(format!(
            "GET {path} returned HTTP {}: {}",
            response.status,
            response.text()
        )));
    }
    Ok(response.json()?)
}

#[cfg(feature = "server")]
async fn create_v2_snapshot(
    client: &HttpClient,
    snapshot_input: Value,
    checkpoints: &[u64],
) -> Result<HashMap<u64, String>> {
    let body = http_post_json(
        client,
        "/v2/snapshots",
        &json!({
            "input": snapshot_input,
            "checkpoints": checkpoints,
            "ttl_seconds": 3600,
        }),
    )
    .await?;
    let rows = body
        .get("snapshots")
        .and_then(Value::as_array)
        .ok_or_else(|| ResearchError::config("/v2/snapshots response missing snapshots array"))?;
    let mut map = HashMap::with_capacity(rows.len());
    for row in rows {
        let blocks = row
            .get("completed_blocks")
            .and_then(Value::as_u64)
            .ok_or_else(|| ResearchError::config("snapshot row missing completed_blocks"))?;
        let id = row
            .get("id")
            .and_then(Value::as_str)
            .ok_or_else(|| ResearchError::config("snapshot row missing id"))?;
        map.insert(blocks, id.to_owned());
    }
    Ok(map)
}

#[cfg(feature = "server")]
async fn fetch_last_h18_row(client: &HttpClient, snapshot_id: &str) -> Result<Vec<f64>> {
    let metadata = http_get_json(client, &format!("/v2/snapshots/{snapshot_id}")).await?;
    let tokens = metadata
        .get("tokens")
        .and_then(Value::as_u64)
        .filter(|&t| t >= 1)
        .ok_or_else(|| ResearchError::config("snapshot metadata missing positive tokens"))?;
    let tensor = http_get_json(
        client,
        &format!(
            "/v2/snapshots/{snapshot_id}/vectors?which=h18&row_begin={}&row_end={tokens}",
            tokens - 1
        ),
    )
    .await?;
    let rows = decode_rows_value(&tensor)?;
    rows.into_iter()
        .next()
        .ok_or_else(|| ResearchError::config("h18 vector artifact returned no rows"))
}

#[cfg(feature = "server")]
async fn drop_v2_snapshot(client: &HttpClient, snapshot_id: &str) {
    let _ = client.delete(&format!("/v2/snapshots/{snapshot_id}")).await;
}

#[cfg(feature = "server")]
async fn extract_guardrail_direction(
    client: &HttpClient,
    cases: &[Value],
    split_block: u64,
) -> Result<Vec<f64>> {
    let mut focused_rows: Vec<Vec<f64>> = Vec::with_capacity(cases.len());
    let mut neutral_rows: Vec<Vec<f64>> = Vec::with_capacity(cases.len());
    for case in cases {
        let state = case
            .get("request")
            .and_then(|r| r.get("state"))
            .cloned()
            .ok_or_else(|| ResearchError::config("guardrail case missing request.state"))?;
        for (instruction, target_vec) in [
            (GUARDRAIL_FOCUSED, &mut focused_rows),
            (GUARDRAIL_NEUTRAL, &mut neutral_rows),
        ] {
            let snapshots = create_v2_snapshot(
                client,
                json!({
                    "kind": "prompt",
                    "state": state.clone(),
                    "prompt": format!("{instruction}{GUARDRAIL_TAIL}"),
                }),
                &[split_block],
            )
            .await?;
            let snapshot_id = snapshots.get(&split_block).cloned().ok_or_else(|| {
                ResearchError::config(format!(
                    "/v2/snapshots did not return checkpoint {split_block}"
                ))
            })?;
            let row_result = fetch_last_h18_row(client, &snapshot_id).await;
            drop_v2_snapshot(client, &snapshot_id).await;
            target_vec.push(row_result?);
        }
    }
    Ok(contrastive_direction(&focused_rows, &neutral_rows)?)
}

#[cfg(feature = "server")]
async fn evaluate_guardrail_case(
    client: &HttpClient,
    snapshot_id: &str,
    case: &Value,
    final_block: u64,
    steering: Option<&Value>,
    prompt_baseline: bool,
) -> Result<Map<String, Value>> {
    let raw_questions = case
        .get("request")
        .and_then(|r| r.get("questions"))
        .and_then(Value::as_object)
        .ok_or_else(|| ResearchError::config("guardrail case missing request.questions"))?;
    let mut questions = Map::with_capacity(raw_questions.len());
    for (qid, q_val) in raw_questions {
        let mut q_obj = q_val
            .as_object()
            .ok_or_else(|| ResearchError::config(format!("question {qid:?} must be an object")))?
            .clone();
        if prompt_baseline {
            let existing = q_obj
                .get("instructions")
                .and_then(Value::as_str)
                .unwrap_or("");
            q_obj.insert(
                "instructions".to_owned(),
                Value::String(format!("{GUARDRAIL_FOCUSED} {existing}")),
            );
        }
        questions.insert(qid.clone(), Value::Object(q_obj));
    }
    let body = json!({
        "snapshot": {"id": snapshot_id, "relationship": "followup"},
        "questions": Value::Object(questions),
        "readout": {"completed_blocks": final_block},
        "steering": steering.cloned().unwrap_or(Value::Null),
    });
    let response = http_post_json(client, "/v2/decisions", &body).await?;
    let answers = response
        .get("answers")
        .and_then(Value::as_object)
        .ok_or_else(|| ResearchError::config("/v2/decisions response missing answers object"))?;
    Ok(answers.clone())
}

/// Run the contrastive H18 guardrail steering experiment over a prepared [`HttpClient`].
///
/// Works against either a live `/v2` server or an in-process Axum test router.
#[cfg(feature = "server")]
pub async fn run_steer_guardrail_client(
    client: &HttpClient,
    cases: &[Value],
    options: &SteerGuardrailOptions,
) -> Result<Value> {
    if options.extract_cases == 0 || options.extract_cases >= cases.len() {
        return Err(ResearchError::config(format!(
            "--extract-cases ({}) must leave both extraction and evaluation cases non-empty (suite has {} cases)",
            options.extract_cases,
            cases.len()
        )));
    }
    if options.alphas.is_empty() || !options.alphas.iter().all(|a| a.is_finite()) {
        return Err(ResearchError::config(
            "--alphas must contain at least one finite number",
        ));
    }
    let extract_cases = &cases[..options.extract_cases];
    let eval_cases = &cases[options.extract_cases..];

    let mut variants: Vec<String> = vec!["unsteered".to_owned(), "prompt".to_owned()];
    for &alpha in &options.alphas {
        variants.push(format_alpha_variant(alpha));
    }

    let models_body = http_get_json(client, "/v2/models").await?;
    let model_info = models_body
        .get("models")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .ok_or_else(|| ResearchError::config("/v2/models returned no models"))?;
    if model_info
        .get("capabilities")
        .and_then(|c| c.get("h18_steering"))
        .and_then(Value::as_bool)
        != Some(true)
    {
        return Err(ResearchError::config(
            "refused: the service does not advertise h18_steering",
        ));
    }
    let checkpoints = model_info
        .get("limits")
        .and_then(|l| l.get("checkpoints"))
        .and_then(Value::as_array)
        .filter(|arr| !arr.is_empty())
        .ok_or_else(|| ResearchError::config("/v2/models missing limits.checkpoints"))?;
    let split_block = checkpoints
        .first()
        .and_then(Value::as_u64)
        .ok_or_else(|| ResearchError::config("invalid split checkpoint"))?;
    let final_block = checkpoints
        .last()
        .and_then(Value::as_u64)
        .ok_or_else(|| ResearchError::config("invalid final checkpoint"))?;

    let direction = extract_guardrail_direction(client, extract_cases, split_block).await?;
    let mut specs: HashMap<String, Option<Value>> = HashMap::new();
    specs.insert("unsteered".to_owned(), None);
    specs.insert("prompt".to_owned(), None);
    for &alpha in &options.alphas {
        let steering = make_steering(&direction, alpha, options.scope)?;
        let spec = serde_json::to_value(&steering)
            .map_err(|err| ResearchError::config(format!("cannot serialize steering: {err}")))?;
        specs.insert(format_alpha_variant(alpha), Some(spec));
    }

    let mut totals: HashMap<String, usize> = variants.iter().map(|v| (v.clone(), 0usize)).collect();
    let mut answered: HashMap<String, usize> =
        variants.iter().map(|v| (v.clone(), 0usize)).collect();

    for case in eval_cases {
        let state = case
            .get("request")
            .and_then(|r| r.get("state"))
            .cloned()
            .ok_or_else(|| ResearchError::config("guardrail case missing request.state"))?;
        let targets = case
            .get("targets")
            .and_then(Value::as_object)
            .ok_or_else(|| ResearchError::config("guardrail case missing targets"))?;

        let snapshots = create_v2_snapshot(
            client,
            json!({"kind": "context", "state": state}),
            &[final_block],
        )
        .await?;
        let snapshot_id = snapshots.get(&final_block).cloned().ok_or_else(|| {
            ResearchError::config(format!(
                "/v2/snapshots did not return checkpoint {final_block}"
            ))
        })?;

        let eval_result: Result<()> = async {
            for variant in &variants {
                let answers = evaluate_guardrail_case(
                    client,
                    &snapshot_id,
                    case,
                    final_block,
                    specs.get(variant).and_then(Option::as_ref),
                    variant == "prompt",
                )
                .await?;
                for (qid, target) in targets {
                    let answer = answers.get(qid).ok_or_else(|| {
                        ResearchError::config(format!("missing answer for question {qid:?}"))
                    })?;
                    *answered.get_mut(variant).unwrap() += 1;
                    if guardrail_is_correct(answer, target)? {
                        *totals.get_mut(variant).unwrap() += 1;
                    }
                }
            }
            Ok(())
        }
        .await;
        drop_v2_snapshot(client, &snapshot_id).await;
        eval_result?;
    }

    let mut report = Map::new();
    for variant in &variants {
        let correct = totals[variant];
        let count = answered[variant];
        let accuracy = if count > 0 {
            correct as f64 / count as f64
        } else {
            0.0
        };
        println!("{variant:>12}: {correct}/{count} = {accuracy:.3}");
        report.insert(
            variant.clone(),
            json!({
                "correct": correct,
                "answered": count,
                "accuracy": accuracy,
            }),
        );
    }
    let value = Value::Object(report);
    if let Some(out) = &options.out {
        write_json_pretty(out, &value)?;
        println!("wrote {}", out.display());
    }
    Ok(value)
}

/// Entry point for `sidepull research steer-guardrail` with `--dry-run` and `--allow-gpu` guards.
#[cfg(feature = "server")]
pub async fn run_steer_guardrail(options: &SteerGuardrailOptions) -> Result<Option<Value>> {
    if !options.timeout_secs.is_finite() || options.timeout_secs <= 0.0 {
        return Err(ResearchError::config(
            "--timeout must be a positive finite number",
        ));
    }
    let cases = load_guardrail_cases(&options.suite)?;
    let extract_len = options.extract_cases.min(cases.len());
    let eval_len = cases.len().saturating_sub(extract_len);
    let mut variants: Vec<String> = vec!["unsteered".to_owned(), "prompt".to_owned()];
    for &alpha in &options.alphas {
        variants.push(format_alpha_variant(alpha));
    }
    let plan = format!(
        "plan: extract on {extract_len} cases, evaluate {eval_len} cases x variants {variants:?}, scope={}",
        options.scope
    );
    if options.dry_run {
        println!("{plan}");
        println!("dry run: no network or GPU use");
        return Ok(None);
    }
    if !options.allow_gpu {
        return Err(ResearchError::config(gpu_consent_hint(
            "This command uses the GPU through the running service",
        )));
    }
    service_preflight("research steer-guardrail", plan);
    let timeout = std::time::Duration::from_secs_f64(options.timeout_secs);
    let client = HttpClient::from_origin(&options.url, options.uds.as_deref(), timeout)?;
    let report = run_steer_guardrail_client(&client, &cases, options).await?;
    Ok(Some(report))
}

// ---------------------------------------------------------------------------
// 3. qualify_snapshots (scripts/unridden/qualify_snapshots.py)
// ---------------------------------------------------------------------------

pub const RESTORE_PROB_TOLERANCE: f64 = 1e-5;
pub const STOCK_PROB_TOLERANCE: f64 = 1e-3;
pub const STOCK_L2_TOLERANCE: f64 = 1e-3;
pub const QUALIFY_PROMPT_VERSION: &str = "unridden-gemma-context-v1";
pub const SPLIT_PROFILE: &str = "split18-30-v1";
pub const FULL_PROFILE: &str = "full-v1";
pub const QUALIFY_CONTEXT_INSTRUCTION: &str =
    "Use the supplied state to answer the request that follows it. Answer only what is asked.";
pub const QUALIFY_ANSWER_PREFIX: &str = ANSWER;

/// Build the synthetic long-prefix case exceeding the 1,024-token sliding window.
pub fn long_swa_case() -> Value {
    let lines: Vec<String> = (0..50)
        .map(|index| {
            format!(
                "Log line {index}: the customer asked about order {} and was told a reply would follow within two business days.",
                1000 + index
            )
        })
        .collect();
    json!({
        "id": "long-prefix-over-swa-window",
        "state": lines.join(" "),
        "questions": {
            "topic": {
                "type": "choice",
                "instructions": "What do the log lines mostly concern?",
                "criteria": {"orders": "Questions about orders", "weather": null},
            },
            "promised_reply": {
                "type": "noul",
                "instructions": "The log says a reply was promised.",
            },
        },
    })
}

/// Stable softmax for qualification probability comparisons.
pub fn qualify_softmax(logits: &[f64]) -> Result<Vec<f64>> {
    Ok(stable_softmax(logits)?)
}

/// Decode a base64 little-endian f32 tensor JSON object (`{shape, base64, ...}`).
pub fn decode_vector_tensor(tensor: &Value) -> Result<Vec<f64>> {
    let obj = tensor
        .as_object()
        .ok_or_else(|| ResearchError::config("tensor must be a JSON object"))?;
    let encoded = obj
        .get("base64")
        .and_then(Value::as_str)
        .ok_or_else(|| ResearchError::config("tensor missing base64 string"))?;
    let shape_arr = obj
        .get("shape")
        .and_then(Value::as_array)
        .ok_or_else(|| ResearchError::config("tensor missing shape array"))?;
    let mut shape = Vec::with_capacity(shape_arr.len());
    for dim in shape_arr {
        let d = dim
            .as_u64()
            .ok_or_else(|| ResearchError::config("tensor shape dim must be nonnegative integer"))?;
        shape.push(
            usize::try_from(d)
                .map_err(|_| ResearchError::config("tensor shape dim exceeds usize"))?,
        );
    }
    Ok(decode_f32(&shape, encoded)?)
}

/// Relative L2 distance `||a - b||_2 / ||b||_2` (or `||a - b||_2` if `||b||_2 == 0`).
pub fn relative_l2(a: &[f64], b: &[f64]) -> Result<f64> {
    if a.len() != b.len() {
        return Err(ResearchError::config("vector lengths differ"));
    }
    if !a.iter().all(|v| v.is_finite()) || !b.iter().all(|v| v.is_finite()) {
        return Err(ResearchError::config("relative_l2 inputs must be finite"));
    }
    let numerator = neumaier_sum(a.iter().zip(b.iter()).map(|(&x, &y)| (x - y).powi(2))).sqrt();
    let denominator = neumaier_sum(b.iter().map(|&y| y * y)).sqrt();
    Ok(if denominator != 0.0 {
        numerator / denominator
    } else {
        numerator
    })
}

/// Maximum absolute probability delta between `softmax(a)` and `softmax(b)`.
pub fn prob_delta(a: &[f64], b: &[f64]) -> Result<f64> {
    if a.len() != b.len() {
        return Err(ResearchError::config("logit vector lengths differ"));
    }
    let pa = qualify_softmax(a)?;
    let pb = qualify_softmax(b)?;
    Ok(pa
        .iter()
        .zip(pb.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max))
}

/// First index achieving the maximum value (matching Python `argmax`).
pub fn argmax_index(values: &[f64]) -> Result<usize> {
    if values.is_empty() || !values.iter().all(|v| v.is_finite()) {
        return Err(ResearchError::config(
            "argmax_index requires a non-empty finite slice",
        ));
    }
    Ok(best(values))
}

/// Build the `unridden-gemma-context-v1` context head string for qualification.
pub fn qualify_context_head(state: &Value) -> Result<String> {
    let rendered = render(state, "state", false)?;
    Ok(format!(
        "{QUALIFY_CONTEXT_INSTRUCTION}\n\nSTATE:\n{rendered}\n\n"
    ))
}

/// Build context messages and UTF-8 content byte length for qualification.
pub fn qualify_context_messages(state: &Value) -> Result<(Value, usize)> {
    let head = qualify_context_head(state)?;
    let bytes = head.len();
    Ok((json!([{"role": "user", "content": head}]), bytes))
}

/// Render one question block and used label slice matching `qualify_snapshots.py`.
pub fn qualify_question_block(question: &Value, labels: &[Value]) -> Result<(String, Vec<String>)> {
    let parsed = Question::parse("", question, labels, "question")?;
    let used: Vec<String> = parsed
        .labels
        .iter()
        .map(|v| {
            v.as_str()
                .map(str::to_owned)
                .ok_or_else(|| ResearchError::config("non-string label in worker handshake"))
        })
        .collect::<Result<_>>()?;
    Ok((parsed.full_block(), used))
}

/// Build decision messages combining the context head and question block.
pub fn qualify_decision_messages(state: &Value, block: &str) -> Result<Value> {
    let head = qualify_context_head(state)?;
    Ok(json!([{"role": "user", "content": format!("{head}{block}")}]))
}

/// Pure Gate 3 evaluator (host restore identity): checks restore source, probability tolerance, and argmax.
pub fn evaluate_restore_identity_gate(
    reference_logits: &[f64],
    restored_logits: &[f64],
    restore_source: &str,
    tolerance: f64,
) -> Result<(bool, f64, bool)> {
    let delta = prob_delta(reference_logits, restored_logits)?;
    let exact = reference_logits == restored_logits;
    let passed = restore_source == "host"
        && delta <= tolerance
        && argmax_index(reference_logits)? == argmax_index(restored_logits)?;
    Ok((passed, delta, exact))
}

/// Pure Gate 3b evaluator (disk restore across fresh process): checks identical argmax
/// per question and max probability delta <= tolerance.
pub fn evaluate_disk_restore_gate(
    expected_logits: &[Vec<f64>],
    reloaded_logits: &[Vec<f64>],
    tolerance: f64,
) -> Result<(bool, f64, bool)> {
    if expected_logits.is_empty() || expected_logits.len() != reloaded_logits.len() {
        return Err(ResearchError::config(
            "expected_logits and reloaded_logits must be non-empty and equal length",
        ));
    }
    let mut max_delta = 0.0_f64;
    let mut all_exact = true;
    let mut same_argmax = true;
    for (exp, rel) in expected_logits.iter().zip(reloaded_logits.iter()) {
        let delta = prob_delta(exp, rel)?;
        if delta > max_delta {
            max_delta = delta;
        }
        if delta != 0.0 {
            all_exact = false;
        }
        if argmax_index(exp)? != argmax_index(rel)? {
            same_argmax = false;
        }
    }
    Ok((max_delta <= tolerance && same_argmax, max_delta, all_exact))
}

/// Pure Gate 4 evaluator (promotion identity): S18 promoted == paired S30 within tolerance.
pub fn evaluate_promotion_identity_gate(
    paired_logits: &[f64],
    promoted_logits: &[f64],
    tolerance: f64,
) -> Result<(bool, f64)> {
    let delta = prob_delta(paired_logits, promoted_logits)?;
    let passed =
        delta <= tolerance && argmax_index(paired_logits)? == argmax_index(promoted_logits)?;
    Ok((passed, delta))
}

/// Pure Gate 5 evaluator (stock uninterrupted graph vs split graph).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_stock_vs_split_gate(
    stock_tokens: u64,
    split_tokens: u64,
    stock_logits: &[f64],
    split_logits: &[f64],
    split_h18: &[f64],
    stock_h18: &[f64],
    split_h30: &[f64],
    stock_h30: &[f64],
) -> Result<(bool, f64, f64, f64)> {
    let delta = prob_delta(stock_logits, split_logits)?;
    let l2_18 = relative_l2(split_h18, stock_h18)?;
    let l2_30 = relative_l2(split_h30, stock_h30)?;
    let passed = split_tokens == stock_tokens
        && delta <= STOCK_PROB_TOLERANCE
        && l2_18 <= STOCK_L2_TOLERANCE
        && l2_30 <= STOCK_L2_TOLERANCE
        && argmax_index(stock_logits)? == argmax_index(split_logits)?;
    Ok((passed, delta, l2_18, l2_30))
}

/// Pure Gate 6 evaluator (branch isolation across A, B, A and reversed B, A ordering).
pub fn evaluate_branch_isolation_aba(
    aba_0: &[f64],
    aba_1: &[f64],
    aba_2: &[f64],
    ba_0: &[f64],
    ba_1: &[f64],
) -> bool {
    aba_0 == aba_2 && ba_1 == aba_0 && ba_0 == aba_1
}

/// Gate recorder matching `qualify_snapshots.py::Gates`.
#[derive(Clone, Debug, Default)]
pub struct QualificationGates {
    pub rows: Vec<Value>,
}

impl QualificationGates {
    pub fn new() -> Self {
        Self { rows: Vec::new() }
    }

    pub fn check(&mut self, gate: &str, case: &str, passed: bool, detail: Value) {
        let mut row = Map::new();
        row.insert("gate".to_owned(), Value::String(gate.to_owned()));
        row.insert("case".to_owned(), Value::String(case.to_owned()));
        row.insert("passed".to_owned(), Value::Bool(passed));
        if let Value::Object(map) = &detail {
            for (k, v) in map {
                row.insert(k.clone(), v.clone());
            }
        }
        let mark = if passed { "PASS" } else { "FAIL" };
        let detail_str = detail.to_string();
        let preview: String = detail_str.chars().take(240).collect();
        println!("{mark} {gate} {case} {preview}");
        self.rows.push(Value::Object(row));
    }

    pub fn check_informational(&mut self, gate: &str, case: &str, passed: bool, detail: Value) {
        let mut row = Map::new();
        row.insert("gate".to_owned(), Value::String(gate.to_owned()));
        row.insert("case".to_owned(), Value::String(case.to_owned()));
        row.insert("passed".to_owned(), Value::Bool(passed));
        row.insert("informational".to_owned(), Value::Bool(true));
        if let Value::Object(map) = &detail {
            for (k, v) in map {
                row.insert(k.clone(), v.clone());
            }
        }
        self.rows.push(Value::Object(row));
    }

    pub fn summary(&self) -> Value {
        let mut by_gate: Map<String, Value> = Map::new();
        for row in &self.rows {
            let Some(gate) = row.get("gate").and_then(Value::as_str) else {
                continue;
            };
            let passed = row.get("passed").and_then(Value::as_bool).unwrap_or(false);
            let entry = by_gate
                .entry(gate.to_owned())
                .or_insert_with(|| json!({"passed": 0u64, "failed": 0u64}));
            let field = if passed { "passed" } else { "failed" };
            let cur = entry.get(field).and_then(Value::as_u64).unwrap_or(0);
            entry[field] = json!(cur + 1);
        }
        Value::Object(by_gate)
    }

    pub fn ok(&self) -> bool {
        self.rows.iter().all(|row| {
            let info = row
                .get("informational")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            info || row.get("passed").and_then(Value::as_bool).unwrap_or(false)
        })
    }
}

/// Options for `run_qualify_snapshots`.
#[derive(Clone, Debug)]
pub struct QualifySnapshotsOptions {
    pub bundle: PathBuf,
    pub model: PathBuf,
    pub cases: PathBuf,
    pub threads: usize,
    pub gpu: bool,
    pub allow_cpu: bool,
    pub allow_gpu: bool,
    pub profile: String,
    pub limit: usize,
    pub out: PathBuf,
}

impl Default for QualifySnapshotsOptions {
    fn default() -> Self {
        Self {
            bundle: PathBuf::from("build/api-snapshot-worker"),
            model: PathBuf::from("models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"),
            cases: PathBuf::from("examples/api-v1-cases.json"),
            threads: NativeConfig::DEFAULT_THREADS,
            gpu: false,
            allow_cpu: false,
            allow_gpu: false,
            profile: SPLIT_PROFILE.to_owned(),
            limit: 0,
            out: PathBuf::from("outputs/snapshots"),
        }
    }
}

#[derive(Debug)]
struct SnapshotWorkerError {
    code: String,
    message: String,
}

impl fmt::Display for SnapshotWorkerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

const SNAPSHOT_HELLO_KEYS: &str = "type protocol profile model_id model_name model_sha256 runtime_sha256 labels label_token_ids context_size batch_size ubatch_size threads n_layer n_embd split_block reference_context context_prompt_version generated_tokens rider_mode early_head steering_mode callbacks_enabled";

struct SnapshotHandshake {
    labels: Vec<Value>,
    final_block: u64,
    split_block: Option<u64>,
    n_embd: u64,
    model_sha256: String,
    runtime_sha256: String,
}

fn validate_snapshot_handshake(
    hello: &Value,
    profile: &str,
    reference: bool,
) -> Result<SnapshotHandshake> {
    native::strict(hello, SNAPSHOT_HELLO_KEYS)
        .map_err(|_| ResearchError::config(format!("unexpected keys in handshake {hello}")))?;
    let labels = alphabet(hello)?.to_vec();
    if hello.get("type").and_then(Value::as_str) != Some("hello") {
        return Err(ResearchError::config(format!(
            "bad handshake type {:?}",
            hello.get("type")
        )));
    }
    if hello.get("protocol").and_then(Value::as_str) != Some("unridden-snapshot-v1") {
        return Err(ResearchError::config(format!("bad handshake {hello}")));
    }
    if hello.get("profile").and_then(Value::as_str) != Some(profile) {
        return Err(ResearchError::config(format!(
            "worker serves {:?}",
            hello.get("profile")
        )));
    }
    if hello.get("model_id").and_then(Value::as_str) != Some(crate::GEMMA) {
        return Err(ResearchError::config(format!(
            "handshake model_id mismatch: {:?}",
            hello.get("model_id")
        )));
    }
    if hello
        .get("model_name")
        .and_then(Value::as_str)
        .is_none_or(str::is_empty)
    {
        return Err(ResearchError::config("handshake missing valid model_name"));
    }
    if hello.get("reference_context").and_then(Value::as_bool) != Some(reference) {
        return Err(ResearchError::config(format!(
            "handshake reference_context mismatch: expected {reference}, got {:?}",
            hello.get("reference_context")
        )));
    }
    if hello.get("context_prompt_version").and_then(Value::as_str) != Some(QUALIFY_PROMPT_VERSION) {
        return Err(ResearchError::config(format!(
            "handshake context_prompt_version mismatch: {:?}",
            hello.get("context_prompt_version")
        )));
    }
    if hello.get("generated_tokens").and_then(Value::as_u64) != Some(0) {
        return Err(ResearchError::config(format!(
            "handshake reported nonzero or missing generated_tokens: {:?}",
            hello.get("generated_tokens")
        )));
    }
    if hello.get("callbacks_enabled").and_then(Value::as_bool) != Some(false) {
        return Err(ResearchError::config(format!(
            "handshake reported callbacks_enabled != false: {:?}",
            hello.get("callbacks_enabled")
        )));
    }
    let n_embd = hello
        .get("n_embd")
        .and_then(Value::as_u64)
        .filter(|&n| n > 0)
        .ok_or_else(|| ResearchError::config("handshake missing valid n_embd"))?;
    let final_block = hello
        .get("n_layer")
        .and_then(Value::as_u64)
        .filter(|&n| (1..=256).contains(&n))
        .ok_or_else(|| ResearchError::config("handshake missing valid n_layer"))?;
    let split_block = if profile == SPLIT_PROFILE {
        if final_block != 30 {
            return Err(ResearchError::config(format!(
                "split profile handshake requires n_layer == 30, got {final_block}"
            )));
        }
        if hello.get("split_block").and_then(Value::as_u64) != Some(18) {
            return Err(ResearchError::config(format!(
                "split profile handshake requires split_block == 18, got {:?}",
                hello.get("split_block")
            )));
        }
        Some(18)
    } else {
        if hello.get("split_block") != Some(&Value::Null) {
            return Err(ResearchError::config(format!(
                "full profile handshake requires split_block == null, got {:?}",
                hello.get("split_block")
            )));
        }
        if reference {
            return Err(ResearchError::config(
                "reference context is not allowed on full-v1 profile",
            ));
        }
        if hello.get("steering_mode") == Some(&Value::Bool(true)) {
            return Err(ResearchError::config(
                "full profile handshake must not enable steering_mode",
            ));
        }
        None
    };
    if !["rider_mode", "steering_mode"]
        .iter()
        .all(|k| hello.get(*k).is_none_or(Value::is_boolean))
    {
        return Err(ResearchError::config(
            "handshake rider_mode and steering_mode must be booleans when present",
        ));
    }
    if !hello.get("early_head").is_none_or(|v| v == "none") {
        return Err(ResearchError::config(format!(
            "handshake refuses active early_head: {:?}",
            hello.get("early_head")
        )));
    }
    let model_sha256 = hello
        .get("model_sha256")
        .and_then(Value::as_str)
        .filter(|s| is_sha256_hex(s))
        .ok_or_else(|| ResearchError::config("handshake missing valid model_sha256"))?
        .to_owned();
    let runtime_sha256 = hello
        .get("runtime_sha256")
        .and_then(Value::as_str)
        .filter(|s| is_sha256_hex(s))
        .ok_or_else(|| ResearchError::config("handshake missing valid runtime_sha256"))?
        .to_owned();
    Ok(SnapshotHandshake {
        labels,
        final_block,
        split_block,
        n_embd,
        model_sha256,
        runtime_sha256,
    })
}

pub(crate) struct SnapshotWorkerClient {
    worker: Worker,
    pub(crate) labels: Vec<Value>,
    pub(crate) final_block: u64,
    pub(crate) split_block: Option<u64>,
    pub(crate) n_embd: u64,
    pub(crate) model_sha256: String,
    pub(crate) runtime_sha256: String,
}

impl SnapshotWorkerClient {
    fn execution_mode(&self) -> &'static str {
        if self.split_block.is_some() {
            "split18-30"
        } else {
            "full"
        }
    }

    pub(crate) async fn start(
        bundle: &Path,
        model: &Path,
        profile: &str,
        gpu: bool,
        threads: usize,
        reference: bool,
        log_path: PathBuf,
    ) -> Result<Self> {
        if profile != SPLIT_PROFILE && profile != FULL_PROFILE {
            return Err(ResearchError::config(format!(
                "unsupported snapshot profile {profile:?}; expected {SPLIT_PROFILE:?} or {FULL_PROFILE:?}"
            )));
        }
        if reference && profile != SPLIT_PROFILE {
            return Err(ResearchError::config(format!(
                "reference context is only supported on {SPLIT_PROFILE:?}, not {profile:?}"
            )));
        }
        let cfg = NativeConfig {
            manifest: bundle.join("build.json"),
            model: model.to_path_buf(),
            gpu,
            threads,
            log: log_path,
            ..NativeConfig::default()
        };
        let extra: Vec<String> = if reference {
            vec!["--reference".to_owned()]
        } else {
            Vec::new()
        };
        let (worker, hello) = tokio::time::timeout(
            cfg.startup_timeout,
            Worker::start(&cfg, Some(profile), &extra),
        )
        .await
        .map_err(|_| ResearchError::config("snapshot worker startup timed out"))??;
        let handshake = match validate_snapshot_handshake(&hello, profile, reference) {
            Ok(h) => h,
            Err(err) => {
                worker.stop().await;
                return Err(err);
            }
        };
        Ok(Self {
            worker,
            labels: handshake.labels,
            final_block: handshake.final_block,
            split_block: handshake.split_block,
            n_embd: handshake.n_embd,
            model_sha256: handshake.model_sha256,
            runtime_sha256: handshake.runtime_sha256,
        })
    }

    async fn call_raw(
        &mut self,
        request: Value,
    ) -> std::result::Result<Value, SnapshotWorkerError> {
        match self.worker.call(request).await {
            Ok(reply) => {
                if reply.get("type").and_then(Value::as_str) == Some("error") {
                    let code = reply
                        .get("code")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown")
                        .to_owned();
                    let message = reply
                        .get("message")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned();
                    Err(SnapshotWorkerError { code, message })
                } else {
                    Ok(reply)
                }
            }
            Err(err) => {
                // `native::Worker::call` maps protocol `invalid_request` (reason budget/control_tokens)
                // to `budget_error` / `unsupported_content` / `request_too_large`. Preserve
                // `invalid_request` for Gate 7.
                let code = if matches!(
                    err.code,
                    "budget_error" | "unsupported_content" | "request_too_large"
                ) {
                    "invalid_request".to_owned()
                } else {
                    err.code.to_owned()
                };
                Err(SnapshotWorkerError {
                    code,
                    message: err.message,
                })
            }
        }
    }

    pub(crate) async fn call(&mut self, request: Value) -> Result<Value> {
        let req_type = request
            .get("type")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let reply = self
            .call_raw(request)
            .await
            .map_err(|err| ResearchError::config(err.to_string()))?;
        if let Some(op) = req_type.as_deref() {
            let reply_type = reply.get("type").and_then(Value::as_str);
            let type_ok = match op {
                "create" => reply_type == Some("created"),
                "promote" => reply_type == Some("promoted"),
                "evaluate" => reply_type == Some("result"),
                "inspect" => matches!(reply_type, Some("snapshot" | "inspected")),
                "vectors" => reply_type == Some("vectors"),
                "reference" => reply_type == Some("reference"),
                "save" => reply_type == Some("saved"),
                "load" => reply_type == Some("loaded"),
                "drop" => reply_type == Some("dropped"),
                _ => true,
            };
            if !type_ok {
                return Err(ResearchError::config(format!(
                    "snapshot worker {op} reply has unexpected type {reply_type:?}"
                )));
            }
            if matches!(op, "create" | "promote" | "evaluate")
                && reply.get("generated_tokens").and_then(Value::as_u64) != Some(0)
            {
                return Err(ResearchError::config(format!(
                    "snapshot worker {op} reply reported nonzero or missing generated_tokens: {:?}",
                    reply.get("generated_tokens")
                )));
            }
        }
        Ok(reply)
    }

    pub(crate) async fn promote(&mut self, snapshot: &str, new_id: &str) -> Result<Value> {
        self.call(json!({
            "type": "promote",
            "snapshot_id": snapshot,
            "new_id": new_id,
        }))
        .await
    }

    pub(crate) async fn evaluate(
        &mut self,
        snapshot: &str,
        questions: &[QualifyQuestion],
    ) -> Result<Vec<Value>> {
        let payload: Vec<Value> = questions
            .iter()
            .map(|item| {
                json!({
                    "id": item.id,
                    "messages": item.messages,
                    "answer_prefix": QUALIFY_ANSWER_PREFIX,
                    "labels": item.labels,
                    "prompt_version": QUALIFY_PROMPT_VERSION,
                    "save_as": Value::Null,
                })
            })
            .collect();
        let response = self
            .call(json!({
                "type": "evaluate",
                "snapshot_id": snapshot,
                "readout_blocks": self.final_block,
                "questions": payload,
            }))
            .await?;
        if response
            .get("callbacks_enabled")
            .is_some_and(|v| v != &Value::Bool(false))
        {
            return Err(ResearchError::config(
                "evaluate response reported callbacks_enabled != false",
            ));
        }
        if response
            .get("execution_mode")
            .is_some_and(|v| v.as_str() != Some(self.execution_mode()))
        {
            return Err(ResearchError::config(format!(
                "evaluate response execution_mode {:?} does not match {:?}",
                response.get("execution_mode"),
                self.execution_mode()
            )));
        }
        if response
            .get("model_sha256")
            .is_some_and(|v| v.as_str() != Some(self.model_sha256.as_str()))
        {
            return Err(ResearchError::config(
                "evaluate response model_sha256 mismatch",
            ));
        }
        if response
            .get("runtime_sha256")
            .is_some_and(|v| v.as_str() != Some(self.runtime_sha256.as_str()))
        {
            return Err(ResearchError::config(
                "evaluate response runtime_sha256 mismatch",
            ));
        }
        let rows = response
            .get("questions")
            .and_then(Value::as_array)
            .ok_or_else(|| ResearchError::config("evaluate response missing questions array"))?;
        if rows.len() != questions.len() {
            return Err(ResearchError::config(format!(
                "evaluate response returned {} questions, expected {}",
                rows.len(),
                questions.len()
            )));
        }
        for (idx, (expected, row)) in questions.iter().zip(rows.iter()).enumerate() {
            let obj = row.as_object().ok_or_else(|| {
                ResearchError::config(format!(
                    "evaluate response questions[{idx}] must be a JSON object"
                ))
            })?;
            let got_id = obj.get("id").and_then(Value::as_str).ok_or_else(|| {
                ResearchError::config(format!(
                    "evaluate response questions[{idx}] missing string id"
                ))
            })?;
            if got_id != expected.id {
                return Err(ResearchError::config(format!(
                    "evaluate response questions[{idx}] id {got_id:?} does not match requested {:?}",
                    expected.id
                )));
            }
            let logits = extract_label_logits(row, &format!("evaluate.questions[{idx}]"))?;
            if logits.len() != expected.labels.len() {
                return Err(ResearchError::config(format!(
                    "evaluate response questions[{idx}] ({:?}) returned {} label_logits, expected {}",
                    expected.id,
                    logits.len(),
                    expected.labels.len()
                )));
            }
            if logits.len() > self.labels.len() {
                return Err(ResearchError::config(format!(
                    "evaluate response questions[{idx}] ({:?}) logits width {} exceeds alphabet size {}",
                    expected.id,
                    logits.len(),
                    self.labels.len()
                )));
            }
        }
        Ok(rows.clone())
    }

    async fn save_blobs(
        &mut self,
        snapshot: &str,
        root: &Path,
    ) -> Result<(PathBuf, BTreeMap<String, String>)> {
        let dir = root.join(format!("snap-{}", Uuid::new_v4().simple()));
        fs::create_dir(&dir)?;
        let resp = self
            .call(json!({
                "type": "save",
                "snapshot_id": snapshot,
                "directory": dir.display().to_string(),
            }))
            .await?;
        let files_obj = resp
            .get("files")
            .and_then(Value::as_object)
            .ok_or_else(|| ResearchError::config("save response missing files object"))?;
        let mut hashes = BTreeMap::new();
        for (name, entry) in files_obj {
            let sha = entry.get("sha256").and_then(Value::as_str).ok_or_else(|| {
                ResearchError::config(format!("save entry {name:?} missing sha256"))
            })?;
            hashes.insert(name.clone(), sha.to_owned());
        }
        Ok((dir, hashes))
    }

    pub(crate) async fn stop(self) {
        self.worker.stop().await;
    }
}

#[derive(Clone, Debug)]
pub(crate) struct QualifyQuestion {
    pub(crate) id: String,
    pub(crate) labels: Vec<String>,
    pub(crate) messages: Value,
}

pub(crate) fn extract_label_logits(row: &Value, context: &str) -> Result<Vec<f64>> {
    parse_f64_array(
        row.get("label_logits").unwrap_or(&Value::Null),
        &format!("{context}.label_logits"),
    )
}

#[allow(clippy::too_many_arguments)]
async fn run_promotion_and_stock_gates(
    client: &mut SnapshotWorkerClient,
    gates: &mut QualificationGates,
    name: &str,
    index: usize,
    messages: &Value,
    content_bytes: usize,
    n_tokens: u64,
    questions: &[QualifyQuestion],
    resident: &[Value],
) -> Result<()> {
    let split_block = client
        .split_block
        .ok_or_else(|| ResearchError::config("split_block missing in split profile"))?;
    let final_block = client.final_block;
    let split_key = split_block.to_string();
    let final_key = final_block.to_string();

    // 4. promotion identity
    let only_split = format!("c{index}_solo{split_block}");
    let mut solo_cp = Map::new();
    solo_cp.insert(split_key.clone(), Value::String(only_split.clone()));
    let solo = client
        .call(json!({
            "type": "create",
            "messages": messages,
            "answer_prefix": "",
            "freeze": {"kind": "context", "content_bytes": content_bytes},
            "checkpoints": Value::Object(solo_cp),
            "labels": Value::Null,
            "top_logits": 0,
        }))
        .await?;
    gates.check(
        "execution_audit",
        &format!("{name}/create{split_block}"),
        solo["block_tokens"] == json!({"lower": n_tokens, "upper": 0}),
        json!({}),
    );

    let prom_id = format!("c{index}_prom");
    let promoted = client.promote(&only_split, &prom_id).await?;
    gates.check(
        "execution_audit",
        &format!("{name}/promote"),
        promoted["block_tokens"] == json!({"lower": 0, "upper": n_tokens}),
        json!({}),
    );
    let via_split = client.evaluate(&prom_id, questions).await?;
    for (paired, promoted_row) in resident.iter().zip(via_split.iter()) {
        let paired_logits = extract_label_logits(paired, "paired")?;
        let prom_logits = extract_label_logits(promoted_row, "promoted")?;
        let (passed, delta) =
            evaluate_promotion_identity_gate(&paired_logits, &prom_logits, RESTORE_PROB_TOLERANCE)?;
        let qid = paired.get("id").and_then(Value::as_str).unwrap_or("?");
        gates.check(
            "promotion_identity",
            &format!("{name}/{qid}"),
            passed,
            json!({"delta": delta}),
        );
    }

    // 5. stock vs split, identical tokens and chunking
    for (item, branch) in questions.iter().zip(resident.iter()) {
        let stock = client
            .call(json!({
                "type": "reference",
                "messages": item.messages,
                "answer_prefix": QUALIFY_ANSWER_PREFIX,
                "labels": item.labels,
                "top_logits": 0,
            }))
            .await?;
        let readout_id = format!("c{index}_{}_ro", item.id);
        let mut ro_cp = Map::new();
        ro_cp.insert(final_key.clone(), Value::String(readout_id.clone()));
        let split = client
            .call(json!({
                "type": "create",
                "messages": item.messages,
                "answer_prefix": QUALIFY_ANSWER_PREFIX,
                "freeze": {"kind": "readout"},
                "checkpoints": Value::Object(ro_cp),
                "labels": item.labels,
                "top_logits": 0,
            }))
            .await?;
        let tokens = split
            .get("tokens")
            .and_then(Value::as_u64)
            .ok_or_else(|| ResearchError::config("split create missing tokens"))?;
        let split_h18 = client
            .call(json!({
                "type": "vectors",
                "snapshot_id": readout_id,
                "which": "h18",
                "row_begin": tokens.saturating_sub(1),
                "row_end": tokens,
            }))
            .await?;
        let split_h30 = client
            .call(json!({
                "type": "vectors",
                "snapshot_id": readout_id,
                "which": "h30",
                "row_begin": tokens.saturating_sub(1),
                "row_end": tokens,
            }))
            .await?;
        let stock_tokens = stock
            .get("tokens")
            .and_then(Value::as_u64)
            .ok_or_else(|| ResearchError::config("stock reference missing tokens"))?;
        let stock_logits = extract_label_logits(&stock, "stock")?;
        if stock_logits.len() != item.labels.len() {
            return Err(ResearchError::config(format!(
                "stock reference for {:?} returned {} label_logits, expected {}",
                item.id,
                stock_logits.len(),
                item.labels.len()
            )));
        }
        let split_logits = extract_label_logits(&split["readout"], "split.readout")?;
        if split_logits.len() != item.labels.len() {
            return Err(ResearchError::config(format!(
                "split readout for {:?} returned {} label_logits, expected {}",
                item.id,
                split_logits.len(),
                item.labels.len()
            )));
        }
        let vec_split_h18 = decode_vector_tensor(&split_h18["tensor"])?;
        let vec_stock_h18 = decode_vector_tensor(&stock["vectors"]["h18_last"])?;
        let vec_split_h30 = decode_vector_tensor(&split_h30["tensor"])?;
        let vec_stock_h30 = decode_vector_tensor(&stock["vectors"]["h30_last"])?;

        let (passed, delta, l2_18, l2_30) = evaluate_stock_vs_split_gate(
            stock_tokens,
            tokens,
            &stock_logits,
            &split_logits,
            &vec_split_h18,
            &vec_stock_h18,
            &vec_split_h30,
            &vec_stock_h30,
        )?;
        gates.check(
            "stock_vs_split",
            &format!("{name}/{}", item.id),
            passed,
            json!({"delta": delta, "l2_h18": l2_18, "l2_h30": l2_30}),
        );

        let branch_logits = extract_label_logits(branch, "branch")?;
        let branch_delta = prob_delta(&stock_logits, &branch_logits)?;
        let branch_ok = branch_delta <= STOCK_PROB_TOLERANCE
            && argmax_index(&stock_logits)? == argmax_index(&branch_logits)?;
        gates.check_informational(
            "branch_vs_stock",
            &format!("{name}/{}", item.id),
            branch_ok,
            json!({"delta": branch_delta}),
        );
        client
            .call(json!({"type": "drop", "snapshot_id": readout_id}))
            .await?;
    }

    for snapshot in [only_split, prom_id] {
        client
            .call(json!({"type": "drop", "snapshot_id": snapshot}))
            .await?;
    }
    Ok(())
}

async fn run_branch_vs_fresh_info(
    client: &mut SnapshotWorkerClient,
    gates: &mut QualificationGates,
    name: &str,
    index: usize,
    questions: &[QualifyQuestion],
    resident: &[Value],
) -> Result<()> {
    let final_key = client.final_block.to_string();
    for (item, branch) in questions.iter().zip(resident.iter()) {
        let readout_id = format!("c{index}_{}_ro", item.id);
        let mut ro_cp = Map::new();
        ro_cp.insert(final_key.clone(), Value::String(readout_id.clone()));
        let fresh = client
            .call(json!({
                "type": "create",
                "messages": item.messages,
                "answer_prefix": QUALIFY_ANSWER_PREFIX,
                "freeze": {"kind": "readout"},
                "checkpoints": Value::Object(ro_cp),
                "labels": item.labels,
                "top_logits": 0,
            }))
            .await?;
        let fresh_logits = extract_label_logits(&fresh["readout"], "fresh.readout")?;
        if fresh_logits.len() != item.labels.len() {
            return Err(ResearchError::config(format!(
                "fresh readout for {:?} returned {} label_logits, expected {}",
                item.id,
                fresh_logits.len(),
                item.labels.len()
            )));
        }
        let branch_logits = extract_label_logits(branch, "branch")?;
        let delta = prob_delta(&fresh_logits, &branch_logits)?;
        let passed = delta <= STOCK_PROB_TOLERANCE
            && argmax_index(&fresh_logits)? == argmax_index(&branch_logits)?;
        gates.check_informational(
            "branch_vs_fresh",
            &format!("{name}/{}", item.id),
            passed,
            json!({"delta": delta}),
        );
        client
            .call(json!({"type": "drop", "snapshot_id": readout_id}))
            .await?;
    }
    Ok(())
}

struct PersistedCase {
    case: String,
    dir: PathBuf,
    files: BTreeMap<String, String>,
    questions: Vec<QualifyQuestion>,
    expected: Vec<Vec<f64>>,
}

/// Qualify a caller-selected worker using two sequential model loads.
pub async fn run_qualify_snapshots_inner(
    options: &QualifySnapshotsOptions,
    use_gpu: bool,
    log_path: PathBuf,
) -> Result<Value> {
    if options.profile != SPLIT_PROFILE && options.profile != FULL_PROFILE {
        return Err(ResearchError::config(format!(
            "unsupported snapshot profile {:?}; expected {:?} or {:?}",
            options.profile, SPLIT_PROFILE, FULL_PROFILE
        )));
    }
    let bundle = options.bundle.canonicalize().map_err(|err| {
        ResearchError::config(format!(
            "cannot resolve bundle {}: {err}",
            options.bundle.display()
        ))
    })?;
    let model = options.model.canonicalize().map_err(|err| {
        ResearchError::config(format!(
            "cannot resolve model {}: {err}",
            options.model.display()
        ))
    })?;
    let corpus_text = fs::read_to_string(&options.cases)?;
    let corpus = parse_strict_json(&corpus_text)
        .map_err(|err| ResearchError::config(format!("{}: {err}", options.cases.display())))?;
    let corpus_model = corpus
        .get("model")
        .and_then(Value::as_str)
        .ok_or_else(|| ResearchError::config("cases file missing model field"))?;
    let raw_cases = corpus
        .get("cases")
        .and_then(Value::as_array)
        .ok_or_else(|| ResearchError::config("cases file missing cases array"))?;

    let mut cases: Vec<Value> = if options.limit > 0 {
        raw_cases.iter().take(options.limit).cloned().collect()
    } else {
        raw_cases.clone()
    };
    cases.push(long_swa_case());

    let mut gates = QualificationGates::new();
    let scratch = TempDirGuard::new("sidepull-qualify")?;
    let mut persisted: Vec<PersistedCase> = Vec::new();
    let started = Instant::now();
    let full = options.profile == FULL_PROFILE;

    // Pass 1: primary worker (with --reference on split18-30-v1)
    {
        let mut client = SnapshotWorkerClient::start(
            &bundle,
            &model,
            &options.profile,
            use_gpu,
            options.threads,
            !full,
            log_path.clone(),
        )
        .await?;
        let width = client.n_embd;
        let final_block = client.final_block;
        let early = if full {
            final_block - 1
        } else {
            client.split_block.unwrap_or(18)
        };
        let split_key = client.split_block.map(|b| b.to_string());
        let final_key = final_block.to_string();

        let pass1_result: Result<()> = async {
            for (index, case) in cases.iter().enumerate() {
                let name = case
                    .get("id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| ResearchError::config(format!("case {index} missing id")))?;
                let req_val = json!({
                    "model": corpus_model,
                    "state": case["state"],
                    "questions": case["questions"],
                });
                validate_decision_request(&req_val)?;

                let (messages, content_bytes) = qualify_context_messages(&case["state"])?;
                let q_map = case["questions"]
                    .as_object()
                    .ok_or_else(|| ResearchError::config("case questions must be an object"))?;
                let mut questions = Vec::with_capacity(q_map.len());
                for (qid, q_val) in q_map {
                    let (block, used) = qualify_question_block(q_val, &client.labels)?;
                    let q_messages = qualify_decision_messages(&case["state"], &block)?;
                    questions.push(QualifyQuestion {
                        id: qid.clone(),
                        labels: used,
                        messages: q_messages,
                    });
                }

                let s_split = format!("c{index}_18");
                let s_final = format!("c{index}_30");
                let mut checkpoints = Map::new();
                if !full && let Some(ref sk) = split_key {
                    checkpoints.insert(sk.clone(), Value::String(s_split.clone()));
                }
                checkpoints.insert(final_key.clone(), Value::String(s_final.clone()));

                let created = client
                    .call(json!({
                        "type": "create",
                        "messages": messages,
                        "answer_prefix": "",
                        "freeze": {"kind": "context", "content_bytes": content_bytes},
                        "checkpoints": Value::Object(checkpoints),
                        "labels": Value::Null,
                        "top_logits": 5,
                    }))
                    .await?;
                let n = created
                    .get("tokens")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| ResearchError::config("create response missing tokens"))?;

                // 1. capture integrity
                let mut rows_by_id: HashMap<String, Value> = HashMap::new();
                if let Some(arr) = created.get("snapshots").and_then(Value::as_array) {
                    for row in arr {
                        if let Some(id) = row.get("snapshot_id").and_then(Value::as_str) {
                            rows_by_id.insert(id.to_owned(), row.clone());
                        }
                    }
                }
                let info_final = client
                    .call(json!({"type": "inspect", "snapshot_id": s_final}))
                    .await?;
                let h30 = client
                    .call(json!({
                        "type": "vectors",
                        "snapshot_id": s_final,
                        "which": "h30",
                        "row_begin": n.saturating_sub(1),
                        "row_end": n,
                    }))
                    .await?;
                let h30_vec = decode_vector_tensor(&h30["tensor"])?;
                let row_final = rows_by_id
                    .get(&s_final)
                    .ok_or_else(|| ResearchError::config("missing final snapshot row"))?;
                let expected_res_bytes = n * width * 4;

                if full {
                    let info_tokens = info_final
                        .get("token_ids")
                        .and_then(Value::as_array)
                        .map_or(0, Vec::len) as u64;
                    let ok = row_final["bytes"]["h30"].as_u64() == Some(expected_res_bytes)
                        && row_final["bytes"]["h18"].as_u64() == Some(0)
                        && row_final["bytes"]["upper_kv"].as_u64() == Some(0)
                        && row_final["bytes"]["lower_kv"].as_u64().unwrap_or(0) > 0
                        && row_final["completed_blocks"].as_u64() == Some(final_block)
                        && row_final["parent"].is_null()
                        && info_tokens == n
                        && h30["tensor"]["representation"].as_str()
                            == Some("raw_residual_after_final_block")
                        && h30_vec.len() as u64 == width;
                    gates.check(
                        "capture_integrity",
                        name,
                        ok,
                        json!({"tokens": n, "bytes": row_final["bytes"]}),
                    );
                } else {
                    let row_split = rows_by_id
                        .get(&s_split)
                        .ok_or_else(|| ResearchError::config("missing split snapshot row"))?;
                    let info_split = client
                        .call(json!({"type": "inspect", "snapshot_id": s_split}))
                        .await?;
                    let h18 = client
                        .call(json!({
                            "type": "vectors",
                            "snapshot_id": s_split,
                            "which": "h18",
                            "row_begin": n.saturating_sub(4),
                            "row_end": n,
                        }))
                        .await?;
                    let expected_rows = n.min(4);
                    let ok = row_split["bytes"]["h18"].as_u64() == Some(expected_res_bytes)
                        && row_final["bytes"]["h30"].as_u64() == Some(expected_res_bytes)
                        && row_split["bytes"]["upper_kv"].as_u64() == Some(0)
                        && row_final["bytes"]["upper_kv"].as_u64().unwrap_or(0) > 0
                        && row_final["parent"].as_str() == Some(s_split.as_str())
                        && info_split["token_ids"].as_array().map_or(0, Vec::len) as u64 == n
                        && info_final["token_ids"].as_array().map_or(0, Vec::len) as u64 == n
                        && info_split["token_ids"] == info_final["token_ids"]
                        && h18["tensor"]["shape"] == json!([expected_rows, width])
                        && h30_vec.len() as u64 == width;
                    gates.check(
                        "capture_integrity",
                        name,
                        ok,
                        json!({
                            "tokens": n,
                            "bytes18": row_split["bytes"],
                            "bytes30": row_final["bytes"],
                        }),
                    );
                }

                // 2. execution audit (creation)
                let expected_upper = if full { 0 } else { n };
                gates.check(
                    "execution_audit",
                    &format!("{name}/create"),
                    created["block_tokens"] == json!({"lower": n, "upper": expected_upper})
                        && created["generated_tokens"].as_u64() == Some(0),
                    json!({"block_tokens": created["block_tokens"]}),
                );

                // 3. restore identity: resident, then host restore
                let resident = client.evaluate(&s_final, &questions).await?;
                let mut restored = Vec::with_capacity(questions.len());
                for (number, item) in questions.iter().enumerate() {
                    let evictor = format!("c{index}_other{number}");
                    let mut evict_cp = Map::new();
                    let evict_key = if full {
                        final_key.clone()
                    } else {
                        split_key.clone().unwrap_or_else(|| "18".to_owned())
                    };
                    evict_cp.insert(evict_key, Value::String(evictor.clone()));
                    client
                        .call(json!({
                            "type": "create",
                            "messages": messages,
                            "answer_prefix": "",
                            "freeze": {"kind": "context", "content_bytes": content_bytes},
                            "checkpoints": Value::Object(evict_cp),
                            "labels": Value::Null,
                            "top_logits": 0,
                        }))
                        .await?;
                    let mut one = client
                        .evaluate(&s_final, std::slice::from_ref(item))
                        .await?;
                    restored.append(&mut one);
                    client
                        .call(json!({"type": "drop", "snapshot_id": evictor}))
                        .await?;
                }

                for (first, again) in resident.iter().zip(restored.iter()) {
                    let audit = &first["snapshot"];
                    let qid = first.get("id").and_then(Value::as_str).unwrap_or("?");
                    let suffix_toks = audit["suffix_tokens"].as_u64();
                    let audit_ok = suffix_toks.is_some_and(|st| {
                        audit["block_tokens"]["lower"].as_u64() == Some(st)
                            && first["processed_tokens"].as_u64() == Some(st)
                            && audit["block_tokens"]["upper"].as_u64()
                                == Some(if full { 0 } else { st })
                            && first["reused_tokens"].as_u64() == Some(n)
                    });
                    gates.check(
                        "execution_audit",
                        &format!("{name}/{qid}"),
                        audit_ok,
                        json!({"snapshot": audit}),
                    );
                    let first_logits = extract_label_logits(first, "resident")?;
                    let again_logits = extract_label_logits(again, "restored")?;
                    let restore_src = again["snapshot"]["restore"].as_str().unwrap_or("");
                    let (passed, delta, exact) = evaluate_restore_identity_gate(
                        &first_logits,
                        &again_logits,
                        restore_src,
                        RESTORE_PROB_TOLERANCE,
                    )?;
                    gates.check(
                        "restore_identity",
                        &format!("{name}/{qid}/host"),
                        passed,
                        json!({"delta": delta, "exact": exact}),
                    );
                }

                // 4 & 5 (split) or informational branch_vs_fresh (full)
                if full {
                    run_branch_vs_fresh_info(
                        &mut client,
                        &mut gates,
                        name,
                        index,
                        &questions,
                        &resident,
                    )
                    .await?;
                } else {
                    run_promotion_and_stock_gates(
                        &mut client,
                        &mut gates,
                        name,
                        index,
                        &messages,
                        content_bytes,
                        n,
                        &questions,
                        &resident,
                    )
                    .await?;
                }

                // 6. branch isolation
                let (_before_dir, before_hashes) =
                    client.save_blobs(&s_final, scratch.path()).await?;
                if questions.len() >= 2 {
                    let a = &questions[0];
                    let b = &questions[1];
                    let aba_0 = extract_label_logits(
                        &client.evaluate(&s_final, std::slice::from_ref(a)).await?[0],
                        "aba0",
                    )?;
                    let aba_1 = extract_label_logits(
                        &client.evaluate(&s_final, std::slice::from_ref(b)).await?[0],
                        "aba1",
                    )?;
                    let aba_2 = extract_label_logits(
                        &client.evaluate(&s_final, std::slice::from_ref(a)).await?[0],
                        "aba2",
                    )?;
                    let ba = client.evaluate(&s_final, &[b.clone(), a.clone()]).await?;
                    let ba_0 = extract_label_logits(&ba[0], "ba0")?;
                    let ba_1 = extract_label_logits(&ba[1], "ba1")?;
                    gates.check(
                        "branch_isolation",
                        &format!("{name}/ABA"),
                        evaluate_branch_isolation_aba(&aba_0, &aba_1, &aba_2, &ba_0, &ba_1),
                        json!({}),
                    );
                }

                // 7a. per-case rejections (early readout & prefix mismatch)
                let label_pair: Vec<String> = client
                    .labels
                    .iter()
                    .take(2)
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect();
                for (readout_blocks, req, expected_code) in [
                    (
                        early,
                        json!({
                            "type": "evaluate",
                            "snapshot_id": s_final,
                            "readout_blocks": early,
                            "questions": [],
                        }),
                        "capability_unavailable",
                    ),
                    (
                        final_block,
                        json!({
                            "type": "evaluate",
                            "snapshot_id": s_final,
                            "readout_blocks": final_block,
                            "questions": [{
                                "id": "x",
                                "messages": [{"role": "user", "content": "unrelated"}],
                                "answer_prefix": QUALIFY_ANSWER_PREFIX,
                                "labels": label_pair,
                                "prompt_version": QUALIFY_PROMPT_VERSION,
                                "save_as": Value::Null,
                            }],
                        }),
                        "snapshot_prefix_mismatch",
                    ),
                ] {
                    match client.call_raw(req).await {
                        Ok(_) => gates.check(
                            "rejections",
                            &format!("{name}/{readout_blocks}"),
                            false,
                            json!({}),
                        ),
                        Err(err) => gates.check(
                            "rejections",
                            &format!("{name}/{expected_code}"),
                            err.code == expected_code,
                            json!({"code": err.code}),
                        ),
                    }
                }

                let after_failure = client.evaluate(&s_final, &questions).await?;
                let after_logits: Vec<Vec<f64>> = after_failure
                    .iter()
                    .map(|r| extract_label_logits(r, "after_failure"))
                    .collect::<Result<_>>()?;
                let restored_logits: Vec<Vec<f64>> = restored
                    .iter()
                    .map(|r| extract_label_logits(r, "restored"))
                    .collect::<Result<_>>()?;
                gates.check(
                    "branch_isolation",
                    &format!("{name}/after_failures"),
                    after_logits == restored_logits,
                    json!({}),
                );

                let (after_dir, after_hashes) = client.save_blobs(&s_final, scratch.path()).await?;
                gates.check(
                    "branch_isolation",
                    &format!("{name}/parent_immutable"),
                    before_hashes == after_hashes,
                    json!({}),
                );

                persisted.push(PersistedCase {
                    case: name.to_owned(),
                    dir: after_dir,
                    files: after_hashes,
                    questions,
                    expected: restored_logits,
                });

                if full {
                    client
                        .call(json!({"type": "drop", "snapshot_id": s_final}))
                        .await?;
                } else {
                    for snap in [&s_split, &s_final] {
                        client
                            .call(json!({"type": "drop", "snapshot_id": snap}))
                            .await?;
                    }
                }
            }

            // 7b. budget overflow rejection
            let mut huge_cp = Map::new();
            huge_cp.insert(final_key.clone(), Value::String("huge".to_owned()));
            let huge_content = "word ".repeat(5000);
            match client
                .call_raw(json!({
                    "type": "create",
                    "messages": [{"role": "user", "content": huge_content}],
                    "answer_prefix": "",
                    "freeze": {"kind": "readout"},
                    "checkpoints": Value::Object(huge_cp),
                    "labels": Value::Null,
                    "top_logits": 0,
                }))
                .await
            {
                Ok(_) => gates.check("rejections", "budget", false, json!({})),
                Err(err) => gates.check(
                    "rejections",
                    "budget",
                    err.code == "invalid_request",
                    json!({"code": err.code}),
                ),
            }
            Ok(())
        }
        .await;
        client.stop().await;
        pass1_result?;
    }

    // Pass 2 (Gate 3b & Gate 7 corrupt_blob): disk restore in a fresh worker process
    {
        let mut fresh = SnapshotWorkerClient::start(
            &bundle,
            &model,
            &options.profile,
            use_gpu,
            options.threads,
            false,
            log_path,
        )
        .await?;
        let pass2_result: Result<()> = async {
            for entry in &persisted {
                let snapshot = format!("disk_{}", entry.case);
                fresh
                    .call(json!({
                        "type": "load",
                        "snapshot_id": snapshot,
                        "directory": entry.dir.display().to_string(),
                        "files": entry.files,
                    }))
                    .await?;
                let reloaded = fresh.evaluate(&snapshot, &entry.questions).await?;
                let reloaded_logits: Vec<Vec<f64>> = reloaded
                    .iter()
                    .map(|r| extract_label_logits(r, "reloaded"))
                    .collect::<Result<_>>()?;
                let (passed, max_delta, exact) = evaluate_disk_restore_gate(
                    &entry.expected,
                    &reloaded_logits,
                    RESTORE_PROB_TOLERANCE,
                )?;
                gates.check(
                    "restore_identity",
                    &format!("{}/disk_fresh_process", entry.case),
                    passed,
                    json!({"max_delta": max_delta, "exact": exact}),
                );
            }
            if let Some(first) = persisted.first() {
                let target_name = if first.files.contains_key("h30.f32") {
                    "h30.f32"
                } else {
                    first
                        .files
                        .keys()
                        .next()
                        .map(String::as_str)
                        .unwrap_or("h30.f32")
                };
                let tampered = first.dir.join(target_name);
                let mut data = fs::read(&tampered)?;
                if let Some(byte) = data.first_mut() {
                    *byte ^= 0xFF;
                }
                fs::write(&tampered, &data)?;
                match fresh
                    .call_raw(json!({
                        "type": "load",
                        "snapshot_id": "tampered",
                        "directory": first.dir.display().to_string(),
                        "files": first.files,
                    }))
                    .await
                {
                    Ok(_) => gates.check("rejections", "corrupt_blob", false, json!({})),
                    Err(err) => gates.check(
                        "rejections",
                        "corrupt_blob",
                        err.code == "integrity_error",
                        json!({"code": err.code}),
                    ),
                }
            }
            Ok(())
        }
        .await;
        fresh.stop().await;
        pass2_result?;
    }

    let model_name = model
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_owned();
    Ok(json!({
        "profile": options.profile,
        "model": model_name,
        "tolerances": {
            "restore_prob": RESTORE_PROB_TOLERANCE,
            "stock_prob": STOCK_PROB_TOLERANCE,
            "stock_relative_l2": STOCK_L2_TOLERANCE,
        },
        "cases": cases.len(),
        "elapsed_s": started.elapsed().as_secs_f64(),
        "summary": gates.summary(),
        "passed": gates.ok(),
        "rows": gates.rows,
    }))
}

/// Entry point for `sidepull research qualify-snapshots`.
pub async fn run_qualify_snapshots(options: &QualifySnapshotsOptions) -> Result<Value> {
    if options.profile != SPLIT_PROFILE && options.profile != FULL_PROFILE {
        return Err(ResearchError::config(format!(
            "unsupported snapshot profile {:?}; expected {:?} or {:?}",
            options.profile, SPLIT_PROFILE, FULL_PROFILE
        )));
    }
    if options.gpu && !options.allow_gpu {
        return Err(ResearchError::config(gpu_consent_hint(
            "--gpu requires --allow-gpu",
        )));
    }
    benchmark_preflight(
        "research qualify-snapshots",
        &options.model,
        options.threads,
        options.allow_cpu,
        options.allow_gpu,
        format_args!(
            "Qualify {} and restore in a fresh worker (two model loads, {} plus the long case)",
            options.profile,
            match options.limit {
                0 => "all cases".into(),
                1 => "one case".into(),
                limit => format!("up to {limit} cases"),
            }
        ),
    )?;
    let result = run_qualify_snapshots_inner(
        options,
        options.allow_gpu,
        PathBuf::from(CANONICAL_WORKER_LOG),
    )
    .await?;
    fs::create_dir_all(&options.out)?;
    let report_path = options
        .out
        .join(format!("qualification-{}.json", utc_timestamp_compact()));
    write_json_pretty(&report_path, &result)?;
    let compact = json!({
        "summary": result["summary"],
        "passed": result["passed"],
        "report": report_path.display().to_string(),
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&compact).unwrap_or_else(|_| compact.to_string())
    );
    if result.get("passed").and_then(Value::as_bool) == Some(true) {
        Ok(result)
    } else {
        Err(ResearchError::failed(""))
    }
}

// ---------------------------------------------------------------------------
// 4. run_usecase_suites (scripts/unridden/run_usecase_suites.py)
// ---------------------------------------------------------------------------

pub const DIFFICULTIES: [&str; 3] = ["easy", "medium", "hard"];
pub const QUESTION_KINDS: [&str; 3] = ["choice", "score", "noul"];
pub const RELIABILITY_BINS: usize = 5;
pub const SUITE_LIMITATION: &str = "Suite labels are hand-authored gold answers frozen before inference. Probabilities are conditional label mass, not calibrated correctness.";

/// Gold label or predicted answer value across the three question primitives.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Gold {
    Choice(String),
    Noul(bool),
    Score(usize),
}

/// Validated gold target for one question inside a use-case suite case.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SuiteTarget {
    pub qid: String,
    pub kind: String,
    pub expected: Gold,
    pub tolerance: usize,
}

/// Validated noul ranking assertion inside a use-case suite case.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SuiteRanking {
    pub name: String,
    pub question_ids: Vec<String>,
    pub expected_order: Vec<String>,
}

/// One validated use-case suite case.
#[derive(Clone, Debug, PartialEq)]
pub struct SuiteCase {
    pub name: String,
    pub difficulty: String,
    pub rationale: String,
    pub request: Value,
    pub targets: Vec<SuiteTarget>,
    pub rankings: Vec<SuiteRanking>,
}

/// One validated use-case suite file with frozen SHA-256 digest.
#[derive(Clone, Debug, PartialEq)]
pub struct Suite {
    pub slug: String,
    pub family: String,
    pub source: Vec<String>,
    pub description: String,
    pub path: PathBuf,
    pub sha256: String,
    pub cases: Vec<SuiteCase>,
}

/// Per-question scored outcome.
#[derive(Clone, Debug, PartialEq)]
pub struct SuiteOutcome {
    pub suite: String,
    pub case: String,
    pub difficulty: String,
    pub qid: String,
    pub kind: String,
    pub expected: Gold,
    pub got: Gold,
    pub correct: bool,
    pub confidence: f64,
    pub probabilities: OrderedMap<f64>,
    pub p_true: Option<f64>,
    pub score_value: Option<f64>,
    pub within_tolerance: Option<bool>,
}

impl SuiteOutcome {
    pub fn as_row(&self) -> Value {
        let mut row = Map::new();
        row.insert("suite".to_owned(), Value::String(self.suite.clone()));
        row.insert("case".to_owned(), Value::String(self.case.clone()));
        row.insert(
            "difficulty".to_owned(),
            Value::String(self.difficulty.clone()),
        );
        row.insert("qid".to_owned(), Value::String(self.qid.clone()));
        row.insert("type".to_owned(), Value::String(self.kind.clone()));
        row.insert(
            "expected".to_owned(),
            serde_json::to_value(&self.expected).unwrap_or(Value::Null),
        );
        row.insert(
            "got".to_owned(),
            serde_json::to_value(&self.got).unwrap_or(Value::Null),
        );
        row.insert("correct".to_owned(), Value::Bool(self.correct));
        row.insert("confidence".to_owned(), json!(self.confidence));
        row.insert(
            "probabilities".to_owned(),
            serde_json::to_value(&self.probabilities).unwrap_or(Value::Null),
        );
        if self.kind == "score" {
            row.insert("score".to_owned(), json!(self.score_value));
            row.insert("within_tolerance".to_owned(), json!(self.within_tolerance));
        }
        Value::Object(row)
    }
}

/// Per-ranking scored outcome.
#[derive(Clone, Debug, PartialEq)]
pub struct SuiteRankOutcome {
    pub suite: String,
    pub case: String,
    pub difficulty: String,
    pub name: String,
    pub expected_order: Vec<String>,
    pub predicted_order: Vec<String>,
    pub top1_hit: bool,
    pub concordant_pairs: usize,
    pub total_pairs: usize,
    pub probabilities: OrderedMap<f64>,
}

impl SuiteRankOutcome {
    pub fn as_row(&self) -> Value {
        json!({
            "suite": self.suite,
            "case": self.case,
            "difficulty": self.difficulty,
            "ranking": self.name,
            "expected_order": self.expected_order,
            "predicted_order": self.predicted_order,
            "top1_hit": self.top1_hit,
            "concordant_pairs": self.concordant_pairs,
            "total_pairs": self.total_pairs,
            "probabilities": self.probabilities,
        })
    }
}

fn require_suite(condition: bool, message: impl Into<String>) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(ResearchError::config(message))
    }
}

fn suite_str<'a>(doc: &'a Map<String, Value>, key: &str, where_: &str) -> Result<&'a str> {
    doc.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| ResearchError::config(format!("{where_}: {key:?} must be str")))
}

fn suite_obj<'a>(
    doc: &'a Map<String, Value>,
    key: &str,
    where_: &str,
) -> Result<&'a Map<String, Value>> {
    doc.get(key)
        .and_then(Value::as_object)
        .ok_or_else(|| ResearchError::config(format!("{where_}: {key:?} must be dict")))
}

fn suite_arr<'a>(doc: &'a Map<String, Value>, key: &str, where_: &str) -> Result<&'a Vec<Value>> {
    doc.get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| ResearchError::config(format!("{where_}: {key:?} must be list")))
}

fn suite_usize(doc: &Map<String, Value>, key: &str, where_: &str) -> Result<usize> {
    let val = doc
        .get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| ResearchError::config(format!("{where_}: {key:?} must be int")))?;
    usize::try_from(val)
        .map_err(|_| ResearchError::config(format!("{where_}: {key:?} exceeds usize")))
}

fn parse_target(qid: &str, question: &Value, raw: &Value, where_: &str) -> Result<SuiteTarget> {
    let obj = raw.as_object().ok_or_else(|| {
        ResearchError::config(format!("{where_}: target for {qid:?} must be an object"))
    })?;
    let kind = suite_str(obj, "type", where_)?;
    let q_kind = question
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| ResearchError::config(format!("{where_}: question {qid:?} missing type")))?;
    require_suite(
        kind == q_kind,
        format!("{where_}: target for {qid:?} is {kind:?} but the question is {q_kind:?}"),
    )?;
    match kind {
        "choice" => {
            let expected = suite_str(obj, "expected", where_)?;
            let criteria = question
                .get("criteria")
                .and_then(Value::as_object)
                .ok_or_else(|| {
                    ResearchError::config(format!("{where_}: choice question missing criteria"))
                })?;
            require_suite(
                criteria.contains_key(expected),
                format!("{where_}: target for {qid:?} expects unknown option {expected:?}"),
            )?;
            Ok(SuiteTarget {
                qid: qid.to_owned(),
                kind: kind.to_owned(),
                expected: Gold::Choice(expected.to_owned()),
                tolerance: 0,
            })
        }
        "noul" => {
            let expected = obj
                .get("expected")
                .and_then(Value::as_bool)
                .ok_or_else(|| {
                    ResearchError::config(format!(
                        "{where_}: noul target for {qid:?} must expect true or false"
                    ))
                })?;
            Ok(SuiteTarget {
                qid: qid.to_owned(),
                kind: kind.to_owned(),
                expected: Gold::Noul(expected),
                tolerance: 0,
            })
        }
        "score" => {
            let level = suite_usize(obj, "expected_level", where_)?;
            let n_levels = question
                .get("criteria")
                .and_then(Value::as_array)
                .map_or(0, Vec::len);
            require_suite(
                level < n_levels,
                format!(
                    "{where_}: score target for {qid:?} is level {level} outside 0..{}",
                    n_levels.saturating_sub(1)
                ),
            )?;
            let tolerance = match obj.get("tolerance") {
                None => 0usize,
                Some(v) => {
                    let t = v.as_u64().ok_or_else(|| {
                        ResearchError::config(format!(
                            "{where_}: score tolerance for {qid:?} must be a nonnegative integer"
                        ))
                    })?;
                    usize::try_from(t).map_err(|_| {
                        ResearchError::config(format!(
                            "{where_}: score tolerance for {qid:?} exceeds usize"
                        ))
                    })?
                }
            };
            Ok(SuiteTarget {
                qid: qid.to_owned(),
                kind: kind.to_owned(),
                expected: Gold::Score(level),
                tolerance,
            })
        }
        other => Err(ResearchError::config(format!(
            "{where_}: unsupported target type {other:?}"
        ))),
    }
}

fn parse_ranking(
    raw: &Value,
    questions: &Map<String, Value>,
    where_: &str,
) -> Result<SuiteRanking> {
    let obj = raw
        .as_object()
        .ok_or_else(|| ResearchError::config(format!("{where_}: ranking must be an object")))?;
    let name = suite_str(obj, "name", where_)?;
    let place = format!("{where_} ranking {name:?}");
    let raw_ids = suite_arr(obj, "question_ids", &place)?;
    let raw_order = suite_arr(obj, "expected_order", &place)?;
    require_suite(
        raw_ids.len() >= 2,
        format!("{place}: needs at least two question ids"),
    )?;
    let mut ids = Vec::with_capacity(raw_ids.len());
    let mut seen_ids = HashSet::new();
    for item in raw_ids {
        let qid = item
            .as_str()
            .ok_or_else(|| ResearchError::config(format!("{place}: unknown question id {item}")))?;
        require_suite(
            seen_ids.insert(qid.to_owned()),
            format!("{place}: question ids must be unique"),
        )?;
        let q = questions.get(qid).ok_or_else(|| {
            ResearchError::config(format!("{place}: unknown question id {qid:?}"))
        })?;
        require_suite(
            q.get("type").and_then(Value::as_str) == Some("noul"),
            format!("{place}: question {qid:?} is not a noul question"),
        )?;
        ids.push(qid.to_owned());
    }
    require_suite(
        !raw_order.is_empty(),
        format!("{place}: expected_order must not be empty"),
    )?;
    let mut order = Vec::with_capacity(raw_order.len());
    let mut seen_order = HashSet::new();
    for item in raw_order {
        let qid = item.as_str().ok_or_else(|| {
            ResearchError::config(format!(
                "{place}: expected_order entry {item} is not ranked"
            ))
        })?;
        require_suite(
            seen_order.insert(qid.to_owned()),
            format!("{place}: expected_order must be unique"),
        )?;
        require_suite(
            seen_ids.contains(qid),
            format!("{place}: expected_order entry {qid:?} is not ranked"),
        )?;
        order.push(qid.to_owned());
    }
    Ok(SuiteRanking {
        name: name.to_owned(),
        question_ids: ids,
        expected_order: order,
    })
}

fn parse_case(raw: &Value, where_: &str) -> Result<SuiteCase> {
    let obj = raw
        .as_object()
        .ok_or_else(|| ResearchError::config(format!("{where_}: case must be an object")))?;
    let name = suite_str(obj, "name", where_)?;
    let place = format!("{where_} case {name:?}");
    let difficulty = suite_str(obj, "difficulty", &place)?;
    require_suite(
        DIFFICULTIES.contains(&difficulty),
        format!(
            "{place}: difficulty must be one of {}",
            DIFFICULTIES.join(", ")
        ),
    )?;
    let rationale = suite_str(obj, "rationale", &place)?;
    require_suite(
        !rationale.trim().is_empty(),
        format!("{place}: rationale must not be empty"),
    )?;
    let payload_obj = suite_obj(obj, "request", &place)?;
    require_suite(
        !payload_obj.contains_key("model"),
        format!("{place}: request must not set 'model'"),
    )?;
    let request = Value::Object(payload_obj.clone());
    validate_decision_request(&request)
        .map_err(|err| ResearchError::config(format!("{place}: request is invalid: {err}")))?;

    let questions = payload_obj
        .get("questions")
        .and_then(Value::as_object)
        .ok_or_else(|| ResearchError::config(format!("{place}: request missing questions")))?;
    let targets_obj = suite_obj(obj, "targets", &place)?;
    let target_keys: BTreeSet<&str> = targets_obj.keys().map(String::as_str).collect();
    let question_keys: BTreeSet<&str> = questions.keys().map(String::as_str).collect();
    require_suite(
        target_keys == question_keys,
        format!(
            "{place}: targets {:?} do not cover questions {:?}",
            target_keys, question_keys
        ),
    )?;

    let rankings = match obj.get("rankings") {
        None => Vec::new(),
        Some(v) => {
            let arr = v.as_array().ok_or_else(|| {
                ResearchError::config(format!("{place}: rankings must be a list"))
            })?;
            let mut parsed = Vec::with_capacity(arr.len());
            let mut names = HashSet::new();
            for item in arr {
                let ranking = parse_ranking(item, questions, &place)?;
                require_suite(
                    names.insert(ranking.name.clone()),
                    format!("{place}: ranking names must be unique"),
                )?;
                parsed.push(ranking);
            }
            parsed
        }
    };

    let mut targets = Vec::with_capacity(questions.len());
    for (qid, question) in questions {
        targets.push(parse_target(qid, question, &targets_obj[qid], &place)?);
    }

    Ok(SuiteCase {
        name: name.to_owned(),
        difficulty: difficulty.to_owned(),
        rationale: rationale.to_owned(),
        request,
        targets,
        rankings,
    })
}

/// Load and strictly validate one use-case suite JSON file.
pub fn load_suite(path: &Path) -> Result<Suite> {
    let where_ = path.display().to_string();
    let text = fs::read_to_string(path)?;
    let document = parse_strict_json(&text)
        .map_err(|err| ResearchError::config(format!("{where_}: malformed JSON: {err}")))?;
    let obj = document
        .as_object()
        .ok_or_else(|| ResearchError::config(format!("{where_}: suite must be a JSON object")))?;
    let slug = suite_str(obj, "suite", &where_)?;
    let raw_source = suite_arr(obj, "source", &where_)?;
    require_suite(
        !raw_source.is_empty() && raw_source.iter().all(Value::is_string),
        format!("{where_}: source must be a nonempty list of strings"),
    )?;
    let source: Vec<String> = raw_source
        .iter()
        .filter_map(|v| v.as_str().map(str::to_owned))
        .collect();
    let raw_cases = suite_arr(obj, "cases", &where_)?;
    require_suite(
        !raw_cases.is_empty(),
        format!("{where_}: suite has no cases"),
    )?;
    let mut cases = Vec::with_capacity(raw_cases.len());
    let mut case_names = HashSet::new();
    for item in raw_cases {
        let parsed = parse_case(item, &where_)?;
        require_suite(
            case_names.insert(parsed.name.clone()),
            format!("{where_}: case names must be unique"),
        )?;
        cases.push(parsed);
    }
    Ok(Suite {
        slug: slug.to_owned(),
        family: suite_str(obj, "family", &where_)?.to_owned(),
        source,
        description: suite_str(obj, "description", &where_)?.to_owned(),
        path: path.to_path_buf(),
        sha256: sha256_file(path)?,
        cases,
    })
}

/// Expand directories to sorted `*.json` files, deduplicate, and sort.
pub fn collect_suite_paths(paths: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for path in paths {
        if path.is_dir() {
            let mut dir_files = Vec::new();
            for entry in fs::read_dir(path)? {
                let entry = entry?;
                let child = entry.path();
                if child.is_file()
                    && child
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|ext| ext == "json")
                {
                    dir_files.push(child);
                }
            }
            dir_files.sort();
            files.extend(dir_files);
        } else {
            require_suite(
                path.is_file(),
                format!("{}: suite file does not exist", path.display()),
            )?;
            files.push(path.clone());
        }
    }
    let unique: BTreeSet<PathBuf> = files.into_iter().collect();
    let ordered: Vec<PathBuf> = unique.into_iter().collect();
    require_suite(!ordered.is_empty(), "no suite files were found")?;
    Ok(ordered)
}

/// Load and strictly validate all suites from files or directories, requiring unique slugs.
pub fn load_suites(paths: &[PathBuf]) -> Result<Vec<Suite>> {
    let resolved = collect_suite_paths(paths)?;
    let mut suites = Vec::with_capacity(resolved.len());
    let mut slugs = HashSet::new();
    for path in resolved {
        let suite = load_suite(&path)?;
        require_suite(
            slugs.insert(suite.slug.clone()),
            "suite slugs must be unique",
        )?;
        suites.push(suite);
    }
    Ok(suites)
}

fn parse_ordered_probs(value: &Value, context: &str) -> Result<OrderedMap<f64>> {
    let obj = value.as_object().filter(|m| !m.is_empty()).ok_or_else(|| {
        ResearchError::config(format!("{context}: probabilities must be non-empty object"))
    })?;
    let mut map = OrderedMap::with_capacity(obj.len());
    for (k, v) in obj {
        let p = v.as_f64().filter(|x| x.is_finite()).ok_or_else(|| {
            ResearchError::config(format!("{context}: probability for {k:?} must be finite"))
        })?;
        map.insert(k.clone(), p);
    }
    Ok(map)
}

/// Score one API answer JSON object against its frozen [`SuiteTarget`].
pub fn score_answer(
    suite: &str,
    case: &SuiteCase,
    target: &SuiteTarget,
    answer: &Value,
) -> Result<SuiteOutcome> {
    let obj = answer.as_object().ok_or_else(|| {
        ResearchError::config(format!("answer for {:?} must be object", target.qid))
    })?;
    let ans_type = obj.get("type").and_then(Value::as_str).ok_or_else(|| {
        ResearchError::config(format!("answer for {:?} missing type", target.qid))
    })?;
    if ans_type != target.kind {
        return Err(ResearchError::config(format!(
            "answer for {:?} does not match {:?}",
            target.qid, target.kind
        )));
    }
    match (ans_type, &target.expected) {
        ("choice", Gold::Choice(expected)) => {
            let got = obj
                .get("choice")
                .and_then(Value::as_str)
                .ok_or_else(|| ResearchError::config("choice answer missing choice"))?;
            let confidence = obj
                .get("confidence")
                .and_then(Value::as_f64)
                .filter(|x| x.is_finite())
                .ok_or_else(|| ResearchError::config("choice answer missing confidence"))?;
            let probabilities = parse_ordered_probs(
                obj.get("probabilities").unwrap_or(&Value::Null),
                &target.qid,
            )?;
            Ok(SuiteOutcome {
                suite: suite.to_owned(),
                case: case.name.clone(),
                difficulty: case.difficulty.clone(),
                qid: target.qid.clone(),
                kind: target.kind.clone(),
                expected: target.expected.clone(),
                got: Gold::Choice(got.to_owned()),
                correct: got == expected,
                confidence,
                probabilities,
                p_true: None,
                score_value: None,
                within_tolerance: None,
            })
        }
        ("noul", Gold::Noul(expected)) => {
            let p_true = obj
                .get("noul")
                .and_then(Value::as_f64)
                .filter(|x| x.is_finite())
                .ok_or_else(|| ResearchError::config("noul answer missing noul"))?;
            let predicted = p_true >= 0.5;
            let mut probabilities = OrderedMap::with_capacity(2);
            probabilities.insert("true".to_owned(), p_true);
            probabilities.insert("false".to_owned(), 1.0 - p_true);
            Ok(SuiteOutcome {
                suite: suite.to_owned(),
                case: case.name.clone(),
                difficulty: case.difficulty.clone(),
                qid: target.qid.clone(),
                kind: target.kind.clone(),
                expected: target.expected.clone(),
                got: Gold::Noul(predicted),
                correct: predicted == *expected,
                confidence: p_true.max(1.0 - p_true),
                probabilities,
                p_true: Some(p_true),
                score_value: None,
                within_tolerance: None,
            })
        }
        ("score", Gold::Score(expected_level)) => {
            let score_val = obj
                .get("score")
                .and_then(Value::as_f64)
                .filter(|x| x.is_finite())
                .ok_or_else(|| ResearchError::config("score answer missing score"))?;
            let confidence = obj
                .get("confidence")
                .and_then(Value::as_f64)
                .filter(|x| x.is_finite())
                .ok_or_else(|| ResearchError::config("score answer missing confidence"))?;
            let probabilities = parse_ordered_probs(
                obj.get("probabilities").unwrap_or(&Value::Null),
                &target.qid,
            )?;
            // Ties resolve to the lowest level (strict > matches Python max).
            let mut best_level = 0usize;
            let mut best_prob = f64::NEG_INFINITY;
            for level in 0..probabilities.len() {
                let key = level.to_string();
                let &prob = probabilities.get(&key).ok_or_else(|| {
                    ResearchError::config(format!("score probabilities missing level {key:?}"))
                })?;
                if prob > best_prob {
                    best_prob = prob;
                    best_level = level;
                }
            }
            Ok(SuiteOutcome {
                suite: suite.to_owned(),
                case: case.name.clone(),
                difficulty: case.difficulty.clone(),
                qid: target.qid.clone(),
                kind: target.kind.clone(),
                expected: target.expected.clone(),
                got: Gold::Score(best_level),
                correct: best_level == *expected_level,
                confidence,
                probabilities,
                p_true: None,
                score_value: Some(score_val),
                within_tolerance: Some(best_level.abs_diff(*expected_level) <= target.tolerance),
            })
        }
        _ => Err(ResearchError::config(format!(
            "answer for {:?} does not match {:?}",
            target.qid, target.kind
        ))),
    }
}

/// Score a noul ranking specification against a case's answer map.
pub fn score_ranking(
    suite: &str,
    case: &SuiteCase,
    ranking: &SuiteRanking,
    answers: &Map<String, Value>,
) -> Result<SuiteRankOutcome> {
    let mut probabilities = OrderedMap::with_capacity(ranking.question_ids.len());
    for qid in &ranking.question_ids {
        let answer = answers.get(qid).ok_or_else(|| {
            ResearchError::config(format!("ranked question {qid:?} missing from answers"))
        })?;
        if answer.get("type").and_then(Value::as_str) != Some("noul") {
            return Err(ResearchError::config(format!(
                "ranked question {qid:?} did not return a noul answer"
            )));
        }
        let p_true = answer
            .get("noul")
            .and_then(Value::as_f64)
            .filter(|x| x.is_finite())
            .ok_or_else(|| {
                ResearchError::config(format!("ranked question {qid:?} missing numeric noul"))
            })?;
        probabilities.insert(qid.clone(), p_true);
    }

    let mut order_indices: Vec<usize> = (0..ranking.question_ids.len()).collect();
    order_indices.sort_by(|&a, &b| {
        let pa = probabilities[ranking.question_ids[a].as_str()];
        let pb = probabilities[ranking.question_ids[b].as_str()];
        pb.total_cmp(&pa).then_with(|| a.cmp(&b))
    });
    let predicted_order: Vec<String> = order_indices
        .into_iter()
        .map(|idx| ranking.question_ids[idx].clone())
        .collect();

    let expected_set: HashSet<&str> = ranking.expected_order.iter().map(String::as_str).collect();
    let rest: Vec<&str> = ranking
        .question_ids
        .iter()
        .map(String::as_str)
        .filter(|qid| !expected_set.contains(qid))
        .collect();

    let mut pairs: Vec<(&str, &str)> = Vec::new();
    for (index, better) in ranking.expected_order.iter().enumerate() {
        for worse in &ranking.expected_order[index + 1..] {
            pairs.push((better.as_str(), worse.as_str()));
        }
        for &worse in &rest {
            pairs.push((better.as_str(), worse));
        }
    }
    let concordant_pairs = pairs
        .iter()
        .filter(|&&(better, worse)| probabilities[better] > probabilities[worse])
        .count();

    Ok(SuiteRankOutcome {
        suite: suite.to_owned(),
        case: case.name.clone(),
        difficulty: case.difficulty.clone(),
        name: ranking.name.clone(),
        expected_order: ranking.expected_order.clone(),
        predicted_order: predicted_order.clone(),
        top1_hit: predicted_order.first() == ranking.expected_order.first(),
        concordant_pairs,
        total_pairs: pairs.len(),
        probabilities,
    })
}

fn ratio(numerator: f64, denominator: f64) -> Option<f64> {
    (denominator != 0.0).then_some(numerator / denominator)
}

fn mean_opt(values: &[f64]) -> Option<f64> {
    (!values.is_empty()).then(|| neumaier_sum(values.iter().copied()) / values.len() as f64)
}

/// Compute `{n, median_ms, p95_ms}` matching `run_usecase_suites.py::latency_summary`.
pub fn suite_latency_summary(values: &[f64]) -> Value {
    if values.is_empty() {
        return json!({"n": 0, "median_ms": Value::Null, "p95_ms": Value::Null});
    }
    let mut ordered = values.to_vec();
    ordered.sort_by(f64::total_cmp);
    let mid = ordered.len() / 2;
    let median_ms = if ordered.len() % 2 == 1 {
        ordered[mid]
    } else {
        (ordered[mid - 1] + ordered[mid]) / 2.0
    };
    let position = (ordered.len() - 1) as f64 * 0.95;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    let p95_ms = ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower as f64);
    json!({
        "n": ordered.len(),
        "median_ms": median_ms,
        "p95_ms": p95_ms,
    })
}

/// Compute the 5-bin reliability table matching `run_usecase_suites.py::reliability_table`.
pub fn reliability_table(outcomes: &[SuiteOutcome]) -> Vec<Value> {
    let mut table = Vec::with_capacity(RELIABILITY_BINS);
    for index in 0..RELIABILITY_BINS {
        let low = index as f64 / RELIABILITY_BINS as f64;
        let high = (index + 1) as f64 / RELIABILITY_BINS as f64;
        let members: Vec<&SuiteOutcome> = outcomes
            .iter()
            .filter(|outcome| {
                let bucket = ((outcome.confidence * RELIABILITY_BINS as f64).trunc() as isize)
                    .min((RELIABILITY_BINS - 1) as isize);
                bucket == index as isize
            })
            .collect();
        let correct_count = members.iter().filter(|m| m.correct).count();
        let confs: Vec<f64> = members.iter().map(|m| m.confidence).collect();
        table.push(json!({
            "bin": format!("{low:.1}-{high:.1}"),
            "count": members.len(),
            "accuracy": ratio(correct_count as f64, members.len() as f64),
            "mean_confidence": mean_opt(&confs),
        }));
    }
    table
}

/// Majority-class gold baseline per question kind matching `run_usecase_suites.py`.
pub fn majority_baseline(outcomes: &[SuiteOutcome]) -> Value {
    let mut result = Map::new();
    let mut matched = 0usize;
    for kind in QUESTION_KINDS {
        let golds: Vec<&Gold> = outcomes
            .iter()
            .filter(|o| o.kind == kind)
            .map(|o| &o.expected)
            .collect();
        if golds.is_empty() {
            result.insert(kind.to_owned(), Value::Null);
            continue;
        }
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        for gold in &golds {
            let encoded = serde_json::to_string(gold).unwrap_or_default();
            *counts.entry(encoded).or_insert(0) += 1;
        }
        // Highest count; ties resolve to lexicographically smallest JSON-encoded label.
        let (best_key, best_count) = counts
            .iter()
            .min_by(|(ka, ca), (kb, cb)| cb.cmp(ca).then_with(|| ka.cmp(kb)))
            .map(|(k, &c)| (k.clone(), c))
            .unwrap();
        matched += best_count;
        let label: Value = serde_json::from_str(&best_key).unwrap_or(Value::Null);
        result.insert(
            kind.to_owned(),
            json!({
                "label": label,
                "n": golds.len(),
                "accuracy": best_count as f64 / golds.len() as f64,
            }),
        );
    }
    result.insert(
        "combined_accuracy".to_owned(),
        json!(ratio(matched as f64, outcomes.len() as f64)),
    );
    Value::Object(result)
}

fn selective_prediction_block(outcomes: &[SuiteOutcome]) -> Result<Value> {
    if outcomes.is_empty() {
        return Ok(json!({
            "ece": Value::Null,
            "equal_mass_ece": Value::Null,
            "brier_toplabel": Value::Null,
            "aurc_confidence": Value::Null,
            "aurc_probability_margin": Value::Null,
            "aurc_entropy_concentration": Value::Null,
            "mean_margin_on_correct": Value::Null,
            "mean_margin_on_incorrect": Value::Null,
            "mean_normalized_entropy_on_correct": Value::Null,
            "mean_normalized_entropy_on_incorrect": Value::Null,
        }));
    }
    let confidences: Vec<f64> = outcomes.iter().map(|item| item.confidence).collect();
    let corrects: Vec<bool> = outcomes.iter().map(|item| item.correct).collect();
    let mut margins = Vec::with_capacity(outcomes.len());
    let mut entropies = Vec::with_capacity(outcomes.len());
    let mut concentrations = Vec::with_capacity(outcomes.len());
    for item in outcomes {
        let vals: Vec<f64> = item.probabilities.values().copied().collect();
        margins.push(probability_margin(&vals)?);
        entropies.push(normalized_entropy(&vals)?);
        concentrations.push(entropy_concentration(&vals)?);
    }
    let margins_correct: Vec<f64> = margins
        .iter()
        .zip(outcomes.iter())
        .filter_map(|(&m, o)| o.correct.then_some(m))
        .collect();
    let margins_incorrect: Vec<f64> = margins
        .iter()
        .zip(outcomes.iter())
        .filter_map(|(&m, o)| (!o.correct).then_some(m))
        .collect();
    let ent_correct: Vec<f64> = entropies
        .iter()
        .zip(outcomes.iter())
        .filter_map(|(&e, o)| o.correct.then_some(e))
        .collect();
    let ent_incorrect: Vec<f64> = entropies
        .iter()
        .zip(outcomes.iter())
        .filter_map(|(&e, o)| (!o.correct).then_some(e))
        .collect();

    Ok(json!({
        "ece": expected_calibration_error(&confidences, &corrects, RELIABILITY_BINS, false)?,
        "equal_mass_ece": expected_calibration_error(&confidences, &corrects, RELIABILITY_BINS, true)?,
        "brier_toplabel": brier_toplabel(&confidences, &corrects)?,
        "aurc_confidence": area_under_risk_coverage(&confidences, &corrects)?,
        "aurc_probability_margin": area_under_risk_coverage(&margins, &corrects)?,
        "aurc_entropy_concentration": area_under_risk_coverage(&concentrations, &corrects)?,
        "mean_margin_on_correct": mean_opt(&margins_correct),
        "mean_margin_on_incorrect": mean_opt(&margins_incorrect),
        "mean_normalized_entropy_on_correct": mean_opt(&ent_correct),
        "mean_normalized_entropy_on_incorrect": mean_opt(&ent_incorrect),
    }))
}

/// Compute the full metric block (`choice`, `noul`, `score`, `ranking`, `confidence`,
/// `selective_prediction`, `reliability`, `majority_baseline`).
pub fn metric_block(outcomes: &[SuiteOutcome], rankings: &[SuiteRankOutcome]) -> Result<Value> {
    let choice: Vec<&SuiteOutcome> = outcomes.iter().filter(|o| o.kind == "choice").collect();
    let noul: Vec<&SuiteOutcome> = outcomes.iter().filter(|o| o.kind == "noul").collect();
    let score: Vec<&SuiteOutcome> = outcomes.iter().filter(|o| o.kind == "score").collect();

    let noul_brier_vals: Vec<f64> = noul
        .iter()
        .map(|item| {
            let p = item.p_true.unwrap_or(0.0);
            let y = if item.expected == Gold::Noul(true) {
                1.0
            } else {
                0.0
            };
            (p - y).powi(2)
        })
        .collect();
    let true_p: Vec<f64> = noul
        .iter()
        .filter(|item| item.expected == Gold::Noul(true))
        .map(|item| item.p_true.unwrap_or(0.0))
        .collect();
    let false_p: Vec<f64> = noul
        .iter()
        .filter(|item| item.expected == Gold::Noul(false))
        .map(|item| item.p_true.unwrap_or(0.0))
        .collect();

    let score_within_tol = score
        .iter()
        .filter(|item| item.within_tolerance == Some(true))
        .count();
    let score_mae_vals: Vec<f64> = score
        .iter()
        .map(|item| {
            let expected = match item.expected {
                Gold::Score(lvl) => lvl as f64,
                _ => 0.0,
            };
            (item.score_value.unwrap_or(0.0) - expected).abs()
        })
        .collect();

    let pairs: usize = rankings.iter().map(|r| r.total_pairs).sum();
    let concordant: usize = rankings.iter().map(|r| r.concordant_pairs).sum();
    let top1_hits = rankings.iter().filter(|r| r.top1_hit).count();

    let correct_total = outcomes.iter().filter(|o| o.correct).count();
    let choice_correct = choice.iter().filter(|o| o.correct).count();
    let noul_correct = noul.iter().filter(|o| o.correct).count();
    let score_exact = score.iter().filter(|o| o.correct).count();

    let conf_correct: Vec<f64> = outcomes
        .iter()
        .filter(|o| o.correct)
        .map(|o| o.confidence)
        .collect();
    let conf_incorrect: Vec<f64> = outcomes
        .iter()
        .filter(|o| !o.correct)
        .map(|o| o.confidence)
        .collect();

    Ok(json!({
        "questions": outcomes.len(),
        "correct": correct_total,
        "accuracy": ratio(correct_total as f64, outcomes.len() as f64),
        "choice": {
            "n": choice.len(),
            "correct": choice_correct,
            "accuracy": ratio(choice_correct as f64, choice.len() as f64),
        },
        "noul": {
            "n": noul.len(),
            "correct": noul_correct,
            "accuracy": ratio(noul_correct as f64, noul.len() as f64),
            "brier": mean_opt(&noul_brier_vals),
            "mean_p_true_on_true_targets": mean_opt(&true_p),
            "mean_p_true_on_false_targets": mean_opt(&false_p),
        },
        "score": {
            "n": score.len(),
            "exact": score_exact,
            "exact_accuracy": ratio(score_exact as f64, score.len() as f64),
            "within_tolerance": score_within_tol,
            "within_tolerance_accuracy": ratio(score_within_tol as f64, score.len() as f64),
            "mean_absolute_error": mean_opt(&score_mae_vals),
        },
        "ranking": {
            "n": rankings.len(),
            "top1_hits": top1_hits,
            "top1_accuracy": ratio(top1_hits as f64, rankings.len() as f64),
            "pairs": pairs,
            "concordant_pairs": concordant,
            "pairwise_agreement": ratio(concordant as f64, pairs as f64),
        },
        "confidence": {
            "mean_on_correct": mean_opt(&conf_correct),
            "mean_on_incorrect": mean_opt(&conf_incorrect),
        },
        "selective_prediction": selective_prediction_block(outcomes)?,
        "reliability": reliability_table(outcomes),
        "majority_baseline": majority_baseline(outcomes),
    }))
}

/// Build the complete `summary.json` document matching `run_usecase_suites.py::build_summary`.
pub fn build_suite_summary(
    suites: &[Suite],
    outcomes: &[SuiteOutcome],
    rankings: &[SuiteRankOutcome],
    errors: &[Value],
    latencies: &[f64],
    generated_tokens: u64,
    input_tokens: u64,
) -> Result<Value> {
    let suite_rows: Vec<Value> = suites
        .iter()
        .map(|suite| {
            let question_count: usize = suite.cases.iter().map(|c| c.targets.len()).sum();
            json!({
                "suite": suite.slug,
                "family": suite.family,
                "source": suite.source,
                "description": suite.description,
                "path": suite.path.display().to_string(),
                "sha256": suite.sha256,
                "cases": suite.cases.len(),
                "questions": question_count,
            })
        })
        .collect();
    let total_cases: usize = suites.iter().map(|s| s.cases.len()).sum();

    let mut by_suite = Map::new();
    for suite in suites {
        let suite_outcomes: Vec<SuiteOutcome> = outcomes
            .iter()
            .filter(|o| o.suite == suite.slug)
            .cloned()
            .collect();
        let suite_rankings: Vec<SuiteRankOutcome> = rankings
            .iter()
            .filter(|r| r.suite == suite.slug)
            .cloned()
            .collect();
        by_suite.insert(
            suite.slug.clone(),
            metric_block(&suite_outcomes, &suite_rankings)?,
        );
    }

    let mut by_difficulty = Map::new();
    for difficulty in DIFFICULTIES {
        let diff_outcomes: Vec<SuiteOutcome> = outcomes
            .iter()
            .filter(|o| o.difficulty == difficulty)
            .cloned()
            .collect();
        let diff_rankings: Vec<SuiteRankOutcome> = rankings
            .iter()
            .filter(|r| r.difficulty == difficulty)
            .cloned()
            .collect();
        by_difficulty.insert(
            difficulty.to_owned(),
            metric_block(&diff_outcomes, &diff_rankings)?,
        );
    }

    let failed_questions: Vec<Value> = outcomes
        .iter()
        .filter(|o| !o.correct)
        .map(SuiteOutcome::as_row)
        .collect();
    let failed_rankings: Vec<Value> = rankings
        .iter()
        .filter(|r| !r.top1_hit || r.concordant_pairs != r.total_pairs)
        .map(SuiteRankOutcome::as_row)
        .collect();

    Ok(json!({
        "suites": suite_rows,
        "totals": {
            "suites": suites.len(),
            "cases": total_cases,
            "errored_cases": errors.len(),
            "scored_questions": outcomes.len(),
            "rankings": rankings.len(),
            "generated_tokens": generated_tokens,
            "input_tokens": input_tokens,
        },
        "request_latency_ms": suite_latency_summary(latencies),
        "overall": metric_block(outcomes, rankings)?,
        "by_suite": Value::Object(by_suite),
        "by_difficulty": Value::Object(by_difficulty),
        "failed_questions": failed_questions,
        "failed_rankings": failed_rankings,
        "errored_cases": errors,
        "limitation": SUITE_LIMITATION,
    }))
}

/// Options for `run_usecase_suites`.
#[derive(Clone, Debug)]
pub struct UseCaseSuitesOptions {
    pub suites: Vec<PathBuf>,
    pub out: PathBuf,
    pub worker: Option<PathBuf>,
    pub manifest: PathBuf,
    pub model_path: PathBuf,
    pub shard: Option<PathBuf>,
    pub batch_size: usize,
    pub no_share_prefix: bool,
    pub batched: bool,
    pub batched_context: usize,
    pub extra_log: Option<PathBuf>,
    pub threads: usize,
    pub gpu: bool,
    pub allow_cpu: bool,
    pub allow_gpu: bool,
}

impl Default for UseCaseSuitesOptions {
    fn default() -> Self {
        let defaults = NativeConfig::default();
        Self {
            suites: Vec::new(),
            out: PathBuf::from("outputs/usecase-suites"),
            worker: None,
            manifest: defaults.manifest,
            model_path: defaults.model,
            shard: None,
            batch_size: defaults.batch_size,
            no_share_prefix: false,
            batched: false,
            batched_context: defaults.batched_context,
            extra_log: None,
            threads: NativeConfig::DEFAULT_THREADS,
            gpu: false,
            allow_cpu: false,
            allow_gpu: false,
        }
    }
}

fn resolve_worker_path(config: &NativeConfig) -> Result<PathBuf> {
    if let Some(worker) = &config.worker {
        return Ok(worker.clone());
    }
    let manifest_abs = config.manifest.canonicalize().map_err(|err| {
        ResearchError::config(format!(
            "cannot resolve manifest {}: {err}",
            config.manifest.display()
        ))
    })?;
    let manifest_val = native::read(&manifest_abs)?;
    let raw_exec = manifest_val
        .get("executable")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| ResearchError::config("worker manifest missing executable field"))?;
    let exec_path = Path::new(raw_exec);
    if exec_path.is_absolute() {
        Ok(exec_path.to_path_buf())
    } else {
        Ok(manifest_abs
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(exec_path))
    }
}

/// Execute use-case suites with a caller-supplied [`NativeConfig`] (usable offline with CPU fixture workers).
pub async fn run_usecase_suites_with_config(
    options: &UseCaseSuitesOptions,
    config: NativeConfig,
) -> Result<Value> {
    if let Some(parent) = options.out.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(&options.out).map_err(|err| {
        if err.kind() == io::ErrorKind::AlreadyExists {
            ResearchError::config(format!(
                "output directory already exists: {}",
                options.out.display()
            ))
        } else {
            ResearchError::Io(err)
        }
    })?;

    let mut manifest = Map::new();
    manifest.insert("state".to_owned(), Value::String("starting".to_owned()));
    manifest.insert("started_unix".to_owned(), json!(unix_now()));

    let observations_path = options.out.join("observations.jsonl");
    let run_json_path = options.out.join("run.json");
    let mut log_dests = vec![options.out.join("native-worker.log")];
    if let Some(extra) = &options.extra_log {
        log_dests.push(extra.clone());
    }
    let log_start = snapshot_log_offset(&config.log);

    let outcome: Result<Value> = async {
        // Validate and hash every suite before touching the model.
        let suites = load_suites(&options.suites)?;
        let suite_entries: Vec<Value> = suites
            .iter()
            .map(|suite| {
                json!({
                    "suite": suite.slug,
                    "path": suite.path.display().to_string(),
                    "sha256": suite.sha256,
                    "cases": suite.cases.len(),
                })
            })
            .collect();
        let total_cases: usize = suites.iter().map(|s| s.cases.len()).sum();
        let total_questions: usize = suites
            .iter()
            .flat_map(|s| s.cases.iter())
            .map(|c| c.targets.len())
            .sum();

        manifest.insert("suites".to_owned(), Value::Array(suite_entries));
        manifest.insert("cases".to_owned(), json!(total_cases));
        manifest.insert("questions".to_owned(), json!(total_questions));
        manifest.insert("batched".to_owned(), json!(config.batched));
        manifest.insert(
            "batched_context".to_owned(),
            json!(if config.batched {
                config.batched_context
            } else {
                0
            }),
        );
        manifest.insert("batch_size".to_owned(), json!(config.batch_size));
        manifest.insert("share_prefix".to_owned(), json!(config.share_prefix));

        let worker_path = resolve_worker_path(&config)?;
        manifest.insert(
            "worker_sha256".to_owned(),
            Value::String(sha256_file(&worker_path)?),
        );
        manifest.insert(
            "build_manifest_sha256".to_owned(),
            Value::String(sha256_file(&config.manifest)?),
        );
        manifest.insert(
            "model_sha256".to_owned(),
            Value::String(sha256_file(&config.model)?),
        );
        if let Some(shard) = &config.shard {
            manifest.insert(
                "shard_path".to_owned(),
                Value::String(shard.display().to_string()),
            );
            manifest.insert(
                "shard_sha256".to_owned(),
                Value::String(sha256_file(shard)?),
            );
        }
        manifest.insert("commit".to_owned(), json!(git_commit()));
        write_json_pretty(&run_json_path, &Value::Object(manifest.clone()))?;

        let started = Instant::now();
        let engine = Engine::start(config.clone()).await?;
        let profile = engine.profile().clone();
        let model_id = profile
            .get("model_id")
            .and_then(Value::as_str)
            .ok_or_else(|| ResearchError::config("engine profile missing model_id"))?
            .to_owned();
        manifest.insert("model_id".to_owned(), Value::String(model_id.clone()));
        manifest.insert(
            "model_name".to_owned(),
            profile.get("model_name").cloned().unwrap_or(Value::Null),
        );
        manifest.insert(
            "startup_seconds".to_owned(),
            json!(started.elapsed().as_secs_f64()),
        );
        manifest.insert("state".to_owned(), Value::String("running".to_owned()));
        manifest.insert("worker_pid".to_owned(), json!(engine.worker_pid().await));
        write_json_pretty(&run_json_path, &Value::Object(manifest.clone()))?;

        let mut outcomes: Vec<SuiteOutcome> = Vec::new();
        let mut rankings: Vec<SuiteRankOutcome> = Vec::new();
        let mut errors: Vec<Value> = Vec::new();
        let mut latencies: Vec<f64> = Vec::new();
        let mut generated_tokens: u64 = 0;
        let mut input_tokens: u64 = 0;
        let mut index: usize = 0;

        let eval_result: Result<()> = async {
            for suite in &suites {
                for case in &suite.cases {
                    let req_started = Instant::now();
                    let mut req_val = case.request.clone();
                    if let Some(obj) = req_val.as_object_mut() {
                        obj.insert("model".to_owned(), Value::String(model_id.clone()));
                    }
                    let decision = engine
                        .decide(
                            req_val.clone(),
                            Options {
                                diagnostics: true,
                                probe: false,
                            },
                        )
                        .await;
                    let elapsed_ms = req_started.elapsed().as_secs_f64() * 1000.0;
                    let mut record = Map::new();
                    record.insert("index".to_owned(), json!(index));
                    record.insert("suite".to_owned(), Value::String(suite.slug.clone()));
                    record.insert("case".to_owned(), Value::String(case.name.clone()));
                    record.insert(
                        "difficulty".to_owned(),
                        Value::String(case.difficulty.clone()),
                    );
                    record.insert(
                        "rationale".to_owned(),
                        Value::String(case.rationale.clone()),
                    );
                    record.insert("request".to_owned(), req_val);
                    record.insert("latency_ms".to_owned(), json!(elapsed_ms));
                    index += 1;

                    match decision {
                        Err(err) => {
                            let failure = format!("{}: {}", err.code, err.message);
                            record.insert("status".to_owned(), Value::String("error".to_owned()));
                            record.insert("error".to_owned(), Value::String(failure.clone()));
                            errors.push(json!({
                                "suite": suite.slug,
                                "case": case.name,
                                "difficulty": case.difficulty,
                                "error": failure,
                            }));
                        }
                        Ok(response) => {
                            latencies.push(elapsed_ms);
                            let out_toks = response
                                .get("usage")
                                .and_then(|u| u.get("output_tokens"))
                                .and_then(Value::as_u64)
                                .ok_or_else(|| {
                                    ResearchError::config("response missing usage.output_tokens")
                                })?;
                            let in_toks = response
                                .get("usage")
                                .and_then(|u| u.get("input_tokens"))
                                .and_then(Value::as_u64)
                                .ok_or_else(|| {
                                    ResearchError::config("response missing usage.input_tokens")
                                })?;
                            generated_tokens =
                                generated_tokens.checked_add(out_toks).ok_or_else(|| {
                                    ResearchError::config("generated_tokens overflow")
                                })?;
                            input_tokens = input_tokens
                                .checked_add(in_toks)
                                .ok_or_else(|| ResearchError::config("input_tokens overflow"))?;

                            let answers = response
                                .get("answers")
                                .and_then(Value::as_object)
                                .ok_or_else(|| {
                                    ResearchError::config("response missing answers object")
                                })?;
                            let mut case_outcomes = Vec::with_capacity(case.targets.len());
                            for target in &case.targets {
                                let ans = answers.get(&target.qid).ok_or_else(|| {
                                    ResearchError::config(format!(
                                        "missing answer for question {:?}",
                                        target.qid
                                    ))
                                })?;
                                case_outcomes.push(score_answer(&suite.slug, case, target, ans)?);
                            }
                            let mut case_rankings = Vec::with_capacity(case.rankings.len());
                            for ranking in &case.rankings {
                                case_rankings.push(score_ranking(
                                    &suite.slug,
                                    case,
                                    ranking,
                                    answers,
                                )?);
                            }
                            let outcome_rows: Vec<Value> =
                                case_outcomes.iter().map(SuiteOutcome::as_row).collect();
                            let ranking_rows: Vec<Value> =
                                case_rankings.iter().map(SuiteRankOutcome::as_row).collect();
                            outcomes.extend(case_outcomes);
                            rankings.extend(case_rankings);

                            record.insert("status".to_owned(), Value::String("ok".to_owned()));
                            record.insert("response".to_owned(), response);
                            record.insert("outcomes".to_owned(), Value::Array(outcome_rows));
                            record.insert("rankings".to_owned(), Value::Array(ranking_rows));
                        }
                    }

                    let mut stream = OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(&observations_path)?;
                    let line = serde_json::to_string(&Value::Object(record))
                        .map_err(|err| ResearchError::config(format!("JSON error: {err}")))?;
                    writeln!(stream, "{line}")?;
                }
                println!("SUITE_COMPLETE {}", suite.slug);
            }
            Ok(())
        }
        .await;
        engine.close().await;
        eval_result?;

        if generated_tokens != 0 {
            return Err(ResearchError::config("the API reported generated tokens"));
        }

        let summary = build_suite_summary(
            &suites,
            &outcomes,
            &rankings,
            &errors,
            &latencies,
            generated_tokens,
            input_tokens,
        )?;
        write_json_pretty(&options.out.join("summary.json"), &summary)?;
        manifest.insert("state".to_owned(), Value::String("complete".to_owned()));
        manifest.insert("errored_cases".to_owned(), json!(errors.len()));
        let acc_display = match summary["overall"]["accuracy"].as_f64() {
            Some(acc) => format!("{:.4}", (acc * 10_000.0).round() / 10_000.0),
            None => "None".to_owned(),
        };
        println!(
            "USECASE_RUN_COMPLETE questions={} accuracy={acc_display} errored_cases={}",
            outcomes.len(),
            errors.len()
        );
        Ok(summary)
    }
    .await;

    let tail = sync_worker_log_slice(&config.log, log_start, &log_dests);
    if let Err(ref err) = outcome {
        manifest.insert("state".to_owned(), Value::String("failed".to_owned()));
        manifest.insert("error".to_owned(), Value::String(err.to_string()));
        let _ = write_json_pretty(&options.out.join("native-stderr-tail.json"), &json!(tail));
        println!("USECASE_RUN_FAILED {err}");
    }
    manifest.insert("finished_unix".to_owned(), json!(unix_now()));
    let _ = write_json_pretty(&run_json_path, &Value::Object(manifest));
    outcome
}

/// Entry point for `sidepull research run-usecase-suites`.
pub async fn run_usecase_suites(options: &UseCaseSuitesOptions) -> Result<Value> {
    if options.gpu && !options.allow_gpu {
        return Err(ResearchError::config(gpu_consent_hint(
            "--gpu requires --allow-gpu",
        )));
    }
    if options.suites.is_empty() {
        return Err(ResearchError::config(
            "at least one --suites path is required",
        ));
    }
    benchmark_preflight(
        "research run-usecase-suites",
        &options.model_path,
        options.threads,
        options.allow_cpu,
        options.allow_gpu,
        "Run and score all cases in the selected suites once",
    )?;
    let config = NativeConfig {
        manifest: options.manifest.clone(),
        worker: options.worker.clone(),
        model: options.model_path.clone(),
        shard: options.shard.clone(),
        gpu: options.allow_gpu,
        threads: options.threads,
        batch_size: options.batch_size,
        ubatch_size: options.batch_size,
        share_prefix: !options.no_share_prefix,
        batched: options.batched,
        batched_context: options.batched_context,
        log: PathBuf::from(CANONICAL_WORKER_LOG),
        ..NativeConfig::default()
    };
    run_usecase_suites_with_config(options, config).await
}
