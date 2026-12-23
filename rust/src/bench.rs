//! Snapshot, gateway harness, and micro-deliberation benchmark drivers.
//!
//! Faithful pure-Rust port of:
//! - `scripts/unridden/bench_snapshots.py`
//! - `scripts/unridden/bench_harness.py` (HTTP driver behind `#[cfg(feature = "server")]`)
//! - `scripts/unridden/benchmark_micro_deliberation.py`
//!
//! Pure offline statistics, PRNG resampling, arm summaries, and `--dry-run` /
//! native snapshot-worker drivers live in the default crate with zero HTTP,
//! `axum`, or `hyper` dependencies so lean `--features cli` stays clean. The
//! HTTP/UDS gateway driver (`bench_harness`) is gated behind
//! `#[cfg(feature = "server")]` and reuses `crate::validate::HttpClient`.

use crate::{
    NativeConfig,
    gate::{GateAnswer, GateError, GateQuestion, OrderedMap},
    mapping::neumaier_sum,
    research::{
        CANONICAL_WORKER_LOG, FULL_PROFILE, QUALIFY_ANSWER_PREFIX, QualifyQuestion, ResearchError,
        SPLIT_PROFILE, SnapshotWorkerClient, Suite, SuiteCase, TempDirGuard, benchmark_preflight,
        extract_label_logits, load_suites, qualify_context_messages, qualify_decision_messages,
        score_answer, utc_timestamp_compact, write_json_pretty,
    },
    snapshots::{
        SnapshotConfig, Snapshots,
        deliberation::{
            ContinuationMode, DeliberationBackend, DeliberationConfig, DeliberationError,
            DeliberationMode, plan_two_stage_questions, run_two_stage_deliberation,
        },
    },
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fmt, fs,
    future::Future,
    io,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

#[cfg(feature = "server")]
use crate::{
    harness::SESSION_COOKIE,
    semif::parse_strict_json,
    validate::{HttpClient, ValidateError},
};
#[cfg(feature = "server")]
use sha2::{Digest, Sha256};

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

/// Benchmark driver error distinguishing configuration/guard errors (exit 2)
/// from runtime invariant or parity failures (exit 1).
#[derive(Debug)]
pub enum BenchError {
    /// Invalid CLI arguments, missing consent, invalid input, or empty data (exit 2).
    Config(String),
    /// A runtime benchmark assertion or parity check failed (exit 1).
    Failed(String),
    /// Underlying filesystem I/O error (exit 2).
    Io(io::Error),
}

impl BenchError {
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

impl fmt::Display for BenchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(msg) | Self::Failed(msg) => f.write_str(msg),
            Self::Io(err) => fmt::Display::fmt(err, f),
        }
    }
}

impl std::error::Error for BenchError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for BenchError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<ResearchError> for BenchError {
    fn from(err: ResearchError) -> Self {
        match err {
            ResearchError::Config(msg) => Self::Config(msg),
            ResearchError::Failed(msg) => Self::Failed(msg),
            ResearchError::Io(io_err) => Self::Io(io_err),
        }
    }
}

impl From<DeliberationError> for BenchError {
    fn from(err: DeliberationError) -> Self {
        match err {
            DeliberationError::Invalid(msg) => Self::Config(msg),
            DeliberationError::FollowupUnsupported(msg) | DeliberationError::Backend(msg) => {
                Self::Failed(msg)
            }
        }
    }
}

impl From<GateError> for BenchError {
    fn from(err: GateError) -> Self {
        Self::Config(err.to_string())
    }
}

impl From<crate::Error> for BenchError {
    fn from(err: crate::Error) -> Self {
        Self::Failed(err.to_string())
    }
}

#[cfg(feature = "server")]
impl From<ValidateError> for BenchError {
    fn from(err: ValidateError) -> Self {
        match err {
            ValidateError::Config(msg) => Self::Config(msg),
            ValidateError::CheckFailed(msg) => Self::Failed(msg),
        }
    }
}

pub type Result<T> = std::result::Result<T, BenchError>;

// ---------------------------------------------------------------------------
// Python-exact MT19937 PRNG & exact decimal rounding helpers
// ---------------------------------------------------------------------------

const MT_N: usize = 624;
const MT_M: usize = 397;
const MT_MATRIX_A: u32 = 0x9908_b0df;
const MT_UPPER_MASK: u32 = 0x8000_0000;
const MT_LOWER_MASK: u32 = 0x7fff_ffff;

/// Pure-Rust Mersenne Twister (`MT19937`) matching CPython's `random.Random`.
///
/// Reproduces CPython integer seeding (`init_by_array` over `abs(seed)` in
/// little-endian 32-bit words), 53-bit `random()`, `getrandbits`, `_randbelow`,
/// `choice`, `choices`, and Fisher-Yates `shuffle` bit-for-bit.
#[derive(Clone, Debug)]
pub struct PythonRandom {
    mt: [u32; MT_N],
    index: usize,
}

impl PythonRandom {
    /// Seed from a nonnegative 64-bit integer, matching `random.Random(seed)`.
    pub fn new(seed: u64) -> Self {
        let mut key = Vec::with_capacity(2);
        let mut v = seed;
        loop {
            key.push((v & 0xffff_ffff) as u32);
            v >>= 32;
            if v == 0 {
                break;
            }
        }
        Self::from_key_words(&key)
    }

    /// Seed from a signed 64-bit integer, matching `random.Random(seed)` (`abs(seed)`).
    pub fn from_i64(seed: i64) -> Self {
        Self::new(seed.unsigned_abs())
    }

    fn from_key_words(key: &[u32]) -> Self {
        let mut rng = Self {
            mt: [0u32; MT_N],
            index: MT_N,
        };
        rng.init_genrand(19_650_218);
        let mut i = 1usize;
        let mut j = 0usize;
        let mut k = MT_N.max(key.len());
        while k > 0 {
            let prev = rng.mt[i - 1];
            rng.mt[i] = (rng.mt[i] ^ ((prev ^ (prev >> 30)).wrapping_mul(1_664_525)))
                .wrapping_add(key[j])
                .wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= MT_N {
                rng.mt[0] = rng.mt[MT_N - 1];
                i = 1;
            }
            if j >= key.len() {
                j = 0;
            }
            k -= 1;
        }
        for _ in 0..(MT_N - 1) {
            let prev = rng.mt[i - 1];
            rng.mt[i] = (rng.mt[i] ^ ((prev ^ (prev >> 30)).wrapping_mul(1_566_083_941)))
                .wrapping_sub(i as u32);
            i += 1;
            if i >= MT_N {
                rng.mt[0] = rng.mt[MT_N - 1];
                i = 1;
            }
        }
        rng.mt[0] = MT_UPPER_MASK;
        rng
    }

    fn init_genrand(&mut self, seed: u32) {
        self.mt[0] = seed;
        for i in 1..MT_N {
            let prev = self.mt[i - 1];
            self.mt[i] = 1_812_433_253_u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(i as u32);
        }
        self.index = MT_N;
    }

    fn twist(&mut self) {
        const MAG01: [u32; 2] = [0, MT_MATRIX_A];
        for kk in 0..(MT_N - MT_M) {
            let y = (self.mt[kk] & MT_UPPER_MASK) | (self.mt[kk + 1] & MT_LOWER_MASK);
            self.mt[kk] = self.mt[kk + MT_M] ^ (y >> 1) ^ MAG01[(y & 1) as usize];
        }
        for kk in (MT_N - MT_M)..(MT_N - 1) {
            let y = (self.mt[kk] & MT_UPPER_MASK) | (self.mt[kk + 1] & MT_LOWER_MASK);
            self.mt[kk] = self.mt[kk + MT_M - MT_N] ^ (y >> 1) ^ MAG01[(y & 1) as usize];
        }
        let y = (self.mt[MT_N - 1] & MT_UPPER_MASK) | (self.mt[0] & MT_LOWER_MASK);
        self.mt[MT_N - 1] = self.mt[MT_M - 1] ^ (y >> 1) ^ MAG01[(y & 1) as usize];
        self.index = 0;
    }

    /// Generate the next raw 32-bit unsigned integer (`genrand_uint32`).
    pub fn next_u32(&mut self) -> u32 {
        if self.index >= MT_N {
            self.twist();
        }
        let mut y = self.mt[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    /// Match CPython `Random.getrandbits(k)` for `0 <= k <= 32`.
    pub fn getrandbits(&mut self, k: u32) -> u32 {
        debug_assert!(k <= 32);
        if k == 0 {
            0
        } else {
            self.next_u32() >> (32 - k)
        }
    }

    /// Match CPython `Random.random()` producing a 53-bit float in `[0.0, 1.0)`.
    pub fn random(&mut self) -> f64 {
        let a = self.next_u32() >> 5;
        let b = self.next_u32() >> 6;
        ((a as f64) * 67_108_864.0 + (b as f64)) * (1.0 / 9_007_199_254_740_992.0)
    }

    /// Match CPython `Random._randbelow_with_getrandbits(n)` for `0 < n <= u32::MAX`.
    pub fn randbelow(&mut self, n: usize) -> usize {
        assert!(
            n > 0 && n <= u32::MAX as usize,
            "randbelow bound out of range"
        );
        let k = usize::BITS - n.leading_zeros();
        loop {
            let r = self.getrandbits(k) as usize;
            if r < n {
                return r;
            }
        }
    }

    /// Match CPython unweighted `Random.choices(population, k=k)` index selection.
    pub fn choices_indices(&mut self, population_len: usize, k: usize) -> Vec<usize> {
        assert!(population_len > 0, "choices requires non-empty population");
        let n = population_len as f64;
        let mut out = Vec::with_capacity(k);
        for _ in 0..k {
            out.push((self.random() * n).floor() as usize);
        }
        out
    }

    /// Match CPython `Random.choice(seq)`.
    pub fn choice<'a, T>(&mut self, seq: &'a [T]) -> Option<&'a T> {
        if seq.is_empty() {
            None
        } else {
            let idx = self.randbelow(seq.len());
            Some(&seq[idx])
        }
    }

    /// Match CPython `Random.shuffle(x)` in-place Fisher-Yates shuffle.
    pub fn shuffle<T>(&mut self, seq: &mut [T]) {
        for i in (1..seq.len()).rev() {
            let j = self.randbelow(i + 1);
            seq.swap(i, j);
        }
    }
}

/// Exact decimal ties-to-even rounding matching Python `round(value, ndigits)`.
pub(crate) fn round_ties_even_digits(value: f64, ndigits: usize) -> f64 {
    if !value.is_finite() {
        return value;
    }
    let formatted = format!("{value:.ndigits$}");
    let parsed = formatted.parse::<f64>().unwrap_or(value);
    if parsed == 0.0 { 0.0 } else { parsed }
}

fn validate_finite_nonempty(values: &[f64], label: &str) -> Result<()> {
    if values.is_empty() {
        return Err(BenchError::config(format!("{label} must not be empty")));
    }
    if !values.iter().all(|v| v.is_finite()) {
        return Err(BenchError::config(format!(
            "{label} must contain only finite numbers"
        )));
    }
    Ok(())
}

/// Exact Python `statistics.fmean` using compensated summation.
pub fn fmean(values: &[f64]) -> Result<f64> {
    validate_finite_nonempty(values, "values")?;
    Ok(neumaier_sum(values.iter().copied()) / values.len() as f64)
}

/// Exact Python `statistics.median`.
pub fn median_ms(values: &[f64]) -> Result<f64> {
    validate_finite_nonempty(values, "values")?;
    let mut ordered = values.to_vec();
    ordered.sort_by(f64::total_cmp);
    let mid = ordered.len() / 2;
    if ordered.len() % 2 == 1 {
        Ok(ordered[mid])
    } else {
        Ok((ordered[mid - 1] + ordered[mid]) / 2.0)
    }
}

// ---------------------------------------------------------------------------
// 1. bench_snapshots (scripts/unridden/bench_snapshots.py)
// ---------------------------------------------------------------------------

pub const SNAPSHOT_BENCH_FILLER: &str = "The support log records one customer message per line, each with a time, a channel, and a short summary of what was asked or promised. ";
pub const SNAPSHOT_BENCH_QUESTION: &str = "QUESTION:\nChoose the single best option for the state.\n\nOPTIONS:\nA: billing - A payment or refund problem\nB: technical - A software defect\n\nReply with one option label only.";
pub const DEFAULT_SNAPSHOT_REPEATS: usize = 20;
pub const DEFAULT_SNAPSHOT_PREFIX_TOKENS: &[usize] = &[128, 512, 1024, 1800];

/// Nearest-index percentile with ties rounded to even, matching
/// `scripts/unridden/bench_snapshots.py::percentile`.
///
/// Distinct from [`interpolated_percentile`] used by `bench_harness`.
pub fn snapshot_percentile(values: &[f64], share: f64) -> Result<f64> {
    validate_finite_nonempty(values, "values")?;
    if !share.is_finite() || !(0.0..=1.0).contains(&share) {
        return Err(BenchError::config("share must be finite and in [0.0, 1.0]"));
    }
    let mut ordered = values.to_vec();
    ordered.sort_by(f64::total_cmp);
    let raw_idx = (share * (ordered.len() - 1) as f64).round_ties_even();
    let idx = (raw_idx as isize).clamp(0, (ordered.len() - 1) as isize) as usize;
    Ok(ordered[idx])
}

/// Summary statistics emitted per operation by `bench_snapshots`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SnapshotTimingStats {
    pub n: usize,
    pub p50: f64,
    pub p95: f64,
    pub mean: f64,
}

/// Compute `{n, p50, p95, mean}` using [`snapshot_percentile`] (nearest-index ties-to-even).
pub fn snapshot_stats(values: &[f64]) -> Result<SnapshotTimingStats> {
    Ok(SnapshotTimingStats {
        n: values.len(),
        p50: snapshot_percentile(values, 0.5)?,
        p95: snapshot_percentile(values, 0.95)?,
        mean: fmean(values)?,
    })
}

/// Options for `sidepull bench snapshots`.
#[derive(Clone, Debug)]
pub struct BenchSnapshotsOptions {
    pub bundle: PathBuf,
    pub model: PathBuf,
    pub threads: usize,
    pub gpu: bool,
    pub allow_cpu: bool,
    pub allow_gpu: bool,
    pub profile: String,
    pub repeats: usize,
    pub prefix_tokens: Vec<usize>,
    pub out: PathBuf,
}

impl Default for BenchSnapshotsOptions {
    fn default() -> Self {
        Self {
            bundle: PathBuf::from("build/api-snapshot-worker"),
            model: PathBuf::from("models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"),
            threads: NativeConfig::DEFAULT_THREADS,
            gpu: false,
            allow_cpu: false,
            allow_gpu: false,
            profile: SPLIT_PROFILE.to_owned(),
            repeats: DEFAULT_SNAPSHOT_REPEATS,
            prefix_tokens: DEFAULT_SNAPSHOT_PREFIX_TOKENS.to_vec(),
            out: PathBuf::from("outputs/snapshots"),
        }
    }
}

fn require_nonneg_f64(value: &Value, context: &str) -> Result<f64> {
    value
        .as_f64()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .ok_or_else(|| BenchError::failed(format!("{context} must be a nonnegative finite number")))
}

fn validate_snapshot_bytes(bytes: &Value, context: &str) -> Result<Value> {
    let map = bytes
        .as_object()
        .ok_or_else(|| BenchError::failed(format!("{context} must be a JSON object")))?;
    for required in ["lower_kv", "upper_kv", "h18", "h30"] {
        if map.get(required).and_then(Value::as_u64).is_none() {
            return Err(BenchError::failed(format!(
                "{context}.{required} must be a nonnegative integer"
            )));
        }
    }
    for (key, value) in map {
        if value.as_u64().is_none() {
            return Err(BenchError::failed(format!(
                "{context}.{key} must be a nonnegative integer"
            )));
        }
    }
    Ok(Value::Object(map.clone()))
}

fn validate_bench_create(
    reply: &Value,
    label: &str,
    expected_checkpoints: &[(u64, &str)],
    expected_tokens: Option<u64>,
    expected_labels_len: Option<usize>,
    is_split: bool,
) -> Result<(f64, u64, Map<String, Value>)> {
    let timing = reply
        .get("timing_ms")
        .and_then(Value::as_object)
        .ok_or_else(|| BenchError::failed(format!("{label} missing timing_ms object")))?;
    let _ = require_nonneg_f64(
        timing.get("lower").unwrap_or(&Value::Null),
        &format!("{label} timing_ms.lower"),
    )?;
    let _ = require_nonneg_f64(
        timing.get("upper").unwrap_or(&Value::Null),
        &format!("{label} timing_ms.upper"),
    )?;
    let total_ms = require_nonneg_f64(
        timing.get("total").unwrap_or(&Value::Null),
        &format!("{label} timing_ms.total"),
    )?;

    let tokens = reply
        .get("tokens")
        .and_then(Value::as_u64)
        .filter(|&t| t >= 1)
        .ok_or_else(|| BenchError::failed(format!("{label} missing positive tokens")))?;
    if let Some(expected) = expected_tokens
        && tokens != expected
    {
        return Err(BenchError::failed(format!(
            "{label} tokens {tokens} != expected {expected}"
        )));
    }

    let block_tokens = reply
        .get("block_tokens")
        .and_then(Value::as_object)
        .ok_or_else(|| BenchError::failed(format!("{label} missing block_tokens object")))?;
    if block_tokens.get("lower").and_then(Value::as_u64) != Some(tokens) {
        return Err(BenchError::failed(format!(
            "{label} block_tokens.lower {:?} != tokens {tokens}",
            block_tokens.get("lower")
        )));
    }
    let upper = block_tokens
        .get("upper")
        .and_then(Value::as_u64)
        .ok_or_else(|| BenchError::failed(format!("{label} block_tokens.upper must be integer")))?;
    if !is_split && upper != 0 {
        return Err(BenchError::failed(format!(
            "{label} full profile block_tokens.upper must be 0, got {upper}"
        )));
    }

    let rows = reply
        .get("snapshots")
        .and_then(Value::as_array)
        .ok_or_else(|| BenchError::failed(format!("{label} missing snapshots array")))?;
    if rows.len() != expected_checkpoints.len() {
        return Err(BenchError::failed(format!(
            "{label} returned {} snapshot rows, expected {}",
            rows.len(),
            expected_checkpoints.len()
        )));
    }
    let expected_by_id: HashMap<&str, u64> = expected_checkpoints
        .iter()
        .map(|&(blk, id)| (id, blk))
        .collect();
    let mut seen_ids: HashSet<&str> = HashSet::with_capacity(expected_checkpoints.len());
    let mut sizes = Map::new();
    for (idx, row) in rows.iter().enumerate() {
        let obj = row.as_object().ok_or_else(|| {
            BenchError::failed(format!("{label} snapshots[{idx}] must be a JSON object"))
        })?;
        let sid = obj
            .get("snapshot_id")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                BenchError::failed(format!("{label} snapshots[{idx}] missing snapshot_id"))
            })?;
        let Some(&expected_block) = expected_by_id.get(sid) else {
            return Err(BenchError::failed(format!(
                "{label} snapshots[{idx}] returned unexpected snapshot_id {sid:?}"
            )));
        };
        if !seen_ids.insert(sid) {
            return Err(BenchError::failed(format!(
                "{label} snapshots[{idx}] duplicated snapshot_id {sid:?}"
            )));
        }
        let completed_blocks = obj.get("completed_blocks").and_then(Value::as_u64);
        if completed_blocks != Some(expected_block) {
            return Err(BenchError::failed(format!(
                "{label} snapshots[{idx}] ({sid}) completed_blocks {completed_blocks:?} != expected {expected_block}"
            )));
        }
        if obj.get("tokens").and_then(Value::as_u64) != Some(tokens) {
            return Err(BenchError::failed(format!(
                "{label} snapshots[{idx}] ({sid}) tokens {:?} != expected {tokens}",
                obj.get("tokens")
            )));
        }
        let bytes = validate_snapshot_bytes(
            obj.get("bytes").unwrap_or(&Value::Null),
            &format!("{label}.snapshots[{idx}].bytes"),
        )?;
        sizes.insert(expected_block.to_string(), bytes);
    }

    if let Some(expected_len) = expected_labels_len {
        let readout = reply
            .get("readout")
            .filter(|v| v.is_object())
            .ok_or_else(|| BenchError::failed(format!("{label} missing readout object")))?;
        let logits = extract_label_logits(readout, &format!("{label}.readout"))
            .map_err(|err| BenchError::failed(err.to_string()))?;
        if logits.len() != expected_len {
            return Err(BenchError::failed(format!(
                "{label} readout returned {} label_logits, expected {expected_len}",
                logits.len()
            )));
        }
    }

    Ok((total_ms, tokens, sizes))
}

fn validate_bench_promote(
    reply: &Value,
    expected_id: &str,
    expected_block: u64,
    expected_tokens: u64,
) -> Result<f64> {
    let timing = reply
        .get("timing_ms")
        .and_then(Value::as_object)
        .ok_or_else(|| BenchError::failed("promote missing timing_ms object"))?;
    let _ = require_nonneg_f64(
        timing.get("upper").unwrap_or(&Value::Null),
        "promote timing_ms.upper",
    )?;
    let total_ms = require_nonneg_f64(
        timing.get("total").unwrap_or(&Value::Null),
        "promote timing_ms.total",
    )?;
    let block_tokens = reply
        .get("block_tokens")
        .and_then(Value::as_object)
        .ok_or_else(|| BenchError::failed("promote missing block_tokens object"))?;
    if block_tokens.get("lower").and_then(Value::as_u64) != Some(0)
        || block_tokens.get("upper").and_then(Value::as_u64) != Some(expected_tokens)
    {
        return Err(BenchError::failed(format!(
            "promote block_tokens mismatch: expected lower=0 upper={expected_tokens}, got {block_tokens:?}"
        )));
    }
    let snap = reply
        .get("snapshot")
        .and_then(Value::as_object)
        .ok_or_else(|| BenchError::failed("promote missing snapshot object"))?;
    if snap.get("snapshot_id").and_then(Value::as_str) != Some(expected_id) {
        return Err(BenchError::failed(format!(
            "promote snapshot_id {:?} != expected {expected_id:?}",
            snap.get("snapshot_id")
        )));
    }
    if snap.get("completed_blocks").and_then(Value::as_u64) != Some(expected_block) {
        return Err(BenchError::failed(format!(
            "promote completed_blocks {:?} != expected {expected_block}",
            snap.get("completed_blocks")
        )));
    }
    if snap.get("tokens").and_then(Value::as_u64) != Some(expected_tokens) {
        return Err(BenchError::failed(format!(
            "promote tokens {:?} != expected {expected_tokens}",
            snap.get("tokens")
        )));
    }
    let _ = validate_snapshot_bytes(
        snap.get("bytes").unwrap_or(&Value::Null),
        "promote.snapshot.bytes",
    )?;
    Ok(total_ms)
}

fn validate_bench_branch(
    branch: &Value,
    label: &str,
    expected_parent: &str,
    expected_restore: &str,
    expected_reused_tokens: u64,
    expected_suffix_tokens: Option<u64>,
    is_split: bool,
) -> Result<(f64, u64, u64)> {
    let snapshot = branch
        .get("snapshot")
        .and_then(Value::as_object)
        .ok_or_else(|| BenchError::failed(format!("{label} missing snapshot object")))?;
    if snapshot.get("parent").and_then(Value::as_str) != Some(expected_parent) {
        return Err(BenchError::failed(format!(
            "{label} snapshot.parent {:?} != expected {expected_parent:?}",
            snapshot.get("parent")
        )));
    }
    if snapshot.get("restore").and_then(Value::as_str) != Some(expected_restore) {
        return Err(BenchError::failed(format!(
            "{label} expected {expected_restore} restore, got {:?}",
            snapshot.get("restore")
        )));
    }
    let restored_bytes = snapshot
        .get("restored_bytes")
        .and_then(Value::as_u64)
        .ok_or_else(|| BenchError::failed(format!("{label} missing snapshot.restored_bytes")))?;
    if expected_restore == "resident" {
        if restored_bytes != 0 {
            return Err(BenchError::failed(format!(
                "{label} resident restore reported nonzero restored_bytes {restored_bytes}"
            )));
        }
    } else if restored_bytes == 0 {
        return Err(BenchError::failed(format!(
            "{label} {expected_restore} restore reported zero restored_bytes"
        )));
    }

    let reused_tokens = branch
        .get("reused_tokens")
        .and_then(Value::as_u64)
        .ok_or_else(|| BenchError::failed(format!("{label} missing reused_tokens")))?;
    if reused_tokens != expected_reused_tokens {
        return Err(BenchError::failed(format!(
            "{label} reused_tokens {reused_tokens} != expected {expected_reused_tokens}"
        )));
    }
    let processed_tokens = branch
        .get("processed_tokens")
        .and_then(Value::as_u64)
        .filter(|&n| n > 0)
        .ok_or_else(|| BenchError::failed(format!("{label} missing positive processed_tokens")))?;
    let suffix_tokens = snapshot
        .get("suffix_tokens")
        .and_then(Value::as_u64)
        .ok_or_else(|| BenchError::failed(format!("{label} missing snapshot.suffix_tokens")))?;
    if suffix_tokens != processed_tokens {
        return Err(BenchError::failed(format!(
            "{label} processed_tokens {processed_tokens} != snapshot.suffix_tokens {suffix_tokens}"
        )));
    }
    if let Some(expected_suffix) = expected_suffix_tokens
        && suffix_tokens != expected_suffix
    {
        return Err(BenchError::failed(format!(
            "{label} suffix_tokens {suffix_tokens} != expected {expected_suffix}"
        )));
    }
    let expected_prompt = reused_tokens
        .checked_add(processed_tokens)
        .ok_or_else(|| BenchError::failed(format!("{label} token count overflow")))?;
    let prompt_tokens = branch
        .get("prompt_tokens")
        .and_then(Value::as_u64)
        .ok_or_else(|| BenchError::failed(format!("{label} missing prompt_tokens")))?;
    if prompt_tokens != expected_prompt {
        return Err(BenchError::failed(format!(
            "{label} prompt_tokens {prompt_tokens} != reused_tokens + processed_tokens ({expected_prompt})"
        )));
    }

    let block_tokens = snapshot
        .get("block_tokens")
        .and_then(Value::as_object)
        .ok_or_else(|| BenchError::failed(format!("{label} missing snapshot.block_tokens")))?;
    let expected_upper = if is_split { suffix_tokens } else { 0 };
    if block_tokens.get("lower").and_then(Value::as_u64) != Some(suffix_tokens)
        || block_tokens.get("upper").and_then(Value::as_u64) != Some(expected_upper)
    {
        return Err(BenchError::failed(format!(
            "{label} snapshot.block_tokens mismatch: expected lower={suffix_tokens} upper={expected_upper}, got {block_tokens:?}"
        )));
    }

    let timing_ms = require_nonneg_f64(
        branch.get("timing_ms").unwrap_or(&Value::Null),
        &format!("{label} timing_ms"),
    )?;
    let _ = require_nonneg_f64(
        snapshot.get("restore_ms").unwrap_or(&Value::Null),
        &format!("{label} snapshot.restore_ms"),
    )?;
    let _ = require_nonneg_f64(
        snapshot.get("inference_ms").unwrap_or(&Value::Null),
        &format!("{label} snapshot.inference_ms"),
    )?;

    Ok((timing_ms, suffix_tokens, prompt_tokens))
}

fn validate_bench_reference(
    stock: &Value,
    expected_tokens: u64,
    expected_labels_len: usize,
) -> Result<f64> {
    if let Some(generated) = stock.get("generated_tokens")
        && generated.as_u64() != Some(0)
    {
        return Err(BenchError::failed(format!(
            "stock reference reported nonzero or invalid generated_tokens: {generated:?}"
        )));
    }
    if stock.get("tokens").and_then(Value::as_u64) != Some(expected_tokens) {
        return Err(BenchError::failed(format!(
            "stock reference tokens {:?} != expected prompt_tokens {expected_tokens}",
            stock.get("tokens")
        )));
    }
    let logits = extract_label_logits(stock, "stock reference")
        .map_err(|err| BenchError::failed(err.to_string()))?;
    if logits.len() != expected_labels_len {
        return Err(BenchError::failed(format!(
            "stock reference returned {} label_logits, expected {expected_labels_len}",
            logits.len()
        )));
    }
    require_nonneg_f64(
        stock.get("timing_ms").unwrap_or(&Value::Null),
        "stock reference timing_ms",
    )
}

/// Core snapshot benchmark driver for a caller-selected worker.
///
/// Discovers `final_block` and `split_block` dynamically from the worker handshake
/// (never hardcodes block `30`). Supports both `split18-30-v1` and `full-v1`.
pub async fn run_bench_snapshots_inner(
    options: &BenchSnapshotsOptions,
    use_gpu: bool,
    log_path: PathBuf,
) -> Result<Value> {
    if options.repeats == 0 {
        return Err(BenchError::config("--repeats must be at least 1"));
    }
    if options.prefix_tokens.is_empty() || options.prefix_tokens.contains(&0) {
        return Err(BenchError::config(
            "--prefix-tokens must contain one or more positive integers",
        ));
    }
    if options.profile != SPLIT_PROFILE && options.profile != FULL_PROFILE {
        return Err(BenchError::config(format!(
            "unsupported snapshot profile {:?}; expected {:?} or {:?}",
            options.profile, SPLIT_PROFILE, FULL_PROFILE
        )));
    }
    let bundle = options.bundle.canonicalize().map_err(|err| {
        BenchError::config(format!(
            "cannot resolve bundle {}: {err}",
            options.bundle.display()
        ))
    })?;
    let model = options.model.canonicalize().map_err(|err| {
        BenchError::config(format!(
            "cannot resolve model {}: {err}",
            options.model.display()
        ))
    })?;

    let is_split = options.profile == SPLIT_PROFILE;
    let mut client = SnapshotWorkerClient::start(
        &bundle,
        &model,
        &options.profile,
        use_gpu,
        options.threads,
        is_split,
        log_path,
    )
    .await?;

    let final_block = client.final_block;
    let split_block = client.split_block;
    if client.labels.len() < 2 {
        client.stop().await;
        return Err(BenchError::failed(
            "snapshot worker handshake advertised fewer than 2 labels",
        ));
    }
    let two_labels: Vec<Value> = client.labels[..2].to_vec();
    let two_labels_str: Vec<String> = match two_labels
        .iter()
        .map(|v| {
            v.as_str().map(str::to_owned).ok_or_else(|| {
                BenchError::failed("snapshot worker handshake label must be a string")
            })
        })
        .collect::<Result<Vec<String>>>()
    {
        Ok(labels) => labels,
        Err(err) => {
            client.stop().await;
            return Err(err);
        }
    };
    let scratch = TempDirGuard::new("sidepull-bench")?;

    let benchmark_outcome: Result<Value> = async {
        let mut results: Vec<Value> = Vec::with_capacity(options.prefix_tokens.len());
        let final_key = final_block.to_string();

        for &target in &options.prefix_tokens {
            let state = SNAPSHOT_BENCH_FILLER.repeat((target / 30).max(1));
            let state_val = Value::String(state);
            let (messages, content_bytes) = qualify_context_messages(&state_val)?;
            let decision_msgs = qualify_decision_messages(&state_val, SNAPSHOT_BENCH_QUESTION)?;
            let eval_questions = [QualifyQuestion {
                id: "q".to_owned(),
                labels: two_labels_str.clone(),
                messages: decision_msgs.clone(),
            }];

            let op_keys: Vec<&'static str> = if split_block.is_some() {
                vec![
                    "create_18_30",
                    "create_18",
                    "promote",
                    "save",
                    "load",
                    "branch_resident",
                    "branch_host",
                    "branch_disk",
                    "stock_full_prompt",
                ]
            } else {
                vec![
                    "create_full",
                    "save",
                    "load",
                    "branch_resident",
                    "branch_host",
                    "branch_disk",
                    "fresh_readout",
                ]
            };
            let mut timings: HashMap<&'static str, Vec<f64>> = op_keys
                .iter()
                .map(|&k| (k, Vec::with_capacity(options.repeats)))
                .collect();
            let mut sizes = Map::new();
            let mut tokens = 0u64;
            let mut suffix_tokens = 0u64;

            for repeat in 0..options.repeats {
                let tag = format!("p{target}_{repeat}");
                let final_snap_id = format!("{tag}_{final_block}");
                let disk_snap_id = format!("{tag}_disk");
                let mut created_ids: Vec<String> = Vec::new();

                let mut checkpoints = Map::new();
                let mut expected_checkpoints: Vec<(u64, String)> = Vec::new();
                if let Some(sb) = split_block {
                    let split_snap_id = format!("{tag}_{sb}");
                    checkpoints.insert(sb.to_string(), Value::String(split_snap_id.clone()));
                    expected_checkpoints.push((sb, split_snap_id.clone()));
                    created_ids.push(split_snap_id);
                }
                checkpoints.insert(final_key.clone(), Value::String(final_snap_id.clone()));
                expected_checkpoints.push((final_block, final_snap_id.clone()));
                created_ids.push(final_snap_id.clone());

                let created = client
                    .call(json!({
                        "type": "create",
                        "messages": messages,
                        "answer_prefix": "",
                        "freeze": {"kind": "context", "content_bytes": content_bytes},
                        "checkpoints": Value::Object(checkpoints),
                        "labels": Value::Null,
                        "top_logits": 0,
                    }))
                    .await
                    .map_err(|err| BenchError::failed(err.to_string()))?;
                let create_key = if split_block.is_some() {
                    "create_18_30"
                } else {
                    "create_full"
                };
                let expected_refs: Vec<(u64, &str)> = expected_checkpoints
                    .iter()
                    .map(|(blk, id)| (*blk, id.as_str()))
                    .collect();
                let (create_ms, created_tokens, created_sizes) = validate_bench_create(
                    &created,
                    create_key,
                    &expected_refs,
                    None,
                    None,
                    split_block.is_some(),
                )?;
                timings.get_mut(create_key).unwrap().push(create_ms);
                tokens = created_tokens;
                sizes = created_sizes;

                // Resident branch at dynamic final_block (reuses SnapshotWorkerClient::evaluate)
                let res_rows = client
                    .evaluate(&final_snap_id, &eval_questions)
                    .await
                    .map_err(|err| BenchError::failed(err.to_string()))?;
                let (res_ms, res_suffix, prompt_tokens) = validate_bench_branch(
                    &res_rows[0],
                    "branch_resident",
                    &final_snap_id,
                    "resident",
                    tokens,
                    None,
                    split_block.is_some(),
                )?;
                timings.get_mut("branch_resident").unwrap().push(res_ms);

                // Split profile measures create_18 + promote (which also evicts final_snap_id
                // from GPU residency); full-v1 creates an evictor snapshot to force host restore.
                if let Some(sb) = split_block {
                    let solo_id = format!("{tag}_solo");
                    let prom_id = format!("{tag}_prom");
                    created_ids.push(solo_id.clone());
                    created_ids.push(prom_id.clone());

                    let mut solo_cp = Map::new();
                    solo_cp.insert(sb.to_string(), Value::String(solo_id.clone()));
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
                        .await
                        .map_err(|err| BenchError::failed(err.to_string()))?;
                    let (solo_ms, _, _) = validate_bench_create(
                        &solo,
                        "create_18",
                        &[(sb, solo_id.as_str())],
                        Some(tokens),
                        None,
                        true,
                    )?;
                    timings.get_mut("create_18").unwrap().push(solo_ms);
                    let promoted = client
                        .promote(&solo_id, &prom_id)
                        .await
                        .map_err(|err| BenchError::failed(err.to_string()))?;
                    let promote_ms =
                        validate_bench_promote(&promoted, &prom_id, final_block, tokens)?;
                    timings.get_mut("promote").unwrap().push(promote_ms);
                } else {
                    let evict_id = format!("{tag}_evict");
                    created_ids.push(evict_id.clone());
                    let mut evict_cp = Map::new();
                    evict_cp.insert(final_key.clone(), Value::String(evict_id.clone()));
                    let evict = client
                        .call(json!({
                            "type": "create",
                            "messages": messages,
                            "answer_prefix": "",
                            "freeze": {"kind": "context", "content_bytes": content_bytes},
                            "checkpoints": Value::Object(evict_cp),
                            "labels": Value::Null,
                            "top_logits": 0,
                        }))
                        .await
                        .map_err(|err| BenchError::failed(err.to_string()))?;
                    let _ = validate_bench_create(
                        &evict,
                        "create_evict",
                        &[(final_block, evict_id.as_str())],
                        Some(tokens),
                        None,
                        false,
                    )?;
                }

                // Host restore branch
                let host_rows = client
                    .evaluate(&final_snap_id, &eval_questions)
                    .await
                    .map_err(|err| BenchError::failed(err.to_string()))?;
                let (host_ms, _, _) = validate_bench_branch(
                    &host_rows[0],
                    "branch_host",
                    &final_snap_id,
                    "host",
                    tokens,
                    Some(res_suffix),
                    split_block.is_some(),
                )?;
                timings.get_mut("branch_host").unwrap().push(host_ms);

                // Durable save + disk load + branch from loaded snapshot (restores from host)
                let dir = scratch.path().join(&tag);
                fs::create_dir(&dir)?;
                let save_mark = Instant::now();
                let saved = client
                    .call(json!({
                        "type": "save",
                        "snapshot_id": final_snap_id,
                        "directory": dir.display().to_string(),
                    }))
                    .await
                    .map_err(|err| BenchError::failed(err.to_string()))?;
                timings
                    .get_mut("save")
                    .unwrap()
                    .push(save_mark.elapsed().as_secs_f64() * 1000.0);

                let files_obj = saved
                    .get("files")
                    .and_then(Value::as_object)
                    .filter(|m| !m.is_empty())
                    .ok_or_else(|| BenchError::failed("save response missing non-empty files"))?;
                let mut files = Map::new();
                for (name, entry) in files_obj {
                    let sha = entry
                        .get("sha256")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| {
                            BenchError::failed(format!("save entry {name:?} missing sha256"))
                        })?;
                    files.insert(name.clone(), Value::String(sha.to_owned()));
                }

                let load_mark = Instant::now();
                let loaded = client
                    .call(json!({
                        "type": "load",
                        "snapshot_id": disk_snap_id,
                        "directory": dir.display().to_string(),
                        "files": Value::Object(files),
                    }))
                    .await
                    .map_err(|err| BenchError::failed(err.to_string()))?;
                if loaded.get("snapshot_id").and_then(Value::as_str) != Some(disk_snap_id.as_str())
                {
                    return Err(BenchError::failed(format!(
                        "load reply snapshot_id {:?} != expected {disk_snap_id:?}",
                        loaded.get("snapshot_id")
                    )));
                }
                created_ids.push(disk_snap_id.clone());
                timings
                    .get_mut("load")
                    .unwrap()
                    .push(load_mark.elapsed().as_secs_f64() * 1000.0);

                let disk_rows = client
                    .evaluate(&disk_snap_id, &eval_questions)
                    .await
                    .map_err(|err| BenchError::failed(err.to_string()))?;
                let (disk_ms, disk_suffix, _) = validate_bench_branch(
                    &disk_rows[0],
                    "branch_disk",
                    &disk_snap_id,
                    "host",
                    tokens,
                    Some(res_suffix),
                    split_block.is_some(),
                )?;
                timings.get_mut("branch_disk").unwrap().push(disk_ms);
                suffix_tokens = disk_suffix;

                if split_block.is_some() {
                    let stock = client
                        .call(json!({
                            "type": "reference",
                            "messages": decision_msgs,
                            "answer_prefix": QUALIFY_ANSWER_PREFIX,
                            "labels": two_labels,
                            "top_logits": 0,
                        }))
                        .await
                        .map_err(|err| BenchError::failed(err.to_string()))?;
                    let stock_ms =
                        validate_bench_reference(&stock, prompt_tokens, two_labels_str.len())?;
                    timings.get_mut("stock_full_prompt").unwrap().push(stock_ms);
                } else {
                    let fresh_id = format!("{tag}_fresh");
                    let mut fresh_cp = Map::new();
                    fresh_cp.insert(final_key.clone(), Value::String(fresh_id.clone()));
                    created_ids.push(fresh_id.clone());
                    let fresh = client
                        .call(json!({
                            "type": "create",
                            "messages": decision_msgs,
                            "answer_prefix": QUALIFY_ANSWER_PREFIX,
                            "freeze": {"kind": "readout"},
                            "checkpoints": Value::Object(fresh_cp),
                            "labels": two_labels,
                            "top_logits": 0,
                        }))
                        .await
                        .map_err(|err| BenchError::failed(err.to_string()))?;
                    let (fresh_ms, _, _) = validate_bench_create(
                        &fresh,
                        "fresh_readout",
                        &[(final_block, fresh_id.as_str())],
                        Some(prompt_tokens),
                        Some(two_labels_str.len()),
                        false,
                    )?;
                    timings.get_mut("fresh_readout").unwrap().push(fresh_ms);
                }

                for snap_id in created_ids {
                    let dropped = client
                        .call(json!({"type": "drop", "snapshot_id": snap_id}))
                        .await
                        .map_err(|err| BenchError::failed(err.to_string()))?;
                    if dropped.get("snapshot_id").and_then(Value::as_str) != Some(snap_id.as_str())
                    {
                        return Err(BenchError::failed(format!(
                            "drop reply snapshot_id {:?} != expected {snap_id:?}",
                            dropped.get("snapshot_id")
                        )));
                    }
                }
            }

            let mut ms_map = Map::new();
            let mut summary_line = Map::new();
            summary_line.insert("prefix_tokens".to_owned(), json!(tokens));
            for key in &op_keys {
                let st = snapshot_stats(&timings[*key])?;
                summary_line.insert((*key).to_owned(), json!(round_ties_even_digits(st.p50, 2)));
                ms_map.insert(
                    (*key).to_owned(),
                    serde_json::to_value(&st)
                        .map_err(|err| BenchError::failed(format!("JSON error: {err}")))?,
                );
            }
            println!(
                "{}",
                serde_json::to_string(&Value::Object(summary_line))
                    .unwrap_or_else(|_| "{}".to_owned())
            );
            results.push(json!({
                "prefix_tokens": tokens,
                "suffix_tokens": suffix_tokens,
                "bytes": Value::Object(sizes),
                "ms": Value::Object(ms_map),
            }));
        }

        Ok(json!({
            "profile": options.profile,
            "final_block": final_block,
            "repeats": options.repeats,
            "results": results,
        }))
    }
    .await;

    client.stop().await;
    benchmark_outcome
}

/// Entry point for `sidepull bench snapshots`.
pub async fn run_bench_snapshots(options: &BenchSnapshotsOptions) -> Result<(Value, PathBuf)> {
    if options.gpu && !options.allow_gpu {
        return Err(BenchError::config(crate::research::gpu_consent_hint(
            "--gpu requires --allow-gpu",
        )));
    }
    benchmark_preflight(
        "bench snapshots",
        &options.model,
        options.threads,
        options.allow_cpu,
        options.allow_gpu,
        format_args!(
            "Create, restore and branch on {} with prefix lengths {:?}. Repeats per length = {}",
            options.profile, options.prefix_tokens, options.repeats
        ),
    )?;
    let result = run_bench_snapshots_inner(
        options,
        options.allow_gpu,
        PathBuf::from(CANONICAL_WORKER_LOG),
    )
    .await?;
    fs::create_dir_all(&options.out)?;
    let path = options
        .out
        .join(format!("bench-{}.json", utc_timestamp_compact()));
    write_json_pretty(&path, &result)?;
    println!("{}", path.display());
    Ok((result, path))
}

// ---------------------------------------------------------------------------
// 2. bench_harness (scripts/unridden/bench_harness.py)
// ---------------------------------------------------------------------------

pub const HARNESS_BOOTSTRAP_SEED: u64 = 20_260_927;
pub const HARNESS_BOOTSTRAP_SAMPLES: usize = 5_000;
pub const HARNESS_WARMUP_PAIRS: usize = 5;
pub const DEFAULT_HARNESS_FRONT_URL: &str = "http://127.0.0.1:8092";
pub const DEFAULT_HARNESS_BACKEND_URL: &str = "http://127.0.0.1:8091";
pub const DEFAULT_HARNESS_HELLO_PATH: &str = "examples/hello.json";
pub const DEFAULT_HARNESS_GUARDRAIL_SUITE: &str = "examples/usecases/guardrail-policy-gates.json";

/// Linear-interpolated percentile matching `scripts/unridden/bench_harness.py::percentile`.
///
/// Distinct from [`snapshot_percentile`] (which rounds to nearest index with ties to even).
pub fn interpolated_percentile(values: &[f64], p: f64) -> Result<f64> {
    validate_finite_nonempty(values, "values")?;
    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return Err(BenchError::config("p must be finite and in [0.0, 1.0]"));
    }
    let mut ordered = values.to_vec();
    ordered.sort_by(f64::total_cmp);
    let position = (ordered.len() - 1) as f64 * p;
    let lower = position as usize;
    let upper = (lower + 1).min(ordered.len() - 1);
    Ok(ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower as f64))
}

/// Median and interpolated p95 latency summary emitted by `bench_harness`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GatewayLatencyStats {
    pub median_ms: f64,
    pub p95_ms: f64,
}

/// Compute `{median_ms, p95_ms}` using linear interpolation.
pub fn gateway_stats(values: &[f64]) -> Result<GatewayLatencyStats> {
    Ok(GatewayLatencyStats {
        median_ms: median_ms(values)?,
        p95_ms: interpolated_percentile(values, 0.95)?,
    })
}

/// One paired front-vs-direct latency observation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PairedSample {
    pub direct_ms: f64,
    pub front_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_ms: Option<f64>,
}

/// Paired front-vs-direct bootstrap summary matching `bench_harness.py::paired_stats`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PairedStats {
    pub direct: GatewayLatencyStats,
    pub front: GatewayLatencyStats,
    pub paired_delta: GatewayLatencyStats,
    pub paired_delta_p05_ms: f64,
    pub paired_median_bootstrap_95_interval_ms: [f64; 2],
    pub front_local: Option<GatewayLatencyStats>,
}

/// Recompute paired per-row deltas (`front_ms - direct_ms`) and compute a 5,000-sample
/// bootstrap 95% confidence interval for the median delta seeded at `20260927`.
///
/// Matches CPython `random.Random(20260927).choices(delta, k=len(delta))` and
/// interpolated quantiles bit-for-bit.
pub fn paired_bootstrap_summary(rows: &[PairedSample]) -> Result<PairedStats> {
    if rows.is_empty() {
        return Err(BenchError::config("paired rows must not be empty"));
    }
    let mut direct = Vec::with_capacity(rows.len());
    let mut front = Vec::with_capacity(rows.len());
    let mut delta = Vec::with_capacity(rows.len());
    let has_local = rows[0].local_ms.is_some();
    let mut local = if has_local {
        Vec::with_capacity(rows.len())
    } else {
        Vec::new()
    };

    for (idx, row) in rows.iter().enumerate() {
        if !row.direct_ms.is_finite() || !row.front_ms.is_finite() {
            return Err(BenchError::config(format!(
                "row {idx} contains non-finite latency"
            )));
        }
        direct.push(row.direct_ms);
        front.push(row.front_ms);
        delta.push(row.front_ms - row.direct_ms);
        if has_local {
            let l = row
                .local_ms
                .filter(|v| v.is_finite())
                .ok_or_else(|| BenchError::config(format!("row {idx} missing finite local_ms")))?;
            local.push(l);
        }
    }

    let mut rng = PythonRandom::new(HARNESS_BOOTSTRAP_SEED);
    let n = delta.len();
    let mut bootstrap = Vec::with_capacity(HARNESS_BOOTSTRAP_SAMPLES);
    let mut sample = Vec::with_capacity(n);
    for _ in 0..HARNESS_BOOTSTRAP_SAMPLES {
        sample.clear();
        for idx in rng.choices_indices(n, n) {
            sample.push(delta[idx]);
        }
        bootstrap.push(median_ms(&sample)?);
    }

    Ok(PairedStats {
        direct: gateway_stats(&direct)?,
        front: gateway_stats(&front)?,
        paired_delta: gateway_stats(&delta)?,
        paired_delta_p05_ms: interpolated_percentile(&delta, 0.05)?,
        paired_median_bootstrap_95_interval_ms: [
            interpolated_percentile(&bootstrap, 0.025)?,
            interpolated_percentile(&bootstrap, 0.975)?,
        ],
        front_local: if has_local {
            Some(gateway_stats(&local)?)
        } else {
            None
        },
    })
}

#[cfg(feature = "server")]
fn write_python_json_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c if c.is_ascii() => out.push(c),
            c => {
                let mut buf = [0u16; 2];
                for unit in c.encode_utf16(&mut buf) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
        }
    }
    out.push('"');
}

#[cfg(feature = "server")]
fn write_python_canonical_json(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => write_python_json_string(s, out),
        Value::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                write_python_canonical_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            let sorted: BTreeMap<&str, &Value> = map.iter().map(|(k, v)| (k.as_str(), v)).collect();
            for (idx, (k, v)) in sorted.into_iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                write_python_json_string(k, out);
                out.push_str(": ");
                write_python_canonical_json(v, out);
            }
            out.push('}');
        }
    }
}

#[cfg(feature = "server")]
fn python_sorted_json_sha256(value: &Value) -> String {
    let mut rendered = String::new();
    write_python_canonical_json(value, &mut rendered);
    format!("{:x}", Sha256::digest(rendered.as_bytes()))
}

/// Gateway harness benchmark mode (`automatic` cookie-scoped vs `manual` context_id).
#[cfg(feature = "server")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BenchHarnessMode {
    Automatic,
    Manual,
}

#[cfg(feature = "server")]
impl BenchHarnessMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Automatic => "automatic",
            Self::Manual => "manual",
        }
    }
}

/// Options for `sidepull bench harness`.
#[cfg(feature = "server")]
#[derive(Clone, Debug)]
pub struct BenchHarnessOptions {
    pub front: String,
    pub backend: String,
    pub backend_uds: Option<PathBuf>,
    pub pairs: usize,
    pub capture_pairs: usize,
    pub mode: BenchHarnessMode,
    pub output: PathBuf,
    pub hello: PathBuf,
    pub guardrail_suite: PathBuf,
    pub timeout_secs: f64,
}

#[cfg(feature = "server")]
impl Default for BenchHarnessOptions {
    fn default() -> Self {
        Self {
            front: DEFAULT_HARNESS_FRONT_URL.to_owned(),
            backend: DEFAULT_HARNESS_BACKEND_URL.to_owned(),
            backend_uds: None,
            pairs: 100,
            capture_pairs: 10,
            mode: BenchHarnessMode::Automatic,
            output: PathBuf::from("outputs/harness-check/bench-harness.json"),
            hello: PathBuf::from(DEFAULT_HARNESS_HELLO_PATH),
            guardrail_suite: PathBuf::from(DEFAULT_HARNESS_GUARDRAIL_SUITE),
            timeout_secs: 180.0,
        }
    }
}

#[cfg(feature = "server")]
async fn checked_get(client: &HttpClient, path: &str) -> Result<(Value, f64)> {
    let start = Instant::now();
    let resp = client.get(path).await?;
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    if !resp.is_success() {
        return Err(BenchError::failed(format!(
            "GET {path} returned HTTP {}: {}",
            resp.status,
            resp.text()
        )));
    }
    let data = if resp.body.is_empty() {
        Value::Null
    } else {
        resp.json()?
    };
    Ok((data, elapsed_ms))
}

#[cfg(feature = "server")]
async fn checked_delete(client: &HttpClient, path: &str) -> Result<(Value, f64)> {
    let start = Instant::now();
    let resp = client.delete(path).await?;
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    if !resp.is_success() {
        return Err(BenchError::failed(format!(
            "DELETE {path} returned HTTP {}: {}",
            resp.status,
            resp.text()
        )));
    }
    let data = if resp.body.is_empty() {
        Value::Null
    } else {
        resp.json()?
    };
    Ok((data, elapsed_ms))
}

#[cfg(feature = "server")]
async fn checked_post(client: &HttpClient, path: &str, body: &Value) -> Result<(Value, f64)> {
    let start = Instant::now();
    let resp = client.post_json(path, body).await?;
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    if !resp.is_success() {
        return Err(BenchError::failed(format!(
            "POST {path} returned HTTP {}: {}",
            resp.status,
            resp.text()
        )));
    }
    let data = if resp.body.is_empty() {
        Value::Null
    } else {
        resp.json()?
    };
    Ok((data, elapsed_ms))
}

#[cfg(feature = "server")]
fn validate_capture_front(
    created: &Value,
    expected_model: &str,
    expected_profile: &str,
    expected_block: u64,
) -> Result<String> {
    let context_id = created
        .get("context_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| BenchError::failed("/v1/contexts missing non-empty context_id"))?;
    if created.get("model").and_then(Value::as_str) != Some(expected_model) {
        return Err(BenchError::failed(format!(
            "/v1/contexts model mismatch: expected {expected_model:?}, got {:?}",
            created.get("model")
        )));
    }
    if created.get("profile").and_then(Value::as_str) != Some(expected_profile) {
        return Err(BenchError::failed(format!(
            "/v1/contexts profile mismatch: expected {expected_profile:?}, got {:?}",
            created.get("profile")
        )));
    }
    if created.get("completed_blocks").and_then(Value::as_u64) != Some(expected_block) {
        return Err(BenchError::failed(format!(
            "/v1/contexts completed_blocks mismatch: expected {expected_block}, got {:?}",
            created.get("completed_blocks")
        )));
    }
    Ok(context_id.to_owned())
}

#[cfg(feature = "server")]
fn validate_capture_back(created: &Value, expected_block: u64) -> Result<String> {
    let generated = created
        .get("usage")
        .and_then(Value::as_object)
        .and_then(|u| u.get("generated_tokens"))
        .and_then(Value::as_u64);
    if generated != Some(0) {
        return Err(BenchError::failed(format!(
            "/v2/snapshots reported nonzero or missing usage.generated_tokens: {:?}",
            created.get("usage").and_then(|u| u.get("generated_tokens"))
        )));
    }
    let rows = created
        .get("snapshots")
        .and_then(Value::as_array)
        .filter(|arr| arr.len() == 1)
        .ok_or_else(|| BenchError::failed("/v2/snapshots must return exactly one snapshot row"))?;
    let row = &rows[0];
    let snap_id = row
        .get("id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| BenchError::failed("/v2/snapshots missing non-empty snapshots[0].id"))?;
    if row.get("completed_blocks").and_then(Value::as_u64) != Some(expected_block) {
        return Err(BenchError::failed(format!(
            "/v2/snapshots snapshots[0].completed_blocks mismatch: expected {expected_block}, got {:?}",
            row.get("completed_blocks")
        )));
    }
    Ok(snap_id.to_owned())
}

#[cfg(feature = "server")]
fn validate_harness_answer(label: &str, qid: &str, question: &Value, answer: &Value) -> Result<()> {
    let expected_kind = question
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| BenchError::config(format!("requested question {qid:?} missing type")))?;
    crate::harness::validate_answer(answer, expected_kind).map_err(|err| {
        BenchError::failed(format!("{label} answer for {qid:?} is invalid: {err}"))
    })?;
    match expected_kind {
        "choice" => {
            let criteria = question
                .get("criteria")
                .and_then(Value::as_object)
                .ok_or_else(|| {
                    BenchError::config(format!(
                        "requested choice question {qid:?} missing criteria object"
                    ))
                })?;
            let choice = answer
                .get("choice")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    BenchError::failed(format!("{label} choice answer for {qid:?} missing choice"))
                })?;
            if !criteria.contains_key(choice) {
                return Err(BenchError::failed(format!(
                    "{label} choice answer for {qid:?} returned unknown option {choice:?}"
                )));
            }
            let probs = answer
                .get("probabilities")
                .and_then(Value::as_object)
                .ok_or_else(|| {
                    BenchError::failed(format!(
                        "{label} choice answer for {qid:?} missing probabilities"
                    ))
                })?;
            if probs.len() != criteria.len() || !criteria.keys().all(|k| probs.contains_key(k)) {
                return Err(BenchError::failed(format!(
                    "{label} choice answer for {qid:?} probabilities keys do not match criteria"
                )));
            }
            for (opt, val) in probs {
                if !val
                    .as_f64()
                    .is_some_and(|p| p.is_finite() && (0.0..=1.0).contains(&p))
                {
                    return Err(BenchError::failed(format!(
                        "{label} choice answer for {qid:?} has out-of-range probability for {opt:?}"
                    )));
                }
            }
        }
        "score" => {
            let criteria = question
                .get("criteria")
                .and_then(Value::as_array)
                .filter(|c| c.len() >= 2)
                .ok_or_else(|| {
                    BenchError::config(format!(
                        "requested score question {qid:?} missing criteria array"
                    ))
                })?;
            let probs = answer
                .get("probabilities")
                .and_then(Value::as_object)
                .ok_or_else(|| {
                    BenchError::failed(format!(
                        "{label} score answer for {qid:?} missing probabilities"
                    ))
                })?;
            let legend = answer
                .get("legend")
                .and_then(Value::as_object)
                .ok_or_else(|| {
                    BenchError::failed(format!("{label} score answer for {qid:?} missing legend"))
                })?;
            if probs.len() != criteria.len() || legend.len() != criteria.len() {
                return Err(BenchError::failed(format!(
                    "{label} score answer for {qid:?} keys do not match criteria length {}",
                    criteria.len()
                )));
            }
            for (idx, criterion) in criteria.iter().enumerate() {
                let key = idx.to_string();
                let Some(val) = probs.get(&key) else {
                    return Err(BenchError::failed(format!(
                        "{label} score answer for {qid:?} missing probability key {key:?}"
                    )));
                };
                if !val
                    .as_f64()
                    .is_some_and(|p| p.is_finite() && (0.0..=1.0).contains(&p))
                {
                    return Err(BenchError::failed(format!(
                        "{label} score answer for {qid:?} has out-of-range probability for {key:?}"
                    )));
                }
                if legend.get(&key) != Some(criterion) {
                    return Err(BenchError::failed(format!(
                        "{label} score answer for {qid:?} legend mismatch for level {key:?}"
                    )));
                }
            }
            let max_level = (criteria.len() - 1) as f64;
            if !answer
                .get("score")
                .and_then(Value::as_f64)
                .is_some_and(|s| s.is_finite() && s >= 0.0 && s <= max_level + 1e-9)
            {
                return Err(BenchError::failed(format!(
                    "{label} score answer for {qid:?} score out of [0, {max_level}]"
                )));
            }
        }
        "noul" => {}
        other => {
            return Err(BenchError::config(format!(
                "requested question {qid:?} has unsupported type {other:?}"
            )));
        }
    }
    Ok(())
}

#[cfg(feature = "server")]
fn validate_harness_decision_response(
    response: &Value,
    label: &str,
    expected_model: &str,
    expected_profile: &str,
    expected_parent: Option<&str>,
    requested_questions: &Map<String, Value>,
) -> Result<String> {
    if response.get("model").and_then(Value::as_str) != Some(expected_model) {
        return Err(BenchError::failed(format!(
            "{label} model mismatch: expected {expected_model:?}, got {:?}",
            response.get("model")
        )));
    }
    let answers = response
        .get("answers")
        .and_then(Value::as_object)
        .ok_or_else(|| BenchError::failed(format!("{label} missing answers object")))?;
    if answers.len() != requested_questions.len()
        || !requested_questions
            .keys()
            .all(|qid| answers.get(qid).is_some_and(Value::is_object))
    {
        let mut expected_keys: Vec<&str> = requested_questions.keys().map(String::as_str).collect();
        expected_keys.sort_unstable();
        let mut actual_keys: Vec<&str> = answers.keys().map(String::as_str).collect();
        actual_keys.sort_unstable();
        return Err(BenchError::failed(format!(
            "{label} answers keys mismatch: expected {expected_keys:?}, got {actual_keys:?}"
        )));
    }
    for (qid, question) in requested_questions {
        validate_harness_answer(label, qid, question, &answers[qid])?;
    }
    let output_tokens = response
        .get("usage")
        .and_then(Value::as_object)
        .and_then(|u| u.get("output_tokens"))
        .and_then(Value::as_u64);
    if output_tokens != Some(0) {
        return Err(BenchError::failed(format!(
            "{label} reported nonzero or missing usage.output_tokens: {:?}",
            response.get("usage").and_then(|u| u.get("output_tokens"))
        )));
    }
    let snapshot_usage = response
        .get("snapshot_usage")
        .and_then(Value::as_object)
        .ok_or_else(|| BenchError::failed(format!("{label} missing snapshot_usage object")))?;
    if snapshot_usage.get("profile").and_then(Value::as_str) != Some(expected_profile) {
        return Err(BenchError::failed(format!(
            "{label} snapshot_usage.profile mismatch: expected {expected_profile:?}, got {:?}",
            snapshot_usage.get("profile")
        )));
    }
    if snapshot_usage.get("promotion").and_then(Value::as_str) != Some("none") {
        return Err(BenchError::failed(format!(
            "{label} snapshot_usage.promotion must be \"none\", got {:?}",
            snapshot_usage.get("promotion")
        )));
    }
    let requested_parent = snapshot_usage
        .get("requested_parent")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            BenchError::failed(format!(
                "{label} missing non-empty snapshot_usage.requested_parent"
            ))
        })?;
    let effective_parent = snapshot_usage
        .get("effective_parent")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            BenchError::failed(format!(
                "{label} missing non-empty snapshot_usage.effective_parent"
            ))
        })?;
    if effective_parent != requested_parent {
        return Err(BenchError::failed(format!(
            "{label} snapshot_usage.effective_parent {effective_parent:?} != requested_parent {requested_parent:?}"
        )));
    }
    if let Some(parent) = expected_parent {
        if requested_parent != parent {
            return Err(BenchError::failed(format!(
                "{label} snapshot_usage.requested_parent {requested_parent:?} != expected parent {parent:?}"
            )));
        }
        if effective_parent != parent {
            return Err(BenchError::failed(format!(
                "{label} snapshot_usage.effective_parent {effective_parent:?} != expected parent {parent:?}"
            )));
        }
    }
    Ok(requested_parent.to_owned())
}

/// Run matched front-vs-direct capture and warm decision pairs on one request.
///
/// Works against live HTTP/UDS endpoints or in-process Axum test routers via [`HttpClient`].
#[cfg(feature = "server")]
pub async fn measure_harness_case(
    front: &HttpClient,
    backend: &HttpClient,
    request: &Value,
    pairs: usize,
    capture_pairs: usize,
    automatic: bool,
) -> Result<Value> {
    if pairs == 0 || capture_pairs == 0 {
        return Err(BenchError::config(
            "pairs and capture_pairs must both be positive",
        ));
    }
    let state = request
        .get("state")
        .ok_or_else(|| BenchError::config("harness request missing state"))?;
    let questions = request
        .get("questions")
        .and_then(Value::as_object)
        .filter(|q| !q.is_empty())
        .ok_or_else(|| BenchError::config("harness request missing non-empty questions object"))?;

    let (models_body, _) = checked_get(backend, "/v2/models").await?;
    let model = models_body
        .get("models")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .ok_or_else(|| BenchError::failed("/v2/models returned no models"))?;
    let model_id = model
        .get("id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| BenchError::failed("/v2/models entry missing id"))?
        .to_owned();
    let profile = model
        .get("profile")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| BenchError::failed("/v2/models entry missing profile"))?
        .to_owned();
    let block = model
        .get("capabilities")
        .and_then(|c| c.get("readout_blocks"))
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(Value::as_u64)
        .ok_or_else(|| BenchError::failed("/v2/models missing capabilities.readout_blocks[0]"))?;

    let mut captures: Vec<PairedSample> = Vec::with_capacity(capture_pairs);
    for index in 0..capture_pairs {
        let mut front_ms = 0.0_f64;
        let mut direct_ms = 0.0_f64;
        let order = if index % 2 == 0 {
            ["front", "direct"]
        } else {
            ["direct", "front"]
        };
        for path in order {
            if path == "front" {
                let (created, ms) = checked_post(
                    front,
                    "/v1/contexts",
                    &json!({
                        "state": state,
                        "ttl_seconds": 600,
                    }),
                )
                .await?;
                front_ms = ms;
                let context_id = created
                    .get("context_id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned);
                let validation = validate_capture_front(&created, &model_id, &profile, block);
                if let Some(id) = context_id {
                    let del = checked_delete(front, &format!("/v1/contexts/{id}")).await;
                    validation?;
                    del?;
                } else {
                    validation?;
                }
            } else {
                let (created, ms) = checked_post(
                    backend,
                    "/v2/snapshots",
                    &json!({
                        "input": {"kind": "context", "state": state},
                        "checkpoints": [block],
                        "ttl_seconds": 600,
                    }),
                )
                .await?;
                direct_ms = ms;
                let snap_ids: Vec<String> = created
                    .get("snapshots")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|row| row.get("id").and_then(Value::as_str))
                            .filter(|s| !s.is_empty())
                            .map(str::to_owned)
                            .collect()
                    })
                    .unwrap_or_default();
                let validation = validate_capture_back(&created, block);
                let mut delete_err = None;
                for snap_id in snap_ids {
                    if let Err(err) =
                        checked_delete(backend, &format!("/v2/snapshots/{snap_id}")).await
                        && delete_err.is_none()
                    {
                        delete_err = Some(err);
                    }
                }
                validation?;
                if let Some(err) = delete_err {
                    return Err(err);
                }
            }
        }
        captures.push(PairedSample {
            direct_ms,
            front_ms,
            local_ms: None,
        });
    }

    front.clear_cookies();
    let (owned_handle, setup_outcome): (Option<String>, Result<(Value, Value, f64)>) = if automatic
    {
        let (first, first_ms) = checked_post(front, "/v1/decisions", request).await?;
        // Capture the freshly assigned session cookie before validating `first` so a
        // failed initial miss check cleans up the assigned context without touching
        // any unowned session (cookies were cleared before the request).
        let assigned_handle = front.cookie(SESSION_COOKIE);
        let setup = if first["context_usage"]["cache"].as_str() != Some("miss") {
            Err(BenchError::failed(format!(
                "expected initial automatic cache miss, got {:?}",
                first["context_usage"]["cache"]
            )))
        } else if assigned_handle.is_none() {
            Err(BenchError::failed(
                "automatic decision did not set session cookie",
            ))
        } else {
            Ok((request.clone(), first, first_ms))
        };
        (assigned_handle, setup)
    } else {
        let (created, _) = checked_post(
            front,
            "/v1/contexts",
            &json!({
                "state": state,
                "ttl_seconds": 3600,
            }),
        )
        .await?;
        let context_id = created
            .get("context_id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let setup = async {
            let handle = validate_capture_front(&created, &model_id, &profile, block)?;
            let body = json!({
                "context_id": handle,
                "questions": questions,
            });
            let (first, first_ms) = checked_post(front, "/v1/decisions", &body).await?;
            Ok((body, first, first_ms))
        }
        .await;
        (context_id, setup)
    };

    let warm_outcome: Result<Value> = async {
        let (body, first, first_ms) = setup_outcome?;
        let parent_id = validate_harness_decision_response(
            &first,
            "initial front decision",
            &model_id,
            &profile,
            None,
            questions,
        )?;
        let first_capture_ms = require_nonneg_f64(
            &first["context_usage"]["capture_ms"],
            "initial front context_usage.capture_ms",
        )?;
        let native = json!({
            "snapshot": {
                "id": parent_id,
                "relationship": "followup",
            },
            "questions": questions,
            "readout": {"completed_blocks": block},
            "save_result_snapshot": false,
        });

        let mut rows: Vec<PairedSample> = Vec::with_capacity(pairs);
        for index in 0..(pairs + HARNESS_WARMUP_PAIRS) {
            let mut front_ms = 0.0_f64;
            let mut direct_ms = 0.0_f64;
            let mut local_ms = 0.0_f64;
            let order = if index % 2 == 0 {
                ["front", "direct"]
            } else {
                ["direct", "front"]
            };
            for path in order {
                let (answer, ms) = if path == "front" {
                    checked_post(front, "/v1/decisions", &body).await?
                } else {
                    checked_post(backend, "/v2/decisions", &native).await?
                };
                let label = if path == "front" {
                    "warm front decision"
                } else {
                    "direct backend decision"
                };
                validate_harness_decision_response(
                    &answer,
                    label,
                    &model_id,
                    &profile,
                    Some(&parent_id),
                    questions,
                )?;
                if answer["answers"] != first["answers"] {
                    return Err(BenchError::failed("answer parity failed"));
                }
                if path == "front" {
                    front_ms = ms;
                    local_ms =
                        require_nonneg_f64(&answer["timing"]["local_ms"], "front timing.local_ms")?;
                    if automatic {
                        if answer["context_usage"]["cache"].as_str() != Some("hit") {
                            return Err(BenchError::failed(format!(
                                "expected automatic cache hit, got {:?}",
                                answer["context_usage"]["cache"]
                            )));
                        }
                        if answer["context_usage"]["capture_ms_this_request"].as_f64() != Some(0.0)
                        {
                            return Err(BenchError::failed(format!(
                                "expected capture_ms_this_request == 0, got {:?}",
                                answer["context_usage"]["capture_ms_this_request"]
                            )));
                        }
                    }
                } else {
                    direct_ms = ms;
                }
            }
            if index >= HARNESS_WARMUP_PAIRS {
                rows.push(PairedSample {
                    direct_ms,
                    front_ms,
                    local_ms: Some(local_ms),
                });
            }
        }

        let warm_stats = paired_bootstrap_summary(&rows)?;
        let capture_stats = paired_bootstrap_summary(&captures)?;
        Ok(json!({
            "profile": profile,
            "checkpoint": block,
            "question_count": questions.len(),
            "request_sha256": python_sorted_json_sha256(request),
            "answer_parity": true,
            "automatic": automatic,
            "first_front_request_ms": first_ms,
            "first_front_capture_ms": first_capture_ms,
            "warm_pairs": pairs,
            "capture_pairs": capture_pairs,
            "warm": warm_stats,
            "capture": capture_stats,
            "warm_samples": rows,
            "capture_samples": captures,
        }))
    }
    .await;

    let cleanup = match owned_handle {
        Some(ref handle) => Some(checked_delete(front, &format!("/v1/contexts/{handle}")).await),
        None => None,
    };
    front.clear_cookies();
    match warm_outcome {
        Ok(report) => {
            if let Some(res) = cleanup {
                res?;
            }
            Ok(report)
        }
        Err(err) => Err(err),
    }
}

#[cfg(feature = "server")]
fn load_harness_cases(options: &BenchHarnessOptions) -> Result<(Value, String, Value)> {
    let hello_text = fs::read_to_string(&options.hello).map_err(|err| {
        BenchError::config(format!(
            "cannot read hello fixture {}: {err}",
            options.hello.display()
        ))
    })?;
    let hello = parse_strict_json(&hello_text).map_err(|err| {
        BenchError::config(format!(
            "invalid JSON in {}: {err}",
            options.hello.display()
        ))
    })?;
    let simple = json!({
        "state": hello
            .get("state")
            .ok_or_else(|| BenchError::config("hello fixture missing state"))?,
        "questions": {
            "route": hello
                .get("questions")
                .and_then(|q| q.get("route"))
                .ok_or_else(|| BenchError::config("hello fixture missing questions.route"))?,
        },
    });

    let suite_text = fs::read_to_string(&options.guardrail_suite).map_err(|err| {
        BenchError::config(format!(
            "cannot read guardrail suite {}: {err}",
            options.guardrail_suite.display()
        ))
    })?;
    let suite = parse_strict_json(&suite_text).map_err(|err| {
        BenchError::config(format!(
            "invalid JSON in {}: {err}",
            options.guardrail_suite.display()
        ))
    })?;
    let cases = suite
        .get("cases")
        .and_then(Value::as_array)
        .filter(|arr| !arr.is_empty())
        .ok_or_else(|| BenchError::config("guardrail suite has no cases"))?;

    // Match Python `max(cases, key=lambda c: len(c["request"]["questions"]))` (first maximum).
    let mut best_case: Option<(&Value, usize)> = None;
    for case in cases {
        let count = case
            .get("request")
            .and_then(|r| r.get("questions"))
            .and_then(Value::as_object)
            .map_or(0, Map::len);
        if best_case.is_none_or(|(_, best)| count > best) {
            best_case = Some((case, count));
        }
    }
    let complex_case = best_case.unwrap().0;
    let complex_name = complex_case
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| BenchError::config("complex guardrail case missing name"))?
        .to_owned();
    let complex_request = complex_case
        .get("request")
        .cloned()
        .ok_or_else(|| BenchError::config("complex guardrail case missing request"))?;
    Ok((simple, complex_name, complex_request))
}

/// Run the full `bench_harness` benchmark against prepared [`HttpClient`] instances.
///
/// Works against live HTTP/UDS services or in-process Axum routers for offline testing.
#[cfg(feature = "server")]
pub async fn run_bench_harness_clients(
    front: &HttpClient,
    backend: &HttpClient,
    transport: &str,
    options: &BenchHarnessOptions,
) -> Result<Value> {
    if options.pairs < 10 || options.capture_pairs < 1 {
        return Err(BenchError::config(
            "at least ten decision pairs and one capture pair are required",
        ));
    }
    let (simple, complex_name, complex_request) = load_harness_cases(options)?;
    checked_get(front, "/health").await?;

    let mut cases_map = Map::new();
    let automatic = options.mode == BenchHarnessMode::Automatic;
    for (name, request) in [("simple", simple), ("complex", complex_request)] {
        let result = measure_harness_case(
            front,
            backend,
            &request,
            options.pairs,
            options.capture_pairs,
            automatic,
        )
        .await?;
        println!(
            "{}",
            json!({
                "case": name,
                "transport": transport,
                "warm": result["warm"],
                "capture": result["capture"],
            })
        );
        cases_map.insert(name.to_owned(), result);
    }
    checked_get(backend, "/health").await?;

    let results = json!({
        "transport": transport,
        "mode": options.mode.as_str(),
        "complex_case": complex_name,
        "cases": Value::Object(cases_map),
        "method": "Alternating order, five warm-up pairs, same parent per case, persistent clients.",
    });
    write_json_pretty(&options.output, &results)?;
    Ok(results)
}

/// Entry point for `sidepull bench harness`.
#[cfg(feature = "server")]
pub async fn run_bench_harness(options: &BenchHarnessOptions) -> Result<Value> {
    if !options.timeout_secs.is_finite() || options.timeout_secs <= 0.0 {
        return Err(BenchError::config(
            "--timeout must be a positive finite number",
        ));
    }
    let timeout = Duration::from_secs_f64(options.timeout_secs);
    let front = HttpClient::from_origin(&options.front, None, timeout)?;
    let backend =
        HttpClient::from_origin(&options.backend, options.backend_uds.as_deref(), timeout)?;
    crate::research::service_preflight(
        "bench harness",
        format_args!(
            "Two cases, each with five warm-up pairs, {} decision pairs and {} capture pairs",
            options.pairs, options.capture_pairs
        ),
    );
    let transport = if options.backend_uds.is_some() {
        "unix"
    } else {
        "tcp"
    };
    run_bench_harness_clients(&front, &backend, transport, options).await
}

// ---------------------------------------------------------------------------
// 3. benchmark_micro_deliberation (scripts/unridden/benchmark_micro_deliberation.py)
// ---------------------------------------------------------------------------

pub const DEFAULT_MICRO_DELIBERATION_SUITES: &[&str] = &[
    "examples/usecases/candidate-span-and-date-extraction.json",
    "examples/usecases/passage-rerank-and-line-search.json",
];

/// Specification of one benchmark arm in `benchmark_micro_deliberation`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeliberationArmSpec {
    pub name: &'static str,
    pub mode: DeliberationMode,
    pub continuation: ContinuationMode,
    pub rider_max_tokens: u64,
}

/// Default five arms matching `scripts/unridden/benchmark_micro_deliberation.py::ARMS`.
pub const DEFAULT_DELIBERATION_ARMS: &[DeliberationArmSpec] = &[
    DeliberationArmSpec {
        name: "single_pass",
        mode: DeliberationMode::SinglePass,
        continuation: ContinuationMode::StateEvalChild,
        rider_max_tokens: 8,
    },
    DeliberationArmSpec {
        name: "discrete_state_eval",
        mode: DeliberationMode::DiscreteTwoStage,
        continuation: ContinuationMode::StateEvalChild,
        rider_max_tokens: 8,
    },
    DeliberationArmSpec {
        name: "discrete_context_instr",
        mode: DeliberationMode::DiscreteTwoStage,
        continuation: ContinuationMode::ContextInstructions,
        rider_max_tokens: 8,
    },
    DeliberationArmSpec {
        name: "micro_rider_8",
        mode: DeliberationMode::MicroRider,
        continuation: ContinuationMode::ContextInstructions,
        rider_max_tokens: 8,
    },
    DeliberationArmSpec {
        name: "micro_rider_16",
        mode: DeliberationMode::MicroRider,
        continuation: ContinuationMode::ContextInstructions,
        rider_max_tokens: 16,
    },
];

/// Raw counters collected for one deliberation benchmark arm before summarization.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DeliberationArmAccumulator {
    pub correct: usize,
    pub questions: usize,
    pub cases_all_correct: usize,
    pub cases: usize,
    pub rescues_vs_single: usize,
    pub reversals_vs_single: usize,
    pub triggered_stage2_cases: usize,
    pub decision_output_tokens: u64,
    pub rider_generated_tokens: u64,
    pub latencies_ms: Vec<f64>,
}

/// Summarized metrics for one deliberation benchmark arm matching
/// `benchmark_micro_deliberation.py::_summarize_arm_Map`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DeliberationArmSummary {
    pub correct: usize,
    pub questions: usize,
    pub accuracy: f64,
    pub cases_all_correct: usize,
    pub cases: usize,
    pub case_accuracy: f64,
    pub rescues_vs_single: usize,
    pub reversals_vs_single: usize,
    pub net_gain_vs_single: i64,
    pub triggered_stage2_cases: usize,
    pub decision_output_tokens: u64,
    pub rider_generated_tokens: u64,
    pub median_ms: f64,
    pub mean_ms: f64,
}

/// Summarize one deliberation benchmark arm, handling empty arms and negative net gains
/// (`reversals_vs_single > rescues_vs_single`) cleanly.
pub fn summarize_deliberation_arm(
    row: &DeliberationArmAccumulator,
) -> Result<DeliberationArmSummary> {
    if !row.latencies_ms.iter().all(|v| v.is_finite()) {
        return Err(BenchError::config(
            "deliberation arm latencies_ms must contain only finite values",
        ));
    }
    let accuracy = if row.questions > 0 {
        round_ties_even_digits(row.correct as f64 / row.questions as f64, 4)
    } else {
        0.0
    };
    let case_accuracy = if row.cases > 0 {
        round_ties_even_digits(row.cases_all_correct as f64 / row.cases as f64, 4)
    } else {
        0.0
    };
    let (median, mean) = if row.latencies_ms.is_empty() {
        (0.0, 0.0)
    } else {
        (
            round_ties_even_digits(median_ms(&row.latencies_ms)?, 2),
            round_ties_even_digits(fmean(&row.latencies_ms)?, 2),
        )
    };
    let net_gain = i64::try_from(row.rescues_vs_single)
        .map_err(|_| BenchError::config("rescues_vs_single exceeds i64"))?
        - i64::try_from(row.reversals_vs_single)
            .map_err(|_| BenchError::config("reversals_vs_single exceeds i64"))?;

    Ok(DeliberationArmSummary {
        correct: row.correct,
        questions: row.questions,
        accuracy,
        cases_all_correct: row.cases_all_correct,
        cases: row.cases,
        case_accuracy,
        rescues_vs_single: row.rescues_vs_single,
        reversals_vs_single: row.reversals_vs_single,
        net_gain_vs_single: net_gain,
        triggered_stage2_cases: row.triggered_stage2_cases,
        decision_output_tokens: row.decision_output_tokens,
        rider_generated_tokens: row.rider_generated_tokens,
        median_ms: median,
        mean_ms: mean,
    })
}

/// Summarize an ordered map of deliberation arms in insertion order.
pub fn summarize_deliberation_arms(
    raw: &OrderedMap<DeliberationArmAccumulator>,
) -> Result<OrderedMap<DeliberationArmSummary>> {
    let mut out = OrderedMap::with_capacity(raw.len());
    for (name, acc) in raw.iter() {
        out.insert(name.to_owned(), summarize_deliberation_arm(acc)?);
    }
    Ok(out)
}

fn parse_case_questions(case: &SuiteCase) -> Result<OrderedMap<GateQuestion>> {
    let raw_questions = case.request.get("questions").ok_or_else(|| {
        BenchError::config(format!("case {:?} missing request.questions", case.name))
    })?;
    serde_json::from_value(raw_questions.clone()).map_err(|err| {
        BenchError::config(format!(
            "case {:?} has invalid deliberation questions: {err}",
            case.name
        ))
    })
}

/// Offline `--dry-run` validation and question-family planning for micro-deliberation suites.
pub fn dry_run_micro_deliberation(suites: &[Suite]) -> Result<Value> {
    let mut rows = Vec::with_capacity(suites.len());
    for suite in suites {
        let mut families: BTreeMap<String, usize> = BTreeMap::new();
        let mut aux_count = 0usize;
        for case in &suite.cases {
            let questions = parse_case_questions(case)?;
            let plan = plan_two_stage_questions(&questions);
            *families.entry(plan.family.as_str().to_owned()).or_insert(0) += 1;
            aux_count += plan.auxiliary_questions.len();
        }
        println!(
            "dry-run {}: {} cases, families={:?}, total_aux_questions={aux_count}",
            suite.slug,
            suite.cases.len(),
            families
        );
        rows.push(json!({
            "suite": suite.slug,
            "cases": suite.cases.len(),
            "families": families,
            "total_aux_questions": aux_count,
        }));
    }
    Ok(json!({
        "dry_run": true,
        "suites": rows,
    }))
}

/// Snapshot service boundary needed by `run_micro_deliberation_with_service`.
///
/// Implemented directly for [`Snapshots`] and easily mocked for offline CPU tests.
pub trait MicroDeliberationService: DeliberationBackend {
    fn model_sha256(&self) -> String;
    fn runtime_sha256(&self) -> String;
    fn profile_name(&self) -> String;
    fn final_block(&self) -> u64;

    fn create_context_snapshot(
        &self,
        state: &Value,
        checkpoint: u64,
        ttl_seconds: u64,
    ) -> impl Future<Output = Result<String>> + Send;
}

impl MicroDeliberationService for Snapshots {
    fn model_sha256(&self) -> String {
        self.profile()["model_sha256"]
            .as_str()
            .unwrap_or_default()
            .to_owned()
    }

    fn runtime_sha256(&self) -> String {
        self.profile()["runtime_sha256"]
            .as_str()
            .unwrap_or_default()
            .to_owned()
    }

    fn profile_name(&self) -> String {
        self.profile()["profile"]
            .as_str()
            .unwrap_or_default()
            .to_owned()
    }

    fn final_block(&self) -> u64 {
        self.profile()["n_layer"].as_u64().unwrap_or(0)
    }

    async fn create_context_snapshot(
        &self,
        state: &Value,
        checkpoint: u64,
        ttl_seconds: u64,
    ) -> Result<String> {
        let created = self
            .create(json!({
                "input": {"kind": "context", "state": state},
                "checkpoints": [checkpoint],
                "ttl_seconds": ttl_seconds,
            }))
            .await?;
        created
            .get("snapshots")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(|row| row.get("id"))
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| BenchError::failed("snapshot create response missing snapshots[0].id"))
    }
}

fn score_case_arm(
    suite_slug: &str,
    case: &SuiteCase,
    answers: &OrderedMap<GateAnswer>,
) -> Result<(usize, usize, Map<String, Value>)> {
    let mut correct_count = 0usize;
    let mut total_count = 0usize;
    let mut per_question = Map::new();
    for target in &case.targets {
        let ans = answers.get(&target.qid).ok_or_else(|| {
            BenchError::failed(format!(
                "deliberation answer missing question {:?}",
                target.qid
            ))
        })?;
        let ans_val = serde_json::to_value(ans)
            .map_err(|err| BenchError::failed(format!("cannot serialize answer: {err}")))?;
        let outcome = score_answer(suite_slug, case, target, &ans_val)?;
        total_count += 1;
        if outcome.correct {
            correct_count += 1;
        }
        per_question.insert(
            target.qid.clone(),
            json!({
                "got": outcome.got,
                "expected": outcome.expected,
                "correct": outcome.correct,
                "confidence": round_ties_even_digits(outcome.confidence, 4),
            }),
        );
    }
    Ok((correct_count, total_count, per_question))
}

fn arm_totals_to_map(
    arms: &[DeliberationArmSpec],
    buckets: &[DeliberationArmAccumulator],
) -> OrderedMap<DeliberationArmAccumulator> {
    let mut map = OrderedMap::with_capacity(arms.len());
    for (arm, acc) in arms.iter().zip(buckets.iter()) {
        map.insert(arm.name.to_owned(), acc.clone());
    }
    map
}

/// Run the micro-deliberation benchmark loop against any [`MicroDeliberationService`].
///
/// Works offline against mock services in unit tests and live against [`Snapshots`].
pub async fn run_micro_deliberation_with_service<S: MicroDeliberationService>(
    service: &S,
    model_path: &Path,
    suites: &[Suite],
    arms: &[DeliberationArmSpec],
) -> Result<Value> {
    if arms.is_empty() {
        return Err(BenchError::config(
            "at least one deliberation arm is required",
        ));
    }
    let final_block = service.final_block();
    if !(1..=256).contains(&final_block) {
        return Err(BenchError::failed(format!(
            "service reported invalid final_block {final_block}"
        )));
    }

    let mut suite_reports = Map::new();
    let mut overall_totals: Vec<DeliberationArmAccumulator> =
        vec![DeliberationArmAccumulator::default(); arms.len()];

    for suite in suites {
        let mut suite_totals: Vec<DeliberationArmAccumulator> =
            vec![DeliberationArmAccumulator::default(); arms.len()];
        let mut case_records: Vec<Value> = Vec::with_capacity(suite.cases.len());

        for case in &suite.cases {
            let state = case
                .request
                .get("state")
                .ok_or_else(|| BenchError::config(format!("case {:?} missing state", case.name)))?;
            let questions = parse_case_questions(case)?;
            let ctx_id = service
                .create_context_snapshot(state, final_block, 600)
                .await?;

            let case_outcome: Result<Value> = async {
                let mut evaluated = Vec::with_capacity(arms.len());
                let mut baseline_idx: Option<usize> = None;

                for (arm_idx, arm) in arms.iter().enumerate() {
                    let cfg = DeliberationConfig {
                        context_snapshot_id: ctx_id.clone(),
                        readout_blocks: final_block,
                        mode: arm.mode,
                        continuation: arm.continuation,
                        rider_max_tokens: arm.rider_max_tokens,
                        owner: "bench".to_owned(),
                    };
                    let res = run_two_stage_deliberation(service, &questions, &cfg).await?;
                    if res.response.usage.output_tokens != 0 {
                        return Err(BenchError::failed(
                            "deliberation decision readout reported nonzero output_tokens",
                        ));
                    }
                    let (corr, tot, q_map) =
                        score_case_arm(&suite.slug, case, &res.response.answers)?;
                    if arm.name == "single_pass" {
                        baseline_idx = Some(arm_idx);
                    }
                    evaluated.push((arm_idx, arm, res, corr, tot, q_map));
                }

                let baseline_correct: HashMap<String, bool> = evaluated
                    .get(baseline_idx.unwrap_or(0))
                    .map(|(_, _, _, _, _, q_map)| {
                        q_map
                            .iter()
                            .map(|(qid, info)| {
                                (qid.clone(), info["correct"].as_bool().unwrap_or(false))
                            })
                            .collect()
                    })
                    .unwrap_or_default();

                let mut arm_outcomes = Map::new();
                for (arm_idx, arm, res, corr, tot, q_map) in evaluated {
                    let mut rescues = 0usize;
                    let mut reversals = 0usize;
                    for (qid, info) in &q_map {
                        let base_ok = *baseline_correct.get(qid).unwrap_or(&false);
                        let now_ok = info["correct"].as_bool().unwrap_or(false);
                        if !base_ok && now_ok {
                            rescues += 1;
                        } else if base_ok && !now_ok {
                            reversals += 1;
                        }
                    }

                    for bucket in [&mut suite_totals[arm_idx], &mut overall_totals[arm_idx]] {
                        bucket.correct += corr;
                        bucket.questions += tot;
                        bucket.cases += 1;
                        if corr == tot {
                            bucket.cases_all_correct += 1;
                        }
                        bucket.rescues_vs_single += rescues;
                        bucket.reversals_vs_single += reversals;
                        if res.deliberation.triggered_stage2 {
                            bucket.triggered_stage2_cases += 1;
                        }
                        bucket.decision_output_tokens += res.response.usage.output_tokens;
                        bucket.rider_generated_tokens += res.deliberation.rider_generated_tokens;
                        bucket.latencies_ms.push(res.deliberation.total_ms);
                    }

                    arm_outcomes.insert(
                        arm.name.to_owned(),
                        json!({
                            "correct": corr,
                            "total": tot,
                            "rescues": rescues,
                            "reversals": reversals,
                            "triggered_stage2": res.deliberation.triggered_stage2,
                            "stage2_questions": res.deliberation.stage2_question_ids,
                            "note": res.deliberation.deliberation_note,
                            "rider_tokens": res.deliberation.rider_generated_tokens,
                            "total_ms": round_ties_even_digits(res.deliberation.total_ms, 2),
                            "questions": Value::Object(q_map),
                        }),
                    );
                }

                Ok(json!({
                    "case": case.name,
                    "arms": Value::Object(arm_outcomes),
                }))
            }
            .await;

            let delete_res = service.delete(&ctx_id).await;
            let record = case_outcome?;
            delete_res?;
            case_records.push(record);
        }

        let suite_summary = summarize_deliberation_arms(&arm_totals_to_map(arms, &suite_totals))?;
        suite_reports.insert(
            suite.slug.clone(),
            json!({
                "summary": suite_summary,
                "cases": case_records,
            }),
        );
    }

    let overall_summary = summarize_deliberation_arms(&arm_totals_to_map(arms, &overall_totals))?;
    Ok(json!({
        "model_path": model_path.display().to_string(),
        "model_sha256": service.model_sha256(),
        "runtime_sha256": service.runtime_sha256(),
        "profile": service.profile_name(),
        "final_block": final_block,
        "overall": overall_summary,
        "suites": Value::Object(suite_reports),
    }))
}

/// Options for `sidepull bench micro-deliberation`.
#[derive(Clone, Debug)]
pub struct BenchmarkMicroDeliberationOptions {
    pub suites: Vec<PathBuf>,
    pub worker: Option<PathBuf>,
    pub manifest: PathBuf,
    pub model: PathBuf,
    pub profile: String,
    pub context_size: usize,
    pub batch_size: usize,
    pub ubatch_size: usize,
    pub threads: usize,
    pub out: Option<PathBuf>,
    pub dry_run: bool,
    pub allow_cpu: bool,
    pub allow_gpu: bool,
}

impl Default for BenchmarkMicroDeliberationOptions {
    fn default() -> Self {
        Self {
            suites: DEFAULT_MICRO_DELIBERATION_SUITES
                .iter()
                .map(PathBuf::from)
                .collect(),
            worker: None,
            manifest: PathBuf::from("build/api-snapshot-worker/build.json"),
            model: PathBuf::from("models/gemma-4-E4B-it-UD-Q4_K_XL.gguf"),
            profile: FULL_PROFILE.to_owned(),
            context_size: 2048,
            batch_size: 256,
            ubatch_size: 256,
            threads: NativeConfig::DEFAULT_THREADS,
            out: None,
            dry_run: false,
            allow_cpu: false,
            allow_gpu: false,
        }
    }
}

/// Entry point for `sidepull bench micro-deliberation`.
pub async fn run_benchmark_micro_deliberation(
    options: &BenchmarkMicroDeliberationOptions,
) -> Result<Value> {
    if options.profile != FULL_PROFILE && options.profile != SPLIT_PROFILE {
        return Err(BenchError::config(format!(
            "unsupported snapshot profile {:?}; expected {:?} or {:?}",
            options.profile, FULL_PROFILE, SPLIT_PROFILE
        )));
    }
    if options.dry_run {
        return dry_run_micro_deliberation(&load_suites(&options.suites)?);
    }
    benchmark_preflight(
        "bench micro-deliberation",
        &options.model,
        options.threads,
        options.allow_cpu,
        options.allow_gpu,
        format_args!(
            "Compare {} deliberation arms across all selected cases",
            DEFAULT_DELIBERATION_ARMS.len()
        ),
    )?;
    let suites = load_suites(&options.suites)?;

    let model_resolved = options.model.canonicalize().map_err(|err| {
        BenchError::config(format!(
            "cannot resolve model {}: {err}",
            options.model.display()
        ))
    })?;
    let manifest_resolved = options.manifest.canonicalize().map_err(|err| {
        BenchError::config(format!(
            "cannot resolve manifest {}: {err}",
            options.manifest.display()
        ))
    })?;
    let worker_resolved = match &options.worker {
        Some(path) => Some(path.canonicalize().map_err(|err| {
            BenchError::config(format!("cannot resolve worker {}: {err}", path.display()))
        })?),
        None => None,
    };

    let tmp_store = TempDirGuard::new("sidepull-delib")?;
    let cfg = SnapshotConfig {
        native: NativeConfig {
            manifest: manifest_resolved,
            worker: worker_resolved,
            model: model_resolved.clone(),
            gpu: options.allow_gpu,
            context_size: options.context_size,
            batch_size: options.batch_size,
            ubatch_size: options.ubatch_size,
            threads: options.threads,
            request_timeout: Duration::from_secs(120),
            startup_timeout: Duration::from_secs(180),
            log: PathBuf::from(CANONICAL_WORKER_LOG),
            ..NativeConfig::default()
        },
        store: tmp_store.path().to_path_buf(),
        host_bytes: 2 * (1u64 << 30),
        default_ttl: 600,
        profile: options.profile.clone(),
        reference: false,
    };

    let service = Snapshots::start(cfg).await?;
    let report = run_micro_deliberation_with_service(
        &service,
        &model_resolved,
        &suites,
        DEFAULT_DELIBERATION_ARMS,
    )
    .await;
    service.close().await;
    let report = report?;

    if let Some(out) = &options.out {
        write_json_pretty(out, &report)?;
    }

    println!("\n=== OVERALL SUMMARY ===");
    if let Some(overall) = report.get("overall").and_then(Value::as_object) {
        for (arm_name, stats) in overall {
            let correct = stats["correct"].as_u64().unwrap_or(0);
            let questions = stats["questions"].as_u64().unwrap_or(0);
            let accuracy = stats["accuracy"].as_f64().unwrap_or(0.0) * 100.0;
            let cases_ok = stats["cases_all_correct"].as_u64().unwrap_or(0);
            let cases = stats["cases"].as_u64().unwrap_or(0);
            let case_acc = stats["case_accuracy"].as_f64().unwrap_or(0.0) * 100.0;
            let net = stats["net_gain_vs_single"].as_i64().unwrap_or(0);
            let rescues = stats["rescues_vs_single"].as_u64().unwrap_or(0);
            let reversals = stats["reversals_vs_single"].as_u64().unwrap_or(0);
            let stage2 = stats["triggered_stage2_cases"].as_u64().unwrap_or(0);
            let rider_tok = stats["rider_generated_tokens"].as_u64().unwrap_or(0);
            let median = stats["median_ms"].as_f64().unwrap_or(0.0);
            println!(
                "  {arm_name:<24}: {correct}/{questions} ({accuracy:.2}%), \
cases={cases_ok}/{cases} ({case_acc:.1}%), \
net={net:+}, (+{rescues}/-{reversals}), \
stage2={stage2}/{cases}, rider_tok={rider_tok}, median={median:.1}ms"
            );
        }
    }

    Ok(report)
}
