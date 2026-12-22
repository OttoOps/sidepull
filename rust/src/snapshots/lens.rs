//! Task-general Block-18 Tuned Lens projection and zero-recompute suffix handoff.
//!
//! Faithful pure-Rust port of `unridden/api/snapshots/lens.py`. Implements the
//! affine residual translator:
//!     `h_hat_30 = W @ h_18 + b`, with `W = I + delta_W` (ridge shrinkage toward identity)
//! followed by the model's exact final RMSNorm (`output_norm`), single-token label
//! unembedding rows (`output.weight[label_token_ids]`), and Gemma 4 final logit
//! softcapping (`f_final_logit_softcapping = 30.0`).
//!
//! Research module only: the served `/v2` `Snapshots` HTTP API continues to refuse
//! unvalidated block-18 early readout and tuned-lens workers until frozen release
//! gates pass (AGENTS.md invariant).

use crate::{
    gate::{
        GateError, entropy_concentration, is_sha256_hex, logit_margin,
        nll_for_logits as gate_nll_for_logits, stable_softmax,
    },
    mapping::{best, neumaier_sum},
    semif::parse_strict_json,
};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    fmt,
    fs::{self, File},
    io::{self, Read, Seek, SeekFrom},
    path::Path,
};

/// Wire schema version for serialized Tuned Lens artifacts.
pub const TUNED_LENS_SCHEMA_VERSION: &str = "tuned-lens-v1";
/// Split snapshot profile required for block-18 Tuned Lens projection.
pub const SPLIT_PROFILE_ID: &str = "split18-30-v1";
/// Default source block for split18-30-v1 residual projection.
pub const DEFAULT_SOURCE_BLOCK: usize = 18;
/// Default target block for split18-30-v1 residual projection.
pub const DEFAULT_TARGET_BLOCK: usize = 30;
/// Default hidden width on Gemma 4 26B-A4B.
pub const DEFAULT_N_EMBD: usize = 2816;
/// Default RMSNorm epsilon matching Gemma 4.
pub const DEFAULT_RMS_NORM_EPS: f64 = 1e-6;
/// Default final logit softcapping matching Gemma 4.
pub const DEFAULT_FINAL_LOGIT_SOFTCAPPING: f64 = 30.0;
/// Default L2 ridge regularization weight toward the identity residual stream.
pub const DEFAULT_RIDGE_ALPHA: f64 = 100.0;
/// Default L2 ridge regularization for least-squares unembedding recovery.
pub const DEFAULT_UNEMBED_RIDGE_ALPHA: f64 = 1e-4;
/// Default minimum top-1 vs top-2 logit margin for early exit at block 18.
pub const DEFAULT_MIN_LOGIT_MARGIN: f64 = 1.25;
/// Default minimum entropy concentration for early exit at block 18.
pub const DEFAULT_MIN_ENTROPY_CONCENTRATION: f64 = 0.35;
/// Default release-gate threshold for overall top-1 agreement.
pub const DEFAULT_MIN_TOP1_AGREEMENT: f64 = 0.85;
/// Default release-gate upper bound for mean KL divergence.
pub const DEFAULT_MAX_MEAN_KL: f64 = 0.15;
/// Default release-gate threshold for gated top-1 agreement.
pub const DEFAULT_MIN_GATED_AGREEMENT: f64 = 0.92;
/// Default release-gate threshold for gated early-exit coverage.
pub const DEFAULT_MIN_GATED_COVERAGE: f64 = 0.30;

/// Dense 2D row-major float matrix.
pub type Matrix = Vec<Vec<f64>>;
/// Dense 1D float vector.
pub type Vector = Vec<f64>;

/// Error returned by Tuned Lens validation, math, GGUF extraction, or I/O routines.
#[derive(Debug)]
pub enum LensError {
    Invalid(String),
    Io(io::Error),
}

impl LensError {
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid(message.into())
    }
}

impl fmt::Display for LensError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) => f.write_str(message),
            Self::Io(err) => fmt::Display::fmt(err, f),
        }
    }
}

impl std::error::Error for LensError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::Invalid(_) => None,
        }
    }
}

impl From<io::Error> for LensError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<GateError> for LensError {
    fn from(err: GateError) -> Self {
        match err {
            GateError::Invalid(message) => Self::Invalid(message),
            GateError::Io(io_err) => Self::Io(io_err),
        }
    }
}

pub type Result<T> = std::result::Result<T, LensError>;

/// Readout source reported by block-18 Tuned Lens cascade branch evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReadoutSource {
    #[serde(rename = "block_30")]
    Block30,
    #[serde(rename = "tuned_lens_18")]
    TunedLens18,
    #[serde(rename = "cascade_fallback_30")]
    CascadeFallback30,
}

impl ReadoutSource {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Block30 => "block_30",
            Self::TunedLens18 => "tuned_lens_18",
            Self::CascadeFallback30 => "cascade_fallback_30",
        }
    }
}

impl fmt::Display for ReadoutSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

fn checked_shape_prod(shape: &[usize]) -> Result<usize> {
    if shape.is_empty() || shape.len() > 2 {
        return Err(LensError::invalid(
            "tensor shape must have 1 or 2 dimensions",
        ));
    }
    let mut total: usize = 1;
    for &dim in shape {
        if dim == 0 {
            return Err(LensError::invalid("tensor dimensions must be positive"));
        }
        total = total
            .checked_mul(dim)
            .ok_or_else(|| LensError::invalid("tensor shape product overflow"))?;
    }
    Ok(total)
}

fn ensure_finite_slice(values: &[f64], label: &str) -> Result<()> {
    if values.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(LensError::invalid(format!(
            "{label} contains non-finite values"
        )))
    }
}

/// Compensated dot product matching CPython 3.12+ float `sum()`.
pub fn dot(left: &[f64], right: &[f64]) -> Result<f64> {
    if left.len() != right.len() {
        return Err(LensError::invalid(format!(
            "dot product length mismatch: {} vs {}",
            left.len(),
            right.len()
        )));
    }
    let val = neumaier_sum(left.iter().zip(right.iter()).map(|(&a, &b)| a * b));
    if !val.is_finite() {
        return Err(LensError::invalid("dot product produced non-finite value"));
    }
    Ok(val)
}

/// Solve `gram @ X = rhs` for SPD `gram` (`n x n`) and `rhs` (`n x m`) via Cholesky.
pub fn cholesky_solve(gram: &[Vector], rhs: &[Vector]) -> Result<Matrix> {
    let n = gram.len();
    if n == 0 {
        return Err(LensError::invalid("gram matrix must be non-empty"));
    }
    if rhs.len() != n {
        return Err(LensError::invalid(format!(
            "rhs row count {} does not match gram size {n}",
            rhs.len()
        )));
    }
    for (idx, row) in gram.iter().enumerate() {
        if row.len() != n {
            return Err(LensError::invalid(format!(
                "gram row {idx} length {} does not match {n}",
                row.len()
            )));
        }
        ensure_finite_slice(row, "gram")?;
    }
    let m = rhs[0].len();
    for (idx, row) in rhs.iter().enumerate() {
        if row.len() != m {
            return Err(LensError::invalid(format!(
                "rhs row {idx} length {} does not match {m}",
                row.len()
            )));
        }
        ensure_finite_slice(row, "rhs")?;
    }

    let mut lower: Matrix = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = gram[i][j];
            for (&l_ik, &l_jk) in lower[i][..j].iter().zip(lower[j][..j].iter()) {
                s -= l_ik * l_jk;
            }
            if i == j {
                lower[i][j] = s.max(1e-12).sqrt();
            } else {
                lower[i][j] = s / lower[j][j];
            }
        }
    }

    // Forward substitution: L @ Z = rhs
    let mut z: Matrix = vec![vec![0.0; m]; n];
    for i in 0..n {
        let inv_diag = 1.0 / lower[i][i];
        let mut z_i = rhs[i].clone();
        for k in 0..i {
            let l_ik = lower[i][k];
            if l_ik != 0.0 {
                let z_k = &z[k];
                for col in 0..m {
                    z_i[col] -= l_ik * z_k[col];
                }
            }
        }
        for val in &mut z_i {
            *val *= inv_diag;
        }
        z[i] = z_i;
    }

    // Backward substitution: L^T @ X = Z
    let mut out: Matrix = vec![vec![0.0; m]; n];
    for i in (0..n).rev() {
        let inv_diag = 1.0 / lower[i][i];
        let mut x_i = z[i].clone();
        for k in (i + 1)..n {
            let l_ki = lower[k][i];
            if l_ki != 0.0 {
                let x_k = &out[k];
                for col in 0..m {
                    x_i[col] -= l_ki * x_k[col];
                }
            }
        }
        for val in &mut x_i {
            *val *= inv_diag;
        }
        out[i] = x_i;
    }

    Ok(out)
}

fn default_f32() -> String {
    "f32".to_owned()
}

fn default_little() -> String {
    "little".to_owned()
}

fn default_schema_version() -> String {
    TUNED_LENS_SCHEMA_VERSION.to_owned()
}

fn default_profile() -> String {
    SPLIT_PROFILE_ID.to_owned()
}

fn default_source_block() -> usize {
    DEFAULT_SOURCE_BLOCK
}

fn default_target_block() -> usize {
    DEFAULT_TARGET_BLOCK
}

fn default_n_embd() -> usize {
    DEFAULT_N_EMBD
}

fn default_rms_norm_eps() -> f64 {
    DEFAULT_RMS_NORM_EPS
}

fn default_final_logit_softcapping() -> f64 {
    DEFAULT_FINAL_LOGIT_SOFTCAPPING
}

fn default_ridge_alpha() -> f64 {
    DEFAULT_RIDGE_ALPHA
}

fn default_min_logit_margin() -> f64 {
    DEFAULT_MIN_LOGIT_MARGIN
}

fn default_min_entropy_concentration() -> f64 {
    DEFAULT_MIN_ENTROPY_CONCENTRATION
}

/// Little-endian IEEE-754 float32 tensor serialized in base64.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LensTensor {
    #[serde(default = "default_f32")]
    pub dtype: String,
    #[serde(default = "default_little")]
    pub byte_order: String,
    pub shape: Vec<usize>,
    pub base64: String,
}

impl LensTensor {
    /// Validate tensor metadata, base64 encoding, byte length, and float finiteness.
    pub fn validate(&self) -> Result<()> {
        if self.dtype != "f32" {
            return Err(LensError::invalid(format!(
                "unsupported LensTensor dtype {:?}; expected \"f32\"",
                self.dtype
            )));
        }
        if self.byte_order != "little" {
            return Err(LensError::invalid(format!(
                "unsupported LensTensor byte_order {:?}; expected \"little\"",
                self.byte_order
            )));
        }
        if self.base64.is_empty() {
            return Err(LensError::invalid("LensTensor base64 must be non-empty"));
        }
        let count = checked_shape_prod(&self.shape)?;
        let expected_bytes = count
            .checked_mul(4)
            .ok_or_else(|| LensError::invalid("LensTensor byte length overflow"))?;
        let raw = BASE64_STANDARD
            .decode(&self.base64)
            .map_err(|_| LensError::invalid("invalid base64 payload in LensTensor"))?;
        if raw.len() != expected_bytes {
            return Err(LensError::invalid(format!(
                "LensTensor byte length {} does not match shape {:?} (expected {expected_bytes} bytes)",
                raw.len(),
                self.shape
            )));
        }
        for &chunk in raw.as_chunks::<4>().0 {
            let value = f32::from_le_bytes(chunk);
            if !value.is_finite() {
                return Err(LensError::invalid(
                    "LensTensor contains non-finite float32 values",
                ));
            }
        }
        Ok(())
    }

    /// Encode a flat float slice as a little-endian float32 `LensTensor`.
    pub fn from_floats(values: &[f64], shape: &[usize]) -> Result<Self> {
        let expected = checked_shape_prod(shape)?;
        if values.len() != expected {
            return Err(LensError::invalid(format!(
                "value count {} does not match shape {shape:?}",
                values.len()
            )));
        }
        let mut raw = Vec::with_capacity(
            expected
                .checked_mul(4)
                .ok_or_else(|| LensError::invalid("LensTensor byte length overflow"))?,
        );
        for &val in values {
            if !val.is_finite() {
                return Err(LensError::invalid(
                    "cannot encode non-finite values into LensTensor",
                ));
            }
            let narrow = val as f32;
            if !narrow.is_finite() {
                return Err(LensError::invalid(
                    "cannot encode non-finite values into LensTensor",
                ));
            }
            raw.extend_from_slice(&narrow.to_le_bytes());
        }
        let tensor = Self {
            dtype: default_f32(),
            byte_order: default_little(),
            shape: shape.to_vec(),
            base64: BASE64_STANDARD.encode(&raw),
        };
        tensor.validate()?;
        Ok(tensor)
    }

    /// Encode a 2D row-major matrix as a little-endian float32 `LensTensor`.
    pub fn from_matrix(rows: &[Vector]) -> Result<Self> {
        if rows.is_empty() || rows[0].is_empty() {
            return Err(LensError::invalid("matrix must be non-empty"));
        }
        let n_rows = rows.len();
        let n_cols = rows[0].len();
        let mut flat = Vec::with_capacity(
            n_rows
                .checked_mul(n_cols)
                .ok_or_else(|| LensError::invalid("matrix size overflow"))?,
        );
        for row in rows {
            if row.len() != n_cols {
                return Err(LensError::invalid("ragged matrix rows"));
            }
            flat.extend_from_slice(row);
        }
        Self::from_floats(&flat, &[n_rows, n_cols])
    }

    /// Decode the tensor into a flat `Vec<f64>` after validating integrity.
    pub fn to_floats(&self) -> Result<Vector> {
        self.validate()?;
        let raw = BASE64_STANDARD
            .decode(&self.base64)
            .map_err(|_| LensError::invalid("invalid base64 payload in LensTensor"))?;
        let mut values = Vec::with_capacity(raw.len() / 4);
        for &chunk in raw.as_chunks::<4>().0 {
            values.push(f64::from(f32::from_le_bytes(chunk)));
        }
        Ok(values)
    }

    /// Decode a 2D tensor into a row-major matrix.
    pub fn to_matrix(&self) -> Result<Matrix> {
        if self.shape.len() != 2 {
            return Err(LensError::invalid(format!(
                "expected 2D tensor, got shape {:?}",
                self.shape
            )));
        }
        let rows = self.shape[0];
        let cols = self.shape[1];
        let flat = self.to_floats()?;
        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            out.push(flat[r * cols..(r + 1) * cols].to_vec());
        }
        Ok(out)
    }

    /// Compute the SHA-256 hex digest of the decoded little-endian float32 payload bytes.
    pub fn raw_sha256_hex(&self) -> Result<String> {
        self.validate()?;
        let raw = BASE64_STANDARD
            .decode(&self.base64)
            .map_err(|_| LensError::invalid("invalid base64 payload in LensTensor"))?;
        Ok(format!("{:x}", Sha256::digest(&raw)))
    }
}

/// Confidence gate controlling early exit at block 18 vs suffix handoff to block 30.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TunedLensGateConfig {
    pub min_logit_margin: f64,
    pub min_entropy_concentration: f64,
}

impl<'de> Deserialize<'de> for TunedLensGateConfig {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Helper {
            #[serde(default = "default_min_logit_margin")]
            min_logit_margin: f64,
            #[serde(default = "default_min_entropy_concentration")]
            min_entropy_concentration: f64,
        }
        let value = Value::deserialize(deserializer)?;
        if !value.is_object() {
            return Err(serde::de::Error::custom(
                "expected JSON object for TunedLensGateConfig",
            ));
        }
        let helper: Helper = serde_json::from_value(value).map_err(serde::de::Error::custom)?;
        Ok(Self {
            min_logit_margin: helper.min_logit_margin,
            min_entropy_concentration: helper.min_entropy_concentration,
        })
    }
}

impl Default for TunedLensGateConfig {
    fn default() -> Self {
        Self {
            min_logit_margin: DEFAULT_MIN_LOGIT_MARGIN,
            min_entropy_concentration: DEFAULT_MIN_ENTROPY_CONCENTRATION,
        }
    }
}

impl TunedLensGateConfig {
    pub fn new(min_logit_margin: f64, min_entropy_concentration: f64) -> Result<Self> {
        let cfg = Self {
            min_logit_margin,
            min_entropy_concentration,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        if !self.min_logit_margin.is_finite() || !(0.0..=30.0).contains(&self.min_logit_margin) {
            return Err(LensError::invalid(
                "min_logit_margin must be finite in [0.0, 30.0]",
            ));
        }
        if !self.min_entropy_concentration.is_finite()
            || !(0.0..=1.0).contains(&self.min_entropy_concentration)
        {
            return Err(LensError::invalid(
                "min_entropy_concentration must be finite in [0.0, 1.0]",
            ));
        }
        Ok(())
    }
}

/// Per-question Tuned Lens gate diagnostics.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TunedLensGateEvaluation {
    pub passed: bool,
    pub logit_margin: f64,
    pub entropy_concentration: f64,
    pub top_probability: f64,
}

impl TunedLensGateEvaluation {
    pub fn validate(&self) -> Result<()> {
        if !self.logit_margin.is_finite() || self.logit_margin < 0.0 {
            return Err(LensError::invalid("logit_margin must be finite and >= 0.0"));
        }
        if !self.entropy_concentration.is_finite()
            || !(0.0..=1.0).contains(&self.entropy_concentration)
        {
            return Err(LensError::invalid(
                "entropy_concentration must be finite in [0.0, 1.0]",
            ));
        }
        if !self.top_probability.is_finite() || !(0.0..=1.0).contains(&self.top_probability) {
            return Err(LensError::invalid(
                "top_probability must be finite in [0.0, 1.0]",
            ));
        }
        Ok(())
    }
}

/// Held-out validation summary required before exposing block-18 readout.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TunedLensReleaseGates {
    pub eval_samples: usize,
    pub top1_agreement: f64,
    pub mean_kl_divergence: f64,
    pub cosine_similarity: f64,
    pub gated_coverage: f64,
    pub gated_top1_agreement: f64,
    pub passed: bool,
}

impl TunedLensReleaseGates {
    pub fn validate(&self) -> Result<()> {
        if self.eval_samples < 1 {
            return Err(LensError::invalid("eval_samples must be at least 1"));
        }
        if !self.top1_agreement.is_finite() || !(0.0..=1.0).contains(&self.top1_agreement) {
            return Err(LensError::invalid(
                "top1_agreement must be finite in [0.0, 1.0]",
            ));
        }
        if !self.mean_kl_divergence.is_finite() || self.mean_kl_divergence < 0.0 {
            return Err(LensError::invalid(
                "mean_kl_divergence must be finite and >= 0.0",
            ));
        }
        if !self.cosine_similarity.is_finite() || !(-1.0..=1.0).contains(&self.cosine_similarity) {
            return Err(LensError::invalid(
                "cosine_similarity must be finite in [-1.0, 1.0]",
            ));
        }
        if !self.gated_coverage.is_finite() || !(0.0..=1.0).contains(&self.gated_coverage) {
            return Err(LensError::invalid(
                "gated_coverage must be finite in [0.0, 1.0]",
            ));
        }
        if !self.gated_top1_agreement.is_finite()
            || !(0.0..=1.0).contains(&self.gated_top1_agreement)
        {
            return Err(LensError::invalid(
                "gated_top1_agreement must be finite in [0.0, 1.0]",
            ));
        }
        Ok(())
    }
}

/// Result of evaluating one question branch through the block-18 Tuned Lens.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CascadeBranchOutcome {
    pub readout_source: ReadoutSource,
    pub label_logits: Vector,
    pub probabilities: Vector,
    pub gate: TunedLensGateEvaluation,
    pub lower_tokens: usize,
    pub upper_tokens: usize,
}

impl CascadeBranchOutcome {
    pub fn validate(&self) -> Result<()> {
        if self.label_logits.len() < 2 || self.probabilities.len() != self.label_logits.len() {
            return Err(LensError::invalid(
                "label_logits and probabilities must match and contain at least 2 entries",
            ));
        }
        ensure_finite_slice(&self.label_logits, "label_logits")?;
        ensure_finite_slice(&self.probabilities, "probabilities")?;
        if self.probabilities.iter().any(|p| !(0.0..=1.0).contains(p)) {
            return Err(LensError::invalid("probabilities must lie in [0.0, 1.0]"));
        }
        self.gate.validate()?;
        if self.lower_tokens < 1 {
            return Err(LensError::invalid("lower_tokens must be at least 1"));
        }
        Ok(())
    }
}

/// Strict provenance expectation for binding a `TunedLensArtifact` to a model/worker.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TunedLensProvenance<'a> {
    pub model_sha256: Option<&'a str>,
    pub profile: Option<&'a str>,
    pub source_block: Option<usize>,
    pub target_block: Option<usize>,
    pub n_embd: Option<usize>,
    pub label_token_ids: Option<&'a [u32]>,
}

/// Validated `tuned-lens-v1` artifact for block-18 readout on `split18-30-v1`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TunedLensArtifact {
    #[serde(default = "default_schema_version")]
    pub schema_version: String,
    #[serde(default = "default_profile")]
    pub profile: String,
    pub model_sha256: String,
    #[serde(default = "default_source_block")]
    pub source_block: usize,
    #[serde(default = "default_target_block")]
    pub target_block: usize,
    #[serde(default = "default_n_embd")]
    pub n_embd: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_final_logit_softcapping")]
    pub final_logit_softcapping: f64,
    #[serde(default = "default_ridge_alpha")]
    pub ridge_alpha: f64,
    pub label_token_ids: Vec<u32>,
    #[serde(default)]
    pub gate: TunedLensGateConfig,
    pub release_gates: TunedLensReleaseGates,
    pub w: LensTensor,
    pub b: LensTensor,
    pub output_norm: LensTensor,
    pub unembed: LensTensor,
}

impl TunedLensArtifact {
    /// Validate every schema, shape, provenance, numeric, and tensor invariant.
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != TUNED_LENS_SCHEMA_VERSION {
            return Err(LensError::invalid(format!(
                "unsupported schema_version {:?}; expected {:?}",
                self.schema_version, TUNED_LENS_SCHEMA_VERSION
            )));
        }
        if self.profile != SPLIT_PROFILE_ID {
            return Err(LensError::invalid(format!(
                "unsupported profile {:?}; expected {:?}",
                self.profile, SPLIT_PROFILE_ID
            )));
        }
        if !is_sha256_hex(&self.model_sha256) {
            return Err(LensError::invalid(
                "model_sha256 must be a 64-character lowercase hex digest",
            ));
        }
        if self.source_block < 1 {
            return Err(LensError::invalid("source_block must be at least 1"));
        }
        if self.target_block < 2 {
            return Err(LensError::invalid("target_block must be at least 2"));
        }
        if self.source_block >= self.target_block {
            return Err(LensError::invalid(
                "source_block must be strictly less than target_block",
            ));
        }
        if self.n_embd < 2 {
            return Err(LensError::invalid("n_embd must be at least 2"));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 || self.rms_norm_eps > 1e-2 {
            return Err(LensError::invalid(
                "rms_norm_eps must be finite in (0.0, 1e-2]",
            ));
        }
        if !self.final_logit_softcapping.is_finite()
            || !(0.0..=1000.0).contains(&self.final_logit_softcapping)
        {
            return Err(LensError::invalid(
                "final_logit_softcapping must be finite in [0.0, 1000.0]",
            ));
        }
        if !self.ridge_alpha.is_finite() || self.ridge_alpha <= 0.0 {
            return Err(LensError::invalid(
                "ridge_alpha must be finite and positive",
            ));
        }
        let m = self.label_token_ids.len();
        if m < 2 {
            return Err(LensError::invalid(
                "label_token_ids must contain at least 2 token IDs",
            ));
        }
        let unique_ids: HashSet<u32> = self.label_token_ids.iter().copied().collect();
        if unique_ids.len() != m {
            return Err(LensError::invalid("label_token_ids must be distinct"));
        }
        self.gate.validate()?;
        self.release_gates.validate()?;
        self.w.validate()?;
        self.b.validate()?;
        self.output_norm.validate()?;
        self.unembed.validate()?;

        let d = self.n_embd;
        if self.w.shape != [d, d] {
            return Err(LensError::invalid(format!(
                "w shape {:?} must be [{d}, {d}]",
                self.w.shape
            )));
        }
        if self.b.shape != [d] {
            return Err(LensError::invalid(format!(
                "b shape {:?} must be [{d}]",
                self.b.shape
            )));
        }
        if self.output_norm.shape != [d] {
            return Err(LensError::invalid(format!(
                "output_norm shape {:?} must be [{d}]",
                self.output_norm.shape
            )));
        }
        if self.unembed.shape != [m, d] {
            return Err(LensError::invalid(format!(
                "unembed shape {:?} must be [{m}, {d}]",
                self.unembed.shape
            )));
        }
        Ok(())
    }

    /// Enforce AGENTS.md invariant: never expose unvalidated block-18 readout.
    pub fn require_releasable(&self, expected_model_sha256: Option<&str>) -> Result<()> {
        self.validate()?;
        if !self.release_gates.passed {
            return Err(LensError::invalid(
                "Tuned Lens artifact has not passed release gates; refusing to enable block-18 readout",
            ));
        }
        if let Some(expected) = expected_model_sha256 {
            if !is_sha256_hex(expected) {
                return Err(LensError::invalid(
                    "expected_model_sha256 must be a 64-character lowercase hex digest",
                ));
            }
            if self.model_sha256 != expected {
                return Err(LensError::invalid(format!(
                    "Tuned Lens model_sha256 {} does not match expected model_sha256 {expected}",
                    self.model_sha256
                )));
            }
        }
        Ok(())
    }

    /// Strictly verify release gates plus model, profile, block, shape, and label binding.
    pub fn verify_provenance(&self, expected: &TunedLensProvenance<'_>) -> Result<()> {
        self.require_releasable(expected.model_sha256)?;
        if let Some(profile) = expected.profile
            && self.profile != profile
        {
            return Err(LensError::invalid(format!(
                "Tuned Lens profile {:?} does not match expected profile {profile:?}",
                self.profile
            )));
        }
        if let Some(source_block) = expected.source_block
            && self.source_block != source_block
        {
            return Err(LensError::invalid(format!(
                "Tuned Lens source_block {} does not match expected source_block {source_block}",
                self.source_block
            )));
        }
        if let Some(target_block) = expected.target_block
            && self.target_block != target_block
        {
            return Err(LensError::invalid(format!(
                "Tuned Lens target_block {} does not match expected target_block {target_block}",
                self.target_block
            )));
        }
        if let Some(n_embd) = expected.n_embd
            && self.n_embd != n_embd
        {
            return Err(LensError::invalid(format!(
                "Tuned Lens n_embd {} does not match expected n_embd {n_embd}",
                self.n_embd
            )));
        }
        if let Some(token_ids) = expected.label_token_ids
            && self.label_token_ids != token_ids
        {
            return Err(LensError::invalid(
                "Tuned Lens label_token_ids do not match expected worker label_token_ids",
            ));
        }
        Ok(())
    }

    /// Apply the affine residual translator `W @ h18 + b`.
    pub fn project_residual(&self, h18: &[f64]) -> Result<Vector> {
        if h18.len() != self.n_embd {
            return Err(LensError::invalid(format!(
                "expected h18 length {}, got {}",
                self.n_embd,
                h18.len()
            )));
        }
        ensure_finite_slice(h18, "h18")?;
        let w_mat = self.w.to_matrix()?;
        let b_vec = self.b.to_floats()?;
        if w_mat.len() != self.n_embd || b_vec.len() != self.n_embd {
            return Err(LensError::invalid(
                "artifact projection tensors do not match n_embd",
            ));
        }
        let mut out = Vec::with_capacity(self.n_embd);
        for (w_row, &b_val) in w_mat.iter().zip(b_vec.iter()) {
            out.push(dot(w_row, h18)? + b_val);
        }
        Ok(out)
    }

    /// Apply final RMSNorm with `output_norm` weights.
    pub fn apply_rms_norm(&self, h_pre_norm: &[f64]) -> Result<Vector> {
        if h_pre_norm.len() != self.n_embd {
            return Err(LensError::invalid(format!(
                "expected residual length {}, got {}",
                self.n_embd,
                h_pre_norm.len()
            )));
        }
        ensure_finite_slice(h_pre_norm, "h_pre_norm")?;
        let norm_w = self.output_norm.to_floats()?;
        if norm_w.len() != self.n_embd {
            return Err(LensError::invalid(
                "artifact output_norm length does not match n_embd",
            ));
        }
        let normed = rms_normalize_row(h_pre_norm, self.rms_norm_eps)?;
        Ok(normed.into_iter().zip(norm_w).map(|(x, w)| x * w).collect())
    }

    /// Project `H18 -> H30_hat -> RMSNorm -> unembed -> softcap`.
    pub fn predict_label_logits(
        &self,
        h18: &[f64],
        option_indices: Option<&[usize]>,
    ) -> Result<Vector> {
        let h30_hat = self.project_residual(h18)?;
        let normed = self.apply_rms_norm(&h30_hat)?;
        let unembed_mat = self.unembed.to_matrix()?;
        let raw_logits: Vector = match option_indices {
            Some(indices) => {
                let mut logits = Vec::with_capacity(indices.len());
                for &idx in indices {
                    let row = unembed_mat.get(idx).ok_or_else(|| {
                        LensError::invalid(format!(
                            "option index {idx} out of range for {} unembed rows",
                            unembed_mat.len()
                        ))
                    })?;
                    logits.push(dot(row, &normed)?);
                }
                logits
            }
            None => {
                let mut logits = Vec::with_capacity(unembed_mat.len());
                for row in &unembed_mat {
                    logits.push(dot(row, &normed)?);
                }
                logits
            }
        };
        apply_softcap(&raw_logits, self.final_logit_softcapping)
    }

    /// Evaluate whether a Tuned Lens readout is confident enough for early exit.
    pub fn evaluate_gate(&self, label_logits: &[f64]) -> Result<TunedLensGateEvaluation> {
        self.gate.validate()?;
        let probs = stable_softmax(label_logits)?;
        let margin = logit_margin(label_logits)?;
        let concentration = entropy_concentration(&probs)?;
        let top_probability = probs[best(&probs)];
        let passed = margin >= self.gate.min_logit_margin
            && concentration >= self.gate.min_entropy_concentration;
        Ok(TunedLensGateEvaluation {
            passed,
            logit_margin: margin,
            entropy_concentration: concentration,
            top_probability,
        })
    }

    /// Evaluate a question suffix at block 18 with zero-recompute suffix handoff.
    pub fn evaluate_branch(
        &self,
        h18_last: &[f64],
        option_indices: &[usize],
        prefix_tokens: usize,
        suffix_tokens: usize,
        fallback_block30_logits: Option<&[f64]>,
        save_as: bool,
    ) -> Result<CascadeBranchOutcome> {
        if prefix_tokens < 1 || suffix_tokens < 1 {
            return Err(LensError::invalid(
                "prefix_tokens and suffix_tokens must be positive",
            ));
        }
        let lens_logits = self.predict_label_logits(h18_last, Some(option_indices))?;
        let gate_eval = self.evaluate_gate(&lens_logits)?;

        if gate_eval.passed && !save_as {
            let probs = stable_softmax(&lens_logits)?;
            return Ok(CascadeBranchOutcome {
                readout_source: ReadoutSource::TunedLens18,
                label_logits: lens_logits,
                probabilities: probs,
                gate: gate_eval,
                lower_tokens: suffix_tokens,
                upper_tokens: 0,
            });
        }

        let fallback = fallback_block30_logits.ok_or_else(|| {
            LensError::invalid(
                "fallback_block30_logits is required when the Tuned Lens gate defers or when save_as is requested",
            )
        })?;
        if fallback.len() != option_indices.len() {
            return Err(LensError::invalid(format!(
                "fallback_block30_logits length {} does not match option_indices length {}",
                fallback.len(),
                option_indices.len()
            )));
        }
        let probs = stable_softmax(fallback)?;
        let upper_tokens = prefix_tokens
            .checked_add(suffix_tokens)
            .ok_or_else(|| LensError::invalid("token count overflow"))?;
        Ok(CascadeBranchOutcome {
            readout_source: ReadoutSource::CascadeFallback30,
            label_logits: fallback.to_vec(),
            probabilities: probs,
            gate: gate_eval,
            lower_tokens: suffix_tokens,
            upper_tokens,
        })
    }

    /// Parse and strictly validate a `tuned-lens-v1` JSON string.
    pub fn from_json_str(text: &str) -> Result<Self> {
        let value = parse_strict_json(text).map_err(LensError::invalid)?;
        let Some(obj) = value.as_object() else {
            return Err(LensError::invalid(
                "invalid tuned-lens-v1 artifact: expected JSON object",
            ));
        };
        for key in ["gate", "release_gates", "w", "b", "output_norm", "unembed"] {
            if obj.get(key).is_some_and(|v| !v.is_object()) {
                return Err(LensError::invalid(format!(
                    "invalid tuned-lens-v1 artifact: field {key:?} must be a JSON object"
                )));
            }
        }
        let artifact: Self = serde_json::from_value(value)
            .map_err(|err| LensError::invalid(format!("invalid tuned-lens-v1 artifact: {err}")))?;
        artifact.validate()?;
        Ok(artifact)
    }

    /// Serialize to pretty-printed JSON with trailing newline after validating.
    pub fn to_json_pretty(&self) -> Result<String> {
        self.validate()?;
        let mut rendered = serde_json::to_string_pretty(self).map_err(|err| {
            LensError::invalid(format!("failed to serialize TunedLensArtifact: {err}"))
        })?;
        rendered.push('\n');
        Ok(rendered)
    }

    /// Compute SHA-256 hex digest of the pretty-printed serialized artifact.
    pub fn canonical_sha256_hex(&self) -> Result<String> {
        let json = self.to_json_pretty()?;
        Ok(format!("{:x}", Sha256::digest(json.as_bytes())))
    }

    /// Save the validated `tuned-lens-v1` JSON artifact to disk, creating parent directories.
    pub fn save(&self, path: &Path) -> Result<()> {
        let content = self.to_json_pretty()?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, content)?;
        Ok(())
    }

    /// Load and strictly validate a `tuned-lens-v1` JSON artifact from disk.
    pub fn load(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)?;
        Self::from_json_str(&text)
    }

    /// Verify the raw file SHA-256 digest before parsing and validating the artifact.
    pub fn load_verified(path: &Path, expected_file_sha256: &str) -> Result<Self> {
        let bytes = fs::read(path)?;
        verify_bytes_sha256(&bytes, expected_file_sha256)?;
        let text = String::from_utf8(bytes).map_err(|err| {
            LensError::invalid(format!("artifact file is not valid UTF-8: {err}"))
        })?;
        Self::from_json_str(&text)
    }
}

/// Verify that `bytes` matches `expected_sha256` (64 lowercase hex chars).
pub fn verify_bytes_sha256(bytes: &[u8], expected_sha256: &str) -> Result<String> {
    if !is_sha256_hex(expected_sha256) {
        return Err(LensError::invalid(
            "expected SHA-256 digest must be 64 lowercase hexadecimal characters",
        ));
    }
    let actual = format!("{:x}", Sha256::digest(bytes));
    if actual != expected_sha256 {
        return Err(LensError::invalid(format!(
            "SHA-256 mismatch: expected {expected_sha256}, got {actual}"
        )));
    }
    Ok(actual)
}

/// Compute and verify the SHA-256 digest of a file on disk.
pub fn verify_file_sha256(path: &Path, expected_sha256: &str) -> Result<String> {
    let bytes = fs::read(path)?;
    verify_bytes_sha256(&bytes, expected_sha256)
}

/// Apply Gemma 4 final logit softcapping `softcap * tanh(x / softcap)`.
pub fn apply_softcap(logits: &[f64], softcap: f64) -> Result<Vector> {
    if !softcap.is_finite() || softcap < 0.0 {
        return Err(LensError::invalid("softcap must be finite and >= 0.0"));
    }
    ensure_finite_slice(logits, "logits")?;
    if softcap <= 0.0 {
        return Ok(logits.to_vec());
    }
    Ok(logits
        .iter()
        .map(|&x| softcap * (x / softcap).tanh())
        .collect())
}

/// Invert `softcap * tanh(x / softcap)` on interior values.
pub fn invert_softcap(capped_logits: &[f64], softcap: f64) -> Result<Vector> {
    if !softcap.is_finite() || softcap < 0.0 {
        return Err(LensError::invalid("softcap must be finite and >= 0.0"));
    }
    ensure_finite_slice(capped_logits, "capped_logits")?;
    if softcap <= 0.0 {
        return Ok(capped_logits.to_vec());
    }
    let limit = 1.0 - 1e-6;
    Ok(capped_logits
        .iter()
        .map(|&x| {
            let scaled = (x / softcap).clamp(-limit, limit);
            softcap * scaled.atanh()
        })
        .collect())
}

/// RMS-normalize a single hidden-state row without applying learned gain weights.
pub fn rms_normalize_row(row: &[f64], eps: f64) -> Result<Vector> {
    if row.is_empty() {
        return Err(LensError::invalid("cannot RMS-normalize an empty row"));
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(LensError::invalid("rms_norm_eps must be finite and > 0.0"));
    }
    ensure_finite_slice(row, "row")?;
    let mean_sq = neumaier_sum(row.iter().map(|&x| x * x)) / (row.len() as f64);
    let scale = 1.0 / (mean_sq + eps).sqrt();
    if !scale.is_finite() {
        return Err(LensError::invalid("RMSNorm scale overflow"));
    }
    Ok(row.iter().map(|&x| x * scale).collect())
}

/// Compute `KL(p_true || p_pred)` with `1e-12` probability floor and Neumaier summation.
pub fn kl_divergence(p_true: &[f64], p_pred: &[f64]) -> Result<f64> {
    if p_true.len() < 2 || p_true.len() != p_pred.len() {
        return Err(LensError::invalid(
            "probability distributions must match in length and have at least 2 entries",
        ));
    }
    if p_true
        .iter()
        .any(|p| !p.is_finite() || !(0.0..=1.0).contains(p))
        || p_pred
            .iter()
            .any(|p| !p.is_finite() || !(0.0..=1.0).contains(p))
    {
        return Err(LensError::invalid(
            "probabilities must be finite values in [0.0, 1.0]",
        ));
    }
    let kl = neumaier_sum(
        p_true
            .iter()
            .zip(p_pred.iter())
            .filter(|&(&pt, _)| pt > 0.0)
            .map(|(&pt, &pp)| pt * (pt.max(1e-12) / pp.max(1e-12)).ln()),
    );
    Ok(kl.max(0.0))
}

/// Compute cross-entropy `-sum(p_true * ln(max(p_pred, 1e-12)))`.
pub fn cross_entropy(p_true: &[f64], p_pred: &[f64]) -> Result<f64> {
    if p_true.len() < 2 || p_true.len() != p_pred.len() {
        return Err(LensError::invalid(
            "probability distributions must match in length and have at least 2 entries",
        ));
    }
    if p_true
        .iter()
        .any(|p| !p.is_finite() || !(0.0..=1.0).contains(p))
        || p_pred
            .iter()
            .any(|p| !p.is_finite() || !(0.0..=1.0).contains(p))
    {
        return Err(LensError::invalid(
            "probabilities must be finite values in [0.0, 1.0]",
        ));
    }
    let ce = -neumaier_sum(
        p_true
            .iter()
            .zip(p_pred.iter())
            .filter(|&(&pt, _)| pt > 0.0)
            .map(|(&pt, &pp)| pt * pp.max(1e-12).ln()),
    );
    Ok(ce.max(0.0))
}

/// Compute `KL(softmax(target_logits) || softmax(pred_logits))`.
pub fn kl_divergence_logits(target_logits: &[f64], pred_logits: &[f64]) -> Result<f64> {
    let p_true = stable_softmax(target_logits)?;
    let p_pred = stable_softmax(pred_logits)?;
    kl_divergence(&p_true, &p_pred)
}

/// Compute cross-entropy between `softmax(target_logits)` and `softmax(pred_logits)`.
pub fn cross_entropy_logits(target_logits: &[f64], pred_logits: &[f64]) -> Result<f64> {
    let p_true = stable_softmax(target_logits)?;
    let p_pred = stable_softmax(pred_logits)?;
    cross_entropy(&p_true, &p_pred)
}

/// Negative log-likelihood of `gold_index` under `logits` at temperature `1.0`.
pub fn nll_for_logits(logits: &[f64], gold_index: usize) -> Result<f64> {
    Ok(gate_nll_for_logits(&[(logits, gold_index)], 1.0)?)
}

/// Decode an IEEE-754 binary16 bit pattern to an exact `f64`.
fn f16_bits_to_f64(bits: u16) -> f64 {
    let sign = if (bits & 0x8000) != 0 { -1.0 } else { 1.0 };
    let exp = ((bits >> 10) & 0x1f) as i32;
    let frac = (bits & 0x03ff) as u32;
    match exp {
        0 => {
            if frac == 0 {
                if (bits & 0x8000) != 0 { -0.0 } else { 0.0 }
            } else {
                sign * (frac as f64) * 2.0_f64.powi(-24)
            }
        }
        31 => {
            if frac == 0 {
                if (bits & 0x8000) != 0 {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                }
            } else {
                f64::NAN
            }
        }
        _ => sign * ((1024 + frac) as f64) * 2.0_f64.powi(exp - 25),
    }
}

fn read_u32_le<R: Read>(reader: &mut R) -> Result<u32> {
    let mut buf = [0u8; 4];
    reader.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64_le<R: Read>(reader: &mut R) -> Result<u64> {
    let mut buf = [0u8; 8];
    reader.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

fn read_gguf_str<R: Read + Seek>(reader: &mut R, file_len: u64) -> Result<String> {
    let len = read_u64_le(reader)?;
    let pos = reader.stream_position()?;
    if len > file_len.saturating_sub(pos) {
        return Err(LensError::invalid("GGUF string length exceeds file size"));
    }
    let len_usize =
        usize::try_from(len).map_err(|_| LensError::invalid("GGUF string length overflow"))?;
    let mut buf = vec![0u8; len_usize];
    reader.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|err| LensError::invalid(format!("invalid GGUF UTF-8: {err}")))
}

fn skip_gguf_val<R: Read + Seek>(reader: &mut R, vtype: u32, file_len: u64) -> Result<()> {
    let scalar_size: Option<u64> = match vtype {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    };
    if let Some(size) = scalar_size {
        let pos = reader.stream_position()?;
        if size > file_len.saturating_sub(pos) {
            return Err(LensError::invalid("unexpected EOF in GGUF scalar value"));
        }
        reader.seek(SeekFrom::Current(size as i64))?;
        return Ok(());
    }
    match vtype {
        8 => {
            let _ = read_gguf_str(reader, file_len)?;
            Ok(())
        }
        9 => {
            let atype = read_u32_le(reader)?;
            let alen = read_u64_le(reader)?;
            for _ in 0..alen {
                skip_gguf_val(reader, atype, file_len)?;
            }
            Ok(())
        }
        _ => Err(LensError::invalid(format!(
            "unsupported GGUF metadata value type {vtype}"
        ))),
    }
}

fn ggml_row_byte_length(ttype: u32, n_embd: usize) -> Result<usize> {
    match ttype {
        0 => n_embd
            .checked_mul(4)
            .ok_or_else(|| LensError::invalid("F32 row byte length overflow")),
        1 => n_embd
            .checked_mul(2)
            .ok_or_else(|| LensError::invalid("F16 row byte length overflow")),
        8 => {
            if !n_embd.is_multiple_of(32) {
                return Err(LensError::invalid(
                    "Q8_0 row length must be divisible by 32",
                ));
            }
            (n_embd / 32)
                .checked_mul(34)
                .ok_or_else(|| LensError::invalid("Q8_0 row byte length overflow"))
        }
        _ => Err(LensError::invalid(format!(
            "unsupported GGML tensor type {ttype}"
        ))),
    }
}

fn decode_ggml_row(raw: &[u8], ttype: u32, n_embd: usize) -> Result<Vector> {
    let expected = ggml_row_byte_length(ttype, n_embd)?;
    if raw.len() != expected {
        return Err(LensError::invalid(format!(
            "GGML row byte length {} != expected {expected}",
            raw.len()
        )));
    }
    let mut out = Vec::with_capacity(n_embd);
    match ttype {
        0 => {
            for &chunk in raw.as_chunks::<4>().0 {
                let v = f64::from(f32::from_le_bytes(chunk));
                if !v.is_finite() {
                    return Err(LensError::invalid("GGUF F32 row contains non-finite value"));
                }
                out.push(v);
            }
        }
        1 => {
            for &chunk in raw.as_chunks::<2>().0 {
                let v = f16_bits_to_f64(u16::from_le_bytes(chunk));
                if !v.is_finite() {
                    return Err(LensError::invalid("GGUF F16 row contains non-finite value"));
                }
                out.push(v);
            }
        }
        8 => {
            for block in raw.as_chunks::<34>().0 {
                let scale = f16_bits_to_f64(u16::from_le_bytes([block[0], block[1]]));
                if !scale.is_finite() {
                    return Err(LensError::invalid(
                        "GGUF Q8_0 block has non-finite f16 scale",
                    ));
                }
                for &q_byte in &block[2..34] {
                    let q = q_byte as i8;
                    out.push(scale * f64::from(q));
                }
            }
        }
        _ => {
            return Err(LensError::invalid(format!(
                "unsupported GGML tensor type {ttype}"
            )));
        }
    }
    Ok(out)
}

/// Read exact `output_norm.weight` and label unembedding rows from a GGUF file.
///
/// Supports `GGML_TYPE_F32` (0), `GGML_TYPE_F16` (1), and `GGML_TYPE_Q8_0` (8).
pub fn extract_gguf_head_weights(
    gguf_path: &Path,
    label_token_ids: &[u32],
    n_embd: usize,
) -> Result<(Vector, Matrix)> {
    if n_embd == 0 {
        return Err(LensError::invalid("n_embd must be positive"));
    }
    let mut file = File::open(gguf_path)?;
    let file_len = file.metadata()?.len();

    let mut magic = [0u8; 4];
    file.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        return Err(LensError::invalid(format!(
            "{} is not a valid GGUF file",
            gguf_path.display()
        )));
    }
    let _version = read_u32_le(&mut file)?;
    let n_tensors = read_u64_le(&mut file)?;
    let n_kv = read_u64_le(&mut file)?;

    for _ in 0..n_kv {
        let _key = read_gguf_str(&mut file, file_len)?;
        let vtype = read_u32_le(&mut file)?;
        skip_gguf_val(&mut file, vtype, file_len)?;
    }

    let mut tensors: HashMap<String, (Vec<u64>, u32, u64)> = HashMap::new();
    for _ in 0..n_tensors {
        let name = read_gguf_str(&mut file, file_len)?;
        let n_dims = read_u32_le(&mut file)?;
        let remaining = file_len.saturating_sub(file.stream_position()?);
        if u64::from(n_dims).saturating_mul(8) > remaining {
            return Err(LensError::invalid(
                "GGUF tensor dimension count exceeds remaining file size",
            ));
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(read_u64_le(&mut file)?);
        }
        let ttype = read_u32_le(&mut file)?;
        let offset = read_u64_le(&mut file)?;
        tensors.insert(name, (dims, ttype, offset));
    }

    let pos = file.stream_position()?;
    let data_start = pos
        .checked_add(31)
        .ok_or_else(|| LensError::invalid("GGUF data alignment overflow"))?
        / 32
        * 32;

    let (norm_dims, norm_type, norm_offset) = tensors
        .get("output_norm.weight")
        .ok_or_else(|| LensError::invalid("GGUF file is missing output_norm.weight tensor"))?;
    if norm_dims.first().copied() != Some(n_embd as u64) {
        return Err(LensError::invalid(format!(
            "output_norm.weight dim {:?} != n_embd {n_embd}",
            norm_dims.first()
        )));
    }
    let norm_pos = data_start
        .checked_add(*norm_offset)
        .ok_or_else(|| LensError::invalid("GGUF output_norm offset overflow"))?;
    let norm_len = ggml_row_byte_length(*norm_type, n_embd)?;
    file.seek(SeekFrom::Start(norm_pos))?;
    let mut norm_buf = vec![0u8; norm_len];
    file.read_exact(&mut norm_buf)?;
    let norm_w = decode_ggml_row(&norm_buf, *norm_type, n_embd)?;

    let unembed_name = if tensors.contains_key("output.weight") {
        "output.weight"
    } else if tensors.contains_key("token_embd.weight") {
        "token_embd.weight"
    } else {
        return Err(LensError::invalid(
            "GGUF file is missing output.weight and token_embd.weight tensors",
        ));
    };
    let (embd_dims, embd_type, embd_offset) = &tensors[unembed_name];
    if embd_dims.first().copied() != Some(n_embd as u64) {
        return Err(LensError::invalid(format!(
            "{unembed_name} dim {:?} != n_embd {n_embd}",
            embd_dims.first()
        )));
    }
    let row_bytes = ggml_row_byte_length(*embd_type, n_embd)?;
    let mut row_buf = vec![0u8; row_bytes];
    let mut unembed = Vec::with_capacity(label_token_ids.len());
    for &tok_id in label_token_ids {
        if let Some(&vocab_size) = embd_dims.get(1)
            && u64::from(tok_id) >= vocab_size
        {
            return Err(LensError::invalid(format!(
                "label token id {tok_id} out of range"
            )));
        }
        let row_offset = u64::from(tok_id)
            .checked_mul(row_bytes as u64)
            .and_then(|o| embd_offset.checked_add(o))
            .and_then(|o| data_start.checked_add(o))
            .ok_or_else(|| LensError::invalid("GGUF unembed row offset overflow"))?;
        file.seek(SeekFrom::Start(row_offset))?;
        file.read_exact(&mut row_buf)?;
        unembed.push(decode_ggml_row(&row_buf, *embd_type, n_embd)?);
    }

    Ok((norm_w, unembed))
}

/// Recover exact `output_norm` scale from `(last_residual, last_normalized)` pairs.
pub fn recover_output_norm_weight(
    h_pre_norm: &[Vector],
    h_normalized: &[Vector],
    rms_norm_eps: f64,
) -> Result<Vector> {
    if h_pre_norm.is_empty() || h_pre_norm.len() != h_normalized.len() {
        return Err(LensError::invalid(
            "h_pre_norm and h_normalized must have matching non-empty rows",
        ));
    }
    let d = h_pre_norm[0].len();
    if d == 0 {
        return Err(LensError::invalid("embedding dimension must be positive"));
    }
    let mut numer = vec![0.0_f64; d];
    let mut denom = vec![0.0_f64; d];
    for (pre_row, norm_row) in h_pre_norm.iter().zip(h_normalized.iter()) {
        if pre_row.len() != d || norm_row.len() != d {
            return Err(LensError::invalid(
                "inconsistent embedding dimension across rows",
            ));
        }
        ensure_finite_slice(norm_row, "h_normalized")?;
        let u_row = rms_normalize_row(pre_row, rms_norm_eps)?;
        for j in 0..d {
            let u_j = u_row[j];
            numer[j] += u_j * norm_row[j];
            denom[j] += u_j * u_j;
        }
    }
    Ok((0..d)
        .map(|j| {
            if denom[j] > 1e-12 {
                numer[j] / denom[j]
            } else {
                1.0
            }
        })
        .collect())
}

/// Recover or fit `(n_labels, n_embd)` unembedding rows from normalized states.
pub fn fit_unembed_rows(
    h_pre_norm: &[Vector],
    output_norm_weight: &[f64],
    target_logits: &[Vector],
    rms_norm_eps: f64,
    final_logit_softcapping: f64,
    ridge_alpha: f64,
) -> Result<Matrix> {
    let n_samples = h_pre_norm.len();
    if n_samples == 0 || target_logits.len() != n_samples {
        return Err(LensError::invalid(
            "h_pre_norm and target_logits must have matching sample count",
        ));
    }
    let d = output_norm_weight.len();
    if d == 0 {
        return Err(LensError::invalid("output_norm_weight must be non-empty"));
    }
    ensure_finite_slice(output_norm_weight, "output_norm_weight")?;
    let m = target_logits[0].len();
    if m < 2 {
        return Err(LensError::invalid(
            "target_logits rows must contain at least 2 labels",
        ));
    }
    if !ridge_alpha.is_finite() || ridge_alpha <= 0.0 {
        return Err(LensError::invalid("ridge_alpha must be positive"));
    }

    let mut normed_rows: Matrix = Vec::with_capacity(n_samples);
    let mut uncapped_targets: Matrix = Vec::with_capacity(n_samples);
    for (pre_row, logit_row) in h_pre_norm.iter().zip(target_logits.iter()) {
        if pre_row.len() != d || logit_row.len() != m {
            return Err(LensError::invalid(
                "row dimension mismatch in fit_unembed_rows",
            ));
        }
        let u_row = rms_normalize_row(pre_row, rms_norm_eps)?;
        normed_rows.push(
            u_row
                .into_iter()
                .zip(output_norm_weight.iter().copied())
                .map(|(u, w)| u * w)
                .collect(),
        );
        uncapped_targets.push(invert_softcap(logit_row, final_logit_softcapping)?);
    }

    // Dual form: U^T = Z^T (Z Z^T + alpha I_N)^{-1} Y
    let mut gram: Matrix = vec![vec![0.0; n_samples]; n_samples];
    for i in 0..n_samples {
        for j in i..n_samples {
            let val = dot(&normed_rows[i], &normed_rows[j])?;
            gram[i][j] = val;
            gram[j][i] = val;
        }
        gram[i][i] += ridge_alpha;
    }

    let dual_weights = cholesky_solve(&gram, &uncapped_targets)?;
    let mut unembed: Matrix = vec![vec![0.0; d]; m];
    for i in 0..n_samples {
        let z_i = &normed_rows[i];
        let dw_i = &dual_weights[i];
        for label_idx in 0..m {
            let weight = dw_i[label_idx];
            let row_out = &mut unembed[label_idx];
            for feat_idx in 0..d {
                row_out[feat_idx] += weight * z_i[feat_idx];
            }
        }
    }
    Ok(unembed)
}

/// Fit `h30 ~= h18 @ W^T + b` with L2 regularization toward identity (`W = I + delta_W`).
///
/// Uses the exact dual push-through identity:
///     `delta_W^T = X_c^T (X_c X_c^T + alpha I_N)^{-1} R_c`
/// which holds for all `(n_samples, n_embd)` when `ridge_alpha > 0`.
pub fn fit_affine_ridge(
    h18: &[Vector],
    h30: &[Vector],
    ridge_alpha: f64,
    identity_prior: bool,
) -> Result<(Matrix, Vector)> {
    let n_samples = h18.len();
    if n_samples < 2 || h30.len() != n_samples {
        return Err(LensError::invalid(
            "at least 2 paired (h18, h30) rows are required",
        ));
    }
    let d = h18[0].len();
    if d == 0 {
        return Err(LensError::invalid("embedding dimension must be positive"));
    }
    if !ridge_alpha.is_finite() || ridge_alpha <= 0.0 {
        return Err(LensError::invalid("ridge_alpha must be positive"));
    }

    let mut mean_x = vec![0.0_f64; d];
    let mut mean_r = vec![0.0_f64; d];
    let mut residuals: Matrix = Vec::with_capacity(n_samples);
    for (row18, row30) in h18.iter().zip(h30.iter()) {
        if row18.len() != d || row30.len() != d {
            return Err(LensError::invalid(
                "inconsistent embedding dimension in fit_affine_ridge",
            ));
        }
        ensure_finite_slice(row18, "h18")?;
        ensure_finite_slice(row30, "h30")?;
        let mut r_row = Vec::with_capacity(d);
        for j in 0..d {
            let r_val = if identity_prior {
                row30[j] - row18[j]
            } else {
                row30[j]
            };
            r_row.push(r_val);
            mean_x[j] += row18[j];
            mean_r[j] += r_val;
        }
        residuals.push(r_row);
    }

    let inv_n = 1.0 / (n_samples as f64);
    for val in &mut mean_x {
        *val *= inv_n;
    }
    for val in &mut mean_r {
        *val *= inv_n;
    }

    let x_centered: Matrix = h18
        .iter()
        .map(|row18| (0..d).map(|j| row18[j] - mean_x[j]).collect())
        .collect();
    let r_centered: Matrix = residuals
        .iter()
        .map(|r_row| (0..d).map(|j| r_row[j] - mean_r[j]).collect())
        .collect();

    let mut gram: Matrix = vec![vec![0.0; n_samples]; n_samples];
    for i in 0..n_samples {
        for j in i..n_samples {
            let val = dot(&x_centered[i], &x_centered[j])?;
            gram[i][j] = val;
            gram[j][i] = val;
        }
        gram[i][i] += ridge_alpha;
    }

    let dual_weights = cholesky_solve(&gram, &r_centered)?;

    let mut w_mat: Matrix = vec![vec![0.0; d]; d];
    for i in 0..n_samples {
        let xi = &x_centered[i];
        let dwi = &dual_weights[i];
        for out_dim in 0..d {
            let coeff = dwi[out_dim];
            if coeff == 0.0 {
                continue;
            }
            let w_row = &mut w_mat[out_dim];
            for in_dim in 0..d {
                w_row[in_dim] += coeff * xi[in_dim];
            }
        }
    }

    let mut b_vec: Vector = Vec::with_capacity(d);
    for out_dim in 0..d {
        b_vec.push(mean_r[out_dim] - dot(&w_mat[out_dim], &mean_x)?);
    }
    if identity_prior {
        for (idx, w_row) in w_mat.iter_mut().enumerate() {
            w_row[idx] += 1.0;
        }
    }

    Ok((w_mat, b_vec))
}

/// Release-gate acceptance thresholds for held-out Tuned Lens evaluation.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct LensQualityThresholds {
    pub min_top1_agreement: f64,
    pub max_mean_kl: f64,
    pub min_gated_agreement: f64,
    pub min_gated_coverage: f64,
}

impl<'de> Deserialize<'de> for LensQualityThresholds {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Helper {
            #[serde(default = "default_min_top1_agreement")]
            min_top1_agreement: f64,
            #[serde(default = "default_max_mean_kl")]
            max_mean_kl: f64,
            #[serde(default = "default_min_gated_agreement")]
            min_gated_agreement: f64,
            #[serde(default = "default_min_gated_coverage")]
            min_gated_coverage: f64,
        }
        let value = Value::deserialize(deserializer)?;
        if !value.is_object() {
            return Err(serde::de::Error::custom(
                "expected JSON object for LensQualityThresholds",
            ));
        }
        let helper: Helper = serde_json::from_value(value).map_err(serde::de::Error::custom)?;
        Ok(Self {
            min_top1_agreement: helper.min_top1_agreement,
            max_mean_kl: helper.max_mean_kl,
            min_gated_agreement: helper.min_gated_agreement,
            min_gated_coverage: helper.min_gated_coverage,
        })
    }
}

fn default_min_top1_agreement() -> f64 {
    DEFAULT_MIN_TOP1_AGREEMENT
}

fn default_max_mean_kl() -> f64 {
    DEFAULT_MAX_MEAN_KL
}

fn default_min_gated_agreement() -> f64 {
    DEFAULT_MIN_GATED_AGREEMENT
}

fn default_min_gated_coverage() -> f64 {
    DEFAULT_MIN_GATED_COVERAGE
}

impl Default for LensQualityThresholds {
    fn default() -> Self {
        Self {
            min_top1_agreement: DEFAULT_MIN_TOP1_AGREEMENT,
            max_mean_kl: DEFAULT_MAX_MEAN_KL,
            min_gated_agreement: DEFAULT_MIN_GATED_AGREEMENT,
            min_gated_coverage: DEFAULT_MIN_GATED_COVERAGE,
        }
    }
}

impl LensQualityThresholds {
    pub fn validate(&self) -> Result<()> {
        if !self.min_top1_agreement.is_finite() || !(0.0..=1.0).contains(&self.min_top1_agreement) {
            return Err(LensError::invalid(
                "min_top1_agreement must be finite in [0.0, 1.0]",
            ));
        }
        if !self.max_mean_kl.is_finite() || self.max_mean_kl < 0.0 {
            return Err(LensError::invalid("max_mean_kl must be finite and >= 0.0"));
        }
        if !self.min_gated_agreement.is_finite() || !(0.0..=1.0).contains(&self.min_gated_agreement)
        {
            return Err(LensError::invalid(
                "min_gated_agreement must be finite in [0.0, 1.0]",
            ));
        }
        if !self.min_gated_coverage.is_finite() || !(0.0..=1.0).contains(&self.min_gated_coverage) {
            return Err(LensError::invalid(
                "min_gated_coverage must be finite in [0.0, 1.0]",
            ));
        }
        Ok(())
    }
}

/// Evaluate a Tuned Lens against held-out block-30 residuals and label logits.
pub fn evaluate_lens_quality(
    artifact: &TunedLensArtifact,
    val_h18: &[Vector],
    val_h30: &[Vector],
    val_target_logits: &[Vector],
    option_subsets: Option<&[Vec<usize>]>,
    thresholds: &LensQualityThresholds,
) -> Result<TunedLensReleaseGates> {
    artifact.validate()?;
    thresholds.validate()?;
    let n_samples = val_h18.len();
    if n_samples == 0 || val_h30.len() != n_samples || val_target_logits.len() != n_samples {
        return Err(LensError::invalid(
            "val_h18, val_h30, and val_target_logits must match in length",
        ));
    }
    if let Some(subsets) = option_subsets
        && subsets.len() != n_samples
    {
        return Err(LensError::invalid(
            "option_subsets length must match validation sample count",
        ));
    }

    let mut cosines = Vec::with_capacity(n_samples);
    let mut kls = Vec::with_capacity(n_samples);
    let mut agreements = Vec::with_capacity(n_samples);
    let mut gated_agreements = Vec::new();

    for idx in 0..n_samples {
        let h18_row = &val_h18[idx];
        let h30_row = &val_h30[idx];
        ensure_finite_slice(h30_row, "val_h30")?;
        let h30_hat = artifact.project_residual(h18_row)?;
        let norm_hat = dot(&h30_hat, &h30_hat)?.max(1e-24).sqrt();
        let norm_true = dot(h30_row, h30_row)?.max(1e-24).sqrt();
        cosines.push(dot(&h30_hat, h30_row)? / (norm_hat * norm_true));

        let subset = option_subsets.map(|s| s[idx].as_slice());
        let pred_logits = artifact.predict_label_logits(h18_row, subset)?;
        let full_target = &val_target_logits[idx];
        let target_logits: Vector = match subset {
            Some(indices) => {
                let mut out = Vec::with_capacity(indices.len());
                for &i in indices {
                    let v = *full_target.get(i).ok_or_else(|| {
                        LensError::invalid(format!(
                            "option subset index {i} out of range for target logits"
                        ))
                    })?;
                    out.push(v);
                }
                out
            }
            None => full_target.clone(),
        };

        let p_true = stable_softmax(&target_logits)?;
        let p_pred = stable_softmax(&pred_logits)?;
        kls.push(kl_divergence(&p_true, &p_pred)?);

        let top_true = best(&p_true);
        let top_pred = best(&p_pred);
        let agree = top_true == top_pred;
        agreements.push(agree);

        let gate_eval = artifact.evaluate_gate(&pred_logits)?;
        if gate_eval.passed {
            gated_agreements.push(agree);
        }
    }

    let agree_count = agreements.iter().filter(|&&a| a).count();
    let top1_agreement = (agree_count as f64) / (n_samples as f64);
    let mean_kl = neumaier_sum(kls) / (n_samples as f64);
    let mean_cos = (neumaier_sum(cosines) / (n_samples as f64)).clamp(-1.0, 1.0);
    let gated_cov = (gated_agreements.len() as f64) / (n_samples as f64);
    let gated_acc = if gated_agreements.is_empty() {
        top1_agreement
    } else {
        let gated_ok = gated_agreements.iter().filter(|&&a| a).count();
        (gated_ok as f64) / (gated_agreements.len() as f64)
    };
    let passed = top1_agreement >= thresholds.min_top1_agreement
        && mean_kl <= thresholds.max_mean_kl
        && gated_cov >= thresholds.min_gated_coverage
        && gated_acc >= thresholds.min_gated_agreement;

    Ok(TunedLensReleaseGates {
        eval_samples: n_samples,
        top1_agreement,
        mean_kl_divergence: mean_kl,
        cosine_similarity: mean_cos,
        gated_coverage: gated_cov,
        gated_top1_agreement: gated_acc,
        passed,
    })
}

/// Parameters for `fit_tuned_lens`.
///
/// When head weights (`output_norm_weight` / `unembed_weight`) are omitted and
/// recovered from samples instead of extracted from a GGUF, `h30_normalized`,
/// `all_h30_for_head`, and `all_target_logits_for_head` must correspond to the
/// training split (`train_h30`) only. `fit_tuned_lens` never falls back to
/// validation rows during fitting.
#[derive(Clone, Debug)]
pub struct FitTunedLensConfig<'a> {
    pub model_sha256: String,
    pub label_token_ids: Vec<u32>,
    pub output_norm_weight: Option<&'a [f64]>,
    pub h30_normalized: Option<&'a [Vector]>,
    pub unembed_weight: Option<&'a [Vector]>,
    pub all_h30_for_head: Option<&'a [Vector]>,
    pub all_target_logits_for_head: Option<&'a [Vector]>,
    pub ridge_alpha: f64,
    pub rms_norm_eps: f64,
    pub final_logit_softcapping: f64,
    pub gate: TunedLensGateConfig,
    pub option_subsets: Option<&'a [Vec<usize>]>,
    pub thresholds: LensQualityThresholds,
}

impl<'a> FitTunedLensConfig<'a> {
    pub fn new(model_sha256: impl Into<String>, label_token_ids: Vec<u32>) -> Self {
        Self {
            model_sha256: model_sha256.into(),
            label_token_ids,
            output_norm_weight: None,
            h30_normalized: None,
            unembed_weight: None,
            all_h30_for_head: None,
            all_target_logits_for_head: None,
            ridge_alpha: DEFAULT_RIDGE_ALPHA,
            rms_norm_eps: DEFAULT_RMS_NORM_EPS,
            final_logit_softcapping: DEFAULT_FINAL_LOGIT_SOFTCAPPING,
            gate: TunedLensGateConfig::default(),
            option_subsets: None,
            thresholds: LensQualityThresholds::default(),
        }
    }
}

fn resolve_train_head_h30<'a>(
    provided: Option<&'a [Vector]>,
    train_h30: &'a [Vector],
) -> Result<&'a [Vector]> {
    match provided {
        Some(rows) => {
            if rows.len() != train_h30.len() || rows != train_h30 {
                return Err(LensError::invalid(
                    "all_h30_for_head must match train_h30; validation rows must not be pooled into head recovery",
                ));
            }
            Ok(rows)
        }
        None => Ok(train_h30),
    }
}

/// Fit a complete `TunedLensArtifact` and evaluate its held-out release gates.
///
/// Head parameters (`output_norm` and `unembed`) are either supplied explicitly
/// (e.g. extracted from GGUF) or recovered strictly from the training split;
/// `val_h18`, `val_h30`, and `val_target_logits` are used only for held-out
/// release-gate evaluation.
pub fn fit_tuned_lens(
    train_h18: &[Vector],
    train_h30: &[Vector],
    val_h18: &[Vector],
    val_h30: &[Vector],
    val_target_logits: &[Vector],
    config: &FitTunedLensConfig<'_>,
) -> Result<TunedLensArtifact> {
    let (w_mat, b_vec) = fit_affine_ridge(train_h18, train_h30, config.ridge_alpha, true)?;
    let d = b_vec.len();

    let norm_w: Vector = match config.output_norm_weight {
        Some(weights) => {
            ensure_finite_slice(weights, "output_norm_weight")?;
            weights.to_vec()
        }
        None => {
            let h30_norm = config.h30_normalized.ok_or_else(|| {
                LensError::invalid(
                    "either output_norm_weight or training-split h30_normalized must be provided",
                )
            })?;
            let ref_h30 = resolve_train_head_h30(config.all_h30_for_head, train_h30)?;
            if h30_norm.len() != ref_h30.len() {
                return Err(LensError::invalid(
                    "h30_normalized length must match train_h30; validation rows must not be pooled into output_norm recovery",
                ));
            }
            recover_output_norm_weight(ref_h30, h30_norm, config.rms_norm_eps)?
        }
    };

    let unembed_mat: Matrix = match config.unembed_weight {
        Some(rows) => {
            for row in rows {
                ensure_finite_slice(row, "unembed_weight")?;
            }
            rows.to_vec()
        }
        None => {
            let ref_h30 = resolve_train_head_h30(config.all_h30_for_head, train_h30)?;
            let ref_logits = config.all_target_logits_for_head.ok_or_else(|| {
                LensError::invalid(
                    "either unembed_weight or training-split all_target_logits_for_head must be provided; refusing to fall back to validation logits",
                )
            })?;
            if ref_logits.len() != ref_h30.len() {
                return Err(LensError::invalid(
                    "all_target_logits_for_head length must match train_h30; validation rows must not be pooled into unembed recovery",
                ));
            }
            fit_unembed_rows(
                ref_h30,
                &norm_w,
                ref_logits,
                config.rms_norm_eps,
                config.final_logit_softcapping,
                DEFAULT_UNEMBED_RIDGE_ALPHA,
            )?
        }
    };

    let provisional_gates = TunedLensReleaseGates {
        eval_samples: val_h18.len().max(1),
        top1_agreement: 0.0,
        mean_kl_divergence: 0.0,
        cosine_similarity: 0.0,
        gated_coverage: 0.0,
        gated_top1_agreement: 0.0,
        passed: false,
    };

    let mut artifact = TunedLensArtifact {
        schema_version: TUNED_LENS_SCHEMA_VERSION.to_owned(),
        profile: SPLIT_PROFILE_ID.to_owned(),
        model_sha256: config.model_sha256.clone(),
        source_block: DEFAULT_SOURCE_BLOCK,
        target_block: DEFAULT_TARGET_BLOCK,
        n_embd: d,
        rms_norm_eps: config.rms_norm_eps,
        final_logit_softcapping: config.final_logit_softcapping,
        ridge_alpha: config.ridge_alpha,
        label_token_ids: config.label_token_ids.clone(),
        gate: config.gate.clone(),
        release_gates: provisional_gates,
        w: LensTensor::from_matrix(&w_mat)?,
        b: LensTensor::from_floats(&b_vec, &[d])?,
        output_norm: LensTensor::from_floats(&norm_w, &[d])?,
        unembed: LensTensor::from_matrix(&unembed_mat)?,
    };
    artifact.validate()?;

    let release_gates = evaluate_lens_quality(
        &artifact,
        val_h18,
        val_h30,
        val_target_logits,
        config.option_subsets,
        &config.thresholds,
    )?;
    artifact.release_gates = release_gates;
    artifact.validate()?;
    Ok(artifact)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ieee754_f16_decoder_handles_normal_subnormal_and_special_values() {
        assert_eq!(f16_bits_to_f64(0x0000), 0.0);
        assert!(f16_bits_to_f64(0x8000).is_sign_negative() && f16_bits_to_f64(0x8000) == 0.0);
        assert_eq!(f16_bits_to_f64(0x3c00), 1.0);
        assert_eq!(f16_bits_to_f64(0xbc00), -1.0);
        assert_eq!(f16_bits_to_f64(0x3800), 0.5);
        assert_eq!(f16_bits_to_f64(0x3400), 0.25);
        assert_eq!(f16_bits_to_f64(0x7bff), 65504.0);
        assert_eq!(f16_bits_to_f64(0x0001), 2.0_f64.powi(-24));
        assert_eq!(f16_bits_to_f64(0x7c00), f64::INFINITY);
        assert_eq!(f16_bits_to_f64(0xfc00), f64::NEG_INFINITY);
        assert!(f16_bits_to_f64(0x7e00).is_nan());
    }
}
