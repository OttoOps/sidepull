//! Contrastive H18 steering directions and pure-Rust reference arithmetic.
//!
//! Faithful port of `unridden/api/snapshots/steering.py` and the worker's
//! `unridden::apply_steering` in `unridden/api/native/worker-utils.h` (ADR 0011).
//! The native snapshot worker applies `H18 += alpha * v` immediately before the
//! upper blocks; this module provides the caller-side vector decoding,
//! contrastive direction extraction, strict wire validation, and reference f32
//! arithmetic so steering semantics are testable without a model.

use crate::semif::parse_strict_json;
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fmt;

/// Error returned by H18 steering validation, decoding, or arithmetic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SteeringError {
    Invalid(String),
}

impl SteeringError {
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid(message.into())
    }
}

impl fmt::Display for SteeringError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for SteeringError {}

pub type Result<T> = std::result::Result<T, SteeringError>;

/// Which H18 rows a steering direction is added to before running the upper range.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SteeringScope {
    /// Add `alpha * direction` to every row fed to the upper blocks.
    #[default]
    All,
    /// Add `alpha * direction` to the final row only.
    Last,
}

impl SteeringScope {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Last => "last",
        }
    }
}

impl fmt::Display for SteeringScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

fn default_little() -> String {
    "little".to_owned()
}

/// Exported f32 vector tensor (matches both `VectorArtifact` and `WorkerTensor`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VectorArtifact {
    pub dtype: String,
    #[serde(default = "default_little")]
    pub byte_order: String,
    pub shape: Vec<usize>,
    pub base64: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub representation: Option<String>,
}

impl VectorArtifact {
    /// Validate tensor metadata, shape, base64 encoding, byte length, and finiteness.
    pub fn validate(&self) -> Result<()> {
        if self.dtype != "f32" {
            return Err(SteeringError::invalid(format!(
                "unsupported vector dtype {:?}; expected \"f32\"",
                self.dtype
            )));
        }
        if self.byte_order != "little" {
            return Err(SteeringError::invalid(format!(
                "unsupported vector byte_order {:?}; expected \"little\"",
                self.byte_order
            )));
        }
        if self.shape.is_empty() || self.shape.len() > 2 {
            return Err(SteeringError::invalid(
                "vector shape must have 1 or 2 dimensions",
            ));
        }
        if self.shape.contains(&0) {
            return Err(SteeringError::invalid("vector dimensions must be positive"));
        }
        let _ = decode_f32(&self.shape, &self.base64)?;
        Ok(())
    }
}

/// One caller-supplied H18 steering direction in `raw_residual_after_block_18` space.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SteeringVector {
    pub dtype: String,
    #[serde(default = "default_little")]
    pub byte_order: String,
    pub shape: Vec<usize>,
    pub base64: String,
}

impl SteeringVector {
    /// Validate shape (`[width]`, `width >= 1`), encoding, finiteness, and non-zero norm.
    pub fn validate(&self) -> Result<()> {
        if self.dtype != "f32" {
            return Err(SteeringError::invalid(format!(
                "unsupported steering vector dtype {:?}; expected \"f32\"",
                self.dtype
            )));
        }
        if self.byte_order != "little" {
            return Err(SteeringError::invalid(format!(
                "unsupported steering vector byte_order {:?}; expected \"little\"",
                self.byte_order
            )));
        }
        if self.shape.len() != 1 {
            return Err(SteeringError::invalid(
                "steering vector shape must have exactly 1 dimension",
            ));
        }
        if self.shape[0] < 1 {
            return Err(SteeringError::invalid(
                "steering vector width must be positive",
            ));
        }
        let decoded = decode_f32(&self.shape, &self.base64)?;
        if decoded.iter().all(|&value| value == 0.0) {
            return Err(SteeringError::invalid(
                "steering vector must not be all zeros",
            ));
        }
        Ok(())
    }

    /// Vector width (number of embedding dimensions).
    pub fn width(&self) -> usize {
        self.shape.first().copied().unwrap_or(0)
    }

    /// Decode the little-endian f32 values after strict validation.
    pub fn values(&self) -> Result<Vec<f64>> {
        self.validate()?;
        decode_f32(&self.shape, &self.base64)
    }

    /// Encode a direction slice into a validated little-endian f32 `SteeringVector`.
    pub fn from_values(values: &[f64]) -> Result<Self> {
        if values.is_empty() {
            return Err(SteeringError::invalid(
                "steering vector width must be positive",
            ));
        }
        let mut raw = Vec::with_capacity(
            values
                .len()
                .checked_mul(4)
                .ok_or_else(|| SteeringError::invalid("steering vector byte length overflow"))?,
        );
        for &value in values {
            if !value.is_finite() {
                return Err(SteeringError::invalid("vector contains nonfinite values"));
            }
            let narrowed = value as f32;
            if !narrowed.is_finite() {
                return Err(SteeringError::invalid(
                    "vector value overflows float32 range",
                ));
            }
            raw.extend_from_slice(&narrowed.to_le_bytes());
        }
        let vector = Self {
            dtype: "f32".to_owned(),
            byte_order: default_little(),
            shape: vec![values.len()],
            base64: BASE64_STANDARD.encode(&raw),
        };
        vector.validate()?;
        Ok(vector)
    }

    /// Parse and strictly validate a `SteeringVector` from a JSON value.
    pub fn from_json_value(value: &Value) -> Result<Self> {
        if !value.is_object() {
            return Err(SteeringError::invalid(
                "invalid steering vector: expected JSON object",
            ));
        }
        let vector: Self = serde_json::from_value(value.clone())
            .map_err(|err| SteeringError::invalid(format!("invalid steering vector: {err}")))?;
        vector.validate()?;
        Ok(vector)
    }
}

/// Host-side residual steering specification at the split boundary (ADR 0011).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct H18Steering {
    pub alpha: f64,
    #[serde(default)]
    pub scope: SteeringScope,
    pub vector: SteeringVector,
}

impl H18Steering {
    /// Validate `alpha` finiteness and the underlying `SteeringVector`.
    pub fn validate(&self) -> Result<()> {
        if !self.alpha.is_finite() {
            return Err(SteeringError::invalid("steering alpha must be finite"));
        }
        self.vector.validate()
    }

    /// Parse and strictly validate an `H18Steering` from a JSON value.
    pub fn from_json_value(value: &Value) -> Result<Self> {
        let Some(obj) = value.as_object() else {
            return Err(SteeringError::invalid(
                "invalid H18Steering: expected JSON object",
            ));
        };
        if obj.get("vector").is_some_and(|v| !v.is_object()) {
            return Err(SteeringError::invalid(
                "invalid H18Steering: vector must be a JSON object",
            ));
        }
        let steering: Self = serde_json::from_value(value.clone())
            .map_err(|err| SteeringError::invalid(format!("invalid H18Steering: {err}")))?;
        steering.validate()?;
        Ok(steering)
    }

    /// Parse and strictly validate an `H18Steering` from a JSON string.
    pub fn from_json_str(text: &str) -> Result<Self> {
        let value = parse_strict_json(text).map_err(SteeringError::invalid)?;
        Self::from_json_value(&value)
    }
}

/// Decode a little-endian f32 base64 payload matching `shape`, verifying finiteness.
pub fn decode_f32(shape: &[usize], encoded: &str) -> Result<Vec<f64>> {
    if shape.is_empty() {
        return Err(SteeringError::invalid("vector shape must not be empty"));
    }
    let mut count: usize = 1;
    for &dim in shape {
        if dim == 0 {
            return Err(SteeringError::invalid("vector dimensions must be positive"));
        }
        count = count
            .checked_mul(dim)
            .ok_or_else(|| SteeringError::invalid("vector shape product overflow"))?;
    }
    let expected_bytes = count
        .checked_mul(4)
        .ok_or_else(|| SteeringError::invalid("vector byte length overflow"))?;
    let raw = BASE64_STANDARD
        .decode(encoded)
        .map_err(|_| SteeringError::invalid("vector is not valid base64"))?;
    if raw.len() != expected_bytes {
        return Err(SteeringError::invalid(
            "vector byte length does not match its shape",
        ));
    }
    let mut values = Vec::with_capacity(count);
    for &chunk in raw.as_chunks::<4>().0 {
        let val = f32::from_le_bytes(chunk);
        if !val.is_finite() {
            return Err(SteeringError::invalid("vector contains nonfinite values"));
        }
        values.push(f64::from(val));
    }
    Ok(values)
}

/// Decode the rows of an exported vector artifact; `[width]` is read as one row.
pub fn decode_rows(artifact: &VectorArtifact) -> Result<Vec<Vec<f64>>> {
    artifact.validate()?;
    let values = decode_f32(&artifact.shape, &artifact.base64)?;
    let width = *artifact
        .shape
        .last()
        .ok_or_else(|| SteeringError::invalid("vector shape must not be empty"))?;
    let mut rows = Vec::with_capacity(values.len() / width);
    for start in (0..values.len()).step_by(width) {
        rows.push(values[start..start + width].to_vec());
    }
    Ok(rows)
}

/// Parse a JSON vector artifact or worker tensor and decode its rows.
pub fn decode_rows_value(value: &Value) -> Result<Vec<Vec<f64>>> {
    if !value.is_object() {
        return Err(SteeringError::invalid(
            "invalid vector artifact: expected JSON object",
        ));
    }
    let artifact: VectorArtifact = serde_json::from_value(value.clone())
        .map_err(|err| SteeringError::invalid(format!("invalid vector artifact: {err}")))?;
    decode_rows(&artifact)
}

fn checked_width(rows: &[Vec<f64>], name: &str) -> Result<usize> {
    if rows.is_empty() {
        return Err(SteeringError::invalid(format!(
            "{name} rows must not be empty"
        )));
    }
    let width = rows[0].len();
    if width < 1 {
        return Err(SteeringError::invalid(format!(
            "{name} rows must not be empty vectors"
        )));
    }
    for row in rows {
        if row.len() != width {
            return Err(SteeringError::invalid(format!(
                "{name} rows must all have the same width"
            )));
        }
        if !row.iter().all(|v| v.is_finite()) {
            return Err(SteeringError::invalid(format!(
                "{name} rows must be finite"
            )));
        }
    }
    Ok(width)
}

fn mean_rows(rows: &[Vec<f64>], width: usize) -> Vec<f64> {
    let mut totals = vec![0.0_f64; width];
    for row in rows {
        for (index, &value) in row.iter().enumerate() {
            totals[index] += value;
        }
    }
    let count = rows.len() as f64;
    totals.into_iter().map(|total| total / count).collect()
}

/// Compute `mean(focused) - mean(neutral)` over H18 rows of a single width.
///
/// The result is deliberately not normalized: `alpha` carries the experiment's
/// scale so directions from different extraction sets remain comparable.
pub fn contrastive_direction(focused: &[Vec<f64>], neutral: &[Vec<f64>]) -> Result<Vec<f64>> {
    let width = checked_width(focused, "focused")?;
    if checked_width(neutral, "neutral")? != width {
        return Err(SteeringError::invalid(
            "focused and neutral rows must have the same width",
        ));
    }
    let focused_mean = mean_rows(focused, width);
    let neutral_mean = mean_rows(neutral, width);
    let direction: Vec<f64> = focused_mean
        .into_iter()
        .zip(neutral_mean)
        .map(|(a, b)| a - b)
        .collect();
    if !direction.iter().all(|v| v.is_finite()) {
        return Err(SteeringError::invalid(
            "contrastive direction must be finite",
        ));
    }
    Ok(direction)
}

/// Construct a validated `H18Steering` from a direction vector, scale `alpha`, and `scope`.
pub fn make_steering(direction: &[f64], alpha: f64, scope: SteeringScope) -> Result<H18Steering> {
    if !alpha.is_finite() {
        return Err(SteeringError::invalid("steering alpha must be finite"));
    }
    let vector = SteeringVector::from_values(direction)?;
    let steering = H18Steering {
        alpha,
        scope,
        vector,
    };
    steering.validate()?;
    Ok(steering)
}

/// Return a steered copy of `rows`; the input slice is never mutated.
///
/// Mirrors `unridden::apply_steering` in `worker-utils.h`: `All` adds
/// `alpha * direction` to every row, `Last` to the final row only. Each
/// element sum is rounded through IEEE-754 f32 matching the worker's residual
/// buffers; any nonfinite input or overflow is refused.
pub fn apply_steering(
    rows: &[Vec<f64>],
    direction: &[f64],
    alpha: f64,
    scope: SteeringScope,
) -> Result<Vec<Vec<f64>>> {
    let width = checked_width(rows, "rows")?;
    if direction.len() != width {
        return Err(SteeringError::invalid(
            "steering direction width differs from the rows",
        ));
    }
    if !direction.iter().all(|v| v.is_finite()) {
        return Err(SteeringError::invalid("steering direction must be finite"));
    }
    if !alpha.is_finite() {
        return Err(SteeringError::invalid("steering alpha must be finite"));
    }
    let mut steered: Vec<Vec<f64>> = rows.to_vec();
    let start_row = match scope {
        SteeringScope::All => 0,
        SteeringScope::Last => steered.len() - 1,
    };
    for row in &mut steered[start_row..] {
        for index in 0..width {
            let value = (row[index] + alpha * direction[index]) as f32;
            if !value.is_finite() {
                return Err(SteeringError::invalid(
                    "steering produced a nonfinite residual",
                ));
            }
            row[index] = f64::from(value);
        }
    }
    Ok(steered)
}
