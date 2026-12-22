//! Calibrated margin, normalized entropy, and option-permutation escalation gate.
//!
//! Faithful Rust port of `unridden/api/gate.py`, uncertainty primitives from
//! `unridden/api/mapping.py`, calibration loading and provenance binding from
//! `unridden/api/calibration.py`, and the offline fitting/evaluation pipelines
//! from `scripts/unridden/fit_calibration_table.py` and
//! `scripts/unridden/evaluate_escalation_gate.py`.
//!
//! Core invariants:
//! - Temperature scaling is fitted per `(question_type, option_count)` bucket
//!   (never a single global scalar across incompatible option cardinalities),
//!   clamped to `[1.0, 5.0]` by default with warnings on clamped or sparse
//!   (`< min_bucket_samples`) buckets, and bound to `model_sha256`,
//!   `runtime_sha256`, and `prompt_version`.
//! - Leave-one-suite-out cross-fitting (`cross_fit_calibrated_uncertainties`)
//!   prevents circular in-sample calibration claims.
//! - Option-permutation consistency checks verify that the semantic option set
//!   and descriptions are unchanged before realigning probabilities.

use crate::{mapping::neumaier_sum, semif::parse_strict_json};
use serde::{
    Deserialize, Deserializer, Serialize, Serializer,
    de::{MapAccess, Visitor},
};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    fmt, fs, io,
    ops::Index,
    path::Path,
    str::FromStr,
};

/// Wire identifier for temperature-scaled calibrated confidence diagnostics (ADR 0012).
pub const CALIBRATED_CONFIDENCE_FORMULA: &str = "temperature_scaled_max_probability_v1";

/// Default escalation budgets evaluated by `evaluate_paired_runs`.
pub const DEFAULT_BUDGETS: &[usize] = &[25, 50, 87, 100, 128, 150, 200, 250];

/// Error returned by calibration, gating, and offline evaluation routines.
#[derive(Debug)]
pub enum GateError {
    Invalid(String),
    Io(io::Error),
}

impl GateError {
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid(message.into())
    }
}

impl fmt::Display for GateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) => f.write_str(message),
            Self::Io(err) => fmt::Display::fmt(err, f),
        }
    }
}

impl std::error::Error for GateError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::Invalid(_) => None,
        }
    }
}

impl From<io::Error> for GateError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

pub type Result<T> = std::result::Result<T, GateError>;

// ---------------------------------------------------------------------------
// Ordered String Map (insertion-order preserving, zero external crates)
// ---------------------------------------------------------------------------

/// Insertion-order-preserving map from `String` to `V` that serializes as a JSON
/// object with deterministic key order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OrderedMap<V> {
    entries: Vec<(String, V)>,
}

impl<V> Default for OrderedMap<V> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
        }
    }
}

impl<V> OrderedMap<V> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            entries: Vec::with_capacity(capacity),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn insert(&mut self, key: String, value: V) -> Option<V> {
        if let Some((_, existing)) = self.entries.iter_mut().find(|(k, _)| k == &key) {
            return Some(std::mem::replace(existing, value));
        }
        self.entries.push((key, value));
        None
    }

    pub fn get(&self, key: &str) -> Option<&V> {
        self.entries
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, value)| value)
    }

    pub fn contains_key(&self, key: &str) -> bool {
        self.entries.iter().any(|(k, _)| k == key)
    }

    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.entries.iter().map(|(k, _)| k.as_str())
    }

    pub fn values(&self) -> impl Iterator<Item = &V> {
        self.entries.iter().map(|(_, v)| v)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &V)> {
        self.entries.iter().map(|(k, v)| (k.as_str(), v))
    }

    pub fn as_slice(&self) -> &[(String, V)] {
        &self.entries
    }
}

impl<V> Index<&str> for OrderedMap<V> {
    type Output = V;

    fn index(&self, key: &str) -> &Self::Output {
        self.get(key).expect("key not found in OrderedMap")
    }
}

impl<K: Into<String>, V> FromIterator<(K, V)> for OrderedMap<V> {
    fn from_iter<T: IntoIterator<Item = (K, V)>>(iter: T) -> Self {
        let mut map = Self::new();
        for (k, v) in iter {
            map.insert(k.into(), v);
        }
        map
    }
}

impl<V> IntoIterator for OrderedMap<V> {
    type Item = (String, V);
    type IntoIter = std::vec::IntoIter<(String, V)>;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.into_iter()
    }
}

impl<'a, V> IntoIterator for &'a OrderedMap<V> {
    type Item = (&'a str, &'a V);
    type IntoIter =
        std::iter::Map<std::slice::Iter<'a, (String, V)>, fn(&'a (String, V)) -> (&'a str, &'a V)>;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.iter().map(|(k, v)| (k.as_str(), v))
    }
}

impl<V: Serialize> Serialize for OrderedMap<V> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.collect_map(self.entries.iter().map(|(k, v)| (k.as_str(), v)))
    }
}

impl<'de, V: Deserialize<'de>> Deserialize<'de> for OrderedMap<V> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct OrderedMapVisitor<V>(std::marker::PhantomData<V>);

        impl<'de, V: Deserialize<'de>> Visitor<'de> for OrderedMapVisitor<V> {
            type Value = OrderedMap<V>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON object")
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                mut access: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut map = OrderedMap::with_capacity(access.size_hint().unwrap_or(0));
                while let Some((key, value)) = access.next_entry::<String, V>()? {
                    map.insert(key, value);
                }
                Ok(map)
            }
        }

        deserializer.deserialize_map(OrderedMapVisitor(std::marker::PhantomData))
    }
}

// ---------------------------------------------------------------------------
// Core Helpers and Enums
// ---------------------------------------------------------------------------

fn clamp_unit(value: f64) -> f64 {
    let clamped = value.clamp(0.0, 1.0);
    if clamped == 0.0 { 0.0 } else { clamped }
}

fn clamp_nonneg(value: f64) -> f64 {
    if value <= 0.0 { 0.0 } else { value }
}

fn best_index(values: &[f64]) -> usize {
    let mut best = 0usize;
    for idx in 1..values.len() {
        if values[idx] > values[best] {
            best = idx;
        }
    }
    best
}

/// Check whether `value` is a 64-character lowercase hexadecimal SHA-256 digest.
pub fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// The three decision question primitives.
///
/// Variant order (`Choice`, `Noul`, `Score`) is alphabetical so `Ord` matches
/// Python string sorting over `"choice"`, `"noul"`, and `"score"`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuestionKind {
    Choice,
    Noul,
    Score,
}

impl QuestionKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Choice => "choice",
            Self::Noul => "noul",
            Self::Score => "score",
        }
    }
}

impl fmt::Display for QuestionKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for QuestionKind {
    type Err = GateError;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "choice" => Ok(Self::Choice),
            "noul" => Ok(Self::Noul),
            "score" => Ok(Self::Score),
            other => Err(GateError::invalid(format!(
                "unknown question type {other:?}"
            ))),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CalibrationStatus {
    #[default]
    FittedRequiresHeldOutValidation,
    ValidatedOnHeldOut,
}

impl CalibrationStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FittedRequiresHeldOutValidation => "fitted_requires_held_out_validation",
            Self::ValidatedOnHeldOut => "validated_on_held_out",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TemperatureSource {
    Bucket,
    TypeFallback,
    Default,
}

impl TemperatureSource {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bucket => "bucket",
            Self::TypeFallback => "type_fallback",
            Self::Default => "default",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GateAction {
    AcceptPrimary,
    RunPermutationProbe,
    Escalate,
}

impl GateAction {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AcceptPrimary => "accept_primary",
            Self::RunPermutationProbe => "run_permutation_probe",
            Self::Escalate => "escalate",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GateReason {
    HighCalibratedMargin,
    BorderlineMargin,
    LowCalibratedMargin,
    LowCoverage,
    PermutationFlip,
    PermutationTvd,
    LowPostProbeMargin,
    PermutationStable,
}

impl GateReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HighCalibratedMargin => "high_calibrated_margin",
            Self::BorderlineMargin => "borderline_margin",
            Self::LowCalibratedMargin => "low_calibrated_margin",
            Self::LowCoverage => "low_coverage",
            Self::PermutationFlip => "permutation_flip",
            Self::PermutationTvd => "permutation_tvd",
            Self::LowPostProbeMargin => "low_post_probe_margin",
            Self::PermutationStable => "permutation_stable",
        }
    }
}

/// Canonical bucket key for `(question_type, option_count)`.
pub fn bucket_key(question_type: QuestionKind, option_count: usize) -> Result<String> {
    if !(2..=255).contains(&option_count) {
        return Err(GateError::invalid("option_count must be between 2 and 255"));
    }
    Ok(format!("{question_type}:{option_count}"))
}

// ---------------------------------------------------------------------------
// Deterministic Uncertainty Primitives (matching `unridden/api/mapping.py`)
// ---------------------------------------------------------------------------

/// Numerically stable softmax with strict finiteness and normalization checks.
pub fn stable_softmax(logits: &[f64]) -> Result<Vec<f64>> {
    if logits.len() < 2 || !logits.iter().all(|item| item.is_finite()) {
        return Err(GateError::invalid(
            "label logits must be finite and contain at least two values",
        ));
    }
    let maximum = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = logits.iter().map(|item| (item - maximum).exp()).collect();
    let total = neumaier_sum(weights.iter().copied());
    if !total.is_finite() || total <= 0.0 {
        return Err(GateError::invalid("label logits cannot be normalized"));
    }
    let probabilities: Vec<f64> = weights.into_iter().map(|w| w / total).collect();
    let sum = neumaier_sum(probabilities.iter().copied());
    if probabilities
        .iter()
        .any(|p| !p.is_finite() || !(0.0..=1.0).contains(p))
        || (sum - 1.0).abs() > 1e-10
    {
        return Err(GateError::invalid("label probabilities are invalid"));
    }
    Ok(probabilities)
}

/// Top-1 minus top-2 raw label logit.
pub fn logit_margin(logits: &[f64]) -> Result<f64> {
    if logits.len() < 2 || !logits.iter().all(|item| item.is_finite()) {
        return Err(GateError::invalid(
            "label logits must be finite and contain at least two values",
        ));
    }
    let mut ordered = logits.to_vec();
    ordered.sort_by(|a, b| b.total_cmp(a));
    Ok(clamp_nonneg(ordered[0] - ordered[1]))
}

/// Top-1 minus top-2 label probability in `[0.0, 1.0]`.
pub fn probability_margin(probabilities: &[f64]) -> Result<f64> {
    if probabilities.len() < 2
        || !probabilities
            .iter()
            .all(|item| item.is_finite() && (0.0..=1.0).contains(item))
    {
        return Err(GateError::invalid(
            "label probabilities must be finite values in [0, 1] with at least two options",
        ));
    }
    let mut ordered = probabilities.to_vec();
    ordered.sort_by(|a, b| b.total_cmp(a));
    Ok(clamp_unit(ordered[0] - ordered[1]))
}

/// Shannon entropy normalized by `ln(K)`, clamped to `[0.0, 1.0]`.
///
/// Returns `0.0` for a point mass and `1.0` for a uniform distribution over
/// `K >= 2` options.
pub fn normalized_entropy(probabilities: &[f64]) -> Result<f64> {
    if probabilities.len() < 2
        || !probabilities
            .iter()
            .all(|item| item.is_finite() && (0.0..=1.0).contains(item))
    {
        return Err(GateError::invalid(
            "label probabilities must be finite values in [0, 1] with at least two options",
        ));
    }
    let entropy: f64 = -probabilities
        .iter()
        .copied()
        .filter(|&p| p > 0.0)
        .map(|p| p * p.ln())
        .sum::<f64>();
    let scale = (probabilities.len() as f64).ln();
    if scale <= 0.0 {
        return Ok(0.0);
    }
    Ok(clamp_unit(entropy / scale))
}

/// Normalized entropy concentration `1.0 - H(p) / ln(K)`, clamped to `[0.0, 1.0]`.
pub fn entropy_concentration(probabilities: &[f64]) -> Result<f64> {
    let entropy = normalized_entropy(probabilities)?;
    Ok(clamp_unit(1.0 - entropy))
}

// ---------------------------------------------------------------------------
// Per-Bucket Temperature Calibration
// ---------------------------------------------------------------------------

fn default_coverage() -> f64 {
    1.0
}

fn default_min_bucket_samples() -> usize {
    10
}

fn default_temperature() -> f64 {
    1.0
}

/// One labeled readout observation used to fit or evaluate temperature scaling.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CalibrationSample {
    pub suite: String,
    pub case: String,
    pub question_id: String,
    pub question_type: QuestionKind,
    pub raw_label_logits: Vec<f64>,
    pub gold_index: usize,
    #[serde(default = "default_coverage")]
    pub coverage: f64,
}

impl CalibrationSample {
    pub fn new(
        suite: impl Into<String>,
        case: impl Into<String>,
        question_id: impl Into<String>,
        question_type: QuestionKind,
        raw_label_logits: Vec<f64>,
        gold_index: usize,
        coverage: f64,
    ) -> Result<Self> {
        let sample = Self {
            suite: suite.into(),
            case: case.into(),
            question_id: question_id.into(),
            question_type,
            raw_label_logits,
            gold_index,
            coverage,
        };
        sample.validate()?;
        Ok(sample)
    }

    pub fn validate(&self) -> Result<()> {
        if self.suite.is_empty() {
            return Err(GateError::invalid("suite must be nonempty"));
        }
        if self.case.is_empty() {
            return Err(GateError::invalid("case must be nonempty"));
        }
        if self.question_id.is_empty() {
            return Err(GateError::invalid("question_id must be nonempty"));
        }
        if !(2..=255).contains(&self.raw_label_logits.len()) {
            return Err(GateError::invalid(
                "raw_label_logits must contain between 2 and 255 values",
            ));
        }
        if !self.raw_label_logits.iter().all(|item| item.is_finite()) {
            return Err(GateError::invalid("raw_label_logits must be finite"));
        }
        if self.gold_index >= self.raw_label_logits.len() || self.gold_index > 254 {
            return Err(GateError::invalid(
                "gold_index is out of range for raw_label_logits",
            ));
        }
        if self.question_type == QuestionKind::Noul && self.raw_label_logits.len() != 2 {
            return Err(GateError::invalid(
                "noul questions must have exactly two label logits",
            ));
        }
        if !self.coverage.is_finite() || !(0.0..=1.0).contains(&self.coverage) {
            return Err(GateError::invalid("coverage must be finite in [0.0, 1.0]"));
        }
        Ok(())
    }

    pub fn option_count(&self) -> usize {
        self.raw_label_logits.len()
    }

    pub fn bucket(&self) -> Result<String> {
        bucket_key(self.question_type, self.raw_label_logits.len())
    }
}

/// Fitted temperature scaling parameters for one `(question_type, option_count)` bucket.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BucketCalibration {
    pub question_type: QuestionKind,
    pub option_count: usize,
    pub sample_count: usize,
    pub raw_temperature: f64,
    pub temperature: f64,
    pub clamped: bool,
    #[serde(default)]
    pub warning: Option<String>,
    pub raw_nll: f64,
    pub calibrated_nll: f64,
}

impl BucketCalibration {
    pub fn validate(&self) -> Result<()> {
        if !(2..=255).contains(&self.option_count) {
            return Err(GateError::invalid("option_count must be between 2 and 255"));
        }
        if self.sample_count == 0 {
            return Err(GateError::invalid("sample_count must be at least 1"));
        }
        if !self.raw_temperature.is_finite() || self.raw_temperature <= 0.0 {
            return Err(GateError::invalid(
                "raw_temperature must be finite and positive",
            ));
        }
        if !self.temperature.is_finite() || !(0.5..=5.0).contains(&self.temperature) {
            return Err(GateError::invalid(
                "temperature must be finite in [0.5, 5.0]",
            ));
        }
        if !self.raw_nll.is_finite() || self.raw_nll < 0.0 {
            return Err(GateError::invalid("raw_nll must be finite and >= 0.0"));
        }
        if !self.calibrated_nll.is_finite() || self.calibrated_nll < 0.0 {
            return Err(GateError::invalid(
                "calibrated_nll must be finite and >= 0.0",
            ));
        }
        Ok(())
    }
}

/// Per-bucket temperature table bound to model, runtime, and prompt provenance.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TemperatureCalibrationTable {
    pub status: CalibrationStatus,
    pub model_sha256: Option<String>,
    pub runtime_sha256: Option<String>,
    pub prompt_version: Option<String>,
    #[serde(default = "default_min_bucket_samples")]
    pub min_bucket_samples: usize,
    #[serde(default = "default_temperature")]
    pub default_temperature: f64,
    pub buckets: OrderedMap<BucketCalibration>,
    pub type_fallbacks: BTreeMap<QuestionKind, f64>,
    pub warnings: Vec<String>,
}

impl Default for TemperatureCalibrationTable {
    fn default() -> Self {
        Self {
            status: CalibrationStatus::FittedRequiresHeldOutValidation,
            model_sha256: None,
            runtime_sha256: None,
            prompt_version: None,
            min_bucket_samples: default_min_bucket_samples(),
            default_temperature: default_temperature(),
            buckets: OrderedMap::new(),
            type_fallbacks: BTreeMap::new(),
            warnings: Vec::new(),
        }
    }
}

impl TemperatureCalibrationTable {
    pub fn validate(&self) -> Result<()> {
        if let Some(sha) = &self.model_sha256
            && !is_sha256_hex(sha)
        {
            return Err(GateError::invalid(
                "model_sha256 must be a 64-character lowercase hex digest",
            ));
        }
        if let Some(sha) = &self.runtime_sha256
            && !is_sha256_hex(sha)
        {
            return Err(GateError::invalid(
                "runtime_sha256 must be a 64-character lowercase hex digest",
            ));
        }
        if self.min_bucket_samples == 0 {
            return Err(GateError::invalid("min_bucket_samples must be at least 1"));
        }
        if !self.default_temperature.is_finite() || !(0.5..=5.0).contains(&self.default_temperature)
        {
            return Err(GateError::invalid(
                "default_temperature must be finite in [0.5, 5.0]",
            ));
        }
        for (&kind, &temp) in &self.type_fallbacks {
            if !temp.is_finite() || !(0.5..=5.0).contains(&temp) {
                return Err(GateError::invalid(format!(
                    "type_fallbacks[{kind}] temperature must be finite in [0.5, 5.0]"
                )));
            }
        }
        for (key, bucket) in self.buckets.iter() {
            bucket.validate()?;
            let expected_key = bucket_key(bucket.question_type, bucket.option_count)?;
            if key != expected_key {
                return Err(GateError::invalid(format!(
                    "bucket key {key:?} does not match {expected_key:?}"
                )));
            }
        }
        Ok(())
    }

    /// Resolve temperature for `(question_type, option_count)`:
    /// exact bucket -> per-type fallback -> `default_temperature`.
    pub fn temperature_for(&self, question_type: QuestionKind, option_count: usize) -> Result<f64> {
        let key = bucket_key(question_type, option_count)?;
        if let Some(bucket) = self.buckets.get(&key) {
            return Ok(bucket.temperature);
        }
        if let Some(&fallback) = self.type_fallbacks.get(&question_type) {
            return Ok(fallback);
        }
        Ok(self.default_temperature)
    }

    /// Resolve bucket key and which tier supplied the temperature.
    pub fn temperature_source(
        &self,
        question_type: QuestionKind,
        option_count: usize,
    ) -> Result<(String, TemperatureSource)> {
        let key = bucket_key(question_type, option_count)?;
        if self.buckets.contains_key(&key) {
            return Ok((key, TemperatureSource::Bucket));
        }
        if self.type_fallbacks.contains_key(&question_type) {
            return Ok((key, TemperatureSource::TypeFallback));
        }
        Ok((key, TemperatureSource::Default))
    }

    /// Verify that the table carries complete provenance matching a backend profile.
    pub fn validate_provenance(
        &self,
        model_sha256: &str,
        runtime_sha256: &str,
        prompt_version: &str,
    ) -> Result<()> {
        let mut missing = Vec::new();
        if self.model_sha256.is_none() {
            missing.push("model_sha256");
        }
        if self.runtime_sha256.is_none() {
            missing.push("runtime_sha256");
        }
        if self.prompt_version.is_none() {
            missing.push("prompt_version");
        }
        if !missing.is_empty() {
            return Err(GateError::invalid(format!(
                "calibration table lacks provenance: {}",
                missing.join(", ")
            )));
        }

        let mut mismatched = Vec::new();
        if let Some(expected) = &self.model_sha256
            && expected != model_sha256
        {
            mismatched.push(format!(
                "model_sha256 (table {expected:?}, backend {model_sha256:?})"
            ));
        }
        if let Some(expected) = &self.runtime_sha256
            && expected != runtime_sha256
        {
            mismatched.push(format!(
                "runtime_sha256 (table {expected:?}, backend {runtime_sha256:?})"
            ));
        }
        if let Some(expected) = &self.prompt_version
            && expected != prompt_version
        {
            mismatched.push(format!(
                "prompt_version (table {expected:?}, backend {prompt_version:?})"
            ));
        }
        if !mismatched.is_empty() {
            return Err(GateError::invalid(format!(
                "calibration table was fitted on a different configuration: {}",
                mismatched.join("; ")
            )));
        }
        Ok(())
    }
}

/// What `/v1/models` reports about a bound calibration table.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CalibrationBinding {
    pub status: CalibrationStatus,
    pub path: String,
    pub buckets: usize,
    pub model_sha256: String,
    pub runtime_sha256: String,
    pub prompt_version: String,
    pub gate: EscalationGateConfig,
    pub warnings: usize,
}

/// Raw and temperature-calibrated uncertainty metrics for one question readout.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CalibratedUncertainty {
    pub question_type: QuestionKind,
    pub option_count: usize,
    pub temperature: f64,
    pub coverage: f64,
    pub raw_confidence: f64,
    pub raw_probability_margin: f64,
    pub raw_logit_margin: f64,
    pub raw_normalized_entropy: f64,
    pub raw_entropy_concentration: f64,
    pub calibrated_probabilities: Vec<f64>,
    pub calibrated_confidence: f64,
    pub calibrated_probability_margin: f64,
    pub scaled_logit_margin: f64,
    pub calibrated_normalized_entropy: f64,
    pub calibrated_entropy_concentration: f64,
}

/// Mean negative log-likelihood in nats at the given positive temperature.
pub fn nll_for_logits<L: AsRef<[f64]>>(samples: &[(L, usize)], temperature: f64) -> Result<f64> {
    if samples.is_empty() {
        return Err(GateError::invalid(
            "cannot compute NLL on an empty sample sequence",
        ));
    }
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(GateError::invalid(
            "temperature must be finite and positive",
        ));
    }
    let mut total = 0.0;
    for (logits, gold_index) in samples {
        let logits = logits.as_ref();
        if logits.len() < 2
            || *gold_index >= logits.len()
            || !logits.iter().all(|item| item.is_finite())
        {
            return Err(GateError::invalid("invalid logits or gold_index in sample"));
        }
        let scaled: Vec<f64> = logits.iter().map(|&item| item / temperature).collect();
        let top = scaled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let log_denom = top + neumaier_sum(scaled.iter().map(|&item| (item - top).exp())).ln();
        total += clamp_nonneg(log_denom - scaled[*gold_index]);
    }
    Ok(total / samples.len() as f64)
}

/// Search grid and clamp bounds for `fit_temperature_with_options`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FitTemperatureOptions {
    pub grid_min: f64,
    pub grid_max: f64,
    pub grid_points: usize,
    pub clamp_min: f64,
    pub clamp_max: f64,
}

impl Default for FitTemperatureOptions {
    fn default() -> Self {
        Self {
            grid_min: 0.25,
            grid_max: 5.0,
            grid_points: 81,
            clamp_min: 1.0,
            clamp_max: 5.0,
        }
    }
}

/// Result of fitting a single scalar temperature via log-grid + golden-section search.
#[derive(Clone, Debug, PartialEq)]
pub struct TemperatureFit {
    pub raw_temperature: f64,
    pub temperature: f64,
    pub clamped: bool,
    pub warning: Option<String>,
    pub raw_nll: f64,
    pub calibrated_nll: f64,
}

/// Fit temperature by NLL minimization using default bounds (`clamp_min = 1.0`,
/// `clamp_max = 5.0`).
pub fn fit_temperature<L: AsRef<[f64]>>(samples: &[(L, usize)]) -> Result<TemperatureFit> {
    fit_temperature_with_options(samples, FitTemperatureOptions::default())
}

/// Fit temperature by NLL minimization over a log-spaced grid followed by
/// 24-iteration golden-section refinement in log-space.
pub fn fit_temperature_with_options<L: AsRef<[f64]>>(
    samples: &[(L, usize)],
    options: FitTemperatureOptions,
) -> Result<TemperatureFit> {
    if samples.is_empty() {
        return Err(GateError::invalid(
            "fit_temperature requires at least one sample",
        ));
    }
    if !options.grid_min.is_finite()
        || !options.grid_max.is_finite()
        || options.grid_min <= 0.0
        || options.grid_max <= options.grid_min
        || options.grid_points < 3
    {
        return Err(GateError::invalid("invalid temperature grid bounds"));
    }
    if !options.clamp_min.is_finite()
        || !options.clamp_max.is_finite()
        || options.clamp_min < 0.5
        || options.clamp_max > 5.0
        || options.clamp_min > options.clamp_max
    {
        return Err(GateError::invalid(
            "clamp bounds must lie within [0.5, 5.0]",
        ));
    }

    let log_min = options.grid_min.ln();
    let log_max = options.grid_max.ln();
    let step = (log_max - log_min) / (options.grid_points - 1) as f64;
    let grid: Vec<f64> = (0..options.grid_points)
        .map(|index| (log_min + index as f64 * step).exp())
        .collect();
    let mut losses = Vec::with_capacity(grid.len());
    for &temp in &grid {
        losses.push(nll_for_logits(samples, temp)?);
    }
    let mut best_idx = 0usize;
    for idx in 1..losses.len() {
        if losses[idx] < losses[best_idx] {
            best_idx = idx;
        }
    }

    // Refine in log-space around the best grid neighbor using golden-section search.
    let mut left_log = grid[best_idx.saturating_sub(1)].ln();
    let mut right_log = grid[(best_idx + 1).min(grid.len() - 1)].ln();
    let phi = (1.0 + 5.0_f64.sqrt()) / 2.0;
    let resphi = 2.0 - phi;
    let mut x1 = left_log + resphi * (right_log - left_log);
    let mut x2 = right_log - resphi * (right_log - left_log);
    let mut f1 = nll_for_logits(samples, x1.exp())?;
    let mut f2 = nll_for_logits(samples, x2.exp())?;
    for _ in 0..24 {
        if f1 < f2 {
            right_log = x2;
            x2 = x1;
            f2 = f1;
            x1 = left_log + resphi * (right_log - left_log);
            f1 = nll_for_logits(samples, x1.exp())?;
        } else {
            left_log = x1;
            x1 = x2;
            f1 = f2;
            x2 = right_log - resphi * (right_log - left_log);
            f2 = nll_for_logits(samples, x2.exp())?;
        }
    }

    let mut raw_temp = (0.5 * (left_log + right_log)).exp();
    if losses[best_idx] < nll_for_logits(samples, raw_temp)? {
        raw_temp = grid[best_idx];
    }

    let raw_nll = nll_for_logits(samples, 1.0)?;
    let (clamped, clamped_temp, warning) = if raw_temp < options.clamp_min {
        (
            true,
            options.clamp_min,
            Some(format!(
                "fitted temperature {raw_temp:.4} < {:.2}; clamped to {:.2}",
                options.clamp_min, options.clamp_min
            )),
        )
    } else if raw_temp > options.clamp_max {
        (
            true,
            options.clamp_max,
            Some(format!(
                "fitted temperature {raw_temp:.4} > {:.2}; clamped to {:.2}",
                options.clamp_max, options.clamp_max
            )),
        )
    } else {
        (false, raw_temp, None)
    };
    let calibrated_nll = nll_for_logits(samples, clamped_temp)?;
    Ok(TemperatureFit {
        raw_temperature: raw_temp,
        temperature: clamped_temp,
        clamped,
        warning,
        raw_nll,
        calibrated_nll,
    })
}

/// Options for `fit_temperature_table` and `cross_fit_calibrated_uncertainties`.
#[derive(Clone, Debug, PartialEq)]
pub struct FitTableOptions {
    pub min_bucket_samples: usize,
    pub clamp_min: f64,
    pub clamp_max: f64,
    pub default_temperature: f64,
    pub model_sha256: Option<String>,
    pub runtime_sha256: Option<String>,
    pub prompt_version: Option<String>,
}

impl Default for FitTableOptions {
    fn default() -> Self {
        Self {
            min_bucket_samples: 10,
            clamp_min: 1.0,
            clamp_max: 5.0,
            default_temperature: 1.0,
            model_sha256: None,
            runtime_sha256: None,
            prompt_version: None,
        }
    }
}

/// Fit a per-`(question_type, option_count)` temperature calibration table.
pub fn fit_temperature_table(
    samples: &[CalibrationSample],
    options: &FitTableOptions,
) -> Result<TemperatureCalibrationTable> {
    if samples.is_empty() {
        return Err(GateError::invalid(
            "fit_temperature_table requires at least one sample",
        ));
    }
    if options.min_bucket_samples == 0 {
        return Err(GateError::invalid("min_bucket_samples must be at least 1"));
    }
    if !options.default_temperature.is_finite()
        || !(0.5..=5.0).contains(&options.default_temperature)
    {
        return Err(GateError::invalid(
            "default_temperature must be finite in [0.5, 5.0]",
        ));
    }
    for sample in samples {
        sample.validate()?;
    }

    let fit_opts = FitTemperatureOptions {
        clamp_min: options.clamp_min,
        clamp_max: options.clamp_max,
        ..FitTemperatureOptions::default()
    };

    let mut by_bucket: BTreeMap<(QuestionKind, usize), Vec<&CalibrationSample>> = BTreeMap::new();
    let mut by_type: BTreeMap<QuestionKind, Vec<&CalibrationSample>> = BTreeMap::new();
    for sample in samples {
        by_bucket
            .entry((sample.question_type, sample.option_count()))
            .or_default()
            .push(sample);
        by_type
            .entry(sample.question_type)
            .or_default()
            .push(sample);
    }

    let mut warnings = Vec::new();
    let mut type_fallbacks = BTreeMap::new();
    for (kind, group) in &by_type {
        let pairs: Vec<(&[f64], usize)> = group
            .iter()
            .map(|item| (item.raw_label_logits.as_slice(), item.gold_index))
            .collect();
        let fit = fit_temperature_with_options(&pairs, fit_opts)?;
        type_fallbacks.insert(*kind, fit.temperature);
        if fit.clamped
            && let Some(warn) = fit.warning
        {
            warnings.push(format!("type {kind}: {warn}"));
        }
    }

    let mut buckets = OrderedMap::with_capacity(by_bucket.len());
    for ((kind, option_count), group) in &by_bucket {
        let key = bucket_key(*kind, *option_count)?;
        let pairs: Vec<(&[f64], usize)> = group
            .iter()
            .map(|item| (item.raw_label_logits.as_slice(), item.gold_index))
            .collect();
        if group.len() < options.min_bucket_samples {
            let fallback_temp = type_fallbacks
                .get(kind)
                .copied()
                .unwrap_or(options.default_temperature);
            let raw_nll = nll_for_logits(&pairs, 1.0)?;
            let cal_nll = nll_for_logits(&pairs, fallback_temp)?;
            let msg = format!(
                "bucket {key} has {} < {} samples; using {kind} fallback temperature {fallback_temp:.4}",
                group.len(),
                options.min_bucket_samples
            );
            warnings.push(msg.clone());
            buckets.insert(
                key,
                BucketCalibration {
                    question_type: *kind,
                    option_count: *option_count,
                    sample_count: group.len(),
                    raw_temperature: fallback_temp,
                    temperature: fallback_temp,
                    clamped: true,
                    warning: Some(msg),
                    raw_nll,
                    calibrated_nll: cal_nll,
                },
            );
            continue;
        }

        let fit = fit_temperature_with_options(&pairs, fit_opts)?;
        let bucket_warn = fit.warning.map(|warn| {
            let formatted = format!("bucket {key}: {warn}");
            warnings.push(formatted.clone());
            formatted
        });
        buckets.insert(
            key,
            BucketCalibration {
                question_type: *kind,
                option_count: *option_count,
                sample_count: group.len(),
                raw_temperature: fit.raw_temperature,
                temperature: fit.temperature,
                clamped: fit.clamped,
                warning: bucket_warn,
                raw_nll: fit.raw_nll,
                calibrated_nll: fit.calibrated_nll,
            },
        );
    }

    let table = TemperatureCalibrationTable {
        status: CalibrationStatus::FittedRequiresHeldOutValidation,
        model_sha256: options.model_sha256.clone(),
        runtime_sha256: options.runtime_sha256.clone(),
        prompt_version: options.prompt_version.clone(),
        min_bucket_samples: options.min_bucket_samples,
        default_temperature: options.default_temperature,
        buckets,
        type_fallbacks,
        warnings,
    };
    table.validate()?;
    Ok(table)
}

/// Compute `softmax(logits / temperature)` with strict finiteness validation.
pub fn calibrated_probabilities(logits: &[f64], temperature: f64) -> Result<Vec<f64>> {
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(GateError::invalid(
            "temperature must be finite and positive",
        ));
    }
    if logits.len() < 2 || !logits.iter().all(|item| item.is_finite()) {
        return Err(GateError::invalid(
            "label logits must be finite and contain at least two values",
        ));
    }
    let scaled: Vec<f64> = logits.iter().map(|&item| item / temperature).collect();
    stable_softmax(&scaled)
}

/// Compute raw and temperature-calibrated margin and entropy metrics.
pub fn calibrated_uncertainty(
    logits: &[f64],
    question_type: QuestionKind,
    coverage: f64,
    table: Option<&TemperatureCalibrationTable>,
    temperature: Option<f64>,
) -> Result<CalibratedUncertainty> {
    if !coverage.is_finite() || !(0.0..=1.0).contains(&coverage) {
        return Err(GateError::invalid("coverage must be finite in [0.0, 1.0]"));
    }
    let raw_probs = stable_softmax(logits)?;
    let option_count = logits.len();
    if !(2..=255).contains(&option_count) {
        return Err(GateError::invalid("option_count must be between 2 and 255"));
    }
    let resolved_temp = match temperature {
        Some(t) => t,
        None => match table {
            Some(tbl) => tbl.temperature_for(question_type, option_count)?,
            None => 1.0,
        },
    };
    if !resolved_temp.is_finite() || !(0.5..=5.0).contains(&resolved_temp) {
        return Err(GateError::invalid(
            "temperature must be finite in [0.5, 5.0]",
        ));
    }
    let cal_probs = calibrated_probabilities(logits, resolved_temp)?;
    let raw_l_margin = logit_margin(logits)?;
    let raw_conf = raw_probs[best_index(&raw_probs)];
    let cal_conf = cal_probs[best_index(&cal_probs)];
    Ok(CalibratedUncertainty {
        question_type,
        option_count,
        temperature: resolved_temp,
        coverage,
        raw_confidence: raw_conf,
        raw_probability_margin: probability_margin(&raw_probs)?,
        raw_logit_margin: raw_l_margin,
        raw_normalized_entropy: normalized_entropy(&raw_probs)?,
        raw_entropy_concentration: entropy_concentration(&raw_probs)?,
        calibrated_probabilities: cal_probs.clone(),
        calibrated_confidence: cal_conf,
        calibrated_probability_margin: probability_margin(&cal_probs)?,
        scaled_logit_margin: raw_l_margin / resolved_temp,
        calibrated_normalized_entropy: normalized_entropy(&cal_probs)?,
        calibrated_entropy_concentration: entropy_concentration(&cal_probs)?,
    })
}

/// Leave-one-suite-out cross-fitting of per-bucket temperatures.
///
/// Each suite's questions are calibrated exclusively using temperatures fitted
/// on the remaining suites, preventing circular in-sample calibration claims.
/// When only one suite is present, falls back to 5-fold cross-fitting by index.
pub fn cross_fit_calibrated_uncertainties(
    samples: &[CalibrationSample],
    options: &FitTableOptions,
) -> Result<(
    Vec<CalibratedUncertainty>,
    BTreeMap<String, TemperatureCalibrationTable>,
)> {
    if samples.is_empty() {
        return Ok((Vec::new(), BTreeMap::new()));
    }
    for sample in samples {
        sample.validate()?;
    }

    let fold_opts = FitTableOptions {
        min_bucket_samples: options.min_bucket_samples,
        clamp_min: options.clamp_min,
        clamp_max: options.clamp_max,
        default_temperature: options.default_temperature,
        model_sha256: None,
        runtime_sha256: None,
        prompt_version: None,
    };

    let suites: BTreeSet<&str> = samples.iter().map(|s| s.suite.as_str()).collect();
    let mut tables = BTreeMap::new();
    let mut results: Vec<Option<CalibratedUncertainty>> = vec![None; samples.len()];

    if suites.len() >= 2 {
        for held_out in suites {
            let train: Vec<CalibrationSample> = samples
                .iter()
                .filter(|s| s.suite != held_out)
                .cloned()
                .collect();
            let mut table = fit_temperature_table(&train, &fold_opts)?;
            table.status = CalibrationStatus::ValidatedOnHeldOut;
            for (index, sample) in samples.iter().enumerate() {
                if sample.suite == held_out {
                    results[index] = Some(calibrated_uncertainty(
                        &sample.raw_label_logits,
                        sample.question_type,
                        sample.coverage,
                        Some(&table),
                        None,
                    )?);
                }
            }
            tables.insert(held_out.to_owned(), table);
        }
    } else {
        let folds = samples.len().min(5);
        if folds < 2 {
            let table = fit_temperature_table(samples, &fold_opts)?;
            let mut out = Vec::with_capacity(samples.len());
            for sample in samples {
                out.push(calibrated_uncertainty(
                    &sample.raw_label_logits,
                    sample.question_type,
                    sample.coverage,
                    Some(&table),
                    None,
                )?);
            }
            tables.insert("all".to_owned(), table);
            return Ok((out, tables));
        }
        for fold in 0..folds {
            let train: Vec<CalibrationSample> = samples
                .iter()
                .enumerate()
                .filter(|(idx, _)| idx % folds != fold)
                .map(|(_, s)| s.clone())
                .collect();
            let mut table = fit_temperature_table(&train, &fold_opts)?;
            table.status = CalibrationStatus::ValidatedOnHeldOut;
            for (index, sample) in samples.iter().enumerate() {
                if index % folds == fold {
                    results[index] = Some(calibrated_uncertainty(
                        &sample.raw_label_logits,
                        sample.question_type,
                        sample.coverage,
                        Some(&table),
                        None,
                    )?);
                }
            }
            tables.insert(format!("fold_{fold}"), table);
        }
    }

    let mut validated = Vec::with_capacity(samples.len());
    for item in results {
        match item {
            Some(unc) => validated.push(unc),
            None => return Err(GateError::invalid("cross-fit left an uncalibrated sample")),
        }
    }
    Ok((validated, tables))
}

// ---------------------------------------------------------------------------
// Two-Permutation Option-Order Consistency Gate
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChoiceQuestion {
    #[serde(default)]
    pub instructions: Option<Value>,
    pub criteria: OrderedMap<Value>,
}

impl ChoiceQuestion {
    pub fn validate(&self) -> Result<()> {
        if !(2..=255).contains(&self.criteria.len()) {
            return Err(GateError::invalid(
                "choice criteria must contain between 2 and 255 options",
            ));
        }
        if self.criteria.keys().any(|k| k.is_empty()) {
            return Err(GateError::invalid("choice option ids must be nonempty"));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScoreQuestion {
    #[serde(default)]
    pub instructions: Option<Value>,
    pub criteria: Vec<Value>,
}

impl ScoreQuestion {
    pub fn validate(&self) -> Result<()> {
        if !(2..=10).contains(&self.criteria.len()) {
            return Err(GateError::invalid(
                "score criteria must contain between 2 and 10 levels",
            ));
        }
        if self.criteria.iter().any(Value::is_null) {
            return Err(GateError::invalid("score criteria entries cannot be null"));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct NoulCriteria {
    #[serde(rename = "true")]
    pub true_desc: Option<Value>,
    #[serde(rename = "false")]
    pub false_desc: Option<Value>,
}

impl<'de> Deserialize<'de> for NoulCriteria {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        let Some(map) = value.as_object() else {
            return Err(serde::de::Error::custom(
                "expected JSON object for noul criteria",
            ));
        };
        let mut true_desc = None;
        let mut false_desc = None;
        for (key, entry) in map {
            match key.as_str() {
                "true" => true_desc = (!entry.is_null()).then(|| entry.clone()),
                "false" => false_desc = (!entry.is_null()).then(|| entry.clone()),
                other => return Err(serde::de::Error::unknown_field(other, &["true", "false"])),
            }
        }
        Ok(Self {
            true_desc,
            false_desc,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NoulQuestion {
    #[serde(default)]
    pub instructions: Option<Value>,
    #[serde(default)]
    pub criteria: Option<NoulCriteria>,
}

impl NoulQuestion {
    pub fn validate(&self) -> Result<()> {
        let has_instructions = self.instructions.as_ref().is_some_and(|v| !v.is_null());
        let has_rubric = self.criteria.as_ref().is_some_and(|c| {
            c.true_desc.as_ref().is_some_and(|v| !v.is_null())
                || c.false_desc.as_ref().is_some_and(|v| !v.is_null())
        });
        if !has_instructions && !has_rubric {
            return Err(GateError::invalid(
                "noul question must specify instructions or a rubric",
            ));
        }
        Ok(())
    }
}

/// Discriminated question model matching `unridden/api/schema.py::Question`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum GateQuestion {
    Choice(ChoiceQuestion),
    Score(ScoreQuestion),
    Noul(NoulQuestion),
}

impl GateQuestion {
    pub const fn kind(&self) -> QuestionKind {
        match self {
            Self::Choice(_) => QuestionKind::Choice,
            Self::Score(_) => QuestionKind::Score,
            Self::Noul(_) => QuestionKind::Noul,
        }
    }

    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Choice(q) => q.validate(),
            Self::Score(q) => q.validate(),
            Self::Noul(q) => q.validate(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChoiceAnswer {
    pub choice: String,
    pub probabilities: OrderedMap<f64>,
    pub confidence: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScoreAnswer {
    pub score: f64,
    pub legend: OrderedMap<Value>,
    pub probabilities: OrderedMap<f64>,
    pub confidence: f64,
}

/// Binary `true`/`false` proposition answer (`noul: P(true)` only; no `confidence`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NoulAnswer {
    pub noul: f64,
}

/// Discriminated answer model matching `unridden/api/schema.py::Answer`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum GateAnswer {
    Choice(ChoiceAnswer),
    Score(ScoreAnswer),
    Noul(NoulAnswer),
}

/// Top-1 option identifier across `choice` (`str`), `score` (`int`), and `noul` (`bool`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Top1Value {
    Choice(String),
    ScoreLevel(usize),
    Noul(bool),
}

impl fmt::Display for Top1Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Choice(key) => f.write_str(key),
            Self::ScoreLevel(level) => write!(f, "{level}"),
            Self::Noul(flag) => f.write_str(if *flag { "true" } else { "false" }),
        }
    }
}

/// Comparison between an original readout and its option-permuted probe.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PermutationStability {
    pub original_top1: Top1Value,
    pub permuted_top1: Top1Value,
    pub flipped: bool,
    pub max_probability_delta: f64,
    pub total_variation_distance: f64,
    pub realigned_probabilities: OrderedMap<f64>,
    pub mean_probabilities: OrderedMap<f64>,
    pub post_probe_margin: f64,
    pub post_probe_entropy: f64,
}

/// Return `true` if the question has caller-ordered options (`Choice` or `Score`).
pub fn is_permutable(question: &GateQuestion) -> bool {
    matches!(question, GateQuestion::Choice(_) | GateQuestion::Score(_))
}

/// Permute (by default reverse) the criteria order of a `ChoiceQuestion`.
///
/// Enforces that the semantic option set remains identical.
pub fn permute_choice_question(
    question: &ChoiceQuestion,
    order: Option<&[&str]>,
) -> Result<ChoiceQuestion> {
    question.validate()?;
    let original_keys: Vec<&str> = question.criteria.keys().collect();
    let target_order: Vec<&str> = match order {
        None => original_keys.iter().copied().rev().collect(),
        Some(custom) => custom.to_vec(),
    };
    let orig_set: HashSet<&str> = original_keys.iter().copied().collect();
    let target_set: HashSet<&str> = target_order.iter().copied().collect();
    if target_order.len() != original_keys.len() || target_set != orig_set {
        return Err(GateError::invalid(
            "permuted option order must contain the exact same option keys",
        ));
    }
    let mut criteria = OrderedMap::with_capacity(target_order.len());
    for key in target_order {
        criteria.insert(key.to_owned(), question.criteria[key].clone());
    }
    Ok(ChoiceQuestion {
        instructions: question.instructions.clone(),
        criteria,
    })
}

/// Reverse the criteria scale of a `ScoreQuestion`.
pub fn permute_score_question(question: &ScoreQuestion) -> Result<ScoreQuestion> {
    question.validate()?;
    let mut criteria = question.criteria.clone();
    criteria.reverse();
    Ok(ScoreQuestion {
        instructions: question.instructions.clone(),
        criteria,
    })
}

/// Return a permuted copy of a `GateQuestion` (reversing options for `Choice`/`Score`).
pub fn permute_question(question: &GateQuestion, order: Option<&[&str]>) -> Result<GateQuestion> {
    match question {
        GateQuestion::Choice(q) => Ok(GateQuestion::Choice(permute_choice_question(q, order)?)),
        GateQuestion::Score(q) => {
            if order.is_some() {
                return Err(GateError::invalid(
                    "custom key order applies only to ChoiceQuestion",
                ));
            }
            Ok(GateQuestion::Score(permute_score_question(q)?))
        }
        GateQuestion::Noul(q) => {
            if order.is_some() {
                return Err(GateError::invalid(
                    "custom key order applies only to ChoiceQuestion",
                ));
            }
            q.validate()?;
            Ok(GateQuestion::Noul(q.clone()))
        }
    }
}

/// Extract canonical option-keyed probabilities in the question's option order.
pub fn canonical_probabilities(
    question: &GateQuestion,
    answer: &GateAnswer,
) -> Result<OrderedMap<f64>> {
    match (question, answer) {
        (GateQuestion::Choice(q), GateAnswer::Choice(a)) => {
            q.validate()?;
            let q_keys: HashSet<&str> = q.criteria.keys().collect();
            let a_keys: HashSet<&str> = a.probabilities.keys().collect();
            if q_keys != a_keys {
                return Err(GateError::invalid(
                    "ChoiceAnswer keys do not match ChoiceQuestion criteria",
                ));
            }
            let mut out = OrderedMap::with_capacity(q.criteria.len());
            for key in q.criteria.keys() {
                let p = a.probabilities[key];
                if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                    return Err(GateError::invalid(
                        "ChoiceAnswer probabilities must be finite in [0.0, 1.0]",
                    ));
                }
                out.insert(key.to_owned(), p);
            }
            Ok(out)
        }
        (GateQuestion::Score(q), GateAnswer::Score(a)) => {
            q.validate()?;
            let count = q.criteria.len();
            let expected: HashSet<String> = (0..count).map(|i| i.to_string()).collect();
            let actual: HashSet<String> = a.probabilities.keys().map(str::to_owned).collect();
            if actual != expected {
                return Err(GateError::invalid(
                    "ScoreAnswer keys do not match ScoreQuestion levels",
                ));
            }
            let mut out = OrderedMap::with_capacity(count);
            for index in 0..count {
                let key = index.to_string();
                let p = a.probabilities[&key];
                if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                    return Err(GateError::invalid(
                        "ScoreAnswer probabilities must be finite in [0.0, 1.0]",
                    ));
                }
                out.insert(key, p);
            }
            Ok(out)
        }
        (GateQuestion::Noul(q), GateAnswer::Noul(a)) => {
            q.validate()?;
            if !a.noul.is_finite() || !(0.0..=1.0).contains(&a.noul) {
                return Err(GateError::invalid(
                    "NoulAnswer probability must be finite in [0.0, 1.0]",
                ));
            }
            let mut out = OrderedMap::with_capacity(2);
            out.insert("true".to_owned(), a.noul);
            out.insert("false".to_owned(), 1.0 - a.noul);
            Ok(out)
        }
        _ => Err(GateError::invalid("question and answer types do not match")),
    }
}

/// Realign permuted answer probabilities back to the original question's option order.
///
/// Verifies that the semantic option set and option descriptions were not altered.
pub fn realign_probabilities(
    original_question: &GateQuestion,
    permuted_question: &GateQuestion,
    permuted_answer: &GateAnswer,
) -> Result<OrderedMap<f64>> {
    match original_question {
        GateQuestion::Choice(orig) => {
            orig.validate()?;
            let (GateQuestion::Choice(perm_q), GateAnswer::Choice(perm_a)) =
                (permuted_question, permuted_answer)
            else {
                return Err(GateError::invalid(
                    "expected ChoiceQuestion and ChoiceAnswer for realignment",
                ));
            };
            perm_q.validate()?;
            let orig_keys: HashSet<&str> = orig.criteria.keys().collect();
            let perm_keys: HashSet<&str> = perm_q.criteria.keys().collect();
            if perm_keys != orig_keys {
                return Err(GateError::invalid(
                    "permuted ChoiceQuestion changed the semantic option set",
                ));
            }
            for (key, orig_desc) in orig.criteria.iter() {
                if &perm_q.criteria[key] != orig_desc {
                    return Err(GateError::invalid(format!(
                        "permuted ChoiceQuestion altered description for option {key:?}"
                    )));
                }
            }
            let ans_keys: HashSet<&str> = perm_a.probabilities.keys().collect();
            if ans_keys != orig_keys {
                return Err(GateError::invalid(
                    "permuted ChoiceAnswer keys do not match option set",
                ));
            }
            let mut out = OrderedMap::with_capacity(orig.criteria.len());
            for key in orig.criteria.keys() {
                let p = perm_a.probabilities[key];
                if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                    return Err(GateError::invalid(
                        "permuted ChoiceAnswer probabilities must be finite in [0.0, 1.0]",
                    ));
                }
                out.insert(key.to_owned(), p);
            }
            Ok(out)
        }
        GateQuestion::Score(orig) => {
            orig.validate()?;
            let (GateQuestion::Score(perm_q), GateAnswer::Score(perm_a)) =
                (permuted_question, permuted_answer)
            else {
                return Err(GateError::invalid(
                    "expected ScoreQuestion and ScoreAnswer for realignment",
                ));
            };
            perm_q.validate()?;
            let count = orig.criteria.len();
            if perm_q.criteria.len() != count {
                return Err(GateError::invalid(
                    "permuted ScoreQuestion changed level count",
                ));
            }
            let is_reversed = orig.criteria.iter().rev().eq(perm_q.criteria.iter());
            let is_identical = orig.criteria == perm_q.criteria;
            if !(is_reversed || is_identical) {
                return Err(GateError::invalid(
                    "permuted ScoreQuestion criteria must be either reversed or identical",
                ));
            }
            let expected: HashSet<String> = (0..count).map(|i| i.to_string()).collect();
            let actual: HashSet<String> = perm_a.probabilities.keys().map(str::to_owned).collect();
            if actual != expected {
                return Err(GateError::invalid(
                    "permuted ScoreAnswer keys do not match score levels",
                ));
            }
            let mut out = OrderedMap::with_capacity(count);
            for index in 0..count {
                let src = if is_reversed && !is_identical {
                    (count - 1 - index).to_string()
                } else {
                    index.to_string()
                };
                let p = perm_a.probabilities[&src];
                if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                    return Err(GateError::invalid(
                        "permuted ScoreAnswer probabilities must be finite in [0.0, 1.0]",
                    ));
                }
                out.insert(index.to_string(), p);
            }
            Ok(out)
        }
        GateQuestion::Noul(orig) => {
            orig.validate()?;
            let (GateQuestion::Noul(perm_q), GateAnswer::Noul(perm_a)) =
                (permuted_question, permuted_answer)
            else {
                return Err(GateError::invalid(
                    "expected NoulQuestion and NoulAnswer for realignment",
                ));
            };
            perm_q.validate()?;
            if !perm_a.noul.is_finite() || !(0.0..=1.0).contains(&perm_a.noul) {
                return Err(GateError::invalid(
                    "permuted NoulAnswer probability must be finite in [0.0, 1.0]",
                ));
            }
            let mut out = OrderedMap::with_capacity(2);
            out.insert("true".to_owned(), perm_a.noul);
            out.insert("false".to_owned(), 1.0 - perm_a.noul);
            Ok(out)
        }
    }
}

fn top1_of(
    question: &GateQuestion,
    answer: &GateAnswer,
    realigned: &OrderedMap<f64>,
) -> Result<Top1Value> {
    match (question, answer) {
        (GateQuestion::Choice(_), GateAnswer::Choice(a)) => Ok(Top1Value::Choice(a.choice.clone())),
        (GateQuestion::Score(_), GateAnswer::Score(_)) => {
            let count = realigned.len();
            if count == 0 {
                return Err(GateError::invalid("empty score probabilities"));
            }
            let mut best = 0usize;
            let mut best_prob = realigned["0"];
            for idx in 1..count {
                let key = idx.to_string();
                let prob = realigned[&key];
                if prob > best_prob {
                    best = idx;
                    best_prob = prob;
                }
            }
            Ok(Top1Value::ScoreLevel(best))
        }
        (GateQuestion::Noul(_), GateAnswer::Noul(a)) => Ok(Top1Value::Noul(a.noul >= 0.5)),
        _ => Err(GateError::invalid("mismatched question and answer types")),
    }
}

/// Measure argmax flip and probability drift under option permutation.
pub fn compare_permutation_answers(
    original_question: &GateQuestion,
    original_answer: &GateAnswer,
    permuted_question: &GateQuestion,
    permuted_answer: &GateAnswer,
) -> Result<PermutationStability> {
    let orig_probs = canonical_probabilities(original_question, original_answer)?;
    let perm_probs = realign_probabilities(original_question, permuted_question, permuted_answer)?;
    let orig_top1 = top1_of(original_question, original_answer, &orig_probs)?;
    let perm_top1 = match (original_question, permuted_answer) {
        (GateQuestion::Choice(_), GateAnswer::Choice(a)) => Top1Value::Choice(a.choice.clone()),
        _ => top1_of(original_question, permuted_answer, &perm_probs)?,
    };

    let mut deltas = Vec::with_capacity(orig_probs.len());
    let mut mean_probs = OrderedMap::with_capacity(orig_probs.len());
    let mut mean_values = Vec::with_capacity(orig_probs.len());
    for (key, &orig_p) in orig_probs.iter() {
        let perm_p = perm_probs[key];
        deltas.push((orig_p - perm_p).abs());
        let mean_p = 0.5 * (orig_p + perm_p);
        mean_probs.insert(key.to_owned(), mean_p);
        mean_values.push(mean_p);
    }

    let max_delta = clamp_unit(deltas.iter().copied().fold(0.0_f64, f64::max));
    let tvd = clamp_unit(0.5 * deltas.iter().sum::<f64>());
    let post_probe_margin = probability_margin(&mean_values)?;
    let post_probe_entropy = normalized_entropy(&mean_values)?;

    Ok(PermutationStability {
        flipped: orig_top1 != perm_top1,
        original_top1: orig_top1,
        permuted_top1: perm_top1,
        max_probability_delta: max_delta,
        total_variation_distance: tvd,
        realigned_probabilities: perm_probs,
        mean_probabilities: mean_probs,
        post_probe_margin,
        post_probe_entropy,
    })
}

// ---------------------------------------------------------------------------
// Combined Calibrated Margin + Permutation Gate Decision Policy
// ---------------------------------------------------------------------------

/// Thresholds for the two-stage Calibrated Margin + Permutation Gate.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EscalationGateConfig {
    pub high_margin_threshold: f64,
    pub low_margin_threshold: f64,
    pub min_coverage: f64,
    pub max_tvd_threshold: f64,
    pub post_probe_margin_threshold: f64,
    pub probe_before_escalate_on_low_margin: bool,
}

impl Default for EscalationGateConfig {
    fn default() -> Self {
        Self {
            high_margin_threshold: 0.60,
            low_margin_threshold: 0.20,
            min_coverage: 0.10,
            max_tvd_threshold: 0.25,
            post_probe_margin_threshold: 0.35,
            probe_before_escalate_on_low_margin: false,
        }
    }
}

impl EscalationGateConfig {
    pub fn validate(&self) -> Result<()> {
        let bounded = [
            ("high_margin_threshold", self.high_margin_threshold),
            ("low_margin_threshold", self.low_margin_threshold),
            ("min_coverage", self.min_coverage),
            ("max_tvd_threshold", self.max_tvd_threshold),
            (
                "post_probe_margin_threshold",
                self.post_probe_margin_threshold,
            ),
        ];
        for (name, value) in bounded {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(GateError::invalid(format!(
                    "{name} must be finite in [0.0, 1.0]"
                )));
            }
        }
        if self.low_margin_threshold > self.high_margin_threshold {
            return Err(GateError::invalid(
                "low_margin_threshold must not exceed high_margin_threshold",
            ));
        }
        Ok(())
    }
}

/// Routing decision for a single question from the primary model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GateDecision {
    pub question_id: String,
    pub action: GateAction,
    pub reason: GateReason,
    pub uncertainty: CalibratedUncertainty,
    #[serde(default)]
    pub stability: Option<PermutationStability>,
}

/// Optional Stage 2 permutation-probe evidence passed to `evaluate_question_gate`.
#[derive(Clone, Copy, Debug)]
pub struct PermutationProbe<'a> {
    pub original_answer: &'a GateAnswer,
    pub permuted_question: &'a GateQuestion,
    pub permuted_answer: &'a GateAnswer,
}

/// Evaluate the two-stage Calibrated Margin + Permutation Gate for one question.
pub fn evaluate_question_gate(
    question_id: &str,
    question: &GateQuestion,
    logits: &[f64],
    coverage: f64,
    config: Option<&EscalationGateConfig>,
    calibration: Option<&TemperatureCalibrationTable>,
    probe: Option<PermutationProbe<'_>>,
) -> Result<GateDecision> {
    if question_id.is_empty() {
        return Err(GateError::invalid("question_id must be nonempty"));
    }
    question.validate()?;
    let default_cfg = EscalationGateConfig::default();
    let cfg = config.unwrap_or(&default_cfg);
    cfg.validate()?;

    let uncertainty = calibrated_uncertainty(logits, question.kind(), coverage, calibration, None)?;
    if coverage < cfg.min_coverage {
        return Ok(GateDecision {
            question_id: question_id.to_owned(),
            action: GateAction::Escalate,
            reason: GateReason::LowCoverage,
            uncertainty,
            stability: None,
        });
    }

    if let Some(stage2) = probe {
        let stability = compare_permutation_answers(
            question,
            stage2.original_answer,
            stage2.permuted_question,
            stage2.permuted_answer,
        )?;
        let (action, reason) = if stability.flipped {
            (GateAction::Escalate, GateReason::PermutationFlip)
        } else if stability.total_variation_distance > cfg.max_tvd_threshold {
            (GateAction::Escalate, GateReason::PermutationTvd)
        } else if stability.post_probe_margin < cfg.post_probe_margin_threshold {
            (GateAction::Escalate, GateReason::LowPostProbeMargin)
        } else {
            (GateAction::AcceptPrimary, GateReason::PermutationStable)
        };
        return Ok(GateDecision {
            question_id: question_id.to_owned(),
            action,
            reason,
            uncertainty,
            stability: Some(stability),
        });
    }

    let margin = uncertainty.calibrated_probability_margin;
    let (action, reason) = if margin >= cfg.high_margin_threshold {
        (GateAction::AcceptPrimary, GateReason::HighCalibratedMargin)
    } else if margin < cfg.low_margin_threshold {
        if cfg.probe_before_escalate_on_low_margin && is_permutable(question) {
            (
                GateAction::RunPermutationProbe,
                GateReason::BorderlineMargin,
            )
        } else {
            (GateAction::Escalate, GateReason::LowCalibratedMargin)
        }
    } else if is_permutable(question) {
        (
            GateAction::RunPermutationProbe,
            GateReason::BorderlineMargin,
        )
    } else {
        (GateAction::Escalate, GateReason::LowCalibratedMargin)
    };

    Ok(GateDecision {
        question_id: question_id.to_owned(),
        action,
        reason,
        uncertainty,
        stability: None,
    })
}

/// Build the subset of permuted questions needed for Stage 2 probing.
pub fn build_permutation_probe_questions(
    questions: &OrderedMap<GateQuestion>,
    stage1_decisions: &OrderedMap<GateDecision>,
) -> Result<OrderedMap<GateQuestion>> {
    let mut probe = OrderedMap::new();
    for (qid, decision) in stage1_decisions.iter() {
        if decision.action == GateAction::RunPermutationProbe {
            let question = questions
                .get(qid)
                .ok_or_else(|| GateError::invalid(format!("unknown question id {qid:?}")))?;
            if is_permutable(question) {
                probe.insert(qid.to_owned(), permute_question(question, None)?);
            }
        }
    }
    Ok(probe)
}

// ---------------------------------------------------------------------------
// Selective-Prediction & Paired-Escalation Metrics
// ---------------------------------------------------------------------------

/// One tie-group operating point on a selective-prediction risk-coverage curve.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RiskCoveragePoint {
    pub threshold: f64,
    pub accepted_count: usize,
    pub coverage: f64,
    pub accuracy: f64,
    pub risk: f64,
}

/// One operating point on a paired primary-to-secondary escalation curve.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EscalationPoint {
    pub signal: String,
    pub budget_questions: usize,
    pub escalation_rate: f64,
    pub threshold: Option<f64>,
    pub rescues: usize,
    pub reversals: usize,
    pub both_correct: usize,
    pub both_wrong: usize,
    pub net_gain: i64,
    pub rescue_to_reversal_ratio: Option<f64>,
    pub routed_correct: usize,
    pub routed_accuracy: f64,
}

/// Mean squared error between top-label confidence and empirical correctness.
pub fn brier_toplabel(confidences: &[f64], correct: &[bool]) -> Result<f64> {
    if confidences.is_empty() || confidences.len() != correct.len() {
        return Err(GateError::invalid(
            "confidences and correct must be non-empty and equal length",
        ));
    }
    if !confidences.iter().all(|c| c.is_finite()) {
        return Err(GateError::invalid("confidences must be finite"));
    }
    let total: f64 = confidences
        .iter()
        .zip(correct.iter())
        .map(|(&conf, &ok)| {
            let target = if ok { 1.0 } else { 0.0 };
            (conf - target).powi(2)
        })
        .sum();
    Ok(total / confidences.len() as f64)
}

/// Mean multi-class Brier score `sum_k (p_k - y_k)^2` across questions.
pub fn multiclass_brier<S: AsRef<str>>(
    probabilities: &[OrderedMap<f64>],
    gold_keys: &[S],
) -> Result<f64> {
    if probabilities.is_empty() || probabilities.len() != gold_keys.len() {
        return Err(GateError::invalid(
            "probabilities and gold_keys must be non-empty and equal length",
        ));
    }
    let mut total = 0.0;
    for (dist, gold) in probabilities.iter().zip(gold_keys.iter()) {
        let gold = gold.as_ref();
        if !dist.contains_key(gold) {
            return Err(GateError::invalid(format!(
                "gold key {gold:?} not present in distribution"
            )));
        }
        for (key, &prob) in dist.iter() {
            if !prob.is_finite() {
                return Err(GateError::invalid("probabilities must be finite"));
            }
            let target = if key == gold { 1.0 } else { 0.0 };
            total += (prob - target).powi(2);
        }
    }
    Ok(total / probabilities.len() as f64)
}

/// Mean negative log-likelihood of the gold option key.
pub fn gold_nll<S: AsRef<str>>(probabilities: &[OrderedMap<f64>], gold_keys: &[S]) -> Result<f64> {
    if probabilities.is_empty() || probabilities.len() != gold_keys.len() {
        return Err(GateError::invalid(
            "probabilities and gold_keys must be non-empty and equal length",
        ));
    }
    let mut total = 0.0;
    for (dist, gold) in probabilities.iter().zip(gold_keys.iter()) {
        let gold = gold.as_ref();
        let &prob = dist.get(gold).ok_or_else(|| {
            GateError::invalid(format!("gold key {gold:?} not present in distribution"))
        })?;
        if !prob.is_finite() {
            return Err(GateError::invalid("probabilities must be finite"));
        }
        let p_gold = prob.max(1e-300);
        total += -p_gold.ln();
    }
    Ok(total / probabilities.len() as f64)
}

/// Compute scalar Expected Calibration Error (fixed-width or equal-mass bins).
pub fn expected_calibration_error(
    confidences: &[f64],
    correct: &[bool],
    bins: usize,
    equal_mass: bool,
) -> Result<f64> {
    if confidences.is_empty() || confidences.len() != correct.len() {
        return Err(GateError::invalid(
            "confidences and correct must be non-empty and equal length",
        ));
    }
    if !confidences.iter().all(|c| c.is_finite()) {
        return Err(GateError::invalid("confidences must be finite"));
    }
    if bins < 1 {
        return Err(GateError::invalid("bins must be at least 1"));
    }
    let n = confidences.len();
    if !equal_mass {
        let mut ece = 0.0;
        let max_bin = (bins - 1) as isize;
        for index in 0..bins {
            let mut count = 0usize;
            let mut acc_sum = 0.0;
            let mut conf_sum = 0.0;
            for (&conf, &is_corr) in confidences.iter().zip(correct.iter()) {
                let bucket = ((conf * bins as f64).trunc() as isize).min(max_bin);
                if bucket == index as isize {
                    count += 1;
                    if is_corr {
                        acc_sum += 1.0;
                    }
                    conf_sum += conf;
                }
            }
            if count == 0 {
                continue;
            }
            let acc = acc_sum / count as f64;
            let mean_conf = conf_sum / count as f64;
            ece += (count as f64 / n as f64) * (acc - mean_conf).abs();
        }
        return Ok(ece);
    }

    // Equal-mass binning sorts by confidence and partitions into at most `bins`
    // slices while keeping exact confidence ties in the same bin.
    let mut paired: Vec<(f64, bool)> = confidences
        .iter()
        .copied()
        .zip(correct.iter().copied())
        .collect();
    paired.sort_by(|a, b| a.0.total_cmp(&b.0));
    let target_size = (n / bins).max(1);
    let mut ece = 0.0;
    let mut index = 0usize;
    while index < n {
        let mut chunk_count = 0usize;
        let mut acc_sum = 0.0;
        let mut conf_sum = 0.0;
        let mut last_conf = 0.0;
        while index < n && (chunk_count < target_size || paired[index].0 == last_conf) {
            let (conf, is_corr) = paired[index];
            chunk_count += 1;
            if is_corr {
                acc_sum += 1.0;
            }
            conf_sum += conf;
            last_conf = conf;
            index += 1;
        }
        let acc = acc_sum / chunk_count as f64;
        let mean_conf = conf_sum / chunk_count as f64;
        ece += (chunk_count as f64 / n as f64) * (acc - mean_conf).abs();
    }
    Ok(ece)
}

/// Compute selective-prediction risk-coverage curve walking whole tie groups.
///
/// Higher `scores` mean higher confidence / lower uncertainty. Walking whole tie
/// groups ensures saturated scores near `1.0` are never split by arbitrary row
/// order.
pub fn risk_coverage_curve(scores: &[f64], correct: &[bool]) -> Result<Vec<RiskCoveragePoint>> {
    if scores.is_empty() || scores.len() != correct.len() {
        return Err(GateError::invalid(
            "scores and correct must be non-empty and equal length",
        ));
    }
    if !scores.iter().all(|s| s.is_finite()) {
        return Err(GateError::invalid("scores must be finite"));
    }
    let n = scores.len();
    let mut paired: Vec<(f64, bool)> = scores
        .iter()
        .copied()
        .zip(correct.iter().copied())
        .collect();
    paired.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut curve = Vec::new();
    let mut accepted = 0usize;
    let mut correct_so_far = 0usize;
    let mut index = 0usize;
    while index < n {
        let threshold = paired[index].0;
        while index < n && paired[index].0 == threshold {
            accepted += 1;
            if paired[index].1 {
                correct_so_far += 1;
            }
            index += 1;
        }
        let accuracy = correct_so_far as f64 / accepted as f64;
        curve.push(RiskCoveragePoint {
            threshold,
            accepted_count: accepted,
            coverage: accepted as f64 / n as f64,
            accuracy,
            risk: clamp_unit(1.0 - accuracy),
        });
    }
    Ok(curve)
}

/// Compute Area Under the Risk-Coverage curve (AURC) via the trapezoidal rule.
pub fn area_under_risk_coverage(scores: &[f64], correct: &[bool]) -> Result<f64> {
    let curve = risk_coverage_curve(scores, correct)?;
    if curve.is_empty() {
        return Err(GateError::invalid("empty risk-coverage curve"));
    }
    let mut area = 0.0;
    let mut prev_cov = 0.0;
    let mut prev_risk = curve[0].risk;
    for point in &curve {
        let delta_cov = point.coverage - prev_cov;
        area += 0.5 * (prev_risk + point.risk) * delta_cov;
        prev_cov = point.coverage;
        prev_risk = point.risk;
    }
    Ok(area)
}

/// Maximum coverage achieved while keeping selective risk `<= max_risk`.
pub fn coverage_at_risk(scores: &[f64], correct: &[bool], max_risk: f64) -> Result<f64> {
    if !max_risk.is_finite() || !(0.0..=1.0).contains(&max_risk) {
        return Err(GateError::invalid("max_risk must lie in [0.0, 1.0]"));
    }
    let curve = risk_coverage_curve(scores, correct)?;
    Ok(curve
        .iter()
        .filter(|point| point.risk <= max_risk)
        .map(|point| point.coverage)
        .fold(0.0_f64, f64::max))
}

/// Evaluate routing the `budget_questions` lowest-scoring questions to the
/// secondary model, breaking exact score ties deterministically by index.
pub fn evaluate_escalation_budget(
    signal_name: &str,
    scores: &[f64],
    primary_correct: &[bool],
    secondary_correct: &[bool],
    budget_questions: usize,
) -> Result<EscalationPoint> {
    let n = scores.len();
    if n == 0 || primary_correct.len() != n || secondary_correct.len() != n {
        return Err(GateError::invalid(
            "scores, primary_correct, and secondary_correct must have equal non-zero length",
        ));
    }
    if !scores.iter().all(|s| s.is_finite()) {
        return Err(GateError::invalid("scores must be finite"));
    }
    if budget_questions > n {
        return Err(GateError::invalid(
            "budget_questions must be between 0 and len(scores)",
        ));
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]).then_with(|| a.cmp(&b)));
    let escalated: HashSet<usize> = order[..budget_questions].iter().copied().collect();
    let threshold = if budget_questions > 0 {
        Some(scores[order[budget_questions - 1]])
    } else {
        None
    };

    let mut rescues = 0usize;
    let mut reversals = 0usize;
    let mut both_correct = 0usize;
    let mut both_wrong = 0usize;
    let mut routed_correct = 0usize;

    for idx in 0..n {
        let p_ok = primary_correct[idx];
        let s_ok = secondary_correct[idx];
        if escalated.contains(&idx) {
            if !p_ok && s_ok {
                rescues += 1;
            } else if p_ok && !s_ok {
                reversals += 1;
            } else if p_ok && s_ok {
                both_correct += 1;
            } else {
                both_wrong += 1;
            }
            if s_ok {
                routed_correct += 1;
            }
        } else if p_ok {
            routed_correct += 1;
        }
    }

    Ok(EscalationPoint {
        signal: signal_name.to_owned(),
        budget_questions,
        escalation_rate: budget_questions as f64 / n as f64,
        threshold,
        rescues,
        reversals,
        both_correct,
        both_wrong,
        net_gain: rescues as i64 - reversals as i64,
        rescue_to_reversal_ratio: if reversals > 0 {
            Some(rescues as f64 / reversals as f64)
        } else {
            None
        },
        routed_correct,
        routed_accuracy: routed_correct as f64 / n as f64,
    })
}

// ---------------------------------------------------------------------------
// File Loaders (mirroring `unridden/api/calibration.py`)
// ---------------------------------------------------------------------------

fn read_strict_json_file(path: &Path, what: &str) -> Result<Value> {
    let text = fs::read_to_string(path).map_err(|err| {
        GateError::invalid(format!("cannot read {what} {}: {err}", path.display()))
    })?;
    parse_strict_json(&text)
        .map_err(|_| GateError::invalid(format!("{what} {} is not valid JSON", path.display())))
}

pub(crate) fn decode_calibration_table_value(value: Value) -> Result<TemperatureCalibrationTable> {
    let Some(obj) = value.as_object() else {
        return Err(GateError::invalid("expected JSON object"));
    };
    if let Some(buckets) = obj.get("buckets") {
        let Some(bucket_map) = buckets.as_object() else {
            return Err(GateError::invalid("buckets must be a JSON object"));
        };
        for (key, entry) in bucket_map {
            if !entry.is_object() {
                return Err(GateError::invalid(format!(
                    "bucket {key:?} must be a JSON object"
                )));
            }
        }
    }
    let table: TemperatureCalibrationTable =
        serde_json::from_value(value).map_err(|err| GateError::invalid(err.to_string()))?;
    table.validate()?;
    Ok(table)
}

pub(crate) fn decode_gate_config_value(value: Value) -> Result<EscalationGateConfig> {
    if !value.is_object() {
        return Err(GateError::invalid("expected JSON object"));
    }
    let config: EscalationGateConfig =
        serde_json::from_value(value).map_err(|err| GateError::invalid(err.to_string()))?;
    config.validate()?;
    Ok(config)
}

/// Load and validate a `TemperatureCalibrationTable` JSON file.
pub fn load_calibration_table(path: &Path) -> Result<TemperatureCalibrationTable> {
    let value = read_strict_json_file(path, "calibration table")?;
    decode_calibration_table_value(value).map_err(|err| {
        GateError::invalid(format!(
            "calibration table {} does not match the table schema: {err}",
            path.display()
        ))
    })
}

/// Load and validate an `EscalationGateConfig` JSON file, or defaults when `None`.
pub fn load_gate_config(path: Option<&Path>) -> Result<EscalationGateConfig> {
    let Some(path) = path else {
        return Ok(EscalationGateConfig::default());
    };
    let value = read_strict_json_file(path, "gate config")?;
    decode_gate_config_value(value).map_err(|err| {
        GateError::invalid(format!(
            "gate config {} does not match the gate schema: {err}",
            path.display()
        ))
    })
}

// ---------------------------------------------------------------------------
// Offline Fitting & Paired Evaluation Pipelines
// (mirroring `fit_calibration_table.py` and `evaluate_escalation_gate.py`)
// ---------------------------------------------------------------------------

/// Model, runtime, and prompt provenance reported in observation diagnostics.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Provenance {
    pub model_sha256: String,
    pub runtime_sha256: String,
    pub prompt_version: String,
}

fn load_jsonl_rows(path: &Path) -> Result<Vec<Value>> {
    let text = fs::read_to_string(path)?;
    let mut rows = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let parsed = parse_strict_json(line).map_err(|detail| {
            GateError::invalid(format!(
                "{}: invalid JSONL at line {}: {detail}",
                path.display(),
                idx + 1
            ))
        })?;
        rows.push(parsed);
    }
    Ok(rows)
}

pub(crate) fn parse_observation_question(
    question: &Value,
    context: &str,
) -> Result<(GateQuestion, Vec<String>)> {
    let parsed: GateQuestion = serde_json::from_value(question.clone()).map_err(|err| {
        GateError::invalid(format!("{context}: invalid question definition: {err}"))
    })?;
    parsed
        .validate()
        .map_err(|err| GateError::invalid(format!("{context}: {err}")))?;
    let keys = match &parsed {
        GateQuestion::Choice(q) => q.criteria.keys().map(str::to_owned).collect(),
        GateQuestion::Score(q) => (0..q.criteria.len()).map(|idx| idx.to_string()).collect(),
        GateQuestion::Noul(_) => vec!["true".to_owned(), "false".to_owned()],
    };
    Ok((parsed, keys))
}

pub(crate) fn observation_questions_match(a: &GateQuestion, b: &GateQuestion) -> bool {
    match (a, b) {
        (GateQuestion::Choice(qa), GateQuestion::Choice(qb)) => {
            qa.instructions == qb.instructions && qa.criteria == qb.criteria
        }
        (GateQuestion::Score(qa), GateQuestion::Score(qb)) => {
            qa.instructions == qb.instructions && qa.criteria == qb.criteria
        }
        (GateQuestion::Noul(qa), GateQuestion::Noul(qb)) => {
            let a_true = qa.criteria.as_ref().and_then(|c| c.true_desc.as_ref());
            let b_true = qb.criteria.as_ref().and_then(|c| c.true_desc.as_ref());
            let a_false = qa.criteria.as_ref().and_then(|c| c.false_desc.as_ref());
            let b_false = qb.criteria.as_ref().and_then(|c| c.false_desc.as_ref());
            qa.instructions == qb.instructions && a_true == b_true && a_false == b_false
        }
        _ => false,
    }
}

fn extract_provenance(diag: &Value, context: &str) -> Result<Provenance> {
    let model_sha256 = extract_str(diag, "model_sha256")?.to_owned();
    let runtime_sha256 = extract_str(diag, "runtime_sha256")?.to_owned();
    let prompt_version = extract_str(diag, "prompt_version")?.to_owned();
    if !is_sha256_hex(&model_sha256) {
        return Err(GateError::invalid(format!(
            "{context}: invalid model_sha256 {model_sha256:?}"
        )));
    }
    if !is_sha256_hex(&runtime_sha256) {
        return Err(GateError::invalid(format!(
            "{context}: invalid runtime_sha256 {runtime_sha256:?}"
        )));
    }
    if prompt_version.is_empty() {
        return Err(GateError::invalid(format!(
            "{context}: prompt_version must be nonempty"
        )));
    }
    Ok(Provenance {
        model_sha256,
        runtime_sha256,
        prompt_version,
    })
}

fn index_outcomes<'a>(
    row: &'a Value,
    side: &str,
    suite: &str,
    case: &str,
) -> Result<HashMap<&'a str, &'a Value>> {
    let outcomes_arr = row
        .get("outcomes")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            GateError::invalid(format!(
                "{side} case ({suite:?}, {case:?}) missing 'outcomes' array"
            ))
        })?;
    let mut outcomes: HashMap<&str, &Value> = HashMap::with_capacity(outcomes_arr.len());
    for item in outcomes_arr {
        let qid = extract_str(item, "qid")?;
        if qid.is_empty() {
            return Err(GateError::invalid(format!(
                "{side} case ({suite:?}, {case:?}) has empty outcome qid"
            )));
        }
        if outcomes.insert(qid, item).is_some() {
            return Err(GateError::invalid(format!(
                "{side} case ({suite:?}, {case:?}) has duplicate outcome for qid {qid:?}"
            )));
        }
    }
    Ok(outcomes)
}

fn load_unique_observation_rows(
    path: &Path,
    side: &str,
) -> Result<BTreeMap<(String, String), Value>> {
    let mut rows = BTreeMap::new();
    for row in load_jsonl_rows(path)? {
        let suite = extract_str(&row, "suite")?.to_owned();
        let case = extract_str(&row, "case")?.to_owned();
        if suite.is_empty() || case.is_empty() {
            return Err(GateError::invalid(format!(
                "{}: {side} observation row has empty suite or case",
                path.display()
            )));
        }
        if rows.insert((suite.clone(), case.clone()), row).is_some() {
            return Err(GateError::invalid(format!(
                "{}: {side} observations contain duplicate case ({suite:?}, {case:?})",
                path.display()
            )));
        }
    }
    Ok(rows)
}

fn gold_key_from_expected(kind: QuestionKind, expected: &Value) -> String {
    if kind == QuestionKind::Noul {
        let truthy = match expected {
            Value::Null => false,
            Value::Bool(b) => *b,
            Value::Number(n) => n.as_f64().is_some_and(|v| v != 0.0),
            Value::String(s) => !s.is_empty(),
            Value::Array(a) => !a.is_empty(),
            Value::Object(m) => !m.is_empty(),
        };
        return if truthy { "true" } else { "false" }.to_owned();
    }
    match expected {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => if *b { "True" } else { "False" }.to_owned(),
        Value::Null => "None".to_owned(),
        other => other.to_string(),
    }
}

fn extract_f64_vec(value: &Value, field: &str) -> Result<Vec<f64>> {
    let arr = value
        .as_array()
        .ok_or_else(|| GateError::invalid(format!("{field} must be a JSON array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let num = item
            .as_f64()
            .filter(|x| x.is_finite())
            .ok_or_else(|| GateError::invalid(format!("{field} must contain finite numbers")))?;
        out.push(num);
    }
    Ok(out)
}

fn extract_str<'a>(obj: &'a Value, field: &str) -> Result<&'a str> {
    obj.get(field)
        .and_then(Value::as_str)
        .ok_or_else(|| GateError::invalid(format!("missing string field {field:?}")))
}

fn extract_f64(obj: &Value, field: &str) -> Result<f64> {
    obj.get(field)
        .and_then(Value::as_f64)
        .filter(|x| x.is_finite())
        .ok_or_else(|| GateError::invalid(format!("missing finite number field {field:?}")))
}

fn extract_bool(obj: &Value, field: &str) -> Result<bool> {
    obj.get(field)
        .and_then(Value::as_bool)
        .ok_or_else(|| GateError::invalid(format!("missing boolean field {field:?}")))
}

/// Load labeled calibration samples and verify single uniform provenance across
/// every successful row in `observations.jsonl`.
pub fn load_calibration_samples(path: &Path) -> Result<(Vec<CalibrationSample>, Provenance)> {
    let mut samples = Vec::new();
    let mut provenance: Option<Provenance> = None;
    let mut seen_cases: HashSet<(String, String)> = HashSet::new();

    for row in load_jsonl_rows(path)? {
        let status = extract_str(&row, "status")?;
        if status != "ok" {
            continue;
        }
        let suite = extract_str(&row, "suite")?.to_owned();
        let case = extract_str(&row, "case")?.to_owned();
        if suite.is_empty() || case.is_empty() {
            return Err(GateError::invalid(format!(
                "{}: observation row has empty suite or case",
                path.display()
            )));
        }
        if !seen_cases.insert((suite.clone(), case.clone())) {
            return Err(GateError::invalid(format!(
                "{}: observations contain duplicate case ({suite:?}, {case:?})",
                path.display()
            )));
        }
        let outcomes = index_outcomes(&row, "observation", &suite, &case)?;
        let diagnostics = row
            .get("response")
            .and_then(|resp| resp.get("diagnostics"))
            .and_then(Value::as_object)
            .ok_or_else(|| {
                GateError::invalid(format!(
                    "{}: case {suite}/{case} has no diagnostics; rerun the suites with --diagnostics",
                    path.display()
                ))
            })?;
        let questions = row
            .get("request")
            .and_then(|req| req.get("questions"))
            .and_then(Value::as_object)
            .ok_or_else(|| GateError::invalid("observation row missing 'request.questions'"))?;
        if questions.is_empty() || questions.keys().any(String::is_empty) {
            return Err(GateError::invalid(format!(
                "{}: case ({suite:?}, {case:?}) has empty or invalid 'request.questions'",
                path.display()
            )));
        }
        if outcomes.len() != questions.len()
            || !questions
                .keys()
                .all(|qid| outcomes.contains_key(qid.as_str()))
        {
            return Err(GateError::invalid(format!(
                "{}: case ({suite:?}, {case:?}) outcomes do not match request.questions",
                path.display()
            )));
        }
        if diagnostics.len() != questions.len()
            || !questions.keys().all(|qid| diagnostics.contains_key(qid))
        {
            return Err(GateError::invalid(format!(
                "{}: case ({suite:?}, {case:?}) diagnostics do not match request.questions",
                path.display()
            )));
        }

        for (qid, question) in questions {
            let context = format!("{}: case ({suite:?}, {case:?}) qid {qid:?}", path.display());
            let (parsed, keys) = parse_observation_question(question, &context)?;
            let kind = parsed.kind();
            let outcome = outcomes[qid.as_str()];
            let expected = outcome
                .get("expected")
                .ok_or_else(|| GateError::invalid(format!("missing expected for qid {qid:?}")))?;
            let gold = gold_key_from_expected(kind, expected);
            let gold_index = keys.iter().position(|k| k == &gold).ok_or_else(|| {
                GateError::invalid(format!("gold key {gold:?} not in option keys {keys:?}"))
            })?;

            let diag = &diagnostics[qid];
            let seen = extract_provenance(diag, &context)?;
            if let Some(prev) = &provenance {
                if &seen != prev {
                    return Err(GateError::invalid(format!(
                        "{}: observations mix provenance {prev:?} and {seen:?}",
                        path.display()
                    )));
                }
            } else {
                provenance = Some(seen);
            }

            let logits = extract_f64_vec(
                diag.get("raw_label_logits").ok_or_else(|| {
                    GateError::invalid(format!("missing raw_label_logits for qid {qid:?}"))
                })?,
                "raw_label_logits",
            )?;
            if logits.len() != keys.len() {
                return Err(GateError::invalid(format!(
                    "{context}: raw_label_logits length {} does not match option count {}",
                    logits.len(),
                    keys.len()
                )));
            }
            let coverage = extract_f64(diag, "coverage")?;
            samples.push(CalibrationSample::new(
                suite.clone(),
                case.clone(),
                qid.clone(),
                kind,
                logits,
                gold_index,
                coverage,
            )?);
        }
    }

    let Some(provenance) = provenance else {
        return Err(GateError::invalid(format!(
            "{}: no successful observations to fit",
            path.display()
        )));
    };
    if samples.is_empty() {
        return Err(GateError::invalid(format!(
            "{}: no successful observations to fit",
            path.display()
        )));
    }
    Ok((samples, provenance))
}

/// Fit a provenance-bound `TemperatureCalibrationTable` from `observations.jsonl`.
pub fn fit_from_observations(
    path: &Path,
    min_bucket_samples: usize,
) -> Result<TemperatureCalibrationTable> {
    let (samples, provenance) = load_calibration_samples(path)?;
    let options = FitTableOptions {
        min_bucket_samples,
        model_sha256: Some(provenance.model_sha256),
        runtime_sha256: Some(provenance.runtime_sha256),
        prompt_version: Some(provenance.prompt_version),
        ..FitTableOptions::default()
    };
    fit_temperature_table(&samples, &options)
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BucketSummary {
    pub temperature: f64,
    pub samples: usize,
    pub clamped: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FitCalibrationSummary {
    pub out: String,
    pub status: CalibrationStatus,
    pub samples: usize,
    pub buckets: OrderedMap<BucketSummary>,
    pub warnings: Vec<String>,
}

/// Build the stdout JSON summary matching `scripts/unridden/fit_calibration_table.py`.
pub fn fit_calibration_summary(
    table: &TemperatureCalibrationTable,
    out: &Path,
) -> FitCalibrationSummary {
    let mut buckets = OrderedMap::with_capacity(table.buckets.len());
    let mut total_samples = 0usize;
    for (key, bucket) in table.buckets.iter() {
        total_samples += bucket.sample_count;
        buckets.insert(
            key.to_owned(),
            BucketSummary {
                temperature: bucket.temperature,
                samples: bucket.sample_count,
                clamped: bucket.clamped,
            },
        );
    }
    FitCalibrationSummary {
        out: out.display().to_string(),
        status: table.status,
        samples: total_samples,
        buckets,
        warnings: table.warnings.clone(),
    }
}

/// One aligned primary/secondary question observation from paired suite runs.
#[derive(Clone, Debug, PartialEq)]
pub struct PairedQuestion {
    pub suite: String,
    pub case: String,
    pub difficulty: String,
    pub question_id: String,
    pub question_type: QuestionKind,
    pub option_keys: Vec<String>,
    pub gold_key: String,
    pub gold_index: usize,
    pub primary_logits: Vec<f64>,
    pub primary_coverage: f64,
    pub primary_correct: bool,
    pub primary_within_tolerance: bool,
    pub secondary_logits: Vec<f64>,
    pub secondary_coverage: f64,
    pub secondary_correct: bool,
    pub secondary_within_tolerance: bool,
    pub model_sha256: String,
    pub runtime_sha256: String,
    pub prompt_version: String,
}

/// Load and align paired primary and secondary `observations.jsonl` files.
pub fn load_paired_questions(
    primary_path: &Path,
    secondary_path: &Path,
) -> Result<Vec<PairedQuestion>> {
    let primary_rows = load_unique_observation_rows(primary_path, "primary")?;
    let secondary_rows = load_unique_observation_rows(secondary_path, "secondary")?;
    if primary_rows.len() != secondary_rows.len()
        || !primary_rows
            .keys()
            .all(|key| secondary_rows.contains_key(key))
    {
        return Err(GateError::invalid(
            "primary and secondary runs do not cover the same cases",
        ));
    }

    let mut paired = Vec::new();
    let mut primary_provenance: Option<Provenance> = None;
    let mut secondary_provenance: Option<Provenance> = None;

    for (key, p_row) in &primary_rows {
        let s_row = &secondary_rows[key];
        if extract_str(p_row, "status")? != "ok" || extract_str(s_row, "status")? != "ok" {
            return Err(GateError::invalid(format!(
                "case ({:?}, {:?}) did not succeed in both runs",
                key.0, key.1
            )));
        }

        let p_req = p_row
            .get("request")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                GateError::invalid(format!(
                    "primary case ({:?}, {:?}) missing 'request' object",
                    key.0, key.1
                ))
            })?;
        let s_req = s_row
            .get("request")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                GateError::invalid(format!(
                    "secondary case ({:?}, {:?}) missing 'request' object",
                    key.0, key.1
                ))
            })?;

        let p_state = p_req.get("state").filter(|v| !v.is_null()).ok_or_else(|| {
            GateError::invalid(format!(
                "primary case ({:?}, {:?}) missing 'request.state'",
                key.0, key.1
            ))
        })?;
        let s_state = s_req.get("state").filter(|v| !v.is_null()).ok_or_else(|| {
            GateError::invalid(format!(
                "secondary case ({:?}, {:?}) missing 'request.state'",
                key.0, key.1
            ))
        })?;
        if p_state != s_state {
            return Err(GateError::invalid(format!(
                "case ({:?}, {:?}) request.state differs between primary and secondary",
                key.0, key.1
            )));
        }

        let p_questions = p_req
            .get("questions")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                GateError::invalid(format!(
                    "primary case ({:?}, {:?}) missing 'request.questions'",
                    key.0, key.1
                ))
            })?;
        let s_questions = s_req
            .get("questions")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                GateError::invalid(format!(
                    "secondary case ({:?}, {:?}) missing 'request.questions'",
                    key.0, key.1
                ))
            })?;
        if p_questions.is_empty() || p_questions.keys().any(String::is_empty) {
            return Err(GateError::invalid(format!(
                "primary case ({:?}, {:?}) has empty or invalid 'request.questions'",
                key.0, key.1
            )));
        }
        if s_questions.is_empty() || s_questions.keys().any(String::is_empty) {
            return Err(GateError::invalid(format!(
                "secondary case ({:?}, {:?}) has empty or invalid 'request.questions'",
                key.0, key.1
            )));
        }
        if p_questions.len() != s_questions.len()
            || !p_questions.keys().all(|qid| s_questions.contains_key(qid))
        {
            return Err(GateError::invalid(format!(
                "case ({:?}, {:?}) request.questions keys differ between primary and secondary",
                key.0, key.1
            )));
        }

        let p_outcomes = index_outcomes(p_row, "primary", &key.0, &key.1)?;
        let s_outcomes = index_outcomes(s_row, "secondary", &key.0, &key.1)?;
        if p_outcomes.len() != p_questions.len()
            || !p_questions
                .keys()
                .all(|qid| p_outcomes.contains_key(qid.as_str()))
        {
            return Err(GateError::invalid(format!(
                "primary case ({:?}, {:?}) outcomes do not match request.questions",
                key.0, key.1
            )));
        }
        if s_outcomes.len() != s_questions.len()
            || !s_questions
                .keys()
                .all(|qid| s_outcomes.contains_key(qid.as_str()))
        {
            return Err(GateError::invalid(format!(
                "secondary case ({:?}, {:?}) outcomes do not match request.questions",
                key.0, key.1
            )));
        }

        let p_diags = p_row
            .get("response")
            .and_then(|r| r.get("diagnostics"))
            .and_then(Value::as_object)
            .ok_or_else(|| GateError::invalid("primary row missing 'response.diagnostics'"))?;
        let s_diags = s_row
            .get("response")
            .and_then(|r| r.get("diagnostics"))
            .and_then(Value::as_object)
            .ok_or_else(|| GateError::invalid("secondary row missing 'response.diagnostics'"))?;
        if p_diags.len() != p_questions.len()
            || !p_questions.keys().all(|qid| p_diags.contains_key(qid))
        {
            return Err(GateError::invalid(format!(
                "primary case ({:?}, {:?}) diagnostics do not match request.questions",
                key.0, key.1
            )));
        }
        if s_diags.len() != s_questions.len()
            || !s_questions.keys().all(|qid| s_diags.contains_key(qid))
        {
            return Err(GateError::invalid(format!(
                "secondary case ({:?}, {:?}) diagnostics do not match request.questions",
                key.0, key.1
            )));
        }

        let difficulty = extract_str(p_row, "difficulty")?.to_owned();
        let mut qids: Vec<&str> = p_questions.keys().map(String::as_str).collect();
        qids.sort_unstable();

        for qid in qids {
            let p_question = &p_questions[qid];
            let s_question = &s_questions[qid];
            let p_ctx = format!(
                "{}: primary case ({:?}, {:?}) qid {qid:?}",
                primary_path.display(),
                key.0,
                key.1
            );
            let s_ctx = format!(
                "{}: secondary case ({:?}, {:?}) qid {qid:?}",
                secondary_path.display(),
                key.0,
                key.1
            );
            let (p_parsed, keys) = parse_observation_question(p_question, &p_ctx)?;
            let (s_parsed, s_keys) = parse_observation_question(s_question, &s_ctx)?;
            if !observation_questions_match(&p_parsed, &s_parsed) || keys != s_keys {
                return Err(GateError::invalid(format!(
                    "case ({:?}, {:?}) question {qid:?} differs between primary and secondary",
                    key.0, key.1
                )));
            }
            let kind = p_parsed.kind();

            let p_out = p_outcomes[qid];
            let s_out = s_outcomes[qid];
            let p_expected = p_out.get("expected").ok_or_else(|| {
                GateError::invalid(format!("primary missing expected for qid {qid:?}"))
            })?;
            let s_expected = s_out.get("expected").ok_or_else(|| {
                GateError::invalid(format!("secondary missing expected for qid {qid:?}"))
            })?;
            let g_key = gold_key_from_expected(kind, p_expected);
            let s_g_key = gold_key_from_expected(kind, s_expected);
            if p_expected != s_expected || g_key != s_g_key {
                return Err(GateError::invalid(format!(
                    "case ({:?}, {:?}) question {qid:?} gold expected differs between primary and secondary",
                    key.0, key.1
                )));
            }
            let g_idx = keys.iter().position(|k| k == &g_key).ok_or_else(|| {
                GateError::invalid(format!("gold key {g_key:?} not in option keys {keys:?}"))
            })?;

            let p_diag = &p_diags[qid];
            let s_diag = &s_diags[qid];
            let p_prov = extract_provenance(p_diag, &p_ctx)?;
            if let Some(prev) = &primary_provenance {
                if &p_prov != prev {
                    return Err(GateError::invalid(format!(
                        "{}: primary observations mix provenance {prev:?} and {p_prov:?}",
                        primary_path.display()
                    )));
                }
            } else {
                primary_provenance = Some(p_prov.clone());
            }

            let s_prov = extract_provenance(s_diag, &s_ctx)?;
            if let Some(prev) = &secondary_provenance {
                if &s_prov != prev {
                    return Err(GateError::invalid(format!(
                        "{}: secondary observations mix provenance {prev:?} and {s_prov:?}",
                        secondary_path.display()
                    )));
                }
            } else {
                secondary_provenance = Some(s_prov);
            }

            let p_correct = extract_bool(p_out, "correct")?;
            let s_correct = extract_bool(s_out, "correct")?;
            let p_within = p_out
                .get("within_tolerance")
                .and_then(Value::as_bool)
                .unwrap_or(p_correct);
            let s_within = s_out
                .get("within_tolerance")
                .and_then(Value::as_bool)
                .unwrap_or(s_correct);

            let primary_logits = extract_f64_vec(
                p_diag.get("raw_label_logits").ok_or_else(|| {
                    GateError::invalid(format!("primary missing raw_label_logits for {qid:?}"))
                })?,
                "primary.raw_label_logits",
            )?;
            let secondary_logits = extract_f64_vec(
                s_diag.get("raw_label_logits").ok_or_else(|| {
                    GateError::invalid(format!("secondary missing raw_label_logits for {qid:?}"))
                })?,
                "secondary.raw_label_logits",
            )?;
            if primary_logits.len() != keys.len() || secondary_logits.len() != keys.len() {
                return Err(GateError::invalid(format!(
                    "raw_label_logits length does not match option count for {qid:?}"
                )));
            }

            let primary_coverage = extract_f64(p_diag, "coverage")?;
            let secondary_coverage = extract_f64(s_diag, "coverage")?;
            if !(0.0..=1.0).contains(&primary_coverage)
                || !(0.0..=1.0).contains(&secondary_coverage)
            {
                return Err(GateError::invalid(format!(
                    "case ({:?}, {:?}) qid {qid:?}: coverage must be finite in [0.0, 1.0]",
                    key.0, key.1
                )));
            }

            paired.push(PairedQuestion {
                suite: key.0.clone(),
                case: key.1.clone(),
                difficulty: difficulty.clone(),
                question_id: qid.to_owned(),
                question_type: kind,
                option_keys: keys,
                gold_key: g_key,
                gold_index: g_idx,
                primary_logits,
                primary_coverage,
                primary_correct: p_correct,
                primary_within_tolerance: p_within,
                secondary_logits,
                secondary_coverage,
                secondary_correct: s_correct,
                secondary_within_tolerance: s_within,
                model_sha256: p_prov.model_sha256,
                runtime_sha256: p_prov.runtime_sha256,
                prompt_version: p_prov.prompt_version,
            });
        }
    }
    Ok(paired)
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BaselineSummary {
    pub primary_correct: usize,
    pub primary_accuracy: f64,
    pub secondary_correct: usize,
    pub secondary_accuracy: f64,
    pub full_escalation_rescues: usize,
    pub full_escalation_reversals: usize,
    pub full_escalation_net_gain: i64,
    pub raw_confidence_ge_0_8_among_primary_errors: usize,
    pub primary_errors: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CalibrationMetricSummary {
    pub ece_10bin: f64,
    pub equal_mass_ece_10bin: f64,
    pub brier_toplabel: f64,
    pub multiclass_brier: f64,
    pub gold_nll: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HeldOutCalibrationSummary {
    pub folds: usize,
    pub raw: CalibrationMetricSummary,
    pub calibrated: CalibrationMetricSummary,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SelectivePredictionMetrics {
    pub aurc: f64,
    pub coverage_at_5pct_risk: f64,
    pub coverage_at_10pct_risk: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MatchedBudgetSummary {
    pub budget_questions: usize,
    pub by_signal: OrderedMap<EscalationPoint>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EscalationEvaluationReport {
    pub primary_path: String,
    pub secondary_path: String,
    pub questions: usize,
    pub suites: usize,
    pub baseline: BaselineSummary,
    pub calibration_held_out_leave_one_suite_out: HeldOutCalibrationSummary,
    pub full_temperature_table: TemperatureCalibrationTable,
    pub selective_prediction: OrderedMap<SelectivePredictionMetrics>,
    pub matched_budget_at_raw_lt_0_8: MatchedBudgetSummary,
    pub escalation_curves: OrderedMap<Vec<EscalationPoint>>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EscalationEvaluationSummary {
    pub questions: usize,
    pub baseline: BaselineSummary,
    pub calibration_held_out_leave_one_suite_out: HeldOutCalibrationSummary,
    pub selective_prediction: OrderedMap<SelectivePredictionMetrics>,
    pub matched_budget_at_raw_lt_0_8: MatchedBudgetSummary,
}

impl EscalationEvaluationReport {
    pub fn summary(&self) -> EscalationEvaluationSummary {
        EscalationEvaluationSummary {
            questions: self.questions,
            baseline: self.baseline.clone(),
            calibration_held_out_leave_one_suite_out: self
                .calibration_held_out_leave_one_suite_out
                .clone(),
            selective_prediction: self.selective_prediction.clone(),
            matched_budget_at_raw_lt_0_8: self.matched_budget_at_raw_lt_0_8.clone(),
        }
    }
}

/// Run leave-one-suite-out cross-fitted calibration, selective-prediction, and
/// paired-escalation analysis on primary/secondary `observations.jsonl` files.
pub fn evaluate_paired_runs(
    primary_path: &Path,
    secondary_path: &Path,
    budgets: &[usize],
    min_bucket_samples: usize,
) -> Result<(EscalationEvaluationReport, TemperatureCalibrationTable)> {
    let paired = load_paired_questions(primary_path, secondary_path)?;
    if paired.is_empty() {
        return Err(GateError::invalid("no paired questions found"));
    }

    let mut samples = Vec::with_capacity(paired.len());
    for item in &paired {
        samples.push(CalibrationSample::new(
            item.suite.clone(),
            item.case.clone(),
            item.question_id.clone(),
            item.question_type,
            item.primary_logits.clone(),
            item.gold_index,
            item.primary_coverage,
        )?);
    }

    let full_opts = FitTableOptions {
        min_bucket_samples,
        model_sha256: Some(paired[0].model_sha256.clone()),
        runtime_sha256: Some(paired[0].runtime_sha256.clone()),
        prompt_version: Some(paired[0].prompt_version.clone()),
        ..FitTableOptions::default()
    };
    let full_table = fit_temperature_table(&samples, &full_opts)?;
    let (cross_uncertainties, fold_tables) =
        cross_fit_calibrated_uncertainties(&samples, &full_opts)?;

    let primary_correct: Vec<bool> = paired.iter().map(|i| i.primary_correct).collect();
    let secondary_correct: Vec<bool> = paired.iter().map(|i| i.secondary_correct).collect();
    let gold_keys: Vec<&str> = paired.iter().map(|i| i.gold_key.as_str()).collect();

    let mut raw_dists = Vec::with_capacity(paired.len());
    let mut cal_dists = Vec::with_capacity(paired.len());
    for (item, unc) in paired.iter().zip(cross_uncertainties.iter()) {
        let raw_probs = if unc.temperature == 1.0 {
            unc.calibrated_probabilities.clone()
        } else {
            stable_softmax(&item.primary_logits)?
        };
        let raw_map: OrderedMap<f64> = item.option_keys.iter().cloned().zip(raw_probs).collect();
        let cal_map: OrderedMap<f64> = item
            .option_keys
            .iter()
            .cloned()
            .zip(unc.calibrated_probabilities.iter().copied())
            .collect();
        raw_dists.push(raw_map);
        cal_dists.push(cal_map);
    }

    let raw_conf: Vec<f64> = cross_uncertainties
        .iter()
        .map(|u| u.raw_confidence)
        .collect();
    let cal_conf: Vec<f64> = cross_uncertainties
        .iter()
        .map(|u| u.calibrated_confidence)
        .collect();

    // Composite calibrated gate score: combines calibrated entropy concentration
    // and calibrated probability margin, and downweights ordinal `score`
    // escalations when top-1 and top-2 are adjacent levels.
    let mut composite_scores = Vec::with_capacity(paired.len());
    for (item, unc) in paired.iter().zip(cross_uncertainties.iter()) {
        let mut base =
            0.5 * (unc.calibrated_probability_margin + unc.calibrated_entropy_concentration);
        if item.question_type == QuestionKind::Score && item.primary_logits.len() >= 2 {
            let mut ordered_indices: Vec<usize> = (0..item.primary_logits.len()).collect();
            ordered_indices
                .sort_by(|&a, &b| item.primary_logits[b].total_cmp(&item.primary_logits[a]));
            if ordered_indices[0].abs_diff(ordered_indices[1]) == 1 {
                base = (base + 0.25).min(1.0);
            }
        }
        composite_scores.push(base);
    }

    let signals: Vec<(&str, Vec<f64>)> = vec![
        ("raw_confidence", raw_conf.clone()),
        (
            "raw_probability_margin",
            cross_uncertainties
                .iter()
                .map(|u| u.raw_probability_margin)
                .collect(),
        ),
        (
            "raw_logit_margin",
            cross_uncertainties
                .iter()
                .map(|u| u.raw_logit_margin)
                .collect(),
        ),
        (
            "raw_entropy_concentration",
            cross_uncertainties
                .iter()
                .map(|u| u.raw_entropy_concentration)
                .collect(),
        ),
        ("calibrated_confidence", cal_conf.clone()),
        (
            "calibrated_probability_margin",
            cross_uncertainties
                .iter()
                .map(|u| u.calibrated_probability_margin)
                .collect(),
        ),
        (
            "scaled_logit_margin",
            cross_uncertainties
                .iter()
                .map(|u| u.scaled_logit_margin)
                .collect(),
        ),
        (
            "calibrated_entropy_concentration",
            cross_uncertainties
                .iter()
                .map(|u| u.calibrated_entropy_concentration)
                .collect(),
        ),
        ("composite_calibrated_gate", composite_scores),
    ];

    let mut selective_metrics = OrderedMap::with_capacity(signals.len());
    for (name, values) in &signals {
        selective_metrics.insert(
            (*name).to_owned(),
            SelectivePredictionMetrics {
                aurc: area_under_risk_coverage(values, &primary_correct)?,
                coverage_at_5pct_risk: coverage_at_risk(values, &primary_correct, 0.05)?,
                coverage_at_10pct_risk: coverage_at_risk(values, &primary_correct, 0.10)?,
            },
        );
    }

    let raw_lt_08_budget = raw_conf.iter().filter(|&&c| c < 0.8).count();
    let mut active_budgets: BTreeSet<usize> = budgets
        .iter()
        .copied()
        .filter(|&b| b <= paired.len())
        .collect();
    active_budgets.insert(raw_lt_08_budget);

    let mut escalation_by_signal = OrderedMap::with_capacity(signals.len());
    let mut matched_by_signal = OrderedMap::with_capacity(signals.len());
    for (name, values) in &signals {
        let mut points = Vec::with_capacity(active_budgets.len());
        let mut matched_point = None;
        for &budget in &active_budgets {
            let point = evaluate_escalation_budget(
                name,
                values,
                &primary_correct,
                &secondary_correct,
                budget,
            )?;
            if budget == raw_lt_08_budget {
                matched_point = Some(point.clone());
            }
            points.push(point);
        }
        escalation_by_signal.insert((*name).to_owned(), points);
        if let Some(point) = matched_point {
            matched_by_signal.insert((*name).to_owned(), point);
        }
    }

    let p_correct_count = primary_correct.iter().filter(|&&ok| ok).count();
    let s_correct_count = secondary_correct.iter().filter(|&&ok| ok).count();
    let total_rescues = primary_correct
        .iter()
        .zip(secondary_correct.iter())
        .filter(|&(&p, &s)| !p && s)
        .count();
    let total_reversals = primary_correct
        .iter()
        .zip(secondary_correct.iter())
        .filter(|&(&p, &s)| p && !s)
        .count();
    let raw_ge_08_errors = primary_correct
        .iter()
        .zip(raw_conf.iter())
        .filter(|&(&ok, &conf)| !ok && conf >= 0.8)
        .count();
    let primary_errors = primary_correct.iter().filter(|&&ok| !ok).count();
    let suite_count = paired
        .iter()
        .map(|i| i.suite.as_str())
        .collect::<HashSet<_>>()
        .len();

    let report = EscalationEvaluationReport {
        primary_path: primary_path.display().to_string(),
        secondary_path: secondary_path.display().to_string(),
        questions: paired.len(),
        suites: suite_count,
        baseline: BaselineSummary {
            primary_correct: p_correct_count,
            primary_accuracy: p_correct_count as f64 / paired.len() as f64,
            secondary_correct: s_correct_count,
            secondary_accuracy: s_correct_count as f64 / paired.len() as f64,
            full_escalation_rescues: total_rescues,
            full_escalation_reversals: total_reversals,
            full_escalation_net_gain: total_rescues as i64 - total_reversals as i64,
            raw_confidence_ge_0_8_among_primary_errors: raw_ge_08_errors,
            primary_errors,
        },
        calibration_held_out_leave_one_suite_out: HeldOutCalibrationSummary {
            folds: fold_tables.len(),
            raw: CalibrationMetricSummary {
                ece_10bin: expected_calibration_error(&raw_conf, &primary_correct, 10, false)?,
                equal_mass_ece_10bin: expected_calibration_error(
                    &raw_conf,
                    &primary_correct,
                    10,
                    true,
                )?,
                brier_toplabel: brier_toplabel(&raw_conf, &primary_correct)?,
                multiclass_brier: multiclass_brier(&raw_dists, &gold_keys)?,
                gold_nll: gold_nll(&raw_dists, &gold_keys)?,
            },
            calibrated: CalibrationMetricSummary {
                ece_10bin: expected_calibration_error(&cal_conf, &primary_correct, 10, false)?,
                equal_mass_ece_10bin: expected_calibration_error(
                    &cal_conf,
                    &primary_correct,
                    10,
                    true,
                )?,
                brier_toplabel: brier_toplabel(&cal_conf, &primary_correct)?,
                multiclass_brier: multiclass_brier(&cal_dists, &gold_keys)?,
                gold_nll: gold_nll(&cal_dists, &gold_keys)?,
            },
        },
        full_temperature_table: full_table.clone(),
        selective_prediction: selective_metrics,
        matched_budget_at_raw_lt_0_8: MatchedBudgetSummary {
            budget_questions: raw_lt_08_budget,
            by_signal: matched_by_signal,
        },
        escalation_curves: escalation_by_signal,
    };
    Ok((report, full_table))
}
