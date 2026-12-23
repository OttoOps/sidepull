//! Competitor benchmark adapters: Kev (`/v1/systemone`), Laya recorded-response
//! import, and SO1 (`separate` and `packed`) recorded-response import.
//!
//! Faithful pure-Rust port of:
//! - `scripts/unridden/bench_competitor_kev.py` (request conversion, response
//!   mapping, scoring, calibration/Brier stats, offline replay / `--dry-run`,
//!   and `#[cfg(feature = "server")]` HTTP `/v1/systemone` driver)
//! - Sidepull-owned response-import, mapping, scoring, budget aggregation, and
//!   calibration/Brier portions of `scripts/unridden/bench_competitor_laya.py`
//!   (the external Python `laya` library runtime remains a Python-only boundary)
//! - Sidepull-owned question rendering, response-import (`separate` and
//!   `packed`, including narrower-than-case label sets), per-question coverage
//!   recovery, mapping, scoring, and calibration/Brier portions of
//!   `scripts/unridden/bench_competitor_so1.py` (the external Python
//!   `so1`/`transformers` runtime and `so1_probe.cpp` probe remain external
//!   boundaries)
//!
//! Key invariants preserved on the wire:
//! - Kev two-decimal rounded probabilities are renormalized to match Kev's own
//!   `RemotePredictor`; Kev's native confidence (`kev_confidence`) is kept
//!   distinct from Sidepull's recomputed max-probability confidence; derived
//!   `ln(p)` values are explicitly marked `natural_log_of_reported_probabilities_v1`
//!   and never substituted for full-precision model logits.
//! - Laya four-decimal rounded distributions are kept as reported (never
//!   renormalized); Laya's reported distributions (`reported_probabilities`)
//!   and native normalized-entropy confidences (`laya_confidence`) remain
//!   strictly distinct from Sidepull's local reader probabilities and
//!   max-probability confidences; derived `ln(p)` values are explicitly marked
//!   as derived and never substituted for full-precision model logits.
//! - SO1 `raw_label_logits` are native model logits from the readout position;
//!   narrower-than-case label sets recover exact per-question vocabulary
//!   coverage from the untruncated letter-set logits without overflow on large
//!   logit offsets; `packed` mode charges each sequence's input tokens once.

use crate::{
    compare::{CompareError, auroc},
    compiler::render,
    gate::{GateError, observation_questions_match, parse_observation_question},
    mapping::{best, neumaier_sum},
    research::{
        Gold, ResearchError, Suite, SuiteCase, SuiteOutcome, SuiteRankOutcome, build_suite_summary,
        load_suites, score_answer, score_ranking, write_json_pretty,
    },
    semif::parse_strict_json,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::{
    collections::{HashMap, HashSet},
    fmt,
    fs::{self, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

#[cfg(feature = "server")]
use crate::validate::{HttpClient, ValidateError};
#[cfg(feature = "server")]
use std::time::Instant;

// ---------------------------------------------------------------------------
// Shared constants & wire semantics
// ---------------------------------------------------------------------------

/// Floor applied before taking `ln(p)` when deriving compatibility log-probs
/// from competitors that do not expose model logits.
pub const DERIVED_LOG_PROB_FLOOR: f64 = 1e-12;

/// Fixed coverages evaluated in `coverage_table` for Laya and SO1 calibration blocks.
pub const CALIBRATION_COVERAGES: [f64; 7] = [0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0];

/// Default bin count for competitor 15-bin `(low, high]` Expected Calibration Error.
pub const COMPETITOR_ECE_BINS: usize = 15;

/// Wire semantics string for derived natural-log probabilities (Kev and Laya).
pub const DERIVED_LOGIT_SEMANTICS: &str = "natural_log_of_reported_probabilities_v1";

/// Kev probability semantics string.
pub const KEV_PROBABILITY_SEMANTICS: &str = "kev_two_decimal_probabilities_renormalised_v1";

/// Kev derived-logit warning note.
pub const KEV_LOGIT_NOTE: &str = "Kev returns no logits. These are ln(p) of its two-decimal, renormalised probabilities, written only so compare_observations.py can run. They are not unridden raw label logits and must not be compared as such.";

/// Kev confidence distinction note.
pub const KEV_CONFIDENCE_NOTE: &str = "answers[].confidence is unridden's max label probability, recomputed from Kev's distribution so the scorer is like for like. Kev's own confidence ((p_max - 1/K)/(1 - 1/K) for choice, modal distance for score) is in diagnostics[].kev_confidence.";

/// Kev latency measurement boundary note.
pub const KEV_LATENCY_NOTE: &str = "summary.json request_latency_ms is wall clock around the HTTP POST from this process to kev.serve on localhost, so it includes JSON, HTTP and FastAPI overhead. The unridden reference run measures in-process calls to an owned child process. observations rows also carry Kev's own kev_reported_latency_ms (model time only).";

/// Kev choice native confidence formula identifier.
pub const KEV_CHOICE_CONFIDENCE_FORMULA: &str = "rescaled_max_probability_(p_max-1/K)/(1-1/K)_v1";

/// Kev score native confidence formula identifier.
pub const KEV_SCORE_CONFIDENCE_FORMULA: &str = "modal_distance_v1";

/// Laya probability semantics string.
pub const LAYA_PROBABILITY_SEMANTICS: &str =
    "laya_temperature_scaled_marker_logit_softmax_rounded_4dp_v1";

/// Laya derived-logit warning note.
pub const LAYA_LOGIT_NOTE: &str = "Laya returns no logits. These are ln(p) of its reported, temperature scaled probabilities, written only so compare_observations.py can run. They are not unridden raw label logits and must not be compared as such.";

/// Laya confidence distinction note.
pub const LAYA_CONFIDENCE_NOTE: &str = "answers[].confidence is unridden's max label probability, recomputed from Laya's distribution so the scorer is like for like. Laya's own confidence (normalised entropy 1 - H(p)/log(k), laya/common.py:210-216) is in diagnostics[].laya_confidence.";

/// Laya native confidence formula identifier.
pub const LAYA_CONFIDENCE_FORMULA: &str = "normalised_entropy_1_minus_H_over_log_k_v1";

/// Laya latency measurement boundary note.
pub const LAYA_LATENCY_NOTE: &str = "summary.json request_latency_ms is wall clock around one in-process laya.Router.predict call per case, which answers every question of the case in one forward pass. The unridden reference run measures in-process calls to an owned llama.cpp child, which answers a case one question at a time. The two run on different hardware: see run.json laya.device.";

/// Laya option token cap from `laya/common.py:68`.
pub const LAYA_OPTION_TOKEN_CAP: usize = 48;

/// Option letters `A..Z` used by SO1 token mappings.
pub const SO1_LETTERS: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";

/// SO1 probability semantics string.
pub const SO1_PROBABILITY_SEMANTICS: &str = "softmax_over_so1_option_letter_logits_v1";

/// SO1 native logit semantics string.
pub const SO1_LOGIT_SEMANTICS: &str = "llama_cpp_logits_at_so1_readout_position_v1";

/// SO1 logit provenance note.
pub const SO1_LOGIT_NOTE: &str = "Real logits from llama_get_logits_ith at so1's readout position, on the same GGUF and llama.cpp v0.4.1 runtime as the unridden reference. They are the same quantity as unridden's raw_label_logits, read after a different prompt at a different position.";

/// SO1 confidence note.
pub const SO1_CONFIDENCE_NOTE: &str = "answers[].confidence is unridden's max label probability, computed from so1's own softmax over the option-letter logits. so1's Decision.confidence is the same quantity (schema.py Decision.confidence), so nothing is recomputed here.";

/// SO1 prompt framing note.
pub const SO1_PROMPT_NOTE: &str = "so1's prompt frame around unridden's own state, heading, instruction and rubric text. See the module docstring for every difference.";

/// SO1 latency note.
pub const SO1_LATENCY_NOTE: &str = "summary.json request_latency_ms is wall clock around one so1 Decider.decide call per case, which is one helper call: one sequence per question in separate mode, one sequence for the whole case in packed mode. The unridden reference measures in-process calls to its own owned llama.cpp child, answering a case one question at a time, on this same GPU, GGUF and runtime.";

/// Shared Brier block note across competitor adapters.
pub const BRIER_NOTE: &str = "noul_brier matches summary.json overall.noul.brier. The multiclass figures are sum over labels of (p - y)^2, one per question.";

/// Shared reference calibration note across Laya and SO1.
pub const REFERENCE_CALIBRATION_NOTE: &str = "Computed from the unridden reference run's own observation rows, with the same confidence definition (max label probability) on both sides.";

/// Provenance classification of `diagnostics[qid].raw_label_logits`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogitProvenance {
    /// Derived `ln(max(p, 1e-12))` from reported probabilities (Kev, Laya).
    /// Never comparable to or substitutable for full-precision model logits.
    DerivedFromReportedProbabilities,
    /// Native model readout logits from `llama_get_logits_ith` (SO1).
    NativeModelLogits,
    /// Unrecognized or missing semantics string.
    Unknown,
}

/// Inspect a per-question diagnostic JSON object and classify whether its
/// `raw_label_logits` are derived from reported probabilities or native logits.
pub fn logit_provenance(diagnostic: &Value) -> LogitProvenance {
    match diagnostic.get("logit_semantics").and_then(Value::as_str) {
        Some(DERIVED_LOGIT_SEMANTICS) => LogitProvenance::DerivedFromReportedProbabilities,
        Some(SO1_LOGIT_SEMANTICS) => LogitProvenance::NativeModelLogits,
        _ => LogitProvenance::Unknown,
    }
}

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

/// Error returned by competitor benchmark adapters and offline importers.
#[derive(Debug)]
pub enum CompetitorError {
    /// Invalid CLI arguments, missing files, invalid JSON/JSONL, or schema violation (exit 2).
    Config(String),
    /// A competitor endpoint or recorded response refused/failed validation (exit 2 if fatal).
    RequestFailed(String),
    /// Underlying filesystem I/O error (exit 2).
    Io(io::Error),
}

impl CompetitorError {
    pub fn config(message: impl Into<String>) -> Self {
        Self::Config(message.into())
    }

    pub fn request_failed(message: impl Into<String>) -> Self {
        Self::RequestFailed(message.into())
    }

    pub fn exit_code(&self) -> u8 {
        2
    }

    pub fn message(&self) -> Option<&str> {
        match self {
            Self::Config(msg) | Self::RequestFailed(msg) => {
                (!msg.is_empty()).then_some(msg.as_str())
            }
            Self::Io(_) => None,
        }
    }
}

impl fmt::Display for CompetitorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(msg) | Self::RequestFailed(msg) => f.write_str(msg),
            Self::Io(err) => fmt::Display::fmt(err, f),
        }
    }
}

impl std::error::Error for CompetitorError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for CompetitorError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<ResearchError> for CompetitorError {
    fn from(err: ResearchError) -> Self {
        match err {
            ResearchError::Config(msg) | ResearchError::Failed(msg) => Self::Config(msg),
            ResearchError::Io(io_err) => Self::Io(io_err),
        }
    }
}

impl From<GateError> for CompetitorError {
    fn from(err: GateError) -> Self {
        Self::Config(err.to_string())
    }
}

impl From<CompareError> for CompetitorError {
    fn from(err: CompareError) -> Self {
        Self::Config(err.to_string())
    }
}

impl From<crate::Error> for CompetitorError {
    fn from(err: crate::Error) -> Self {
        Self::Config(err.to_string())
    }
}

#[cfg(feature = "server")]
impl From<ValidateError> for CompetitorError {
    fn from(err: ValidateError) -> Self {
        match err {
            ValidateError::Config(msg) => Self::Config(msg),
            ValidateError::CheckFailed(msg) => Self::RequestFailed(msg),
        }
    }
}

pub type Result<T> = std::result::Result<T, CompetitorError>;

// ---------------------------------------------------------------------------
// Shared numeric, calibration, Brier, and JSONL helpers
// ---------------------------------------------------------------------------

fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

fn fmean_opt(values: &[f64]) -> Option<f64> {
    (!values.is_empty()).then(|| neumaier_sum(values.iter().copied()) / values.len() as f64)
}

fn create_dir_exclusive(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(path).map_err(|err| {
        if err.kind() == io::ErrorKind::AlreadyExists {
            CompetitorError::config(format!(
                "output directory already exists: {}",
                path.display()
            ))
        } else {
            CompetitorError::Io(err)
        }
    })
}

fn append_jsonl(path: &Path, value: &Value) -> Result<()> {
    let mut stream = OpenOptions::new().create(true).append(true).open(path)?;
    let line = serde_json::to_string(value)
        .map_err(|err| CompetitorError::config(format!("JSON serialization error: {err}")))?;
    writeln!(stream, "{line}")?;
    Ok(())
}

fn read_strict_json_file(path: &Path) -> Result<Value> {
    let text = fs::read_to_string(path)?;
    parse_strict_json(&text)
        .map_err(|err| CompetitorError::config(format!("{}: {err}", path.display())))
}

fn read_strict_jsonl(path: &Path) -> Result<Vec<Value>> {
    let text = fs::read_to_string(path)?;
    let mut rows = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let parsed = parse_strict_json(line).map_err(|err| {
            CompetitorError::config(format!("{}:{}: {err}", path.display(), idx + 1))
        })?;
        rows.push(parsed);
    }
    Ok(rows)
}

fn suite_manifest_entries(suites: &[Suite]) -> Vec<Value> {
    suites
        .iter()
        .map(|suite| {
            json!({
                "suite": suite.slug,
                "path": suite.path.display().to_string(),
                "sha256": suite.sha256,
                "cases": suite.cases.len(),
            })
        })
        .collect()
}

fn format_accuracy_4dp(accuracy: Option<f64>) -> String {
    match accuracy {
        Some(acc) => format!("{:.4}", (acc * 10_000.0).round_ties_even() / 10_000.0),
        None => "None".to_owned(),
    }
}

/// Renormalize a nonnegative finite probability vector to sum to 1.0 using
/// compensated summation (`math.fsum` parity).
pub fn renormalise(values: &[f64]) -> Result<Vec<f64>> {
    if values.is_empty() || !values.iter().all(|v| v.is_finite() && *v >= 0.0) {
        return Err(CompetitorError::request_failed(format!(
            "probability vector does not normalise: {values:?}"
        )));
    }
    let total = neumaier_sum(values.iter().copied());
    if !total.is_finite() || total <= 0.0 {
        return Err(CompetitorError::request_failed(format!(
            "probability vector does not normalise: {values:?}"
        )));
    }
    Ok(values.iter().map(|&v| v / total).collect())
}

/// Derived natural log of probabilities floored at `1e-12`.
///
/// Written only for `compare observations` compatibility on competitors that
/// return no logits (Kev and Laya); never comparable to native model logits.
pub fn derived_log_probabilities(probabilities: &[f64]) -> Vec<f64> {
    probabilities
        .iter()
        .map(|&p| p.max(DERIVED_LOG_PROB_FLOOR).ln())
        .collect()
}

/// Rank-based AUROC with average-rank tie handling (delegates to `crate::compare::auroc`).
pub fn competitor_auroc(scores: &[f64], labels: &[bool]) -> Option<f64> {
    if !scores.iter().all(|v| v.is_finite()) {
        return None;
    }
    auroc(scores, labels)
}

/// Binned `|confidence - accuracy|` Expected Calibration Error using `(low, high]`
/// bins (with `0.0` included in the first bin), matching `laya/common.py:197-207`,
/// `bench_competitor_laya.py`, and `bench_competitor_so1.py`.
pub fn competitor_expected_calibration_error(
    confidences: &[f64],
    correct: &[bool],
    bins: usize,
) -> Option<f64> {
    if confidences.is_empty()
        || confidences.len() != correct.len()
        || bins == 0
        || !confidences.iter().all(|v| v.is_finite())
    {
        return None;
    }
    let n = confidences.len() as f64;
    let edges: Vec<f64> = (0..=bins).map(|index| index as f64 / bins as f64).collect();
    let mut error = 0.0_f64;
    for window in edges.windows(2) {
        let low = window[0];
        let high = window[1];
        let mut member_confs = Vec::new();
        let mut member_flags = Vec::new();
        for (&value, &flag) in confidences.iter().zip(correct.iter()) {
            if (value > low || (low == 0.0 && value == 0.0)) && value <= high {
                member_confs.push(value);
                member_flags.push(if flag { 1.0 } else { 0.0 });
            }
        }
        if member_confs.is_empty() {
            continue;
        }
        let share = member_confs.len() as f64 / n;
        let mean_conf = neumaier_sum(member_confs.iter().copied()) / member_confs.len() as f64;
        let mean_acc = neumaier_sum(member_flags.iter().copied()) / member_flags.len() as f64;
        error += share * (mean_conf - mean_acc).abs();
    }
    Some(error)
}

/// Accuracy over the most confident fraction of answers at fixed coverages
/// `(0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0)`, using stable descending sort and
/// round-half-to-even slice counts matching Python.
pub fn coverage_table(confidences: &[f64], correct: &[bool]) -> Vec<Value> {
    if confidences.is_empty()
        || confidences.len() != correct.len()
        || !confidences.iter().all(|v| v.is_finite())
    {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..confidences.len()).collect();
    order.sort_by(|&a, &b| {
        confidences[b]
            .total_cmp(&confidences[a])
            .then_with(|| a.cmp(&b))
    });
    let mut table = Vec::with_capacity(CALIBRATION_COVERAGES.len());
    for coverage in CALIBRATION_COVERAGES {
        let take = ((coverage * order.len() as f64).round_ties_even() as usize)
            .max(1)
            .min(order.len());
        let selected = &order[..take];
        let acc = neumaier_sum(
            selected
                .iter()
                .map(|&idx| if correct[idx] { 1.0 } else { 0.0 }),
        ) / take as f64;
        table.push(json!({
            "coverage": coverage,
            "n": take,
            "accuracy": acc,
            "confidence_threshold": confidences[selected[take - 1]],
        }));
    }
    table
}

/// Compute the competitor calibration block (`n`, `accuracy`, `mean_confidence`,
/// `ece_15_bin`, `auroc_for_correctness`, `accuracy_at_coverage`).
pub fn calibration_block(confidences: &[f64], correct: &[bool]) -> Value {
    let acc_vals: Vec<f64> = correct
        .iter()
        .map(|&flag| if flag { 1.0 } else { 0.0 })
        .collect();
    json!({
        "n": confidences.len(),
        "accuracy": fmean_opt(&acc_vals),
        "mean_confidence": fmean_opt(confidences),
        "ece_15_bin": competitor_expected_calibration_error(
            confidences,
            correct,
            COMPETITOR_ECE_BINS
        ),
        "auroc_for_correctness": competitor_auroc(confidences, correct),
        "accuracy_at_coverage": coverage_table(confidences, correct),
    })
}

/// Compute the competitor Brier block (`noul_brier`, `choice_multiclass_brier`,
/// `score_multiclass_brier`, `note`), shared across Kev, Laya, and SO1.
pub fn brier_block(outcomes: &[SuiteOutcome]) -> Value {
    let noul_vals: Vec<f64> = outcomes
        .iter()
        .filter(|item| item.kind == "noul")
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

    let choice_vals: Vec<f64> = outcomes
        .iter()
        .filter(|item| item.kind == "choice")
        .map(|item| {
            let target = match &item.expected {
                Gold::Choice(s) => s.as_str(),
                _ => "",
            };
            neumaier_sum(item.probabilities.iter().map(|(key, &value)| {
                let y = if key == target { 1.0 } else { 0.0 };
                (value - y).powi(2)
            }))
        })
        .collect();

    let score_vals: Vec<f64> = outcomes
        .iter()
        .filter(|item| item.kind == "score")
        .map(|item| {
            let target = match item.expected {
                Gold::Score(level) => level.to_string(),
                _ => String::new(),
            };
            neumaier_sum(item.probabilities.iter().map(|(key, &value)| {
                let y = if key == target { 1.0 } else { 0.0 };
                (value - y).powi(2)
            }))
        })
        .collect();

    json!({
        "noul_brier": fmean_opt(&noul_vals),
        "choice_multiclass_brier": fmean_opt(&choice_vals),
        "score_multiclass_brier": fmean_opt(&score_vals),
        "note": BRIER_NOTE,
    })
}

/// Compute the same calibration block from a Sidepull reference `observations.jsonl`,
/// if the path is supplied and points to an existing file.
pub fn reference_calibration(path: Option<&Path>) -> Result<Option<Value>> {
    let Some(path) = path else {
        return Ok(None);
    };
    if !path.is_file() {
        return Ok(None);
    }
    let rows = read_strict_jsonl(path)?;
    let mut confidences = Vec::new();
    let mut correct = Vec::new();
    for (row_idx, row) in rows.iter().enumerate() {
        let Some(outcomes) = row.get("outcomes").and_then(Value::as_array) else {
            continue;
        };
        for (out_idx, outcome) in outcomes.iter().enumerate() {
            let conf = outcome
                .get("confidence")
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite())
                .ok_or_else(|| {
                    CompetitorError::config(format!(
                        "{}: row {row_idx} outcomes[{out_idx}] missing finite confidence",
                        path.display()
                    ))
                })?;
            let flag = outcome
                .get("correct")
                .and_then(Value::as_bool)
                .ok_or_else(|| {
                    CompetitorError::config(format!(
                        "{}: row {row_idx} outcomes[{out_idx}] missing bool correct",
                        path.display()
                    ))
                })?;
            confidences.push(conf);
            correct.push(flag);
        }
    }
    let mut block = calibration_block(&confidences, &correct);
    if let Some(obj) = block.as_object_mut() {
        obj.insert(
            "source".to_owned(),
            Value::String(path.display().to_string()),
        );
        obj.insert(
            "note".to_owned(),
            Value::String(REFERENCE_CALIBRATION_NOTE.to_owned()),
        );
    }
    Ok(Some(block))
}

fn require_case_questions(case: &SuiteCase) -> Result<&Map<String, Value>> {
    case.request
        .get("questions")
        .and_then(Value::as_object)
        .ok_or_else(|| {
            CompetitorError::config(format!("case {:?} missing request.questions", case.name))
        })
}

fn validate_archived_request(case: &SuiteCase, archived_request: &Value) -> Result<()> {
    let archived_obj = archived_request
        .as_object()
        .ok_or_else(|| CompetitorError::request_failed("recorded request must be a JSON object"))?;
    let expected_state = case.request.get("state").ok_or_else(|| {
        CompetitorError::config(format!("case {:?} missing request.state", case.name))
    })?;
    let Some(archived_state) = archived_obj.get("state") else {
        return Err(CompetitorError::request_failed(
            "recorded request missing state",
        ));
    };
    if archived_state != expected_state {
        return Err(CompetitorError::request_failed(
            "recorded request.state does not match suite case",
        ));
    }
    let expected_questions = require_case_questions(case)?;
    let archived_questions = archived_obj
        .get("questions")
        .and_then(Value::as_object)
        .ok_or_else(|| {
            CompetitorError::request_failed("recorded request missing questions object")
        })?;
    if archived_questions.len() != expected_questions.len()
        || !expected_questions
            .keys()
            .all(|qid| archived_questions.contains_key(qid))
    {
        return Err(CompetitorError::request_failed(
            "recorded request.questions keys do not match suite case",
        ));
    }
    for (qid, expected_q) in expected_questions {
        let archived_q = &archived_questions[qid];
        let expected_ctx = format!("suite case {:?} qid {qid:?}", case.name);
        let archived_ctx = format!("recorded case {:?} qid {qid:?}", case.name);
        let (expected_parsed, expected_keys) =
            parse_observation_question(expected_q, &expected_ctx)
                .map_err(|err| CompetitorError::config(err.to_string()))?;
        let (archived_parsed, archived_keys) =
            parse_observation_question(archived_q, &archived_ctx)
                .map_err(|err| CompetitorError::request_failed(err.to_string()))?;
        if !observation_questions_match(&expected_parsed, &archived_parsed)
            || expected_keys != archived_keys
        {
            return Err(CompetitorError::request_failed(format!(
                "recorded request question {qid:?} does not match suite case"
            )));
        }
    }
    Ok(())
}

fn require_finite_prob_in_unit_interval(value: Option<&Value>, context: &str) -> Result<f64> {
    let num = value
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite())
        .ok_or_else(|| {
            CompetitorError::request_failed(format!("{context}: missing finite number"))
        })?;
    if !(0.0..=1.0).contains(&num) {
        return Err(CompetitorError::request_failed(format!(
            "{context}: value {num} outside [0, 1]"
        )));
    }
    Ok(num)
}

fn optional_finite_f64(value: Option<&Value>, context: &str) -> Result<Option<f64>> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .filter(|x| x.is_finite())
            .map(Some)
            .ok_or_else(|| {
                CompetitorError::request_failed(format!(
                    "{context}: expected finite number or null"
                ))
            }),
    }
}

fn index_recorded_rows(path: &Path) -> Result<HashMap<(String, String), Map<String, Value>>> {
    let rows = read_strict_jsonl(path)?;
    let mut indexed = HashMap::with_capacity(rows.len());
    for (idx, row) in rows.into_iter().enumerate() {
        let obj = row.as_object().cloned().ok_or_else(|| {
            CompetitorError::config(format!(
                "{}: row {idx} must be a JSON object",
                path.display()
            ))
        })?;
        let suite = obj
            .get("suite")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                CompetitorError::config(format!(
                    "{}: row {idx} missing non-empty suite",
                    path.display()
                ))
            })?
            .to_owned();
        let case = obj
            .get("case")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                CompetitorError::config(format!(
                    "{}: row {idx} missing non-empty case",
                    path.display()
                ))
            })?
            .to_owned();
        let key = (suite, case);
        if indexed.insert(key.clone(), obj).is_some() {
            return Err(CompetitorError::config(format!(
                "{}: duplicate recorded row for ({:?}, {:?})",
                path.display(),
                key.0,
                key.1
            )));
        }
    }
    Ok(indexed)
}

fn ensure_all_suite_cases_present(
    suites: &[Suite],
    recorded: &HashMap<(String, String), Map<String, Value>>,
    path: &Path,
) -> Result<()> {
    for suite in suites {
        for case in &suite.cases {
            if !recorded.contains_key(&(suite.slug.clone(), case.name.clone())) {
                return Err(CompetitorError::config(format!(
                    "{}: missing recorded response for ({:?}, {:?})",
                    path.display(),
                    suite.slug,
                    case.name
                )));
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 1. Kev adapter (scripts/unridden/bench_competitor_kev.py)
// ---------------------------------------------------------------------------

/// Build the JSON request body sent to `POST /v1/systemone` for one case.
pub fn kev_payload(case: &SuiteCase, model: &str) -> Value {
    let mut payload = case.request.clone();
    if let Some(obj) = payload.as_object_mut() {
        obj.insert("model".to_owned(), Value::String(model.to_owned()));
    }
    payload
}

/// Map a raw Kev `/v1/systemone` response JSON object to Sidepull `Answer` objects
/// plus per-question diagnostics (renormalized probabilities, recomputed max-prob
/// confidence distinct from `kev_confidence`, and derived `ln(p)` marked as derived).
pub fn map_kev_answers(
    case: &SuiteCase,
    body: &Value,
) -> Result<(Map<String, Value>, Map<String, Value>)> {
    let questions = require_case_questions(case)?;
    let served = body
        .get("answers")
        .and_then(Value::as_object)
        .ok_or_else(|| CompetitorError::request_failed("response has no answers object"))?;
    let extra_qids: Vec<&str> = served
        .keys()
        .map(String::as_str)
        .filter(|qid| !questions.contains_key(*qid))
        .collect();
    if !extra_qids.is_empty() {
        return Err(CompetitorError::request_failed(format!(
            "response contains unexpected answer keys {extra_qids:?}"
        )));
    }

    let mut answers = Map::with_capacity(questions.len());
    let mut diagnostics = Map::with_capacity(questions.len());

    for (qid, question) in questions {
        let q_type = question
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| CompetitorError::config(format!("question {qid:?} missing type")))?;
        let raw = served.get(qid).and_then(Value::as_object).ok_or_else(|| {
            CompetitorError::request_failed(format!("response is missing an answer for {qid:?}"))
        })?;
        if raw.get("type").and_then(Value::as_str) != Some(q_type) {
            return Err(CompetitorError::request_failed(format!(
                "{qid:?}: answer type {:?} is not {q_type:?}",
                raw.get("type")
            )));
        }

        let (probabilities, reported_probabilities, native, formula) = if q_type == "noul" {
            let p_true =
                require_finite_prob_in_unit_interval(raw.get("noul"), &format!("{qid:?}: noul"))?;
            let probs = vec![p_true, 1.0 - p_true];
            answers.insert(qid.clone(), json!({"type": "noul", "noul": p_true}));
            (
                probs,
                json!({"true": p_true, "false": 1.0 - p_true}),
                Value::Null,
                Value::Null,
            )
        } else {
            let reported = raw
                .get("probabilities")
                .and_then(Value::as_object)
                .ok_or_else(|| {
                    CompetitorError::request_failed(format!(
                        "{qid:?}: answer carries no probabilities"
                    ))
                })?;
            let keys: Vec<String> = if q_type == "choice" {
                question
                    .get("criteria")
                    .and_then(Value::as_object)
                    .ok_or_else(|| {
                        CompetitorError::config(format!(
                            "{qid:?}: choice question missing criteria"
                        ))
                    })?
                    .keys()
                    .cloned()
                    .collect()
            } else {
                let criteria = question
                    .get("criteria")
                    .and_then(Value::as_array)
                    .ok_or_else(|| {
                        CompetitorError::config(format!("{qid:?}: score question missing criteria"))
                    })?;
                (0..criteria.len()).map(|i| i.to_string()).collect()
            };
            let missing: Vec<&str> = keys
                .iter()
                .map(String::as_str)
                .filter(|k| !reported.contains_key(*k))
                .collect();
            if !missing.is_empty() {
                return Err(CompetitorError::request_failed(format!(
                    "{qid:?}: probabilities missing {missing:?}"
                )));
            }
            let expected_keys: HashSet<&str> = keys.iter().map(String::as_str).collect();
            let extra: Vec<&str> = reported
                .keys()
                .map(String::as_str)
                .filter(|k| !expected_keys.contains(*k))
                .collect();
            if !extra.is_empty() {
                return Err(CompetitorError::request_failed(format!(
                    "{qid:?}: probabilities contain unexpected keys {extra:?}"
                )));
            }
            let mut raw_values = Vec::with_capacity(keys.len());
            let mut reported_map = Map::with_capacity(keys.len());
            for key in &keys {
                let val = require_finite_prob_in_unit_interval(
                    reported.get(key),
                    &format!("{qid:?}: probability {key:?}"),
                )?;
                raw_values.push(val);
                reported_map.insert(key.clone(), json!(val));
            }
            let probs = renormalise(&raw_values)?;
            let mut mapped = Map::with_capacity(keys.len());
            for (key, &prob) in keys.iter().zip(probs.iter()) {
                mapped.insert(key.clone(), json!(prob));
            }
            let confidence = probs[best(&probs)];
            let native_val =
                optional_finite_f64(raw.get("confidence"), &format!("{qid:?}: confidence"))?
                    .map_or(Value::Null, |v| json!(v));

            let formula = if q_type == "choice" {
                let choice = raw
                    .get("choice")
                    .and_then(Value::as_str)
                    .filter(|c| mapped.contains_key(*c))
                    .ok_or_else(|| {
                        CompetitorError::request_failed(format!(
                            "{qid:?}: choice {:?} is not an option",
                            raw.get("choice")
                        ))
                    })?;
                answers.insert(
                    qid.clone(),
                    json!({
                        "type": "choice",
                        "choice": choice,
                        "probabilities": Value::Object(mapped),
                        "confidence": confidence,
                    }),
                );
                Value::String(KEV_CHOICE_CONFIDENCE_FORMULA.to_owned())
            } else {
                let score = raw
                    .get("score")
                    .and_then(Value::as_f64)
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| {
                        CompetitorError::request_failed(format!("{qid:?}: missing finite score"))
                    })?;
                let criteria = question["criteria"].as_array().unwrap();
                let mut legend = Map::with_capacity(keys.len());
                for (key, criterion) in keys.iter().zip(criteria.iter()) {
                    legend.insert(key.clone(), criterion.clone());
                }
                answers.insert(
                    qid.clone(),
                    json!({
                        "type": "score",
                        "score": score,
                        "legend": Value::Object(legend),
                        "probabilities": Value::Object(mapped),
                        "confidence": confidence,
                    }),
                );
                Value::String(KEV_SCORE_CONFIDENCE_FORMULA.to_owned())
            };
            (probs, Value::Object(reported_map), native_val, formula)
        };

        diagnostics.insert(
            qid.clone(),
            json!({
                "raw_label_logits": derived_log_probabilities(&probabilities),
                "logit_semantics": DERIVED_LOGIT_SEMANTICS,
                "logit_note": KEV_LOGIT_NOTE,
                "probability_semantics": KEV_PROBABILITY_SEMANTICS,
                "reported_probabilities": reported_probabilities,
                "kev_confidence": native,
                "kev_confidence_formula": formula,
                "confidence_note": KEV_CONFIDENCE_NOTE,
                "generated_tokens": 0,
            }),
        );
    }

    Ok((answers, diagnostics))
}

/// Compute Kev's confidence AUROC comparison block (like-for-like max-probability
/// AUROC vs Kev's native confidence AUROC over choice and score questions).
pub fn kev_confidence_block(outcomes: &[SuiteOutcome], native: &[Option<f64>]) -> Value {
    let correct: Vec<bool> = outcomes.iter().map(|o| o.correct).collect();
    let sidepull_conf: Vec<f64> = outcomes.iter().map(|o| o.confidence).collect();
    let mut paired_vals = Vec::new();
    let mut paired_flags = Vec::new();
    for (&val, &flag) in native.iter().zip(correct.iter()) {
        if let Some(v) = val {
            paired_vals.push(v);
            paired_flags.push(flag);
        }
    }
    json!({
        "n": outcomes.len(),
        "auroc_max_probability": competitor_auroc(&sidepull_conf, &correct),
        "auroc_kev_native_confidence": if paired_vals.is_empty() {
            Value::Null
        } else {
            json!(competitor_auroc(&paired_vals, &paired_flags))
        },
        "n_with_native_confidence": paired_vals.len(),
        "note": "auroc_max_probability uses unridden's confidence formula recomputed from Kev's distribution and is the like-for-like number. auroc_kev_native_confidence uses Kev's own rescaled statistic and covers choice and score questions only.",
    })
}

/// Options for `sidepull bench competitor-kev` (supports `--dry-run`, offline
/// `--responses` replay/import in lean `--features cli`, and live HTTP
/// `/v1/systemone` behind `#[cfg(feature = "server")]`).
#[derive(Clone, Debug)]
pub struct CompetitorKevOptions {
    pub suites: Vec<PathBuf>,
    pub out: Option<PathBuf>,
    pub responses: Option<PathBuf>,
    pub base_url: String,
    pub model: String,
    pub timeout_secs: f64,
    pub retries: usize,
    pub retry_base_delay: Duration,
    pub provenance: Option<PathBuf>,
    pub dry_run: bool,
}

impl Default for CompetitorKevOptions {
    fn default() -> Self {
        Self {
            suites: Vec::new(),
            out: None,
            responses: None,
            base_url: "http://127.0.0.1:8009".to_owned(),
            model: "kev-latest".to_owned(),
            timeout_secs: 300.0,
            retries: 3,
            retry_base_delay: Duration::from_secs(1),
            provenance: None,
            dry_run: false,
        }
    }
}

fn validate_kev_common_options(options: &CompetitorKevOptions) -> Result<()> {
    if options.suites.is_empty() {
        return Err(CompetitorError::config(
            "at least one --suites path is required",
        ));
    }
    if !options.timeout_secs.is_finite() || options.timeout_secs <= 0.0 {
        return Err(CompetitorError::config(
            "--timeout must be a positive finite number",
        ));
    }
    if options.retries == 0 {
        return Err(CompetitorError::config("--retries must be at least 1"));
    }
    if !options.dry_run && options.out.is_none() {
        return Err(CompetitorError::config(
            "--out is required unless --dry-run is set",
        ));
    }
    Ok(())
}

/// Dry-run plan for `competitor-kev`: validates and hashes suites and builds
/// request payloads without network or filesystem writes.
pub fn plan_competitor_kev(options: &CompetitorKevOptions) -> Result<Value> {
    validate_kev_common_options(options)?;
    let suites = load_suites(&options.suites)?;
    let total_cases: usize = suites.iter().map(|s| s.cases.len()).sum();
    let total_questions: usize = suites
        .iter()
        .flat_map(|s| s.cases.iter())
        .map(|c| c.targets.len())
        .sum();
    let sample_payload = suites
        .first()
        .and_then(|s| s.cases.first())
        .map(|c| kev_payload(c, &options.model));
    Ok(json!({
        "competitor": "kev",
        "dry_run": true,
        "mode": if options.responses.is_some() { "offline-replay" } else { "http" },
        "base_url": options.base_url,
        "requested_model": options.model,
        "suites": suite_manifest_entries(&suites),
        "cases": total_cases,
        "questions": total_questions,
        "sample_payload": sample_payload,
    }))
}

fn reconstruct_raw_kev_body_from_observation(response: &Map<String, Value>) -> Result<Value> {
    let answers = response
        .get("answers")
        .and_then(Value::as_object)
        .ok_or_else(|| {
            CompetitorError::request_failed("recorded response missing answers object")
        })?;
    let diags = response.get("diagnostics").and_then(Value::as_object);
    let mut raw_answers = Map::with_capacity(answers.len());
    for (qid, ans) in answers {
        let ans_obj = ans.as_object().ok_or_else(|| {
            CompetitorError::request_failed(format!("answer for {qid:?} must be an object"))
        })?;
        let diag = diags.and_then(|d| d.get(qid)).and_then(Value::as_object);
        let mut sample = Map::new();
        for key in ["type", "choice", "score", "noul"] {
            if let Some(val) = ans_obj.get(key) {
                sample.insert(key.to_owned(), val.clone());
            }
        }
        if ans_obj.get("type").and_then(Value::as_str) != Some("noul") {
            if let Some(reported) = diag.and_then(|d| d.get("reported_probabilities")) {
                sample.insert("probabilities".to_owned(), reported.clone());
            } else if let Some(probs) = ans_obj.get("probabilities") {
                sample.insert("probabilities".to_owned(), probs.clone());
            }
        }
        if let Some(native) = diag.and_then(|d| d.get("kev_confidence")) {
            sample.insert("confidence".to_owned(), native.clone());
        } else if let Some(conf) = ans_obj.get("confidence") {
            sample.insert("confidence".to_owned(), conf.clone());
        }
        raw_answers.insert(qid.clone(), Value::Object(sample));
    }
    let mut body = Map::new();
    body.insert("answers".to_owned(), Value::Object(raw_answers));
    if let Some(model) = response.get("model") {
        body.insert("model".to_owned(), model.clone());
    }
    if let Some(usage) = response.get("usage") {
        let mut u = usage.as_object().cloned().unwrap_or_default();
        if let Some(rep_out) = response.get("kev_reported_output_tokens") {
            u.insert("output_tokens".to_owned(), rep_out.clone());
        }
        body.insert("usage".to_owned(), Value::Object(u));
    }
    if let Some(lat) = response.get("kev_reported_latency_ms") {
        body.insert("latency_ms".to_owned(), lat.clone());
    }
    Ok(Value::Object(body))
}

struct KevRunAccumulator {
    outcomes: Vec<SuiteOutcome>,
    rankings: Vec<SuiteRankOutcome>,
    errors: Vec<Value>,
    latencies: Vec<f64>,
    native_confidences: Vec<Option<f64>>,
    input_tokens: u64,
    index: usize,
}

type KevCaseOutcome =
    std::result::Result<(Value, Map<String, Value>, Map<String, Value>), (String, Option<Value>)>;

impl KevRunAccumulator {
    fn new() -> Self {
        Self {
            outcomes: Vec::new(),
            rankings: Vec::new(),
            errors: Vec::new(),
            latencies: Vec::new(),
            native_confidences: Vec::new(),
            input_tokens: 0,
            index: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_case(
        &mut self,
        observations_path: &Path,
        suite: &Suite,
        case: &SuiteCase,
        payload: Value,
        elapsed_ms: f64,
        result: KevCaseOutcome,
    ) -> Result<()> {
        let mut record = Map::new();
        record.insert("index".to_owned(), json!(self.index));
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
        record.insert("request".to_owned(), payload);
        record.insert("latency_ms".to_owned(), json!(elapsed_ms));
        self.index += 1;

        match result {
            Err((failure, raw_body)) => {
                record.insert("status".to_owned(), Value::String("error".to_owned()));
                record.insert("error".to_owned(), Value::String(failure.clone()));
                if let Some(body) = raw_body {
                    record.insert("raw_response".to_owned(), body);
                }
                self.errors.push(json!({
                    "suite": suite.slug,
                    "case": case.name,
                    "difficulty": case.difficulty,
                    "error": failure,
                }));
            }
            Ok((body, answers, diagnostics)) => {
                self.latencies.push(elapsed_ms);
                let usage = body.get("usage").and_then(Value::as_object);
                let case_in_tokens = usage
                    .and_then(|u| u.get("input_tokens"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                self.input_tokens = self
                    .input_tokens
                    .checked_add(case_in_tokens)
                    .ok_or_else(|| CompetitorError::config("input_tokens overflow"))?;

                let mut case_outcomes = Vec::with_capacity(case.targets.len());
                for target in &case.targets {
                    let ans = answers.get(&target.qid).ok_or_else(|| {
                        CompetitorError::config(format!(
                            "missing mapped answer for {:?}",
                            target.qid
                        ))
                    })?;
                    case_outcomes.push(score_answer(&suite.slug, case, target, ans)?);
                }
                let mut case_rankings = Vec::with_capacity(case.rankings.len());
                for ranking in &case.rankings {
                    case_rankings.push(score_ranking(&suite.slug, case, ranking, &answers)?);
                }
                for target in &case.targets {
                    let native = diagnostics
                        .get(&target.qid)
                        .and_then(|d| d.get("kev_confidence"))
                        .and_then(Value::as_f64);
                    self.native_confidences.push(native);
                }

                let outcome_rows: Vec<Value> =
                    case_outcomes.iter().map(SuiteOutcome::as_row).collect();
                let ranking_rows: Vec<Value> =
                    case_rankings.iter().map(SuiteRankOutcome::as_row).collect();
                self.outcomes.extend(case_outcomes);
                self.rankings.extend(case_rankings);

                let reported_out = usage
                    .and_then(|u| u.get("output_tokens"))
                    .cloned()
                    .unwrap_or(Value::Null);
                let reported_lat = body.get("latency_ms").cloned().unwrap_or(Value::Null);
                record.insert("status".to_owned(), Value::String("ok".to_owned()));
                record.insert(
                    "response".to_owned(),
                    json!({
                        "model": body.get("model").cloned().unwrap_or(Value::Null),
                        "answers": Value::Object(answers),
                        "usage": {
                            "input_tokens": case_in_tokens,
                            "output_tokens": 0,
                        },
                        "diagnostics": Value::Object(diagnostics),
                        "kev_reported_latency_ms": reported_lat,
                        "kev_reported_output_tokens": reported_out,
                    }),
                );
                record.insert("outcomes".to_owned(), Value::Array(outcome_rows));
                record.insert("rankings".to_owned(), Value::Array(ranking_rows));
            }
        }
        append_jsonl(observations_path, &Value::Object(record))
    }

    fn finalize(
        self,
        out_dir: &Path,
        suites: &[Suite],
        mut manifest: Map<String, Value>,
    ) -> Result<(Value, Value)> {
        let summary = build_suite_summary(
            suites,
            &self.outcomes,
            &self.rankings,
            &self.errors,
            &self.latencies,
            0,
            self.input_tokens,
        )?;
        write_json_pretty(&out_dir.join("summary.json"), &summary)?;

        let extras = json!({
            "confidence": kev_confidence_block(&self.outcomes, &self.native_confidences),
            "brier": brier_block(&self.outcomes),
            "probability_semantics": KEV_PROBABILITY_SEMANTICS,
            "latency_note": KEV_LATENCY_NOTE,
        });
        write_json_pretty(&out_dir.join("kev-extras.json"), &extras)?;

        manifest.insert("state".to_owned(), Value::String("complete".to_owned()));
        manifest.insert("errored_cases".to_owned(), json!(self.errors.len()));
        manifest.insert("finished_unix".to_owned(), json!(unix_now()));
        write_json_pretty(&out_dir.join("run.json"), &Value::Object(manifest))?;

        let acc = summary["overall"]["accuracy"].as_f64();
        println!(
            "KEV_RUN_COMPLETE questions={} accuracy={} errored_cases={}",
            self.outcomes.len(),
            format_accuracy_4dp(acc),
            self.errors.len()
        );
        Ok((summary, extras))
    }
}

/// Run `competitor-kev` offline from a recorded JSONL responses file (zero network,
/// available in lean `--features cli`).
pub fn run_competitor_kev_offline(options: &CompetitorKevOptions) -> Result<Value> {
    validate_kev_common_options(options)?;
    if options.dry_run {
        let plan = plan_competitor_kev(options)?;
        println!(
            "{}",
            serde_json::to_string_pretty(&plan).unwrap_or_else(|_| plan.to_string())
        );
        return Ok(plan);
    }
    let responses_path = options
        .responses
        .as_ref()
        .ok_or_else(|| CompetitorError::config("--responses is required for offline Kev replay"))?;
    let out_dir = options
        .out
        .as_ref()
        .ok_or_else(|| CompetitorError::config("--out is required"))?;

    let suites = load_suites(&options.suites)?;
    let recorded = index_recorded_rows(responses_path)?;
    ensure_all_suite_cases_present(&suites, &recorded, responses_path)?;
    let provenance = match &options.provenance {
        Some(p) => Some(read_strict_json_file(p)?),
        None => None,
    };

    create_dir_exclusive(out_dir)?;
    let observations_path = out_dir.join("observations.jsonl");

    let total_cases: usize = suites.iter().map(|s| s.cases.len()).sum();
    let total_questions: usize = suites
        .iter()
        .flat_map(|s| s.cases.iter())
        .map(|c| c.targets.len())
        .sum();
    let mut manifest = Map::new();
    manifest.insert("state".to_owned(), Value::String("running".to_owned()));
    manifest.insert("competitor".to_owned(), Value::String("kev".to_owned()));
    manifest.insert(
        "repository".to_owned(),
        Value::String("https://github.com/jaredpalmer/kev".to_owned()),
    );
    manifest.insert("base_url".to_owned(), Value::Null);
    manifest.insert(
        "responses_source".to_owned(),
        Value::String(responses_path.display().to_string()),
    );
    manifest.insert(
        "requested_model".to_owned(),
        Value::String(options.model.clone()),
    );
    manifest.insert(
        "transport".to_owned(),
        Value::String("offline recorded responses import, one response per case".to_owned()),
    );
    manifest.insert("started_unix".to_owned(), json!(unix_now()));
    manifest.insert(
        "suites".to_owned(),
        Value::Array(suite_manifest_entries(&suites)),
    );
    manifest.insert("cases".to_owned(), json!(total_cases));
    manifest.insert("questions".to_owned(), json!(total_questions));
    if let Some(prov) = provenance {
        manifest.insert("weights_provenance".to_owned(), prov);
    }
    write_json_pretty(&out_dir.join("run.json"), &Value::Object(manifest.clone()))?;

    let mut acc = KevRunAccumulator::new();
    for suite in &suites {
        for case in &suite.cases {
            let row = &recorded[&(suite.slug.clone(), case.name.clone())];
            let payload = kev_payload(case, &options.model);
            let elapsed_ms = row
                .get("latency_ms")
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(0.0);

            let outcome = if row.get("status").and_then(Value::as_str) == Some("error") {
                let err_msg = row
                    .get("error")
                    .and_then(Value::as_str)
                    .unwrap_or("recorded error")
                    .to_owned();
                Err((err_msg, row.get("raw_response").cloned()))
            } else {
                let req_check = match row.get("request") {
                    Some(archived_req) => validate_archived_request(case, archived_req),
                    None => Ok(()),
                };
                match req_check {
                    Err(err) => Err((format!("RequestFailed: {err}"), None)),
                    Ok(()) => {
                        let raw_body_res = if let Some(body) = row.get("body") {
                            Ok(body.clone())
                        } else if let Some(raw_resp) = row.get("raw_response") {
                            Ok(raw_resp.clone())
                        } else if let Some(resp_obj) =
                            row.get("response").and_then(Value::as_object)
                        {
                            reconstruct_raw_kev_body_from_observation(resp_obj)
                        } else {
                            Err(CompetitorError::request_failed(
                                "recorded Kev row missing body or response",
                            ))
                        };
                        match raw_body_res {
                            Err(err) => Err((format!("RequestFailed: {err}"), None)),
                            Ok(body) => match map_kev_answers(case, &body) {
                                Ok((answers, diagnostics)) => Ok((body, answers, diagnostics)),
                                Err(err) => Err((format!("RequestFailed: {err}"), Some(body))),
                            },
                        }
                    }
                }
            };
            acc.record_case(
                &observations_path,
                suite,
                case,
                payload,
                elapsed_ms,
                outcome,
            )?;
        }
        println!("SUITE_COMPLETE {}", suite.slug);
    }

    let (summary, extras) = acc.finalize(out_dir, &suites, manifest)?;
    Ok(json!({
        "summary": summary,
        "extras": extras,
    }))
}

#[cfg(feature = "server")]
async fn post_kev_systemone(
    client: &HttpClient,
    payload: &Value,
    retries: usize,
    retry_base_delay: Duration,
) -> Result<(Value, f64)> {
    let mut last_error = String::new();
    for attempt in 0..retries {
        let started = Instant::now();
        match client.post_json("/v1/systemone", payload).await {
            Ok(resp) if resp.is_success() => {
                let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
                match parse_strict_json(&resp.text()) {
                    Ok(decoded) => return Ok((decoded, elapsed_ms)),
                    Err(err) => {
                        last_error = format!("invalid JSON response: {err}");
                    }
                }
            }
            Ok(resp) => {
                let detail: String = resp.text().chars().take(500).collect();
                // A 4xx is the server's real verdict on this request; do not retry it.
                if resp.status < 500 {
                    return Err(CompetitorError::request_failed(format!(
                        "HTTP {}: {detail}",
                        resp.status
                    )));
                }
                last_error = format!("HTTP {}: {detail}", resp.status);
            }
            Err(err) => {
                last_error = err.to_string();
            }
        }
        if attempt + 1 < retries && !retry_base_delay.is_zero() {
            let factor = 1u32 << attempt.min(16);
            tokio::time::sleep(retry_base_delay.saturating_mul(factor)).await;
        }
    }
    Err(CompetitorError::request_failed(format!(
        "endpoint failed after {retries} attempts: {last_error}"
    )))
}

/// Run the Kev `/v1/systemone` benchmark against a supplied [`HttpClient`]
/// (works against either a live HTTP server or an in-process Axum test router).
#[cfg(feature = "server")]
pub async fn run_competitor_kev_client(
    client: &HttpClient,
    options: &CompetitorKevOptions,
) -> Result<Value> {
    validate_kev_common_options(options)?;
    if options.dry_run {
        let plan = plan_competitor_kev(options)?;
        println!(
            "{}",
            serde_json::to_string_pretty(&plan).unwrap_or_else(|_| plan.to_string())
        );
        return Ok(plan);
    }
    let out_dir = options
        .out
        .as_ref()
        .ok_or_else(|| CompetitorError::config("--out is required"))?;

    // Labels are frozen before the first request: validate, then hash.
    let suites = load_suites(&options.suites)?;
    let provenance = match &options.provenance {
        Some(p) => Some(read_strict_json_file(p)?),
        None => None,
    };

    create_dir_exclusive(out_dir)?;
    let observations_path = out_dir.join("observations.jsonl");
    let total_cases: usize = suites.iter().map(|s| s.cases.len()).sum();
    let total_questions: usize = suites
        .iter()
        .flat_map(|s| s.cases.iter())
        .map(|c| c.targets.len())
        .sum();

    let mut manifest = Map::new();
    manifest.insert("state".to_owned(), Value::String("starting".to_owned()));
    manifest.insert("competitor".to_owned(), Value::String("kev".to_owned()));
    manifest.insert(
        "repository".to_owned(),
        Value::String("https://github.com/jaredpalmer/kev".to_owned()),
    );
    manifest.insert(
        "base_url".to_owned(),
        Value::String(options.base_url.clone()),
    );
    manifest.insert(
        "requested_model".to_owned(),
        Value::String(options.model.clone()),
    );
    manifest.insert(
        "transport".to_owned(),
        Value::String("HTTP POST /v1/systemone (kev.serve), one request per case".to_owned()),
    );
    manifest.insert("started_unix".to_owned(), json!(unix_now()));
    manifest.insert(
        "suites".to_owned(),
        Value::Array(suite_manifest_entries(&suites)),
    );
    manifest.insert("cases".to_owned(), json!(total_cases));
    manifest.insert("questions".to_owned(), json!(total_questions));

    let served_models = match client.get("/v1/models").await {
        Ok(resp) if resp.is_success() => {
            parse_strict_json(&resp.text()).map_err(|err| format!("invalid /v1/models JSON: {err}"))
        }
        Ok(resp) => Err(format!(
            "HTTP {}: {}",
            resp.status,
            resp.text().chars().take(500).collect::<String>()
        )),
        Err(err) => Err(err.to_string()),
    };
    match served_models {
        Ok(models) => {
            manifest.insert("served_models".to_owned(), models);
        }
        Err(err) => {
            println!("KEV_RUN_FAILED could not reach {}: {err}", options.base_url);
            manifest.insert("state".to_owned(), Value::String("failed".to_owned()));
            manifest.insert("error".to_owned(), Value::String(err.clone()));
            write_json_pretty(&out_dir.join("run.json"), &Value::Object(manifest))?;
            return Err(CompetitorError::request_failed(format!(
                "could not reach {}: {err}",
                options.base_url
            )));
        }
    }
    if let Some(prov) = provenance {
        manifest.insert("weights_provenance".to_owned(), prov);
    }
    manifest.insert("state".to_owned(), Value::String("running".to_owned()));
    write_json_pretty(&out_dir.join("run.json"), &Value::Object(manifest.clone()))?;

    let mut acc = KevRunAccumulator::new();
    for suite in &suites {
        for case in &suite.cases {
            let payload = kev_payload(case, &options.model);
            let started = Instant::now();
            let outcome = match post_kev_systemone(
                client,
                &payload,
                options.retries,
                options.retry_base_delay,
            )
            .await
            {
                Err(err) => Err((format!("RequestFailed: {err}"), None)),
                Ok((body, _)) => match map_kev_answers(case, &body) {
                    Ok((answers, diagnostics)) => Ok((body, answers, diagnostics)),
                    Err(err) => Err((format!("RequestFailed: {err}"), Some(body))),
                },
            };
            let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
            acc.record_case(
                &observations_path,
                suite,
                case,
                payload,
                elapsed_ms,
                outcome,
            )?;
        }
        println!("SUITE_COMPLETE {}", suite.slug);
    }

    let (summary, extras) = acc.finalize(out_dir, &suites, manifest)?;
    Ok(json!({
        "summary": summary,
        "extras": extras,
    }))
}

/// Entry point for live HTTP `sidepull bench competitor-kev` (requires `server` feature).
#[cfg(feature = "server")]
pub async fn run_competitor_kev_http(options: &CompetitorKevOptions) -> Result<Value> {
    validate_kev_common_options(options)?;
    if options.dry_run {
        return run_competitor_kev_offline(options);
    }
    if options.responses.is_some() {
        return run_competitor_kev_offline(options);
    }
    let timeout = Duration::from_secs_f64(options.timeout_secs);
    let client = HttpClient::from_origin(&options.base_url, None, timeout)?;
    crate::research::service_preflight(
        "bench competitor-kev",
        format_args!(
            "Run model {} on all selected cases with up to {} attempts per request",
            options.model, options.retries
        ),
    );
    run_competitor_kev_client(&client, options).await
}

// ---------------------------------------------------------------------------
// 2. Laya owned portions (scripts/unridden/bench_competitor_laya.py)
// ---------------------------------------------------------------------------

/// Convert one Sidepull question into the shape `laya.Agent.system_one` expects.
pub fn laya_question(question: &Value) -> Result<Value> {
    let obj = question
        .as_object()
        .ok_or_else(|| CompetitorError::config("question must be a JSON object"))?;
    let q_type = obj
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| CompetitorError::config("question missing type"))?;
    let instructions = obj.get("instructions").cloned().unwrap_or(Value::Null);
    match q_type {
        "choice" => {
            let criteria = obj
                .get("criteria")
                .and_then(Value::as_object)
                .ok_or_else(|| {
                    CompetitorError::config("choice question missing criteria object")
                })?;
            Ok(json!({
                "type": "choice",
                "instructions": instructions,
                "criteria": Value::Object(criteria.clone()),
            }))
        }
        "score" => {
            let criteria = obj
                .get("criteria")
                .and_then(Value::as_array)
                .ok_or_else(|| CompetitorError::config("score question missing criteria array"))?;
            Ok(json!({
                "type": "score",
                "instructions": instructions,
                "criteria": Value::Array(criteria.clone()),
            }))
        }
        "noul" => {
            let criteria = match obj.get("criteria") {
                None | Some(Value::Null) => Value::Null,
                Some(Value::Object(rubric)) => json!({
                    "true": rubric.get("true").cloned().unwrap_or(Value::Null),
                    "false": rubric.get("false").cloned().unwrap_or(Value::Null),
                }),
                Some(_) => {
                    return Err(CompetitorError::config(
                        "noul question criteria must be an object or null",
                    ));
                }
            };
            Ok(json!({
                "type": "noul",
                "instructions": instructions,
                "criteria": criteria,
            }))
        }
        other => Err(CompetitorError::config(format!(
            "unsupported question type {other:?}"
        ))),
    }
}

/// Map a recorded Laya response JSON object into Sidepull `Answer` objects plus
/// per-question diagnostics.
///
/// Preserves Laya's reported 4dp distributions (without renormalizing) and
/// native normalized-entropy confidence (`laya_confidence`) strictly distinct
/// from Sidepull's local reader `answers[qid]` probabilities/confidences, and
/// explicitly marks `raw_label_logits` as derived `ln(p)`.
pub fn map_laya_answers(
    case: &SuiteCase,
    body: &Value,
) -> Result<(Map<String, Value>, Map<String, Value>)> {
    let questions = require_case_questions(case)?;
    let served = body
        .get("answers")
        .and_then(Value::as_object)
        .ok_or_else(|| CompetitorError::request_failed("response has no answers object"))?;
    let extra_qids: Vec<&str> = served
        .keys()
        .map(String::as_str)
        .filter(|qid| !questions.contains_key(*qid))
        .collect();
    if !extra_qids.is_empty() {
        return Err(CompetitorError::request_failed(format!(
            "response contains unexpected answer keys {extra_qids:?}"
        )));
    }

    let mut answers = Map::with_capacity(questions.len());
    let mut diagnostics = Map::with_capacity(questions.len());

    for (qid, question) in questions {
        let q_type = question
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| CompetitorError::config(format!("question {qid:?} missing type")))?;
        let raw = served.get(qid).and_then(Value::as_object).ok_or_else(|| {
            CompetitorError::request_failed(format!("response is missing an answer for {qid:?}"))
        })?;
        if raw.get("type").and_then(Value::as_str) != Some(q_type) {
            return Err(CompetitorError::request_failed(format!(
                "{qid:?}: answer type {:?} is not {q_type:?}",
                raw.get("type")
            )));
        }

        let (probabilities, reported_probabilities) = if q_type == "noul" {
            let p_true =
                require_finite_prob_in_unit_interval(raw.get("noul"), &format!("{qid:?}: noul"))?;
            // Sidepull orders noul labels [true, false]; diagnostic vector follows that order.
            let probs = vec![p_true, 1.0 - p_true];
            answers.insert(qid.clone(), json!({"type": "noul", "noul": p_true}));
            (probs, json!({"true": p_true, "false": 1.0 - p_true}))
        } else {
            let distribution = raw
                .get("probabilities")
                .and_then(Value::as_object)
                .ok_or_else(|| {
                    CompetitorError::request_failed(format!(
                        "{qid:?}: answer carries no probabilities"
                    ))
                })?;
            let keys: Vec<String> = if q_type == "choice" {
                question
                    .get("criteria")
                    .and_then(Value::as_object)
                    .ok_or_else(|| {
                        CompetitorError::config(format!(
                            "{qid:?}: choice question missing criteria"
                        ))
                    })?
                    .keys()
                    .cloned()
                    .collect()
            } else {
                let criteria = question
                    .get("criteria")
                    .and_then(Value::as_array)
                    .ok_or_else(|| {
                        CompetitorError::config(format!("{qid:?}: score question missing criteria"))
                    })?;
                (0..criteria.len()).map(|i| i.to_string()).collect()
            };
            let missing: Vec<&str> = keys
                .iter()
                .map(String::as_str)
                .filter(|k| !distribution.contains_key(*k))
                .collect();
            if !missing.is_empty() {
                return Err(CompetitorError::request_failed(format!(
                    "{qid:?}: probabilities missing {missing:?}"
                )));
            }
            let expected_keys: HashSet<&str> = keys.iter().map(String::as_str).collect();
            let extra: Vec<&str> = distribution
                .keys()
                .map(String::as_str)
                .filter(|k| !expected_keys.contains(*k))
                .collect();
            if !extra.is_empty() {
                return Err(CompetitorError::request_failed(format!(
                    "{qid:?}: probabilities contain unexpected keys {extra:?}"
                )));
            }
            let mut probs = Vec::with_capacity(keys.len());
            let mut reported_map = Map::with_capacity(keys.len());
            for key in &keys {
                let val = require_finite_prob_in_unit_interval(
                    distribution.get(key),
                    &format!("{qid:?}: probability {key:?}"),
                )?;
                probs.push(val);
                reported_map.insert(key.clone(), json!(val));
            }
            let total = neumaier_sum(probs.iter().copied());
            if !total.is_finite() || !(0.99..=1.01).contains(&total) {
                return Err(CompetitorError::request_failed(format!(
                    "{qid:?}: probabilities sum to {total}"
                )));
            }
            let mapped = reported_map.clone();
            let confidence = probs[best(&probs)];
            if q_type == "choice" {
                let choice = raw
                    .get("choice")
                    .and_then(Value::as_str)
                    .filter(|c| mapped.contains_key(*c))
                    .ok_or_else(|| {
                        CompetitorError::request_failed(format!(
                            "{qid:?}: choice {:?} is not an option",
                            raw.get("choice")
                        ))
                    })?;
                answers.insert(
                    qid.clone(),
                    json!({
                        "type": "choice",
                        "choice": choice,
                        "probabilities": Value::Object(mapped),
                        "confidence": confidence,
                    }),
                );
            } else {
                let score = raw
                    .get("score")
                    .and_then(Value::as_f64)
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| {
                        CompetitorError::request_failed(format!("{qid:?}: missing finite score"))
                    })?;
                let criteria = question["criteria"].as_array().unwrap();
                let mut legend = Map::with_capacity(keys.len());
                for (key, criterion) in keys.iter().zip(criteria.iter()) {
                    legend.insert(key.clone(), criterion.clone());
                }
                answers.insert(
                    qid.clone(),
                    json!({
                        "type": "score",
                        "score": score,
                        "legend": Value::Object(legend),
                        "probabilities": Value::Object(mapped),
                        "confidence": confidence,
                    }),
                );
            }
            (probs, Value::Object(reported_map))
        };

        let laya_confidence =
            optional_finite_f64(raw.get("confidence"), &format!("{qid:?}: laya confidence"))?
                .map_or(Value::Null, |v| json!(v));
        let laya_act_prob = raw
            .get("action")
            .and_then(Value::as_object)
            .map(|act| {
                optional_finite_f64(
                    act.get("act_probability"),
                    &format!("{qid:?}: action.act_probability"),
                )
            })
            .transpose()?
            .flatten()
            .map_or(Value::Null, |v| json!(v));

        diagnostics.insert(
            qid.clone(),
            json!({
                "raw_label_logits": derived_log_probabilities(&probabilities),
                "logit_semantics": DERIVED_LOGIT_SEMANTICS,
                "logit_note": LAYA_LOGIT_NOTE,
                "probability_semantics": LAYA_PROBABILITY_SEMANTICS,
                "reported_probabilities": reported_probabilities,
                "laya_confidence": laya_confidence,
                "laya_confidence_formula": LAYA_CONFIDENCE_FORMULA,
                "laya_act_probability": laya_act_prob,
                "confidence_note": LAYA_CONFIDENCE_NOTE,
                "generated_tokens": 0,
            }),
        );
    }

    Ok((answers, diagnostics))
}

/// Aggregate per-question Laya tokenizer budget reports recorded by the external
/// Python `laya` runtime, matching `bench_competitor_laya.py::budget_totals`.
pub fn laya_budget_totals(reports: &[Value]) -> Result<Value> {
    if reports.is_empty() {
        return Ok(json!({"questions": 0}));
    }
    let mut state_truncated = 0usize;
    let mut dropped_total = 0u64;
    let mut dropped_max = 0u64;
    let mut instruction_clipped = 0usize;
    let mut option_clipped = 0usize;
    let mut over_cap_total = 0u64;
    let mut head_clipped_total = 0u64;
    let mut over_20 = 0usize;
    let mut max_options = 0u64;
    let mut markers_lost = 0u64;

    for (idx, report) in reports.iter().enumerate() {
        let obj = report.as_object().ok_or_else(|| {
            CompetitorError::config(format!("budget report[{idx}] must be a JSON object"))
        })?;
        let get_u64 = |key: &str| -> Result<u64> {
            obj.get(key).and_then(Value::as_u64).ok_or_else(|| {
                CompetitorError::config(format!(
                    "budget report[{idx}] missing integer field {key:?}"
                ))
            })
        };
        let get_bool = |key: &str| -> Result<bool> {
            obj.get(key).and_then(Value::as_bool).ok_or_else(|| {
                CompetitorError::config(format!("budget report[{idx}] missing bool field {key:?}"))
            })
        };
        let dropped = get_u64("state_tokens_dropped")?;
        dropped_total += dropped;
        if dropped > dropped_max {
            dropped_max = dropped;
        }
        if get_bool("state_truncated")? {
            state_truncated += 1;
        }
        if get_bool("instruction_clipped")? {
            instruction_clipped += 1;
        }
        if get_bool("option_clipped")? {
            option_clipped += 1;
        }
        over_cap_total += get_u64("options_over_48_token_cap")?;
        head_clipped_total += get_u64("options_clipped_by_head_budget")?;
        let opts = get_u64("options")?;
        if opts > 20 {
            over_20 += 1;
        }
        if opts > max_options {
            max_options = opts;
        }
        markers_lost += get_u64("markers_lost_to_max_len")?;
    }

    Ok(json!({
        "questions": reports.len(),
        "state_truncated_questions": state_truncated,
        "state_tokens_dropped_total": dropped_total,
        "state_tokens_dropped_max": dropped_max,
        "instruction_clipped_questions": instruction_clipped,
        "option_clipped_questions": option_clipped,
        "options_over_48_token_cap_total": over_cap_total,
        "options_clipped_by_head_budget_total": head_clipped_total,
        "questions_over_20_options": over_20,
        "max_options": max_options,
        "markers_lost_to_max_len": markers_lost,
    }))
}

fn reconstruct_raw_laya_body_from_observation(response: &Map<String, Value>) -> Result<Value> {
    let answers = response
        .get("answers")
        .and_then(Value::as_object)
        .ok_or_else(|| {
            CompetitorError::request_failed("recorded response missing answers object")
        })?;
    let diags = response.get("diagnostics").and_then(Value::as_object);
    let mut raw_answers = Map::with_capacity(answers.len());
    for (qid, ans) in answers {
        let ans_obj = ans.as_object().ok_or_else(|| {
            CompetitorError::request_failed(format!("answer for {qid:?} must be an object"))
        })?;
        let diag = diags.and_then(|d| d.get(qid)).and_then(Value::as_object);
        let mut sample = Map::new();
        for key in ["type", "choice", "score", "noul"] {
            if let Some(val) = ans_obj.get(key) {
                sample.insert(key.to_owned(), val.clone());
            }
        }
        if ans_obj.get("type").and_then(Value::as_str) != Some("noul") {
            if let Some(reported) = diag.and_then(|d| d.get("reported_probabilities")) {
                sample.insert("probabilities".to_owned(), reported.clone());
            } else if let Some(probs) = ans_obj.get("probabilities") {
                sample.insert("probabilities".to_owned(), probs.clone());
            }
        }
        if let Some(native) = diag.and_then(|d| d.get("laya_confidence")) {
            sample.insert("confidence".to_owned(), native.clone());
        }
        if let Some(act_p) = diag.and_then(|d| d.get("laya_act_probability")) {
            sample.insert("action".to_owned(), json!({"act_probability": act_p}));
        }
        raw_answers.insert(qid.clone(), Value::Object(sample));
    }
    let mut body = Map::new();
    body.insert("answers".to_owned(), Value::Object(raw_answers));
    if let Some(model) = response.get("model") {
        body.insert("model".to_owned(), model.clone());
    }
    if let Some(usage) = response.get("usage") {
        body.insert("usage".to_owned(), usage.clone());
    }
    if let Some(routing) = response.get("routing") {
        body.insert("routing".to_owned(), routing.clone());
    }
    Ok(Value::Object(body))
}

/// Options for `sidepull bench competitor-laya-import`.
#[derive(Clone, Debug)]
pub struct CompetitorLayaImportOptions {
    pub suites: Vec<PathBuf>,
    pub responses: PathBuf,
    pub out: PathBuf,
    pub checkpoint: String,
    pub reference: Option<PathBuf>,
    pub provenance: Option<PathBuf>,
}

impl Default for CompetitorLayaImportOptions {
    fn default() -> Self {
        Self {
            suites: Vec::new(),
            responses: PathBuf::new(),
            out: PathBuf::new(),
            checkpoint: "typed-decisions".to_owned(),
            reference: None,
            provenance: None,
        }
    }
}

/// Import recorded Laya responses JSONL, map answers and diagnostics, score
/// against frozen suites, and write `run.json`, `observations.jsonl`,
/// `summary.json`, and `laya-extras.json` (100% offline, zero Python runtime).
pub fn run_competitor_laya_import(options: &CompetitorLayaImportOptions) -> Result<Value> {
    if options.suites.is_empty() {
        return Err(CompetitorError::config(
            "at least one --suites path is required",
        ));
    }
    let suites = load_suites(&options.suites)?;
    let recorded = index_recorded_rows(&options.responses)?;
    ensure_all_suite_cases_present(&suites, &recorded, &options.responses)?;
    let provenance = match &options.provenance {
        Some(p) => Some(read_strict_json_file(p)?),
        None => None,
    };
    let ref_cal = reference_calibration(options.reference.as_deref())?;

    create_dir_exclusive(&options.out)?;
    let observations_path = options.out.join("observations.jsonl");
    let total_cases: usize = suites.iter().map(|s| s.cases.len()).sum();
    let total_questions: usize = suites
        .iter()
        .flat_map(|s| s.cases.iter())
        .map(|c| c.targets.len())
        .sum();

    let mut manifest = Map::new();
    manifest.insert("state".to_owned(), Value::String("running".to_owned()));
    manifest.insert("competitor".to_owned(), Value::String("laya".to_owned()));
    manifest.insert(
        "repository".to_owned(),
        Value::String("https://github.com/NandhaKishorM/laya".to_owned()),
    );
    manifest.insert(
        "checkpoint".to_owned(),
        Value::String(options.checkpoint.clone()),
    );
    manifest.insert(
        "responses_source".to_owned(),
        Value::String(options.responses.display().to_string()),
    );
    manifest.insert(
        "transport".to_owned(),
        Value::String(
            "offline recorded responses import (external Python laya runtime boundary)".to_owned(),
        ),
    );
    manifest.insert("started_unix".to_owned(), json!(unix_now()));
    manifest.insert(
        "suites".to_owned(),
        Value::Array(suite_manifest_entries(&suites)),
    );
    manifest.insert("cases".to_owned(), json!(total_cases));
    manifest.insert("questions".to_owned(), json!(total_questions));
    if let Some(prov) = provenance {
        manifest.insert("weights_provenance".to_owned(), prov);
    }
    write_json_pretty(
        &options.out.join("run.json"),
        &Value::Object(manifest.clone()),
    )?;

    let mut outcomes: Vec<SuiteOutcome> = Vec::new();
    let mut rankings: Vec<SuiteRankOutcome> = Vec::new();
    let mut errors: Vec<Value> = Vec::new();
    let mut latencies: Vec<f64> = Vec::new();
    let mut native_confidences: Vec<Option<f64>> = Vec::new();
    let mut budgets: Vec<Value> = Vec::new();
    let mut scored_budgets: Vec<Value> = Vec::new();
    let mut input_tokens = 0u64;
    let mut index = 0usize;

    for suite in &suites {
        for case in &suite.cases {
            let row = &recorded[&(suite.slug.clone(), case.name.clone())];
            let questions_map = require_case_questions(case)?;
            let mut laya_questions = Map::with_capacity(questions_map.len());
            for (qid, q) in questions_map {
                laya_questions.insert(qid.clone(), laya_question(q)?);
            }
            let budget_map = row.get("budget").and_then(Value::as_object).cloned();
            if let Some(ref bm) = budget_map {
                for qid in questions_map.keys() {
                    if let Some(entry) = bm.get(qid) {
                        budgets.push(entry.clone());
                    }
                }
            }
            let elapsed_ms = row
                .get("latency_ms")
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(0.0);

            let mapped_result = if row.get("status").and_then(Value::as_str) == Some("error") {
                let err_msg = row
                    .get("error")
                    .and_then(Value::as_str)
                    .unwrap_or("recorded error")
                    .to_owned();
                Err((err_msg, row.get("raw_response").cloned()))
            } else {
                let req_check = match row.get("request") {
                    Some(archived_req) => validate_archived_request(case, archived_req),
                    None => Ok(()),
                };
                match req_check {
                    Err(err) => Err((format!("RequestFailed: {err}"), None)),
                    Ok(()) => {
                        let raw_body_res = if let Some(body) = row.get("body") {
                            Ok(body.clone())
                        } else if let Some(raw_resp) = row.get("raw_response") {
                            Ok(raw_resp.clone())
                        } else if let Some(resp_obj) =
                            row.get("response").and_then(Value::as_object)
                        {
                            reconstruct_raw_laya_body_from_observation(resp_obj)
                        } else {
                            Err(CompetitorError::request_failed(
                                "recorded Laya row missing body or response",
                            ))
                        };
                        match raw_body_res {
                            Err(err) => Err((format!("RequestFailed: {err}"), None)),
                            Ok(body) => match map_laya_answers(case, &body) {
                                Ok((answers, diagnostics)) => Ok((body, answers, diagnostics)),
                                Err(err) => Err((format!("RequestFailed: {err}"), Some(body))),
                            },
                        }
                    }
                }
            };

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
            record.insert("request".to_owned(), case.request.clone());
            record.insert(
                "laya_request".to_owned(),
                json!({
                    "state": case.request["state"],
                    "questions": Value::Object(laya_questions),
                }),
            );
            if let Some(ref bm) = budget_map {
                record.insert("budget".to_owned(), Value::Object(bm.clone()));
            }
            record.insert("latency_ms".to_owned(), json!(elapsed_ms));
            index += 1;

            match mapped_result {
                Err((failure, raw_body)) => {
                    record.insert("status".to_owned(), Value::String("error".to_owned()));
                    record.insert("error".to_owned(), Value::String(failure.clone()));
                    if let Some(body) = raw_body {
                        record.insert("raw_response".to_owned(), body);
                    }
                    errors.push(json!({
                        "suite": suite.slug,
                        "case": case.name,
                        "difficulty": case.difficulty,
                        "questions": case.targets.len(),
                        "error": failure,
                    }));
                }
                Ok((body, answers, diagnostics)) => {
                    latencies.push(elapsed_ms);
                    let usage = body.get("usage").and_then(Value::as_object);
                    let case_in = usage
                        .and_then(|u| u.get("input_tokens"))
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    let case_out = usage
                        .and_then(|u| u.get("output_tokens"))
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                    input_tokens = input_tokens
                        .checked_add(case_in)
                        .ok_or_else(|| CompetitorError::config("input_tokens overflow"))?;

                    let mut case_outcomes = Vec::with_capacity(case.targets.len());
                    for target in &case.targets {
                        let ans = answers.get(&target.qid).ok_or_else(|| {
                            CompetitorError::config(format!(
                                "missing mapped answer for {:?}",
                                target.qid
                            ))
                        })?;
                        case_outcomes.push(score_answer(&suite.slug, case, target, ans)?);
                    }
                    let mut case_rankings = Vec::with_capacity(case.rankings.len());
                    for ranking in &case.rankings {
                        case_rankings.push(score_ranking(&suite.slug, case, ranking, &answers)?);
                    }
                    for target in &case.targets {
                        let native = diagnostics
                            .get(&target.qid)
                            .and_then(|d| d.get("laya_confidence"))
                            .and_then(Value::as_f64);
                        native_confidences.push(native);
                        if let Some(ref bm) = budget_map
                            && let Some(entry) = bm.get(&target.qid)
                        {
                            scored_budgets.push(entry.clone());
                        }
                    }

                    let outcome_rows: Vec<Value> =
                        case_outcomes.iter().map(SuiteOutcome::as_row).collect();
                    let ranking_rows: Vec<Value> =
                        case_rankings.iter().map(SuiteRankOutcome::as_row).collect();
                    outcomes.extend(case_outcomes);
                    rankings.extend(case_rankings);

                    record.insert("status".to_owned(), Value::String("ok".to_owned()));
                    record.insert(
                        "response".to_owned(),
                        json!({
                            "model": body.get("model").cloned().unwrap_or(Value::Null),
                            "answers": Value::Object(answers),
                            "usage": {
                                "input_tokens": case_in,
                                "output_tokens": case_out,
                            },
                            "diagnostics": Value::Object(diagnostics),
                            "routing": body.get("routing").cloned().unwrap_or(Value::Null),
                        }),
                    );
                    record.insert("outcomes".to_owned(), Value::Array(outcome_rows));
                    record.insert("rankings".to_owned(), Value::Array(ranking_rows));
                }
            }
            append_jsonl(&observations_path, &Value::Object(record))?;
        }
        println!("SUITE_COMPLETE {}", suite.slug);
    }

    let summary = build_suite_summary(
        &suites,
        &outcomes,
        &rankings,
        &errors,
        &latencies,
        0,
        input_tokens,
    )?;
    write_json_pretty(&options.out.join("summary.json"), &summary)?;

    let correct_count = outcomes.iter().filter(|o| o.correct).count();
    let reader_conf: Vec<f64> = outcomes.iter().map(|o| o.confidence).collect();
    let was_correct: Vec<bool> = outcomes.iter().map(|o| o.correct).collect();
    let mut paired_native = Vec::new();
    let mut paired_correct = Vec::new();
    for (&native, &flag) in native_confidences.iter().zip(was_correct.iter()) {
        if let Some(val) = native {
            paired_native.push(val);
            paired_correct.push(flag);
        }
    }

    let extras = json!({
        "answered": {
            "questions_posed": total_questions,
            "questions_scored": outcomes.len(),
            "questions_unanswered": total_questions.saturating_sub(outcomes.len()),
            "accuracy_scored_only": (!outcomes.is_empty()).then(|| correct_count as f64 / outcomes.len() as f64),
            "accuracy_unanswered_counted_wrong": (total_questions > 0).then(|| correct_count as f64 / total_questions as f64),
            "note": "summary.json scores only the questions Laya answered, the convention run_usecase_suites uses. accuracy_unanswered_counted_wrong is the strict figure over every question the suites pose.",
        },
        "calibration_max_probability": calibration_block(&reader_conf, &was_correct),
        "calibration_laya_native_confidence": calibration_block(&paired_native, &paired_correct),
        "calibration_unridden_reference": ref_cal,
        "brier": brier_block(&outcomes),
        "budget_all_questions": laya_budget_totals(&budgets)?,
        "budget_scored_questions": laya_budget_totals(&scored_budgets)?,
        "probability_semantics": LAYA_PROBABILITY_SEMANTICS,
        "confidence_note": LAYA_CONFIDENCE_NOTE,
        "latency_note": LAYA_LATENCY_NOTE,
    });
    write_json_pretty(&options.out.join("laya-extras.json"), &extras)?;

    manifest.insert("state".to_owned(), Value::String("complete".to_owned()));
    manifest.insert("errored_cases".to_owned(), json!(errors.len()));
    manifest.insert("finished_unix".to_owned(), json!(unix_now()));
    write_json_pretty(&options.out.join("run.json"), &Value::Object(manifest))?;

    let acc = summary["overall"]["accuracy"].as_f64();
    println!(
        "LAYA_RUN_COMPLETE questions={} accuracy={} errored_cases={}",
        outcomes.len(),
        format_accuracy_4dp(acc),
        errors.len()
    );
    Ok(json!({
        "summary": summary,
        "extras": extras,
    }))
}

// ---------------------------------------------------------------------------
// 3. SO1 owned portions (scripts/unridden/bench_competitor_so1.py)
// ---------------------------------------------------------------------------

/// SO1 prompt layout mode (`separate`: one sequence per question; `packed`: all
/// questions of a case in one sequence).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum So1Mode {
    Separate,
    Packed,
}

impl So1Mode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Separate => "separate",
            Self::Packed => "packed",
        }
    }
}

impl fmt::Display for So1Mode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// SO1 `Choice` question representation built from Sidepull's heading,
/// instructions, option ids, and per-option rubrics.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct So1Choice {
    pub question: String,
    pub options: Vec<String>,
}

/// One SO1 `Decision` row (`raw_scores` truncated to the question's own options
/// and their normalized softmax `probabilities`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct So1Decision {
    pub raw_scores: Vec<f64>,
    pub probabilities: Vec<f64>,
}

/// Per-readout vocabulary summary returned by `so1_probe.cpp`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct So1ReadoutSummary {
    pub allowed_label_mass: f64,
    pub full_vocabulary_argmax: Value,
}

/// Recorded helper call metadata matching `LlamaCppBackend.last_call`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct So1Call {
    pub label_ids: Vec<u64>,
    pub prompt_tokens: Vec<u64>,
    pub decode_ms: Vec<f64>,
    pub positions: Vec<Vec<u64>>,
    pub readouts: Vec<Vec<So1ReadoutSummary>>,
    pub scores: Vec<Vec<Vec<f64>>>,
    #[serde(default)]
    pub helper_total_ms: Option<f64>,
}

type QuestionOptions = (Vec<String>, Vec<Value>, Option<Map<String, Value>>);

/// Mapped answers, diagnostics, and total input tokens returned by [`map_so1_answers`].
pub type So1MappedAnswers = (Map<String, Value>, Map<String, Value>, u64);

fn question_options_and_legend(question: &Value) -> Result<QuestionOptions> {
    let obj = question
        .as_object()
        .ok_or_else(|| CompetitorError::config("question must be a JSON object"))?;
    let q_type = obj
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| CompetitorError::config("question missing type"))?;
    match q_type {
        "choice" => {
            let criteria = obj
                .get("criteria")
                .and_then(Value::as_object)
                .ok_or_else(|| CompetitorError::config("choice question missing criteria"))?;
            let ids: Vec<String> = criteria.keys().cloned().collect();
            let descs: Vec<Value> = criteria.values().cloned().collect();
            Ok((ids, descs, None))
        }
        "score" => {
            let criteria = obj
                .get("criteria")
                .and_then(Value::as_array)
                .ok_or_else(|| CompetitorError::config("score question missing criteria"))?;
            let ids: Vec<String> = (0..criteria.len()).map(|i| i.to_string()).collect();
            let mut legend = Map::with_capacity(criteria.len());
            for (id, entry) in ids.iter().zip(criteria.iter()) {
                legend.insert(id.clone(), entry.clone());
            }
            Ok((ids, criteria.clone(), Some(legend)))
        }
        "noul" => {
            let rubric = obj.get("criteria").and_then(Value::as_object);
            let t_desc = rubric
                .and_then(|r| r.get("true"))
                .cloned()
                .unwrap_or(Value::Null);
            let f_desc = rubric
                .and_then(|r| r.get("false"))
                .cloned()
                .unwrap_or(Value::Null);
            Ok((
                vec!["true".to_owned(), "false".to_owned()],
                vec![t_desc, f_desc],
                None,
            ))
        }
        other => Err(CompetitorError::config(format!(
            "unsupported question type {other:?}"
        ))),
    }
}

fn question_heading(q_type: &str) -> Result<&'static str> {
    match q_type {
        "choice" => Ok("Choose the single best option for the state."),
        "score" => Ok("Choose one ordered level, from lowest to highest."),
        "noul" => Ok("Decide whether the stated condition is true or false."),
        other => Err(CompetitorError::config(format!(
            "unsupported question type {other:?}"
        ))),
    }
}

/// Convert one Sidepull question into SO1's `Choice(question, options)` shape,
/// matching `bench_competitor_so1.py::so1_question` verbatim.
pub fn so1_question(question: &Value) -> Result<So1Choice> {
    let q_type = question
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| CompetitorError::config("question missing type"))?;
    let (option_ids, descriptions, _) = question_options_and_legend(question)?;
    let mut options = Vec::with_capacity(option_ids.len());
    for (option_id, description) in option_ids.iter().zip(descriptions.iter()) {
        let rendered = render(description, "criteria", q_type != "score")?;
        if rendered.is_empty() {
            options.push(option_id.clone());
        } else {
            options.push(format!("{option_id} - {rendered}"));
        }
    }
    let heading = question_heading(q_type)?;
    let instructions = render(
        question.get("instructions").unwrap_or(&Value::Null),
        "instructions",
        true,
    )?;
    let text = if instructions.is_empty() {
        heading.to_owned()
    } else {
        format!("{heading}\n{instructions}")
    };
    Ok(So1Choice {
        question: text,
        options,
    })
}

/// Recover one question's share of full-vocabulary probability mass when the
/// helper evaluated a wider superset of option letters for the case.
///
/// Uses max-shifted exponentials and compensated summation so large logit
/// offsets (for example `+900.0`) never overflow.
pub fn per_question_coverage(
    label_logits: &[f64],
    option_count: usize,
    whole_set_mass: f64,
) -> Result<f64> {
    if option_count == 0 || option_count > label_logits.len() {
        return Err(CompetitorError::request_failed(format!(
            "invalid option_count {option_count} for label_logits length {}",
            label_logits.len()
        )));
    }
    if !label_logits.iter().all(|v| v.is_finite()) {
        return Err(CompetitorError::request_failed(
            "label_logits must contain only finite values",
        ));
    }
    if !whole_set_mass.is_finite() || !(0.0..=1.0).contains(&whole_set_mass) {
        return Err(CompetitorError::request_failed(format!(
            "allowed_label_mass {whole_set_mass} outside [0, 1]"
        )));
    }
    let maximum = label_logits[best(label_logits)];
    let whole = neumaier_sum(label_logits.iter().map(|&v| (v - maximum).exp()));
    let part = neumaier_sum(
        label_logits[..option_count]
            .iter()
            .map(|&v| (v - maximum).exp()),
    );
    if !whole.is_finite() || whole <= 0.0 {
        return Err(CompetitorError::request_failed(
            "label_logits normalization denominator is non-positive",
        ));
    }
    Ok(whole_set_mass * part / whole)
}

/// Map recorded SO1 `decisions` and helper `call` into Sidepull `Answer` objects,
/// per-question diagnostics, and case `input_tokens` (charging packed sequences
/// once and separate sequences per question).
pub fn map_so1_answers(
    case: &SuiteCase,
    decisions: &[So1Decision],
    call: &So1Call,
    mode: So1Mode,
) -> Result<So1MappedAnswers> {
    let questions = require_case_questions(case)?;
    if questions.is_empty() {
        return Err(CompetitorError::config(format!(
            "case {:?} has no questions",
            case.name
        )));
    }
    if decisions.len() != questions.len() {
        return Err(CompetitorError::request_failed(format!(
            "so1 returned {} decisions for {} questions",
            decisions.len(),
            questions.len()
        )));
    }
    if call.label_ids.len() > SO1_LETTERS.len() {
        return Err(CompetitorError::request_failed(format!(
            "so1 call label_ids length {} exceeds {}",
            call.label_ids.len(),
            SO1_LETTERS.len()
        )));
    }
    let mut seen_label_ids = HashSet::with_capacity(call.label_ids.len());
    for &lid in &call.label_ids {
        if !seen_label_ids.insert(lid) {
            return Err(CompetitorError::request_failed(format!(
                "so1 call contains duplicate label token id {lid}"
            )));
        }
    }

    let expected_sequences = match mode {
        So1Mode::Packed => 1,
        So1Mode::Separate => questions.len(),
    };
    if call.prompt_tokens.len() != expected_sequences
        || call.decode_ms.len() != expected_sequences
        || call.positions.len() != expected_sequences
        || call.readouts.len() != expected_sequences
        || call.scores.len() != expected_sequences
    {
        return Err(CompetitorError::request_failed(format!(
            "so1 {mode} call sequence count mismatch (expected {expected_sequences})"
        )));
    }
    if !call.decode_ms.iter().all(|v| v.is_finite() && *v >= 0.0) {
        return Err(CompetitorError::request_failed(
            "so1 call decode_ms must be finite and nonnegative",
        ));
    }
    let expected_per_seq = match mode {
        So1Mode::Packed => questions.len(),
        So1Mode::Separate => 1,
    };
    for seq in 0..expected_sequences {
        if call.positions[seq].len() != expected_per_seq
            || call.readouts[seq].len() != expected_per_seq
            || call.scores[seq].len() != expected_per_seq
        {
            return Err(CompetitorError::request_failed(format!(
                "so1 {mode} call sequence {seq} readout count mismatch (expected {expected_per_seq})"
            )));
        }
        let prompt_len = call.prompt_tokens[seq];
        let mut previous = 0u64;
        for (order, &position) in call.positions[seq].iter().enumerate() {
            if position >= prompt_len {
                return Err(CompetitorError::request_failed(format!(
                    "so1 {mode} call sequence {seq} readout position {position} is not < prompt_tokens {prompt_len}"
                )));
            }
            if order > 0 && position <= previous {
                return Err(CompetitorError::request_failed(format!(
                    "so1 {mode} call sequence {seq} readout positions must be strictly ascending ({position} <= {previous})"
                )));
            }
            previous = position;
        }
    }

    let letters: Vec<char> = SO1_LETTERS.chars().collect();
    let mut answers = Map::with_capacity(questions.len());
    let mut diagnostics = Map::with_capacity(questions.len());

    for (index, ((qid, question), decision)) in questions.iter().zip(decisions.iter()).enumerate() {
        let q_type = question
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| CompetitorError::config(format!("question {qid:?} missing type")))?;
        let (option_ids, _, legend) = question_options_and_legend(question)?;
        if decision.probabilities.len() != option_ids.len() {
            return Err(CompetitorError::request_failed(format!(
                "{qid:?}: so1 returned {} options, expected {}",
                decision.probabilities.len(),
                option_ids.len()
            )));
        }
        if decision.raw_scores.len() != option_ids.len() {
            return Err(CompetitorError::request_failed(format!(
                "{qid:?}: so1 returned {} raw_scores, expected {}",
                decision.raw_scores.len(),
                option_ids.len()
            )));
        }
        if !decision.raw_scores.iter().all(|v| v.is_finite()) {
            return Err(CompetitorError::request_failed(format!(
                "{qid:?}: raw_scores must be finite"
            )));
        }
        if !decision
            .probabilities
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
        {
            return Err(CompetitorError::request_failed(format!(
                "{qid:?}: probabilities must be finite and in [0, 1]"
            )));
        }
        let total = neumaier_sum(decision.probabilities.iter().copied());
        if !total.is_finite() || !(0.99..=1.01).contains(&total) {
            return Err(CompetitorError::request_failed(format!(
                "{qid:?}: probabilities sum to {total}"
            )));
        }
        if call.label_ids.len() < option_ids.len() {
            return Err(CompetitorError::request_failed(format!(
                "{qid:?}: call.label_ids has {} entries for {} options",
                call.label_ids.len(),
                option_ids.len()
            )));
        }

        let mut mapped = Map::with_capacity(option_ids.len());
        for (opt_id, &prob) in option_ids.iter().zip(decision.probabilities.iter()) {
            mapped.insert(opt_id.clone(), json!(prob));
        }
        let best_idx = best(&decision.probabilities);
        let confidence = decision.probabilities[best_idx];

        match q_type {
            "choice" => {
                answers.insert(
                    qid.clone(),
                    json!({
                        "type": "choice",
                        "choice": option_ids[best_idx],
                        "probabilities": Value::Object(mapped),
                        "confidence": confidence,
                    }),
                );
            }
            "score" => {
                let legend = legend.ok_or_else(|| {
                    CompetitorError::request_failed(format!(
                        "{qid:?}: score question has no legend"
                    ))
                })?;
                let score = neumaier_sum(
                    decision
                        .probabilities
                        .iter()
                        .enumerate()
                        .map(|(level, &p)| level as f64 * p),
                );
                answers.insert(
                    qid.clone(),
                    json!({
                        "type": "score",
                        "score": score,
                        "legend": Value::Object(legend),
                        "probabilities": Value::Object(mapped),
                        "confidence": confidence,
                    }),
                );
            }
            "noul" => {
                // Sidepull orders noul labels [true, false], so p[0] is P(true).
                answers.insert(
                    qid.clone(),
                    json!({
                        "type": "noul",
                        "noul": decision.probabilities[0],
                    }),
                );
            }
            other => {
                return Err(CompetitorError::config(format!(
                    "unsupported question type {other:?}"
                )));
            }
        }

        let (sequence, position_index) = match mode {
            So1Mode::Packed => (0, index),
            So1Mode::Separate => (index, 0),
        };
        let summary = &call.readouts[sequence][position_index];
        let full_logits = &call.scores[sequence][position_index];
        if full_logits.len() != call.label_ids.len() {
            return Err(CompetitorError::request_failed(format!(
                "{qid:?}: call.scores[{sequence}][{position_index}] width {} != label_ids width {}",
                full_logits.len(),
                call.label_ids.len()
            )));
        }
        let coverage =
            per_question_coverage(full_logits, option_ids.len(), summary.allowed_label_mass)?;

        let mut token_mapping = Map::with_capacity(option_ids.len());
        for (&letter, &label_id) in letters
            .iter()
            .zip(call.label_ids.iter())
            .take(option_ids.len())
        {
            token_mapping.insert(letter.to_string(), json!(label_id));
        }

        diagnostics.insert(
            qid.clone(),
            json!({
                "raw_label_logits": decision.raw_scores,
                "logit_semantics": SO1_LOGIT_SEMANTICS,
                "logit_note": SO1_LOGIT_NOTE,
                "probability_semantics": SO1_PROBABILITY_SEMANTICS,
                "token_mapping": Value::Object(token_mapping),
                "coverage": coverage,
                "full_vocabulary_argmax": summary.full_vocabulary_argmax,
                "confidence_formula": "max_probability_v1",
                "confidence_note": SO1_CONFIDENCE_NOTE,
                "prompt_note": SO1_PROMPT_NOTE,
                "so1_mode": mode.as_str(),
                "prompt_tokens": call.prompt_tokens[sequence],
                "readout_position": call.positions[sequence][position_index],
                "sequence_index": sequence,
                "decode_ms": call.decode_ms[sequence],
                "cache_cleared": true,
                "generated_tokens": 0,
            }),
        );
    }

    let mut input_tokens = 0u64;
    for &tok in &call.prompt_tokens {
        input_tokens = input_tokens
            .checked_add(tok)
            .ok_or_else(|| CompetitorError::config("so1 prompt_tokens overflow"))?;
    }
    Ok((answers, diagnostics, input_tokens))
}

fn validate_so1_recorded_questions(
    recorded_questions: &Value,
    expected: &[So1Choice],
) -> Result<()> {
    let items = recorded_questions.as_array().ok_or_else(|| {
        CompetitorError::request_failed("recorded SO1 questions must be an array")
    })?;
    if items.len() != expected.len() {
        return Err(CompetitorError::request_failed(format!(
            "recorded SO1 questions length {} != expected {}",
            items.len(),
            expected.len()
        )));
    }
    for (idx, (item, exp)) in items.iter().zip(expected.iter()).enumerate() {
        let obj = item.as_object().ok_or_else(|| {
            CompetitorError::request_failed(format!(
                "recorded SO1 questions[{idx}] must be a JSON object"
            ))
        })?;
        if obj.len() != 2 {
            return Err(CompetitorError::request_failed(format!(
                "recorded SO1 questions[{idx}] must contain only question and options"
            )));
        }
        let q_text = obj.get("question").and_then(Value::as_str).ok_or_else(|| {
            CompetitorError::request_failed(format!(
                "recorded SO1 questions[{idx}] missing string question"
            ))
        })?;
        let opts_arr = obj
            .get("options")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                CompetitorError::request_failed(format!(
                    "recorded SO1 questions[{idx}] missing options array"
                ))
            })?;
        let mut opts = Vec::with_capacity(opts_arr.len());
        for (opt_idx, opt) in opts_arr.iter().enumerate() {
            let s = opt.as_str().ok_or_else(|| {
                CompetitorError::request_failed(format!(
                    "recorded SO1 questions[{idx}].options[{opt_idx}] must be a string"
                ))
            })?;
            opts.push(s.to_owned());
        }
        if q_text != exp.question || opts != exp.options {
            return Err(CompetitorError::request_failed(format!(
                "recorded SO1 questions[{idx}] does not match mapped suite question"
            )));
        }
    }
    Ok(())
}

/// Options for `sidepull bench competitor-so1-import`.
#[derive(Clone, Debug)]
pub struct CompetitorSo1ImportOptions {
    pub suites: Vec<PathBuf>,
    pub responses: PathBuf,
    pub mode: So1Mode,
    pub out: PathBuf,
    pub reference: Option<PathBuf>,
    pub provenance: Option<PathBuf>,
}

/// Import recorded SO1 `decisions` + `call` JSONL rows (in either `separate` or
/// `packed` layout, handling narrower-than-case label sets), map answers and
/// diagnostics, score against frozen suites, and write `run.json`,
/// `observations.jsonl`, `summary.json`, and `so1-extras.json`.
pub fn run_competitor_so1_import(options: &CompetitorSo1ImportOptions) -> Result<Value> {
    if options.suites.is_empty() {
        return Err(CompetitorError::config(
            "at least one --suites path is required",
        ));
    }
    let suites = load_suites(&options.suites)?;
    let recorded = index_recorded_rows(&options.responses)?;
    ensure_all_suite_cases_present(&suites, &recorded, &options.responses)?;
    let provenance = match &options.provenance {
        Some(p) => Some(read_strict_json_file(p)?),
        None => None,
    };
    let ref_cal = reference_calibration(options.reference.as_deref())?;

    create_dir_exclusive(&options.out)?;
    let observations_path = options.out.join("observations.jsonl");
    let total_cases: usize = suites.iter().map(|s| s.cases.len()).sum();
    let total_questions: usize = suites
        .iter()
        .flat_map(|s| s.cases.iter())
        .map(|c| c.targets.len())
        .sum();

    let mut manifest = Map::new();
    manifest.insert("state".to_owned(), Value::String("running".to_owned()));
    manifest.insert("competitor".to_owned(), Value::String("so1".to_owned()));
    manifest.insert(
        "competitor_name".to_owned(),
        Value::String("Open Alternative to Jev".to_owned()),
    );
    manifest.insert(
        "repository".to_owned(),
        Value::String("https://github.com/ikermoel/open-alternative-jev".to_owned()),
    );
    manifest.insert(
        "mode".to_owned(),
        Value::String(options.mode.as_str().to_owned()),
    );
    manifest.insert(
        "responses_source".to_owned(),
        Value::String(options.responses.display().to_string()),
    );
    manifest.insert(
        "transport".to_owned(),
        Value::String(
            "offline recorded responses import (external Python so1/transformers and so1_probe.cpp boundary)"
                .to_owned(),
        ),
    );
    manifest.insert("started_unix".to_owned(), json!(unix_now()));
    manifest.insert(
        "suites".to_owned(),
        Value::Array(suite_manifest_entries(&suites)),
    );
    manifest.insert("cases".to_owned(), json!(total_cases));
    manifest.insert("questions".to_owned(), json!(total_questions));
    if let Some(prov) = provenance {
        manifest.insert("weights_provenance".to_owned(), prov);
    }
    write_json_pretty(
        &options.out.join("run.json"),
        &Value::Object(manifest.clone()),
    )?;

    let mut outcomes: Vec<SuiteOutcome> = Vec::new();
    let mut rankings: Vec<SuiteRankOutcome> = Vec::new();
    let mut errors: Vec<Value> = Vec::new();
    let mut latencies: Vec<f64> = Vec::new();
    let mut input_tokens = 0u64;
    let mut narrower_label_sets = 0usize;
    let mut index = 0usize;

    for suite in &suites {
        for case in &suite.cases {
            let row = &recorded[&(suite.slug.clone(), case.name.clone())];
            if let Some(row_mode) = row.get("mode").and_then(Value::as_str)
                && row_mode != options.mode.as_str()
            {
                return Err(CompetitorError::config(format!(
                    "recorded row ({:?}, {:?}) has mode {row_mode:?} but --mode is {:?}",
                    suite.slug,
                    case.name,
                    options.mode.as_str()
                )));
            }
            let state_rendered = render(
                case.request.get("state").unwrap_or(&Value::Null),
                "state",
                false,
            )?;
            let questions_map = require_case_questions(case)?;
            let mut so1_questions = Vec::with_capacity(questions_map.len());
            for q in questions_map.values() {
                so1_questions.push(so1_question(q)?);
            }
            let elapsed_ms = row
                .get("latency_ms")
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite() && *v >= 0.0)
                .or_else(|| {
                    row.get("call")
                        .and_then(|c| c.get("helper_total_ms"))
                        .and_then(Value::as_f64)
                        .filter(|v| v.is_finite() && *v >= 0.0)
                })
                .unwrap_or(0.0);

            let mapped_result = if row.get("status").and_then(Value::as_str) == Some("error") {
                let err_msg = row
                    .get("error")
                    .and_then(Value::as_str)
                    .unwrap_or("recorded error")
                    .to_owned();
                Err(err_msg)
            } else {
                let parsed: Result<(Vec<So1Decision>, So1Call)> = (|| {
                    if let Some(archived_request) = row.get("request") {
                        validate_archived_request(case, archived_request)?;
                        let archived_questions = archived_request
                            .get("questions")
                            .and_then(Value::as_object)
                            .ok_or_else(|| {
                                CompetitorError::request_failed(
                                    "recorded request missing questions object",
                                )
                            })?;
                        if !archived_questions.keys().eq(questions_map.keys()) {
                            return Err(CompetitorError::request_failed(
                                "recorded request.questions key order does not match suite case",
                            ));
                        }
                    }
                    if let Some(recorded_qs) = row.get("questions") {
                        validate_so1_recorded_questions(recorded_qs, &so1_questions)?;
                    }
                    let dec_val = row.get("decisions").ok_or_else(|| {
                        CompetitorError::request_failed("recorded SO1 row missing decisions")
                    })?;
                    let call_val = row.get("call").ok_or_else(|| {
                        CompetitorError::request_failed("recorded SO1 row missing call")
                    })?;
                    if !dec_val
                        .as_array()
                        .is_some_and(|items| items.iter().all(Value::is_object))
                    {
                        return Err(CompetitorError::request_failed(
                            "invalid SO1 decisions: expected array of JSON objects",
                        ));
                    }
                    let Some(call_obj) = call_val.as_object() else {
                        return Err(CompetitorError::request_failed(
                            "invalid SO1 call: expected JSON object",
                        ));
                    };
                    if !call_obj
                        .get("readouts")
                        .and_then(Value::as_array)
                        .is_some_and(|outer| {
                            outer.iter().all(|inner| {
                                inner
                                    .as_array()
                                    .is_some_and(|rows| rows.iter().all(Value::is_object))
                            })
                        })
                    {
                        return Err(CompetitorError::request_failed(
                            "invalid SO1 call: readouts must contain JSON objects",
                        ));
                    }
                    let decisions: Vec<So1Decision> = serde_json::from_value(dec_val.clone())
                        .map_err(|err| {
                            CompetitorError::request_failed(format!("invalid SO1 decisions: {err}"))
                        })?;
                    let call: So1Call =
                        serde_json::from_value(call_val.clone()).map_err(|err| {
                            CompetitorError::request_failed(format!("invalid SO1 call: {err}"))
                        })?;
                    Ok((decisions, call))
                })();
                match parsed {
                    Err(err) => Err(format!("RequestFailed: {err}")),
                    Ok((decisions, call)) => {
                        match map_so1_answers(case, &decisions, &call, options.mode) {
                            Ok((answers, diagnostics, case_tokens)) => {
                                let case_narrower = so1_questions
                                    .iter()
                                    .filter(|q| call.label_ids.len() > q.options.len())
                                    .count();
                                Ok((answers, diagnostics, case_tokens, case_narrower))
                            }
                            Err(err) => Err(format!("RequestFailed: {err}")),
                        }
                    }
                }
            };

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
            record.insert("request".to_owned(), case.request.clone());
            record.insert(
                "so1_request".to_owned(),
                json!({
                    "mode": options.mode.as_str(),
                    "state": state_rendered,
                    "questions": so1_questions,
                }),
            );
            record.insert("latency_ms".to_owned(), json!(elapsed_ms));
            index += 1;

            match mapped_result {
                Err(failure) => {
                    record.insert("status".to_owned(), Value::String("error".to_owned()));
                    record.insert("error".to_owned(), Value::String(failure.clone()));
                    errors.push(json!({
                        "suite": suite.slug,
                        "case": case.name,
                        "difficulty": case.difficulty,
                        "questions": case.targets.len(),
                        "error": failure,
                    }));
                }
                Ok((answers, diagnostics, case_tokens, case_narrower)) => {
                    latencies.push(elapsed_ms);
                    input_tokens = input_tokens
                        .checked_add(case_tokens)
                        .ok_or_else(|| CompetitorError::config("input_tokens overflow"))?;
                    narrower_label_sets += case_narrower;

                    let mut case_outcomes = Vec::with_capacity(case.targets.len());
                    for target in &case.targets {
                        let ans = answers.get(&target.qid).ok_or_else(|| {
                            CompetitorError::config(format!(
                                "missing mapped answer for {:?}",
                                target.qid
                            ))
                        })?;
                        case_outcomes.push(score_answer(&suite.slug, case, target, ans)?);
                    }
                    let mut case_rankings = Vec::with_capacity(case.rankings.len());
                    for ranking in &case.rankings {
                        case_rankings.push(score_ranking(&suite.slug, case, ranking, &answers)?);
                    }
                    let outcome_rows: Vec<Value> =
                        case_outcomes.iter().map(SuiteOutcome::as_row).collect();
                    let ranking_rows: Vec<Value> =
                        case_rankings.iter().map(SuiteRankOutcome::as_row).collect();
                    outcomes.extend(case_outcomes);
                    rankings.extend(case_rankings);

                    record.insert("status".to_owned(), Value::String("ok".to_owned()));
                    record.insert(
                        "response".to_owned(),
                        json!({
                            "model": "so1-on-unridden-llama-cpp",
                            "answers": Value::Object(answers),
                            "usage": {
                                "input_tokens": case_tokens,
                                "output_tokens": 0,
                            },
                            "diagnostics": Value::Object(diagnostics),
                        }),
                    );
                    record.insert("outcomes".to_owned(), Value::Array(outcome_rows));
                    record.insert("rankings".to_owned(), Value::Array(ranking_rows));
                }
            }
            append_jsonl(&observations_path, &Value::Object(record))?;
        }
        println!("SUITE_COMPLETE {}", suite.slug);
    }

    let summary = build_suite_summary(
        &suites,
        &outcomes,
        &rankings,
        &errors,
        &latencies,
        0,
        input_tokens,
    )?;
    write_json_pretty(&options.out.join("summary.json"), &summary)?;

    let correct_count = outcomes.iter().filter(|o| o.correct).count();
    let confidences: Vec<f64> = outcomes.iter().map(|o| o.confidence).collect();
    let was_correct: Vec<bool> = outcomes.iter().map(|o| o.correct).collect();

    let extras = json!({
        "mode": options.mode.as_str(),
        "input_tokens": input_tokens,
        "narrower_than_case_label_sets": narrower_label_sets,
        "answered": {
            "questions_posed": total_questions,
            "questions_scored": outcomes.len(),
            "questions_unanswered": total_questions.saturating_sub(outcomes.len()),
            "accuracy_scored_only": (!outcomes.is_empty()).then(|| correct_count as f64 / outcomes.len() as f64),
            "accuracy_unanswered_counted_wrong": (total_questions > 0).then(|| correct_count as f64 / total_questions as f64),
            "note": "summary.json scores only the questions so1 answered, the convention run_usecase_suites uses. accuracy_unanswered_counted_wrong is the strict figure over every question the suites pose.",
        },
        "calibration_max_probability": calibration_block(&confidences, &was_correct),
        "calibration_unridden_reference": ref_cal,
        "brier": brier_block(&outcomes),
        "probability_semantics": SO1_PROBABILITY_SEMANTICS,
        "confidence_note": SO1_CONFIDENCE_NOTE,
        "prompt_note": SO1_PROMPT_NOTE,
        "latency_note": SO1_LATENCY_NOTE,
    });
    write_json_pretty(&options.out.join("so1-extras.json"), &extras)?;

    manifest.insert("state".to_owned(), Value::String("complete".to_owned()));
    manifest.insert("errored_cases".to_owned(), json!(errors.len()));
    manifest.insert("input_tokens".to_owned(), json!(input_tokens));
    manifest.insert("finished_unix".to_owned(), json!(unix_now()));
    write_json_pretty(&options.out.join("run.json"), &Value::Object(manifest))?;

    let acc = summary["overall"]["accuracy"].as_f64();
    println!(
        "SO1_RUN_COMPLETE mode={} questions={} accuracy={} errored_cases={}",
        options.mode.as_str(),
        outcomes.len(),
        format_accuracy_4dp(acc),
        errors.len()
    );
    Ok(json!({
        "summary": summary,
        "extras": extras,
    }))
}
