//! Two-stage structured micro-deliberation over `/v2` state snapshots.
//!
//! Faithful Rust port of `unridden/api/snapshots/deliberation.py`, implementing:
//!
//! 1. **Zero-token discrete decomposition (`discrete_two_stage`):**
//!    Evaluates Stage-1 anchor/prerequisite questions plus bounded auxiliary
//!    `Choice` sub-questions (`output_tokens == 0`) against the warm context
//!    snapshot, checks cross-question structural consistency and margin, compiles
//!    a deterministic Stage-1 summary when needed, appends it via `state_eval`
//!    (`save_result_snapshot = true`), and evaluates only the dependent/flagged
//!    Stage-2 questions from the resulting snapshot (with automatic fallback to
//!    context-branch instructions when a model template returns
//!    `followup_unsupported`).
//! 2. **Bounded Micro-Rider thought prefix (`micro_rider`):**
//!    Runs `/v2/rider` for at most `K` (`1..=32`, typically `8..16`) greedy tokens
//!    from the warm context snapshot to produce a compact extraction scratchpad,
//!    then evaluates `/v2/decisions` (`output_tokens == 0` on the decision readout)
//!    conditioned on that scratchpad.

use crate::{
    GEMMA,
    compiler::{clean, render},
    gate::{
        ChoiceQuestion, GateAnswer, GateError, GateQuestion, NoulQuestion, OrderedMap,
        ScoreQuestion,
    },
    semif::parse_strict_json,
    snapshots::Snapshots,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::HashSet, fmt, future::Future, time::Instant};

/// Chat-template control tokens stripped from deliberation notes and rejected in inputs.
pub const CONTROL_TOKENS: &[&str] = &[
    "<|turn>",
    "<turn|>",
    "<|channel>",
    "<channel|>",
    "<|thought>",
    "<thought|>",
];

/// Synthetic auxiliary Choice question ID for days 1..15.
pub const AUX_DAY_LOW_ID: &str = "_aux_day_1_15";
/// Synthetic auxiliary Choice question ID for days 16..31.
pub const AUX_DAY_HIGH_ID: &str = "_aux_day_16_31";
/// Synthetic auxiliary Choice question ID for passage rerank candidate competition.
pub const AUX_BEST_CANDIDATE_ID: &str = "_aux_best_candidate";

/// Minimum allowed `rider_max_tokens` for `micro_rider` deliberation.
pub const MIN_RIDER_MAX_TOKENS: u64 = 1;
/// Maximum allowed `rider_max_tokens` for `micro_rider` deliberation.
pub const MAX_RIDER_MAX_TOKENS: u64 = 32;
/// Default `rider_max_tokens` for `micro_rider` deliberation.
pub const DEFAULT_RIDER_MAX_TOKENS: u64 = 16;

const CALENDAR_ONLY_IDS: &[&str] = &["month", "day_tens", "day_unit", "year"];
const RELATIVE_ONLY_IDS: &[&str] = &["week_offset", "anchor", "offset_unit", "offset_count"];
const BLOCK_STRUCTURE_TRIGGER_IDS: &[&str] = &[
    "block_type",
    "line_1_type",
    "block_a_type",
    "block_r_type",
    "join_1_2",
];

/// Error returned by deliberation validation, planning, or backend execution.
#[derive(Debug)]
pub enum DeliberationError {
    Invalid(String),
    FollowupUnsupported(String),
    Backend(String),
}

impl DeliberationError {
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid(message.into())
    }

    pub fn followup_unsupported(message: impl Into<String>) -> Self {
        Self::FollowupUnsupported(message.into())
    }

    pub fn backend(message: impl Into<String>) -> Self {
        Self::Backend(message.into())
    }
}

impl fmt::Display for DeliberationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) => f.write_str(message),
            Self::FollowupUnsupported(message) => {
                write!(f, "followup_unsupported: {message}")
            }
            Self::Backend(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for DeliberationError {}

impl From<GateError> for DeliberationError {
    fn from(err: GateError) -> Self {
        Self::Invalid(err.to_string())
    }
}

impl From<crate::Error> for DeliberationError {
    fn from(err: crate::Error) -> Self {
        if err.code == "followup_unsupported" {
            Self::FollowupUnsupported(err.message)
        } else if err.status == 422 {
            Self::Invalid(err.to_string())
        } else {
            Self::Backend(err.to_string())
        }
    }
}

pub type Result<T> = std::result::Result<T, DeliberationError>;

/// Deliberation strategy mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeliberationMode {
    SinglePass,
    DiscreteTwoStage,
    MicroRider,
}

impl DeliberationMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SinglePass => "single_pass",
            Self::DiscreteTwoStage => "discrete_two_stage",
            Self::MicroRider => "micro_rider",
        }
    }
}

impl fmt::Display for DeliberationMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// How Stage-2 questions receive the Stage-1 verification note or micro-rider scratchpad.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContinuationMode {
    StateEvalChild,
    ContextInstructions,
}

impl ContinuationMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StateEvalChild => "state_eval_child",
            Self::ContextInstructions => "context_instructions",
        }
    }
}

impl fmt::Display for ContinuationMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Detected question-schema family for deterministic Stage-1/Stage-2 decomposition.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeliberationFamily {
    DateSpan,
    BlockStructure,
    PassageSearch,
    General,
}

impl DeliberationFamily {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DateSpan => "date_span",
            Self::BlockStructure => "block_structure",
            Self::PassageSearch => "passage_search",
            Self::General => "general",
        }
    }
}

impl fmt::Display for DeliberationFamily {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Parent snapshot relationship for `/v2` branch requests.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SnapshotRelationship {
    Followup,
    ReplaceQuestion,
}

/// Reference to a parent snapshot in a `/v2` request.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SnapshotRef {
    pub id: String,
    pub relationship: SnapshotRelationship,
}

/// Readout depth specification for `/v2/decisions`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Readout {
    pub completed_blocks: u64,
}

/// Readout depth and optional vector exports for `/v2/state-evaluations`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StateReadout {
    pub completed_blocks: u64,
    #[serde(default)]
    pub export: Vec<String>,
    #[serde(default)]
    pub top_logits: u64,
}

/// Typed `/v2/decisions` request emitted by the deliberation runner.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V2DecisionRequest {
    #[serde(default = "default_model")]
    pub model: String,
    pub snapshot: SnapshotRef,
    pub questions: OrderedMap<GateQuestion>,
    pub readout: Readout,
    #[serde(default)]
    pub save_result_snapshot: bool,
}

/// Typed `/v2/state-evaluations` request emitted by the deliberation runner.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StateEvaluationRequest {
    #[serde(default = "default_model")]
    pub model: String,
    pub snapshot: SnapshotRef,
    pub prompt: String,
    pub readout: StateReadout,
    #[serde(default)]
    pub save_result_snapshot: bool,
}

/// Typed `/v2/rider` request emitted by `micro_rider` deliberation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RiderRequest {
    #[serde(default = "default_model")]
    pub model: String,
    pub snapshot: SnapshotRef,
    pub prompt: String,
    pub max_tokens: u64,
    #[serde(default)]
    pub top_logits: u64,
}

/// Non-generative token usage on `/v2/decisions` (`output_tokens` pinned to `0`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionUsage {
    pub input_tokens: u64,
    #[serde(default)]
    pub output_tokens: u64,
}

/// Lower vs upper block token counts for snapshot branch execution.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlockTokens {
    pub lower: u64,
    pub upper: u64,
}

/// Snapshot restore, promotion, and inference timing breakdown in milliseconds.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SnapshotTiming {
    pub restore_ms: f64,
    pub promotion_ms: f64,
    pub inference_ms: f64,
}

/// Promotion action reported on `/v2/decisions`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Promotion {
    Performed,
    Reused,
    None,
}

/// Readout source reported on `/v2/decisions` responses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SnapshotReadoutSource {
    #[serde(rename = "final_30")]
    Final30,
    #[serde(rename = "full")]
    Full,
    #[serde(rename = "tuned_lens_18")]
    TunedLens18,
    #[serde(rename = "cascade_fallback_30")]
    CascadeFallback30,
}

/// Per-request snapshot accounting block matching `unridden/api/snapshots/schema.py::SnapshotUsage`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SnapshotUsage {
    pub requested_parent: String,
    pub effective_parent: String,
    pub promotion: Promotion,
    pub profile: String,
    pub suffix_tokens: OrderedMap<u64>,
    pub block_tokens: BlockTokens,
    pub reused_prefix_tokens: u64,
    pub restored_bytes: u64,
    pub timing: SnapshotTiming,
    #[serde(default)]
    pub readout_source: Option<OrderedMap<SnapshotReadoutSource>>,
    #[serde(default)]
    pub child: Option<OrderedMap<String>>,
}

/// Typed `/v2/decisions` response matching `unridden/api/snapshots/schema.py::V2DecisionResponse`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V2DecisionResponse {
    pub model: String,
    pub answers: OrderedMap<GateAnswer>,
    pub usage: DecisionUsage,
    pub snapshot_usage: SnapshotUsage,
}

impl V2DecisionResponse {
    /// Enforce non-generative output contract and strict numeric/structural validity.
    pub fn validate(&self) -> Result<()> {
        if self.model != GEMMA {
            return Err(DeliberationError::invalid(format!(
                "unexpected response model {:?}; expected {:?}",
                self.model, GEMMA
            )));
        }
        if self.usage.output_tokens != 0 {
            return Err(DeliberationError::invalid(
                "decision response violated non-generation contract (output_tokens != 0)",
            ));
        }
        if self.snapshot_usage.requested_parent.is_empty()
            || self.snapshot_usage.effective_parent.is_empty()
            || self.snapshot_usage.profile.is_empty()
        {
            return Err(DeliberationError::invalid(
                "snapshot_usage parent and profile identifiers must be non-empty",
            ));
        }
        for (qid, &count) in self.snapshot_usage.suffix_tokens.iter() {
            if qid.is_empty() || count < 1 {
                return Err(DeliberationError::invalid(
                    "each question must contribute at least one suffix token",
                ));
            }
        }
        let timing = &self.snapshot_usage.timing;
        for (name, val) in [
            ("restore_ms", timing.restore_ms),
            ("promotion_ms", timing.promotion_ms),
            ("inference_ms", timing.inference_ms),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(DeliberationError::invalid(format!(
                    "snapshot timing {name} must be finite and >= 0.0"
                )));
            }
        }
        for (qid, ans) in self.answers.iter() {
            validate_answer(qid, ans)?;
        }
        Ok(())
    }
}

/// Minimal outcome returned by `DeliberationBackend::state_eval`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StateEvaluationOutcome {
    pub child: Option<String>,
}

/// Minimal outcome returned by `DeliberationBackend::ride`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RiderOutcome {
    pub text: String,
    pub output_tokens: u64,
}

fn default_model() -> String {
    GEMMA.to_owned()
}

fn default_mode() -> DeliberationMode {
    DeliberationMode::DiscreteTwoStage
}

fn default_continuation() -> ContinuationMode {
    ContinuationMode::StateEvalChild
}

fn default_rider_max_tokens() -> u64 {
    DEFAULT_RIDER_MAX_TOKENS
}

fn default_owner() -> String {
    "anonymous".to_owned()
}

/// Configuration for `run_two_stage_deliberation`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeliberationConfig {
    pub context_snapshot_id: String,
    pub readout_blocks: u64,
    #[serde(default = "default_mode")]
    pub mode: DeliberationMode,
    #[serde(default = "default_continuation")]
    pub continuation: ContinuationMode,
    #[serde(default = "default_rider_max_tokens")]
    pub rider_max_tokens: u64,
    #[serde(default = "default_owner")]
    pub owner: String,
}

impl DeliberationConfig {
    pub fn new(context_snapshot_id: impl Into<String>, readout_blocks: u64) -> Self {
        Self {
            context_snapshot_id: context_snapshot_id.into(),
            readout_blocks,
            mode: default_mode(),
            continuation: default_continuation(),
            rider_max_tokens: default_rider_max_tokens(),
            owner: default_owner(),
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.context_snapshot_id.is_empty() {
            return Err(DeliberationError::invalid(
                "context_snapshot_id must be non-empty",
            ));
        }
        if !(1..=256).contains(&self.readout_blocks) {
            return Err(DeliberationError::invalid(
                "readout_blocks must be between 1 and 256",
            ));
        }
        if !(MIN_RIDER_MAX_TOKENS..=MAX_RIDER_MAX_TOKENS).contains(&self.rider_max_tokens) {
            return Err(DeliberationError::invalid(
                "rider_max_tokens must be between 1 and 32",
            ));
        }
        if self.owner.is_empty() {
            return Err(DeliberationError::invalid("owner must be non-empty"));
        }
        Ok(())
    }

    pub fn from_json_str(text: &str) -> Result<Self> {
        let value = parse_strict_json(text).map_err(DeliberationError::invalid)?;
        if !value.is_object() {
            return Err(DeliberationError::invalid(
                "invalid deliberation config: expected JSON object",
            ));
        }
        let cfg: Self = serde_json::from_value(value).map_err(|err| {
            DeliberationError::invalid(format!("invalid deliberation config: {err}"))
        })?;
        cfg.validate()?;
        Ok(cfg)
    }
}

/// Accounting and audit record for a two-stage or micro-rider decision.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeliberationStepUsage {
    pub mode: DeliberationMode,
    #[serde(default)]
    pub continuation: Option<ContinuationMode>,
    pub triggered_stage2: bool,
    pub stage1_question_ids: Vec<String>,
    #[serde(default)]
    pub auxiliary_question_ids: Vec<String>,
    #[serde(default)]
    pub stage2_question_ids: Vec<String>,
    #[serde(default)]
    pub deliberation_note: String,
    #[serde(default)]
    pub state_eval_snapshot_id: Option<String>,
    #[serde(default)]
    pub decision_output_tokens: u64,
    #[serde(default)]
    pub rider_generated_tokens: u64,
    #[serde(default)]
    pub stage1_ms: f64,
    #[serde(default)]
    pub state_eval_ms: f64,
    #[serde(default)]
    pub stage2_ms: f64,
    #[serde(default)]
    pub total_ms: f64,
}

impl DeliberationStepUsage {
    pub fn validate(&self) -> Result<()> {
        if self.decision_output_tokens != 0 {
            return Err(DeliberationError::invalid(
                "decision_output_tokens must be 0",
            ));
        }
        if self.mode != DeliberationMode::MicroRider && self.rider_generated_tokens != 0 {
            return Err(DeliberationError::invalid(
                "rider_generated_tokens must be 0 outside micro_rider mode",
            ));
        }
        for (name, val) in [
            ("stage1_ms", self.stage1_ms),
            ("state_eval_ms", self.state_eval_ms),
            ("stage2_ms", self.stage2_ms),
            ("total_ms", self.total_ms),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(DeliberationError::invalid(format!(
                    "{name} must be finite and >= 0.0"
                )));
            }
        }
        Ok(())
    }
}

/// Combined `/v2/decisions` response and deliberation audit metadata.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeliberationResult {
    pub response: V2DecisionResponse,
    pub deliberation: DeliberationStepUsage,
}

impl DeliberationResult {
    pub fn validate(&self) -> Result<()> {
        self.response.validate()?;
        self.deliberation.validate()?;
        Ok(())
    }

    pub fn from_json_str(text: &str) -> Result<Self> {
        let value = parse_strict_json(text).map_err(DeliberationError::invalid)?;
        let Some(obj) = value.as_object() else {
            return Err(DeliberationError::invalid(
                "invalid deliberation result: expected JSON object",
            ));
        };
        let Some(resp) = obj.get("response").and_then(Value::as_object) else {
            return Err(DeliberationError::invalid(
                "invalid deliberation result: response must be a JSON object",
            ));
        };
        if !resp.get("usage").is_some_and(Value::is_object) {
            return Err(DeliberationError::invalid(
                "invalid deliberation result: response.usage must be a JSON object",
            ));
        }
        let Some(su) = resp.get("snapshot_usage").and_then(Value::as_object) else {
            return Err(DeliberationError::invalid(
                "invalid deliberation result: response.snapshot_usage must be a JSON object",
            ));
        };
        if !su.get("block_tokens").is_some_and(Value::is_object)
            || !su.get("timing").is_some_and(Value::is_object)
        {
            return Err(DeliberationError::invalid(
                "invalid deliberation result: block_tokens and timing must be JSON objects",
            ));
        }
        if !obj.get("deliberation").is_some_and(Value::is_object) {
            return Err(DeliberationError::invalid(
                "invalid deliberation result: deliberation must be a JSON object",
            ));
        }
        let result: Self = serde_json::from_value(value).map_err(|err| {
            DeliberationError::invalid(format!("invalid deliberation result: {err}"))
        })?;
        result.validate()?;
        Ok(result)
    }

    pub fn to_json_pretty(&self) -> Result<String> {
        self.validate()?;
        serde_json::to_string_pretty(self).map_err(|err| {
            DeliberationError::invalid(format!("failed to serialize DeliberationResult: {err}"))
        })
    }
}

/// Deterministic Stage-1 / Stage-2 question plan for a decision request.
#[derive(Clone, Debug, PartialEq)]
pub struct TwoStagePlan {
    pub family: DeliberationFamily,
    pub stage1_questions: OrderedMap<GateQuestion>,
    pub auxiliary_questions: OrderedMap<GateQuestion>,
}

/// Async backend boundary for executing two-stage deliberation against live or fake snapshot services.
pub trait DeliberationBackend {
    fn decide(
        &self,
        request: V2DecisionRequest,
    ) -> impl Future<Output = Result<V2DecisionResponse>> + Send;

    fn state_eval(
        &self,
        request: StateEvaluationRequest,
    ) -> impl Future<Output = Result<StateEvaluationOutcome>> + Send;

    fn ride(&self, request: RiderRequest) -> impl Future<Output = Result<RiderOutcome>> + Send;

    fn delete(&self, snapshot_id: &str) -> impl Future<Output = Result<()>> + Send;
}

impl DeliberationBackend for Snapshots {
    async fn decide(&self, request: V2DecisionRequest) -> Result<V2DecisionResponse> {
        let body = serde_json::to_value(&request).map_err(|err| {
            DeliberationError::invalid(format!("failed to serialize decision request: {err}"))
        })?;
        let raw = self.decide(body).await?;
        if !raw.is_object() {
            return Err(DeliberationError::backend(
                "snapshot backend returned non-object decision response",
            ));
        }
        let parsed: V2DecisionResponse = serde_json::from_value(raw).map_err(|err| {
            DeliberationError::backend(format!(
                "snapshot backend returned unexpected decision response: {err}"
            ))
        })?;
        parsed.validate()?;
        Ok(parsed)
    }

    async fn state_eval(&self, request: StateEvaluationRequest) -> Result<StateEvaluationOutcome> {
        let body = serde_json::to_value(&request).map_err(|err| {
            DeliberationError::invalid(format!("failed to serialize state_eval request: {err}"))
        })?;
        let raw = self.state_eval(body).await?;
        let child = raw.get("child").and_then(Value::as_str).map(str::to_owned);
        Ok(StateEvaluationOutcome { child })
    }

    async fn ride(&self, request: RiderRequest) -> Result<RiderOutcome> {
        let body = serde_json::to_value(&request).map_err(|err| {
            DeliberationError::invalid(format!("failed to serialize rider request: {err}"))
        })?;
        let raw = self.ride(body).await?;
        let text = raw
            .get("text")
            .and_then(Value::as_str)
            .ok_or_else(|| DeliberationError::backend("rider response missing string text field"))?
            .to_owned();
        let output_tokens = raw
            .get("usage")
            .and_then(|u| u.get("output_tokens"))
            .and_then(Value::as_u64)
            .ok_or_else(|| {
                DeliberationError::backend("rider response missing usage.output_tokens")
            })?;
        Ok(RiderOutcome {
            text,
            output_tokens,
        })
    }

    async fn delete(&self, snapshot_id: &str) -> Result<()> {
        let _ = self.delete(snapshot_id).await?;
        Ok(())
    }
}

fn validate_answer(qid: &str, answer: &GateAnswer) -> Result<()> {
    match answer {
        GateAnswer::Choice(ans) => {
            if ans.choice.is_empty() {
                return Err(DeliberationError::invalid(format!(
                    "choice answer for {qid:?} has empty choice"
                )));
            }
            if !ans.confidence.is_finite() || !(0.0..=1.0).contains(&ans.confidence) {
                return Err(DeliberationError::invalid(format!(
                    "choice answer confidence for {qid:?} must be finite in [0.0, 1.0]"
                )));
            }
            for (_, &p) in ans.probabilities.iter() {
                if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                    return Err(DeliberationError::invalid(format!(
                        "choice answer probabilities for {qid:?} must be finite in [0.0, 1.0]"
                    )));
                }
            }
        }
        GateAnswer::Score(ans) => {
            if !ans.score.is_finite() || !ans.confidence.is_finite() {
                return Err(DeliberationError::invalid(format!(
                    "score answer for {qid:?} contains non-finite values"
                )));
            }
            if !(0.0..=1.0).contains(&ans.confidence) {
                return Err(DeliberationError::invalid(format!(
                    "score answer confidence for {qid:?} must be in [0.0, 1.0]"
                )));
            }
            for (_, &p) in ans.probabilities.iter() {
                if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                    return Err(DeliberationError::invalid(format!(
                        "score answer probabilities for {qid:?} must be finite in [0.0, 1.0]"
                    )));
                }
            }
        }
        GateAnswer::Noul(ans) => {
            if !ans.noul.is_finite() || !(0.0..=1.0).contains(&ans.noul) {
                return Err(DeliberationError::invalid(format!(
                    "noul answer for {qid:?} must be finite in [0.0, 1.0]"
                )));
            }
        }
    }
    Ok(())
}

/// Strictly validate a question map against wire bounds, Entry types, and control tokens.
pub fn validate_questions(questions: &OrderedMap<GateQuestion>) -> Result<()> {
    if questions.is_empty() || questions.len() > 32 {
        return Err(DeliberationError::invalid(
            "questions must contain between 1 and 32 items",
        ));
    }
    for (qid, question) in questions.iter() {
        if qid.is_empty() {
            return Err(DeliberationError::invalid("question ids must be non-empty"));
        }
        clean(qid)?;
        question.validate()?;
        let instr = question_instructions(question).unwrap_or(&Value::Null);
        render(instr, &format!("questions.{qid}.instructions"), true)?;
        match question {
            GateQuestion::Choice(q) => {
                for (opt, desc) in q.criteria.iter() {
                    clean(opt)?;
                    render(desc, &format!("questions.{qid}.criteria.{opt}"), true)?;
                }
            }
            GateQuestion::Score(q) => {
                for (idx, desc) in q.criteria.iter().enumerate() {
                    render(desc, &format!("questions.{qid}.criteria.{idx}"), false)?;
                }
            }
            GateQuestion::Noul(q) => {
                if let Some(criteria) = &q.criteria {
                    if let Some(t) = &criteria.true_desc {
                        render(t, &format!("questions.{qid}.criteria.true"), true)?;
                    }
                    if let Some(f) = &criteria.false_desc {
                        render(f, &format!("questions.{qid}.criteria.false"), true)?;
                    }
                }
            }
        }
    }
    Ok(())
}

fn is_python_line_break(ch: char) -> bool {
    matches!(
        ch,
        '\n' | '\r'
            | '\u{000B}'
            | '\u{000C}'
            | '\u{001C}'
            | '\u{001D}'
            | '\u{001E}'
            | '\u{0085}'
            | '\u{2028}'
            | '\u{2029}'
    )
}

pub(crate) fn python_splitlines(text: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let bytes = text.as_bytes();
    let mut line_start = 0usize;
    let mut chars = text.char_indices();
    while let Some((idx, ch)) = chars.next() {
        if is_python_line_break(ch) {
            lines.push(&text[line_start..idx]);
            let mut next_start = idx + ch.len_utf8();
            if ch == '\r' && bytes.get(next_start) == Some(&b'\n') {
                let _ = chars.next();
                next_start += 1;
            }
            line_start = next_start;
        }
    }
    if line_start < text.len() {
        lines.push(&text[line_start..]);
    }
    lines
}

pub(crate) fn is_python_whitespace(ch: char) -> bool {
    ch.is_whitespace() || matches!(ch, '\u{001C}'..='\u{001F}')
}

pub(crate) fn trim_python_whitespace(text: &str) -> &str {
    text.trim_matches(is_python_whitespace)
}

fn split_python_whitespace(text: &str) -> impl Iterator<Item = &str> {
    text.split(is_python_whitespace)
        .filter(|part| !part.is_empty())
}

/// Strip chat-template control tokens and normalize whitespace.
pub fn sanitize_deliberation_note(text: &str) -> String {
    let mut cleaned = text.to_owned();
    for token in CONTROL_TOKENS {
        cleaned = cleaned.replace(token, " ");
    }
    let lines: Vec<String> = python_splitlines(&cleaned)
        .into_iter()
        .map(|line| split_python_whitespace(line).collect::<Vec<_>>().join(" "))
        .filter(|line| !line.is_empty())
        .collect();
    let compact = lines.join("\n");
    let trimmed = trim_python_whitespace(&compact);
    if trimmed.is_empty() {
        "No additional intermediate notes.".to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn question_instructions(question: &GateQuestion) -> Option<&Value> {
    match question {
        GateQuestion::Choice(q) => q.instructions.as_ref(),
        GateQuestion::Score(q) => q.instructions.as_ref(),
        GateQuestion::Noul(q) => q.instructions.as_ref(),
    }
}

fn render_instructions(entry: Option<&Value>) -> String {
    match entry {
        None | Some(Value::Null) => String::new(),
        Some(v) => render(v, "instructions", true).unwrap_or_else(|_| match v {
            Value::String(s) => s.clone(),
            _ => v.to_string(),
        }),
    }
}

fn extract_target_description(questions: &OrderedMap<GateQuestion>) -> String {
    for qid in ["mode", "day_tens", "day_unit", "month"] {
        let Some(question) = questions.get(qid) else {
            continue;
        };
        let rendered = render_instructions(question_instructions(question));
        if !rendered.is_empty()
            && let Some(last_line) = python_splitlines(&rendered)
                .into_iter()
                .map(trim_python_whitespace)
                .rfind(|line| !line.is_empty())
        {
            return last_line.to_owned();
        }
    }
    "Identify the exact target date expression written in the state.".to_owned()
}

fn month_num(month: &str) -> Option<u32> {
    match month {
        "january" => Some(1),
        "february" => Some(2),
        "march" => Some(3),
        "april" => Some(4),
        "may" => Some(5),
        "june" => Some(6),
        "july" => Some(7),
        "august" => Some(8),
        "september" => Some(9),
        "october" => Some(10),
        "november" => Some(11),
        "december" => Some(12),
        _ => None,
    }
}

fn build_auxiliary_date_questions(
    questions: &OrderedMap<GateQuestion>,
) -> OrderedMap<GateQuestion> {
    if !questions.contains_key("day_tens") && !questions.contains_key("day_unit") {
        return OrderedMap::new();
    }
    let target_hint = extract_target_description(questions);
    let base_rule = "Report the literal day-of-month number only if the target date expression \
itself writes an explicit calendar day of the month (and its day/month \
order is not unrecoverably ambiguous). If the record states a date \
convention (such as DD/MM/YYYY or MM/DD/YYYY), follow that stated \
day/month/year order.";

    let mut low_criteria = OrderedMap::with_capacity(16);
    for day in 1..=15 {
        low_criteria.insert(
            format!("d{day}"),
            Value::String(format!(
                "The target expression explicitly writes day {day} (or {day:02}) of the month"
            )),
        );
    }
    low_criteria.insert(
        "not_1_15".to_owned(),
        Value::String(
            "The day of the month is 16 to 31, not stated in the target expression, or ambiguous"
                .to_owned(),
        ),
    );

    let mut high_criteria = OrderedMap::with_capacity(17);
    for day in 16..=31 {
        high_criteria.insert(
            format!("d{day}"),
            Value::String(format!(
                "The target expression explicitly writes day {day} of the month"
            )),
        );
    }
    high_criteria.insert(
        "not_16_31".to_owned(),
        Value::String(
            "The day of the month is 1 to 15, not stated in the target expression, or ambiguous"
                .to_owned(),
        ),
    );

    let mut aux = OrderedMap::with_capacity(2);
    aux.insert(
        AUX_DAY_LOW_ID.to_owned(),
        GateQuestion::Choice(ChoiceQuestion {
            instructions: Some(json!([
                base_rule,
                target_hint,
                "Which day number between 1 and 15 is written in the target date expression?"
            ])),
            criteria: low_criteria,
        }),
    );
    aux.insert(
        AUX_DAY_HIGH_ID.to_owned(),
        GateQuestion::Choice(ChoiceQuestion {
            instructions: Some(json!([
                base_rule,
                target_hint,
                "Which day number between 16 and 31 is written in the target date expression?"
            ])),
            criteria: high_criteria,
        }),
    );
    aux
}

fn build_auxiliary_passage_questions(
    questions: &OrderedMap<GateQuestion>,
) -> OrderedMap<GateQuestion> {
    if questions.contains_key("best_candidate") {
        return OrderedMap::new();
    }
    let cand_ids: Vec<&str> = questions
        .keys()
        .filter(|qid| qid.starts_with("cand_p"))
        .collect();
    if cand_ids.len() < 2 {
        return OrderedMap::new();
    }
    let query_text = question_instructions(&questions[cand_ids[0]])
        .and_then(Value::as_object)
        .and_then(|obj| obj.get("query"))
        .and_then(Value::as_str)
        .unwrap_or("");

    let mut criteria = OrderedMap::with_capacity(cand_ids.len() + 1);
    for qid in &cand_ids {
        let pid = qid.strip_prefix("cand_").unwrap_or(qid);
        criteria.insert(
            pid.to_owned(),
            Value::String(format!(
                "Candidate passage {pid} directly states the fact the query asks for"
            )),
        );
    }
    criteria.insert(
        "none".to_owned(),
        Value::String("No candidate passage states the fact the query asks for".to_owned()),
    );

    let instructions = json!({
        "task": "Select the single candidate passage that directly states the fact the query asks for.",
        "query": if query_text.is_empty() {
            "Answer the query using the candidate passages."
        } else {
            query_text
        },
        "rule": "Select none when no candidate passage directly states the requested fact.",
    });

    let mut aux = OrderedMap::with_capacity(1);
    aux.insert(
        AUX_BEST_CANDIDATE_ID.to_owned(),
        GateQuestion::Choice(ChoiceQuestion {
            instructions: Some(instructions),
            criteria,
        }),
    );
    aux
}

/// Classify the request schema and build the Stage-1 + auxiliary question set.
pub fn plan_two_stage_questions(questions: &OrderedMap<GateQuestion>) -> TwoStagePlan {
    let qids: HashSet<&str> = questions.keys().collect();
    if qids.contains("mode")
        || qids.contains("day_tens")
        || qids.contains("day_unit")
        || qids.contains("week_offset")
    {
        return TwoStagePlan {
            family: DeliberationFamily::DateSpan,
            stage1_questions: questions.clone(),
            auxiliary_questions: build_auxiliary_date_questions(questions),
        };
    }
    if BLOCK_STRUCTURE_TRIGGER_IDS
        .iter()
        .any(|key| qids.contains(key))
    {
        return TwoStagePlan {
            family: DeliberationFamily::BlockStructure,
            stage1_questions: questions.clone(),
            auxiliary_questions: OrderedMap::new(),
        };
    }
    if qids.contains("contains_answer")
        || qids.contains("answer_line")
        || qids.iter().any(|qid| qid.starts_with("cand_p"))
    {
        return TwoStagePlan {
            family: DeliberationFamily::PassageSearch,
            stage1_questions: questions.clone(),
            auxiliary_questions: build_auxiliary_passage_questions(questions),
        };
    }
    TwoStagePlan {
        family: DeliberationFamily::General,
        stage1_questions: questions.clone(),
        auxiliary_questions: OrderedMap::new(),
    }
}

fn choice_val<'a>(answers: &'a OrderedMap<GateAnswer>, qid: &str) -> Option<&'a str> {
    match answers.get(qid) {
        Some(GateAnswer::Choice(ans)) => Some(ans.choice.as_str()),
        _ => None,
    }
}

fn choice_conf(answers: &OrderedMap<GateAnswer>, qid: &str) -> f64 {
    match answers.get(qid) {
        Some(GateAnswer::Choice(ans)) => ans.confidence,
        _ => 0.0,
    }
}

fn noul_prob(answers: &OrderedMap<GateAnswer>, qid: &str) -> Option<f64> {
    match answers.get(qid) {
        Some(GateAnswer::Noul(ans)) => Some(ans.noul),
        _ => None,
    }
}

fn score_argmax<'a>(answers: &'a OrderedMap<GateAnswer>, qid: &str) -> Option<&'a str> {
    let Some(GateAnswer::Score(ans)) = answers.get(qid) else {
        return None;
    };
    let mut best_entry: Option<(&'a str, f64)> = None;
    for (key, &prob) in ans.probabilities.iter() {
        match best_entry {
            None => best_entry = Some((key, prob)),
            Some((_, best_prob)) if prob > best_prob => best_entry = Some((key, prob)),
            _ => {}
        }
    }
    best_entry.map(|(key, _)| key)
}

fn resolve_auxiliary_day(
    auxiliary_answers: &OrderedMap<GateAnswer>,
) -> Option<(u32, &'static str, String, f64)> {
    let low_choice = choice_val(auxiliary_answers, AUX_DAY_LOW_ID).unwrap_or("not_1_15");
    let high_choice = choice_val(auxiliary_answers, AUX_DAY_HIGH_ID).unwrap_or("not_16_31");
    let low_conf = choice_conf(auxiliary_answers, AUX_DAY_LOW_ID);
    let high_conf = choice_conf(auxiliary_answers, AUX_DAY_HIGH_ID);

    let (day, conf) = if low_choice != "not_1_15"
        && let Some(rest) = low_choice.strip_prefix('d')
        && (high_choice == "not_16_31" || low_conf >= high_conf)
    {
        let parsed = rest.parse::<u32>().ok()?;
        (parsed, low_conf)
    } else if high_choice != "not_16_31"
        && let Some(rest) = high_choice.strip_prefix('d')
    {
        let parsed = rest.parse::<u32>().ok()?;
        (parsed, high_conf)
    } else {
        return None;
    };

    if !(1..=31).contains(&day) {
        return None;
    }
    let tens = match day {
        1..=9 => "d1_9",
        10..=19 => "d10_19",
        20..=29 => "d20_29",
        _ => "d30_31",
    };
    let unit = format!("u{}", day % 10);
    Some((day, tens, unit, conf))
}

fn push_flag(flagged: &mut Vec<String>, questions: &OrderedMap<GateQuestion>, qid: &str) {
    if questions.contains_key(qid) && !flagged.iter().any(|existing| existing == qid) {
        flagged.push(qid.to_owned());
    }
}

/// Identify Stage-2 questions needing re-evaluation and compile the Stage-1 note.
///
/// Returns `(stage2_question_ids, deliberation_note)`. If Stage 1 is already
/// mutually consistent, `stage2_question_ids` is empty and Stage 2 is skipped.
pub fn select_stage2_and_compile_summary(
    plan: &TwoStagePlan,
    questions: &OrderedMap<GateQuestion>,
    stage1_answers: &OrderedMap<GateAnswer>,
    auxiliary_answers: &OrderedMap<GateAnswer>,
) -> (Vec<String>, String) {
    let mut flagged: Vec<String> = Vec::new();
    let mut notes: Vec<String> = Vec::new();

    match plan.family {
        DeliberationFamily::DateSpan => {
            let mode = choice_val(stage1_answers, "mode");
            let month = choice_val(stage1_answers, "month");
            let day_tens = choice_val(stage1_answers, "day_tens");
            let day_unit = choice_val(stage1_answers, "day_unit");
            let year = choice_val(stage1_answers, "year");
            let weekday = choice_val(stage1_answers, "weekday");
            let week_offset = choice_val(stage1_answers, "week_offset");
            let anchor = choice_val(stage1_answers, "anchor");

            let conv_rec = noul_prob(stage1_answers, "convention_recoverable");
            let conv_stated = noul_prob(stage1_answers, "convention_stated");
            let rejects_nearest = noul_prob(stage1_answers, "rejects_nearest_occurrence");
            let weekday_named = noul_prob(stage1_answers, "weekday_named");
            let part_of_day = noul_prob(stage1_answers, "part_of_day_named");
            let review_urg = score_argmax(stage1_answers, "review_urgency");

            // 1. Unrecoverable numeric date convention -> mode=ambiguous_review,
            //    month/day_tens/day_unit=not_stated.
            if conv_rec.is_some_and(|p| p < 0.5) {
                let urgency_clause = match review_urg {
                    Some(u) => format!(" and review_urgency is {u}"),
                    None => String::new(),
                };
                notes.push(format!(
                    "Stage-1 verification: convention_recoverable is false{urgency_clause}\
. Because the record does not supply enough information to decide \
which leading number is the day vs the month, the date expression \
cannot be read without missing information: mode must be \
'ambiguous_review', and month, day_tens, and day_unit must be \
'not_stated' (only year is stated if unambiguous)."
                ));
                if mode != Some("ambiguous_review") {
                    push_flag(&mut flagged, questions, "mode");
                }
                for qid in ["month", "day_tens", "day_unit"] {
                    if choice_val(stage1_answers, qid) != Some("not_stated") {
                        push_flag(&mut flagged, questions, qid);
                    }
                }
                return (flagged, sanitize_deliberation_note(&notes.join("\n")));
            }

            // 2. Check if Stage-1 `mode` was misclassified as `ambiguous_review`.
            let mut effective_mode = mode;
            if mode == Some("ambiguous_review") {
                if let Some(m) = month
                    && m != "not_stated"
                    && year == Some("not_stated")
                {
                    effective_mode = Some("absolute_partial");
                    notes.push(format!(
                        "Stage-1 verification: month is explicitly written as '{m}' \
while year is 'not_stated' (missing year, not an unreadable \
format). A specific calendar date with month and day written \
but missing the year has mode='absolute_partial' and 2 written \
components (month and day)."
                    ));
                    push_flag(&mut flagged, questions, "mode");
                } else if week_offset.is_some_and(|w| w != "not_applicable")
                    || rejects_nearest.is_some_and(|p| p >= 0.5)
                {
                    effective_mode = Some("relative_weekday");
                    let wo = week_offset.unwrap_or("None");
                    notes.push(format!(
                        "Stage-1 verification: week_offset is '{wo}' and \
rejects_nearest_occurrence is true (the sender explicitly names \
a weekday and specifies the occurrence after the nearest one, \
such as 'not this Friday, the Friday after that one'). Therefore \
mode is 'relative_weekday', weekday is the named weekday in the \
expression, and anchor is 'today'."
                    ));
                    push_flag(&mut flagged, questions, "mode");
                } else if part_of_day.is_some_and(|p| p >= 0.5)
                    && weekday_named.is_some_and(|p| p < 0.5)
                    && month == Some("not_stated")
                    && year == Some("not_stated")
                {
                    effective_mode = Some("relative_offset");
                    notes.push(
                        "Stage-1 verification: the caller named a relative day offset \
(such as 'tomorrow morning', which is 1 day from today) without \
naming a weekday or calendar month/year. Therefore mode is \
'relative_offset', anchor is 'today', offset_unit is 'days', and \
offset_count is 'c1'."
                            .to_owned(),
                    );
                    for qid in ["mode", "anchor", "offset_unit", "offset_count"] {
                        push_flag(&mut flagged, questions, qid);
                    }
                }
            }

            // 3. Relative weekday / relative offset / absolute date consistency rules.
            if effective_mode == Some("relative_weekday") {
                notes.push(
                    "Stage-1 verification: mode is 'relative_weekday' (a relative weekday \
expression such as 'next Thursday' or 'the Friday after that one'). \
Do not copy calendar month, day, or year from message headers or \
sending timestamps: month, day_tens, day_unit, and year in the target \
expression are 'not_stated'. The relative weekday counts from \
anchor='today'."
                        .to_owned(),
                );
                for qid in CALENDAR_ONLY_IDS {
                    if questions.contains_key(qid)
                        && choice_val(stage1_answers, qid) != Some("not_stated")
                    {
                        push_flag(&mut flagged, questions, qid);
                    }
                }
                if anchor == Some("not_applicable") {
                    push_flag(&mut flagged, questions, "anchor");
                }
                if rejects_nearest.is_some_and(|p| p >= 0.5) && weekday == Some("not_stated") {
                    notes.push(
                        "Stage-1 verification: rejects_nearest_occurrence is true \
(the sender explicitly names a weekday and rules out its nearest \
occurrence); report that named weekday for 'weekday' rather than \
'not_stated'."
                            .to_owned(),
                    );
                    push_flag(&mut flagged, questions, "weekday");
                }
            } else if effective_mode == Some("relative_offset") {
                notes.push(
                    "Stage-1 verification: mode is 'relative_offset' (an expression \
anchored to a reference point or period boundary, such as 'tomorrow' \
or 'end of last quarter'). Do not resolve a relative offset into a \
calendar month, day, or year, and do not copy a memo/header date: \
month, day_tens, day_unit, and year are 'not_stated'."
                        .to_owned(),
                );
                for qid in CALENDAR_ONLY_IDS {
                    if questions.contains_key(qid)
                        && choice_val(stage1_answers, qid) != Some("not_stated")
                    {
                        push_flag(&mut flagged, questions, qid);
                    }
                }
            } else if let Some(abs_mode @ ("absolute_full" | "absolute_partial")) = effective_mode {
                for qid in RELATIVE_ONLY_IDS {
                    if questions.contains_key(qid)
                        && choice_val(stage1_answers, qid) != Some("not_applicable")
                    {
                        push_flag(&mut flagged, questions, qid);
                        notes.push(format!(
                            "Stage-1 verification: mode is '{abs_mode}' (an \
explicit calendar date, not a relative offset). Therefore \
relative fields (week_offset, anchor, offset_unit, \
offset_count) must be 'not_applicable'."
                        ));
                    }
                }
                if abs_mode == "absolute_full"
                    && weekday.is_some_and(|w| w != "not_stated")
                    && questions.contains_key("time_of_day_stated")
                    && !questions.contains_key("time_window_stated")
                {
                    notes.push(
                        "Stage-1 verification: for weekday, report a weekday name ONLY if \
the weekday word (Monday..Sunday) is literally written in the \
target expression; do not compute a weekday from a numeric \
YYYY-MM-DD date."
                            .to_owned(),
                    );
                    push_flag(&mut flagged, questions, "weekday");
                }

                // Check literal day-of-month auxiliary probes when calendar date is present.
                let aux_day = resolve_auxiliary_day(auxiliary_answers);
                if let Some((mut day_num, mut exp_tens, mut exp_unit, day_conf)) = aux_day.clone() {
                    if conv_stated.is_some_and(|p| p >= 0.5)
                        && let Some(m_num) = month.and_then(month_num)
                        && day_num == m_num
                        && let Some(du) = day_unit
                        && let Some(digit_str) = du.strip_prefix('u')
                        && du != "u0"
                        && du != exp_unit
                        && let Ok(parsed_day) = digit_str.parse::<u32>()
                    {
                        day_num = parsed_day;
                        exp_tens = "d1_9";
                        exp_unit = du.to_owned();
                    }
                    if day_conf >= 0.55 {
                        if questions.contains_key("day_tens") && day_tens != Some(exp_tens) {
                            push_flag(&mut flagged, questions, "day_tens");
                        }
                        if questions.contains_key("day_unit") && day_unit != Some(exp_unit.as_str())
                        {
                            push_flag(&mut flagged, questions, "day_unit");
                        }
                        if flagged.iter().any(|k| k == "day_tens" || k == "day_unit") {
                            let band_desc = match exp_tens {
                                "d1_9" => "1 to 9",
                                "d10_19" => "10 to 19",
                                "d20_29" => "20 to 29",
                                _ => "30 or 31",
                            };
                            notes.push(format!(
                                "Stage-1 day extraction: the target date expression \
writes day {day_num} of the month. Day {day_num} falls \
in ten-day band '{exp_tens}' ({band_desc}) and has \
final digit '{exp_unit}' ({}).",
                                day_num % 10
                            ));
                        }
                    }
                }

                // Check components_written consistency against stated month/day/year.
                if questions.contains_key("components_written") {
                    let has_month = month.is_some_and(|m| m != "not_stated");
                    let has_day = day_tens.is_some_and(|d| d != "not_stated")
                        || aux_day.as_ref().is_some_and(|a| a.3 >= 0.55);
                    let has_year = year.is_some_and(|y| y != "not_stated");
                    let mut expected_count =
                        usize::from(has_month) + usize::from(has_day) + usize::from(has_year);
                    if abs_mode == "absolute_full" {
                        expected_count = 3;
                    } else if abs_mode == "absolute_partial" && expected_count < 2 {
                        expected_count = 2;
                    }
                    let expected_str = expected_count.to_string();
                    let comp_argmax = score_argmax(stage1_answers, "components_written");
                    if comp_argmax != Some(expected_str.as_str()) {
                        push_flag(&mut flagged, questions, "components_written");
                        notes.push(format!(
                            "Stage-1 component count: the target date expression \
explicitly writes {expected_count} of the 3 calendar \
components (month, day, year), so components_written is \
{expected_count}."
                        ));
                    }
                }
            }

            if conv_stated.is_some_and(|p| p >= 0.5)
                && flagged.iter().any(|k| k == "day_tens" || k == "day_unit")
            {
                notes.push(
                    "Stage-1 verification: convention_stated is true; use the ledger's \
stated day/month/year order when reading the day of the month."
                        .to_owned(),
                );
            }
        }
        DeliberationFamily::BlockStructure => {
            let block_type = choice_val(stage1_answers, "block_type");
            let line_1_type = choice_val(stage1_answers, "line_1_type");
            let callout_kind = choice_val(stage1_answers, "callout_kind");
            let heading_level = choice_val(stage1_answers, "heading_level");
            let ordered_steps = noul_prob(stage1_answers, "ordered_steps");
            let block_r_type = choice_val(stage1_answers, "block_r_type");
            let block_s_type = choice_val(stage1_answers, "block_s_type");

            if block_type == Some("table_row") {
                if heading_level.is_some_and(|h| h != "not_applicable") {
                    push_flag(&mut flagged, questions, "heading_level");
                }
                if callout_kind.is_some_and(|c| c != "not_applicable") {
                    push_flag(&mut flagged, questions, "callout_kind");
                }
                if !flagged.is_empty() {
                    notes.push(
                        "Stage-1 verification: block_type is 'table_row' (a markdown/pipe \
table row, not a heading or callout). Therefore heading_level is \
'not_applicable' and callout_kind is 'not_applicable'."
                            .to_owned(),
                    );
                }
            } else if block_type == Some("callout_admonition") {
                if ordered_steps.is_some_and(|p| p >= 0.5) {
                    push_flag(&mut flagged, questions, "ordered_steps");
                    let ck = callout_kind.unwrap_or("None");
                    notes.push(format!(
                        "Stage-1 verification: block_type is 'callout_admonition' \
(callout_kind='{ck}'). A prose callout paragraph \
without numbered step items has ordered_steps=false."
                    ));
                }
            } else if block_type == Some("section_heading") {
                if ordered_steps.is_some_and(|p| p >= 0.5) {
                    push_flag(&mut flagged, questions, "ordered_steps");
                }
                if heading_level.is_some() && choice_conf(stage1_answers, "heading_level") < 0.75 {
                    push_flag(&mut flagged, questions, "heading_level");
                }
                if !flagged.is_empty() {
                    notes.push(
                        "Stage-1 verification: block_type is 'section_heading' (a single \
numbered section heading line such as '2.3.1 ...', not an ordered \
list of steps). Count the dot-separated section numbers to \
determine heading_level (e.g. X.Y.Z with three numbers is h3), \
and ordered_steps is false."
                            .to_owned(),
                    );
                }
            }

            if let Some(l1 @ ("heading" | "section_heading")) = line_1_type {
                let join_1_2 = noul_prob(stage1_answers, "join_1_2");
                if join_1_2.is_some_and(|p| p >= 0.5) {
                    push_flag(&mut flagged, questions, "join_1_2");
                    notes.push(format!(
                        "Stage-1 verification: line_1_type is '{l1}'. A \
standalone section heading line must remain separate from the \
body sentence on line 2, so join_1_2 is false."
                    ));
                }
            }

            if block_r_type == Some("ordered_list") && block_s_type == Some("ordered_list") {
                let both_num = noul_prob(stage1_answers, "both_numbered");
                if both_num.is_some_and(|p| p < 0.5) {
                    push_flag(&mut flagged, questions, "both_numbered");
                    notes.push(
                        "Stage-1 verification: block_r_type is 'ordered_list' and \
block_s_type is 'ordered_list'. Because both blocks use \
numbered list items, both_numbered is true."
                            .to_owned(),
                    );
                }
            }
        }
        DeliberationFamily::PassageSearch => {
            let answer_line = choice_val(stage1_answers, "answer_line");
            let best_cand = choice_val(stage1_answers, "best_candidate");
            let aux_best = choice_val(auxiliary_answers, AUX_BEST_CANDIDATE_ID);
            let aux_conf = choice_conf(auxiliary_answers, AUX_BEST_CANDIDATE_ID);
            let contains_prob = noul_prob(stage1_answers, "contains_answer");

            let cand_ids: Vec<&str> = questions
                .keys()
                .filter(|qid| qid.starts_with("cand_p"))
                .collect();
            let pos_cands: Vec<&str> = cand_ids
                .iter()
                .copied()
                .filter(|qid| noul_prob(stage1_answers, qid).unwrap_or(0.0) >= 0.5)
                .collect();

            if let Some(bc) = best_cand {
                let expected_contains = bc != "none";
                if contains_prob.is_some_and(|p| (p >= 0.5) != expected_contains) {
                    push_flag(&mut flagged, questions, "contains_answer");
                }
                if bc != "none" {
                    let target_qid = format!("cand_{bc}");
                    if questions.contains_key(&target_qid)
                        && !pos_cands.contains(&target_qid.as_str())
                    {
                        push_flag(&mut flagged, questions, &target_qid);
                    }
                }
                if !flagged.is_empty() {
                    let tail = if bc != "none" {
                        format!(
                            "Because candidate '{bc}' states the fact the query asks for, \
cand_{bc} is true and contains_answer is true."
                        )
                    } else {
                        "Because no candidate states the fact, contains_answer is false.".to_owned()
                    };
                    notes.push(format!(
                        "Stage-1 verification: best_candidate resolved to '{bc}'. {tail}"
                    ));
                }
            } else if let Some(al) = answer_line {
                let expected_contains = al != "none";
                if contains_prob.is_some_and(|p| (p >= 0.5) != expected_contains) {
                    push_flag(&mut flagged, questions, "contains_answer");
                    let tail = if expected_contains {
                        format!(
                            "Because line '{al}' in the document directly answers the query, \
contains_answer is true."
                        )
                    } else {
                        "Because answer_line is 'none', contains_answer is false.".to_owned()
                    };
                    notes.push(format!(
                        "Stage-1 verification: answer_line resolved to '{al}'. {tail}"
                    ));
                }
            } else if !cand_ids.is_empty() {
                if pos_cands.len() == 1 {
                    let only_qid = pos_cands[0];
                    let only_pid = only_qid.strip_prefix("cand_").unwrap_or(only_qid);
                    if contains_prob.is_some_and(|p| p < 0.5) {
                        push_flag(&mut flagged, questions, "contains_answer");
                        notes.push(format!(
                            "Stage-1 verification: candidate passage '{only_pid}' \
({only_qid}=true) directly states the fact the query \
asks for; therefore contains_answer for the retrieved set \
is true."
                        ));
                    }
                } else if pos_cands.len() > 1
                    && let Some(chosen_pid) = aux_best
                    && chosen_pid != "none"
                    && aux_conf >= 0.60
                {
                    let winner_qid = format!("cand_{chosen_pid}");
                    for qid in &pos_cands {
                        if *qid != winner_qid {
                            push_flag(&mut flagged, questions, qid);
                        }
                    }
                    notes.push(format!(
                        "Stage-1 verification: when comparing all candidate passages \
jointly against the query, only candidate '{chosen_pid}' \
directly states the exact fact requested; other candidates \
mention related topics or different conditions/tiers and do not \
state the requested fact (so only {winner_qid} is true)."
                    ));
                } else if pos_cands.is_empty()
                    && let Some(chosen_pid) = aux_best
                    && chosen_pid != "none"
                    && aux_conf >= 0.75
                {
                    let winner_qid = format!("cand_{chosen_pid}");
                    push_flag(&mut flagged, questions, &winner_qid);
                    if contains_prob.is_some_and(|p| p < 0.5) {
                        push_flag(&mut flagged, questions, "contains_answer");
                    }
                    notes.push(format!(
                        "Stage-1 verification: joint candidate comparison identified \
candidate '{chosen_pid}' (confidence {aux_conf:.2}) as directly \
stating the requested fact; verify {winner_qid} and \
contains_answer."
                    ));
                }
            }
        }
        DeliberationFamily::General => {}
    }

    let note = if flagged.is_empty() {
        String::new()
    } else {
        sanitize_deliberation_note(&notes.join("\n"))
    };
    (flagged, note)
}

/// Build a compact prompt for bounded `/v2/rider` (`max_tokens: 1..=32`).
pub fn build_micro_rider_prompt(questions: &OrderedMap<GateQuestion>) -> String {
    let plan = plan_two_stage_questions(questions);
    if plan.family == DeliberationFamily::DateSpan {
        let target = extract_target_description(questions);
        return format!(
            "{target} Quote the exact date phrase from the state and write its \
mode, month, day number, and year in one short line."
        );
    }
    if plan.family == DeliberationFamily::PassageSearch {
        for question in questions.values() {
            if let Some(Value::Object(obj)) = question_instructions(question)
                && let Some(query) = obj.get("query")
            {
                let query_str = match query {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                return format!(
                    "Query: {query_str}\n\
Name the exact candidate id or line id (or none) that states \
this fact in one short line."
                );
            }
        }
    }
    "State the key intermediate fact from the state needed to answer the \
questions in one short line."
        .to_owned()
}

/// Return a copy of `questions` with sanitized `note` appended to instructions.
pub fn augment_questions_with_note(
    questions: &OrderedMap<GateQuestion>,
    note: &str,
) -> OrderedMap<GateQuestion> {
    let clean_note = sanitize_deliberation_note(note);
    let mut augmented = OrderedMap::with_capacity(questions.len());
    for (qid, question) in questions.iter() {
        let new_instructions = match question_instructions(question) {
            None | Some(Value::Null) => Value::String(clean_note.clone()),
            Some(Value::String(s)) => Value::String(format!("{s}\n\n{clean_note}")),
            Some(Value::Array(items)) => {
                let mut next = items.clone();
                next.push(Value::String(clean_note.clone()));
                Value::Array(next)
            }
            Some(Value::Object(map)) => {
                let mut copied = map.clone();
                copied.insert(
                    "stage1_verification".to_owned(),
                    Value::String(clean_note.clone()),
                );
                Value::Object(copied)
            }
            Some(_) => Value::String(clean_note.clone()),
        };

        let cloned = match question {
            GateQuestion::Choice(q) => GateQuestion::Choice(ChoiceQuestion {
                instructions: Some(new_instructions),
                criteria: q.criteria.clone(),
            }),
            GateQuestion::Noul(q) => GateQuestion::Noul(NoulQuestion {
                instructions: Some(new_instructions),
                criteria: q.criteria.clone(),
            }),
            GateQuestion::Score(q) => GateQuestion::Score(ScoreQuestion {
                instructions: Some(new_instructions),
                criteria: q.criteria.clone(),
            }),
        };
        augmented.insert(qid.to_owned(), cloned);
    }
    augmented
}

fn followup_ref(snapshot_id: &str) -> SnapshotRef {
    SnapshotRef {
        id: snapshot_id.to_owned(),
        relationship: SnapshotRelationship::Followup,
    }
}

async fn run_stage2_with_fallback<B: DeliberationBackend>(
    backend: &B,
    config: &DeliberationConfig,
    stage2_questions: &OrderedMap<GateQuestion>,
    note: &str,
    child_id: Option<&str>,
) -> Result<(V2DecisionResponse, ContinuationMode)> {
    let mut effective_cont = config.continuation;
    let response = if effective_cont == ContinuationMode::StateEvalChild
        && let Some(cid) = child_id
    {
        let attempt = backend
            .decide(V2DecisionRequest {
                model: GEMMA.to_owned(),
                snapshot: followup_ref(cid),
                questions: stage2_questions.clone(),
                readout: Readout {
                    completed_blocks: config.readout_blocks,
                },
                save_result_snapshot: false,
            })
            .await;
        match attempt {
            Ok(resp) => resp,
            Err(DeliberationError::FollowupUnsupported(_)) => {
                effective_cont = ContinuationMode::ContextInstructions;
                backend
                    .decide(V2DecisionRequest {
                        model: GEMMA.to_owned(),
                        snapshot: followup_ref(&config.context_snapshot_id),
                        questions: augment_questions_with_note(stage2_questions, note),
                        readout: Readout {
                            completed_blocks: config.readout_blocks,
                        },
                        save_result_snapshot: false,
                    })
                    .await?
            }
            Err(err) => return Err(err),
        }
    } else {
        effective_cont = ContinuationMode::ContextInstructions;
        backend
            .decide(V2DecisionRequest {
                model: GEMMA.to_owned(),
                snapshot: followup_ref(&config.context_snapshot_id),
                questions: augment_questions_with_note(stage2_questions, note),
                readout: Readout {
                    completed_blocks: config.readout_blocks,
                },
                save_result_snapshot: false,
            })
            .await?
    };
    response.validate()?;
    Ok((response, effective_cont))
}

/// Execute single-pass, discrete two-stage, or bounded micro-rider deliberation.
pub async fn run_two_stage_deliberation<B: DeliberationBackend>(
    backend: &B,
    questions: &OrderedMap<GateQuestion>,
    config: &DeliberationConfig,
) -> Result<DeliberationResult> {
    config.validate()?;
    validate_questions(questions)?;

    let started = Instant::now();
    let question_ids: Vec<String> = questions.keys().map(str::to_owned).collect();

    if config.mode == DeliberationMode::SinglePass {
        let t0 = Instant::now();
        let response = backend
            .decide(V2DecisionRequest {
                model: GEMMA.to_owned(),
                snapshot: followup_ref(&config.context_snapshot_id),
                questions: questions.clone(),
                readout: Readout {
                    completed_blocks: config.readout_blocks,
                },
                save_result_snapshot: false,
            })
            .await?;
        response.validate()?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        return Ok(DeliberationResult {
            response,
            deliberation: DeliberationStepUsage {
                mode: DeliberationMode::SinglePass,
                continuation: None,
                triggered_stage2: false,
                stage1_question_ids: question_ids,
                auxiliary_question_ids: Vec::new(),
                stage2_question_ids: Vec::new(),
                deliberation_note: String::new(),
                state_eval_snapshot_id: None,
                decision_output_tokens: 0,
                rider_generated_tokens: 0,
                stage1_ms: elapsed_ms,
                state_eval_ms: 0.0,
                stage2_ms: 0.0,
                total_ms: elapsed_ms,
            },
        });
    }

    if config.mode == DeliberationMode::MicroRider {
        let t0 = Instant::now();
        let rider_prompt = build_micro_rider_prompt(questions);
        let rider_resp = backend
            .ride(RiderRequest {
                model: GEMMA.to_owned(),
                snapshot: followup_ref(&config.context_snapshot_id),
                prompt: rider_prompt,
                max_tokens: config.rider_max_tokens,
                top_logits: 0,
            })
            .await?;
        if rider_resp.output_tokens > config.rider_max_tokens {
            return Err(DeliberationError::backend(format!(
                "rider generated {} tokens, exceeding budget {}",
                rider_resp.output_tokens, config.rider_max_tokens
            )));
        }
        let stage1_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let note =
            sanitize_deliberation_note(&format!("Intermediate scratchpad: {}", rider_resp.text));

        let mut state_eval_ms = 0.0;
        let mut child_id: Option<String> = None;
        if config.continuation == ContinuationMode::StateEvalChild {
            let t_se = Instant::now();
            let se_resp = backend
                .state_eval(StateEvaluationRequest {
                    model: GEMMA.to_owned(),
                    snapshot: followup_ref(&config.context_snapshot_id),
                    prompt: note.clone(),
                    readout: StateReadout {
                        completed_blocks: config.readout_blocks,
                        export: Vec::new(),
                        top_logits: 0,
                    },
                    save_result_snapshot: true,
                })
                .await?;
            state_eval_ms = t_se.elapsed().as_secs_f64() * 1000.0;
            child_id = se_resp.child;
        }

        let t_s2 = Instant::now();
        let s2_outcome =
            run_stage2_with_fallback(backend, config, questions, &note, child_id.as_deref()).await;
        if let Some(cid) = child_id.as_deref() {
            let delete_res = backend.delete(cid).await;
            if s2_outcome.is_ok() {
                delete_res?;
            }
        }
        let (s2_resp, effective_cont) = s2_outcome?;
        let stage2_ms = t_s2.elapsed().as_secs_f64() * 1000.0;
        let total_ms = started.elapsed().as_secs_f64() * 1000.0;

        return Ok(DeliberationResult {
            response: s2_resp,
            deliberation: DeliberationStepUsage {
                mode: DeliberationMode::MicroRider,
                continuation: Some(effective_cont),
                triggered_stage2: true,
                stage1_question_ids: Vec::new(),
                auxiliary_question_ids: Vec::new(),
                stage2_question_ids: question_ids,
                deliberation_note: note,
                state_eval_snapshot_id: child_id,
                decision_output_tokens: 0,
                rider_generated_tokens: rider_resp.output_tokens,
                stage1_ms,
                state_eval_ms,
                stage2_ms,
                total_ms,
            },
        });
    }

    // mode == DeliberationMode::DiscreteTwoStage
    let plan = plan_two_stage_questions(questions);
    let colliding: Vec<&str> = plan
        .auxiliary_questions
        .keys()
        .filter(|qid| questions.contains_key(qid))
        .collect();
    if !colliding.is_empty() {
        return Err(DeliberationError::invalid(format!(
            "caller question id(s) collide with reserved auxiliary question id(s): {}",
            colliding.join(", ")
        )));
    }
    let mut combined_stage1 =
        OrderedMap::with_capacity(plan.stage1_questions.len() + plan.auxiliary_questions.len());
    for (qid, q) in plan.stage1_questions.iter() {
        combined_stage1.insert(qid.to_owned(), q.clone());
    }
    for (qid, q) in plan.auxiliary_questions.iter() {
        combined_stage1.insert(qid.to_owned(), q.clone());
    }
    if combined_stage1.len() > 32 {
        return Err(DeliberationError::invalid(
            "stage-1 plus auxiliary questions exceed the 32-question limit",
        ));
    }

    let t0 = Instant::now();
    let s1_resp = backend
        .decide(V2DecisionRequest {
            model: GEMMA.to_owned(),
            snapshot: followup_ref(&config.context_snapshot_id),
            questions: combined_stage1,
            readout: Readout {
                completed_blocks: config.readout_blocks,
            },
            save_result_snapshot: false,
        })
        .await?;
    s1_resp.validate()?;
    let stage1_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut caller_s1_answers = OrderedMap::with_capacity(questions.len());
    for qid in questions.keys() {
        if let Some(ans) = s1_resp.answers.get(qid) {
            caller_s1_answers.insert(qid.to_owned(), ans.clone());
        }
    }
    let mut aux_answers = OrderedMap::with_capacity(plan.auxiliary_questions.len());
    for qid in plan.auxiliary_questions.keys() {
        if let Some(ans) = s1_resp.answers.get(qid) {
            aux_answers.insert(qid.to_owned(), ans.clone());
        }
    }

    let aux_ids: Vec<String> = plan.auxiliary_questions.keys().map(str::to_owned).collect();
    let (stage2_ids, note) =
        select_stage2_and_compile_summary(&plan, questions, &caller_s1_answers, &aux_answers);

    if stage2_ids.is_empty() {
        let total_ms = started.elapsed().as_secs_f64() * 1000.0;
        let mut trimmed_suffix = OrderedMap::with_capacity(questions.len());
        for qid in questions.keys() {
            let tok = *s1_resp
                .snapshot_usage
                .suffix_tokens
                .get(qid)
                .ok_or_else(|| {
                    DeliberationError::backend(format!(
                        "stage-1 response missing suffix_tokens for {qid:?}"
                    ))
                })?;
            trimmed_suffix.insert(qid.to_owned(), tok);
        }
        let trimmed_sources = s1_resp.snapshot_usage.readout_source.as_ref().map(|src| {
            let mut out = OrderedMap::with_capacity(questions.len());
            for qid in questions.keys() {
                if let Some(&val) = src.get(qid) {
                    out.insert(qid.to_owned(), val);
                }
            }
            out
        });
        let clean_resp = V2DecisionResponse {
            model: s1_resp.model,
            answers: caller_s1_answers,
            usage: DecisionUsage {
                input_tokens: s1_resp.usage.input_tokens,
                output_tokens: 0,
            },
            snapshot_usage: SnapshotUsage {
                requested_parent: s1_resp.snapshot_usage.requested_parent,
                effective_parent: s1_resp.snapshot_usage.effective_parent,
                promotion: s1_resp.snapshot_usage.promotion,
                profile: s1_resp.snapshot_usage.profile,
                suffix_tokens: trimmed_suffix,
                block_tokens: s1_resp.snapshot_usage.block_tokens,
                reused_prefix_tokens: s1_resp.snapshot_usage.reused_prefix_tokens,
                restored_bytes: s1_resp.snapshot_usage.restored_bytes,
                timing: s1_resp.snapshot_usage.timing,
                readout_source: trimmed_sources,
                child: None,
            },
        };
        return Ok(DeliberationResult {
            response: clean_resp,
            deliberation: DeliberationStepUsage {
                mode: DeliberationMode::DiscreteTwoStage,
                continuation: None,
                triggered_stage2: false,
                stage1_question_ids: question_ids,
                auxiliary_question_ids: aux_ids,
                stage2_question_ids: Vec::new(),
                deliberation_note: String::new(),
                state_eval_snapshot_id: None,
                decision_output_tokens: 0,
                rider_generated_tokens: 0,
                stage1_ms,
                state_eval_ms: 0.0,
                stage2_ms: 0.0,
                total_ms,
            },
        });
    }

    let mut stage2_questions = OrderedMap::with_capacity(stage2_ids.len());
    for qid in &stage2_ids {
        if let Some(q) = questions.get(qid) {
            stage2_questions.insert(qid.clone(), q.clone());
        }
    }

    let mut state_eval_ms = 0.0;
    let mut child_id: Option<String> = None;
    if config.continuation == ContinuationMode::StateEvalChild {
        let t_se = Instant::now();
        let se_resp = backend
            .state_eval(StateEvaluationRequest {
                model: GEMMA.to_owned(),
                snapshot: followup_ref(&config.context_snapshot_id),
                prompt: note.clone(),
                readout: StateReadout {
                    completed_blocks: config.readout_blocks,
                    export: Vec::new(),
                    top_logits: 0,
                },
                save_result_snapshot: true,
            })
            .await?;
        state_eval_ms = t_se.elapsed().as_secs_f64() * 1000.0;
        child_id = se_resp.child;
    }

    let t_s2 = Instant::now();
    let s2_outcome = run_stage2_with_fallback(
        backend,
        config,
        &stage2_questions,
        &note,
        child_id.as_deref(),
    )
    .await;
    if let Some(cid) = child_id.as_deref() {
        let delete_res = backend.delete(cid).await;
        if s2_outcome.is_ok() {
            delete_res?;
        }
    }
    let (s2_resp, effective_cont) = s2_outcome?;
    let stage2_ms = t_s2.elapsed().as_secs_f64() * 1000.0;

    let mut merged_answers = OrderedMap::with_capacity(questions.len());
    let mut merged_suffix = OrderedMap::with_capacity(questions.len());
    let mut merged_sources = OrderedMap::with_capacity(questions.len());
    for qid in questions.keys() {
        if let Some(s2_ans) = s2_resp.answers.get(qid) {
            merged_answers.insert(qid.to_owned(), s2_ans.clone());
            let tok = *s2_resp
                .snapshot_usage
                .suffix_tokens
                .get(qid)
                .ok_or_else(|| {
                    DeliberationError::backend(format!(
                        "stage-2 response missing suffix_tokens for {qid:?}"
                    ))
                })?;
            merged_suffix.insert(qid.to_owned(), tok);
            if let Some(src) = &s2_resp.snapshot_usage.readout_source
                && let Some(&val) = src.get(qid)
            {
                merged_sources.insert(qid.to_owned(), val);
            }
        } else {
            let s1_ans = caller_s1_answers.get(qid).ok_or_else(|| {
                DeliberationError::backend(format!("stage-1 response missing answer for {qid:?}"))
            })?;
            merged_answers.insert(qid.to_owned(), s1_ans.clone());
            let tok = *s1_resp
                .snapshot_usage
                .suffix_tokens
                .get(qid)
                .ok_or_else(|| {
                    DeliberationError::backend(format!(
                        "stage-1 response missing suffix_tokens for {qid:?}"
                    ))
                })?;
            merged_suffix.insert(qid.to_owned(), tok);
            if let Some(src) = &s1_resp.snapshot_usage.readout_source
                && let Some(&val) = src.get(qid)
            {
                merged_sources.insert(qid.to_owned(), val);
            }
        }
    }

    let combined_resp = V2DecisionResponse {
        model: s1_resp.model,
        answers: merged_answers,
        usage: DecisionUsage {
            input_tokens: s1_resp
                .usage
                .input_tokens
                .checked_add(s2_resp.usage.input_tokens)
                .ok_or_else(|| DeliberationError::backend("input_tokens overflow"))?,
            output_tokens: 0,
        },
        snapshot_usage: SnapshotUsage {
            requested_parent: s1_resp.snapshot_usage.requested_parent,
            effective_parent: s1_resp.snapshot_usage.effective_parent,
            promotion: s1_resp.snapshot_usage.promotion,
            profile: s1_resp.snapshot_usage.profile,
            suffix_tokens: merged_suffix,
            block_tokens: BlockTokens {
                lower: s1_resp
                    .snapshot_usage
                    .block_tokens
                    .lower
                    .checked_add(s2_resp.snapshot_usage.block_tokens.lower)
                    .ok_or_else(|| DeliberationError::backend("block_tokens.lower overflow"))?,
                upper: s1_resp
                    .snapshot_usage
                    .block_tokens
                    .upper
                    .checked_add(s2_resp.snapshot_usage.block_tokens.upper)
                    .ok_or_else(|| DeliberationError::backend("block_tokens.upper overflow"))?,
            },
            reused_prefix_tokens: s1_resp.snapshot_usage.reused_prefix_tokens,
            restored_bytes: s1_resp
                .snapshot_usage
                .restored_bytes
                .checked_add(s2_resp.snapshot_usage.restored_bytes)
                .ok_or_else(|| DeliberationError::backend("restored_bytes overflow"))?,
            timing: SnapshotTiming {
                restore_ms: s1_resp.snapshot_usage.timing.restore_ms
                    + s2_resp.snapshot_usage.timing.restore_ms,
                promotion_ms: s1_resp.snapshot_usage.timing.promotion_ms
                    + s2_resp.snapshot_usage.timing.promotion_ms,
                inference_ms: s1_resp.snapshot_usage.timing.inference_ms
                    + s2_resp.snapshot_usage.timing.inference_ms,
            },
            readout_source: if merged_sources.is_empty() {
                None
            } else {
                Some(merged_sources)
            },
            child: None,
        },
    };
    let total_ms = started.elapsed().as_secs_f64() * 1000.0;
    Ok(DeliberationResult {
        response: combined_resp,
        deliberation: DeliberationStepUsage {
            mode: DeliberationMode::DiscreteTwoStage,
            continuation: Some(effective_cont),
            triggered_stage2: true,
            stage1_question_ids: question_ids,
            auxiliary_question_ids: aux_ids,
            stage2_question_ids: stage2_ids,
            deliberation_note: note,
            state_eval_snapshot_id: child_id,
            decision_output_tokens: 0,
            rider_generated_tokens: 0,
            stage1_ms,
            state_eval_ms,
            stage2_ms,
            total_ms,
        },
    })
}
