//! Compares Muse Glimmer decisions between two Sidepull releases.
//!
//! [`run`] records one host and worker pair. [`compare_records`] reads two
//! records and marks each change as expected under ADR 0025 or unexpected.

#[cfg(feature = "server")]
pub mod run;

use crate::{
    GLIMMER_PROMPT_VERSION, PROMPT_VERSION,
    compare::{CompareError, Result},
    mapping::{best, margin},
    semif::parse_strict_json,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::{collections::BTreeSet, fs, path::Path};

pub const RECORD_SCHEMA: &str = "sidepull-upgrade-record-v1";
pub const REPORT_SCHEMA: &str = "sidepull-upgrade-comparison-v1";
/// Review limit for one raw label logit. ADR 0025 promises no number. The
/// largest change reported in issue 138 was 0.213224.
pub const DEFAULT_MAX_LOGIT_CHANGE: f64 = 0.5;

const CASES: &str = include_str!("upgrade/cases.json");
const MIN_REUSED_TOKENS: u64 = 128;

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cases {
    #[serde(rename = "description")]
    _description: String,
    pub cases: Vec<Case>,
    pub prepared: PreparedCase,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    pub id: String,
    pub group: String,
    /// Also send the questions together, for the warm and fallback results.
    #[serde(default)]
    pub reuse: bool,
    pub state: String,
    pub questions: Map<String, Value>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreparedCase {
    pub id: String,
    pub question: Value,
    pub states: Vec<String>,
}

pub fn cases() -> Cases {
    serde_json::from_str(CASES).expect("checked-in upgrade cases parse")
}

pub fn cases_sha256() -> String {
    crate::native::hash(CASES)
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Record {
    pub schema: String,
    pub utc_date: String,
    pub host: Host,
    pub worker: Worker,
    pub model: Model,
    pub prompt_version: Option<String>,
    pub settings: Settings,
    pub cases_sha256: String,
    pub cold: Vec<Row>,
    pub warm: Vec<Row>,
    pub fallback: Vec<Row>,
    pub prepared: Prepared,
}

/// Values a release doesn't report stay `null` in this and the next types.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Host {
    pub name: Option<String>,
    pub version: Option<String>,
    pub sha256: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Worker {
    pub sha256: String,
    pub runtime_sha256: String,
    pub llama_revision: Option<String>,
    pub platform: Option<String>,
    pub backend: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    pub id: String,
    pub sha256: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub device: String,
    pub hardware: Option<String>,
    pub threads: usize,
    pub context: usize,
    pub batch: usize,
    pub ubatch: usize,
    pub fallback_batched_context: usize,
    pub repeats: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Prepared {
    pub status: PreparedStatus,
    pub binary_sha256: Option<String>,
    pub cold: Vec<Row>,
    pub warm: Vec<Row>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PreparedStatus {
    Measured,
    /// No `--prepared-binary` was given.
    NotMeasured,
    /// The worker manifest doesn't offer prepared questions.
    Unsupported,
}

/// One question in one case. Samples share a prompt and differ only by repeat.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Row {
    pub case: String,
    pub group: String,
    pub question: String,
    pub options: Vec<String>,
    pub prompt_version: Option<String>,
    pub prompt_sha256: String,
    pub prompt_tokens: u64,
    /// Largest change of one raw label logit between two samples.
    pub repeat_noise: f64,
    pub samples: Vec<Sample>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sample {
    pub raw_label_logits: Vec<f64>,
    pub selected: String,
    pub reused_tokens: u64,
}

impl Row {
    fn key(&self) -> (&str, &str) {
        (&self.case, &self.question)
    }

    fn logits(&self) -> &[f64] {
        &self.samples[0].raw_label_logits
    }

    fn labels(&self) -> BTreeSet<&str> {
        self.samples.iter().map(|s| s.selected.as_str()).collect()
    }

    fn reused(&self) -> u64 {
        self.samples
            .iter()
            .map(|s| s.reused_tokens)
            .max()
            .unwrap_or(0)
    }

    fn noise(&self) -> f64 {
        noise(&self.samples)
    }
}

fn largest_change(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0., f64::max)
}

/// The two samples that differ most, one from each row, and by how much.
fn furthest<'a>(a: &'a Row, b: &'a Row) -> (&'a [f64], &'a [f64], f64) {
    let mut far = (a.logits(), b.logits(), 0.);
    for x in &a.samples {
        for y in &b.samples {
            let change = largest_change(&x.raw_label_logits, &y.raw_label_logits);
            if change > far.2 {
                far = (&x.raw_label_logits, &y.raw_label_logits, change);
            }
        }
    }
    far
}

pub(crate) fn noise(samples: &[Sample]) -> f64 {
    samples
        .iter()
        .enumerate()
        .flat_map(|(i, a)| samples[..i].iter().map(move |b| (a, b)))
        .map(|(a, b)| largest_change(&a.raw_label_logits, &b.raw_label_logits))
        .fold(0., f64::max)
}

pub fn read_record(path: &Path) -> Result<Record> {
    let invalid = |err: String| CompareError::invalid(format!("{}: {err}", path.display()));
    let value =
        parse_strict_json(&fs::read_to_string(path)?).map_err(|e| invalid(e.to_string()))?;
    let record: Record = serde_json::from_value(value).map_err(|e| invalid(e.to_string()))?;
    check_record(&record).map_err(|e| invalid(e.to_string()))?;
    Ok(record)
}

fn check_record(record: &Record) -> Result<()> {
    if record.schema != RECORD_SCHEMA {
        return Err(CompareError::invalid(format!(
            "unsupported record schema {:?}",
            record.schema
        )));
    }
    if record.cold.is_empty() || record.warm.is_empty() || record.fallback.is_empty() {
        return Err(CompareError::invalid(
            "cold, warm and fallback results are required",
        ));
    }
    let measured = record.prepared.status == PreparedStatus::Measured;
    for (name, rows) in phases(record) {
        if name.starts_with("prepared") && rows.is_empty() == measured {
            return Err(CompareError::invalid(format!(
                "{name} results don't match the prepared status"
            )));
        }
        let ordinary = !name.starts_with("prepared");
        for (i, row) in rows.iter().enumerate() {
            let place = format!("{name} {}/{}", row.case, row.question);
            if rows[..i].iter().any(|r| r.key() == row.key()) {
                return Err(CompareError::invalid(format!("{place} appears twice")));
            }
            if ordinary && row.prompt_version != record.prompt_version {
                return Err(CompareError::invalid(format!(
                    "{place} has another prompt identity than its record"
                )));
            }
            let sound = row.options.len() >= 2
                && !row.samples.is_empty()
                && row.samples.iter().all(|s| {
                    s.raw_label_logits.len() == row.options.len()
                        && s.raw_label_logits.iter().all(|x| x.is_finite())
                        && s.reused_tokens <= row.prompt_tokens
                        && row.options[best(&s.raw_label_logits)] == s.selected
                });
            if !sound {
                return Err(CompareError::invalid(format!(
                    "{place} has samples that don't match its options or prompt"
                )));
            }
        }
    }
    Ok(())
}

fn phases(record: &Record) -> [(&'static str, &[Row]); 5] {
    [
        ("cold", &record.cold),
        ("warm", &record.warm),
        ("fallback", &record.fallback),
        ("prepared_cold", &record.prepared.cold),
        ("prepared_warm", &record.prepared.warm),
    ]
}

/// Why prompts may differ between the two records.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Transition {
    /// Same prompt identity, and for a legacy identity the same UTC date.
    Unchanged,
    /// Two legacy runs on different dates. The template reads the date.
    LegacyDate,
    /// From the legacy identity to the one ADR 0025 introduced.
    #[serde(rename = "adr_0025")]
    Adr0025,
    /// Any other change of identity.
    Unexplained,
}

impl Transition {
    fn between(a: &Record, b: &Record) -> Self {
        match (a.prompt_version.as_deref(), b.prompt_version.as_deref()) {
            (Some(PROMPT_VERSION), Some(PROMPT_VERSION)) if a.utc_date != b.utc_date => {
                Self::LegacyDate
            }
            (Some(PROMPT_VERSION), Some(GLIMMER_PROMPT_VERSION)) => Self::Adr0025,
            (x, y) if x == y => Self::Unchanged,
            _ => Self::Unexplained,
        }
    }

    fn reason(self) -> &'static str {
        match self {
            Self::Unchanged => "the prompt identity and date rule are unchanged",
            Self::LegacyDate => "legacy templates read the current date (ADR 0025, context)",
            Self::Adr0025 => "ADR 0025 pins the template date and the prefill boundary",
            Self::Unexplained => "ADR 0025 doesn't describe this change of prompt identity",
        }
    }

    fn explains_prompt(self) -> bool {
        matches!(self, Self::LegacyDate | Self::Adr0025)
    }
}

struct Pair<'a> {
    transition: Transition,
    ordinary: bool,
    batch: u64,
    limit: f64,
    a: &'a Row,
    b: &'a Row,
}

impl Pair<'_> {
    fn prompt_changed(&self) -> bool {
        self.a.prompt_sha256 != self.b.prompt_sha256
    }

    /// The date comes before the state, so a longer prompt means a longer prefix.
    fn expected_reuse(&self) -> Option<u64> {
        let shift = self.b.prompt_tokens as i64 - self.a.prompt_tokens as i64;
        let reused = match self.a.reused() {
            0 => 0,
            n => n.checked_add_signed(shift)?,
        };
        if !self.ordinary || self.transition != Transition::Adr0025 {
            return Some(reused);
        }
        let whole = reused - reused % self.batch;
        Some(if whole < MIN_REUSED_TOKENS { 0 } else { whole })
    }

    /// The date changes the prompt. The boundary changes only a prompt long
    /// enough to have a shared prefix, and there a cold prefill splits too.
    fn explains_logits(&self) -> bool {
        self.transition.explains_prompt()
            && (self.prompt_changed()
                || self.transition == Transition::Adr0025
                    && self.ordinary
                    && self.a.prompt_tokens > MIN_REUSED_TOKENS)
    }

    fn report(&self) -> Value {
        let (a, b) = (self.a, self.b);
        let mut deltas = vec![];
        let mut add = |field: &str, before: Value, after: Value, expected: bool, reason: &str| {
            deltas.push(json!({
                "field": field,
                "baseline": before,
                "candidate": after,
                "expected": expected,
                "reason": reason,
            }));
        };
        let prompt = self.transition.explains_prompt();
        let why = self.transition.reason();
        if a.prompt_version != b.prompt_version {
            add(
                "prompt_version",
                json!(a.prompt_version),
                json!(b.prompt_version),
                self.ordinary && self.transition == Transition::Adr0025,
                why,
            );
        }
        if self.prompt_changed() {
            add(
                "prompt_sha256",
                json!(a.prompt_sha256),
                json!(b.prompt_sha256),
                prompt,
                why,
            );
        }
        if a.prompt_tokens != b.prompt_tokens {
            add(
                "prompt_tokens",
                json!(a.prompt_tokens),
                json!(b.prompt_tokens),
                prompt && self.prompt_changed(),
                why,
            );
        }
        let wanted = self.expected_reuse();
        if a.reused() != b.reused() || wanted != Some(b.reused()) {
            let expected = prompt && wanted == Some(b.reused());
            let reason = match wanted {
                _ if expected || !prompt => why.to_owned(),
                Some(n) => format!("the reuse rule gives {n} tokens"),
                None => "the reuse rule gives no valid count".to_owned(),
            };
            add(
                "reused_tokens",
                json!(a.reused()),
                json!(b.reused()),
                expected,
                &reason,
            );
        }
        let (noise_a, noise_b) = (a.noise(), b.noise());
        if noise_b > noise_a {
            add(
                "repeat_noise",
                json!(noise_a),
                json!(noise_b),
                false,
                "repeats vary more than they did in the baseline",
            );
        }
        let (far_a, far_b, change) = furthest(a, b);
        let moved = change > noise_a;
        let within = change <= self.limit;
        let explained = !moved || self.explains_logits() && within;
        let reason = if !moved {
            "the logits stay within the baseline's repeat noise".to_owned()
        } else if self.explains_logits() && !within {
            format!("the logit change is over the {} limit", self.limit)
        } else if prompt && !explained {
            "the prompt is the same and too short to share a prefix".to_owned()
        } else {
            why.to_owned()
        };
        if moved {
            add(
                "raw_label_logits",
                json!(far_a),
                json!(far_b),
                explained,
                &reason,
            );
        }
        if a.labels() != b.labels() {
            add(
                "selected",
                json!(a.labels()),
                json!(b.labels()),
                explained,
                &reason,
            );
        }
        json!({
            "case": a.case,
            "group": a.group,
            "question": a.question,
            "baseline_logit_margin": margin(a.logits()),
            "candidate_logit_margin": margin(b.logits()),
            "largest_logit_change": change,
            "baseline_repeat_noise": noise_a,
            "candidate_repeat_noise": noise_b,
            "deltas": deltas,
        })
    }
}

/// ADR 0002: reusing a prefix must not change an answer to the same prompt.
fn reuse_disagreement(cold: &[Row], warm: &Row) -> Option<f64> {
    let cold = cold.iter().find(|r| r.key() == warm.key())?;
    let (_, _, change) = furthest(cold, warm);
    if cold.prompt_sha256 != warm.prompt_sha256 {
        return Some(f64::INFINITY);
    }
    (change > cold.noise().max(warm.noise())).then_some(change)
}

fn check_comparable(a: &Record, b: &Record) -> Result<()> {
    let same_hardware = match (&a.settings.hardware, &b.settings.hardware) {
        (Some(x), Some(y)) => x == y,
        _ => true,
    };
    let (x, y) = (&a.settings, &b.settings);
    for (name, same) in [
        ("cases", a.cases_sha256 == b.cases_sha256),
        ("model", a.model == b.model),
        ("device", x.device == y.device),
        ("hardware", same_hardware),
        ("threads", x.threads == y.threads),
        ("context", x.context == y.context),
        ("batch", x.batch == y.batch),
        ("ubatch", x.ubatch == y.ubatch),
        ("repeats", x.repeats == y.repeats),
        (
            "fallback batched context",
            x.fallback_batched_context == y.fallback_batched_context,
        ),
    ] {
        if !same {
            return Err(CompareError::invalid(format!(
                "the records aren't comparable: {name} differs"
            )));
        }
    }
    if x.batch == 0 {
        return Err(CompareError::invalid("the batch size is zero"));
    }
    Ok(())
}

fn identity(record: &Record) -> Value {
    json!({
        "utc_date": record.utc_date,
        "host": record.host,
        "worker": record.worker,
        "prompt_version": record.prompt_version,
    })
}

/// Compare two records. The report's `passed` is false on any unexpected change.
pub fn compare_records(a: &Record, b: &Record, limit: f64) -> Result<Value> {
    if !limit.is_finite() || limit < 0. {
        return Err(CompareError::invalid(
            "the logit change limit must be zero or more",
        ));
    }
    check_record(a)?;
    check_record(b)?;
    check_comparable(a, b)?;
    let transition = Transition::between(a, b);
    let mut results = Map::new();
    let mut not_compared = vec![];
    let mut unexpected_total = 0usize;
    let mut label_changes = vec![];
    for ((name, before), (_, after)) in phases(a).into_iter().zip(phases(b)) {
        let ordinary = !name.starts_with("prepared");
        if !ordinary {
            let (x, y) = (a.prepared.status, b.prepared.status);
            let lost = x == PreparedStatus::Measured && y == PreparedStatus::Unsupported;
            if !lost && (x, y) != (PreparedStatus::Measured, PreparedStatus::Measured) {
                not_compared.push(json!({"phase": name, "baseline": x, "candidate": y}));
                continue;
            }
        }
        let mut rows = vec![];
        let mut unexpected = 0usize;
        let mut expected = 0usize;
        let mut largest = 0f64;
        for row in before {
            let Some(other) = after.iter().find(|r| r.key() == row.key()) else {
                unexpected += 1;
                rows.push(json!({
                    "case": row.case,
                    "group": row.group,
                    "question": row.question,
                    "deltas": [{
                        "field": "result",
                        "baseline": "present",
                        "candidate": "missing",
                        "expected": false,
                        "reason": "the candidate has no result for this question",
                    }],
                }));
                continue;
            };
            if row.options != other.options {
                return Err(CompareError::invalid(format!(
                    "{name} {}/{} has different options",
                    row.case, row.question
                )));
            }
            let mut report = Pair {
                transition,
                ordinary,
                batch: a.settings.batch as u64,
                limit,
                a: row,
                b: other,
            }
            .report();
            let (cold_a, cold_b) = match name {
                "warm" => (&a.cold[..], &b.cold[..]),
                "prepared_warm" => (&a.prepared.cold[..], &b.prepared.cold[..]),
                _ => (&[][..], &[][..]),
            };
            let was = reuse_disagreement(cold_a, row).unwrap_or(0.);
            if let Some(now) = reuse_disagreement(cold_b, other) {
                let finite = |x: f64| if x.is_finite() { json!(x) } else { json!(null) };
                report["deltas"].as_array_mut().unwrap().push(json!({
                    "field": "warm_against_cold",
                    "baseline": finite(was),
                    "candidate": finite(now),
                    "expected": false,
                    "reason": "reusing a prefix must not change the logits (ADR 0002)",
                }));
            }
            largest = largest.max(report["largest_logit_change"].as_f64().unwrap_or(0.));
            for delta in report["deltas"].as_array().unwrap() {
                if delta["expected"] == true {
                    expected += 1;
                } else {
                    unexpected += 1;
                }
                if delta["field"] == "selected" {
                    label_changes.push(json!({
                        "phase": name,
                        "case": row.case,
                        "question": row.question,
                        "baseline": delta["baseline"],
                        "candidate": delta["candidate"],
                        "baseline_logit_margin": report["baseline_logit_margin"],
                        "expected": delta["expected"],
                    }));
                }
            }
            rows.push(report);
        }
        unexpected_total += unexpected;
        results.insert(
            name.to_owned(),
            json!({
                "questions": rows.len(),
                "largest_logit_change": largest,
                "expected_deltas": expected,
                "unexpected_deltas": unexpected,
                "rows": rows,
            }),
        );
    }
    if transition == Transition::Unexplained {
        unexpected_total += 1;
    }
    Ok(json!({
        "schema": REPORT_SCHEMA,
        "passed": unexpected_total == 0,
        "baseline": identity(a),
        "candidate": identity(b),
        "model": a.model,
        "settings": a.settings,
        "cases_sha256": a.cases_sha256,
        "transition": transition,
        "transition_reason": transition.reason(),
        "max_logit_change": limit,
        "unexpected_deltas": unexpected_total,
        "label_changes": label_changes,
        "not_compared": not_compared,
        "phases": results,
    }))
}

/// The report without its per-question rows, plus the rows that failed.
pub fn summary(report: &Value) -> Value {
    let mut short = report.clone();
    if let Some(phases) = short["phases"].as_object_mut() {
        for phase in phases.values_mut() {
            if let Some(rows) = phase["rows"].as_array_mut() {
                rows.retain(|row| {
                    row["deltas"]
                        .as_array()
                        .is_some_and(|d| d.iter().any(|x| x["expected"] == false))
                });
            }
            let rows = phase["rows"].take();
            if let Some(map) = phase.as_object_mut() {
                map.remove("rows");
                map.insert("unexpected_rows".into(), rows);
            }
        }
    }
    short
}
