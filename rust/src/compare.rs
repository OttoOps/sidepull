//! Offline JSON/JSONL comparators for validation fallback, suite observations,
//! and paired competitor outcomes.
//!
//! Faithful pure-Rust port of:
//! - `scripts/unridden/compare_fallback.py`
//! - `scripts/unridden/compare_observations.py`
//! - `scripts/unridden/compare_competitor_outcomes.py`
//!
//! Lives in the default crate with zero HTTP or CLI framework dependencies so
//! both library callers and the lean `--features cli` binary stay lightweight.

use crate::{
    gate::{QuestionKind, observation_questions_match, parse_observation_question},
    mapping::neumaier_sum,
    semif::parse_strict_json,
};
use serde_json::{Map, Value, json};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    fmt, fs, io,
    path::Path,
};

/// Error returned by offline JSON/JSONL comparison routines.
#[derive(Debug)]
pub enum CompareError {
    Invalid(String),
    Io(io::Error),
}

impl CompareError {
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid(message.into())
    }
}

impl fmt::Display for CompareError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) => f.write_str(message),
            Self::Io(err) => fmt::Display::fmt(err, f),
        }
    }
}

impl std::error::Error for CompareError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::Invalid(_) => None,
        }
    }
}

impl From<io::Error> for CompareError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

pub type Result<T> = std::result::Result<T, CompareError>;

fn read_json(path: &Path) -> Result<Value> {
    let text = fs::read_to_string(path)?;
    parse_strict_json(&text)
        .map_err(|err| CompareError::invalid(format!("{}: {err}", path.display())))
}

fn load_jsonl(path: &Path) -> Result<Vec<Value>> {
    let text = fs::read_to_string(path)?;
    let mut rows = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let value = parse_strict_json(line).map_err(|err| {
            CompareError::invalid(format!("{}:{}: {err}", path.display(), idx + 1))
        })?;
        rows.push(value);
    }
    Ok(rows)
}

fn require_object<'a>(value: &'a Value, context: &str) -> Result<&'a Map<String, Value>> {
    value
        .as_object()
        .ok_or_else(|| CompareError::invalid(format!("{context} must be a JSON object")))
}

fn require_str<'a>(obj: &'a Map<String, Value>, key: &str, context: &str) -> Result<&'a str> {
    obj.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| CompareError::invalid(format!("{context} is missing string field {key:?}")))
}

fn require_f64(value: &Value, context: &str) -> Result<f64> {
    value
        .as_f64()
        .filter(|v| v.is_finite())
        .ok_or_else(|| CompareError::invalid(format!("{context} must be a finite number")))
}

fn require_u64(value: &Value, context: &str) -> Result<u64> {
    value
        .as_u64()
        .ok_or_else(|| CompareError::invalid(format!("{context} must be a nonnegative integer")))
}

fn require_bool(obj: &Map<String, Value>, key: &str, context: &str) -> Result<bool> {
    obj.get(key)
        .and_then(Value::as_bool)
        .ok_or_else(|| CompareError::invalid(format!("{context} is missing bool field {key:?}")))
}

fn require_f64_vec(value: &Value, context: &str) -> Result<Vec<f64>> {
    let arr = value
        .as_array()
        .ok_or_else(|| CompareError::invalid(format!("{context} must be an array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        out.push(require_f64(item, &format!("{context}[{idx}]"))?);
    }
    Ok(out)
}

fn require_prob_map(value: &Value, context: &str) -> Result<Vec<(String, f64)>> {
    let map = require_object(value, context)?;
    if map.is_empty() {
        return Err(CompareError::invalid(format!(
            "{context} probabilities map must not be empty"
        )));
    }
    let mut out = Vec::with_capacity(map.len());
    for (label, val) in map {
        out.push((
            label.clone(),
            require_f64(val, &format!("{context}[{label:?}]"))?,
        ));
    }
    Ok(out)
}

/// First key achieving the maximum probability (matches Python `max(d, key=d.__getitem__)`).
fn argmax_prob_key(probs: &[(String, f64)], context: &str) -> Result<String> {
    let Some((first_key, first_val)) = probs.first() else {
        return Err(CompareError::invalid(format!(
            "{context}: empty probability map"
        )));
    };
    let mut best_key = first_key;
    let mut best_val = *first_val;
    for (key, val) in &probs[1..] {
        if *val > best_val {
            best_key = key;
            best_val = *val;
        }
    }
    Ok(best_key.clone())
}

fn max_logit_move(left: &[f64], right: &[f64], context: &str) -> Result<f64> {
    if left.len() != right.len() || left.is_empty() {
        return Err(CompareError::invalid(format!(
            "{context}: raw_label_logits length mismatch ({} vs {})",
            left.len(),
            right.len()
        )));
    }
    Ok(left
        .iter()
        .zip(right.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max))
}

fn max_prob_move(left: &[(String, f64)], right: &[(String, f64)], context: &str) -> Result<f64> {
    let right_map: HashMap<&str, f64> = right.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    if left.len() != right_map.len() {
        return Err(CompareError::invalid(format!(
            "{context}: probability label sets differ"
        )));
    }
    let mut max_delta = 0.0_f64;
    for (label, old_val) in left {
        let Some(&new_val) = right_map.get(label.as_str()) else {
            return Err(CompareError::invalid(format!(
                "{context}: missing label {label:?} in right probabilities"
            )));
        };
        let delta = (old_val - new_val).abs();
        if delta > max_delta {
            max_delta = delta;
        }
    }
    Ok(max_delta)
}

/// Linear-interpolated percentile matching `compare_observations.py::percentile`.
pub fn percentile(values: &[f64], fraction: f64) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut ordered = values.to_vec();
    ordered.sort_by(f64::total_cmp);
    let position = (ordered.len() - 1) as f64 * fraction;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    Some(ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower as f64))
}

fn median(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut ordered = values.to_vec();
    ordered.sort_by(f64::total_cmp);
    let mid = ordered.len() / 2;
    if ordered.len() % 2 == 1 {
        Some(ordered[mid])
    } else {
        Some((ordered[mid - 1] + ordered[mid]) / 2.0)
    }
}

fn fmean(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    Some(neumaier_sum(values.iter().copied()) / values.len() as f64)
}

/// Mann-Whitney U / ROC AUC with average-rank tie handling.
///
/// Mirrors `compare_competitor_outcomes.py::auroc` exactly. Returns `None`
/// when `labels` contains no positives or no negatives.
pub fn auroc(scores: &[f64], labels: &[bool]) -> Option<f64> {
    if scores.len() != labels.len() || scores.is_empty() {
        return None;
    }
    let positives = labels.iter().filter(|&&flag| flag).count();
    let negatives = labels.len() - positives;
    if positives == 0 || negatives == 0 {
        return None;
    }
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]).then_with(|| a.cmp(&b)));
    let mut ranks = vec![0.0_f64; scores.len()];
    let mut index = 0usize;
    while index < order.len() {
        let mut stop = index;
        while stop + 1 < order.len() && scores[order[stop + 1]] == scores[order[index]] {
            stop += 1;
        }
        let shared = (index + stop) as f64 / 2.0 + 1.0;
        for &pos in &order[index..=stop] {
            ranks[pos] = shared;
        }
        index = stop + 1;
    }
    let positive_rank_sum = neumaier_sum(
        ranks
            .iter()
            .zip(labels.iter())
            .filter_map(|(&rank, &label)| label.then_some(rank)),
    );
    let pos = positives as f64;
    let neg = negatives as f64;
    Some((positive_rank_sum - pos * (pos + 1.0) / 2.0) / (pos * neg))
}

// ---------------------------------------------------------------------------
// 1. compare_fallback (scripts/unridden/compare_fallback.py)
// ---------------------------------------------------------------------------

fn fallback_record(path: &Path) -> Result<Map<String, Value>> {
    let summary = read_json(path)?;
    let obj = require_object(&summary, &path.display().to_string())?;
    let Some(record) = obj.get("batched_fallback").filter(|v| !v.is_null()) else {
        return Err(CompareError::invalid(format!(
            "{} has no batched_fallback record",
            path.display()
        )));
    };
    Ok(require_object(record, "batched_fallback")?.clone())
}

/// Compare the `batched_fallback` section of two validation `summary.json` files.
pub fn compare_fallback(sequential_path: &Path, batched_path: &Path) -> Result<Value> {
    let left = fallback_record(sequential_path)?;
    let right = fallback_record(batched_path)?;

    let left_raw = require_object(
        left.get("raw_label_logits").unwrap_or(&Value::Null),
        "sequential batched_fallback.raw_label_logits",
    )?;
    let right_raw = require_object(
        right.get("raw_label_logits").unwrap_or(&Value::Null),
        "batched batched_fallback.raw_label_logits",
    )?;
    let left_keys: BTreeSet<&str> = left_raw.keys().map(String::as_str).collect();
    let right_keys: BTreeSet<&str> = right_raw.keys().map(String::as_str).collect();
    if left_keys != right_keys {
        return Err(CompareError::invalid(
            "the two runs did not send the same fallback questions",
        ));
    }
    if left_keys.is_empty() {
        return Err(CompareError::invalid(
            "batched_fallback.raw_label_logits must not be empty",
        ));
    }

    let left_tokens = require_object(
        left.get("prompt_tokens").unwrap_or(&Value::Null),
        "sequential batched_fallback.prompt_tokens",
    )?;
    let right_tokens = require_object(
        right.get("prompt_tokens").unwrap_or(&Value::Null),
        "batched batched_fallback.prompt_tokens",
    )?;
    if left_tokens != right_tokens {
        return Err(CompareError::invalid(
            "the fallback request differs between the two runs",
        ));
    }
    if left_tokens.len() != left_keys.len()
        || !left_keys.iter().all(|key| left_tokens.contains_key(*key))
    {
        return Err(CompareError::invalid(
            "batched_fallback.prompt_tokens keys do not match raw_label_logits",
        ));
    }

    let left_probs = require_object(
        left.get("probabilities").unwrap_or(&Value::Null),
        "sequential batched_fallback.probabilities",
    )?;
    let right_probs = require_object(
        right.get("probabilities").unwrap_or(&Value::Null),
        "batched batched_fallback.probabilities",
    )?;
    if left_probs.len() != left_keys.len()
        || !left_keys.iter().all(|key| left_probs.contains_key(*key))
        || right_probs.len() != left_keys.len()
        || !left_keys.iter().all(|key| right_probs.contains_key(*key))
    {
        return Err(CompareError::invalid(
            "batched_fallback.probabilities keys do not match raw_label_logits",
        ));
    }

    let mut questions = Vec::with_capacity(left_keys.len());
    let mut answers_changed: usize = 0;
    let mut all_bit_identical = true;
    let mut max_raw = 0.0_f64;
    let mut max_prob = 0.0_f64;

    for key in left_keys {
        let old_raw = require_f64_vec(&left_raw[key], &format!("left.raw_label_logits.{key}"))?;
        let new_raw = require_f64_vec(&right_raw[key], &format!("right.raw_label_logits.{key}"))?;
        let old_probabilities = require_prob_map(
            left_probs.get(key).unwrap_or(&Value::Null),
            &format!("left.probabilities.{key}"),
        )?;
        let new_probabilities = require_prob_map(
            right_probs.get(key).unwrap_or(&Value::Null),
            &format!("right.probabilities.{key}"),
        )?;

        let logit_move = max_logit_move(&old_raw, &new_raw, key)?;
        let probability_move = max_prob_move(&old_probabilities, &new_probabilities, key)?;
        let bit_identical = old_raw == new_raw;
        let sequential_answer = argmax_prob_key(&old_probabilities, key)?;
        let fallback_answer = argmax_prob_key(&new_probabilities, key)?;

        if sequential_answer != fallback_answer {
            answers_changed += 1;
        }
        if !bit_identical {
            all_bit_identical = false;
        }
        if logit_move > max_raw {
            max_raw = logit_move;
        }
        if probability_move > max_prob {
            max_prob = probability_move;
        }

        let prompt_tokens = left_tokens.get(key).cloned().ok_or_else(|| {
            CompareError::invalid(format!(
                "missing prompt_tokens for fallback question {key:?}"
            ))
        })?;
        questions.push(json!({
            "question": key,
            "prompt_tokens": prompt_tokens,
            "bit_identical_logits": bit_identical,
            "raw_logit_move": logit_move,
            "probability_move": probability_move,
            "sequential_answer": sequential_answer,
            "fallback_answer": fallback_answer,
        }));
    }

    let kv_cells = right
        .get("kv_cells")
        .cloned()
        .ok_or_else(|| CompareError::invalid("batched_fallback missing kv_cells"))?;
    let batched_context = right
        .get("batched_context")
        .cloned()
        .ok_or_else(|| CompareError::invalid("batched_fallback missing batched_context"))?;
    let evaluation = right
        .get("evaluation")
        .cloned()
        .ok_or_else(|| CompareError::invalid("batched_fallback missing evaluation"))?;

    Ok(json!({
        "sequential": sequential_path.display().to_string(),
        "batched": batched_path.display().to_string(),
        "questions": questions.len(),
        "kv_cells": kv_cells,
        "batched_context": batched_context,
        "evaluation": evaluation,
        "answers_changed": answers_changed,
        "bit_identical_logits": all_bit_identical,
        "maximum_raw_logit_move": max_raw,
        "maximum_probability_move": max_prob,
        "by_question": questions,
    }))
}

/// Compact stdout summary of a `compare_fallback` report (omitting `by_question`).
pub fn compare_fallback_summary(report: &Value) -> Value {
    let mut out = Map::new();
    if let Some(obj) = report.as_object() {
        for (k, v) in obj {
            if k != "by_question" {
                out.insert(k.clone(), v.clone());
            }
        }
    }
    Value::Object(out)
}

// ---------------------------------------------------------------------------
// 2. compare_observations (scripts/unridden/compare_observations.py)
// ---------------------------------------------------------------------------

fn observation_answer_of(answer: &Map<String, Value>, context: &str) -> Result<Value> {
    match require_str(answer, "type", context)? {
        "choice" => Ok(Value::String(
            require_str(answer, "choice", context)?.to_owned(),
        )),
        "noul" => {
            let p_true = require_f64(
                answer.get("noul").unwrap_or(&Value::Null),
                &format!("{context}.noul"),
            )?;
            Ok(Value::Bool(p_true >= 0.5))
        }
        "score" => {
            let probs = require_prob_map(
                answer.get("probabilities").unwrap_or(&Value::Null),
                &format!("{context}.probabilities"),
            )?;
            Ok(Value::String(argmax_prob_key(&probs, context)?))
        }
        other => Err(CompareError::invalid(format!(
            "{context}: unsupported answer type {other:?}"
        ))),
    }
}

fn observation_probabilities(
    answer: &Map<String, Value>,
    context: &str,
) -> Result<Vec<(String, f64)>> {
    if require_str(answer, "type", context)? == "noul" {
        let p_true = require_f64(
            answer.get("noul").unwrap_or(&Value::Null),
            &format!("{context}.noul"),
        )?;
        Ok(vec![("true".to_owned(), p_true)])
    } else {
        require_prob_map(
            answer.get("probabilities").unwrap_or(&Value::Null),
            &format!("{context}.probabilities"),
        )
    }
}

type CaseKey = (String, String);
type ObservationRows = (Vec<CaseKey>, HashMap<CaseKey, Map<String, Value>>);
type RequestQuestions = HashMap<String, (QuestionKind, Vec<String>)>;

fn load_unique_observation_rows(path: &Path, side: &str) -> Result<ObservationRows> {
    let rows = load_jsonl(path)?;
    let mut order = Vec::with_capacity(rows.len());
    let mut map = HashMap::with_capacity(rows.len());
    for (idx, row) in rows.into_iter().enumerate() {
        let ctx = format!("{side} row {idx}");
        let obj = require_object(&row, &ctx)?.clone();
        let suite = require_str(&obj, "suite", &ctx)?.to_owned();
        let case = require_str(&obj, "case", &ctx)?.to_owned();
        if suite.is_empty() || case.is_empty() {
            return Err(CompareError::invalid(format!(
                "{}: {ctx} has empty suite or case",
                path.display()
            )));
        }
        let key = (suite, case);
        if map.insert(key.clone(), obj).is_some() {
            return Err(CompareError::invalid(format!(
                "{}: {side} observations contain duplicate case ({:?}, {:?})",
                path.display(),
                key.0,
                key.1
            )));
        }
        order.push(key);
    }
    Ok((order, map))
}

fn validate_matching_requests(
    old_req_val: &Value,
    new_req_val: &Value,
    answers: &Map<String, Value>,
    case_ctx: &str,
) -> Result<RequestQuestions> {
    let old_req = require_object(old_req_val, &format!("left {case_ctx}.request"))?;
    let new_req = require_object(new_req_val, &format!("right {case_ctx}.request"))?;

    let old_state = old_req
        .get("state")
        .filter(|v| !v.is_null())
        .ok_or_else(|| {
            CompareError::invalid(format!("left {case_ctx}.request is missing 'state'"))
        })?;
    let new_state = new_req
        .get("state")
        .filter(|v| !v.is_null())
        .ok_or_else(|| {
            CompareError::invalid(format!("right {case_ctx}.request is missing 'state'"))
        })?;
    if old_state != new_state {
        return Err(CompareError::invalid(format!(
            "{case_ctx}: request.state differs between left and right"
        )));
    }

    let old_questions = require_object(
        old_req.get("questions").unwrap_or(&Value::Null),
        &format!("left {case_ctx}.request.questions"),
    )?;
    let new_questions = require_object(
        new_req.get("questions").unwrap_or(&Value::Null),
        &format!("right {case_ctx}.request.questions"),
    )?;
    if old_questions.is_empty() || old_questions.keys().any(String::is_empty) {
        return Err(CompareError::invalid(format!(
            "left {case_ctx}.request.questions must be nonempty with nonempty question IDs"
        )));
    }
    if new_questions.is_empty() || new_questions.keys().any(String::is_empty) {
        return Err(CompareError::invalid(format!(
            "right {case_ctx}.request.questions must be nonempty with nonempty question IDs"
        )));
    }
    if old_questions.len() != new_questions.len()
        || !old_questions
            .keys()
            .all(|qid| new_questions.contains_key(qid))
    {
        return Err(CompareError::invalid(format!(
            "{case_ctx}: request.questions keys differ between left and right"
        )));
    }
    if old_questions.len() != answers.len()
        || !old_questions.keys().all(|qid| answers.contains_key(qid))
    {
        return Err(CompareError::invalid(format!(
            "{case_ctx}: request.questions keys do not match response.answers"
        )));
    }

    let mut parsed = HashMap::with_capacity(old_questions.len());
    for (qid, old_q) in old_questions {
        let new_q = &new_questions[qid];
        let (old_parsed, old_keys) =
            parse_observation_question(old_q, &format!("left {case_ctx}.request.questions.{qid}"))
                .map_err(|err| CompareError::invalid(err.to_string()))?;
        let (new_parsed, new_keys) =
            parse_observation_question(new_q, &format!("right {case_ctx}.request.questions.{qid}"))
                .map_err(|err| CompareError::invalid(err.to_string()))?;
        if !observation_questions_match(&old_parsed, &new_parsed) || old_keys != new_keys {
            return Err(CompareError::invalid(format!(
                "{case_ctx}: request question {qid:?} differs between left and right"
            )));
        }
        parsed.insert(qid.clone(), (old_parsed.kind(), old_keys));
    }
    Ok(parsed)
}

fn index_case_outcomes<'a>(
    obj: &'a Map<String, Value>,
    side: &str,
    case_ctx: &str,
) -> Result<Option<HashMap<&'a str, &'a Map<String, Value>>>> {
    let Some(val) = obj.get("outcomes") else {
        return Ok(None);
    };
    let list = val.as_array().ok_or_else(|| {
        CompareError::invalid(format!("{side} {case_ctx}.outcomes must be an array"))
    })?;
    let mut map = HashMap::with_capacity(list.len());
    for (o_idx, outcome_val) in list.iter().enumerate() {
        let o_ctx = format!("{side} {case_ctx}.outcomes[{o_idx}]");
        let outcome = require_object(outcome_val, &o_ctx)?;
        let qid = require_str(outcome, "qid", &o_ctx)?;
        if qid.is_empty() {
            return Err(CompareError::invalid(format!(
                "{o_ctx}: qid must be nonempty"
            )));
        }
        if map.insert(qid, outcome).is_some() {
            return Err(CompareError::invalid(format!(
                "{o_ctx}: duplicate outcome for question ID {qid:?}"
            )));
        }
    }
    Ok(Some(map))
}

fn validate_matching_outcome_gold(
    lhs: &Map<String, Value>,
    rhs: &Map<String, Value>,
    ctx: &str,
) -> Result<()> {
    let lhs_kind = require_str(lhs, "type", &format!("left {ctx}"))?;
    let rhs_kind = require_str(rhs, "type", &format!("right {ctx}"))?;
    if lhs_kind != rhs_kind {
        return Err(CompareError::invalid(format!(
            "{ctx}: outcome type differs between left ({lhs_kind:?}) and right ({rhs_kind:?})"
        )));
    }
    let lhs_expected = lhs
        .get("expected")
        .ok_or_else(|| CompareError::invalid(format!("left {ctx}: missing expected")))?;
    let rhs_expected = rhs
        .get("expected")
        .ok_or_else(|| CompareError::invalid(format!("right {ctx}: missing expected")))?;
    let lhs_target = expected_target_key(lhs_kind, lhs_expected, &format!("left {ctx}"))?;
    let rhs_target = expected_target_key(rhs_kind, rhs_expected, &format!("right {ctx}"))?;
    if lhs_expected != rhs_expected || lhs_target != rhs_target {
        return Err(CompareError::invalid(format!(
            "{ctx}: expected gold answer differs between left ({lhs_expected}) and right ({rhs_expected})"
        )));
    }
    Ok(())
}

/// Compare two use-case suite `observations.jsonl` runs question by question.
pub fn compare_observations(left_path: &Path, right_path: &Path) -> Result<Value> {
    let (left_order, left_map) = load_unique_observation_rows(left_path, "left")?;
    let (_, right_map) = load_unique_observation_rows(right_path, "right")?;

    if left_map.len() != right_map.len() || !left_map.keys().all(|k| right_map.contains_key(k)) {
        return Err(CompareError::invalid(
            "the two runs do not cover the same cases",
        ));
    }

    let mut changed: Vec<Value> = Vec::new();
    let mut probability_moves: Vec<f64> = Vec::new();
    let mut logit_moves: Vec<f64> = Vec::new();
    let mut questions: usize = 0;
    let mut identical_logits = true;

    let mut left_latencies: Vec<f64> = Vec::with_capacity(left_order.len());
    let mut right_latencies: Vec<f64> = Vec::with_capacity(left_order.len());
    let mut left_tokens: u64 = 0;
    let mut right_tokens: u64 = 0;

    for key in &left_order {
        let old = &left_map[key];
        let new = &right_map[key];
        let case_ctx = format!("({}, {})", key.0, key.1);
        if require_str(old, "status", &case_ctx)? != "ok"
            || require_str(new, "status", &case_ctx)? != "ok"
        {
            return Err(CompareError::invalid(format!(
                "{case_ctx} did not succeed in both runs"
            )));
        }

        left_latencies.push(require_f64(
            old.get("latency_ms").unwrap_or(&Value::Null),
            &format!("left {case_ctx}.latency_ms"),
        )?);
        right_latencies.push(require_f64(
            new.get("latency_ms").unwrap_or(&Value::Null),
            &format!("right {case_ctx}.latency_ms"),
        )?);

        let old_resp = require_object(
            old.get("response").unwrap_or(&Value::Null),
            &format!("left {case_ctx}.response"),
        )?;
        let new_resp = require_object(
            new.get("response").unwrap_or(&Value::Null),
            &format!("right {case_ctx}.response"),
        )?;

        left_tokens = left_tokens
            .checked_add(require_u64(
                old_resp
                    .get("usage")
                    .and_then(|u| u.get("input_tokens"))
                    .unwrap_or(&Value::Null),
                &format!("left {case_ctx}.response.usage.input_tokens"),
            )?)
            .ok_or_else(|| CompareError::invalid("left input_tokens overflow"))?;
        right_tokens = right_tokens
            .checked_add(require_u64(
                new_resp
                    .get("usage")
                    .and_then(|u| u.get("input_tokens"))
                    .unwrap_or(&Value::Null),
                &format!("right {case_ctx}.response.usage.input_tokens"),
            )?)
            .ok_or_else(|| CompareError::invalid("right input_tokens overflow"))?;

        let old_answers = require_object(
            old_resp.get("answers").unwrap_or(&Value::Null),
            &format!("left {case_ctx}.response.answers"),
        )?;
        let new_answers = require_object(
            new_resp.get("answers").unwrap_or(&Value::Null),
            &format!("right {case_ctx}.response.answers"),
        )?;
        if old_answers.keys().any(String::is_empty) || new_answers.keys().any(String::is_empty) {
            return Err(CompareError::invalid(format!(
                "{case_ctx}: response.answers contains an empty question ID"
            )));
        }
        if old_answers.len() != new_answers.len()
            || !old_answers.keys().all(|qid| new_answers.contains_key(qid))
        {
            return Err(CompareError::invalid(format!(
                "{case_ctx}: response.answers question IDs differ between left and right"
            )));
        }

        let old_diags = require_object(
            old_resp.get("diagnostics").unwrap_or(&Value::Null),
            &format!("left {case_ctx}.response.diagnostics"),
        )?;
        let new_diags = require_object(
            new_resp.get("diagnostics").unwrap_or(&Value::Null),
            &format!("right {case_ctx}.response.diagnostics"),
        )?;
        if old_diags.len() != old_answers.len()
            || !old_answers.keys().all(|qid| old_diags.contains_key(qid))
        {
            return Err(CompareError::invalid(format!(
                "left {case_ctx}: response.diagnostics question IDs do not match response.answers"
            )));
        }
        if new_diags.len() != new_answers.len()
            || !new_answers.keys().all(|qid| new_diags.contains_key(qid))
        {
            return Err(CompareError::invalid(format!(
                "right {case_ctx}: response.diagnostics question IDs do not match response.answers"
            )));
        }

        let request_questions = match (old.get("request"), new.get("request")) {
            (None, None) => None,
            (Some(_), None) | (None, Some(_)) => {
                return Err(CompareError::invalid(format!(
                    "{case_ctx}: request is present on only one side"
                )));
            }
            (Some(old_req_val), Some(new_req_val)) => Some(validate_matching_requests(
                old_req_val,
                new_req_val,
                old_answers,
                &case_ctx,
            )?),
        };

        let old_outcomes = index_case_outcomes(old, "left", &case_ctx)?;
        let new_outcomes = index_case_outcomes(new, "right", &case_ctx)?;
        if let Some(ref out) = old_outcomes
            && !out.keys().all(|qid| old_answers.contains_key(*qid))
        {
            return Err(CompareError::invalid(format!(
                "left {case_ctx}: outcomes contain question ID not in response.answers"
            )));
        }
        if let Some(ref out) = new_outcomes
            && !out.keys().all(|qid| new_answers.contains_key(*qid))
        {
            return Err(CompareError::invalid(format!(
                "right {case_ctx}: outcomes contain question ID not in response.answers"
            )));
        }
        if let (Some(old_out), Some(new_out)) = (old_outcomes, new_outcomes) {
            if old_out.len() != new_out.len()
                || !old_out.keys().all(|qid| new_out.contains_key(qid))
            {
                return Err(CompareError::invalid(format!(
                    "{case_ctx}: outcomes question IDs differ between left and right"
                )));
            }
            for (qid, lhs) in &old_out {
                let rhs = new_out[qid];
                validate_matching_outcome_gold(lhs, rhs, &format!("{case_ctx}.{qid}"))?;
            }
        }

        for (qid, old_answer_val) in old_answers {
            questions += 1;
            let q_ctx = format!("{case_ctx}.{qid}");
            let old_answer = require_object(old_answer_val, &format!("left {q_ctx}"))?;
            let new_answer = require_object(
                new_answers.get(qid).unwrap_or(&Value::Null),
                &format!("right {q_ctx}"),
            )?;
            let old_type = require_str(old_answer, "type", &format!("left {q_ctx}"))?;
            let new_type = require_str(new_answer, "type", &format!("right {q_ctx}"))?;
            if old_type != new_type {
                return Err(CompareError::invalid(format!(
                    "{q_ctx}: answer type differs between left ({old_type:?}) and right ({new_type:?})"
                )));
            }

            let old_probabilities =
                observation_probabilities(old_answer, &format!("left {q_ctx}"))?;
            let new_probabilities =
                observation_probabilities(new_answer, &format!("right {q_ctx}"))?;
            let prob_move = max_prob_move(&old_probabilities, &new_probabilities, &q_ctx)?;
            probability_moves.push(prob_move);

            let old_raw = require_f64_vec(
                old_diags
                    .get(qid)
                    .and_then(|d| d.get("raw_label_logits"))
                    .unwrap_or(&Value::Null),
                &format!("left {q_ctx}.diagnostics.raw_label_logits"),
            )?;
            let new_raw = require_f64_vec(
                new_diags
                    .get(qid)
                    .and_then(|d| d.get("raw_label_logits"))
                    .unwrap_or(&Value::Null),
                &format!("right {q_ctx}.diagnostics.raw_label_logits"),
            )?;
            let logit_move = max_logit_move(&old_raw, &new_raw, &q_ctx)?;
            if let Some(ref req_qs) = request_questions {
                let (req_kind, req_keys) = &req_qs[qid];
                if old_type != req_kind.as_str() {
                    return Err(CompareError::invalid(format!(
                        "{q_ctx}: answer type {old_type:?} does not match request type {:?}",
                        req_kind.as_str()
                    )));
                }
                if old_raw.len() != req_keys.len() {
                    return Err(CompareError::invalid(format!(
                        "{q_ctx}: raw_label_logits length {} does not match request option count {}",
                        old_raw.len(),
                        req_keys.len()
                    )));
                }
                if *req_kind != QuestionKind::Noul {
                    let prob_keys: HashSet<&str> =
                        old_probabilities.iter().map(|(k, _)| k.as_str()).collect();
                    if prob_keys.len() != req_keys.len()
                        || !req_keys.iter().all(|k| prob_keys.contains(k.as_str()))
                    {
                        return Err(CompareError::invalid(format!(
                            "{q_ctx}: answer probability labels do not match request options"
                        )));
                    }
                }
            }
            logit_moves.push(logit_move);
            if old_raw != new_raw {
                identical_logits = false;
            }

            let before_ans = observation_answer_of(old_answer, &format!("left {q_ctx}"))?;
            let after_ans = observation_answer_of(new_answer, &format!("right {q_ctx}"))?;
            if before_ans != after_ans {
                changed.push(json!({
                    "suite": key.0,
                    "case": key.1,
                    "question": qid,
                    "before": before_ans,
                    "after": after_ans,
                    "probability_move": prob_move,
                }));
            }
        }
    }

    let max_prob_move = probability_moves.iter().copied().fold(0.0_f64, f64::max);
    let max_logit_move = logit_moves.iter().copied().fold(0.0_f64, f64::max);
    let moved_over_0_3 = probability_moves.iter().filter(|&&m| m > 0.3).count();

    let latency_block = |values: &[f64]| -> Value {
        json!({
            "median": median(values),
            "p95": percentile(values, 0.95),
            "total": neumaier_sum(values.iter().copied()),
        })
    };

    Ok(json!({
        "left": left_path.display().to_string(),
        "right": right_path.display().to_string(),
        "questions": questions,
        "bit_identical_logits": identical_logits,
        "changed_answers": changed.len(),
        "maximum_probability_move": max_prob_move,
        "questions_moved_over_0_3": moved_over_0_3,
        "maximum_raw_logit_move": max_logit_move,
        "changes": changed,
        "latency_ms": {
            "before": latency_block(&left_latencies),
            "after": latency_block(&right_latencies),
        },
        "input_tokens": {
            "before": left_tokens,
            "after": right_tokens,
        },
    }))
}

/// Compact stdout summary of a `compare_observations` report (omitting `changes`).
pub fn compare_observations_summary(report: &Value) -> Value {
    let mut out = Map::new();
    if let Some(obj) = report.as_object() {
        for (k, v) in obj {
            if k != "changes" {
                out.insert(k.clone(), v.clone());
            }
        }
    }
    Value::Object(out)
}

// ---------------------------------------------------------------------------
// 3. compare_competitor_outcomes (scripts/unridden/compare_competitor_outcomes.py)
// ---------------------------------------------------------------------------

type OutcomeKey = (String, String, String);
type OutcomeMap = BTreeMap<OutcomeKey, Map<String, Value>>;

fn load_outcomes(path: &Path) -> Result<OutcomeMap> {
    let rows = load_jsonl(path)?;
    let mut seen_cases: HashSet<(String, String)> = HashSet::with_capacity(rows.len());
    let mut outcomes = BTreeMap::new();
    for (idx, row) in rows.into_iter().enumerate() {
        let ctx = format!("{}:row {idx}", path.display());
        let obj = require_object(&row, &ctx)?;
        let suite = require_str(obj, "suite", &ctx)?.to_owned();
        let case = require_str(obj, "case", &ctx)?.to_owned();
        if suite.is_empty() || case.is_empty() {
            return Err(CompareError::invalid(format!(
                "{ctx}: suite and case must be nonempty"
            )));
        }
        if !seen_cases.insert((suite.clone(), case.clone())) {
            return Err(CompareError::invalid(format!(
                "{ctx}: duplicate case ({suite:?}, {case:?})"
            )));
        }
        if require_str(obj, "status", &ctx)? != "ok" {
            continue;
        }
        let list = obj
            .get("outcomes")
            .and_then(Value::as_array)
            .ok_or_else(|| CompareError::invalid(format!("{ctx}: missing outcomes array")))?;
        for (o_idx, outcome_val) in list.iter().enumerate() {
            let o_ctx = format!("{ctx}.outcomes[{o_idx}]");
            let outcome = require_object(outcome_val, &o_ctx)?.clone();
            let qid = require_str(&outcome, "qid", &o_ctx)?.to_owned();
            if qid.is_empty() {
                return Err(CompareError::invalid(format!(
                    "{o_ctx}: qid must be nonempty"
                )));
            }
            let key = (suite.clone(), case.clone(), qid);
            if outcomes.insert(key.clone(), outcome).is_some() {
                return Err(CompareError::invalid(format!(
                    "{o_ctx}: duplicate outcome for ({:?}, {:?}, {:?})",
                    key.0, key.1, key.2
                )));
            }
        }
    }
    Ok(outcomes)
}

fn expected_target_key(kind: &str, expected: &Value, context: &str) -> Result<String> {
    match kind {
        "noul" => {
            let flag = expected.as_bool().ok_or_else(|| {
                CompareError::invalid(format!("{context}: noul expected must be a boolean"))
            })?;
            Ok(if flag { "true" } else { "false" }.to_owned())
        }
        "choice" => expected.as_str().map(str::to_owned).ok_or_else(|| {
            CompareError::invalid(format!("{context}: choice expected must be a string"))
        }),
        "score" => Ok(require_u64(expected, &format!("{context}.expected"))?.to_string()),
        other => Err(CompareError::invalid(format!(
            "{context}: unsupported outcome type {other:?}"
        ))),
    }
}

/// Verify that an outcome's `correct` boolean agrees with `(got, expected)` whenever
/// `got` and `expected` are present, matching `research::score_answer` /
/// `run_usecase_suites.py::score_answer` exact equality semantics across `choice`,
/// `noul`, and `score` (where `score` stores argmax integer levels in `got`/`expected`,
/// continuous expected value in `score`, and separate tolerance in `within_tolerance`).
fn validate_outcome_correct(
    outcome: &Map<String, Value>,
    reported_correct: bool,
    context: &str,
) -> Result<()> {
    let Some(got) = outcome.get("got") else {
        return Ok(());
    };
    let Some(expected) = outcome.get("expected") else {
        return Ok(());
    };
    let kind = require_str(outcome, "type", context)?;
    let computed_correct = match kind {
        "choice" => {
            let exp = expected.as_str().ok_or_else(|| {
                CompareError::invalid(format!("{context}: choice expected must be a string"))
            })?;
            let actual = got.as_str().ok_or_else(|| {
                CompareError::invalid(format!("{context}: choice got must be a string"))
            })?;
            actual == exp
        }
        "noul" => {
            let exp = expected.as_bool().ok_or_else(|| {
                CompareError::invalid(format!("{context}: noul expected must be a boolean"))
            })?;
            let actual = got.as_bool().ok_or_else(|| {
                CompareError::invalid(format!("{context}: noul got must be a boolean"))
            })?;
            actual == exp
        }
        "score" => {
            let exp = require_u64(expected, &format!("{context}.expected"))?;
            let actual = require_u64(got, &format!("{context}.got"))?;
            actual == exp
        }
        other => {
            return Err(CompareError::invalid(format!(
                "{context}: unsupported outcome type {other:?}"
            )));
        }
    };
    if reported_correct != computed_correct {
        return Err(CompareError::invalid(format!(
            "{context}: outcome correct={reported_correct} contradicts got={got} and expected={expected} for type {kind:?}"
        )));
    }
    Ok(())
}

fn side_metrics(outcomes: &[&Map<String, Value>]) -> Result<Value> {
    let mut correct = Vec::with_capacity(outcomes.len());
    let mut confidence = Vec::with_capacity(outcomes.len());
    let mut noul_brier_vals = Vec::new();
    let mut multiclass = Vec::with_capacity(outcomes.len());
    let mut conf_correct = Vec::new();
    let mut conf_incorrect = Vec::new();

    for (idx, item) in outcomes.iter().enumerate() {
        let ctx = format!("outcome[{idx}]");
        let is_correct = require_bool(item, "correct", &ctx)?;
        let conf = require_f64(
            item.get("confidence").unwrap_or(&Value::Null),
            &format!("{ctx}.confidence"),
        )?;
        let kind = require_str(item, "type", &ctx)?;
        let expected = item
            .get("expected")
            .ok_or_else(|| CompareError::invalid(format!("{ctx}: missing expected")))?;
        let probs = require_prob_map(
            item.get("probabilities").unwrap_or(&Value::Null),
            &format!("{ctx}.probabilities"),
        )?;

        correct.push(is_correct);
        confidence.push(conf);
        if is_correct {
            conf_correct.push(conf);
        } else {
            conf_incorrect.push(conf);
        }

        if kind == "noul" {
            let p_true = probs
                .iter()
                .find(|(k, _)| k == "true")
                .map(|(_, v)| *v)
                .ok_or_else(|| {
                    CompareError::invalid(format!("{ctx}: noul probabilities missing \"true\""))
                })?;
            let exp_flag = expected.as_bool().ok_or_else(|| {
                CompareError::invalid(format!("{ctx}: noul expected must be boolean"))
            })?;
            let target_num = if exp_flag { 1.0 } else { 0.0 };
            noul_brier_vals.push((p_true - target_num).powi(2));
        }

        let target = expected_target_key(kind, expected, &ctx)?;
        let brier = neumaier_sum(probs.iter().map(|(k, v)| {
            let y = if *k == target { 1.0 } else { 0.0 };
            (v - y).powi(2)
        }));
        multiclass.push(brier);
    }

    let acc_vals: Vec<f64> = correct
        .iter()
        .map(|&flag| if flag { 1.0 } else { 0.0 })
        .collect();
    Ok(json!({
        "n": outcomes.len(),
        "accuracy": fmean(&acc_vals),
        "confidence_auroc_for_correctness": auroc(&confidence, &correct),
        "noul_brier": fmean(&noul_brier_vals),
        "multiclass_brier_all_types": fmean(&multiclass),
        "mean_confidence_on_correct": fmean(&conf_correct),
        "mean_confidence_on_incorrect": fmean(&conf_incorrect),
    }))
}

fn by_suite_counts(items: &[Value]) -> Map<String, Value> {
    let mut counts: BTreeMap<String, u64> = BTreeMap::new();
    for item in items {
        if let Some(suite) = item.get("suite").and_then(Value::as_str) {
            *counts.entry(suite.to_owned()).or_insert(0) += 1;
        }
    }
    counts
        .into_iter()
        .map(|(k, v)| (k, Value::from(v)))
        .collect()
}

/// Compare two use-case suite runs question-by-question scored by outcome.
pub fn compare_competitor_outcomes(
    left_path: &Path,
    right_path: &Path,
    left_name: &str,
    right_name: &str,
) -> Result<Value> {
    if left_name.trim().is_empty() || right_name.trim().is_empty() {
        return Err(CompareError::invalid(
            "left_name and right_name must be nonempty",
        ));
    }
    if left_name == right_name {
        return Err(CompareError::invalid(format!(
            "left_name and right_name must be distinct (both are {left_name:?})"
        )));
    }
    let left = load_outcomes(left_path)?;
    let right = load_outcomes(right_path)?;

    let shared: Vec<&(String, String, String)> =
        left.keys().filter(|k| right.contains_key(*k)).collect();

    let mut only_left: Vec<Value> = Vec::new();
    let mut only_right: Vec<Value> = Vec::new();
    let mut both_right: usize = 0;
    let mut both_wrong: usize = 0;

    for key in &shared {
        let lhs = &left[*key];
        let rhs = &right[*key];
        let ctx = format!("({}, {}, {})", key.0, key.1, key.2);
        validate_matching_outcome_gold(lhs, rhs, &ctx)?;
        let lhs_ok = require_bool(lhs, "correct", &format!("left {ctx}"))?;
        let rhs_ok = require_bool(rhs, "correct", &format!("right {ctx}"))?;
        validate_outcome_correct(lhs, lhs_ok, &format!("left {ctx}"))?;
        validate_outcome_correct(rhs, rhs_ok, &format!("right {ctx}"))?;
        if lhs_ok && rhs_ok {
            both_right += 1;
        } else if lhs_ok {
            let mut row = Map::new();
            row.insert("suite".to_owned(), Value::String(key.0.clone()));
            row.insert("case".to_owned(), Value::String(key.1.clone()));
            row.insert("question".to_owned(), Value::String(key.2.clone()));
            row.insert(
                "type".to_owned(),
                lhs.get("type").cloned().unwrap_or(Value::Null),
            );
            row.insert(
                "expected".to_owned(),
                lhs.get("expected").cloned().unwrap_or(Value::Null),
            );
            row.insert(
                format!("{right_name}_got"),
                rhs.get("got").cloned().unwrap_or(Value::Null),
            );
            row.insert(
                format!("{right_name}_confidence"),
                rhs.get("confidence").cloned().unwrap_or(Value::Null),
            );
            only_left.push(Value::Object(row));
        } else if rhs_ok {
            let mut row = Map::new();
            row.insert("suite".to_owned(), Value::String(key.0.clone()));
            row.insert("case".to_owned(), Value::String(key.1.clone()));
            row.insert("question".to_owned(), Value::String(key.2.clone()));
            row.insert(
                "type".to_owned(),
                rhs.get("type").cloned().unwrap_or(Value::Null),
            );
            row.insert(
                "expected".to_owned(),
                rhs.get("expected").cloned().unwrap_or(Value::Null),
            );
            row.insert(
                format!("{left_name}_got"),
                lhs.get("got").cloned().unwrap_or(Value::Null),
            );
            row.insert(
                format!("{left_name}_confidence"),
                lhs.get("confidence").cloned().unwrap_or(Value::Null),
            );
            only_right.push(Value::Object(row));
        } else {
            both_wrong += 1;
        }
    }

    for (side, primary, other) in [("left", &left, &right), ("right", &right, &left)] {
        for (key, outcome) in primary {
            if !other.contains_key(key)
                && outcome.contains_key("got")
                && outcome.contains_key("expected")
                && outcome.contains_key("correct")
            {
                let ctx = format!("{side} ({}, {}, {})", key.0, key.1, key.2);
                let ok = require_bool(outcome, "correct", &ctx)?;
                validate_outcome_correct(outcome, ok, &ctx)?;
            }
        }
    }

    let left_shared: Vec<&Map<String, Value>> = shared.iter().map(|k| &left[*k]).collect();
    let right_shared: Vec<&Map<String, Value>> = shared.iter().map(|k| &right[*k]).collect();

    let mut metrics = Map::new();
    metrics.insert(left_name.to_owned(), side_metrics(&left_shared)?);
    metrics.insert(right_name.to_owned(), side_metrics(&right_shared)?);

    let mut report = Map::new();
    report.insert(
        "left".to_owned(),
        json!({"path": left_path.display().to_string(), "name": left_name}),
    );
    report.insert(
        "right".to_owned(),
        json!({"path": right_path.display().to_string(), "name": right_name}),
    );
    report.insert("scored_questions".to_owned(), Value::from(shared.len()));
    report.insert("both_correct".to_owned(), Value::from(both_right));
    report.insert("both_incorrect".to_owned(), Value::from(both_wrong));
    report.insert(
        format!("only_{left_name}_correct"),
        Value::from(only_left.len()),
    );
    report.insert(
        format!("only_{right_name}_correct"),
        Value::from(only_right.len()),
    );
    report.insert(
        format!("only_{left_name}_correct_by_suite"),
        Value::Object(by_suite_counts(&only_left)),
    );
    report.insert(
        format!("only_{right_name}_correct_by_suite"),
        Value::Object(by_suite_counts(&only_right)),
    );
    report.insert("metrics".to_owned(), Value::Object(metrics));
    report.insert(
        format!("only_{left_name}_correct_questions"),
        Value::Array(only_left),
    );
    report.insert(
        format!("only_{right_name}_correct_questions"),
        Value::Array(only_right),
    );
    Ok(Value::Object(report))
}

/// Compact stdout summary of a `compare_competitor_outcomes` report (omitting `*_correct_questions`).
pub fn compare_competitor_outcomes_summary(report: &Value) -> Value {
    let mut out = Map::new();
    if let Some(obj) = report.as_object() {
        for (k, v) in obj {
            if !k.ends_with("_correct_questions") {
                out.insert(k.clone(), v.clone());
            }
        }
    }
    Value::Object(out)
}
