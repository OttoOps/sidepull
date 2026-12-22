//! Sidepull SemIf JSONL interchange: one row, one Choice question, 2 to 16 options.
//!
//! Mirrors `unridden/api/semif.py` strictly, reusing `compiler.rs` wire validation
//! so state/entry types, control-token rejection, and option-order preservation
//! stay identical to the core decision engine.

use crate::compiler::{clean, fields, render};
use crate::error::{self, Error};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::{
    collections::HashSet,
    fmt,
    fs::{self, OpenOptions},
    io::{self, Write},
    path::Path,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SemIfDirection {
    ToApi,
    FromApi,
}

#[derive(Debug)]
pub enum SemIfError {
    Invalid(String),
    ControlTokens,
    Io(io::Error),
}

impl fmt::Display for SemIfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) => f.write_str(message),
            Self::ControlTokens => {
                f.write_str("state or question text contains model control tokens")
            }
            Self::Io(err) => fmt::Display::fmt(err, f),
        }
    }
}

impl std::error::Error for SemIfError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for SemIfError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<Error> for SemIfError {
    fn from(err: Error) -> Self {
        if err.code == "unsupported_content" {
            Self::ControlTokens
        } else if let Some(field) = err.field {
            Self::Invalid(format!("{} ({field})", err.message))
        } else {
            Self::Invalid(err.message)
        }
    }
}

pub type Result<T> = std::result::Result<T, SemIfError>;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SemIfOption {
    pub id: String,
    pub description: Value,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SemIfRow {
    pub id: String,
    pub state: Value,
    pub question: Value,
    pub options: Vec<SemIfOption>,
}

impl SemIfRow {
    pub fn validate(&self) -> Result<()> {
        if self.id.is_empty() {
            return Err(SemIfError::Invalid("SemIf row id must be nonempty".into()));
        }
        render(&self.state, "semif.state", false)?;
        render(&self.question, "semif.question", true)?;
        if !(2..=16).contains(&self.options.len()) {
            return Err(SemIfError::Invalid(
                "SemIf rows require 2 to 16 valid options".into(),
            ));
        }
        let mut seen = HashSet::with_capacity(self.options.len());
        for (index, option) in self.options.iter().enumerate() {
            if option.id.is_empty() {
                return Err(SemIfError::Invalid(
                    "SemIf option ids must be nonempty".into(),
                ));
            }
            clean(&option.id)?;
            render(
                &option.description,
                &format!("semif.options.{index}.description"),
                true,
            )?;
            if !seen.insert(option.id.as_str()) {
                return Err(SemIfError::Invalid(
                    "SemIf option ids must be unique".into(),
                ));
            }
        }
        Ok(())
    }
}

fn char_offset_to_byte(line: &str, char_idx: usize) -> usize {
    line.char_indices()
        .nth(char_idx)
        .map_or(line.len(), |(byte_idx, _)| byte_idx)
}

fn detect_nonfinite_constant(text: &str, err: &serde_json::Error) -> Option<String> {
    if err.to_string().starts_with("number out of range") {
        return Some("Infinity".into());
    }
    let line = text.lines().nth(err.line().saturating_sub(1))?;
    let start = char_offset_to_byte(line, err.column().saturating_sub(1));
    let token = line[start..]
        .split(|c: char| c.is_ascii_whitespace() || matches!(c, ',' | ']' | '}'))
        .next()
        .unwrap_or("");
    if token == "NaN" || token == "-Infinity" {
        return Some(token.to_owned());
    }
    if token == "Infinity" {
        if line[..start].ends_with('-') {
            return Some("-Infinity".into());
        }
        return Some("Infinity".into());
    }
    None
}

/// Parse strict JSON, explicitly identifying nonfinite constants (`NaN`, `Infinity`, `-Infinity`).
pub fn parse_strict_json(text: &str) -> std::result::Result<Value, String> {
    serde_json::from_str(text).map_err(|err| {
        if let Some(constant) = detect_nonfinite_constant(text, &err) {
            format!("nonfinite JSON constant {constant}")
        } else {
            format!("input contains malformed JSON: {err}")
        }
    })
}

/// Validate a `DecisionRequest` JSON value against the strict wire schema (without
/// requiring a live worker label alphabet).
pub fn validate_decision_request(request: &Value) -> crate::Result<()> {
    fields(request, "model state questions", "body")?;
    if request.get("model").is_some_and(|v| !v.is_string()) {
        return Err(error::invalid("body.model"));
    }
    let state = request
        .get("state")
        .ok_or_else(|| error::invalid("body.state"))?;
    render(state, "body.state", false)?;
    let questions = request
        .get("questions")
        .and_then(Value::as_object)
        .filter(|m| (1..=32).contains(&m.len()) && !m.contains_key(""))
        .ok_or_else(|| error::invalid("body.questions"))?;
    for (id, q) in questions {
        let base_path = format!("body.questions.{id}");
        let kind = match q.get("type").and_then(Value::as_str) {
            Some(kind @ ("choice" | "score" | "noul")) => kind,
            _ => return Err(error::invalid(base_path)),
        };
        let path = format!("{base_path}.{kind}");
        fields(q, "type instructions criteria", &path)?;
        let instructions = q.get("instructions").unwrap_or(&Value::Null);
        render(instructions, &format!("{path}.instructions"), true)?;
        let criteria = q.get("criteria").unwrap_or(&Value::Null);
        let cp = format!("{path}.criteria");
        match kind {
            "choice" => {
                let map = criteria
                    .as_object()
                    .filter(|m| (2..=255).contains(&m.len()) && !m.contains_key(""))
                    .ok_or_else(|| error::invalid(&cp))?;
                for (opt_id, desc) in map {
                    clean(opt_id)?;
                    render(desc, &format!("{cp}.{opt_id}"), true)?;
                }
            }
            "score" => {
                let arr = criteria
                    .as_array()
                    .filter(|a| (2..=10).contains(&a.len()))
                    .ok_or_else(|| error::invalid(&cp))?;
                for (idx, desc) in arr.iter().enumerate() {
                    render(desc, &format!("{cp}.{idx}"), false)?;
                }
            }
            _ => {
                if !criteria.is_null() {
                    fields(criteria, "true false", &cp)?;
                }
                let true_desc = criteria.get("true").unwrap_or(&Value::Null);
                let false_desc = criteria.get("false").unwrap_or(&Value::Null);
                if instructions.is_null() && true_desc.is_null() && false_desc.is_null() {
                    return Err(error::invalid(path));
                }
                render(true_desc, &format!("{cp}.true"), true)?;
                render(false_desc, &format!("{cp}.false"), true)?;
            }
        }
    }
    Ok(())
}

/// Convert one SemIf row JSON object into a `DecisionRequest` JSON object.
pub fn import_semif_row(value: &Value) -> Result<Value> {
    fields(value, "id state question options", "semif")?;
    if !value
        .get("options")
        .and_then(Value::as_array)
        .is_some_and(|opts| opts.iter().all(Value::is_object))
    {
        return Err(SemIfError::Invalid(
            "SemIf rows require 2 to 16 valid option objects".into(),
        ));
    }
    let row: SemIfRow = serde_json::from_value(value.clone()).map_err(|err| {
        SemIfError::Invalid(format!("SemIf rows require 2 to 16 valid options: {err}"))
    })?;
    row.validate()?;

    let mut criteria = Map::new();
    for option in row.options {
        criteria.insert(option.id, option.description);
    }
    let mut question = Map::new();
    question.insert("type".into(), Value::String("choice".into()));
    question.insert("instructions".into(), row.question);
    question.insert("criteria".into(), Value::Object(criteria));

    let mut questions = Map::new();
    questions.insert(row.id, Value::Object(question));

    let mut request = Map::new();
    request.insert("model".into(), Value::String(crate::GEMMA.into()));
    request.insert("state".into(), row.state);
    request.insert("questions".into(), Value::Object(questions));
    Ok(Value::Object(request))
}

/// Convert one `DecisionRequest` JSON object into a SemIf row JSON object.
pub fn export_semif_row(value: &Value) -> Result<Value> {
    validate_decision_request(value)?;
    let questions = value["questions"].as_object().unwrap();
    if questions.len() != 1 {
        return Err(SemIfError::Invalid(
            "SemIf export requires exactly one question".into(),
        ));
    }
    let (question_id, question) = questions.iter().next().unwrap();
    if question["type"].as_str() != Some("choice") {
        return Err(SemIfError::Invalid(
            "SemIf export requires a Choice question".into(),
        ));
    }
    let criteria = question["criteria"].as_object().unwrap();
    if !(2..=16).contains(&criteria.len()) {
        return Err(SemIfError::Invalid(
            "SemIf export requires 2 to 16 options".into(),
        ));
    }
    let options = criteria
        .iter()
        .map(|(option_id, description)| SemIfOption {
            id: option_id.clone(),
            description: description.clone(),
        })
        .collect();
    let row = SemIfRow {
        id: question_id.clone(),
        state: value["state"].clone(),
        question: question.get("instructions").cloned().unwrap_or(Value::Null),
        options,
    };
    row.validate()?;
    Ok(serde_json::to_value(row).expect("SemIfRow serializes"))
}

fn load_jsonl(path: &Path) -> Result<Vec<Value>> {
    let text = fs::read_to_string(path)?;
    let mut values = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let line_number = index + 1;
        if line.trim().is_empty() {
            continue;
        }
        let parsed = parse_strict_json(line).map_err(|detail| {
            SemIfError::Invalid(format!("invalid JSONL at line {line_number}: {detail}"))
        })?;
        values.push(parsed);
    }
    if values.is_empty() {
        return Err(SemIfError::Invalid("input JSONL is empty".into()));
    }
    Ok(values)
}

fn write_jsonl_exclusive(path: &Path, values: &[Value]) -> Result<()> {
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    let outcome = (|| -> io::Result<()> {
        for value in values {
            let line = serde_json::to_string(value)
                .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
            file.write_all(line.as_bytes())?;
            file.write_all(b"\n")?;
        }
        file.flush()
    })();
    if let Err(err) = outcome {
        let _ = fs::remove_file(path);
        return Err(SemIfError::Io(err));
    }
    Ok(())
}

/// Convert a JSONL file between SemIf rows and Sidepull `DecisionRequest` rows.
///
/// Preserves explicit `null` fields (`exclude_none=False`), reports 1-indexed JSONL
/// line numbers on parse errors, refuses empty inputs, and creates `output_path`
/// exclusively (`create_new(true)`).
pub fn convert_jsonl(
    direction: SemIfDirection,
    input_path: &Path,
    output_path: &Path,
) -> Result<usize> {
    let raw = load_jsonl(input_path)?;
    let mut converted = Vec::with_capacity(raw.len());
    for row in &raw {
        let item = match direction {
            SemIfDirection::ToApi => import_semif_row(row)?,
            SemIfDirection::FromApi => export_semif_row(row)?,
        };
        converted.push(item);
    }
    write_jsonl_exclusive(output_path, &converted)?;
    Ok(converted.len())
}
