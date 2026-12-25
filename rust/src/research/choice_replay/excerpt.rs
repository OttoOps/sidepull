mod sentences;

use super::{FrozenPrompt, GateError, is_sha256_hex, layout::valid_text};
use crate::native::hash;
use serde::{Deserialize, Serialize};
use serde_json::json;

const ELLIPSIS: &str = "...";
const MAX_PARTS: usize = 128;

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RankedExcerpt {
    pub selector_sha256: String,
    pub limit_chars: usize,
    pub ends: Vec<usize>,
    pub priority: Vec<usize>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenExcerpt {
    pub projection_sha256: String,
    pub prompt: FrozenPrompt,
}

fn invalid() -> GateError {
    GateError::invalid("invalid ranked excerpt")
}

fn pieces(kept: &[bool]) -> impl Iterator<Item = Option<usize>> {
    kept.iter().enumerate().filter_map(move |(i, &show)| {
        if show {
            Some(Some(i))
        } else if i == 0 || kept[i - 1] {
            Some(None)
        } else {
            None
        }
    })
}

impl RankedExcerpt {
    fn parts<'a>(&self, state: &'a str) -> Result<Vec<&'a str>, GateError> {
        let n = self.ends.len();
        if !is_sha256_hex(&self.selector_sha256)
            || self.limit_chars == 0
            || !(1..=MAX_PARTS).contains(&n)
            || self.ends.last() != Some(&state.len())
            || self.priority.len() != n
            || !valid_text(state)
            || state.trim() != state
            || state.contains("  ")
            || state
                .chars()
                .any(|c| c.is_control() || (c != ' ' && c.is_whitespace()))
        {
            return Err(invalid());
        }
        let mut seen = [false; MAX_PARTS];
        let mut start = 0;
        let mut parts = Vec::with_capacity(n);
        for (&end, &index) in self.ends.iter().zip(&self.priority) {
            let text = state.get(start..end).ok_or_else(invalid)?;
            if text.is_empty()
                || (end < state.len() && state.as_bytes()[end] != b' ')
                || index >= n
                || seen[index]
            {
                return Err(invalid());
            }
            seen[index] = true;
            parts.push(text);
            start = end + 1;
        }
        Ok(parts)
    }

    pub fn sha256(&self, state: &str) -> Result<String, GateError> {
        self.parts(state)?;
        Ok(hash(
            json!([
                "sidepull-ranked-excerpt-v1",
                hash(state),
                self.selector_sha256,
                self.limit_chars,
                self.ends,
                self.priority,
                ELLIPSIS
            ])
            .to_string(),
        ))
    }

    pub fn render(&self, state: &str) -> Result<String, GateError> {
        let parts = self.parts(state)?;
        if state.chars().count() <= self.limit_chars {
            return Ok(state.to_owned());
        }
        let mut kept = vec![false; parts.len()];
        let widths: Vec<usize> = parts.iter().map(|text| text.chars().count()).collect();
        for &index in &self.priority {
            kept[index] = true;
            let width = pieces(&kept)
                .map(|part| part.map_or(ELLIPSIS.len(), |i| widths[i]) + 1)
                .sum::<usize>()
                - 1;
            kept[index] = width <= self.limit_chars;
        }
        if !kept.contains(&true) {
            return Err(invalid());
        }
        Ok(pieces(&kept)
            .map(|part| part.map_or(ELLIPSIS, |i| parts[i]))
            .collect::<Vec<_>>()
            .join(" "))
    }
}
