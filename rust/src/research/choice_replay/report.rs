use super::{GateError, best, is_sha256_hex, probability_margin, stable_softmax};
use crate::{mapping::neumaier_sum, native::hash};
use serde::{Deserialize, Serialize};

const WIDTH: usize = 6656;
const KEYS: [&str; 4] = ["broken", "experience", "upkeep", "unclear"];

#[derive(Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Source {
    model_sha256: String,
    runtime_bundle_sha256: String,
    capture_sha256: String,
    rubric_sha256: String,
    label_token_ids: [u32; 4],
    keys: [String; 4],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameters {
    format: String,
    source: Source,
    fit_sha256: String,
    center: Vec<f64>,
    coefficients: Vec<[f64; 4]>,
    gamma: f64,
}

pub struct ReportHead(Parameters);

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    source: Source,
    prompt_sha256: String,
    prompt_tokens: u32,
    generated_tokens: u32,
    reused_tokens: u32,
    logits: [f64; 4],
    last: Vec<f32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReportBinding {
    pub record_sha256: String,
    pub prompt_sha256: String,
    pub prompt_tokens: u32,
}

#[derive(Debug, Serialize)]
pub struct ReportScore {
    pub probabilities: [f64; 4],
    pub winner: &'static str,
    pub confidence: f64,
    pub margin: f64,
    pub active: &'static str,
    pub value: f64,
    pub display: Option<&'static str>,
}

fn invalid() -> GateError {
    GateError::invalid("invalid or unbound offline Report readout")
}

impl ReportHead {
    pub fn open(bytes: &[u8], expected_sha256: &str) -> Result<Self, GateError> {
        if bytes.len() > 1_048_576 || hash(bytes) != expected_sha256 {
            return Err(invalid());
        }
        let head: Parameters = serde_json::from_slice(bytes).map_err(|_| invalid())?;
        let s = &head.source;
        if head.format != "glimmer-report-reader-v1"
            || s.keys != KEYS
            || s.label_token_ids != [45, 46, 47, 48]
            || ![
                &head.fit_sha256,
                &s.model_sha256,
                &s.capture_sha256,
                &s.runtime_bundle_sha256,
                &s.rubric_sha256,
            ]
            .iter()
            .all(|v| is_sha256_hex(v))
            || head.center.len() != WIDTH
            || head.coefficients.len() != WIDTH + 1
            || !head.gamma.is_finite()
            || !head
                .center
                .iter()
                .chain(head.coefficients.iter().flatten())
                .all(|x| x.is_finite())
        {
            return Err(invalid());
        }
        Ok(Self(head))
    }

    pub fn replay(&self, bytes: &[u8], expected: &ReportBinding) -> Result<ReportScore, GateError> {
        if bytes.len() > 262_144 || hash(bytes) != expected.record_sha256 {
            return Err(invalid());
        }
        let row: Observation = serde_json::from_slice(bytes).map_err(|_| invalid())?;
        if row.source != self.0.source
            || row.prompt_sha256 != expected.prompt_sha256
            || !is_sha256_hex(&row.prompt_sha256)
            || row.prompt_tokens == 0
            || row.prompt_tokens != expected.prompt_tokens
            || row.generated_tokens != 0
            || row.reused_tokens != 0
            || row.last.len() != WIDTH
            || row.last.iter().all(|&x| x == 0.0)
            || !row.last.iter().all(|x| x.is_finite())
            || !row.logits.iter().all(|x| x.is_finite())
        {
            return Err(invalid());
        }
        let residual = || {
            row.last
                .iter()
                .zip(&self.0.center)
                .map(|(&h, &mu)| f64::from(h) - mu)
        };
        let norm = neumaier_sum(residual().map(|x| x * x)).sqrt();
        if !norm.is_finite() || norm <= 1e-10 {
            return Err(invalid());
        }
        let weights = &self.0.coefficients;
        let mean = neumaier_sum(row.logits) / 4.;
        let adjusted: [f64; 4] = std::array::from_fn(|i| {
            let shift = neumaier_sum(residual().zip(&weights[1..]).map(|(x, w)| x / norm * w[i]));
            weights[0][i] + shift + self.0.gamma * (row.logits[i] - mean)
        });
        Self::decision(&adjusted)
    }

    fn decision(logits: &[f64; 4]) -> Result<ReportScore, GateError> {
        let p = stable_softmax(logits)?;
        let active = best(&p[..3]);
        let winner = best(&p);
        let value = 2. * p[active] - p[3];
        Ok(ReportScore {
            active: KEYS[active],
            winner: KEYS[winner],
            value,
            display: (value > 1.).then_some(KEYS[active]),
            confidence: p[winner],
            margin: probability_margin(&p)?,
            probabilities: p.try_into().map_err(|_| invalid())?,
        })
    }
}

#[cfg(test)]
mod tests;
