mod excerpt;
pub use excerpt::{FrozenExcerpt, RankedExcerpt};
mod layout;
pub use layout::{ChoiceLayout, FrozenPrompt, PreparedChoice, VerifiedChoice};
mod panel;
mod phrases;
pub use phrases::{PhraseBinding, PhraseLayout, PhrasePrompt, PhraseReadout, PhraseScore};
mod rate;
pub use panel::{
    ChoiceBounds, ChoiceDelta, ChoiceEffect, ChoiceOutcome, ChoicePanel, ChoiceRanks, ChoiceRun,
};

pub use rate::ChoiceRateFit;

use crate::{
    Engine, GLIMMER_PROMPT_VERSION, PREPARED_VERSION, PreparedDecision,
    gate::{GateError, is_sha256_hex, probability_margin, stable_softmax},
    mapping::best,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashSet;

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChoiceSource {
    pub model_sha256: String,
    pub runtime_sha256: String,
    pub adapter_sha256: String,
    pub rubric_sha256: String,
    pub prompt_version: String,
    pub renderer_version: String,
    pub keys: Vec<String>,
}

impl ChoiceSource {
    fn prepared(engine: &Engine, handle: &PreparedDecision) -> Result<Self, GateError> {
        let invalid = || GateError::invalid("expected a valid adapted choice handle");
        engine.validate(handle).map_err(|_| invalid())?;
        if handle.question.kind != "choice" {
            return Err(invalid());
        }
        let adapter = handle.adapter_sha256().ok_or_else(invalid)?;
        Ok(Self {
            model_sha256: engine.profile()["model_sha256"]
                .as_str()
                .ok_or_else(invalid)?
                .into(),
            runtime_sha256: engine.profile()["runtime_sha256"]
                .as_str()
                .ok_or_else(invalid)?
                .into(),
            prompt_version: PREPARED_VERSION.into(),
            renderer_version: engine.prompt_version().into(),
            adapter_sha256: adapter.into(),
            rubric_sha256: handle.rubric_sha256(),
            keys: handle.question.keys.clone(),
        })
    }

    fn validate(&self) -> Result<(), GateError> {
        let keys = &self.keys;
        if ![
            &self.model_sha256,
            &self.runtime_sha256,
            &self.adapter_sha256,
            &self.rubric_sha256,
        ]
        .iter()
        .all(|s| is_sha256_hex(s))
            || self.prompt_version != PREPARED_VERSION
            || self.renderer_version != GLIMMER_PROMPT_VERSION
            || !(2..=26).contains(&keys.len())
            || keys.iter().any(String::is_empty)
            || keys.iter().collect::<HashSet<_>>().len() != keys.len()
        {
            return Err(GateError::invalid("invalid prepared choice source"));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChoiceReadout {
    pub source: ChoiceSource,
    pub logits: Vec<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChoiceTrial {
    pub source: ChoiceSource,
    pub logit_scale: f64,
    pub offsets: Vec<f64>,
    pub abstain_key: String,
    pub minimum_probability: f64,
    pub minimum_margin: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ReplayScore {
    pub winner: String,
    pub probability: f64,
    pub margin: f64,
    pub displayed: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ChoiceComparison {
    pub original: ReplayScore,
    pub alternative: ReplayScore,
}

impl ChoiceReadout {
    pub fn capture(
        engine: &Engine,
        handle: &PreparedDecision,
        diagnostic: &Value,
    ) -> Result<Self, GateError> {
        let invalid = || GateError::invalid("expected an adapted prepared choice diagnostic");
        let source = ChoiceSource::prepared(engine, handle)?;
        let tokens = diagnostic["token_mapping"]
            .as_object()
            .ok_or_else(invalid)?;
        let profile = engine.profile();
        let labels = &handle.question.labels;
        if diagnostic["model_sha256"] != source.model_sha256
            || diagnostic["runtime_sha256"] != source.runtime_sha256
            || diagnostic["execution_mode"] != "full"
            || tokens.len() != labels.len()
            || !labels.iter().enumerate().all(|(i, label)| {
                label
                    .as_str()
                    .and_then(|name| tokens.get(name))
                    .and_then(Value::as_u64)
                    .is_some_and(|id| profile["label_token_ids"][i] == id)
            })
            || diagnostic["prompt_version"] != PREPARED_VERSION
            || diagnostic["adapter_sha256"] != source.adapter_sha256
            || diagnostic["generated_tokens"] != 0
            || diagnostic["callbacks_enabled"] != false
            || diagnostic["conditional_score_semantics"]
                != "softmax_over_allowed_single_token_labels_v1"
            || diagnostic["confidence_formula"] != "max_probability_v1"
        {
            return Err(invalid());
        }
        let logits = diagnostic["raw_label_logits"]
            .as_array()
            .ok_or_else(invalid)?
            .iter()
            .map(|v| v.as_f64().ok_or_else(invalid))
            .collect::<Result<_, _>>()?;
        let record = Self { source, logits };
        record.validate()?;
        Ok(record)
    }

    pub fn compare_trials(
        &self,
        baseline: &ChoiceTrial,
        candidate: &ChoiceTrial,
    ) -> Result<ChoiceComparison, GateError> {
        self.validate()?;
        if baseline.abstain_key != candidate.abstain_key {
            return Err(GateError::invalid("prepared choice abstention mismatch"));
        }
        Ok(ChoiceComparison {
            original: baseline.evaluate(self)?,
            alternative: candidate.evaluate(self)?,
        })
    }

    fn validate(&self) -> Result<(), GateError> {
        self.source.validate()?;
        if self.logits.len() != self.source.keys.len() || !self.logits.iter().all(|x| x.is_finite())
        {
            return Err(GateError::invalid("invalid prepared choice logits"));
        }
        Ok(())
    }
}

impl ChoiceTrial {
    pub fn compare(&self, readout: &ChoiceReadout) -> Result<ChoiceComparison, GateError> {
        readout.validate()?;
        let alternative = self.evaluate(readout)?;
        Ok(ChoiceComparison {
            original: self.score(&readout.logits)?,
            alternative,
        })
    }

    fn evaluate(&self, readout: &ChoiceReadout) -> Result<ReplayScore, GateError> {
        self.score(&self.transformed(readout)?)
    }

    fn transformed(&self, readout: &ChoiceReadout) -> Result<Vec<f64>, GateError> {
        if self.source != readout.source {
            return Err(GateError::invalid("prepared choice source mismatch"));
        }
        if self.logit_scale <= 0.
            || !self.logit_scale.is_finite()
            || self.offsets.len() != self.source.keys.len()
            || !self.offsets.iter().all(|x| x.is_finite())
            || !self.source.keys.contains(&self.abstain_key)
            || !(0.0..=1.0).contains(&self.minimum_probability)
            || !(0.0..=1.0).contains(&self.minimum_margin)
        {
            return Err(GateError::invalid("invalid prepared choice trial"));
        }
        let shifted: Vec<_> = readout
            .logits
            .iter()
            .zip(&self.offsets)
            .map(|(value, bias)| value * self.logit_scale + bias)
            .collect();
        Ok(shifted)
    }

    fn score(&self, logits: &[f64]) -> Result<ReplayScore, GateError> {
        self.gate(&stable_softmax(logits)?)
    }

    fn gate(&self, p: &[f64]) -> Result<ReplayScore, GateError> {
        let i = best(p);
        let winner = self.source.keys[i].clone();
        let margin = probability_margin(p)?;
        let displayed = (winner != self.abstain_key
            && p[i] >= self.minimum_probability
            && margin >= self.minimum_margin)
            .then(|| winner.clone());
        Ok(ReplayScore {
            winner,
            probability: p[i],
            margin,
            displayed,
        })
    }
}
