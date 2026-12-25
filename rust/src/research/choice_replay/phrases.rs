use super::{
    GLIMMER_PROMPT_VERSION, GateError, ReplayScore, best, is_sha256_hex, layout::valid_text,
    probability_margin, stable_softmax,
};
use crate::{compiler::Question, native::hash};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::HashSet;

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhraseLayout {
    pub state: String,
    pub instructions: String,
    pub phrases: Vec<String>,
    pub unclear: String,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhraseBinding {
    pub model_sha256: String,
    pub runtime_sha256: String,
    pub content_sha256: String,
    pub prompt_sha256: String,
    pub prompt_tokens: u64,
    pub label_token_ids: Vec<u32>,
}

pub struct PhrasePrompt<'a> {
    layout: &'a PhraseLayout,
    question: Value,
    content_sha256: String,
}

pub struct PhraseReadout<'a> {
    phrases: &'a [String],
    logits: Vec<f64>,
}

#[derive(Debug, Serialize)]
pub struct PhraseScore {
    pub score: ReplayScore,
    pub probabilities: Vec<f64>,
    pub active: String,
    pub active_probability: f64,
}

fn invalid() -> GateError {
    GateError::invalid("invalid phrase layout or mismatched unadapted readout")
}

fn single_line(text: &str) -> bool {
    valid_text(text)
        && !text.chars().any(char::is_control)
        && !text.contains(['\u{2028}', '\u{2029}'])
        && text.trim() == text
}

impl PhraseLayout {
    pub fn compile(&self) -> Result<PhrasePrompt<'_>, GateError> {
        let n = self.phrases.len();
        let mut unique = HashSet::from(["unclear".to_owned()]);
        if !(2..=8).contains(&n)
            || !single_line(&self.state)
            || !(29..=300).contains(&self.state.chars().count())
            || !single_line(&self.instructions)
            || !single_line(&self.unclear)
            || !self.phrases.iter().all(|s| {
                single_line(s)
                    && s.chars().count() <= 32
                    && s.split_whitespace().count() <= 6
                    && self.state.contains(s)
                    && unique.insert(s.to_lowercase())
            })
        {
            return Err(invalid());
        }
        let mut criteria = Map::new();
        for phrase in &self.phrases {
            criteria.insert(phrase.clone(), json!(""));
        }
        criteria.insert("unclear".into(), json!(self.unclear));
        let question = json!({
            "type": "choice", "instructions": self.instructions, "criteria": criteria
        });
        let labels = (0..=n)
            .map(|i| json!((b'A' + i as u8) as char))
            .collect::<Vec<_>>();
        let parsed =
            Question::parse("name", &question, &labels, "questions.name").map_err(|_| invalid())?;
        if parsed.keys[..n] != self.phrases || parsed.keys[n] != "unclear" {
            return Err(invalid());
        }
        let payload = parsed.payload(&self.state, false, None, GLIMMER_PROMPT_VERSION);
        Ok(PhrasePrompt {
            layout: self,
            question,
            content_sha256: hash(
                payload["messages"][0]["content"]
                    .as_str()
                    .ok_or_else(invalid)?,
            ),
        })
    }
}

impl<'a> PhrasePrompt<'a> {
    pub fn content_sha256(&self) -> &str {
        &self.content_sha256
    }

    pub fn request(&self) -> Value {
        json!({"state": self.layout.state, "questions": {"name": self.question}})
    }

    pub fn verify(
        &self,
        pin: &PhraseBinding,
        diagnostic: &Value,
    ) -> Result<PhraseReadout<'a>, GateError> {
        let width = self.layout.phrases.len() + 1;
        let tokens = diagnostic["token_mapping"]
            .as_object()
            .ok_or_else(invalid)?;
        if ![&pin.model_sha256, &pin.runtime_sha256, &pin.prompt_sha256]
            .into_iter()
            .all(|s| is_sha256_hex(s))
            || pin.content_sha256 != self.content_sha256
            || pin.prompt_tokens == 0
            || pin.label_token_ids.len() != width
            || pin.label_token_ids.iter().collect::<HashSet<_>>().len() != width
            || tokens.len() != width
            || !pin.label_token_ids.iter().enumerate().all(|(i, &id)| {
                tokens
                    .get(&char::from(b'A' + i as u8).to_string())
                    .and_then(Value::as_u64)
                    == Some(u64::from(id))
            })
            || diagnostic["model_sha256"] != pin.model_sha256
            || diagnostic["runtime_sha256"] != pin.runtime_sha256
            || diagnostic["prompt_sha256"] != pin.prompt_sha256
            || diagnostic["prompt_tokens"] != pin.prompt_tokens
            || diagnostic["prompt_version"] != GLIMMER_PROMPT_VERSION
            || diagnostic.get("adapter_sha256").is_some()
            || diagnostic["execution_mode"] != "full"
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
            .filter(|v| v.len() == width)
            .ok_or_else(invalid)?
            .iter()
            .map(|v| v.as_f64().filter(|x| x.is_finite()).ok_or_else(invalid))
            .collect::<Result<_, _>>()?;
        Ok(PhraseReadout {
            phrases: &self.layout.phrases,
            logits,
        })
    }
}

impl PhraseReadout<'_> {
    pub fn evaluate(
        &self,
        [scale, blank, chars, words]: [f64; 4],
    ) -> Result<PhraseScore, GateError> {
        if scale <= 0.0 || ![scale, blank, chars, words].iter().all(|x| x.is_finite()) {
            return Err(invalid());
        }
        let n = self.phrases.len();
        let mean = self.logits.iter().sum::<f64>() / self.logits.len() as f64;
        let z: Vec<_> = self
            .logits
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let bias = self.phrases.get(i).map_or(blank, |s| {
                    chars * (s.chars().count() as f64 / 32.)
                        + words * (s.split_whitespace().count() as f64 / 6.)
                });
                (v - mean) * scale + bias
            })
            .collect();
        let p = stable_softmax(&z)?;
        let top = best(&p);
        let active = best(&p[..n]);
        let margin = probability_margin(&p)?;
        let winner = if top == n {
            "unclear".into()
        } else {
            format!("c{}", top + 1)
        };
        let displayed = (top != n && p[top] >= 0.60 && margin >= 0.15).then(|| winner.clone());
        Ok(PhraseScore {
            score: ReplayScore {
                winner,
                probability: p[top],
                margin,
                displayed,
            },
            active: format!("c{}", active + 1),
            active_probability: p[active],
            probabilities: p,
        })
    }
}
