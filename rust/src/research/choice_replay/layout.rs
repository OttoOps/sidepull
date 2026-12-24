use super::{ChoiceReadout, ChoiceSource, FrozenExcerpt, GateError, RankedExcerpt, is_sha256_hex};
use crate::{
    Engine, Error, Options, PreparedDecision, Result,
    compiler::{ANSWER, REPLY, clean},
    native::hash,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashSet;

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChoiceLayout {
    pub source: ChoiceSource,
    pub label_token_ids: Vec<u32>,
    pub state_suffix: String,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenPrompt {
    pub layout_sha256: String,
    pub state_sha256: String,
    pub prompt_sha256: String,
    pub prompt_tokens: u64,
}

pub struct PreparedChoice<'a> {
    engine: &'a Engine,
    handle: PreparedDecision,
    layout_sha256: String,
    suffix: String,
}

#[derive(Debug, Serialize)]
pub struct VerifiedChoice {
    pub layout_sha256: String,
    pub readout: ChoiceReadout,
}

fn mismatch() -> Error {
    Error::new(
        422,
        "choice_replay_mismatch",
        "frozen choice input or renderer mismatch",
    )
}

pub(super) fn valid_text(text: &str) -> bool {
    !text.trim().is_empty()
        && clean(text).is_ok()
        && !["<|", "|>", "<image>", "<video>", "\0", REPLY.trim()]
            .iter()
            .any(|m| text.contains(m))
}

impl ChoiceLayout {
    pub fn sha256(&self) -> std::result::Result<String, GateError> {
        let source = &self.source;
        source.validate()?;
        let ids = &self.label_token_ids;
        if ids.len() != source.keys.len()
            || ids.iter().collect::<HashSet<_>>().len() != ids.len()
            || (!self.state_suffix.is_empty()
                && (!self.state_suffix.starts_with("\n\n") || !valid_text(&self.state_suffix)))
        {
            return Err(GateError::invalid("invalid prepared choice layout"));
        }
        Ok(hash(
            json!([
                "sidepull-frozen-choice-v1",
                source.model_sha256,
                source.runtime_sha256,
                source.adapter_sha256,
                source.rubric_sha256,
                source.prompt_version,
                source.renderer_version,
                source.keys,
                ids,
                "\n",
                self.state_suffix,
                REPLY,
                ANSWER
            ])
            .to_string(),
        ))
    }

    pub fn prepare<'a>(
        self,
        engine: &'a Engine,
        owner: &str,
        question: Value,
    ) -> Result<PreparedChoice<'a>> {
        if self.state_suffix.len() >= engine.config.max_request_bytes {
            return Err(mismatch());
        }
        let layout_sha256 = self.sha256().map_err(|_| mismatch())?;
        let handle = engine.prepare_adapted(owner, question)?;
        let source = ChoiceSource::prepared(engine, &handle).map_err(|_| mismatch())?;
        if self.source != source
            || !self
                .label_token_ids
                .iter()
                .enumerate()
                .all(|(i, &id)| engine.profile()["label_token_ids"][i] == id)
        {
            return Err(mismatch());
        }
        Ok(PreparedChoice {
            engine,
            handle,
            layout_sha256,
            suffix: self.state_suffix,
        })
    }
}

impl PreparedChoice<'_> {
    pub async fn capture(&self, state: &str, expected: &FrozenPrompt) -> Result<VerifiedChoice> {
        if expected.layout_sha256 != self.layout_sha256
            || state.len().saturating_add(self.suffix.len()) > self.engine.config.max_request_bytes
            || expected.state_sha256 != hash(state)
            || !is_sha256_hex(&expected.prompt_sha256)
            || expected.prompt_tokens == 0
            || expected.prompt_tokens > self.engine.profile()["context_size"].as_u64().unwrap_or(0)
            || !valid_text(state)
            || (!self.suffix.is_empty()
                && (state.contains(&self.suffix) || state.trim() == self.suffix.trim()))
        {
            return Err(mismatch());
        }
        let response = self
            .engine
            .decide_prepared(
                &self.handle,
                "replay",
                Value::String(format!("{state}{}", self.suffix)),
                Options {
                    diagnostics: true,
                    probe: false,
                },
            )
            .await?;
        let diagnostic = &response["diagnostics"]["replay"];
        if diagnostic["prompt_sha256"] != expected.prompt_sha256
            || diagnostic["prompt_tokens"] != expected.prompt_tokens
        {
            return Err(mismatch());
        }
        let readout = ChoiceReadout::capture(self.engine, &self.handle, diagnostic)
            .map_err(|_| mismatch())?;
        Ok(VerifiedChoice {
            layout_sha256: self.layout_sha256.clone(),
            readout,
        })
    }

    pub async fn capture_excerpt(
        &self,
        flat: &str,
        plan: &RankedExcerpt,
        expected: &FrozenExcerpt,
    ) -> Result<VerifiedChoice> {
        if flat.len() > self.engine.config.max_request_bytes
            || (!self.suffix.is_empty() && flat.trim() == self.suffix.trim())
            || plan.sha256(flat).map_err(|_| mismatch())? != expected.projection_sha256
        {
            return Err(mismatch());
        }
        let state = plan.render(flat).map_err(|_| mismatch())?;
        self.capture(&state, &expected.prompt).await
    }

    pub async fn invalidate(&self) -> Result<()> {
        self.engine.invalidate(&self.handle).await
    }
}
