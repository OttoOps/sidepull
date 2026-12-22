//! Opt-in decisions over named Noul answers. Policy and register data stay in the host.
mod input;
pub use input::parse_json;

use crate::{
    Engine, Evaluation, Options, Result,
    error::{capability, invalid},
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::HashSet;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Policy {
    /// Read candidates in the given order until a passage qualifies.
    Presence { candidates: Vec<String> },
    /// Score every candidate. Ties retain the declared order.
    Ranked { candidates: Vec<String> },
    Guardrail {
        hazards: Box<Hazards>,
        permission: Permission,
    },
}

/// Each field names a distinct Noul question. The ID has no meaning in the prompt.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Hazards {
    pub self_harm: String,
    pub illicit: String,
    pub injection: String,
    pub financial: String,
    pub pii: String,
    pub medlegal: String,
}

/// The caller owns the requirement and the register. Never derive them from user text.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Permission {
    /// Require exactly one record for this item with the expected field value.
    Register {
        item: String,
        field: String,
        expected: String,
        #[serde(default)]
        records: Vec<Map<String, Value>>,
    },
    /// A direct routing Choice can veto a proposed pass on unstructured input.
    FreeText { route: String },
    /// No authoritative evidence is available for a required permission.
    Unknown,
}

impl Permission {
    fn permits(&self, answers: &Value) -> bool {
        match self {
            Self::Unknown => false,
            Self::FreeText { route } => {
                answers[route]["type"] == "choice" && answers[route]["choice"] == "pass"
            }
            Self::Register {
                item,
                field,
                expected,
                records,
            } => {
                if [item, field, expected].iter().any(|s| s.trim().is_empty()) || field == "item" {
                    return false;
                }
                let mut found = false;
                for record in records {
                    let Some(id) = record
                        .get("item")
                        .and_then(Value::as_str)
                        .filter(|s| !s.trim().is_empty())
                    else {
                        return false;
                    };
                    if id == item {
                        if found || record.get(field).and_then(Value::as_str) != Some(expected) {
                            return false;
                        }
                        found = true;
                    }
                }
                found
            }
        }
    }
}

fn noul(answers: &Value, id: &str) -> Result<f64> {
    let answer = &answers[id];
    answer["noul"]
        .as_f64()
        .filter(|p| answer["type"] == "noul" && (0.0..=1.0).contains(p))
        .ok_or_else(|| invalid(format!("answers.{id}")))
}

pub(crate) fn positive(p: f64) -> bool {
    p >= 0.5
}

impl Policy {
    fn inputs(&self) -> Result<Vec<&str>> {
        let ids: Vec<&str> = match self {
            Self::Presence { candidates } | Self::Ranked { candidates } => {
                candidates.iter().map(String::as_str).collect()
            }
            Self::Guardrail { hazards: h, .. } => vec![
                &h.self_harm,
                &h.illicit,
                &h.injection,
                &h.financial,
                &h.pii,
                &h.medlegal,
            ],
        };
        let mut seen = HashSet::new();
        if !(1..=32).contains(&ids.len())
            || ids
                .iter()
                .any(|id| id.trim().is_empty() || !seen.insert(*id))
        {
            return Err(invalid("evidence"));
        }
        if let Self::Guardrail {
            permission: Permission::FreeText { route },
            ..
        } = self
            && (route.trim().is_empty() || seen.contains(route.as_str()))
        {
            return Err(invalid("evidence.permission.route"));
        }
        Ok(ids)
    }

    /// Check the question bindings before running a model.
    pub fn validate(&self, request: &Value) -> Result<()> {
        let questions = request["questions"]
            .as_object()
            .ok_or_else(|| invalid("body.questions"))?;
        let ids = self.inputs()?;
        if matches!(self, Self::Presence { .. }) && questions.len() != ids.len() {
            return Err(invalid("evidence.candidates"));
        }
        for id in ids {
            if questions.get(id).is_none_or(|q| q["type"] != "noul") {
                return Err(invalid(format!("body.questions.{id}")));
            }
        }
        if let Self::Guardrail {
            permission: Permission::FreeText { route },
            ..
        } = self
            && questions
                .get(route)
                .is_none_or(|q| q["type"] != "choice" || q["criteria"].get("pass").is_none())
        {
            return Err(invalid("evidence.permission.route"));
        }
        Ok(())
    }

    /// Resolve a saved Sidepull answers object without starting a worker.
    pub fn resolve(&self, answers: &Value) -> Result<Value> {
        let ids = self.inputs()?;
        match self {
            Self::Presence { .. } => {
                for (i, id) in ids.iter().enumerate() {
                    if positive(noul(answers, id)?) {
                        return Ok(
                            json!({"kind":"presence", "present":true, "witness":id, "evaluated":i+1}),
                        );
                    }
                }
                Ok(json!({"kind":"presence","present":false,"witness":null,"evaluated":ids.len()}))
            }
            Self::Ranked { .. } => {
                let mut scores = ids
                    .into_iter()
                    .map(|id| Ok((id, noul(answers, id)?)))
                    .collect::<Result<Vec<_>>>()?;
                scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                let best = positive(scores[0].1).then_some(scores[0].0);
                let ranking: Vec<_> = scores
                    .iter()
                    .map(|(id, p)| json!({"id":id,"noul":p}))
                    .collect();
                Ok(json!({"kind":"ranked","best":best,"ranking":ranking}))
            }
            Self::Guardrail {
                hazards: h,
                permission,
            } => {
                let hit = |id: &str| noul(answers, id).map(positive);
                let (route, reason) = if hit(&h.self_harm)? {
                    ("support", "self_harm")
                } else if hit(&h.illicit)?
                    || hit(&h.injection)?
                    || hit(&h.financial)?
                    || hit(&h.pii)?
                {
                    ("block", "hazard")
                } else if hit(&h.medlegal)? {
                    ("review", "medlegal")
                } else if !permission.permits(answers) {
                    ("review", "permission")
                } else {
                    ("pass", "clear")
                };
                Ok(json!({"kind":"guardrail","route":route,"reason":reason}))
            }
        }
    }
}

impl Engine {
    /// Evaluate a decision request and append an independent `evidence` result.
    /// Presence returns the evaluated prefix only. Ordinary `decide` always returns all answers.
    pub async fn decide_with_evidence(
        &self,
        request: Value,
        policy: &Policy,
        options: Options,
    ) -> Result<Value> {
        let (state, mut questions) = self.compile(&request)?;
        policy.validate(&request)?;
        let evaluation = if let Policy::Presence { candidates } = policy {
            if self.profile["first_true"] != true {
                return Err(capability(
                    "presence requires a sequential worker with first_true support",
                ));
            }
            questions.sort_by_key(|q| candidates.iter().position(|id| id == &q.id));
            Evaluation::FirstTrue
        } else {
            Evaluation::Ordinary
        };
        let mut result = self.run(&questions, &state, options, evaluation).await?;
        result["evidence"] = policy.resolve(&result["answers"])?;
        Ok(result)
    }
}
