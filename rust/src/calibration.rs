use crate::{
    NativeConfig,
    compiler::*,
    error::*,
    gate::{
        CALIBRATED_CONFIDENCE_FORMULA, EscalationGateConfig, QuestionKind,
        TemperatureCalibrationTable,
    },
    mapping::*,
    native::read,
};
use serde_json::{Value, json};
use std::str::FromStr;

pub const FORMULA: &str = CALIBRATED_CONFIDENCE_FORMULA;

pub(crate) struct Calibration {
    table: TemperatureCalibrationTable,
    gate: EscalationGateConfig,
    binding: Value,
}

impl Calibration {
    pub fn load(c: &NativeConfig) -> Result<Option<Self>> {
        let Some(path) = &c.calibration_table else {
            if c.gate_config.is_some() {
                return Err(config("gate config needs calibration"));
            }
            return Ok(None);
        };
        let bad = || config("invalid calibration table or gate config");
        let gate: EscalationGateConfig = match &c.gate_config {
            Some(p) => {
                let raw = read(p)?;
                if !raw.is_object() {
                    return Err(bad());
                }
                serde_json::from_value(raw).map_err(|_| bad())?
            }
            None => EscalationGateConfig::default(),
        };
        gate.validate().map_err(|_| bad())?;
        let raw_table = read(path)?;
        if !raw_table.is_object() {
            return Err(bad());
        }
        let table: TemperatureCalibrationTable =
            serde_json::from_value(raw_table).map_err(|_| bad())?;
        table.validate().map_err(|_| bad())?;
        let binding = json!({
            "status": table.status,
            "path": path,
            "buckets": table.buckets.len(),
            "model_sha256": table.model_sha256,
            "runtime_sha256": table.runtime_sha256,
            "prompt_version": table.prompt_version,
            "gate": gate,
            "warnings": table.warnings.len()
        });
        Ok(Some(Self {
            table,
            gate,
            binding,
        }))
    }

    pub fn bind(&self, p: &Value) -> Result<()> {
        let (Some(model_sha), Some(runtime_sha)) =
            (p["model_sha256"].as_str(), p["runtime_sha256"].as_str())
        else {
            return Err(config("calibration provenance mismatch"));
        };
        self.table
            .validate_provenance(model_sha, runtime_sha, PROMPT_VERSION)
            .map_err(|err| config(format!("calibration provenance mismatch: {err}")))
    }

    pub fn binding(&self) -> &Value {
        &self.binding
    }

    pub fn annotate(&self, q: &Question, row: &Raw, d: &mut Value) -> Result<bool> {
        let kind = QuestionKind::from_str(q.kind).map_err(|_| internal())?;
        let (key, source) = self
            .table
            .temperature_source(kind, q.keys.len())
            .map_err(|_| internal())?;
        let t = self
            .table
            .temperature_for(kind, q.keys.len())
            .map_err(|_| internal())?;
        let p = softmax(&row.label_logits, t);
        let m = margin(&p);
        let scaled = margin(&row.label_logits) / t;
        check(scaled.is_finite() && p.iter().all(|x| x.is_finite()))?;
        d["calibration"] = json!({
            "confidence_formula": FORMULA,
            "table_status": self.table.status,
            "bucket": key,
            "temperature": t,
            "temperature_source": source,
            "calibrated_probabilities": keyed(&q.keys, &p),
            "calibrated_confidence": p[best(&p)],
            "calibrated_probability_margin": m,
            "scaled_logit_margin": scaled,
            "calibrated_normalized_entropy": entropy(&p)
        });
        let gate = &self.gate;
        let (action, reason) = if row.allowed_label_mass < gate.min_coverage {
            ("escalate", "low_coverage")
        } else if m >= gate.high_margin_threshold {
            ("accept_primary", "high_calibrated_margin")
        } else if q.kind == "noul"
            || m < gate.low_margin_threshold && !gate.probe_before_escalate_on_low_margin
        {
            ("escalate", "low_calibrated_margin")
        } else {
            ("run_permutation_probe", "borderline_margin")
        };
        d["gate"] = json!({"action": action, "reason": reason});
        Ok(action == "run_permutation_probe")
    }

    pub fn probe(
        &self,
        q: &Question,
        primary: &Raw,
        rev: &Question,
        row: &Raw,
        d: &mut Value,
    ) -> Result<()> {
        let p = softmax(&primary.label_logits, 1.);
        let mut r = softmax(&row.label_logits, 1.);
        let winner = best(&r);
        check(
            q.entries.iter().rev().eq(&rev.entries)
                && (q.kind == "score" || q.keys.iter().rev().eq(&rev.keys)),
        )?;
        if q.kind == "choice" || q.entries != rev.entries {
            r.reverse()
        }
        let perm = if q.kind == "choice" {
            &rev.keys[winner]
        } else {
            &q.keys[best(&r)]
        };
        let flipped = *perm != q.keys[best(&p)];
        let delta: Vec<_> = p.iter().zip(&r).map(|(a, b)| (a - b).abs()).collect();
        let mean: Vec<_> = p.iter().zip(&r).map(|(a, b)| (a + b) * 0.5).collect();
        let tvd = (delta.iter().sum::<f64>() * 0.5).min(1.);
        let m = margin(&mean);
        let (action, reason) = if flipped {
            ("escalate", "permutation_flip")
        } else if tvd > self.gate.max_tvd_threshold {
            ("escalate", "permutation_tvd")
        } else if m < self.gate.post_probe_margin_threshold {
            ("escalate", "low_post_probe_margin")
        } else {
            ("accept_primary", "permutation_stable")
        };
        d["gate"] = json!({
            "action": action,
            "reason": reason,
            "probe": {
                "flipped": flipped,
                "permuted_top1": perm,
                "max_probability_delta": delta[best(&delta)],
                "total_variation_distance": tvd,
                "post_probe_margin": m,
                "post_probe_entropy": entropy(&mean),
                "realigned_probabilities": keyed(&q.keys, &r),
                "prompt_sha256": row.prompt_sha256,
                "processed_tokens": row.processed_tokens,
                "generated_tokens": 0
            }
        });
        Ok(())
    }
}
