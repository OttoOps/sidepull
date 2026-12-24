use super::{ChoiceReadout, ChoiceTrial};
use crate::{gate::GateError, mapping::neumaier_sum};
use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
pub struct ChoiceRateFit {
    pub trial: ChoiceTrial,
    pub samples: usize,
    pub requested: usize,
    pub matched: usize,
    pub available: usize,
    pub adjustment: f64,
}

impl ChoiceTrial {
    pub fn match_display_count(
        &self,
        calibration: &[ChoiceReadout],
        requested: usize,
    ) -> Result<ChoiceRateFit, GateError> {
        let samples = calibration.len();
        let p = self.minimum_probability;
        if samples == 0 || requested > samples {
            return Err(GateError::invalid("invalid display count or empty sample"));
        }
        if !(0.5 < p && p < 1.0 && p >= (1.0 + self.minimum_margin) / 2.0) {
            return Err(GateError::invalid(
                "display gate requires an independent margin or has no finite cutoff",
            ));
        }
        let abstain = self
            .source
            .keys
            .iter()
            .position(|key| key == &self.abstain_key)
            .ok_or_else(|| GateError::invalid("missing abstention key"))?;
        let mut edges = Vec::with_capacity(samples);
        let mut current = 0;
        for row in calibration {
            row.validate()?;
            let logits = self.transformed(row)?;
            let displayed = self.score(&logits)?.displayed.is_some();
            current += usize::from(displayed);
            if let Some(edge) = boundary(&logits, abstain, p)? {
                edges.push(edge);
            } else if displayed {
                return Err(precision_error());
            }
        }
        edges.sort_unstable_by(|a, b| b.total_cmp(a));
        let available = edges.len();
        let matched = (0..=available)
            .filter(|&i| i == 0 || i == available || edges[i - 1] != edges[i])
            .min_by_key(|&i| i.abs_diff(requested))
            .unwrap_or(0);
        let adjustment = if current == matched {
            0.0
        } else if matched == 0 {
            edges[0] + 1.0
        } else if matched == available {
            edges[matched - 1] - 1.0
        } else {
            edges[matched - 1].midpoint(edges[matched])
        };
        let mut trial = self.clone();
        trial.offsets[abstain] += adjustment;
        let mut replayed = 0;
        for row in calibration {
            replayed += usize::from(trial.evaluate(row)?.displayed.is_some());
        }
        if replayed != matched {
            return Err(precision_error());
        }
        Ok(ChoiceRateFit {
            trial,
            samples,
            requested,
            matched,
            available,
            adjustment,
        })
    }
}

fn precision_error() -> GateError {
    GateError::invalid("cannot reproduce display count at this precision")
}

fn boundary(z: &[f64], abstain: usize, p: f64) -> Result<Option<f64>, GateError> {
    let active = (0..z.len()).filter(|&i| i != abstain);
    let winner = active
        .clone()
        .max_by(|&i, &j| z[i].total_cmp(&z[j]))
        .ok_or_else(|| GateError::invalid("missing active option"))?;
    let competitors = neumaier_sum(
        active
            .filter(|&i| i != winner)
            .map(|i| (z[i] - z[winner]).exp()),
    );
    let room = (1.0 - p) / p - competitors;
    if room <= 0.0 {
        return Ok(None);
    }
    let edge = z[winner] - z[abstain] + room.ln();
    if !edge.is_finite() {
        return Err(precision_error());
    }
    Ok(Some(edge))
}
