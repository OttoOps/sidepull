use super::{ChoicePanel, ChoiceReadout, ChoiceRun, ChoiceTrial, GateError};
use crate::gate::stable_softmax;
use std::collections::{BTreeSet, HashMap};

pub struct ChoiceRanks {
    pub observed: ChoicePanel,
    pub at_original_count: ChoicePanel,
    pub at_alternative_count: ChoicePanel,
}

struct Row {
    displayed: Option<String>,
    active: Option<String>,
    probability: f64,
}

impl Row {
    fn score(trial: &ChoiceTrial, reading: &ChoiceReadout) -> Result<Self, GateError> {
        let p = stable_softmax(&trial.transformed(reading)?)?;
        let displayed = trial.gate(&p)?.displayed;
        let mut probability = 0.;
        let mut active = None;
        for (key, value) in trial.source.keys.iter().zip(p) {
            if key == &trial.abstain_key {
                continue;
            }
            if value > probability {
                probability = value;
                active = Some(key.clone());
            } else if value == probability {
                active = None;
            }
        }
        Ok(Self {
            displayed,
            active,
            probability,
        })
    }
}

struct Ranking {
    rows: Vec<Row>,
    order: Vec<usize>,
    displayed: Vec<Option<String>>,
    count: usize,
}

impl Ranking {
    fn new(run: &ChoiceRun<'_>, manifest: &HashMap<String, usize>) -> Result<Self, GateError> {
        let rows = run.aligned(manifest, Row::score)?;
        let mut order: Vec<_> = (0..rows.len()).collect();
        order.sort_unstable_by(|&a, &b| rows[b].probability.total_cmp(&rows[a].probability));
        let displayed: Vec<_> = rows.iter().map(|r| r.displayed.clone()).collect();
        let count = displayed.iter().flatten().count();
        let ranked = Self {
            rows,
            order,
            displayed,
            count,
        };
        if ranked.top(count)? != ranked.displayed {
            return Err(GateError::invalid("display gate changes active ranking"));
        }
        Ok(ranked)
    }

    fn top(&self, n: usize) -> Result<Vec<Option<String>>, GateError> {
        let probability = |i: usize| self.rows[self.order[i]].probability;
        if n > 0 && n < self.rows.len() && probability(n - 1) == probability(n) {
            return Err(GateError::invalid(
                "tied active probabilities at display boundary",
            ));
        }
        let mut selected = vec![None; self.rows.len()];
        for &i in &self.order[..n] {
            let key = self.rows[i]
                .active
                .as_ref()
                .ok_or_else(|| GateError::invalid("ambiguous active choice"))?;
            selected[i] = Some(key.clone());
        }
        Ok(selected)
    }
}

impl ChoiceRanks {
    pub fn compare(
        manifest: &[String],
        original: ChoiceRun<'_>,
        alternative: ChoiceRun<'_>,
    ) -> Result<Self, GateError> {
        let rows = ChoicePanel::manifest(manifest, &original, &alternative)?;
        let a = Ranking::new(&original, &rows)?;
        let b = Ranking::new(&alternative, &rows)?;
        let pair = |x, y| ChoicePanel::paired(rows.clone(), original.trial, x, y);
        Ok(Self {
            at_original_count: pair(a.displayed.clone(), b.top(a.count)?),
            at_alternative_count: pair(a.top(b.count)?, b.displayed.clone()),
            observed: pair(a.displayed, b.displayed),
        })
    }

    pub fn changed_rows(&self) -> BTreeSet<usize> {
        self.observed
            .changed_rows()
            .chain(self.at_original_count.changed_rows())
            .chain(self.at_alternative_count.changed_rows())
            .collect()
    }
}
