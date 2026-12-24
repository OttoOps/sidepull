mod rank;
pub use rank::ChoiceRanks;

use super::{ChoiceReadout, ChoiceTrial, GateError, is_sha256_hex};
use serde::Serialize;
use std::{collections::HashMap, sync::Arc};

pub struct ChoiceRun<'a> {
    pub trial: &'a ChoiceTrial,
    pub rows: &'a [(String, ChoiceReadout)],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct ChoiceDelta {
    pub cases: usize,
    pub changed: usize,
    pub original_shown: usize,
    pub alternative_shown: usize,
    pub hits: i64,
    pub wrong: i64,
    pub swaps: i64,
    pub missed: i64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ChoiceOutcome {
    Hit,
    CorrectBlank,
    Missed,
    Spurious,
    Swap,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct ChoiceBounds {
    pub changed: usize,
    pub unresolved: usize,
    pub lower: i64,
    pub upper: i64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct ChoiceEffect {
    pub index: usize,
    pub original: ChoiceOutcome,
    pub alternative: ChoiceOutcome,
}

impl ChoiceOutcome {
    fn classify(displayed: Option<&str>, truth: &str, abstain: &str) -> Self {
        match displayed {
            None if truth == abstain => Self::CorrectBlank,
            None => Self::Missed,
            Some(key) if key == truth => Self::Hit,
            Some(_) if truth == abstain => Self::Spurious,
            Some(_) => Self::Swap,
        }
    }

    fn add(self, delta: &mut ChoiceDelta, sign: i64) {
        match self {
            Self::Hit => delta.hits += sign,
            Self::CorrectBlank => {}
            Self::Missed => delta.missed += sign,
            Self::Spurious => delta.wrong += sign,
            Self::Swap => {
                delta.wrong += sign;
                delta.swaps += sign;
            }
        }
    }
}

struct Change {
    index: usize,
    before: Option<String>,
    after: Option<String>,
}

impl Change {
    fn effect(&self, truth: &str, abstain: &str) -> ChoiceEffect {
        ChoiceEffect {
            index: self.index,
            original: ChoiceOutcome::classify(self.before.as_deref(), truth, abstain),
            alternative: ChoiceOutcome::classify(self.after.as_deref(), truth, abstain),
        }
    }
}

pub struct ChoicePanel {
    rows: Arc<HashMap<String, usize>>,
    keys: Vec<String>,
    abstain: String,
    changes: Vec<Change>,
    original_shown: usize,
    alternative_shown: usize,
}

impl ChoiceRun<'_> {
    fn aligned<T>(
        &self,
        rows: &HashMap<String, usize>,
        mut map: impl FnMut(&ChoiceTrial, &ChoiceReadout) -> Result<T, GateError>,
    ) -> Result<Vec<T>, GateError> {
        let error = || GateError::invalid("expected one readout per panel row");
        if self.rows.len() != rows.len() {
            return Err(error());
        }
        let mut values: Vec<_> = std::iter::repeat_with(|| None).take(rows.len()).collect();
        for (id, reading) in self.rows {
            let &index = rows.get(id).ok_or_else(error)?;
            if values[index].is_some() {
                return Err(error());
            }
            reading.validate()?;
            values[index] = Some(map(self.trial, reading)?);
        }
        values.into_iter().collect::<Option<_>>().ok_or_else(error)
    }

    fn display(&self, rows: &HashMap<String, usize>) -> Result<Vec<Option<String>>, GateError> {
        self.aligned(rows, |trial, reading| {
            Ok(trial.evaluate(reading)?.displayed)
        })
    }
}

impl ChoicePanel {
    pub fn compare(
        manifest: &[String],
        original: ChoiceRun<'_>,
        alternative: ChoiceRun<'_>,
    ) -> Result<Self, GateError> {
        let rows = Self::manifest(manifest, &original, &alternative)?;
        let a = original.display(&rows)?;
        let b = alternative.display(&rows)?;
        Ok(Self::paired(rows, original.trial, a, b))
    }

    fn manifest(
        manifest: &[String],
        original: &ChoiceRun<'_>,
        alternative: &ChoiceRun<'_>,
    ) -> Result<Arc<HashMap<String, usize>>, GateError> {
        let mut compatible = original.trial.source.clone();
        compatible
            .adapter_sha256
            .clone_from(&alternative.trial.source.adapter_sha256);
        if compatible != alternative.trial.source
            || original.trial.abstain_key != alternative.trial.abstain_key
        {
            return Err(GateError::invalid("incompatible prepared choice trials"));
        }
        let rows: HashMap<_, _> = manifest
            .iter()
            .cloned()
            .enumerate()
            .map(|(i, key)| (key, i))
            .collect();
        if rows.is_empty() || rows.len() != manifest.len() || !rows.keys().all(|k| is_sha256_hex(k))
        {
            return Err(GateError::invalid("expected unique opaque panel keys"));
        }
        Ok(Arc::new(rows))
    }

    fn paired(
        rows: Arc<HashMap<String, usize>>,
        trial: &ChoiceTrial,
        a: Vec<Option<String>>,
        b: Vec<Option<String>>,
    ) -> Self {
        let original_shown = a.iter().flatten().count();
        let alternative_shown = b.iter().flatten().count();
        let changes = a
            .into_iter()
            .zip(b)
            .enumerate()
            .filter_map(|(index, (before, after))| {
                (before != after).then_some(Change {
                    index,
                    before,
                    after,
                })
            })
            .collect();
        Self {
            rows,
            keys: trial.source.keys.clone(),
            abstain: trial.abstain_key.clone(),
            changes,
            original_shown,
            alternative_shown,
        }
    }

    pub fn changed_rows(&self) -> impl ExactSizeIterator<Item = usize> + '_ {
        self.changes.iter().map(|c| c.index)
    }

    pub fn effects(&self, references: &[(String, String)]) -> Result<Vec<ChoiceEffect>, GateError> {
        let mut effects = Vec::with_capacity(self.changes.len());
        self.for_each_effect(references, |effect| effects.push(effect))?;
        Ok(effects)
    }

    fn votes<'a>(
        &self,
        references: &'a [(String, String)],
    ) -> Result<HashMap<usize, &'a str>, GateError> {
        let invalid = || GateError::invalid("invalid or incomplete panel references");
        let mut votes = HashMap::new();
        for (id, vote) in references {
            let &index = self.rows.get(id).ok_or_else(invalid)?;
            if !self.keys.contains(vote) || votes.insert(index, vote.as_str()).is_some() {
                return Err(invalid());
            }
        }
        Ok(votes)
    }

    fn for_each_effect(
        &self,
        references: &[(String, String)],
        mut visit: impl FnMut(ChoiceEffect),
    ) -> Result<(), GateError> {
        let votes = self.votes(references)?;
        for change in &self.changes {
            let truth = votes
                .get(&change.index)
                .ok_or_else(|| GateError::invalid("invalid or incomplete panel references"))?;
            visit(change.effect(truth, &self.abstain));
        }
        Ok(())
    }

    pub fn bounds(
        &self,
        trusted: &[(String, String)],
        value: impl Fn(ChoiceOutcome) -> i32,
    ) -> Result<ChoiceBounds, GateError> {
        self.revision_bounds(trusted, 0, value)
    }

    pub fn revision_bounds(
        &self,
        references: &[(String, String)],
        max_revisions: usize,
        value: impl Fn(ChoiceOutcome) -> i32,
    ) -> Result<ChoiceBounds, GateError> {
        use ChoiceOutcome::*;
        let votes = self.votes(references)?;
        let mut downward = Vec::new();
        let mut upward = Vec::new();
        let [hit, blank, missed, spurious, swap] =
            [Hit, CorrectBlank, Missed, Spurious, Swap].map(|outcome| i64::from(value(outcome)));
        let weight = |outcome| match outcome {
            Hit => hit,
            CorrectBlank => blank,
            Missed => missed,
            Spurious => spurious,
            Swap => swap,
        };
        let mut result = ChoiceBounds {
            changed: self.changes.len(),
            unresolved: 0,
            lower: 0,
            upper: 0,
        };
        let overflow = || GateError::invalid("panel value exceeds i64 range");
        for change in &self.changes {
            let delta = |key: &str| {
                let effect = change.effect(key, &self.abstain);
                weight(effect.alternative) - weight(effect.original)
            };
            let free = || {
                self.keys
                    .iter()
                    .map(|key| delta(key))
                    .fold((i64::MAX, i64::MIN), |(lo, hi), d| (lo.min(d), hi.max(d)))
            };
            let (lo, hi) = if let Some(key) = votes.get(&change.index) {
                let exact = delta(key);
                if max_revisions > 0 {
                    let (min, max) = free();
                    downward.push(min - exact);
                    upward.push(max - exact);
                }
                (exact, exact)
            } else {
                result.unresolved += 1;
                free()
            };
            result.lower = result.lower.checked_add(lo).ok_or_else(overflow)?;
            result.upper = result.upper.checked_add(hi).ok_or_else(overflow)?;
        }
        downward.sort_unstable();
        upward.sort_unstable();
        for change in downward.into_iter().take(max_revisions) {
            result.lower = result.lower.checked_add(change).ok_or_else(overflow)?;
        }
        for change in upward.into_iter().rev().take(max_revisions) {
            result.upper = result.upper.checked_add(change).ok_or_else(overflow)?;
        }
        Ok(result)
    }

    pub fn score(&self, references: &[(String, String)]) -> Result<ChoiceDelta, GateError> {
        let mut result = ChoiceDelta {
            cases: self.rows.len(),
            changed: self.changes.len(),
            original_shown: self.original_shown,
            alternative_shown: self.alternative_shown,
            hits: 0,
            wrong: 0,
            swaps: 0,
            missed: 0,
        };
        self.for_each_effect(references, |effect| {
            effect.original.add(&mut result, -1);
            effect.alternative.add(&mut result, 1);
        })?;
        Ok(result)
    }
}
