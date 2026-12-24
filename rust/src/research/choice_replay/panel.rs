use super::{ChoiceReadout, ChoiceTrial, GateError, is_sha256_hex};
use serde::Serialize;
use std::collections::{HashMap, HashSet};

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

struct Change {
    index: usize,
    before: Option<String>,
    after: Option<String>,
}

pub struct ChoicePanel {
    rows: HashMap<String, usize>,
    keys: Vec<String>,
    abstain: String,
    changes: Vec<Change>,
    original_shown: usize,
    alternative_shown: usize,
}

impl ChoiceRun<'_> {
    fn display(&self, rows: &HashMap<String, usize>) -> Result<Vec<Option<String>>, GateError> {
        let error = || GateError::invalid("expected one readout per panel row");
        if self.rows.len() != rows.len() {
            return Err(error());
        }
        let mut seen = HashSet::new();
        let mut result = vec![None; rows.len()];
        for (id, reading) in self.rows {
            let &index = rows.get(id).ok_or_else(error)?;
            if !seen.insert(index) {
                return Err(error());
            }
            reading.validate()?;
            result[index] = self.trial.evaluate(reading)?.displayed;
        }
        Ok(result)
    }
}

impl ChoicePanel {
    pub fn compare(
        manifest: &[String],
        original: ChoiceRun<'_>,
        alternative: ChoiceRun<'_>,
    ) -> Result<Self, GateError> {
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
        let a = original.display(&rows)?;
        let b = alternative.display(&rows)?;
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
        Ok(Self {
            rows,
            keys: original.trial.source.keys.clone(),
            abstain: original.trial.abstain_key.clone(),
            changes,
            original_shown,
            alternative_shown,
        })
    }

    pub fn changed_rows(&self) -> impl ExactSizeIterator<Item = usize> + '_ {
        self.changes.iter().map(|c| c.index)
    }

    pub fn score(&self, references: &[(String, String)]) -> Result<ChoiceDelta, GateError> {
        let invalid = || GateError::invalid("invalid or incomplete panel references");
        let mut votes = HashMap::new();
        for (id, vote) in references {
            let &index = self.rows.get(id).ok_or_else(invalid)?;
            if !self.keys.contains(vote) || votes.insert(index, vote.as_str()).is_some() {
                return Err(invalid());
            }
        }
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
        for change in &self.changes {
            let &truth = votes.get(&change.index).ok_or_else(invalid)?;
            let active = truth != self.abstain;
            for (prediction, sign) in [(&change.before, -1), (&change.after, 1)] {
                match prediction {
                    Some(choice) if choice == truth => result.hits += sign,
                    Some(_) => {
                        result.wrong += sign;
                        result.swaps += sign * i64::from(active);
                    }
                    None if active => result.missed += sign,
                    None => {}
                }
            }
        }
        Ok(result)
    }
}
