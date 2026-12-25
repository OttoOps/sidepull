use super::{ELLIPSIS, GateError, MAX_PARTS, RankedExcerpt, invalid};

fn punctuation(prefix: &str) -> bool {
    prefix.ends_with(['.', '!', '?', ';'])
}

fn boundary(prefix: &str) -> bool {
    punctuation(prefix.strip_suffix(['"', '\'', ')', ']']).unwrap_or(prefix))
}

fn append(ends: &mut Vec<usize>, end: usize) -> Result<(), GateError> {
    if ends.len() >= MAX_PARTS {
        return Err(invalid());
    }
    ends.push(end);
    Ok(())
}

fn boundaries(state: &str, limit: usize, split: fn(&str) -> bool) -> Result<Vec<usize>, GateError> {
    if state.chars().count() <= limit {
        return Ok(vec![state.len()]);
    }
    let room = limit
        .checked_sub(2 * (ELLIPSIS.len() + 2))
        .ok_or_else(invalid)?;
    let window = limit / 5 * 3 + (limit % 5) * 3 / 5;
    let mut ends = Vec::new();
    let mut start = 0;
    for end in state
        .match_indices(' ')
        .map(|(i, _)| i)
        .filter(|&i| split(&state[..i]))
        .chain(std::iter::once(state.len()))
    {
        let mut remaining = state[start..end].chars().count();
        while remaining > room {
            let (width, split) = state[start..end]
                .char_indices()
                .take(window.min(room + 1))
                .enumerate()
                .filter(|(_, (_, c))| *c == ' ')
                .map(|(width, (i, _))| (width, i))
                .last()
                .filter(|(width, _)| *width >= limit / 4)
                .ok_or_else(invalid)?;
            append(&mut ends, start + split)?;
            start += split + 1;
            remaining -= width + 1;
        }
        append(&mut ends, end)?;
        start = end + 1;
    }
    Ok(ends)
}

impl RankedExcerpt {
    pub fn by_sentence(
        state: &str,
        selector_sha256: &str,
        limit_chars: usize,
        score: impl FnMut(&str) -> f64,
    ) -> Result<Self, GateError> {
        Self::rank(state, selector_sha256, limit_chars, boundary, score)
    }

    pub fn by_punctuation(
        state: &str,
        selector_sha256: &str,
        limit_chars: usize,
        score: impl FnMut(&str) -> f64,
    ) -> Result<Self, GateError> {
        Self::rank(state, selector_sha256, limit_chars, punctuation, score)
    }

    fn rank(
        state: &str,
        selector_sha256: &str,
        limit_chars: usize,
        split: fn(&str) -> bool,
        mut score: impl FnMut(&str) -> f64,
    ) -> Result<Self, GateError> {
        let ends = boundaries(state, limit_chars, split)?;
        let mut plan = Self {
            selector_sha256: selector_sha256.to_owned(),
            limit_chars,
            priority: (0..ends.len()).collect(),
            ends,
        };
        let parts = plan.parts(state)?;
        if parts.len() > 1 {
            let scores: Vec<_> = parts.iter().map(|part| score(part)).collect();
            if !scores.iter().all(|x| x.is_finite()) {
                return Err(invalid());
            }
            let edge = |i| i == 0 || i + 1 == scores.len();
            plan.priority.sort_unstable_by(|&a, &b| {
                scores[b]
                    .partial_cmp(&scores[a])
                    .expect("validated finite scores")
                    .then_with(|| edge(b).cmp(&edge(a)))
                    .then_with(|| b.cmp(&a))
            });
        }
        Ok(plan)
    }
}
