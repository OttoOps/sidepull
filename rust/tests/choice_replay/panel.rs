mod rank;

use super::{ChoiceReadout, ChoiceTrial, fixture_scores, hash};
use sidepull::research::choice_replay::{ChoiceDelta, ChoicePanel, ChoiceRun};

fn trials() -> [ChoiceTrial; 2] {
    let (_, mut a) = fixture_scores();
    a.offsets.fill(0.);
    a.logit_scale = 1.;
    let mut b = a.clone();
    b.source.adapter_sha256 = hash("another adapter");
    [a, b]
}

type Rows = Vec<(String, ChoiceReadout)>;

fn reading(trial: &ChoiceTrial, outcome: usize) -> ChoiceReadout {
    let mut logits = vec![0.; 6];
    logits[outcome] = 9.;
    ChoiceReadout {
        source: trial.source.clone(),
        logits,
    }
}

fn sample() -> (Vec<String>, [ChoiceTrial; 2], [Rows; 2]) {
    let keys: Vec<_> = (0..6).map(|k| hash(format!("case-{k}"))).collect();
    let tests = trials();
    let [a, b] = &tests;
    let values = |t: &ChoiceTrial, labels: [usize; 6]| -> Rows {
        keys.iter()
            .cloned()
            .zip(labels.map(|i| reading(t, i)))
            .collect()
    };
    let first = values(a, [5, 0, 1, 5, 2, 3]);
    let mut second = values(b, [1, 5, 2, 4, 2, 3]);
    second.reverse();
    (keys, tests, [first, second])
}

fn compare(
    ids: &[String],
    tests: &[ChoiceTrial; 2],
    rows: &[Rows; 2],
) -> Result<ChoicePanel, sidepull::gate::GateError> {
    let arm = |i: usize| ChoiceRun {
        trial: &tests[i],
        rows: &rows[i],
    };
    ChoicePanel::compare(ids, arm(0), arm(1))
}

#[test]
fn panel_joins_reordered_outputs_and_scores_only_display_changes() {
    let (ids, tests, rows) = sample();
    let panel = compare(&ids, &tests, &rows).unwrap();
    assert_eq!(panel.changed_rows().collect::<Vec<_>>(), [0, 1, 2, 3]);
    let refs: Vec<_> = ids
        .iter()
        .cloned()
        .zip(["T", "U", "T", "U", "W", "I"].map(str::to_owned))
        .collect();
    let delta = ChoiceDelta {
        cases: 6,
        changed: 4,
        original_shown: 4,
        alternative_shown: 5,
        hits: 0,
        wrong: 1,
        swaps: 1,
        missed: -1,
    };
    assert_eq!(panel.score(&refs[..4]).unwrap(), delta);
    assert_eq!(panel.score(&refs).unwrap(), delta);
    let mut second = refs.clone();
    second[2].1 = "R".into();
    second.reverse();
    assert_eq!(
        panel.score(&second).unwrap(),
        ChoiceDelta {
            hits: 2,
            wrong: -1,
            swaps: -1,
            ..delta
        }
    );
    assert_eq!(panel.score(&refs).unwrap(), delta);
}

#[test]
fn panel_rejects_unmatched_inputs_even_when_both_runs_have_the_same_hole() {
    let (ids, tests, rows) = sample();
    let invalid =
        |keys: &[String], values: &[Rows; 2]| assert!(compare(keys, &tests, values).is_err());
    invalid(&[], &[vec![], vec![]]);
    let mut broken = ids.clone();
    broken[5] = broken[4].clone();
    invalid(&broken, &rows);
    broken[5] = "ticket-id".into();
    invalid(&broken, &rows);
    for i in 0..2 {
        let mut x = rows.clone();
        x[i][0].0 = x[i][1].0.clone();
        invalid(&ids, &x);
        x[i][0].0 = hash("unknown");
        invalid(&ids, &x);
        let mut x = rows.clone();
        x[i][0].1.logits[0] = f64::NAN;
        invalid(&ids, &x);
        let mut x = rows.clone();
        x[i][0].1.source = tests[1 - i].source.clone();
        invalid(&ids, &x);
        let mut x = rows.clone();
        x[i].pop();
        invalid(&ids, &x);
    }
    let short = rows.map(|mut side| {
        side.retain(|(k, _)| k != &ids[3]);
        side
    });
    invalid(&ids, &short);
}

#[test]
fn panel_checks_cross_run_compatibility_and_vote_keys() {
    let (ids, tests, rows) = sample();
    for change in 0..5 {
        let mut altered = tests.clone();
        let trial = &mut altered[1];
        match change {
            0 => trial.source.keys.swap(0, 1),
            1 => trial.source.model_sha256 = hash("other model"),
            2 => trial.source.rubric_sha256 = hash("another question"),
            3 => trial.source.runtime_sha256 = hash("different runtime"),
            _ => trial.abstain_key = "I".into(),
        }
        let mut data = rows.clone();
        for (_, r) in &mut data[1] {
            r.source = trial.source.clone();
        }
        assert!(compare(&ids, &altered, &data).is_err());
    }
    let panel = compare(&ids, &tests, &rows).unwrap();
    let mut refs: Vec<_> = ids.iter().map(|k| (k.clone(), String::from("U"))).collect();
    assert!(panel.score(&refs[..3]).is_err());
    refs.push(refs[5].clone());
    assert!(panel.score(&refs).is_err());
    refs.pop();
    refs[5].1 = "bad label".into();
    assert!(panel.score(&refs).is_err());
    refs[5] = (hash("other panel"), "U".into());
    assert!(panel.score(&refs).is_err());
}

#[test]
fn exhaustive_deltas_match_full_labels_even_for_two_suppressed_winners() {
    let tests = trials();
    let ids = [hash("single")];
    for i in 0..7 {
        for j in 0..7 {
            let arm = |k: usize, pick: usize| {
                let mut r = reading(&tests[k], pick.min(5));
                if pick == 6 {
                    r.logits = vec![0.1, 0., 0., 0., 0., 0.];
                }
                vec![(ids[0].clone(), r)]
            };
            let rows = [arm(0, i), arm(1, j)];
            let compared = compare(&ids, &tests, &rows).unwrap();
            let before = i.min(5);
            let after = j.min(5);
            for y in 0..6 {
                let vote = [(ids[0].clone(), tests[0].source.keys[y].clone())];
                let refs = if before == after { &[][..] } else { &vote[..] };
                let change = compared.score(refs).unwrap();
                let correct = |p: usize| i64::from(p != 5 && p == y);
                let shown = |p: usize| i64::from(p != 5);
                let false_visible = |p| shown(p) - correct(p);
                assert_eq!(change.changed, usize::from(before != after));
                assert_eq!(change.hits, correct(after) - correct(before));
                assert_eq!(change.wrong, false_visible(after) - false_visible(before));
                assert_eq!(change.swaps, change.wrong * i64::from(y != 5));
                assert_eq!(
                    change.missed,
                    (shown(before) - shown(after)) * i64::from(y != 5)
                );
                assert_eq!(change, compared.score(&vote).unwrap());
            }
        }
    }
}

#[test]
fn panel_keeps_opposing_votes_separate_by_manifest_position() {
    use sidepull::research::choice_replay::{ChoiceEffect, ChoiceOutcome::*};

    let (ids, tests, rows) = sample();
    let panel = compare(&ids, &tests, &rows).unwrap();
    let mut first: Vec<_> = ids
        .iter()
        .cloned()
        .zip(["T", "U", "T", "U", "W", "I"].map(str::to_owned))
        .collect();
    first.reverse();
    let effects = panel.effects(&first).unwrap();
    let expected = [
        (Missed, Hit),
        (Spurious, CorrectBlank),
        (Hit, Swap),
        (CorrectBlank, Spurious),
    ];
    for (index, (original, alternative)) in expected.into_iter().enumerate() {
        assert_eq!(
            effects[index],
            ChoiceEffect {
                index,
                original,
                alternative,
            }
        );
    }
    assert_eq!(effects.len(), 4);
    let mut second = first[2..].to_vec();
    second[1].1 = "R".into();
    let other = panel.effects(&second).unwrap();
    assert_eq!(other[2].original, Swap);
    assert_eq!(other[2].alternative, Hit);
    assert_eq!(panel.effects(&first).unwrap(), effects);
    let json = serde_json::to_value(effects).unwrap();
    assert_eq!(
        json[2],
        serde_json::json!({"index": 2, "original": "hit", "alternative": "swap"})
    );
    second.pop();
    assert!(panel.effects(&second).is_err());
    first.push(first[0].clone());
    assert!(panel.effects(&first).is_err());
}

fn badge_cost(outcome: sidepull::research::choice_replay::ChoiceOutcome) -> i32 {
    use sidepull::research::choice_replay::ChoiceOutcome::*;
    match outcome {
        Hit | CorrectBlank => 0,
        Missed => 1,
        Swap | Spurious => 2,
    }
}

#[test]
fn unknown_labels_preserve_the_shared_reference_for_both_arms() {
    let (ids, trials, rows) = sample();
    let panel = compare(&ids, &trials, &rows).unwrap();
    let refs = |v: &[&str]| {
        ids.iter()
            .cloned()
            .zip(v.iter().map(|s| s.to_string()))
            .collect::<Vec<_>>()
    };
    let votes = refs(&["T", "U", "T", "U"]);
    let exact = panel.score(&votes).unwrap();
    let fixed = panel.bounds(&votes, badge_cost).unwrap();
    assert_eq!((fixed.changed, fixed.unresolved), (4, 0));
    assert_eq!(fixed.lower, exact.wrong * 2 + exact.missed);
    assert_eq!(fixed.lower, fixed.upper);
    let some = &votes[..3];
    assert!(panel.score(some).is_err());
    let uncertain = panel.bounds(some, badge_cost).unwrap();
    assert_eq!(uncertain.unresolved, 1);
    assert_eq!(
        (uncertain.lower, uncertain.upper),
        (fixed.lower - 3, fixed.upper)
    );
    let no_hits = |effect| {
        i32::from(matches!(
            effect,
            sidepull::research::choice_replay::ChoiceOutcome::Hit
        ))
    };
    let hits = panel.bounds(some, no_hits).unwrap();
    assert_eq!((hits.lower, hits.upper), (exact.hits, exact.hits + 1));
    let mut first = some.to_vec();
    first.push((ids[5].clone(), "U".into()));
    assert_eq!(panel.bounds(&first, badge_cost).unwrap(), uncertain);
    first.push(first[3].clone());
    assert!(panel.bounds(&first, badge_cost).is_err());
    assert!(
        panel
            .bounds(&[(hash("other"), "U".into())], badge_cost)
            .is_err()
    );
    assert!(
        panel
            .bounds(&[(ids[5].clone(), "other".into())], badge_cost)
            .is_err()
    );
}

#[test]
fn bounds_match_exhaustive_judging_for_all_known_subsets() {
    let (ids, tests, rows) = sample();
    let panel = compare(&ids, &tests, &rows).unwrap();
    let keys = &tests[0].source.keys;
    for mask in 0..16 {
        let trusted: Vec<_> = (0..4)
            .filter(|i| mask & (1 << i) != 0)
            .map(|i| (ids[i].clone(), keys[i].clone()))
            .collect();
        let bounds = panel.bounds(&trusted, badge_cost).unwrap();
        let mut exact = vec![];
        for mut assignment in 0..keys.len().pow(bounds.unresolved as u32) {
            let mut labels = trusted.clone();
            for (i, id) in ids.iter().take(4).enumerate() {
                if mask & (1 << i) == 0 {
                    labels.push((id.clone(), keys[assignment % keys.len()].clone()));
                    assignment /= keys.len();
                }
            }
            let result = panel.score(&labels).unwrap();
            exact.push(2 * result.wrong + result.missed);
        }
        assert_eq!(bounds.lower, *exact.iter().min().unwrap());
        assert_eq!(bounds.upper, *exact.iter().max().unwrap());
    }
}

#[test]
fn equal_displays_have_zero_effect_without_references() {
    let (ids, tests, rows) = sample();
    let same = [rows[0].clone(), rows[0].clone()];
    let panel = compare(&ids, &[tests[0].clone(), tests[0].clone()], &same).unwrap();
    let limits = panel.bounds(&[], badge_cost).unwrap();
    assert_eq!(
        (
            limits.changed,
            limits.unresolved,
            limits.lower,
            limits.upper
        ),
        (0, 0, 0, 0)
    );
}

#[test]
fn bounds_fix_one_value_per_outcome_and_widen_before_subtracting() {
    let (ids, tests, rows) = sample();
    let panel = compare(&ids, &tests, &rows).unwrap();
    let calls = std::cell::Cell::new(0);
    let bounds = panel
        .bounds(&[], |outcome| {
            calls.set(calls.get() + 1);
            if badge_cost(outcome) == 0 {
                i32::MIN
            } else {
                i32::MAX
            }
        })
        .unwrap();
    assert_eq!(calls.get(), 5);
    let extreme = i64::from(u32::MAX) * bounds.changed as i64;
    assert_eq!((bounds.lower, bounds.upper), (-extreme, extreme));
}

#[test]
fn revisions_match_exhaustive_relabeling_for_every_partial_panel() {
    let (ids, tests, rows) = sample();
    let panel = compare(&ids, &tests, &rows).unwrap();
    let initial = ["T", "R", "W", "U", "F", "I"];
    let keys = &tests[0].source.keys;
    let mut table = Vec::new();
    for mut choice in 0..keys.len().pow(4) {
        let mut edits = 0_u32;
        let mut votes = Vec::new();
        for i in 0..4 {
            let key = &keys[choice % keys.len()];
            choice /= keys.len();
            if key != initial[i] {
                edits |= 1 << i;
            }
            votes.push((ids[i].clone(), key.clone()));
        }
        let d = panel.score(&votes).unwrap();
        table.push((edits, 2 * d.wrong + d.missed));
    }
    for mask in 0..16_u32 {
        let known: Vec<_> = (0..6)
            .filter(|&i| i >= 4 || mask & (1 << i) != 0)
            .map(|i| (ids[i].clone(), initial[i].to_owned()))
            .collect();
        let base = panel.bounds(&known, badge_cost).unwrap();
        assert_eq!(panel.revision_bounds(&known, 0, badge_cost).unwrap(), base);
        for budget in [0, 1, 2, 3, 4, usize::MAX] {
            let got = panel.revision_bounds(&known, budget, badge_cost).unwrap();
            assert_eq!(
                (got.changed, got.unresolved),
                (4, 4 - mask.count_ones() as usize)
            );
            let allowed = table
                .iter()
                .filter(|(edits, _)| (edits & mask).count_ones() as usize <= budget)
                .map(|(_, v)| *v);
            assert_eq!(got.lower, allowed.clone().min().unwrap());
            assert_eq!(got.upper, allowed.max().unwrap());
        }
    }
}

#[test]
fn revisions_validate_even_decoys_and_widen_before_arithmetic() {
    let (ids, tests, rows) = sample();
    let panel = compare(&ids, &tests, &rows).unwrap();
    let mut refs: Vec<_> = ids.iter().map(|k| (k.clone(), "T".to_owned())).collect();
    let calls = std::cell::Cell::new(0);
    let r = panel
        .revision_bounds(&refs, usize::MAX, |outcome| {
            calls.set(calls.get() + 1);
            if badge_cost(outcome) == 0 {
                i32::MIN
            } else {
                i32::MAX
            }
        })
        .unwrap();
    assert_eq!(calls.get(), 5);
    let span = i64::from(u32::MAX) * 4;
    assert_eq!((r.lower, r.upper, r.unresolved), (-span, span, 0));
    refs[5].1 = "not a key".into();
    assert!(panel.revision_bounds(&refs, 4, badge_cost).is_err());
    refs[5] = refs[4].clone();
    assert!(panel.revision_bounds(&refs, 4, badge_cost).is_err());
}
