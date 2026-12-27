use super::{ChoiceReadout, ChoiceRun, ChoiceTrial, Rows, hash, trials};
use sidepull::research::choice_replay::ChoiceRanks;

fn scores(trial: &ChoiceTrial, p: &[f64]) -> Rows {
    p.iter()
        .enumerate()
        .map(|(i, &value)| {
            let mut logits = vec![0.; 6];
            logits[i] = (5. * value / (1. - value)).ln();
            let readout = ChoiceReadout {
                source: trial.source.clone(),
                logits,
            };
            (hash([i as u8]), readout)
        })
        .collect()
}

fn compare(
    tests: &[ChoiceTrial; 2],
    a: &Rows,
    b: &Rows,
) -> Result<ChoiceRanks, sidepull::gate::GateError> {
    let manifest: Vec<_> = (0..a.len()).map(|i| hash([i as u8])).collect();
    ChoiceRanks::compare(
        &manifest,
        ChoiceRun {
            trial: &tests[0],
            rows: a,
        },
        ChoiceRun {
            trial: &tests[1],
            rows: b,
        },
    )
}

#[test]
fn each_budget_can_reveal_an_extra_row_for_the_blind_panel() {
    let t = trials();
    let a = scores(&t[0], &[0.85, 0.71, 0.30, 0.48]);
    let mut b = scores(&t[1], &[0.78, 0.68, 0.75, 0.28]);
    b.reverse();
    let panels = compare(&t, &a, &b).unwrap();
    assert_eq!(panels.observed.changed_rows().collect::<Vec<_>>(), [2]);
    assert_eq!(
        panels.changed_rows().into_iter().collect::<Vec<_>>(),
        [1, 2, 3]
    );
    let refs = [
        (hash([1]), "U".into()),
        (hash([2]), "R".into()),
        (hash([3]), "U".into()),
    ];
    let raw = panels.observed.score(&refs).unwrap();
    assert_eq!((raw.original_shown, raw.alternative_shown), (2, 3));
    assert_eq!((raw.hits, raw.wrong, raw.missed), (1, 0, -1));
    for (panel, n) in [
        (panels.at_original_count, 2),
        (panels.at_alternative_count, 3),
    ] {
        let d = panel.score(&refs).unwrap();
        assert_eq!((d.original_shown, d.alternative_shown), (n, n));
        assert_eq!((d.hits, d.wrong, d.swaps, d.missed), (1, -1, 0, -1));
        assert!(panel.score(&refs[1..2]).is_err());
    }
}

#[test]
fn changing_only_coverage_cannot_create_a_ranking_gain() {
    let mut t = trials();
    t[1].minimum_probability = 0.85;
    let a = scores(&t[0], &[0.91, 0.74, 0.64, 0.31]);
    let b = scores(&t[1], &[0.91, 0.74, 0.64, 0.31]);
    let panels = compare(&t, &a, &b).unwrap();
    assert_eq!(panels.observed.changed_rows().len(), 2);
    assert!(panels.at_original_count.score(&[]).is_ok());
    assert!(panels.at_alternative_count.score(&[]).is_ok());
}

#[test]
fn empty_and_full_counts_allow_complete_tie_groups() {
    let t = trials();
    let a = scores(&t[0], &[0.4; 3]);
    let b = scores(&t[1], &[0.9; 3]);
    let panels = compare(&t, &a, &b).unwrap();
    assert_eq!(
        panels.at_original_count.score(&[]).unwrap().original_shown,
        0
    );
    assert_eq!(
        panels
            .at_alternative_count
            .score(&[])
            .unwrap()
            .alternative_shown,
        3
    );
}

#[test]
fn reject_ties_only_when_they_affect_a_selection() {
    let t = trials();
    let mut a = scores(&t[0], &[0.4, 0.4]);
    let b = scores(&t[1], &[0.71, 0.34]);
    assert!(compare(&t, &a, &b).is_err());
    a[0].1.logits = vec![1., 1., 0., 0., 0., 0.];
    a[1].1.logits.fill(0.);
    assert!(compare(&t, &a, &b).is_err());
    a[0].1.logits[0] = 3.;
    assert!(compare(&t, &a, &b).is_ok());
}

#[test]
fn reject_rank_inversion_from_gap_and_mismatched_sources() {
    let mut t = trials();
    t[0].minimum_probability = 0.40;
    t[0].minimum_margin = 0.30;
    let mut a = scores(&t[0], &[0.55, 0.50]);
    a[0].1.logits = [55., 41., 1., 1., 1., 1.].map(f64::ln).to_vec();
    let mut b = scores(&t[1], &[0.91, 0.22]);
    assert!(compare(&t, &a, &b).is_err());
    t[0].minimum_margin = 0.;
    assert!(compare(&t, &a, &b).is_ok());
    b[1].1.source.adapter_sha256 = hash("new");
    assert!(compare(&t, &a, &b).is_err());
    b[1].1.source = t[1].source.clone();
    b[1].0 = hash([0]);
    assert!(compare(&t, &a, &b).is_err());
}

#[test]
fn rank_the_transformed_best_active_key_even_when_abstention_wins() {
    let mut t = trials();
    t[1].offsets[1] = 1.0;
    let a = scores(&t[0], &[0.90, 0.35]);
    let mut b = scores(&t[1], &[0.20, 0.22]);
    b[0].1.logits = vec![0., 0., 0., 0., 0., 9.];
    b[1].1.logits = vec![0., 0., 0., 0., 0., 1.1];
    let p = compare(&t, &a, &b).unwrap();
    let d = p
        .at_original_count
        .score(&[(hash([0]), "U".into()), (hash([1]), "T".into())])
        .unwrap();
    assert_eq!((d.hits, d.wrong), (1, -1));
}
