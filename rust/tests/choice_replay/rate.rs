use super::*;

fn display_count(trial: &ChoiceTrial, rows: &[ChoiceReadout]) -> usize {
    rows.iter()
        .filter(|row| trial.compare(row).unwrap().alternative.displayed.is_some())
        .count()
}

#[test]
fn transferred_counts_match_independent_python_softmax() {
    let (readout, trial) = fixture_scores();
    let rows = [
        [1.4, -0.2, 2., -0.4, -0.8, 1.05],
        [1.4, -0.2, 2., -0.4, -0.8, 5.0],
        [0.0, 0.8, -2.0, 0.1, 3.0, 3.0],
        [-6., -7., -6., 3., -3., 1.],
        [1., -2., 4., -0.1, 0., 5.],
        [2., 1., 0.5, -0.5, 1., -1.],
        [1., 0., 0., -0.2, -0.9, 1.3],
    ]
    .map(|z| ChoiceReadout {
        logits: z.to_vec(),
        ..readout.clone()
    });
    let expected = [
        (3.4616633805585453, "-------"),
        (2.077743268697332, "-----I-"),
        (0.0, "---W-I-"),
        (-1.4712855301273022, "--FW-I-"),
        (-2.339398566184318, "--FW-II"),
        (-3.7109146858075612, "--FWRII"),
    ];
    let saved = json!((&rows, &trial));
    for target in 0..=rows.len() {
        let result = trial.match_display_count(&rows, target).unwrap();
        assert_eq!(result.requested, target);
        assert_eq!(result.samples, rows.len());
        assert_eq!(result.matched, target.min(5));
        assert_eq!(result.available, 5);
        let (offset, labels) = expected[result.matched];
        assert!((result.adjustment - offset).abs() < 1e-12);
        assert_eq!(trial.offsets[..5], result.trial.offsets[..5]);
        assert_eq!(
            trial.offsets[5] + result.adjustment,
            result.trial.offsets[5]
        );
        let displayed = rows
            .iter()
            .map(|r| {
                result
                    .trial
                    .compare(r)
                    .unwrap()
                    .alternative
                    .displayed
                    .unwrap_or_else(|| "-".into())
            })
            .collect::<String>();
        assert_eq!(displayed, labels);
        let again = result
            .trial
            .match_display_count(&rows, result.matched)
            .unwrap();
        assert_eq!(again.adjustment, 0.0);
        assert_eq!(json!(again.trial), json!(result.trial));
    }
    assert_eq!(json!((&rows, &trial)), saved);
}

#[test]
fn tied_boundaries_stay_together_and_use_the_smaller_count() {
    let (mut row, mut trial) = fixture_scores();
    trial.logit_scale = 1.;
    trial.offsets.fill(0.);
    trial.abstain_key = "I".into();
    row.logits = vec![1., 4., -1., 0., 1., 0.];
    let mut ambiguous = row.clone();
    ambiguous.logits[2] = 4.;
    let mut weak = row.clone();
    weak.logits[0] = 10.;
    let mut rows = [row.clone(), weak.clone(), ambiguous.clone(), row, weak];
    for (target, count) in [0, 0, 2, 2, 4, 4].into_iter().enumerate() {
        let fit = trial.match_display_count(&rows, target).unwrap();
        assert_eq!(fit.matched, count);
        assert_eq!(fit.available, 4);
        assert_eq!(display_count(&fit.trial, &rows), count);
        assert_eq!(fit.trial.offsets[0], fit.adjustment);
        assert_eq!(fit.trial.offsets[1..], [0.; 5]);
        rows.reverse();
        assert_eq!(
            trial.match_display_count(&rows, target).unwrap().adjustment,
            fit.adjustment
        );
    }
    let result = trial.match_display_count(&[ambiguous], 1).unwrap();
    assert_eq!(
        (result.available, result.matched, result.adjustment),
        (0, 0, 0.)
    );
}

#[test]
fn binary_calibration_preserves_the_exact_boundary() {
    let (mut row, mut trial) = fixture_scores();
    row.source.keys.truncate(2);
    row.logits = vec![f64::ln(3.), 0.];
    trial.source = row.source.clone();
    trial.abstain_key = "T".into();
    trial.logit_scale = 1.;
    trial.offsets = vec![0.; 2];
    trial.minimum_probability = 0.75;
    trial.minimum_margin = 0.5;
    let rows = [row];
    assert_eq!(display_count(&trial, &rows), 1);
    assert_eq!(trial.match_display_count(&rows, 1).unwrap().adjustment, 0.);
    let zero = trial.match_display_count(&rows, 0).unwrap();
    assert_eq!(display_count(&zero.trial, &rows), 0);
    assert_eq!(zero.trial.minimum_probability, 0.75);
    assert_eq!(zero.trial.minimum_margin, 0.5);
}

#[test]
fn refuse_bad_rows_or_unrepresentable_offsets_even_for_no_change() {
    let (row, trial) = fixture_scores();
    assert!(trial.match_display_count(&[], 0).is_err());
    assert!(
        trial
            .match_display_count(std::slice::from_ref(&row), 2)
            .is_err()
    );
    for (p, margin) in [
        (0.5, 0.),
        (1., 0.),
        (0.6, 0.21),
        (0.9, -1.),
        (f64::NAN, 0.),
        (0.7, f64::NAN),
    ] {
        let mut t = trial.clone();
        t.minimum_probability = p;
        t.minimum_margin = margin;
        assert!(
            t.match_display_count(std::slice::from_ref(&row), 0)
                .is_err()
        );
    }
    let mut bad = row.clone();
    bad.source.rubric_sha256 = hash("other rubric");
    assert!(trial.match_display_count(&[row.clone(), bad], 0).is_err());
    let mut invalid = row.clone();
    invalid.source.keys[3] = "I".to_string();
    let bad_trial = ChoiceTrial {
        source: invalid.source.clone(),
        ..trial.clone()
    };
    assert!(bad_trial.match_display_count(&[invalid], 0).is_err());
    for z in [
        vec![0.; 4],
        vec![f64::NAN; 6],
        vec![f64::INFINITY; 6],
        vec![f64::MAX; 6],
    ] {
        let broken = ChoiceReadout {
            logits: z,
            ..row.clone()
        };
        assert!(trial.match_display_count(&[broken], 0).is_err());
    }
    let mut t = trial.clone();
    t.logit_scale = 1.;
    let mut extreme = row;
    extreme.logits[0] = f64::MAX;
    extreme.logits[5] = -f64::MAX;
    assert!(
        t.match_display_count(std::slice::from_ref(&extreme), 1)
            .is_err()
    );
    extreme.logits.fill(-2e4);
    extreme.logits[5] = f64::MAX;
    extreme.logits[1] = -1e4;
    assert!(t.match_display_count(&[extreme], 1).is_err());
}
