//! Offline integration and numeric-parity tests for `sidepull::gate`,
//! `sidepull fit-calibration`, and `sidepull evaluate-gate`.
//!
//! Mirrors `unridden/tests/test_gate.py` and `unridden/tests/test_calibration.py`.
//! CPU-only, deterministic, zero network calls, zero real model workers.

mod support;

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use sidepull::{
    Engine, GEMMA, NativeConfig, Options, PROMPT_VERSION,
    gate::{
        CALIBRATED_CONFIDENCE_FORMULA, CalibrationSample, CalibrationStatus, ChoiceAnswer,
        ChoiceQuestion, EscalationGateConfig, FitTableOptions, FitTemperatureOptions, GateAction,
        GateAnswer, GateDecision, GateQuestion, GateReason, NoulAnswer, NoulQuestion, OrderedMap,
        PermutationProbe, QuestionKind, ScoreAnswer, ScoreQuestion, TemperatureCalibrationTable,
        TemperatureSource, Top1Value, area_under_risk_coverage, brier_toplabel, bucket_key,
        build_permutation_probe_questions, calibrated_probabilities, canonical_probabilities,
        compare_permutation_answers, coverage_at_risk, cross_fit_calibrated_uncertainties,
        entropy_concentration, evaluate_escalation_budget, evaluate_paired_runs,
        evaluate_question_gate, expected_calibration_error, fit_from_observations, fit_temperature,
        fit_temperature_table, fit_temperature_with_options, gold_nll, is_permutable,
        load_calibration_table, load_gate_config, load_paired_questions, logit_margin,
        multiclass_brier, nll_for_logits, normalized_entropy, permute_choice_question,
        permute_question, permute_score_question, probability_margin, realign_probabilities,
        risk_coverage_curve, stable_softmax,
    },
};
use std::fs;
use tempfile::tempdir;

fn approx(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "expected {expected} (+/- {tol}), got {actual} (diff = {})",
        (actual - expected).abs()
    );
}

fn sha256_bytes(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

// ---------------------------------------------------------------------------
// Uncertainty primitives
// ---------------------------------------------------------------------------

#[test]
fn uncertainty_functions_distinguish_cardinality_and_concentration() {
    let two_way = [0.6, 0.4];
    let six_way = [0.6, 0.08, 0.08, 0.08, 0.08, 0.08];

    approx(probability_margin(&two_way).unwrap(), 0.2, 1e-12);
    approx(probability_margin(&six_way).unwrap(), 0.52, 1e-12);

    assert!(normalized_entropy(&two_way).unwrap() > normalized_entropy(&six_way).unwrap());
    assert!(entropy_concentration(&six_way).unwrap() > entropy_concentration(&two_way).unwrap());

    let uniform = [0.25, 0.25, 0.25, 0.25];
    approx(probability_margin(&uniform).unwrap(), 0.0, 1e-12);
    approx(normalized_entropy(&uniform).unwrap(), 1.0, 1e-12);
    approx(entropy_concentration(&uniform).unwrap(), 0.0, 1e-12);

    let point = [1.0, 0.0, 0.0];
    approx(probability_margin(&point).unwrap(), 1.0, 1e-12);
    let point_h = normalized_entropy(&point).unwrap();
    approx(point_h, 0.0, 1e-12);
    assert!(
        !point_h.is_sign_negative(),
        "normalized_entropy should never return -0.0"
    );
    approx(entropy_concentration(&point).unwrap(), 1.0, 1e-12);

    approx(logit_margin(&[1.0, 4.5, 2.0]).unwrap(), 2.5, 1e-12);
    approx(logit_margin(&[3.0, 3.0, 1.0]).unwrap(), 0.0, 1e-12);
}

#[test]
fn uncertainty_functions_reject_invalid_inputs() {
    let bad_inputs: &[&[f64]] = &[&[], &[0.5], &[f64::NAN, 0.5], &[f64::INFINITY, 0.5]];
    for bad in bad_inputs {
        assert!(logit_margin(bad).is_err());
        assert!(probability_margin(bad).is_err());
        assert!(normalized_entropy(bad).is_err());
        assert!(stable_softmax(bad).is_err());
    }
    assert!(probability_margin(&[-0.1, 1.1]).is_err());
    assert!(normalized_entropy(&[1.2, 0.0]).is_err());
    assert!(bucket_key(QuestionKind::Choice, 1).is_err());
    assert!(bucket_key(QuestionKind::Choice, 256).is_err());
    assert_eq!(bucket_key(QuestionKind::Choice, 3).unwrap(), "choice:3");
}

// ---------------------------------------------------------------------------
// Temperature fitting, bucketing, clamping, provenance, and Python parity
// ---------------------------------------------------------------------------

#[test]
fn fit_temperature_softens_overconfident_logits_and_clamps_bounds() {
    // 80% accurate predictions with raw logits [4.0, 0.0]:
    // optimal T = 4.0 / ln(4.0) ~ 2.88539
    let mut samples: Vec<([f64; 2], usize)> = vec![([4.0, 0.0], 0); 8];
    samples.extend(vec![([4.0, 0.0], 1); 2]);
    let fit = fit_temperature(&samples).unwrap();

    let expected_t = 4.0 / 4.0_f64.ln();
    approx(fit.raw_temperature, expected_t, expected_t * 1e-2);
    approx(fit.temperature, fit.raw_temperature, 1e-12);
    assert!(!fit.clamped);
    assert!(fit.warning.is_none());
    assert!(fit.calibrated_nll < fit.raw_nll);

    // Underconfident logits [0.5, 0.0] with 100% accuracy want T < 1.0 -> clamped to 1.0.
    let underconfident = vec![([0.5, 0.0], 0); 10];
    let low_fit = fit_temperature(&underconfident).unwrap();
    assert!(low_fit.raw_temperature < 1.0);
    approx(low_fit.temperature, 1.0, 1e-12);
    assert!(low_fit.clamped);
    assert!(
        low_fit
            .warning
            .as_deref()
            .is_some_and(|msg| msg.contains("clamped to 1.00"))
    );

    // Upper clamp: extreme overconfident logits with clamp_max = 3.5.
    let overconfident = vec![([8.0, 0.0], 0), ([8.0, 0.0], 1)];
    let high_fit = fit_temperature_with_options(
        &overconfident,
        FitTemperatureOptions {
            clamp_min: 1.0,
            clamp_max: 3.5,
            ..FitTemperatureOptions::default()
        },
    )
    .unwrap();
    assert!(high_fit.raw_temperature > 3.5);
    approx(high_fit.temperature, 3.5, 1e-12);
    assert!(high_fit.clamped);
    assert!(
        high_fit
            .warning
            .as_deref()
            .is_some_and(|msg| msg.contains("clamped to 3.50"))
    );

    // Validation guards
    let empty: &[(&[f64], usize)] = &[];
    assert!(nll_for_logits(empty, 1.0).is_err());
    assert!(fit_temperature(empty).is_err());
    assert!(calibrated_probabilities(&[1.0, 0.0], 0.0).is_err());
    assert!(calibrated_probabilities(&[1.0, 0.0], f64::NAN).is_err());
}

#[test]
fn fit_temperature_table_buckets_by_type_and_option_count_with_fallback() {
    let mut samples = Vec::new();
    for i in 0..12 {
        samples.push(
            CalibrationSample::new(
                if i < 6 { "s1" } else { "s2" },
                format!("c{i}"),
                "q",
                QuestionKind::Choice,
                vec![4.0, 0.0, -1.0],
                if i % 5 != 0 { 0 } else { 1 },
                1.0,
            )
            .unwrap(),
        );
    }
    // Sparse bucket choice:4 with only 2 samples (< min_bucket_samples=10).
    samples.push(
        CalibrationSample::new(
            "s1",
            "sparse1",
            "q4",
            QuestionKind::Choice,
            vec![3.0, 0.0, 0.0, 0.0],
            0,
            1.0,
        )
        .unwrap(),
    );
    samples.push(
        CalibrationSample::new(
            "s2",
            "sparse2",
            "q4",
            QuestionKind::Choice,
            vec![3.0, 0.0, 0.0, 0.0],
            1,
            1.0,
        )
        .unwrap(),
    );

    let table = fit_temperature_table(
        &samples,
        &FitTableOptions {
            min_bucket_samples: 10,
            model_sha256: Some("a".repeat(64)),
            runtime_sha256: Some("b".repeat(64)),
            prompt_version: Some(PROMPT_VERSION.to_owned()),
            ..FitTableOptions::default()
        },
    )
    .unwrap();

    assert_eq!(
        table.status,
        CalibrationStatus::FittedRequiresHeldOutValidation
    );
    assert!(table.buckets.contains_key("choice:3"));
    assert!(!table.buckets["choice:3"].clamped);
    assert!(table.buckets["choice:3"].temperature > 1.5);

    assert!(table.buckets.contains_key("choice:4"));
    assert!(table.buckets["choice:4"].clamped);
    approx(
        table.buckets["choice:4"].temperature,
        table.type_fallbacks[&QuestionKind::Choice],
        1e-12,
    );
    assert!(table.warnings.iter().any(|w| w.contains("choice:4")));

    // Unknown option count -> type_fallback
    approx(
        table.temperature_for(QuestionKind::Choice, 6).unwrap(),
        table.type_fallbacks[&QuestionKind::Choice],
        1e-12,
    );
    assert_eq!(
        table.temperature_source(QuestionKind::Choice, 6).unwrap(),
        ("choice:6".to_owned(), TemperatureSource::TypeFallback)
    );
    // Unknown type -> default_temperature
    approx(
        table.temperature_for(QuestionKind::Noul, 2).unwrap(),
        1.0,
        1e-12,
    );
    assert_eq!(
        table.temperature_source(QuestionKind::Noul, 2).unwrap(),
        ("noul:2".to_owned(), TemperatureSource::Default)
    );
}

#[test]
fn python_oracle_numeric_parity_multi_suite_calibration_and_metrics() {
    // Exact synthetic fixture evaluated against Python `unridden.api.gate`
    // (choice:3 x12, sparse choice:4 x3, noul:2 x10, score:3 x10 across s1/s2/s3).
    let suites = ["s1", "s2", "s3"];
    let mut samples = Vec::new();
    for i in 0..12 {
        samples.push(
            CalibrationSample::new(
                suites[i % 3],
                format!("ch3_{i}"),
                "q",
                QuestionKind::Choice,
                vec![4.0 - 0.1 * (i % 3) as f64, 0.2, -0.8],
                if i % 4 != 0 { 0 } else { 1 },
                0.92,
            )
            .unwrap(),
        );
    }
    for i in 0..3 {
        samples.push(
            CalibrationSample::new(
                suites[i % 3],
                format!("ch4_{i}"),
                "q",
                QuestionKind::Choice,
                vec![3.2, 0.5, 0.0, -0.5],
                if i < 2 { 0 } else { 1 },
                0.88,
            )
            .unwrap(),
        );
    }
    for i in 0..10 {
        samples.push(
            CalibrationSample::new(
                suites[i % 3],
                format!("noul_{i}"),
                "q",
                QuestionKind::Noul,
                vec![0.6, 0.0],
                0,
                0.95,
            )
            .unwrap(),
        );
    }
    for i in 0..10 {
        samples.push(
            CalibrationSample::new(
                suites[i % 3],
                format!("sc3_{i}"),
                "q",
                QuestionKind::Score,
                vec![8.0, 0.0, -1.0],
                if i % 2 == 0 { 1 } else { 0 },
                0.90,
            )
            .unwrap(),
        );
    }

    let opts = FitTableOptions {
        min_bucket_samples: 10,
        model_sha256: Some("a".repeat(64)),
        runtime_sha256: Some("b".repeat(64)),
        prompt_version: Some(PROMPT_VERSION.to_owned()),
        ..FitTableOptions::default()
    };
    let table = fit_temperature_table(&samples, &opts).unwrap();

    // Per-bucket fitted temperatures and NLLs match Python `unridden.api.gate` to 1e-12.
    let ch3 = &table.buckets["choice:3"];
    approx(ch3.raw_temperature, 2.155_710_525_672_153_4, 1e-12);
    approx(ch3.temperature, 2.155_710_525_672_153_4, 1e-12);
    approx(ch3.raw_nll, 0.958_365_068_277_589_2, 1e-12);
    approx(ch3.calibrated_nll, 0.685_974_549_599_597_1, 1e-12);
    assert!(!ch3.clamped);

    let ch4 = &table.buckets["choice:4"];
    approx(ch4.temperature, 2.036_667_553_247_096, 1e-12);
    approx(ch4.raw_nll, 1.024_596_432_276_006_2, 1e-12);
    approx(ch4.calibrated_nll, 0.934_138_898_858_234, 1e-12);
    assert!(ch4.clamped);

    let noul2 = &table.buckets["noul:2"];
    approx(noul2.raw_temperature, 0.25, 1e-12);
    approx(noul2.temperature, 1.0, 1e-12);
    approx(noul2.raw_nll, 0.437_487_950_485_885_6, 1e-12);
    approx(noul2.calibrated_nll, 0.437_487_950_485_885_6, 1e-12);
    assert!(noul2.clamped);

    let sc3 = &table.buckets["score:3"];
    approx(sc3.temperature, 4.999_999_999_999_999, 1e-12);
    approx(sc3.raw_nll, 4.000_458_767_182_231, 1e-12);
    approx(sc3.calibrated_nll, 1.112_761_492_819_627_7, 1e-12);

    assert_eq!(
        table.warnings,
        vec![
            "type noul: fitted temperature 0.2500 < 1.00; clamped to 1.00",
            "bucket choice:4 has 3 < 10 samples; using choice fallback temperature 2.0367",
            "bucket noul:2: fitted temperature 0.2500 < 1.00; clamped to 1.00",
        ]
    );

    // Leave-one-suite-out cross-fitted uncertainties and metrics match Python to 1e-12.
    let (unc, folds) = cross_fit_calibrated_uncertainties(&samples, &opts).unwrap();
    approx(
        folds["s1"]
            .temperature_for(QuestionKind::Choice, 3)
            .unwrap(),
        2.156_064_683_745_917,
        1e-12,
    );
    approx(
        folds["s2"]
            .temperature_for(QuestionKind::Choice, 3)
            .unwrap(),
        2.179_506_699_369_868_6,
        1e-12,
    );
    approx(
        folds["s3"]
            .temperature_for(QuestionKind::Choice, 3)
            .unwrap(),
        1.797_174_507_011_089_6,
        1e-12,
    );

    let raw_conf: Vec<f64> = unc.iter().map(|u| u.raw_confidence).collect();
    let cal_conf: Vec<f64> = unc.iter().map(|u| u.calibrated_confidence).collect();
    let correct: Vec<bool> = samples
        .iter()
        .map(|s| {
            let mut best = 0usize;
            for idx in 1..s.raw_label_logits.len() {
                if s.raw_label_logits[idx] > s.raw_label_logits[best] {
                    best = idx;
                }
            }
            best == s.gold_index
        })
        .collect();
    let raw_dists: Vec<OrderedMap<f64>> = samples
        .iter()
        .map(|s| {
            calibrated_probabilities(&s.raw_label_logits, 1.0)
                .unwrap()
                .into_iter()
                .enumerate()
                .map(|(k, p)| (k.to_string(), p))
                .collect()
        })
        .collect();
    let cal_dists: Vec<OrderedMap<f64>> = unc
        .iter()
        .map(|u| {
            u.calibrated_probabilities
                .iter()
                .copied()
                .enumerate()
                .map(|(k, p)| (k.to_string(), p))
                .collect()
        })
        .collect();
    let gold_keys: Vec<String> = samples.iter().map(|s| s.gold_index.to_string()).collect();

    approx(
        expected_calibration_error(&raw_conf, &correct, 10, false).unwrap(),
        0.336_962_174_716_590_07,
        1e-12,
    );
    approx(
        expected_calibration_error(&raw_conf, &correct, 10, true).unwrap(),
        0.336_962_174_716_589_96,
        1e-12,
    );
    approx(
        brier_toplabel(&raw_conf, &correct).unwrap(),
        0.282_114_824_787_556_3,
        1e-12,
    );
    approx(
        multiclass_brier(&raw_dists, &gold_keys).unwrap(),
        0.568_212_526_212_048_5,
        1e-12,
    );
    approx(
        gold_nll(&raw_dists, &gold_keys).unwrap(),
        1.684_389_636_938_293,
        1e-12,
    );
    approx(
        area_under_risk_coverage(&raw_conf, &correct).unwrap(),
        0.404_808_080_808_080_84,
        1e-12,
    );

    approx(
        expected_calibration_error(&cal_conf, &correct, 10, false).unwrap(),
        0.186_474_194_767_062_48,
        1e-12,
    );
    approx(
        expected_calibration_error(&cal_conf, &correct, 10, true).unwrap(),
        0.224_099_002_598_072_7,
        1e-12,
    );
    approx(
        brier_toplabel(&cal_conf, &correct).unwrap(),
        0.209_729_207_391_046_4,
        1e-12,
    );
    approx(
        multiclass_brier(&cal_dists, &gold_keys).unwrap(),
        0.452_931_782_605_641_3,
        1e-12,
    );
    approx(
        gold_nll(&cal_dists, &gold_keys).unwrap(),
        0.764_184_029_808_220_4,
        1e-12,
    );
    approx(
        area_under_risk_coverage(&cal_conf, &correct).unwrap(),
        0.294_155_749_256_224_2,
        1e-12,
    );
}

#[test]
fn cross_fit_calibrated_uncertainties_isolates_held_out_suites() {
    let mut suite_a: Vec<CalibrationSample> = (0..10)
        .map(|i| {
            CalibrationSample::new(
                "suite_a",
                format!("a_{i}"),
                "q",
                QuestionKind::Noul,
                vec![5.0, 0.0],
                if i < 6 { 0 } else { 1 },
                1.0,
            )
            .unwrap()
        })
        .collect();
    let suite_b: Vec<CalibrationSample> = (0..10)
        .map(|i| {
            CalibrationSample::new(
                "suite_b",
                format!("b_{i}"),
                "q",
                QuestionKind::Noul,
                vec![1.5, 0.0],
                if i < 8 { 0 } else { 1 },
                1.0,
            )
            .unwrap()
        })
        .collect();

    let mut all = suite_a.clone();
    all.extend(suite_b.clone());
    let opts = FitTableOptions {
        min_bucket_samples: 5,
        ..FitTableOptions::default()
    };
    let (uncertainties, fold_tables) = cross_fit_calibrated_uncertainties(&all, &opts).unwrap();

    assert_eq!(fold_tables.len(), 2);
    assert_eq!(
        fold_tables["suite_a"].status,
        CalibrationStatus::ValidatedOnHeldOut
    );
    approx(
        uncertainties[0].temperature,
        fold_tables["suite_a"]
            .temperature_for(QuestionKind::Noul, 2)
            .unwrap(),
        1e-12,
    );
    approx(
        uncertainties[10].temperature,
        fold_tables["suite_b"]
            .temperature_for(QuestionKind::Noul, 2)
            .unwrap(),
        1e-12,
    );
    // Suite B gets Suite A's high temperature (> Suite B's own temperature).
    assert!(uncertainties[10].temperature > uncertainties[0].temperature);

    // Zero leakage: mutating Suite A's labels must NOT change fold_tables["suite_a"].
    for sample in &mut suite_a {
        sample.gold_index = 1;
    }
    let mut mutated = suite_a;
    mutated.extend(suite_b);
    let (_, mutated_folds) = cross_fit_calibrated_uncertainties(&mutated, &opts).unwrap();
    assert_eq!(mutated_folds["suite_a"], fold_tables["suite_a"]);
    assert_ne!(mutated_folds["suite_b"], fold_tables["suite_b"]);

    // Single-suite 5-fold cross-fitting fallback.
    let single_suite: Vec<CalibrationSample> = (0..6)
        .map(|i| {
            CalibrationSample::new(
                "only_one",
                format!("c{i}"),
                "q",
                QuestionKind::Noul,
                vec![2.0, 0.0],
                if i < 4 { 0 } else { 1 },
                1.0,
            )
            .unwrap()
        })
        .collect();
    let (single_unc, single_tables) = cross_fit_calibrated_uncertainties(
        &single_suite,
        &FitTableOptions {
            min_bucket_samples: 2,
            ..FitTableOptions::default()
        },
    )
    .unwrap();
    assert_eq!(single_unc.len(), 6);
    assert_eq!(single_tables.len(), 5);
    assert!(single_tables.contains_key("fold_0"));
    assert!(single_tables.contains_key("fold_4"));

    // Single-sample edge case.
    let one_sample = vec![single_suite[0].clone()];
    let (one_unc, one_tables) = cross_fit_calibrated_uncertainties(
        &one_sample,
        &FitTableOptions {
            min_bucket_samples: 1,
            ..FitTableOptions::default()
        },
    )
    .unwrap();
    assert_eq!(one_unc.len(), 1);
    assert!(one_tables.contains_key("all"));
    assert_eq!(
        one_tables["all"].status,
        CalibrationStatus::FittedRequiresHeldOutValidation
    );
}

#[test]
fn provenance_binding_and_file_loaders_reject_invalid_inputs() {
    let dir = tempdir().unwrap();
    let valid_model = "a".repeat(64);
    let valid_runtime = "b".repeat(64);

    let mut tbl = TemperatureCalibrationTable {
        model_sha256: None,
        runtime_sha256: Some(valid_runtime.clone()),
        prompt_version: Some(PROMPT_VERSION.to_owned()),
        ..TemperatureCalibrationTable::default()
    };
    let err = tbl
        .validate_provenance(&valid_model, &valid_runtime, PROMPT_VERSION)
        .unwrap_err();
    assert!(
        err.to_string().contains("lacks provenance: model_sha256"),
        "err={err}"
    );

    tbl.model_sha256 = Some(valid_model.clone());
    tbl.runtime_sha256 = Some("c".repeat(64));
    let err = tbl
        .validate_provenance(&valid_model, &valid_runtime, PROMPT_VERSION)
        .unwrap_err();
    assert!(err.to_string().contains("runtime_sha256"), "err={err}");

    tbl.runtime_sha256 = Some(valid_runtime.clone());
    let err = tbl
        .validate_provenance(&valid_model, &valid_runtime, "unridden-gemma-choice-v0")
        .unwrap_err();
    assert!(err.to_string().contains("prompt_version"), "err={err}");

    tbl.validate_provenance(&valid_model, &valid_runtime, PROMPT_VERSION)
        .unwrap();

    // Non-hex SHA rejected by table validation
    tbl.model_sha256 = Some("not-a-sha".to_owned());
    assert!(tbl.validate().is_err());

    // Malformed / invalid files rejected by loaders
    let bad_json = dir.path().join("bad.json");
    fs::write(&bad_json, "{").unwrap();
    assert!(
        load_calibration_table(&bad_json)
            .unwrap_err()
            .to_string()
            .contains("not valid JSON")
    );

    let wrong_shape = dir.path().join("shape.json");
    fs::write(&wrong_shape, json!({"buckets": 3}).to_string()).unwrap();
    assert!(
        load_calibration_table(&wrong_shape)
            .unwrap_err()
            .to_string()
            .contains("table schema")
    );

    assert!(
        load_calibration_table(&dir.path().join("missing.json"))
            .unwrap_err()
            .to_string()
            .contains("cannot read")
    );

    let bad_gate = dir.path().join("bad-gate.json");
    fs::write(
        &bad_gate,
        json!({"high_margin_threshold": 0.1, "low_margin_threshold": 0.5}).to_string(),
    )
    .unwrap();
    assert!(
        load_gate_config(Some(&bad_gate))
            .unwrap_err()
            .to_string()
            .contains("gate schema")
    );
    assert_eq!(
        load_gate_config(None).unwrap(),
        EscalationGateConfig::default()
    );
}

// ---------------------------------------------------------------------------
// Permutation consistency gate
// ---------------------------------------------------------------------------

#[test]
fn permutation_helpers_realign_answers_and_reject_mutated_semantics() {
    let mut criteria = OrderedMap::new();
    criteria.insert("billing".to_owned(), json!("Invoices and charges"));
    criteria.insert("support".to_owned(), json!("Technical troubleshooting"));
    criteria.insert("sales".to_owned(), json!("New subscriptions"));
    let choice = ChoiceQuestion {
        instructions: Some(json!("Pick the department")),
        criteria,
    };
    let permuted = permute_choice_question(&choice, None).unwrap();
    let perm_keys: Vec<&str> = permuted.criteria.keys().collect();
    assert_eq!(perm_keys, vec!["sales", "support", "billing"]);

    let orig_q = GateQuestion::Choice(choice.clone());
    let perm_q = GateQuestion::Choice(permuted);

    let orig_ans = GateAnswer::Choice(ChoiceAnswer {
        choice: "support".to_owned(),
        probabilities: OrderedMap::from_iter([
            ("billing", 0.10),
            ("support", 0.70),
            ("sales", 0.20),
        ]),
        confidence: 0.70,
    });
    let perm_ans_stable = GateAnswer::Choice(ChoiceAnswer {
        choice: "support".to_owned(),
        probabilities: OrderedMap::from_iter([
            ("sales", 0.22),
            ("support", 0.68),
            ("billing", 0.10),
        ]),
        confidence: 0.68,
    });
    let stability =
        compare_permutation_answers(&orig_q, &orig_ans, &perm_q, &perm_ans_stable).unwrap();
    assert!(!stability.flipped);
    assert_eq!(
        stability.realigned_probabilities.keys().collect::<Vec<_>>(),
        vec!["billing", "support", "sales"]
    );
    approx(stability.max_probability_delta, 0.02, 1e-12);
    approx(stability.total_variation_distance, 0.02, 1e-12);
    approx(stability.post_probe_margin, 0.69 - 0.21, 1e-12);

    let perm_ans_flipped = GateAnswer::Choice(ChoiceAnswer {
        choice: "sales".to_owned(),
        probabilities: OrderedMap::from_iter([
            ("sales", 0.65),
            ("support", 0.25),
            ("billing", 0.10),
        ]),
        confidence: 0.65,
    });
    let flipped =
        compare_permutation_answers(&orig_q, &orig_ans, &perm_q, &perm_ans_flipped).unwrap();
    assert!(flipped.flipped);
    assert_eq!(
        flipped.original_top1,
        Top1Value::Choice("support".to_owned())
    );
    assert_eq!(flipped.permuted_top1, Top1Value::Choice("sales".to_owned()));
    approx(flipped.total_variation_distance, 0.45, 1e-12);

    // Reject altered option keys or descriptions
    let err = permute_choice_question(&choice, Some(&["billing", "support", "other"])).unwrap_err();
    assert!(
        err.to_string().contains("exact same option keys"),
        "err={err}"
    );

    let altered_q = GateQuestion::Choice(ChoiceQuestion {
        instructions: Some(json!("Pick the department")),
        criteria: OrderedMap::from_iter([
            ("sales", json!("Different text")),
            ("support", json!("Technical troubleshooting")),
            ("billing", json!("Invoices and charges")),
        ]),
    });
    let err = realign_probabilities(&orig_q, &altered_q, &perm_ans_stable).unwrap_err();
    assert!(err.to_string().contains("altered description"), "err={err}");
}

#[test]
fn score_and_noul_permutation_realignment() {
    let score_q = ScoreQuestion {
        instructions: Some(json!("Rate severity")),
        criteria: vec![json!("low"), json!("medium"), json!("high")],
    };
    let perm_score = permute_score_question(&score_q).unwrap();
    assert_eq!(
        perm_score.criteria,
        vec![json!("high"), json!("medium"), json!("low")]
    );

    let orig_q = GateQuestion::Score(score_q);
    let perm_q = GateQuestion::Score(perm_score);
    let orig_ans = GateAnswer::Score(ScoreAnswer {
        score: 1.6,
        legend: OrderedMap::from_iter([
            ("0", json!("low")),
            ("1", json!("medium")),
            ("2", json!("high")),
        ]),
        probabilities: OrderedMap::from_iter([("0", 0.1), ("1", 0.2), ("2", 0.7)]),
        confidence: 0.7,
    });
    let perm_ans = GateAnswer::Score(ScoreAnswer {
        score: 0.4,
        legend: OrderedMap::from_iter([
            ("0", json!("high")),
            ("1", json!("medium")),
            ("2", json!("low")),
        ]),
        probabilities: OrderedMap::from_iter([("0", 0.7), ("1", 0.2), ("2", 0.1)]),
        confidence: 0.7,
    });

    let stability = compare_permutation_answers(&orig_q, &orig_ans, &perm_q, &perm_ans).unwrap();
    assert!(!stability.flipped);
    assert_eq!(stability.original_top1, Top1Value::ScoreLevel(2));
    assert_eq!(stability.permuted_top1, Top1Value::ScoreLevel(2));
    approx(stability.realigned_probabilities["0"], 0.1, 1e-12);
    approx(stability.realigned_probabilities["1"], 0.2, 1e-12);
    approx(stability.realigned_probabilities["2"], 0.7, 1e-12);
    approx(stability.total_variation_distance, 0.0, 1e-12);

    // Custom key order rejected on Score and Noul
    assert!(permute_question(&orig_q, Some(&["0", "1", "2"])).is_err());

    let noul_q = GateQuestion::Noul(NoulQuestion {
        instructions: Some(json!("check")),
        criteria: None,
    });
    assert!(!is_permutable(&noul_q));
    assert_eq!(permute_question(&noul_q, None).unwrap(), noul_q);
    let noul_ans = GateAnswer::Noul(NoulAnswer { noul: 0.75 });
    let canon = canonical_probabilities(&noul_q, &noul_ans).unwrap();
    approx(canon["true"], 0.75, 1e-12);
    approx(canon["false"], 0.25, 1e-12);
    let noul_stab = compare_permutation_answers(&noul_q, &noul_ans, &noul_q, &noul_ans).unwrap();
    assert!(!noul_stab.flipped);
    assert_eq!(noul_stab.original_top1, Top1Value::Noul(true));
    approx(noul_stab.total_variation_distance, 0.0, 1e-12);

    // Wire invariant: NoulAnswer never serializes a `confidence` field.
    let noul_json = serde_json::to_value(&noul_ans).unwrap();
    assert!(noul_json.get("confidence").is_none());
    assert_eq!(noul_json["type"], "noul");
}

// ---------------------------------------------------------------------------
// Two-stage escalation gate policy
// ---------------------------------------------------------------------------

#[test]
fn two_stage_escalation_gate_routes_borderline_and_catches_flips() {
    let choice_q = GateQuestion::Choice(ChoiceQuestion {
        instructions: Some(json!("Select route")),
        criteria: OrderedMap::from_iter([
            ("billing", json!("Invoices")),
            ("support", json!("Tech")),
            ("sales", json!("Orders")),
        ]),
    });
    let noul_q = GateQuestion::Noul(NoulQuestion {
        instructions: Some(json!("Is it urgent?")),
        criteria: None,
    });
    assert!(is_permutable(&choice_q));
    assert!(!is_permutable(&noul_q));

    let config = EscalationGateConfig::default();

    // 1. High margin -> AcceptPrimary
    let high = evaluate_question_gate(
        "q_high",
        &choice_q,
        &[5.0, 0.0, 0.0],
        0.95,
        Some(&config),
        None,
        None,
    )
    .unwrap();
    assert_eq!(high.action, GateAction::AcceptPrimary);
    assert_eq!(high.reason, GateReason::HighCalibratedMargin);

    // 2. Borderline margin -> Stage 1 requests RunPermutationProbe
    let border_logits = [0.6_f64.ln(), 0.25_f64.ln(), 0.15_f64.ln()];
    let stage1 = evaluate_question_gate(
        "q_border",
        &choice_q,
        &border_logits,
        0.9,
        Some(&config),
        None,
        None,
    )
    .unwrap();
    assert_eq!(stage1.action, GateAction::RunPermutationProbe);
    assert_eq!(stage1.reason, GateReason::BorderlineMargin);

    let questions =
        OrderedMap::from_iter([("q_high", choice_q.clone()), ("q_border", choice_q.clone())]);
    let decisions: OrderedMap<GateDecision> =
        OrderedMap::from_iter([("q_high", high), ("q_border", stage1)]);
    let probes = build_permutation_probe_questions(&questions, &decisions).unwrap();
    assert_eq!(probes.keys().collect::<Vec<_>>(), vec!["q_border"]);
    let permuted_q = &probes["q_border"];

    // Stage 2a: stable -> AcceptPrimary
    let orig_ans = GateAnswer::Choice(ChoiceAnswer {
        choice: "billing".to_owned(),
        probabilities: OrderedMap::from_iter([
            ("billing", 0.60),
            ("support", 0.25),
            ("sales", 0.15),
        ]),
        confidence: 0.60,
    });
    let stable_perm = GateAnswer::Choice(ChoiceAnswer {
        choice: "billing".to_owned(),
        probabilities: OrderedMap::from_iter([
            ("sales", 0.14),
            ("support", 0.24),
            ("billing", 0.62),
        ]),
        confidence: 0.62,
    });
    let stage2_stable = evaluate_question_gate(
        "q_border",
        &choice_q,
        &border_logits,
        0.9,
        Some(&config),
        None,
        Some(PermutationProbe {
            original_answer: &orig_ans,
            permuted_question: permuted_q,
            permuted_answer: &stable_perm,
        }),
    )
    .unwrap();
    assert_eq!(stage2_stable.action, GateAction::AcceptPrimary);
    assert_eq!(stage2_stable.reason, GateReason::PermutationStable);

    // Stage 2b: flipped -> Escalate(PermutationFlip)
    let flip_perm = GateAnswer::Choice(ChoiceAnswer {
        choice: "sales".to_owned(),
        probabilities: OrderedMap::from_iter([
            ("sales", 0.55),
            ("support", 0.25),
            ("billing", 0.20),
        ]),
        confidence: 0.55,
    });
    let stage2_flip = evaluate_question_gate(
        "q_border",
        &choice_q,
        &border_logits,
        0.9,
        Some(&config),
        None,
        Some(PermutationProbe {
            original_answer: &orig_ans,
            permuted_question: permuted_q,
            permuted_answer: &flip_perm,
        }),
    )
    .unwrap();
    assert_eq!(stage2_flip.action, GateAction::Escalate);
    assert_eq!(stage2_flip.reason, GateReason::PermutationFlip);

    // Stage 2c: TVD > max_tvd_threshold -> Escalate(PermutationTvd)
    let high_tvd_perm = GateAnswer::Choice(ChoiceAnswer {
        choice: "billing".to_owned(),
        probabilities: OrderedMap::from_iter([
            ("sales", 0.05),
            ("support", 0.05),
            ("billing", 0.90),
        ]),
        confidence: 0.90,
    });
    let stage2_tvd = evaluate_question_gate(
        "q_border",
        &choice_q,
        &border_logits,
        0.9,
        Some(&config),
        None,
        Some(PermutationProbe {
            original_answer: &orig_ans,
            permuted_question: permuted_q,
            permuted_answer: &high_tvd_perm,
        }),
    )
    .unwrap();
    assert_eq!(stage2_tvd.action, GateAction::Escalate);
    assert_eq!(stage2_tvd.reason, GateReason::PermutationTvd);

    // Stage 2d: post_probe_margin < threshold -> Escalate(LowPostProbeMargin)
    let low_post_margin_perm = GateAnswer::Choice(ChoiceAnswer {
        choice: "billing".to_owned(),
        probabilities: OrderedMap::from_iter([
            ("sales", 0.15),
            ("support", 0.40),
            ("billing", 0.45),
        ]),
        confidence: 0.45,
    });
    let stage2_low_margin = evaluate_question_gate(
        "q_border",
        &choice_q,
        &border_logits,
        0.9,
        Some(&config),
        None,
        Some(PermutationProbe {
            original_answer: &orig_ans,
            permuted_question: permuted_q,
            permuted_answer: &low_post_margin_perm,
        }),
    )
    .unwrap();
    assert_eq!(stage2_low_margin.action, GateAction::Escalate);
    assert_eq!(stage2_low_margin.reason, GateReason::LowPostProbeMargin);

    // 3. Low margin -> Escalate (or RunPermutationProbe when probe_before_escalate_on_low_margin)
    let low_logits = [0.40_f64.ln(), 0.35_f64.ln(), 0.25_f64.ln()];
    let low_decision = evaluate_question_gate(
        "q_low",
        &choice_q,
        &low_logits,
        0.9,
        Some(&config),
        None,
        None,
    )
    .unwrap();
    assert_eq!(low_decision.action, GateAction::Escalate);
    assert_eq!(low_decision.reason, GateReason::LowCalibratedMargin);

    let probe_on_low = EscalationGateConfig {
        probe_before_escalate_on_low_margin: true,
        ..config.clone()
    };
    let low_probed = evaluate_question_gate(
        "q_low",
        &choice_q,
        &low_logits,
        0.9,
        Some(&probe_on_low),
        None,
        None,
    )
    .unwrap();
    assert_eq!(low_probed.action, GateAction::RunPermutationProbe);
    assert_eq!(low_probed.reason, GateReason::BorderlineMargin);

    // 4. Low coverage -> Escalate(LowCoverage)
    let low_cov = evaluate_question_gate(
        "q_cov",
        &choice_q,
        &[5.0, 0.0, 0.0],
        0.02,
        Some(&config),
        None,
        None,
    )
    .unwrap();
    assert_eq!(low_cov.action, GateAction::Escalate);
    assert_eq!(low_cov.reason, GateReason::LowCoverage);

    // 5. Borderline noul -> Escalate(LowCalibratedMargin)
    let noul_border = evaluate_question_gate(
        "q_noul",
        &noul_q,
        &[0.65_f64.ln(), 0.35_f64.ln()],
        0.9,
        Some(&config),
        None,
        None,
    )
    .unwrap();
    assert_eq!(noul_border.action, GateAction::Escalate);
    assert_eq!(noul_border.reason, GateReason::LowCalibratedMargin);

    // 6. Ordered threshold guard
    let bad_cfg = EscalationGateConfig {
        low_margin_threshold: 0.7,
        high_margin_threshold: 0.5,
        ..EscalationGateConfig::default()
    };
    assert!(bad_cfg.validate().is_err());

    // 7. JSON roundtrip of GateDecision
    let roundtrip: GateDecision =
        serde_json::from_value(serde_json::to_value(&stage2_stable).unwrap()).unwrap();
    assert_eq!(roundtrip, stage2_stable);
}

#[test]
fn gate_exact_softmax_boundary_matches_python_neumaier() {
    let choice_q = GateQuestion::Choice(ChoiceQuestion {
        instructions: Some(json!("pick")),
        criteria: OrderedMap::from_iter([
            ("a", json!("first")),
            ("b", json!("second")),
            ("c", json!("third")),
        ]),
    });
    let mut table = TemperatureCalibrationTable::default();
    table.type_fallbacks.insert(QuestionKind::Choice, 1.25);

    // Logits [2.0, 1.0, 3.0], T = 1.25, coverage = 0.75:
    // exact Python Neumaier margin is 0.3334923315127644 (naive Rust sum gives 1 ULP less).
    let logits_a = [2.0, 1.0, 3.0];
    let thr_a = 0.333_492_331_512_764_4_f64;

    let high_cfg_a = EscalationGateConfig {
        high_margin_threshold: thr_a,
        low_margin_threshold: 0.0,
        ..EscalationGateConfig::default()
    };
    let dec_high_a = evaluate_question_gate(
        "q_a_high",
        &choice_q,
        &logits_a,
        0.75,
        Some(&high_cfg_a),
        Some(&table),
        None,
    )
    .unwrap();
    assert_eq!(dec_high_a.uncertainty.calibrated_probability_margin, thr_a);
    assert_eq!(dec_high_a.action, GateAction::AcceptPrimary);
    assert_eq!(dec_high_a.reason, GateReason::HighCalibratedMargin);

    let low_cfg_a = EscalationGateConfig {
        high_margin_threshold: 1.0,
        low_margin_threshold: thr_a,
        ..EscalationGateConfig::default()
    };
    let dec_low_a = evaluate_question_gate(
        "q_a_low",
        &choice_q,
        &logits_a,
        0.75,
        Some(&low_cfg_a),
        Some(&table),
        None,
    )
    .unwrap();
    assert_eq!(dec_low_a.uncertainty.calibrated_probability_margin, thr_a);
    assert_eq!(dec_low_a.action, GateAction::RunPermutationProbe);
    assert_eq!(dec_low_a.reason, GateReason::BorderlineMargin);

    // Opposite ULP direction: logits [3.0, 0.0, 2.0], T = 1.25, coverage = 0.75:
    // exact Python Neumaier margin is 0.35756770112567876 (naive Rust sum gives 0.3575677011256788).
    let logits_b = [3.0, 0.0, 2.0];
    let thr_b = 0.357_567_701_125_678_8_f64;

    let high_cfg_b = EscalationGateConfig {
        high_margin_threshold: thr_b,
        low_margin_threshold: 0.0,
        ..EscalationGateConfig::default()
    };
    let dec_high_b = evaluate_question_gate(
        "q_b_high",
        &choice_q,
        &logits_b,
        0.75,
        Some(&high_cfg_b),
        Some(&table),
        None,
    )
    .unwrap();
    assert_eq!(
        dec_high_b.uncertainty.calibrated_probability_margin,
        0.357_567_701_125_678_76_f64
    );
    assert_eq!(dec_high_b.action, GateAction::RunPermutationProbe);
    assert_eq!(dec_high_b.reason, GateReason::BorderlineMargin);

    let low_cfg_b = EscalationGateConfig {
        high_margin_threshold: 1.0,
        low_margin_threshold: thr_b,
        ..EscalationGateConfig::default()
    };
    let dec_low_b = evaluate_question_gate(
        "q_b_low",
        &choice_q,
        &logits_b,
        0.75,
        Some(&low_cfg_b),
        Some(&table),
        None,
    )
    .unwrap();
    assert_eq!(dec_low_b.action, GateAction::Escalate);
    assert_eq!(dec_low_b.reason, GateReason::LowCalibratedMargin);
}

// ---------------------------------------------------------------------------
// Selective-prediction & paired-escalation metrics
// ---------------------------------------------------------------------------

#[test]
fn selective_prediction_and_escalation_metrics_handle_ties() {
    let scores = [1.0, 1.0, 1.0, 1.0, 0.6, 0.6];
    let correct = [true, true, true, false, false, false];

    let curve = risk_coverage_curve(&scores, &correct).unwrap();
    assert_eq!(curve.len(), 2);
    assert_eq!(curve[0].accepted_count, 4);
    approx(curve[0].coverage, 4.0 / 6.0, 1e-12);
    approx(curve[0].accuracy, 0.75, 1e-12);
    approx(curve[0].risk, 0.25, 1e-12);
    assert_eq!(curve[1].accepted_count, 6);
    approx(curve[1].risk, 0.5, 1e-12);

    let aurc = area_under_risk_coverage(&scores, &correct).unwrap();
    assert!(aurc > 0.0 && aurc < 0.5);
    approx(
        coverage_at_risk(&scores, &correct, 0.30).unwrap(),
        4.0 / 6.0,
        1e-12,
    );
    approx(
        coverage_at_risk(&scores, &correct, 0.10).unwrap(),
        0.0,
        1e-12,
    );

    approx(
        brier_toplabel(&[1.0, 0.0], &[true, false]).unwrap(),
        0.0,
        1e-12,
    );
    approx(
        multiclass_brier(
            &[
                OrderedMap::from_iter([("a", 0.8), ("b", 0.2)]),
                OrderedMap::from_iter([("a", 0.1), ("b", 0.9)]),
            ],
            &["a", "b"],
        )
        .unwrap(),
        0.05,
        1e-12,
    );
    approx(
        gold_nll(&[OrderedMap::from_iter([("a", 0.5), ("b", 0.5)])], &["a"]).unwrap(),
        2.0_f64.ln(),
        1e-12,
    );
    approx(
        expected_calibration_error(
            &[0.8, 0.8, 0.8, 0.8, 0.8],
            &[true, true, true, true, false],
            5,
            false,
        )
        .unwrap(),
        0.0,
        1e-12,
    );
    approx(
        expected_calibration_error(
            &[0.8, 0.8, 0.8, 0.8, 0.8],
            &[true, true, true, true, false],
            5,
            true,
        )
        .unwrap(),
        0.0,
        1e-12,
    );

    let primary_ok = [true, true, false, false];
    let secondary_ok = [true, false, true, true];
    let point = evaluate_escalation_budget(
        "margin",
        &[0.9, 0.8, 0.2, 0.1],
        &primary_ok,
        &secondary_ok,
        2,
    )
    .unwrap();
    assert_eq!(point.rescues, 2);
    assert_eq!(point.reversals, 0);
    assert_eq!(point.net_gain, 2);
    assert!(point.rescue_to_reversal_ratio.is_none());
    approx(point.routed_accuracy, 1.0, 1e-12);

    let zero_budget = evaluate_escalation_budget(
        "margin",
        &[0.9, 0.8, 0.2, 0.1],
        &primary_ok,
        &secondary_ok,
        0,
    )
    .unwrap();
    assert!(zero_budget.threshold.is_none());
    approx(zero_budget.routed_accuracy, 0.5, 1e-12);
}

// ---------------------------------------------------------------------------
// Offline fitting & paired evaluation helpers + served Engine integration
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct ObsProvenance<'a> {
    model_sha: &'a str,
    runtime_sha: &'a str,
    prompt_version: &'a str,
}

fn make_choice_observation(
    suite: &str,
    case: &str,
    logits: &[f64],
    expected: &str,
    got: &str,
    prov: ObsProvenance<'_>,
) -> Value {
    let probs = calibrated_probabilities(logits, 1.0).unwrap();
    let max_p = probs.iter().copied().fold(0.0_f64, f64::max);
    json!({
        "suite": suite,
        "case": case,
        "difficulty": "medium",
        "status": "ok",
        "request": {
            "model": GEMMA,
            "state": "fixture state",
            "questions": {
                "q1": {
                    "type": "choice",
                    "instructions": "pick",
                    "criteria": {"a": "opt a", "b": "opt b", "c": "opt c"}
                }
            }
        },
        "response": {
            "model": GEMMA,
            "answers": {
                "q1": {
                    "type": "choice",
                    "choice": got,
                    "probabilities": {"a": probs[0], "b": probs[1], "c": probs[2]},
                    "confidence": max_p
                }
            },
            "diagnostics": {
                "q1": {
                    "raw_label_logits": logits,
                    "coverage": 0.95,
                    "model_sha256": prov.model_sha,
                    "runtime_sha256": prov.runtime_sha,
                    "prompt_version": prov.prompt_version
                }
            }
        },
        "outcomes": [
            {
                "suite": suite,
                "case": case,
                "difficulty": "medium",
                "qid": "q1",
                "type": "choice",
                "expected": expected,
                "got": got,
                "correct": got == expected,
                "confidence": max_p,
                "probabilities": {"a": probs[0], "b": probs[1], "c": probs[2]}
            }
        ]
    })
}

#[test]
fn offline_evaluate_paired_runs_end_to_end() {
    let dir = tempdir().unwrap();
    let m_sha = "a".repeat(64);
    let r_sha = "b".repeat(64);
    let prov = ObsProvenance {
        model_sha: &m_sha,
        runtime_sha: &r_sha,
        prompt_version: PROMPT_VERSION,
    };
    let p_rows = [
        make_choice_observation("s1", "c1", &[4.0, 0.0, 0.0], "a", "a", prov),
        make_choice_observation("s1", "c2", &[0.4, 0.3, 0.0], "b", "a", prov),
        make_choice_observation("s2", "c3", &[4.0, 0.0, 0.0], "a", "a", prov),
        make_choice_observation("s2", "c4", &[0.5, 0.4, 0.0], "b", "a", prov),
    ];
    let s_rows = [
        make_choice_observation("s1", "c1", &[4.0, 0.0, 0.0], "a", "a", prov),
        make_choice_observation("s1", "c2", &[0.0, 3.0, 0.0], "b", "b", prov),
        make_choice_observation("s2", "c3", &[4.0, 0.0, 0.0], "a", "a", prov),
        make_choice_observation("s2", "c4", &[0.0, 3.0, 0.0], "b", "b", prov),
    ];

    let primary_path = dir.path().join("primary.jsonl");
    let secondary_path = dir.path().join("secondary.jsonl");
    fs::write(
        &primary_path,
        p_rows
            .iter()
            .map(Value::to_string)
            .collect::<Vec<_>>()
            .join("\n")
            + "\n",
    )
    .unwrap();
    fs::write(
        &secondary_path,
        s_rows
            .iter()
            .map(Value::to_string)
            .collect::<Vec<_>>()
            .join("\n")
            + "\n",
    )
    .unwrap();

    let (report, table) = evaluate_paired_runs(&primary_path, &secondary_path, &[1, 2], 2).unwrap();
    assert_eq!(report.questions, 4);
    assert_eq!(report.suites, 2);
    assert_eq!(report.baseline.primary_correct, 2);
    assert_eq!(report.baseline.secondary_correct, 4);
    assert!(table.buckets.contains_key("choice:3"));
    let budget2 = report.escalation_curves["calibrated_probability_margin"]
        .iter()
        .find(|p| p.budget_questions == 2)
        .unwrap();
    assert_eq!(budget2.rescues, 2);
    assert_eq!(budget2.reversals, 0);
    approx(budget2.routed_accuracy, 1.0, 1e-12);
}

fn make_multi_question_observation(
    suite: &str,
    case: &str,
    choice_logits: &[f64; 3],
    noul_logits: &[f64; 2],
    score_logits: &[f64; 3],
    prov: ObsProvenance<'_>,
) -> Value {
    let c_probs = calibrated_probabilities(choice_logits, 1.0).unwrap();
    let n_probs = calibrated_probabilities(noul_logits, 1.0).unwrap();
    let s_probs = calibrated_probabilities(score_logits, 1.0).unwrap();
    let c_got = ["a", "b", "c"][c_probs
        .iter()
        .enumerate()
        .max_by(|(_, x), (_, y)| x.total_cmp(y))
        .unwrap()
        .0];
    let n_got = n_probs[0] >= 0.5;
    let s_got = s_probs
        .iter()
        .enumerate()
        .max_by(|(_, x), (_, y)| x.total_cmp(y))
        .unwrap()
        .0;
    let s_score: f64 = s_probs.iter().enumerate().map(|(i, p)| i as f64 * p).sum();
    json!({
        "suite": suite,
        "case": case,
        "difficulty": "medium",
        "status": "ok",
        "request": {
            "model": GEMMA,
            "state": format!("state for {suite}/{case}"),
            "questions": {
                "q_choice": {
                    "type": "choice",
                    "instructions": "pick option",
                    "criteria": {"a": "opt a", "b": "opt b", "c": "opt c"}
                },
                "q_noul": {
                    "type": "noul",
                    "instructions": "is valid"
                },
                "q_score": {
                    "type": "score",
                    "instructions": "rate severity",
                    "criteria": ["low", "medium", "high"]
                }
            }
        },
        "response": {
            "model": GEMMA,
            "answers": {
                "q_choice": {
                    "type": "choice",
                    "choice": c_got,
                    "probabilities": {"a": c_probs[0], "b": c_probs[1], "c": c_probs[2]},
                    "confidence": c_probs.iter().copied().fold(0.0_f64, f64::max)
                },
                "q_noul": {
                    "type": "noul",
                    "noul": n_probs[0]
                },
                "q_score": {
                    "type": "score",
                    "score": s_score,
                    "legend": {"0": "low", "1": "medium", "2": "high"},
                    "probabilities": {"0": s_probs[0], "1": s_probs[1], "2": s_probs[2]},
                    "confidence": s_probs.iter().copied().fold(0.0_f64, f64::max)
                }
            },
            "diagnostics": {
                "q_choice": {
                    "raw_label_logits": choice_logits,
                    "coverage": 0.95,
                    "model_sha256": prov.model_sha,
                    "runtime_sha256": prov.runtime_sha,
                    "prompt_version": prov.prompt_version
                },
                "q_noul": {
                    "raw_label_logits": noul_logits,
                    "coverage": 0.95,
                    "model_sha256": prov.model_sha,
                    "runtime_sha256": prov.runtime_sha,
                    "prompt_version": prov.prompt_version
                },
                "q_score": {
                    "raw_label_logits": score_logits,
                    "coverage": 0.95,
                    "model_sha256": prov.model_sha,
                    "runtime_sha256": prov.runtime_sha,
                    "prompt_version": prov.prompt_version
                }
            }
        },
        "outcomes": [
            {
                "qid": "q_choice",
                "type": "choice",
                "expected": "a",
                "got": c_got,
                "correct": c_got == "a"
            },
            {
                "qid": "q_noul",
                "type": "noul",
                "expected": true,
                "got": n_got,
                "correct": n_got
            },
            {
                "qid": "q_score",
                "type": "score",
                "expected": 2,
                "got": s_got,
                "correct": s_got == 2
            }
        ]
    })
}

fn write_jsonl(path: &std::path::Path, rows: &[Value]) {
    let body = rows
        .iter()
        .map(Value::to_string)
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    fs::write(path, body).unwrap();
}

fn reverse_object_keys(value: &mut Value) {
    let obj = value.as_object_mut().unwrap();
    let entries: Vec<(String, Value)> = obj.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    let mut reversed = Map::with_capacity(entries.len());
    for (k, v) in entries.into_iter().rev() {
        reversed.insert(k, v);
    }
    *obj = reversed;
}

#[test]
fn paired_validation_accepts_distinct_models_and_reordering_and_rejects_mismatches() {
    let dir = tempdir().unwrap();
    let p_model = "1".repeat(64);
    let p_runtime = "2".repeat(64);
    let s_model = "3".repeat(64);
    let s_runtime = "4".repeat(64);
    let p_prov = ObsProvenance {
        model_sha: &p_model,
        runtime_sha: &p_runtime,
        prompt_version: PROMPT_VERSION,
    };
    let s_prov = ObsProvenance {
        model_sha: &s_model,
        runtime_sha: &s_runtime,
        prompt_version: PROMPT_VERSION,
    };

    let base_primary = vec![
        make_multi_question_observation(
            "s1",
            "c1",
            &[3.0, 0.0, -1.0],
            &[2.0, 0.0],
            &[-1.0, 0.0, 3.0],
            p_prov,
        ),
        make_multi_question_observation(
            "s2",
            "c2",
            &[0.1, 0.4, 0.0],
            &[0.0, 1.5],
            &[0.0, 1.0, 0.5],
            p_prov,
        ),
    ];
    let base_secondary = vec![
        make_multi_question_observation(
            "s1",
            "c1",
            &[4.0, 0.0, -1.0],
            &[3.0, 0.0],
            &[-1.0, 0.0, 4.0],
            s_prov,
        ),
        make_multi_question_observation(
            "s2",
            "c2",
            &[3.5, 0.0, -1.0],
            &[2.5, 0.0],
            &[-1.0, 0.0, 3.5],
            s_prov,
        ),
    ];

    let p0 = dir.path().join("base-p.jsonl");
    let s0 = dir.path().join("base-s.jsonl");
    write_jsonl(&p0, &base_primary);
    write_jsonl(&s0, &base_secondary);
    let (base_report, base_table) = evaluate_paired_runs(&p0, &s0, &[1, 3], 2).unwrap();
    assert_eq!(base_report.questions, 6);
    assert_eq!(base_report.baseline.primary_correct, 3);
    assert_eq!(base_report.baseline.secondary_correct, 6);
    base_table
        .validate_provenance(&p_model, &p_runtime, PROMPT_VERSION)
        .unwrap();

    // Positive: reordering cases, request.questions keys, and outcomes on either side.
    for side in ["primary", "secondary"] {
        for kind in ["case-order", "question-key-order", "outcome-order"] {
            let mut p_rows = base_primary.clone();
            let mut s_rows = base_secondary.clone();
            let target = if side == "primary" {
                &mut p_rows
            } else {
                &mut s_rows
            };
            match kind {
                "case-order" => target.reverse(),
                "question-key-order" => reverse_object_keys(&mut target[0]["request"]["questions"]),
                "outcome-order" => target[0]["outcomes"].as_array_mut().unwrap().reverse(),
                _ => unreachable!(),
            }
            let pp = dir.path().join(format!("pos-{side}-{kind}-p.jsonl"));
            let sp = dir.path().join(format!("pos-{side}-{kind}-s.jsonl"));
            write_jsonl(&pp, &p_rows);
            write_jsonl(&sp, &s_rows);
            let (report, table) = evaluate_paired_runs(&pp, &sp, &[1, 3], 2).unwrap();
            assert_eq!(report.questions, base_report.questions, "{side} {kind}");
            assert_eq!(report.baseline, base_report.baseline, "{side} {kind}");
            assert_eq!(table, base_table, "{side} {kind}");
        }
    }

    // Negative: provenance mixing, duplicates, missing fields, and semantic/order mismatches
    // must be rejected on BOTH primary and secondary sides.
    let neg_cases = [
        "mixed-model-sha",
        "mixed-runtime-sha",
        "mixed-prompt-version",
        "duplicate-case",
        "duplicate-outcome",
        "missing-questions",
        "empty-questions",
        "missing-question-key",
        "missing-outcome",
        "missing-diagnostic",
        "state-mismatch",
        "rubric-mismatch",
        "choice-criterion-order",
        "score-criterion-order",
        "gold-noul-mismatch",
        "gold-choice-mismatch",
    ];
    for side in ["primary", "secondary"] {
        for case_name in neg_cases {
            let mut p_rows = base_primary.clone();
            let mut s_rows = base_secondary.clone();
            let target = if side == "primary" {
                &mut p_rows
            } else {
                &mut s_rows
            };
            match case_name {
                "mixed-model-sha" => {
                    target[0]["response"]["diagnostics"]["q_choice"]["model_sha256"] =
                        json!("9".repeat(64));
                }
                "mixed-runtime-sha" => {
                    target[0]["response"]["diagnostics"]["q_choice"]["runtime_sha256"] =
                        json!("8".repeat(64));
                }
                "mixed-prompt-version" => {
                    target[0]["response"]["diagnostics"]["q_choice"]["prompt_version"] =
                        json!("unridden-rubric-first-v1");
                }
                "duplicate-case" => {
                    let dup = target[0].clone();
                    target.push(dup);
                }
                "duplicate-outcome" => {
                    let dup = target[0]["outcomes"][0].clone();
                    target[0]["outcomes"].as_array_mut().unwrap().push(dup);
                }
                "missing-questions" => {
                    target[0]["request"]
                        .as_object_mut()
                        .unwrap()
                        .remove("questions");
                }
                "empty-questions" => {
                    target[0]["request"]["questions"] = json!({});
                }
                "missing-question-key" => {
                    target[0]["request"]["questions"]
                        .as_object_mut()
                        .unwrap()
                        .remove("q_choice");
                }
                "missing-outcome" => {
                    target[0]["outcomes"].as_array_mut().unwrap().pop();
                }
                "missing-diagnostic" => {
                    target[0]["response"]["diagnostics"]
                        .as_object_mut()
                        .unwrap()
                        .remove("q_choice");
                }
                "state-mismatch" => {
                    target[0]["request"]["state"] = json!("different state");
                }
                "rubric-mismatch" => {
                    target[0]["request"]["questions"]["q_choice"]["instructions"] =
                        json!("different rubric");
                }
                "choice-criterion-order" => {
                    reverse_object_keys(
                        &mut target[0]["request"]["questions"]["q_choice"]["criteria"],
                    );
                }
                "score-criterion-order" => {
                    target[0]["request"]["questions"]["q_score"]["criteria"]
                        .as_array_mut()
                        .unwrap()
                        .reverse();
                }
                "gold-noul-mismatch" => {
                    target[0]["outcomes"][1]["expected"] = json!(false);
                }
                "gold-choice-mismatch" => {
                    target[0]["outcomes"][0]["expected"] = json!("b");
                }
                _ => unreachable!(),
            }
            let pp = dir.path().join(format!("neg-{side}-{case_name}-p.jsonl"));
            let sp = dir.path().join(format!("neg-{side}-{case_name}-s.jsonl"));
            write_jsonl(&pp, &p_rows);
            write_jsonl(&sp, &s_rows);
            assert!(
                load_paired_questions(&pp, &sp).is_err(),
                "expected rejection for {side} {case_name}"
            );
        }
    }
}

#[cfg(unix)]
#[tokio::test]
async fn fitted_table_binds_cleanly_to_served_engine_and_probes_borderline() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let worker = root.join("worker");
    support::install_fixture_worker(&worker);

    let model = root.join("model");
    fs::write(&model, GEMMA).unwrap();
    let model_sha = sha256_bytes(GEMMA.as_bytes());

    let runtime = root.join("runtime");
    fs::create_dir(&runtime).unwrap();
    fs::write(runtime.join("lib"), b"fixture").unwrap();
    let inventory = json!({"lib": sha256_bytes(b"fixture")});
    let runtime_sha = sha256_bytes(inventory.to_string().as_bytes());
    let manifest_path = root.join("build.json");
    fs::write(
        &manifest_path,
        json!({
            "schema_version": 2,
            "executable": "worker",
            "executable_sha256": support::fixture_worker_sha256(),
            "runtime_dir": "runtime",
            "runtime_sha256": inventory,
            "runtime_bundle_sha256": runtime_sha,
            "execution_mode": "full",
            "generated_tokens": 0,
            "callbacks_enabled": false,
            "llama_revision": "fixture"
        })
        .to_string(),
    )
    .unwrap();

    // Fit table from observations matching this worker's exact provenance.
    let obs_path = root.join("observations.jsonl");
    let prov = ObsProvenance {
        model_sha: &model_sha,
        runtime_sha: &runtime_sha,
        prompt_version: PROMPT_VERSION,
    };
    let mut lines = Vec::new();
    for i in 0..12 {
        let logits = if i % 3 != 0 {
            [3.0, 0.0, -1.0]
        } else {
            [0.2, 0.0, -1.0]
        };
        let gold = if i % 4 != 0 { "a" } else { "b" };
        lines.push(
            make_choice_observation(
                if i < 6 { "s1" } else { "s2" },
                &format!("c{i}"),
                &logits,
                gold,
                "a",
                prov,
            )
            .to_string(),
        );
    }
    lines.push(
        json!({"suite": "s2", "case": "failed", "status": "error", "outcomes": []}).to_string(),
    );
    fs::write(&obs_path, lines.join("\n") + "\n").unwrap();

    let table = fit_from_observations(&obs_path, 10).unwrap();
    let table_path = root.join("table.json");
    fs::write(&table_path, serde_json::to_string_pretty(&table).unwrap()).unwrap();

    let gate_path = root.join("gate.json");
    fs::write(
        &gate_path,
        json!({"high_margin_threshold": 1.0, "low_margin_threshold": 0.0}).to_string(),
    )
    .unwrap();

    let cfg = NativeConfig {
        manifest: manifest_path,
        model,
        log: root.join("worker.log"),
        model_sha256: Some(model_sha.clone()),
        calibration_table: Some(table_path),
        gate_config: Some(gate_path),
        ..Default::default()
    };
    let engine = Engine::start(cfg).await.unwrap();
    let models = engine.models();
    let model_entry = &models["models"][0];
    assert_eq!(
        model_entry["capabilities"]["calibrated_confidence"],
        CALIBRATED_CONFIDENCE_FORMULA
    );
    assert_eq!(model_entry["capabilities"]["escalation_gate"], true);
    assert_eq!(model_entry["calibration"]["model_sha256"], model_sha);
    assert_eq!(model_entry["calibration"]["runtime_sha256"], runtime_sha);
    assert_eq!(model_entry["calibration"]["prompt_version"], PROMPT_VERSION);

    let req = json!({
        "state": "sample state",
        "questions": {
            "route": {
                "type": "choice",
                "instructions": "pick",
                "criteria": {"a": "first", "b": "second", "c": "third"}
            }
        }
    });
    let plain = engine
        .decide(
            req.clone(),
            Options {
                diagnostics: true,
                probe: false,
            },
        )
        .await
        .unwrap();
    let probed = engine
        .decide(
            req,
            Options {
                diagnostics: true,
                probe: true,
            },
        )
        .await
        .unwrap();
    assert_eq!(probed["answers"], plain["answers"]);
    assert_eq!(probed["usage"]["output_tokens"], 0);
    assert!(
        probed["usage"]["input_tokens"].as_u64().unwrap()
            > plain["usage"]["input_tokens"].as_u64().unwrap()
    );
    assert!(probed["diagnostics"]["route"]["calibration"].is_object());
    assert!(probed["diagnostics"]["route"]["gate"]["probe"].is_object());
    assert_eq!(
        probed["diagnostics"]["route"]["gate"]["probe"]["generated_tokens"],
        0
    );
    engine.close().await;
}

// ---------------------------------------------------------------------------
// CLI tests for `sidepull fit-calibration` and `sidepull evaluate-gate`
// ---------------------------------------------------------------------------

#[cfg(feature = "cli")]
mod cli_tests {
    use super::*;
    use std::process::Command;

    fn sidepull_bin() -> &'static str {
        env!("CARGO_BIN_EXE_sidepull")
    }

    #[test]
    fn cli_help_smoke_for_calibration_and_gate_subcommands() {
        for (args, expected_flags) in [
            (
                &["fit-calibration", "--help"][..],
                &["--observations", "--out", "--min-bucket-samples"][..],
            ),
            (
                &["evaluate-gate", "--help"][..],
                &["--primary", "--secondary", "--out", "--calibration-out"][..],
            ),
        ] {
            let out = Command::new(sidepull_bin()).args(args).output().unwrap();
            assert!(
                out.status.success(),
                "args={args:?} stderr={}",
                String::from_utf8_lossy(&out.stderr)
            );
            let stdout = String::from_utf8_lossy(&out.stdout);
            for flag in expected_flags {
                assert!(
                    stdout.contains(flag),
                    "missing {flag} in `sidepull {}` help:\n{stdout}",
                    args.join(" ")
                );
            }
        }
    }

    #[test]
    fn cli_fit_calibration_writes_table_and_enforces_guards() {
        let dir = tempdir().unwrap();
        let m_sha = "a".repeat(64);
        let r_sha = "b".repeat(64);
        let obs_path = dir.path().join("observations.jsonl");

        let prov = ObsProvenance {
            model_sha: &m_sha,
            runtime_sha: &r_sha,
            prompt_version: PROMPT_VERSION,
        };
        let mut rows: Vec<Value> = (0..12)
            .map(|i| {
                let logits = if i % 3 != 0 {
                    [3.0, 0.0, -1.0]
                } else {
                    [0.2, 0.0, -1.0]
                };
                let gold = if i % 4 != 0 { "a" } else { "b" };
                make_choice_observation(
                    if i < 6 { "s1" } else { "s2" },
                    &format!("c{i}"),
                    &logits,
                    gold,
                    "a",
                    prov,
                )
            })
            .collect();
        rows.push(json!({"suite": "s2", "case": "failed", "status": "error", "outcomes": []}));
        fs::write(
            &obs_path,
            rows.iter()
                .map(Value::to_string)
                .collect::<Vec<_>>()
                .join("\n")
                + "\n",
        )
        .unwrap();

        let table_out = dir.path().join("fitted/table.json");
        let run = Command::new(sidepull_bin())
            .args(["fit-calibration", "--observations"])
            .arg(&obs_path)
            .arg("--out")
            .arg(&table_out)
            .output()
            .unwrap();
        assert!(
            run.status.success(),
            "stderr={}",
            String::from_utf8_lossy(&run.stderr)
        );
        let summary: Value = serde_json::from_slice(&run.stdout).unwrap();
        assert_eq!(summary["samples"], 12);
        assert_eq!(summary["status"], "fitted_requires_held_out_validation");
        assert!(summary["buckets"]["choice:3"].is_object());

        let loaded = load_calibration_table(&table_out).unwrap();
        loaded
            .validate_provenance(&m_sha, &r_sha, PROMPT_VERSION)
            .unwrap();
        assert_eq!(loaded.buckets["choice:3"].sample_count, 12);
        assert!((1.0..=5.0).contains(&loaded.buckets["choice:3"].temperature));

        // Existing --out refused with exit code 2
        let existing = Command::new(sidepull_bin())
            .args(["fit-calibration", "--observations"])
            .arg(&obs_path)
            .arg("--out")
            .arg(&table_out)
            .output()
            .unwrap();
        assert_eq!(existing.status.code(), Some(2));
        let stderr = String::from_utf8_lossy(&existing.stderr);
        assert!(
            stderr.starts_with("error:") && stderr.contains("output exists"),
            "stderr={stderr}"
        );

        // Mixed provenance refused with exit code 2
        let mut mixed = rows[..12].to_vec();
        mixed[3]["response"]["diagnostics"]["q1"]["runtime_sha256"] = json!("d".repeat(64));
        let mixed_path = dir.path().join("mixed.jsonl");
        fs::write(
            &mixed_path,
            mixed
                .iter()
                .map(Value::to_string)
                .collect::<Vec<_>>()
                .join("\n")
                + "\n",
        )
        .unwrap();
        let mixed_out = dir.path().join("mixed-out.json");
        let mixed_run = Command::new(sidepull_bin())
            .args(["fit-calibration", "--observations"])
            .arg(&mixed_path)
            .arg("--out")
            .arg(&mixed_out)
            .output()
            .unwrap();
        assert_eq!(mixed_run.status.code(), Some(2));
        let stderr = String::from_utf8_lossy(&mixed_run.stderr);
        assert!(
            stderr.starts_with("error:") && stderr.contains("mix provenance"),
            "stderr={stderr}"
        );
        assert!(!mixed_out.exists());

        // Missing diagnostics refused with exit code 2
        let mut bare = rows[..12].to_vec();
        bare[0]["response"]
            .as_object_mut()
            .unwrap()
            .remove("diagnostics");
        let bare_path = dir.path().join("bare.jsonl");
        fs::write(
            &bare_path,
            bare.iter()
                .map(Value::to_string)
                .collect::<Vec<_>>()
                .join("\n")
                + "\n",
        )
        .unwrap();
        let bare_run = Command::new(sidepull_bin())
            .args(["fit-calibration", "--observations"])
            .arg(&bare_path)
            .arg("--out")
            .arg(dir.path().join("bare-out.json"))
            .output()
            .unwrap();
        assert_eq!(bare_run.status.code(), Some(2));
        let stderr = String::from_utf8_lossy(&bare_run.stderr);
        assert!(
            stderr.starts_with("error:") && stderr.contains("no diagnostics"),
            "stderr={stderr}"
        );
    }

    #[test]
    fn cli_evaluate_gate_writes_report_and_table_and_rejects_mismatched_runs() {
        let dir = tempdir().unwrap();
        let m_sha = "a".repeat(64);
        let r_sha = "b".repeat(64);
        let prov = ObsProvenance {
            model_sha: &m_sha,
            runtime_sha: &r_sha,
            prompt_version: PROMPT_VERSION,
        };
        let p_rows = [
            make_choice_observation("s1", "c1", &[4.0, 0.0, 0.0], "a", "a", prov),
            make_choice_observation("s1", "c2", &[0.4, 0.3, 0.0], "b", "a", prov),
            make_choice_observation("s2", "c3", &[4.0, 0.0, 0.0], "a", "a", prov),
            make_choice_observation("s2", "c4", &[0.5, 0.4, 0.0], "b", "a", prov),
        ];
        let s_rows = [
            make_choice_observation("s1", "c1", &[4.0, 0.0, 0.0], "a", "a", prov),
            make_choice_observation("s1", "c2", &[0.0, 3.0, 0.0], "b", "b", prov),
            make_choice_observation("s2", "c3", &[4.0, 0.0, 0.0], "a", "a", prov),
            make_choice_observation("s2", "c4", &[0.0, 3.0, 0.0], "b", "b", prov),
        ];

        let primary_path = dir.path().join("primary.jsonl");
        let secondary_path = dir.path().join("secondary.jsonl");
        fs::write(
            &primary_path,
            p_rows
                .iter()
                .map(Value::to_string)
                .collect::<Vec<_>>()
                .join("\n")
                + "\n",
        )
        .unwrap();
        fs::write(
            &secondary_path,
            s_rows
                .iter()
                .map(Value::to_string)
                .collect::<Vec<_>>()
                .join("\n")
                + "\n",
        )
        .unwrap();

        let report_out = dir.path().join("reports/eval.json");
        let cal_out = dir.path().join("reports/table.json");
        let run = Command::new(sidepull_bin())
            .args(["evaluate-gate", "--primary"])
            .arg(&primary_path)
            .arg("--secondary")
            .arg(&secondary_path)
            .arg("--out")
            .arg(&report_out)
            .arg("--calibration-out")
            .arg(&cal_out)
            .output()
            .unwrap();
        assert!(
            run.status.success(),
            "stderr={}",
            String::from_utf8_lossy(&run.stderr)
        );

        let summary: Value = serde_json::from_slice(&run.stdout).unwrap();
        assert_eq!(summary["questions"], 4);
        assert_eq!(summary["baseline"]["primary_correct"], 2);
        assert_eq!(summary["baseline"]["secondary_correct"], 4);
        assert_eq!(
            summary["matched_budget_at_raw_lt_0_8"]["budget_questions"],
            2
        );
        assert_eq!(
            summary["matched_budget_at_raw_lt_0_8"]["by_signal"]["calibrated_probability_margin"]["rescues"],
            2
        );

        let full_report: Value =
            serde_json::from_str(&fs::read_to_string(&report_out).unwrap()).unwrap();
        assert_eq!(full_report["questions"], 4);
        assert!(full_report["escalation_curves"].is_object());
        assert!(full_report["full_temperature_table"].is_object());

        let loaded_table = load_calibration_table(&cal_out).unwrap();
        loaded_table
            .validate_provenance(&m_sha, &r_sha, PROMPT_VERSION)
            .unwrap();

        // Mismatched case sets exit with code 2 and `error: ...`
        let mismatch_path = dir.path().join("short.jsonl");
        fs::write(&mismatch_path, format!("{}\n", s_rows[0])).unwrap();
        let err_run = Command::new(sidepull_bin())
            .args(["evaluate-gate", "--primary"])
            .arg(&primary_path)
            .arg("--secondary")
            .arg(&mismatch_path)
            .output()
            .unwrap();
        assert_eq!(err_run.status.code(), Some(2));
        let stderr = String::from_utf8_lossy(&err_run.stderr);
        assert!(
            stderr.starts_with("error:") && stderr.contains("do not cover the same cases"),
            "stderr={stderr}"
        );

        // Distinct primary/secondary models + invalid input leaves neither --out nor --calibration-out written.
        let p_prov = ObsProvenance {
            model_sha: &"1".repeat(64),
            runtime_sha: &"2".repeat(64),
            prompt_version: PROMPT_VERSION,
        };
        let s_prov = ObsProvenance {
            model_sha: &"3".repeat(64),
            runtime_sha: &"4".repeat(64),
            prompt_version: PROMPT_VERSION,
        };
        let mut p_multi = vec![
            make_multi_question_observation(
                "s1",
                "c1",
                &[3.0, 0.0, -1.0],
                &[2.0, 0.0],
                &[-1.0, 0.0, 3.0],
                p_prov,
            ),
            make_multi_question_observation(
                "s2",
                "c2",
                &[0.1, 0.4, 0.0],
                &[0.0, 1.5],
                &[0.0, 1.0, 0.5],
                p_prov,
            ),
        ];
        let s_multi = vec![
            make_multi_question_observation(
                "s1",
                "c1",
                &[4.0, 0.0, -1.0],
                &[3.0, 0.0],
                &[-1.0, 0.0, 4.0],
                s_prov,
            ),
            make_multi_question_observation(
                "s2",
                "c2",
                &[3.5, 0.0, -1.0],
                &[2.5, 0.0],
                &[-1.0, 0.0, 3.5],
                s_prov,
            ),
        ];
        // Reversed criterion order on primary must fail before writing any output artifact.
        reverse_object_keys(&mut p_multi[0]["request"]["questions"]["q_choice"]["criteria"]);
        let bad_p = dir.path().join("bad-order-p.jsonl");
        let good_s = dir.path().join("good-s.jsonl");
        write_jsonl(&bad_p, &p_multi);
        write_jsonl(&good_s, &s_multi);

        let no_report = dir.path().join("no-write/report.json");
        let no_cal = dir.path().join("no-write/table.json");
        let bad_run = Command::new(sidepull_bin())
            .args(["evaluate-gate", "--primary"])
            .arg(&bad_p)
            .arg("--secondary")
            .arg(&good_s)
            .arg("--out")
            .arg(&no_report)
            .arg("--calibration-out")
            .arg(&no_cal)
            .output()
            .unwrap();
        assert_eq!(bad_run.status.code(), Some(2));
        assert!(!no_report.exists());
        assert!(!no_cal.exists());
    }

    #[cfg(unix)]
    #[test]
    fn cli_run_exact_softmax_threshold_boundaries_match_python() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        let worker = root.join("worker");
        support::install_fixture_worker(&worker);

        let model = root.join("model");
        fs::write(&model, GEMMA).unwrap();
        let model_sha = sha256_bytes(GEMMA.as_bytes());

        let runtime = root.join("runtime");
        fs::create_dir(&runtime).unwrap();
        fs::write(runtime.join("lib"), b"fixture").unwrap();
        let inventory = json!({"lib": sha256_bytes(b"fixture")});
        let runtime_sha = sha256_bytes(inventory.to_string().as_bytes());
        let manifest_path = root.join("build.json");
        fs::write(
            &manifest_path,
            json!({
                "schema_version": 2,
                "executable": "worker",
                "executable_sha256": support::fixture_worker_sha256(),
                "runtime_dir": "runtime",
                "runtime_sha256": inventory,
                "runtime_bundle_sha256": runtime_sha,
                "execution_mode": "full",
                "generated_tokens": 0,
                "callbacks_enabled": false,
                "llama_revision": "fixture"
            })
            .to_string(),
        )
        .unwrap();

        let table_path = root.join("table.json");
        fs::write(
            &table_path,
            json!({
                "model_sha256": model_sha,
                "runtime_sha256": runtime_sha,
                "prompt_version": PROMPT_VERSION,
                "type_fallbacks": {"choice": 1.25}
            })
            .to_string(),
        )
        .unwrap();

        // Synthetic states whose SHA-256 fixture logits are exact:
        // "boundary-60" -> [2.0, 1.0, 3.0], coverage 0.75
        // "boundary-10" -> [3.0, 0.0, 2.0], coverage 0.75
        let cases = [
            (
                "a-high",
                "boundary-60",
                [2.0, 1.0, 3.0],
                json!({"high_margin_threshold": 0.333_492_331_512_764_4_f64, "low_margin_threshold": 0.0}),
                "accept_primary",
                "high_calibrated_margin",
            ),
            (
                "a-low",
                "boundary-60",
                [2.0, 1.0, 3.0],
                json!({"high_margin_threshold": 1.0, "low_margin_threshold": 0.333_492_331_512_764_4_f64}),
                "run_permutation_probe",
                "borderline_margin",
            ),
            (
                "b-high",
                "boundary-10",
                [3.0, 0.0, 2.0],
                json!({"high_margin_threshold": 0.357_567_701_125_678_8_f64, "low_margin_threshold": 0.0}),
                "run_permutation_probe",
                "borderline_margin",
            ),
            (
                "b-low",
                "boundary-10",
                [3.0, 0.0, 2.0],
                json!({"high_margin_threshold": 1.0, "low_margin_threshold": 0.357_567_701_125_678_8_f64}),
                "escalate",
                "low_calibrated_margin",
            ),
        ];

        for (label, state, expected_logits, gate_cfg, expected_action, expected_reason) in cases {
            let input_path = root.join(format!("{label}-in.jsonl"));
            let gate_path = root.join(format!("{label}-gate.json"));
            let output_path = root.join(format!("{label}-out.jsonl"));
            fs::write(
                &input_path,
                format!(
                    "{}\n",
                    json!({
                        "state": state,
                        "questions": {
                            "q": {
                                "type": "choice",
                                "instructions": "pick",
                                "criteria": {"a": "first", "b": "second", "c": "third"}
                            }
                        }
                    })
                ),
            )
            .unwrap();
            fs::write(&gate_path, gate_cfg.to_string()).unwrap();

            let out = Command::new(sidepull_bin())
                .args(["run", "--diagnostics", "--input"])
                .arg(&input_path)
                .arg("--output")
                .arg(&output_path)
                .arg("--model-path")
                .arg(&model)
                .arg("--manifest")
                .arg(&manifest_path)
                .arg("--worker")
                .arg(&worker)
                .arg("--model-sha256")
                .arg(&model_sha)
                .arg("--calibration-table")
                .arg(&table_path)
                .arg("--gate-config")
                .arg(&gate_path)
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{label} stderr={}",
                String::from_utf8_lossy(&out.stderr)
            );
            let row: Value =
                serde_json::from_str(fs::read_to_string(&output_path).unwrap().trim()).unwrap();
            let diag = &row["diagnostics"]["q"];
            assert_eq!(diag["raw_label_logits"], json!(expected_logits), "{label}");
            assert_eq!(diag["gate"]["action"], expected_action, "{label}");
            assert_eq!(diag["gate"]["reason"], expected_reason, "{label}");
        }
    }
}

#[test]
fn noul_criteria_rejects_json_arrays_and_accepts_objects() {
    use sidepull::gate::{GateQuestion, NoulCriteria};

    assert!(serde_json::from_str::<NoulCriteria>("[]").is_err());
    assert!(serde_json::from_str::<NoulCriteria>(r#"["yes","no"]"#).is_err());
    assert!(serde_json::from_str::<NoulCriteria>("{}").is_ok());
    assert!(
        serde_json::from_str::<GateQuestion>(
            r#"{"type":"noul","instructions":"ok?","criteria":[]}"#
        )
        .is_err()
    );
    assert!(
        serde_json::from_str::<GateQuestion>(
            r#"{"type":"noul","instructions":"ok?","criteria":["yes","no"]}"#
        )
        .is_err()
    );
    assert!(
        serde_json::from_str::<GateQuestion>(
            r#"{"type":"noul","instructions":"ok?","criteria":{"true":"yes","false":"no"}}"#
        )
        .is_ok()
    );
    assert!(
        serde_json::from_str::<GateQuestion>(
            r#"{"type":"noul","instructions":"ok?","criteria":null}"#
        )
        .is_ok()
    );
}
