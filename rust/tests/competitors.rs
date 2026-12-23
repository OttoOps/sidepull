//! Offline integration tests for Phase 5d competitor adapters:
//! - Kev (`/v1/systemone` mapping, scoring, calibration, offline replay, `--dry-run`,
//!   and mock Axum HTTP driver under `#[cfg(feature = "server")]`)
//! - Laya recorded-response import, mapping, scoring, budget aggregation, and
//!   calibration (explicitly verifying native confidences and reported
//!   distributions remain distinct from local reader fields and derived
//!   log-probabilities are flagged as derived)
//! - SO1 recorded-response import, mapping, scoring, and calibration in both
//!   `separate` and `packed` layouts including narrower-than-case label sets
//! - CLI `--help` and offline execution smoke tests (`#[cfg(feature = "cli")]`)
//!
//! CPU-only, deterministic, zero GPU, zero external network, zero vendor runtimes.

use serde_json::{Value, json};
use sidepull::{
    competitors::{
        CompetitorKevOptions, CompetitorLayaImportOptions, CompetitorSo1ImportOptions,
        DERIVED_LOGIT_SEMANTICS, KEV_CHOICE_CONFIDENCE_FORMULA, KEV_PROBABILITY_SEMANTICS,
        KEV_SCORE_CONFIDENCE_FORMULA, LAYA_CONFIDENCE_FORMULA, LAYA_PROBABILITY_SEMANTICS,
        LogitProvenance, SO1_LOGIT_SEMANTICS, SO1_PROBABILITY_SEMANTICS, So1Call, So1Decision,
        So1Mode, So1ReadoutSummary, brier_block, calibration_block,
        competitor_expected_calibration_error, coverage_table, derived_log_probabilities,
        kev_confidence_block, kev_payload, laya_budget_totals, laya_question, logit_provenance,
        map_kev_answers, map_laya_answers, map_so1_answers, per_question_coverage,
        plan_competitor_kev, reference_calibration, renormalise, run_competitor_kev_offline,
        run_competitor_laya_import, run_competitor_so1_import, so1_question,
    },
    research::{load_suites, score_answer, score_ranking},
};
use std::{fs, path::Path};
use tempfile::tempdir;

fn approx(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "expected {expected} (+/- {tol}), got {actual} (diff = {})",
        (actual - expected).abs()
    );
}

fn reorder_json_object(obj: &serde_json::Map<String, Value>, order: &[&str]) -> Value {
    assert_eq!(obj.len(), order.len());
    let mut reordered = serde_json::Map::with_capacity(obj.len());
    for &key in order {
        reordered.insert(key.to_owned(), obj[key].clone());
    }
    Value::Object(reordered)
}

fn write_synthetic_suite(dir: &Path) -> std::path::PathBuf {
    let suite_path = dir.join("synthetic-suite.json");
    let suite = json!({
        "suite": "synthetic-competitor-suite",
        "family": "synthetic",
        "source": ["unit-test"],
        "description": "Deterministic synthetic suite covering choice, score, noul, and rankings.",
        "cases": [
            {
                "name": "case-alpha",
                "difficulty": "easy",
                "rationale": "Checks mixed option cardinalities, score legend, and noul ranking.",
                "request": {
                    "state": "Invoice #101: subtotal 100, tax 10, total due 110 USD. Signed on 1 May.",
                    "questions": {
                        "amount": {
                            "type": "choice",
                            "instructions": [
                                "Pick the total due.",
                                "Use a verbatim span."
                            ],
                            "criteria": {
                                "100": "Subtotal",
                                "10": "Tax",
                                "110": "Total due",
                                "none": null
                            }
                        },
                        "has_tax": {
                            "type": "noul",
                            "instructions": "Tax is explicitly itemized.",
                            "criteria": {
                                "true": "Tax appears separately",
                                "false": "No tax line"
                            }
                        },
                        "is_overdue": {
                            "type": "noul",
                            "instructions": "The invoice is marked overdue."
                        },
                        "clarity": {
                            "type": "score",
                            "instructions": "Rate invoice clarity.",
                            "criteria": [
                                "Unclear",
                                "Partially clear",
                                "Completely clear"
                            ]
                        }
                    }
                },
                "targets": {
                    "amount": {"type": "choice", "expected": "110"},
                    "has_tax": {"type": "noul", "expected": true},
                    "is_overdue": {"type": "noul", "expected": false},
                    "clarity": {"type": "score", "expected_level": 2, "tolerance": 1}
                },
                "rankings": [
                    {
                        "name": "tax_more_likely_than_overdue",
                        "question_ids": ["has_tax", "is_overdue"],
                        "expected_order": ["has_tax"]
                    }
                ]
            },
            {
                "name": "case-beta",
                "difficulty": "hard",
                "rationale": "Checks tie resolution and narrower option subsets.",
                "request": {
                    "state": "Order #202 shipped with tracking TRK-9.",
                    "questions": {
                        "carrier_known": {
                            "type": "noul",
                            "instructions": "A carrier name is mentioned."
                        },
                        "status": {
                            "type": "choice",
                            "instructions": "Select the current order status.",
                            "criteria": {
                                "pending": "Not yet shipped",
                                "shipped": "In transit",
                                "cancelled": "Order cancelled",
                                "returned": "Returned to sender",
                                "unknown": "Not stated"
                            }
                        }
                    }
                },
                "targets": {
                    "carrier_known": {"type": "noul", "expected": false},
                    "status": {"type": "choice", "expected": "shipped"}
                }
            }
        ]
    });
    fs::write(&suite_path, serde_json::to_string_pretty(&suite).unwrap()).unwrap();
    suite_path
}

fn kev_body_alpha() -> Value {
    // Deliberately sums to 0.99 on `amount` to test Kev two-decimal renormalization
    // and keeps Kev's native confidence distinct from max_probability.
    json!({
        "model": "kev-latest",
        "latency_ms": 14.5,
        "usage": {"input_tokens": 120, "output_tokens": 0},
        "answers": {
            "amount": {
                "type": "choice",
                "choice": "110",
                "probabilities": {"100": 0.01, "10": 0.0, "110": 0.97, "none": 0.01},
                "confidence": 0.96
            },
            "has_tax": {
                "type": "noul",
                "noul": 0.95,
                "confidence": 0.90
            },
            "is_overdue": {
                "type": "noul",
                "noul": 0.04
            },
            "clarity": {
                "type": "score",
                "score": 1.85,
                "probabilities": {"0": 0.02, "1": 0.11, "2": 0.87},
                "confidence": 0.91
            }
        }
    })
}

fn kev_body_beta() -> Value {
    json!({
        "model": "kev-latest",
        "latency_ms": 11.0,
        "usage": {"input_tokens": 80, "output_tokens": 0},
        "answers": {
            "carrier_known": {"type": "noul", "noul": 0.72},
            "status": {
                "type": "choice",
                "choice": "pending",
                "probabilities": {
                    "pending": 0.45,
                    "shipped": 0.40,
                    "cancelled": 0.05,
                    "returned": 0.05,
                    "unknown": 0.05
                },
                "confidence": 0.31
            }
        }
    })
}

fn laya_body_alpha() -> Value {
    // Four-decimal rounded probabilities summing to 0.9999 (kept unrenormalized!)
    // and normalized-entropy native confidences strictly distinct from max-prob.
    json!({
        "model": "typed-decisions",
        "usage": {"input_tokens": 95, "output_tokens": 0},
        "routing": {"checkpoint": "typed-decisions"},
        "answers": {
            "amount": {
                "type": "choice",
                "choice": "110",
                "probabilities": {"100": 0.1000, "10": 0.0500, "110": 0.7499, "none": 0.1000},
                "confidence": 0.3821,
                "action": {"act_probability": 1.0}
            },
            "has_tax": {
                "type": "noul",
                "noul": 0.8123,
                "confidence": 0.4105,
                "action": {"act_probability": 0.95}
            },
            "is_overdue": {
                "type": "noul",
                "noul": 0.2200,
                "confidence": 0.2410,
                "action": {"act_probability": 1.0}
            },
            "clarity": {
                "type": "score",
                "score": 1.6200,
                "probabilities": {"0": 0.0801, "1": 0.2200, "2": 0.7000},
                "confidence": 0.2950,
                "action": {"act_probability": 1.0}
            }
        }
    })
}

fn laya_body_beta() -> Value {
    json!({
        "model": "typed-decisions",
        "usage": {"input_tokens": 60, "output_tokens": 0},
        "answers": {
            "carrier_known": {
                "type": "noul",
                "noul": 0.6800,
                "confidence": 0.1120,
                "action": {"act_probability": 0.88}
            },
            "status": {
                "type": "choice",
                "choice": "pending",
                "probabilities": {
                    "pending": 0.4100,
                    "shipped": 0.3900,
                    "cancelled": 0.0800,
                    "returned": 0.0600,
                    "unknown": 0.0600
                },
                "confidence": 0.1840,
                "action": {"act_probability": 1.0}
            }
        }
    })
}

fn softmax_vec(logits: &[f64]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits.iter().map(|&x| (x - max).exp()).collect();
    let sum: f64 = exps.iter().sum();
    exps.into_iter().map(|x| x / sum).collect()
}

fn make_so1_case_data(mode: So1Mode) -> (Vec<So1Decision>, So1Call, Vec<So1Decision>, So1Call) {
    // Case alpha has widths [4, 2, 2, 3] -> case max width k = 4 (3 narrower-than-case questions!).
    // Question 0 has large offset +900.0 to test overflow resistance.
    let alpha_full = vec![
        vec![900.0, 898.0, 902.5, 899.0],
        vec![2.0, -1.0, 0.5, -0.5],
        vec![-1.5, 2.5, 0.0, 1.0],
        vec![-1.0, 0.5, 2.0, -2.0],
    ];
    let alpha_widths = [4usize, 2, 2, 3];
    let alpha_decisions: Vec<So1Decision> = alpha_full
        .iter()
        .zip(alpha_widths)
        .map(|(row, w)| {
            let sliced = row[..w].to_vec();
            let probs = softmax_vec(&sliced);
            So1Decision {
                raw_scores: sliced,
                probabilities: probs,
            }
        })
        .collect();
    let alpha_readouts: Vec<So1ReadoutSummary> = (0..4)
        .map(|i| So1ReadoutSummary {
            allowed_label_mass: 0.40 + 0.05 * i as f64,
            full_vocabulary_argmax: json!({"token_id": 500 + i, "logit": 903.0}),
        })
        .collect();
    let alpha_positions = vec![40u64, 71, 102, 133];
    let alpha_call = match mode {
        So1Mode::Separate => So1Call {
            label_ids: vec![1000, 1001, 1002, 1003],
            prompt_tokens: vec![41, 72, 103, 134],
            decode_ms: vec![1.25, 1.5, 1.75, 2.0],
            positions: alpha_positions.iter().map(|&p| vec![p]).collect(),
            readouts: alpha_readouts.into_iter().map(|r| vec![r]).collect(),
            scores: alpha_full.into_iter().map(|s| vec![s]).collect(),
            helper_total_ms: Some(6.5),
        },
        So1Mode::Packed => So1Call {
            label_ids: vec![1000, 1001, 1002, 1003],
            prompt_tokens: vec![134],
            decode_ms: vec![2.25],
            positions: vec![alpha_positions],
            readouts: vec![alpha_readouts],
            scores: vec![alpha_full],
            helper_total_ms: Some(2.25),
        },
    };

    // Case beta has widths [2, 5] -> case max width k = 5 (1 narrower-than-case question!).
    // Question 1 has exact uniform tie [0.0; 5] to verify first-option tie breaking.
    let beta_full = vec![
        vec![-2.0, 1.0, 0.0, 0.5, -0.5],
        vec![0.0, 0.0, 0.0, 0.0, 0.0],
    ];
    let beta_widths = [2usize, 5];
    let beta_decisions: Vec<So1Decision> = beta_full
        .iter()
        .zip(beta_widths)
        .map(|(row, w)| {
            let sliced = row[..w].to_vec();
            let probs = softmax_vec(&sliced);
            So1Decision {
                raw_scores: sliced,
                probabilities: probs,
            }
        })
        .collect();
    let beta_readouts = vec![
        So1ReadoutSummary {
            allowed_label_mass: 0.50,
            full_vocabulary_argmax: json!({"token_id": 600, "logit": 2.0}),
        },
        So1ReadoutSummary {
            allowed_label_mass: 0.60,
            full_vocabulary_argmax: json!({"token_id": 601, "logit": 0.5}),
        },
    ];
    let beta_positions = vec![25u64, 58];
    let beta_call = match mode {
        So1Mode::Separate => So1Call {
            label_ids: vec![2000, 2001, 2002, 2003, 2004],
            prompt_tokens: vec![26, 59],
            decode_ms: vec![1.0, 1.5],
            positions: beta_positions.iter().map(|&p| vec![p]).collect(),
            readouts: beta_readouts.into_iter().map(|r| vec![r]).collect(),
            scores: beta_full.into_iter().map(|s| vec![s]).collect(),
            helper_total_ms: Some(2.5),
        },
        So1Mode::Packed => So1Call {
            label_ids: vec![2000, 2001, 2002, 2003, 2004],
            prompt_tokens: vec![59],
            decode_ms: vec![1.25],
            positions: vec![beta_positions],
            readouts: vec![beta_readouts],
            scores: vec![beta_full],
            helper_total_ms: Some(1.25),
        },
    };

    (alpha_decisions, alpha_call, beta_decisions, beta_call)
}

// ---------------------------------------------------------------------------
// 1. Shared numeric, ECE, coverage, and reference calibration checks
// ---------------------------------------------------------------------------

#[test]
fn shared_renormalise_log_probs_ece_and_coverage_semantics() {
    let norm = renormalise(&[0.98, 0.01]).unwrap();
    approx(norm[0], 0.98 / 0.99, 1e-15);
    approx(norm[1], 0.01 / 0.99, 1e-15);
    assert!(renormalise(&[]).is_err());
    assert!(renormalise(&[0.0, 0.0]).is_err());
    assert!(renormalise(&[-0.1, 1.1]).is_err());
    assert!(renormalise(&[f64::NAN, 1.0]).is_err());

    let logs = derived_log_probabilities(&[0.0, 0.99, 0.01]);
    approx(logs[0], (1e-12_f64).ln(), 1e-15);
    approx(logs[1], 0.99_f64.ln(), 1e-15);
    approx(logs[2], 0.01_f64.ln(), 1e-15);

    // (low, high] bin boundary check: 0.0 and 1/15 both fall into bin 0!
    let boundary = 1.0 / 15.0;
    let confs = [0.0, boundary, 1.0];
    let correct = [false, true, true];
    let ece = competitor_expected_calibration_error(&confs, &correct, 15).unwrap();
    // Bin 0 has [0.0, 1/15]: mean conf = 1/30, mean acc = 0.5 -> share 2/3 * |1/30 - 0.5|
    // Bin 14 has [1.0]: mean conf = 1.0, mean acc = 1.0 -> 0
    approx(ece, (2.0 / 3.0) * (0.5 - boundary / 2.0), 1e-15);
    assert!(competitor_expected_calibration_error(&[], &[], 15).is_none());

    // Coverage table: stable tie-breaking and round-half-to-even (5 * 0.5 = 2.5 -> 2)
    let cov = coverage_table(
        &[0.8, 0.8, 0.8, 0.4, 0.2],
        &[true, false, true, false, false],
    );
    assert_eq!(cov.len(), 7);
    let at_50 = cov.iter().find(|r| r["coverage"] == 0.5).unwrap();
    assert_eq!(at_50["n"], 2);
    // Stable sort picks original indices 0 (true) and 1 (false) -> accuracy 0.5
    approx(at_50["accuracy"].as_f64().unwrap(), 0.5, 1e-15);
    approx(at_50["confidence_threshold"].as_f64().unwrap(), 0.8, 1e-15);

    // Empty calibration block
    let empty_cal = calibration_block(&[], &[]);
    assert_eq!(empty_cal["n"], 0);
    assert!(empty_cal["accuracy"].is_null());
    assert!(empty_cal["ece_15_bin"].is_null());
    assert!(empty_cal["auroc_for_correctness"].is_null());
    assert_eq!(empty_cal["accuracy_at_coverage"], json!([]));

    // Reference calibration missing file returns None
    let tmp = tempdir().unwrap();
    assert!(
        reference_calibration(Some(&tmp.path().join("does-not-exist.jsonl")))
            .unwrap()
            .is_none()
    );
}

// ---------------------------------------------------------------------------
// 2. Kev adapter: mapping, scoring, calibration, offline replay, and mock HTTP
// ---------------------------------------------------------------------------

#[test]
fn kev_mapping_renormalizes_keeps_native_confidence_separate_and_flags_derived_logits() {
    let tmp = tempdir().unwrap();
    let suite_path = write_synthetic_suite(tmp.path());
    let suites = load_suites(&[suite_path]).unwrap();
    let case = &suites[0].cases[0];

    let payload = kev_payload(case, "kev-latest");
    assert_eq!(payload["model"], "kev-latest");
    assert_eq!(payload["state"], case.request["state"]);

    let (answers, diags) = map_kev_answers(case, &kev_body_alpha()).unwrap();

    // Choice: renormalized probabilities, recomputed max-prob confidence != kev_confidence
    let amount = &answers["amount"];
    assert_eq!(amount["type"], "choice");
    assert_eq!(amount["choice"], "110");
    approx(
        amount["probabilities"]["110"].as_f64().unwrap(),
        0.97 / 0.99,
        1e-15,
    );
    approx(amount["confidence"].as_f64().unwrap(), 0.97 / 0.99, 1e-15);
    let amount_diag = &diags["amount"];
    approx(
        amount_diag["reported_probabilities"]["110"]
            .as_f64()
            .unwrap(),
        0.97,
        1e-15,
    );
    approx(amount_diag["kev_confidence"].as_f64().unwrap(), 0.96, 1e-15);
    assert_ne!(
        amount["confidence"].as_f64().unwrap(),
        amount_diag["kev_confidence"].as_f64().unwrap()
    );
    assert_eq!(
        amount_diag["kev_confidence_formula"],
        KEV_CHOICE_CONFIDENCE_FORMULA
    );
    assert_eq!(
        amount_diag["probability_semantics"],
        KEV_PROBABILITY_SEMANTICS
    );
    assert_eq!(amount_diag["logit_semantics"], DERIVED_LOGIT_SEMANTICS);
    assert_eq!(
        logit_provenance(amount_diag),
        LogitProvenance::DerivedFromReportedProbabilities
    );
    assert_eq!(amount_diag["generated_tokens"], 0);

    // Noul: NoulAnswer has NO confidence field (AGENTS.md invariant), kev_confidence is null
    let has_tax = &answers["has_tax"];
    assert_eq!(has_tax["type"], "noul");
    assert!(has_tax.get("confidence").is_none());
    approx(has_tax["noul"].as_f64().unwrap(), 0.95, 1e-15);
    assert!(diags["has_tax"]["kev_confidence"].is_null());
    assert!(diags["has_tax"]["kev_confidence_formula"].is_null());
    approx(
        diags["has_tax"]["reported_probabilities"]["false"]
            .as_f64()
            .unwrap(),
        0.05,
        1e-15,
    );

    // Score: legend populated, modal_distance_v1 native confidence kept separate
    let clarity = &answers["clarity"];
    assert_eq!(clarity["type"], "score");
    approx(clarity["score"].as_f64().unwrap(), 1.85, 1e-15);
    assert_eq!(clarity["legend"]["2"], "Completely clear");
    approx(clarity["confidence"].as_f64().unwrap(), 0.87, 1e-15);
    approx(
        diags["clarity"]["kev_confidence"].as_f64().unwrap(),
        0.91,
        1e-15,
    );
    assert_eq!(
        diags["clarity"]["kev_confidence_formula"],
        KEV_SCORE_CONFIDENCE_FORMULA
    );

    // Scoring + ranking + confidence_block + brier_block
    let mut outcomes = Vec::new();
    let mut native = Vec::new();
    for target in &case.targets {
        outcomes.push(score_answer(&suites[0].slug, case, target, &answers[&target.qid]).unwrap());
        native.push(diags[&target.qid]["kev_confidence"].as_f64());
    }
    let rank = score_ranking(&suites[0].slug, case, &case.rankings[0], &answers).unwrap();
    assert!(rank.top1_hit);
    assert_eq!(rank.concordant_pairs, 1);

    // Add beta (contains incorrect predictions so AUROC is well-defined)
    let case_beta = &suites[0].cases[1];
    let (ans_b, diag_b) = map_kev_answers(case_beta, &kev_body_beta()).unwrap();
    for target in &case_beta.targets {
        outcomes
            .push(score_answer(&suites[0].slug, case_beta, target, &ans_b[&target.qid]).unwrap());
        native.push(diag_b[&target.qid]["kev_confidence"].as_f64());
    }
    let conf = kev_confidence_block(&outcomes, &native);
    assert_eq!(conf["n"], 6);
    assert_eq!(conf["n_with_native_confidence"], 3); // 2 choice + 1 score, excluding 3 noul
    assert!(conf["auroc_max_probability"].as_f64().is_some());
    assert!(conf["auroc_kev_native_confidence"].as_f64().is_some());

    let brier = brier_block(&outcomes);
    assert!(brier["noul_brier"].as_f64().is_some());
    assert!(brier["choice_multiclass_brier"].as_f64().is_some());
    assert!(brier["score_multiclass_brier"].as_f64().is_some());

    // Error validations
    assert!(map_kev_answers(case, &json!({})).is_err());
    let mut bad = kev_body_alpha();
    bad["answers"]["has_tax"]["noul"] = json!(1.2);
    assert!(map_kev_answers(case, &bad).is_err());
    let mut bad_choice = kev_body_alpha();
    bad_choice["answers"]["amount"]["choice"] = json!("not-an-option");
    assert!(map_kev_answers(case, &bad_choice).is_err());
}

#[test]
fn kev_offline_dry_run_and_recorded_replay_and_reimport() {
    let tmp = tempdir().unwrap();
    let suite_path = write_synthetic_suite(tmp.path());

    // Dry-run does not create --out and returns validated plan
    let dry_plan = plan_competitor_kev(&CompetitorKevOptions {
        suites: vec![suite_path.clone()],
        out: None,
        dry_run: true,
        ..CompetitorKevOptions::default()
    })
    .unwrap();
    assert_eq!(dry_plan["competitor"], "kev");
    assert_eq!(dry_plan["cases"], 2);
    assert_eq!(dry_plan["questions"], 6);
    assert_eq!(dry_plan["sample_payload"]["model"], "kev-latest");

    // Recorded replay with 1 ok case and 1 error case
    let responses_path = tmp.path().join("kev-recorded.jsonl");
    let lines = [
        json!({
            "suite": "synthetic-competitor-suite",
            "case": "case-alpha",
            "latency_ms": 22.5,
            "body": kev_body_alpha(),
        }),
        json!({
            "suite": "synthetic-competitor-suite",
            "case": "case-beta",
            "latency_ms": 9.0,
            "status": "error",
            "error": "RequestFailed: HTTP 422: refused",
        }),
    ];
    fs::write(
        &responses_path,
        lines
            .iter()
            .map(|v| serde_json::to_string(v).unwrap())
            .collect::<Vec<_>>()
            .join("\n")
            + "\n",
    )
    .unwrap();

    let out_dir = tmp.path().join("kev-out");
    let result = run_competitor_kev_offline(&CompetitorKevOptions {
        suites: vec![suite_path.clone()],
        out: Some(out_dir.clone()),
        responses: Some(responses_path.clone()),
        ..CompetitorKevOptions::default()
    })
    .unwrap();

    assert_eq!(result["summary"]["totals"]["scored_questions"], 4);
    assert_eq!(result["summary"]["totals"]["errored_cases"], 1);
    assert_eq!(result["summary"]["totals"]["generated_tokens"], 0);
    assert_eq!(result["summary"]["totals"]["input_tokens"], 120);
    assert!(out_dir.join("run.json").is_file());
    assert!(out_dir.join("observations.jsonl").is_file());
    assert!(out_dir.join("summary.json").is_file());
    assert!(out_dir.join("kev-extras.json").is_file());

    // Refuses overwriting existing output directory
    assert!(
        run_competitor_kev_offline(&CompetitorKevOptions {
            suites: vec![suite_path.clone()],
            out: Some(out_dir.clone()),
            responses: Some(responses_path),
            ..CompetitorKevOptions::default()
        })
        .is_err()
    );

    // Re-importing the emitted observations.jsonl preserves exact scores
    let reimport_dir = tmp.path().join("kev-reimport");
    let reimported = run_competitor_kev_offline(&CompetitorKevOptions {
        suites: vec![suite_path],
        out: Some(reimport_dir),
        responses: Some(out_dir.join("observations.jsonl")),
        ..CompetitorKevOptions::default()
    })
    .unwrap();
    assert_eq!(
        reimported["summary"]["overall"]["accuracy"],
        result["summary"]["overall"]["accuracy"]
    );
    assert_eq!(reimported["extras"]["brier"], result["extras"]["brier"]);
}

#[cfg(feature = "server")]
#[tokio::test]
async fn kev_http_driver_mock_axum_handles_success_retries_4xx_and_unreachable_models() {
    use axum::{
        Json, Router,
        http::StatusCode,
        response::IntoResponse,
        routing::{get, post},
    };
    use sidepull::{
        competitors::run_competitor_kev_client,
        validate::{HttpClient, InProcessServer},
    };
    use std::{
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
        time::Duration,
    };

    let tmp = tempdir().unwrap();
    let suite_path = write_synthetic_suite(tmp.path());

    // 1. Mock server: /v1/models ok, case-alpha fails 503 once then succeeds, case-beta returns 422 (no retry)
    let alpha_attempts = Arc::new(AtomicUsize::new(0));
    let beta_attempts = Arc::new(AtomicUsize::new(0));
    let a_cnt = Arc::clone(&alpha_attempts);
    let b_cnt = Arc::clone(&beta_attempts);

    let app = Router::new()
        .route(
            "/v1/models",
            get(|| async { Json(json!({"models": [{"id": "kev-latest"}]})) }),
        )
        .route(
            "/v1/systemone",
            post(move |Json(payload): Json<Value>| {
                let a_cnt = Arc::clone(&a_cnt);
                let b_cnt = Arc::clone(&b_cnt);
                async move {
                    let state = payload["state"].as_str().unwrap_or("");
                    if state.contains("Invoice #101") {
                        let attempt = a_cnt.fetch_add(1, Ordering::SeqCst);
                        if attempt == 0 {
                            return (StatusCode::SERVICE_UNAVAILABLE, "transient overload")
                                .into_response();
                        }
                        return (StatusCode::OK, Json(kev_body_alpha())).into_response();
                    }
                    b_cnt.fetch_add(1, Ordering::SeqCst);
                    (StatusCode::UNPROCESSABLE_ENTITY, "invalid case").into_response()
                }
            }),
        );

    let server = InProcessServer::start(app);
    let client = HttpClient::in_process(server, "127.0.0.1:8009");
    let out_dir = tmp.path().join("kev-http-ok");
    let report = run_competitor_kev_client(
        &client,
        &CompetitorKevOptions {
            suites: vec![suite_path.clone()],
            out: Some(out_dir.clone()),
            retries: 3,
            retry_base_delay: Duration::from_millis(1),
            ..CompetitorKevOptions::default()
        },
    )
    .await
    .unwrap();

    // 503 was retried once; 422 was NOT retried!
    assert_eq!(alpha_attempts.load(Ordering::SeqCst), 2);
    assert_eq!(beta_attempts.load(Ordering::SeqCst), 1);
    assert_eq!(report["summary"]["totals"]["scored_questions"], 4);
    assert_eq!(report["summary"]["totals"]["errored_cases"], 1);
    assert_eq!(report["summary"]["totals"]["generated_tokens"], 0);
    let run_manifest: Value =
        serde_json::from_str(&fs::read_to_string(out_dir.join("run.json")).unwrap()).unwrap();
    assert_eq!(run_manifest["state"], "complete");
    assert_eq!(
        run_manifest["served_models"]["models"][0]["id"],
        "kev-latest"
    );

    // 2. Unreachable / failing /v1/models writes run.json with state="failed" and returns Err
    let bad_app = Router::new().route(
        "/v1/models",
        get(|| async { (StatusCode::BAD_GATEWAY, "upstream down") }),
    );
    let bad_server = InProcessServer::start(bad_app);
    let bad_client = HttpClient::in_process(bad_server, "127.0.0.1:8009");
    let fail_dir = tmp.path().join("kev-http-fail");
    let err = run_competitor_kev_client(
        &bad_client,
        &CompetitorKevOptions {
            suites: vec![suite_path],
            out: Some(fail_dir.clone()),
            ..CompetitorKevOptions::default()
        },
    )
    .await
    .unwrap_err();
    assert_eq!(err.exit_code(), 2);
    let failed_manifest: Value =
        serde_json::from_str(&fs::read_to_string(fail_dir.join("run.json")).unwrap()).unwrap();
    assert_eq!(failed_manifest["state"], "failed");
    assert!(failed_manifest["error"].as_str().unwrap().contains("502"));
}

// ---------------------------------------------------------------------------
// 3. Laya adapter: import, mapping, distinct native confidence, budgets
// ---------------------------------------------------------------------------

#[test]
fn laya_mapping_preserves_reported_distributions_native_confidences_and_derived_logit_flags() {
    let tmp = tempdir().unwrap();
    let suite_path = write_synthetic_suite(tmp.path());
    let suites = load_suites(&[suite_path]).unwrap();
    let case = &suites[0].cases[0];

    // laya_question conversion
    let q_map = case.request["questions"].as_object().unwrap();
    let lq_noul_rubric = laya_question(&q_map["has_tax"]).unwrap();
    assert_eq!(lq_noul_rubric["criteria"]["true"], "Tax appears separately");
    let lq_noul_none = laya_question(&q_map["is_overdue"]).unwrap();
    assert!(lq_noul_none["criteria"].is_null());

    let (answers, diags) = map_laya_answers(case, &laya_body_alpha()).unwrap();

    // CRITICAL INVARIANT 1: reported 4dp probabilities are NOT renormalized
    // (0.1000 + 0.0500 + 0.7499 + 0.1000 = 0.9999)
    approx(
        answers["amount"]["probabilities"]["110"].as_f64().unwrap(),
        0.7499,
        1e-15,
    );
    approx(
        diags["amount"]["reported_probabilities"]["110"]
            .as_f64()
            .unwrap(),
        0.7499,
        1e-15,
    );

    // CRITICAL INVARIANT 2: Laya's native normalized-entropy confidence stays strictly
    // distinct from local reader max-probability confidence (and NoulAnswer has no confidence!)
    approx(
        answers["amount"]["confidence"].as_f64().unwrap(),
        0.7499,
        1e-15,
    );
    approx(
        diags["amount"]["laya_confidence"].as_f64().unwrap(),
        0.3821,
        1e-15,
    );
    assert_ne!(
        answers["amount"]["confidence"],
        diags["amount"]["laya_confidence"]
    );
    assert!(answers["has_tax"].get("confidence").is_none());
    approx(
        diags["has_tax"]["laya_confidence"].as_f64().unwrap(),
        0.4105,
        1e-15,
    );
    approx(
        diags["has_tax"]["laya_act_probability"].as_f64().unwrap(),
        0.95,
        1e-15,
    );
    assert_eq!(
        diags["amount"]["laya_confidence_formula"],
        LAYA_CONFIDENCE_FORMULA
    );
    assert_eq!(
        diags["amount"]["probability_semantics"],
        LAYA_PROBABILITY_SEMANTICS
    );

    // CRITICAL INVARIANT 3: derived log-probabilities are flagged as derived, never native logits
    for qid in ["amount", "has_tax", "is_overdue", "clarity"] {
        assert_eq!(diags[qid]["logit_semantics"], DERIVED_LOGIT_SEMANTICS);
        assert_eq!(
            logit_provenance(&diags[qid]),
            LogitProvenance::DerivedFromReportedProbabilities
        );
        assert_eq!(diags[qid]["generated_tokens"], 0);
    }

    // Reject probabilities summing outside [0.99, 1.01]
    let mut bad = laya_body_alpha();
    bad["answers"]["amount"]["probabilities"]["110"] = json!(0.60);
    assert!(map_laya_answers(case, &bad).is_err());
}

#[test]
fn laya_import_end_to_end_budgets_and_separate_calibration_blocks() {
    let tmp = tempdir().unwrap();
    let suite_path = write_synthetic_suite(tmp.path());

    let budget_entry = |opts: u64, dropped: u64, clipped: bool| {
        json!({
            "options": opts,
            "state_tokens": 100,
            "state_tokens_kept": 100 - dropped,
            "state_tokens_dropped": dropped,
            "state_truncated": dropped > 0,
            "state_room": 900,
            "instruction_tokens": 20,
            "instruction_tokens_kept": if clipped { 16 } else { 20 },
            "instruction_clipped": clipped,
            "options_over_48_token_cap": if clipped { 1 } else { 0 },
            "options_clipped_by_head_budget": if clipped { 2 } else { 0 },
            "option_clipped": clipped,
            "markers_lost_to_max_len": 0,
        })
    };

    assert_eq!(laya_budget_totals(&[]).unwrap(), json!({"questions": 0}));

    let responses_path = tmp.path().join("laya-recorded.jsonl");
    let rows = [
        json!({
            "suite": "synthetic-competitor-suite",
            "case": "case-alpha",
            "latency_ms": 18.0,
            "body": laya_body_alpha(),
            "budget": {
                "amount": budget_entry(4, 0, false),
                "has_tax": budget_entry(2, 0, false),
                "is_overdue": budget_entry(2, 0, false),
                "clarity": budget_entry(3, 5, true),
            }
        }),
        json!({
            "suite": "synthetic-competitor-suite",
            "case": "case-beta",
            "latency_ms": 12.0,
            "body": laya_body_beta(),
            "budget": {
                "carrier_known": budget_entry(2, 0, false),
                "status": budget_entry(22, 10, true),
            }
        }),
    ];
    fs::write(
        &responses_path,
        rows.iter()
            .map(|r| serde_json::to_string(r).unwrap())
            .collect::<Vec<_>>()
            .join("\n")
            + "\n",
    )
    .unwrap();

    // Synthetic Sidepull reference observations for calibration_unridden_reference
    let ref_path = tmp.path().join("sidepull-ref.jsonl");
    fs::write(
        &ref_path,
        serde_json::to_string(&json!({
            "outcomes": [
                {"confidence": 0.9, "correct": true},
                {"confidence": 0.4, "correct": false}
            ]
        }))
        .unwrap()
            + "\n",
    )
    .unwrap();

    let out_dir = tmp.path().join("laya-out");
    let report = run_competitor_laya_import(&CompetitorLayaImportOptions {
        suites: vec![suite_path.clone()],
        responses: responses_path,
        out: out_dir.clone(),
        checkpoint: "typed-decisions".to_owned(),
        reference: Some(ref_path),
        provenance: None,
    })
    .unwrap();

    assert_eq!(report["summary"]["totals"]["scored_questions"], 6);
    assert_eq!(report["summary"]["totals"]["generated_tokens"], 0);
    assert_eq!(report["summary"]["totals"]["input_tokens"], 155);

    let extras = &report["extras"];
    // Reader max-probability calibration vs Laya native confidence calibration are distinct!
    let cal_reader = &extras["calibration_max_probability"];
    let cal_native = &extras["calibration_laya_native_confidence"];
    assert_eq!(cal_reader["n"], 6);
    assert_eq!(cal_native["n"], 6);
    assert_ne!(cal_reader["mean_confidence"], cal_native["mean_confidence"]);
    assert_ne!(cal_reader["ece_15_bin"], cal_native["ece_15_bin"]);
    assert_eq!(extras["calibration_unridden_reference"]["n"], 2);
    assert!(
        extras["calibration_unridden_reference"]["note"]
            .as_str()
            .unwrap()
            .contains("Sidepull")
    );
    for field in ["confidence_note", "latency_note"] {
        let note = extras[field].as_str().unwrap();
        assert!(note.contains("Sidepull"));
        assert!(!note.to_ascii_lowercase().contains("unridden"));
    }

    // Budget totals aggregated faithfully
    let bt = &extras["budget_all_questions"];
    assert_eq!(bt["questions"], 6);
    assert_eq!(bt["state_truncated_questions"], 2);
    assert_eq!(bt["state_tokens_dropped_total"], 15);
    assert_eq!(bt["state_tokens_dropped_max"], 10);
    assert_eq!(bt["instruction_clipped_questions"], 2);
    assert_eq!(bt["option_clipped_questions"], 2);
    assert_eq!(bt["options_over_48_token_cap_total"], 2);
    assert_eq!(bt["options_clipped_by_head_budget_total"], 4);
    assert_eq!(bt["questions_over_20_options"], 1);
    assert_eq!(bt["max_options"], 22);

    // Re-importing the emitted observations.jsonl matches exact stats
    let reimport_dir = tmp.path().join("laya-reimport");
    let reimported = run_competitor_laya_import(&CompetitorLayaImportOptions {
        suites: vec![suite_path],
        responses: out_dir.join("observations.jsonl"),
        out: reimport_dir,
        checkpoint: "typed-decisions".to_owned(),
        reference: None,
        provenance: None,
    })
    .unwrap();
    assert_eq!(reimported["extras"]["brier"], extras["brier"]);
    assert_eq!(
        reimported["extras"]["calibration_max_probability"],
        extras["calibration_max_probability"]
    );
    assert_eq!(
        reimported["extras"]["calibration_laya_native_confidence"],
        extras["calibration_laya_native_confidence"]
    );
    assert_eq!(
        reimported["extras"]["budget_all_questions"],
        extras["budget_all_questions"]
    );
}

// ---------------------------------------------------------------------------
// 4. SO1 adapter: separate & packed layouts + narrower-than-case label sets
// ---------------------------------------------------------------------------

#[test]
fn so1_question_coverage_and_mapping_match_across_separate_and_packed_layouts() {
    let tmp = tempdir().unwrap();
    let suite_path = write_synthetic_suite(tmp.path());
    let suites = load_suites(&[suite_path]).unwrap();
    let case_alpha = &suites[0].cases[0];
    let case_beta = &suites[0].cases[1];

    // Verify so1_question renders list instructions and null option descriptions faithfully
    let q_alpha = case_alpha.request["questions"].as_object().unwrap();
    let amount_q = so1_question(&q_alpha["amount"]).unwrap();
    assert_eq!(
        amount_q.question,
        "Choose the single best option for the state.\n[\"Pick the total due.\",\"Use a verbatim span.\"]"
    );
    assert_eq!(
        amount_q.options,
        vec!["100 - Subtotal", "10 - Tax", "110 - Total due", "none"]
    );
    let overdue_q = so1_question(&q_alpha["is_overdue"]).unwrap();
    assert_eq!(overdue_q.options, vec!["true", "false"]);
    let clarity_q = so1_question(&q_alpha["clarity"]).unwrap();
    assert_eq!(
        clarity_q.options,
        vec!["0 - Unclear", "1 - Partially clear", "2 - Completely clear"]
    );

    // Large logit offset + narrower-than-case coverage check
    let full_row = [900.0, 899.0, 901.0, 898.0];
    let cov2 = per_question_coverage(&full_row, 2, 0.5).unwrap();
    let full_probs = softmax_vec(&full_row);
    approx(cov2, 0.5 * (full_probs[0] + full_probs[1]), 1e-14);
    assert!(per_question_coverage(&full_row, 0, 0.5).is_err());
    assert!(per_question_coverage(&full_row, 5, 0.5).is_err());

    let (a_dec_sep, a_call_sep, b_dec_sep, b_call_sep) = make_so1_case_data(So1Mode::Separate);
    let (a_dec_pck, a_call_pck, b_dec_pck, b_call_pck) = make_so1_case_data(So1Mode::Packed);

    let (ans_a_sep, diag_a_sep, tok_a_sep) =
        map_so1_answers(case_alpha, &a_dec_sep, &a_call_sep, So1Mode::Separate).unwrap();
    let (ans_a_pck, diag_a_pck, tok_a_pck) =
        map_so1_answers(case_alpha, &a_dec_pck, &a_call_pck, So1Mode::Packed).unwrap();

    // Identical mapped answers across separate and packed layouts!
    assert_eq!(ans_a_sep, ans_a_pck);
    // Separate sums all 4 sequences (41+72+103+134=350); packed charges single sequence once (134)!
    assert_eq!(tok_a_sep, 350);
    assert_eq!(tok_a_pck, 134);

    // Verify native logits provenance, narrower token_mapping, and sequence/readout indices
    assert_eq!(
        diag_a_sep["has_tax"]["logit_semantics"],
        SO1_LOGIT_SEMANTICS
    );
    assert_eq!(
        logit_provenance(&diag_a_sep["has_tax"]),
        LogitProvenance::NativeModelLogits
    );
    assert_eq!(
        diag_a_sep["has_tax"]["probability_semantics"],
        SO1_PROBABILITY_SEMANTICS
    );
    assert_eq!(
        diag_a_sep["has_tax"]["token_mapping"],
        json!({"A": 1000, "B": 1001})
    );
    assert_eq!(
        diag_a_sep["clarity"]["token_mapping"],
        json!({"A": 1000, "B": 1001, "C": 1002})
    );
    assert_eq!(diag_a_sep["clarity"]["sequence_index"], 3);
    assert_eq!(diag_a_sep["clarity"]["readout_position"], 133);
    assert_eq!(diag_a_pck["clarity"]["sequence_index"], 0);
    assert_eq!(diag_a_pck["clarity"]["readout_position"], 133);
    approx(
        diag_a_sep["clarity"]["coverage"].as_f64().unwrap(),
        diag_a_pck["clarity"]["coverage"].as_f64().unwrap(),
        1e-15,
    );

    // Uniform tie on case-beta `status` resolves to first option ("pending")
    let (ans_b_sep, _, tok_b_sep) =
        map_so1_answers(case_beta, &b_dec_sep, &b_call_sep, So1Mode::Separate).unwrap();
    let (ans_b_pck, _, tok_b_pck) =
        map_so1_answers(case_beta, &b_dec_pck, &b_call_pck, So1Mode::Packed).unwrap();
    assert_eq!(ans_b_sep, ans_b_pck);
    assert_eq!(ans_b_sep["status"]["choice"], "pending");
    assert_eq!(tok_b_sep, 85);
    assert_eq!(tok_b_pck, 59);

    // Mismatched layout mode is rejected cleanly
    assert!(map_so1_answers(case_alpha, &a_dec_sep, &a_call_sep, So1Mode::Packed).is_err());
    assert!(map_so1_answers(case_alpha, &a_dec_pck, &a_call_pck, So1Mode::Separate).is_err());
}

#[test]
fn so1_import_end_to_end_both_layouts_and_mode_mismatch_guard() {
    let tmp = tempdir().unwrap();
    let suite_path = write_synthetic_suite(tmp.path());

    let mut summaries = Vec::new();
    let mut extras_list = Vec::new();

    for mode in [So1Mode::Separate, So1Mode::Packed] {
        let (a_dec, a_call, b_dec, b_call) = make_so1_case_data(mode);
        let resp_path = tmp.path().join(format!("so1-{}.jsonl", mode.as_str()));
        let rows = [
            json!({
                "suite": "synthetic-competitor-suite",
                "case": "case-alpha",
                "mode": mode.as_str(),
                "decisions": a_dec,
                "call": a_call,
            }),
            json!({
                "suite": "synthetic-competitor-suite",
                "case": "case-beta",
                "mode": mode.as_str(),
                "decisions": b_dec,
                "call": b_call,
            }),
        ];
        fs::write(
            &resp_path,
            rows.iter()
                .map(|r| serde_json::to_string(r).unwrap())
                .collect::<Vec<_>>()
                .join("\n")
                + "\n",
        )
        .unwrap();

        let out_dir = tmp.path().join(format!("so1-out-{}", mode.as_str()));
        let report = run_competitor_so1_import(&CompetitorSo1ImportOptions {
            suites: vec![suite_path.clone()],
            responses: resp_path.clone(),
            mode,
            out: out_dir.clone(),
            reference: None,
            provenance: None,
        })
        .unwrap();

        assert_eq!(report["summary"]["totals"]["scored_questions"], 6);
        assert_eq!(report["summary"]["totals"]["generated_tokens"], 0);
        // 3 narrower questions in alpha + 1 in beta = 4 narrower-than-case label sets!
        assert_eq!(report["extras"]["narrower_than_case_label_sets"], 4);
        assert!(out_dir.join("so1-extras.json").is_file());
        summaries.push(report["summary"].clone());
        extras_list.push(report["extras"].clone());

        // Passing the wrong --mode against recorded row's mode is refused
        let wrong_mode = match mode {
            So1Mode::Separate => So1Mode::Packed,
            So1Mode::Packed => So1Mode::Separate,
        };
        assert!(
            run_competitor_so1_import(&CompetitorSo1ImportOptions {
                suites: vec![suite_path.clone()],
                responses: resp_path,
                mode: wrong_mode,
                out: tmp.path().join(format!("wrong-{}", mode.as_str())),
                reference: None,
                provenance: None,
            })
            .is_err()
        );
    }

    // Separate vs packed produce identical calibration and Brier, but different input_tokens!
    assert_eq!(
        extras_list[0]["calibration_max_probability"],
        extras_list[1]["calibration_max_probability"]
    );
    assert_eq!(extras_list[0]["brier"], extras_list[1]["brier"]);
    assert_eq!(extras_list[0]["input_tokens"], 350 + 85);
    assert_eq!(extras_list[1]["input_tokens"], 134 + 59);
}

#[test]
fn kev_and_laya_import_validate_archived_requests_qids_labels_and_probability_bounds() {
    let tmp = tempdir().unwrap();
    let suite_path = write_synthetic_suite(tmp.path());
    let suites = load_suites(std::slice::from_ref(&suite_path)).unwrap();
    let case_alpha = &suites[0].cases[0];
    let case_beta = &suites[0].cases[1];

    // Direct map_* checks: extra qid, extra label, and out-of-range probabilities (> 1.0 or < 0.0)
    // must be rejected BEFORE Kev renormalization.
    let mut kev_extra_qid = kev_body_alpha();
    kev_extra_qid["answers"]["unknown"] = kev_body_alpha()["answers"]["has_tax"].clone();
    assert!(map_kev_answers(case_alpha, &kev_extra_qid).is_err());

    let mut kev_extra_label = kev_body_alpha();
    kev_extra_label["answers"]["amount"]["probabilities"]["unknown"] = json!(0.1);
    assert!(map_kev_answers(case_alpha, &kev_extra_label).is_err());

    let mut kev_large_prob = kev_body_alpha();
    kev_large_prob["answers"]["amount"]["probabilities"]["none"] = json!(2.0);
    assert!(map_kev_answers(case_alpha, &kev_large_prob).is_err());

    let mut kev_neg_prob = kev_body_alpha();
    kev_neg_prob["answers"]["amount"]["probabilities"]["none"] = json!(-0.2);
    assert!(map_kev_answers(case_alpha, &kev_neg_prob).is_err());

    // Kev two-decimal rounding summing to 1.01 with each entry in [0.0, 1.0] remains valid
    let mut kev_rounded_up = kev_body_alpha();
    kev_rounded_up["answers"]["amount"]["probabilities"] =
        json!({"100": 0.51, "10": 0.0, "110": 0.50, "none": 0.0});
    let (rounded_ans, rounded_diag) = map_kev_answers(case_alpha, &kev_rounded_up).unwrap();
    approx(
        rounded_ans["amount"]["probabilities"]["100"]
            .as_f64()
            .unwrap(),
        0.51 / 1.01,
        1e-15,
    );
    approx(
        rounded_diag["amount"]["reported_probabilities"]["100"]
            .as_f64()
            .unwrap(),
        0.51,
        1e-15,
    );

    let mut laya_extra_qid = laya_body_alpha();
    laya_extra_qid["answers"]["unknown"] = laya_body_alpha()["answers"]["has_tax"].clone();
    assert!(map_laya_answers(case_alpha, &laya_extra_qid).is_err());

    let mut laya_extra_label = laya_body_alpha();
    laya_extra_label["answers"]["amount"]["probabilities"]["unknown"] = json!(0.0);
    assert!(map_laya_answers(case_alpha, &laya_extra_label).is_err());

    let mut laya_above_one = laya_body_alpha();
    laya_above_one["answers"]["amount"]["probabilities"] =
        json!({"100": 0.0, "10": 0.0, "110": 1.005, "none": 0.0});
    assert!(map_laya_answers(case_alpha, &laya_above_one).is_err());

    // Helper to build a single-case suite so every bad variant can be checked for zero scored outcomes
    let one_case_suite_path = tmp.path().join("one-case-suite.json");
    let mut full_suite: Value =
        serde_json::from_str(&fs::read_to_string(&suite_path).unwrap()).unwrap();
    full_suite["cases"] = json!([full_suite["cases"][0]]);
    fs::write(
        &one_case_suite_path,
        serde_json::to_string_pretty(&full_suite).unwrap(),
    )
    .unwrap();

    // Valid archived request: different model name + explicit null criteria on noul where suite omitted it
    let mut valid_archived_req = case_alpha.request.clone();
    valid_archived_req["model"] = json!("archived-different-model-v9");
    valid_archived_req["questions"]["is_overdue"]["criteria"] = Value::Null;

    let mut valid_archived_req_beta = case_beta.request.clone();
    valid_archived_req_beta["model"] = json!("archived-different-model-v9");
    valid_archived_req_beta["questions"]["carrier_known"]["criteria"] =
        json!({"true": null, "false": null});

    for (kind, body_a, body_b) in [
        ("kev", kev_body_alpha(), kev_body_beta()),
        ("laya", laya_body_alpha(), laya_body_beta()),
    ] {
        // 1. Valid archived requests (with different model and null optional criteria) succeed
        let valid_path = tmp.path().join(format!("{kind}-valid-archived.jsonl"));
        fs::write(
            &valid_path,
            format!(
                "{}\n{}\n",
                json!({
                    "suite": "synthetic-competitor-suite",
                    "case": "case-alpha",
                    "request": valid_archived_req,
                    "body": body_a,
                }),
                json!({
                    "suite": "synthetic-competitor-suite",
                    "case": "case-beta",
                    "request": valid_archived_req_beta,
                    "body": body_b,
                }),
            ),
        )
        .unwrap();
        let valid_out = tmp.path().join(format!("{kind}-valid-archived-out"));
        let ok_res = if kind == "kev" {
            run_competitor_kev_offline(&CompetitorKevOptions {
                suites: vec![suite_path.clone()],
                out: Some(valid_out),
                responses: Some(valid_path),
                ..CompetitorKevOptions::default()
            })
            .unwrap()
        } else {
            run_competitor_laya_import(&CompetitorLayaImportOptions {
                suites: vec![suite_path.clone()],
                responses: valid_path,
                out: valid_out,
                checkpoint: "typed-decisions".to_owned(),
                reference: None,
                provenance: None,
            })
            .unwrap()
        };
        assert_eq!(ok_res["summary"]["totals"]["scored_questions"], 6);
        assert_eq!(ok_res["summary"]["totals"]["errored_cases"], 0);

        // 1b. Keyed Kev/Laya imports continue to accept reordered request.questions keys
        let mut reordered_archived_req = valid_archived_req.clone();
        reordered_archived_req["questions"] = reorder_json_object(
            valid_archived_req["questions"].as_object().unwrap(),
            &["clarity", "is_overdue", "has_tax", "amount"],
        );
        assert!(
            !reordered_archived_req["questions"]
                .as_object()
                .unwrap()
                .keys()
                .eq(case_alpha.request["questions"].as_object().unwrap().keys())
        );
        let mut reordered_archived_req_beta = valid_archived_req_beta.clone();
        reordered_archived_req_beta["questions"] = reorder_json_object(
            valid_archived_req_beta["questions"].as_object().unwrap(),
            &["status", "carrier_known"],
        );
        let reordered_path = tmp.path().join(format!("{kind}-reordered-archived.jsonl"));
        fs::write(
            &reordered_path,
            format!(
                "{}\n{}\n",
                json!({
                    "suite": "synthetic-competitor-suite",
                    "case": "case-alpha",
                    "request": reordered_archived_req,
                    "body": body_a,
                }),
                json!({
                    "suite": "synthetic-competitor-suite",
                    "case": "case-beta",
                    "request": reordered_archived_req_beta,
                    "body": body_b,
                }),
            ),
        )
        .unwrap();
        let reordered_out = tmp.path().join(format!("{kind}-reordered-archived-out"));
        let reordered_res = if kind == "kev" {
            run_competitor_kev_offline(&CompetitorKevOptions {
                suites: vec![suite_path.clone()],
                out: Some(reordered_out),
                responses: Some(reordered_path),
                ..CompetitorKevOptions::default()
            })
            .unwrap()
        } else {
            run_competitor_laya_import(&CompetitorLayaImportOptions {
                suites: vec![suite_path.clone()],
                responses: reordered_path,
                out: reordered_out,
                checkpoint: "typed-decisions".to_owned(),
                reference: None,
                provenance: None,
            })
            .unwrap()
        };
        assert_eq!(reordered_res["summary"]["totals"]["scored_questions"], 6);
        assert_eq!(reordered_res["summary"]["totals"]["errored_cases"], 0);
        assert_eq!(
            reordered_res["summary"]["overall"]["accuracy"],
            ok_res["summary"]["overall"]["accuracy"]
        );
        assert_eq!(reordered_res["extras"]["brier"], ok_res["extras"]["brier"]);

        // 2. Corrupted archived requests and malformed bodies record error with ZERO scored outcomes
        let base_row = json!({
            "suite": "synthetic-competitor-suite",
            "case": "case-alpha",
            "request": valid_archived_req,
            "body": body_a,
        });
        let mutations: Vec<(&str, Value)> = vec![
            ("wrong-state", {
                let mut r = base_row.clone();
                r["request"]["state"] = json!("completely different invoice state");
                r
            }),
            ("wrong-instruction", {
                let mut r = base_row.clone();
                r["request"]["questions"]["amount"]["instructions"] =
                    json!("choose a different field");
                r
            }),
            ("wrong-qid", {
                let mut r = base_row.clone();
                r["request"]["questions"]
                    .as_object_mut()
                    .unwrap()
                    .remove("clarity");
                r
            }),
            ("extra-archived-qid", {
                let mut r = base_row.clone();
                r["request"]["questions"]["extra"] =
                    r["request"]["questions"]["is_overdue"].clone();
                r
            }),
            ("wrong-criteria", {
                let mut r = base_row.clone();
                r["request"]["questions"]["amount"]["criteria"]["none"] =
                    json!("changed label meaning");
                r
            }),
            ("non-object-request", {
                let mut r = base_row.clone();
                r["request"] = Value::Null;
                r
            }),
            ("large-prob", {
                let mut r = base_row.clone();
                r["body"]["answers"]["amount"]["probabilities"]["none"] = json!(2.0);
                r
            }),
            ("negative-prob", {
                let mut r = base_row.clone();
                r["body"]["answers"]["amount"]["probabilities"]["none"] = json!(-0.2);
                r
            }),
            ("extra-label", {
                let mut r = base_row.clone();
                r["body"]["answers"]["amount"]["probabilities"]["unknown"] = json!(0.5);
                r
            }),
            ("extra-qid", {
                let mut r = base_row.clone();
                r["body"]["answers"]["unknown"] = r["body"]["answers"]["has_tax"].clone();
                r
            }),
        ];

        for (tag, bad_row) in mutations {
            let bad_path = tmp.path().join(format!("{kind}-{tag}.jsonl"));
            fs::write(
                &bad_path,
                format!("{}\n", serde_json::to_string(&bad_row).unwrap()),
            )
            .unwrap();
            let bad_out = tmp.path().join(format!("{kind}-{tag}-out"));
            let res = if kind == "kev" {
                run_competitor_kev_offline(&CompetitorKevOptions {
                    suites: vec![one_case_suite_path.clone()],
                    out: Some(bad_out.clone()),
                    responses: Some(bad_path),
                    ..CompetitorKevOptions::default()
                })
            } else {
                run_competitor_laya_import(&CompetitorLayaImportOptions {
                    suites: vec![one_case_suite_path.clone()],
                    responses: bad_path,
                    out: bad_out.clone(),
                    checkpoint: "typed-decisions".to_owned(),
                    reference: None,
                    provenance: None,
                })
            };
            let report = res.unwrap_or_else(|err| {
                panic!("expected per-case error record for {kind}/{tag}, got Err({err})")
            });
            assert_eq!(
                report["summary"]["totals"]["scored_questions"], 0,
                "{kind}/{tag} scored nonzero outcomes"
            );
            assert_eq!(
                report["summary"]["totals"]["errored_cases"], 1,
                "{kind}/{tag} did not record errored case"
            );
            let obs_line = fs::read_to_string(bad_out.join("observations.jsonl")).unwrap();
            let obs: Value = serde_json::from_str(obs_line.trim()).unwrap();
            assert_eq!(obs["status"], "error", "{kind}/{tag} status must be error");
            assert!(
                obs.get("outcomes").is_none(),
                "{kind}/{tag} must not emit outcomes"
            );
        }
    }
}

#[test]
fn so1_import_validates_recorded_questions_and_readout_positions() {
    let tmp = tempdir().unwrap();
    let suite_path = write_synthetic_suite(tmp.path());
    let suites = load_suites(std::slice::from_ref(&suite_path)).unwrap();
    let case_alpha = &suites[0].cases[0];

    let one_case_suite_path = tmp.path().join("so1-one-case.json");
    let mut full_suite: Value =
        serde_json::from_str(&fs::read_to_string(&suite_path).unwrap()).unwrap();
    full_suite["cases"] = json!([full_suite["cases"][0]]);
    fs::write(
        &one_case_suite_path,
        serde_json::to_string_pretty(&full_suite).unwrap(),
    )
    .unwrap();

    let expected_so1_qs: Vec<Value> = case_alpha.request["questions"]
        .as_object()
        .unwrap()
        .values()
        .map(|q| serde_json::to_value(so1_question(q).unwrap()).unwrap())
        .collect();

    for mode in [So1Mode::Separate, So1Mode::Packed] {
        let (a_dec, a_call, _, _) = make_so1_case_data(mode);

        // Direct map_so1_answers position boundary checks: position == prompt_tokens and > prompt_tokens
        let mut eq_call = a_call.clone();
        eq_call.positions[0][0] = eq_call.prompt_tokens[0];
        assert!(map_so1_answers(case_alpha, &a_dec, &eq_call, mode).is_err());

        let mut far_call = a_call.clone();
        far_call.positions[0][0] = 1_000_000;
        assert!(map_so1_answers(case_alpha, &a_dec, &far_call, mode).is_err());

        if mode == So1Mode::Packed {
            let mut dup_call = a_call.clone();
            dup_call.positions[0][0] = dup_call.positions[0][1];
            assert!(map_so1_answers(case_alpha, &a_dec, &dup_call, mode).is_err());

            let mut desc_call = a_call.clone();
            desc_call.positions[0].swap(0, 1);
            assert!(map_so1_answers(case_alpha, &a_dec, &desc_call, mode).is_err());
        }

        // Valid row with matching ordered row.questions succeeds
        let base_row = json!({
            "suite": "synthetic-competitor-suite",
            "case": "case-alpha",
            "mode": mode.as_str(),
            "questions": expected_so1_qs,
            "decisions": a_dec,
            "call": a_call,
        });
        let valid_path = tmp
            .path()
            .join(format!("so1-{}-valid.jsonl", mode.as_str()));
        fs::write(
            &valid_path,
            format!("{}\n", serde_json::to_string(&base_row).unwrap()),
        )
        .unwrap();
        let valid_out = tmp.path().join(format!("so1-{}-valid-out", mode.as_str()));
        let ok = run_competitor_so1_import(&CompetitorSo1ImportOptions {
            suites: vec![one_case_suite_path.clone()],
            responses: valid_path,
            mode,
            out: valid_out,
            reference: None,
            provenance: None,
        })
        .unwrap();
        assert_eq!(ok["summary"]["totals"]["scored_questions"], 4);
        assert_eq!(ok["summary"]["totals"]["errored_cases"], 0);

        // Valid request-only row (matching request.questions key order, no top-level questions) succeeds
        let mut request_only_valid_row = base_row.clone();
        request_only_valid_row
            .as_object_mut()
            .unwrap()
            .remove("questions");
        request_only_valid_row["request"] = suites[0].cases[0].request.clone();
        let req_only_path = tmp
            .path()
            .join(format!("so1-{}-request-only-valid.jsonl", mode.as_str()));
        fs::write(
            &req_only_path,
            format!(
                "{}\n",
                serde_json::to_string(&request_only_valid_row).unwrap()
            ),
        )
        .unwrap();
        let req_only_out = tmp
            .path()
            .join(format!("so1-{}-request-only-valid-out", mode.as_str()));
        let req_only_ok = run_competitor_so1_import(&CompetitorSo1ImportOptions {
            suites: vec![one_case_suite_path.clone()],
            responses: req_only_path,
            mode,
            out: req_only_out,
            reference: None,
            provenance: None,
        })
        .unwrap();
        assert_eq!(req_only_ok["summary"]["totals"]["scored_questions"], 4);
        assert_eq!(req_only_ok["summary"]["totals"]["errored_cases"], 0);

        let mut swapped_noul_req = suites[0].cases[0].request.clone();
        swapped_noul_req["questions"] = reorder_json_object(
            suites[0].cases[0].request["questions"].as_object().unwrap(),
            &["amount", "is_overdue", "has_tax", "clarity"],
        );
        let mut swapped_dec = a_dec.clone();
        swapped_dec.swap(1, 2);
        let mut swapped_call = a_call.clone();
        match mode {
            So1Mode::Separate => {
                swapped_call.positions.swap(1, 2);
                swapped_call.prompt_tokens.swap(1, 2);
                swapped_call.decode_ms.swap(1, 2);
                swapped_call.readouts.swap(1, 2);
                swapped_call.scores.swap(1, 2);
            }
            So1Mode::Packed => {
                swapped_call.readouts[0].swap(1, 2);
                swapped_call.scores[0].swap(1, 2);
            }
        }

        let mut mutations: Vec<(&str, Value)> = vec![
            ("archived-swapped-noul-order", {
                let mut r = base_row.clone();
                r.as_object_mut().unwrap().remove("questions");
                r["request"] = swapped_noul_req.clone();
                r["decisions"] = serde_json::to_value(&swapped_dec).unwrap();
                r["call"] = serde_json::to_value(&swapped_call).unwrap();
                r
            }),
            ("archived-swapped-noul-order-unswapped-decisions", {
                let mut r = base_row.clone();
                r.as_object_mut().unwrap().remove("questions");
                r["request"] = swapped_noul_req;
                r
            }),
            ("archived-wrong-state", {
                let mut r = base_row.clone();
                let mut req = suites[0].cases[0].request.clone();
                req["state"] = json!("different invoice state");
                r["request"] = req;
                r.as_object_mut().unwrap().remove("questions");
                r
            }),
            ("archived-wrong-questions", {
                let mut r = base_row.clone();
                let mut req = suites[0].cases[0].request.clone();
                req["questions"]["route"]["instructions"] = json!("mutated archived prompt");
                r["request"] = req;
                r.as_object_mut().unwrap().remove("questions");
                r
            }),
            ("stale-question", {
                let mut r = base_row.clone();
                r["questions"][0]["question"] = json!("different prompt");
                r
            }),
            ("changed-option", {
                let mut r = base_row.clone();
                r["questions"][0]["options"][0] = json!("100 - Mutated option");
                r
            }),
            ("reordered-questions", {
                let mut r = base_row.clone();
                r["questions"].as_array_mut().unwrap().reverse();
                r
            }),
            ("impossible-position", {
                let mut r = base_row.clone();
                r["call"]["positions"][0][0] = json!(1_000_000);
                r
            }),
            ("boundary-position", {
                let mut r = base_row.clone();
                let ptok = r["call"]["prompt_tokens"][0].clone();
                r["call"]["positions"][0][0] = ptok;
                r
            }),
        ];
        if mode == So1Mode::Packed {
            mutations.push(("duplicate-position", {
                let mut r = base_row.clone();
                let second = r["call"]["positions"][0][1].clone();
                r["call"]["positions"][0][0] = second;
                r
            }));
            mutations.push(("descending-position", {
                let mut r = base_row.clone();
                let arr = r["call"]["positions"][0].as_array_mut().unwrap();
                arr.swap(0, 1);
                r
            }));
        }

        for (tag, bad_row) in mutations {
            let bad_path = tmp
                .path()
                .join(format!("so1-{}-{tag}.jsonl", mode.as_str()));
            fs::write(
                &bad_path,
                format!("{}\n", serde_json::to_string(&bad_row).unwrap()),
            )
            .unwrap();
            let bad_out = tmp.path().join(format!("so1-{}-{tag}-out", mode.as_str()));
            let report = run_competitor_so1_import(&CompetitorSo1ImportOptions {
                suites: vec![one_case_suite_path.clone()],
                responses: bad_path,
                mode,
                out: bad_out.clone(),
                reference: None,
                provenance: None,
            })
            .unwrap();
            assert_eq!(
                report["summary"]["totals"]["scored_questions"],
                0,
                "so1/{}/{tag} scored nonzero outcomes",
                mode.as_str()
            );
            assert_eq!(
                report["summary"]["totals"]["errored_cases"],
                1,
                "so1/{}/{tag} did not record errored case",
                mode.as_str()
            );
            let obs_line = fs::read_to_string(bad_out.join("observations.jsonl")).unwrap();
            let obs: Value = serde_json::from_str(obs_line.trim()).unwrap();
            assert_eq!(
                obs["status"],
                "error",
                "so1/{}/{tag} status must be error",
                mode.as_str()
            );
            assert!(
                obs.get("outcomes").is_none(),
                "so1/{}/{tag} must not emit outcomes",
                mode.as_str()
            );
            if tag.starts_with("archived-swapped-noul-order") {
                assert!(
                    obs["error"]
                        .as_str()
                        .is_some_and(|msg| msg.contains("key order")),
                    "so1/{}/{tag} expected key order error, got {:?}",
                    mode.as_str(),
                    obs["error"]
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. CLI `--help` and offline execution smoke tests
// ---------------------------------------------------------------------------

#[cfg(feature = "cli")]
#[test]
fn cli_competitor_help_and_offline_smoke() {
    use std::process::Command;

    let bin = env!("CARGO_BIN_EXE_sidepull");

    let bench_help = Command::new(bin)
        .args(["bench", "--help"])
        .output()
        .unwrap();
    assert!(bench_help.status.success());
    let help_text = String::from_utf8_lossy(&bench_help.stdout);
    assert!(help_text.contains("competitor-kev"));
    assert!(help_text.contains("competitor-laya-import"));
    assert!(help_text.contains("competitor-so1-import"));

    for sub in [
        "competitor-kev",
        "competitor-laya-import",
        "competitor-so1-import",
    ] {
        let out = Command::new(bin)
            .args(["bench", sub, "--help"])
            .output()
            .unwrap();
        assert!(out.status.success(), "{sub} --help failed");
    }

    let tmp = tempdir().unwrap();
    let suite_path = write_synthetic_suite(tmp.path());

    // 1. Kev --dry-run
    let dry = Command::new(bin)
        .args([
            "bench",
            "competitor-kev",
            "--suites",
            suite_path.to_str().unwrap(),
            "--dry-run",
        ])
        .output()
        .unwrap();
    assert!(
        dry.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&dry.stderr)
    );
    let plan: Value = serde_json::from_slice(&dry.stdout).unwrap();
    assert_eq!(plan["competitor"], "kev");
    assert_eq!(plan["cases"], 2);

    // 2. Kev offline replay via CLI
    let kev_jsonl = tmp.path().join("cli-kev.jsonl");
    fs::write(
        &kev_jsonl,
        format!(
            "{}\n{}\n",
            json!({"suite": "synthetic-competitor-suite", "case": "case-alpha", "body": kev_body_alpha()}),
            json!({"suite": "synthetic-competitor-suite", "case": "case-beta", "body": kev_body_beta()}),
        ),
    )
    .unwrap();
    let kev_out = tmp.path().join("cli-kev-out");
    let kev_run = Command::new(bin)
        .args([
            "bench",
            "competitor-kev",
            "--suites",
            suite_path.to_str().unwrap(),
            "--responses",
            kev_jsonl.to_str().unwrap(),
            "--out",
            kev_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        kev_run.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&kev_run.stderr)
    );
    assert!(kev_out.join("kev-extras.json").is_file());

    // 3. Laya import via CLI
    let laya_jsonl = tmp.path().join("cli-laya.jsonl");
    fs::write(
        &laya_jsonl,
        format!(
            "{}\n{}\n",
            json!({"suite": "synthetic-competitor-suite", "case": "case-alpha", "body": laya_body_alpha()}),
            json!({"suite": "synthetic-competitor-suite", "case": "case-beta", "body": laya_body_beta()}),
        ),
    )
    .unwrap();
    let laya_out = tmp.path().join("cli-laya-out");
    let laya_run = Command::new(bin)
        .args([
            "bench",
            "competitor-laya-import",
            "--suites",
            suite_path.to_str().unwrap(),
            "--responses",
            laya_jsonl.to_str().unwrap(),
            "--out",
            laya_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        laya_run.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&laya_run.stderr)
    );
    assert!(laya_out.join("laya-extras.json").is_file());

    // 4. SO1 import via CLI (packed)
    let (a_dec, a_call, b_dec, b_call) = make_so1_case_data(So1Mode::Packed);
    let so1_jsonl = tmp.path().join("cli-so1.jsonl");
    fs::write(
        &so1_jsonl,
        format!(
            "{}\n{}\n",
            json!({"suite": "synthetic-competitor-suite", "case": "case-alpha", "mode": "packed", "decisions": a_dec, "call": a_call}),
            json!({"suite": "synthetic-competitor-suite", "case": "case-beta", "mode": "packed", "decisions": b_dec, "call": b_call}),
        ),
    )
    .unwrap();
    let so1_out = tmp.path().join("cli-so1-out");
    let so1_run = Command::new(bin)
        .args([
            "bench",
            "competitor-so1-import",
            "--suites",
            suite_path.to_str().unwrap(),
            "--responses",
            so1_jsonl.to_str().unwrap(),
            "--mode",
            "packed",
            "--out",
            so1_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        so1_run.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&so1_run.stderr)
    );
    assert!(so1_out.join("so1-extras.json").is_file());
}

#[cfg(all(feature = "cli", not(feature = "server")))]
#[test]
fn lean_cli_refuses_live_kev_http_without_server_feature() {
    use std::process::Command;

    let bin = env!("CARGO_BIN_EXE_sidepull");
    let tmp = tempdir().unwrap();
    let suite_path = write_synthetic_suite(tmp.path());
    let out = Command::new(bin)
        .args([
            "bench",
            "competitor-kev",
            "--suites",
            suite_path.to_str().unwrap(),
            "--out",
            tmp.path().join("never-created").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("server"));
}

#[test]
fn so1_import_rejects_positional_array_decisions_and_call() {
    let tmp = tempdir().unwrap();
    let suite_path = write_synthetic_suite(tmp.path());
    let (a_dec, a_call, b_dec, b_call) = make_so1_case_data(So1Mode::Separate);
    let bad_jsonl = tmp.path().join("bad-so1.jsonl");
    let mut alpha_decisions: Vec<Value> = a_dec
        .iter()
        .map(|d| serde_json::to_value(d).unwrap())
        .collect();
    alpha_decisions[0] = json!([a_dec[0].raw_scores, a_dec[0].probabilities]);
    let array_beta_call = json!([
        b_call.label_ids,
        b_call.prompt_tokens,
        b_call.decode_ms,
        b_call.positions,
        b_call.readouts,
        b_call.scores,
        b_call.helper_total_ms,
    ]);
    fs::write(
        &bad_jsonl,
        format!(
            "{}\n{}\n",
            json!({"suite": "synthetic-competitor-suite", "case": "case-alpha", "mode": "separate", "decisions": alpha_decisions, "call": a_call}),
            json!({"suite": "synthetic-competitor-suite", "case": "case-beta", "mode": "separate", "decisions": b_dec, "call": array_beta_call}),
        ),
    )
    .unwrap();
    let out_dir = tmp.path().join("out-bad-so1");
    let opts = CompetitorSo1ImportOptions {
        suites: vec![suite_path],
        responses: bad_jsonl,
        mode: So1Mode::Separate,
        out: out_dir,
        reference: None,
        provenance: None,
    };
    let report = run_competitor_so1_import(&opts).unwrap();
    assert_eq!(report["summary"]["totals"]["errored_cases"], 2);
    assert_eq!(report["summary"]["totals"]["scored_questions"], 0);
}
