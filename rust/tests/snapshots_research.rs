//! Offline integration and Python numeric-parity tests for
//! `sidepull::snapshots::lens` and `sidepull::snapshots::deliberation`.
//!
//! Mirrors `unridden/tests/test_tuned_lens.py` and
//! `unridden/tests/test_snapshots_deliberation.py`.
//! CPU-only, deterministic, zero network calls, zero real model workers.

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use sidepull::{
    GEMMA,
    gate::{
        ChoiceAnswer, ChoiceQuestion, GateAnswer, GateQuestion, NoulAnswer, NoulQuestion,
        OrderedMap, ScoreAnswer, ScoreQuestion,
    },
    snapshots::{
        deliberation::{
            AUX_BEST_CANDIDATE_ID, AUX_DAY_HIGH_ID, AUX_DAY_LOW_ID, BlockTokens, ContinuationMode,
            DecisionUsage, DeliberationBackend, DeliberationConfig, DeliberationError,
            DeliberationFamily, DeliberationMode, DeliberationResult, DeliberationStepUsage,
            Promotion, RiderOutcome, RiderRequest, SnapshotReadoutSource, SnapshotTiming,
            SnapshotUsage, StateEvaluationOutcome, StateEvaluationRequest, V2DecisionRequest,
            V2DecisionResponse, augment_questions_with_note, build_micro_rider_prompt,
            plan_two_stage_questions, run_two_stage_deliberation, sanitize_deliberation_note,
            select_stage2_and_compile_summary, validate_questions,
        },
        lens::{
            FitTunedLensConfig, LensQualityThresholds, LensTensor, Matrix, ReadoutSource,
            SPLIT_PROFILE_ID, TUNED_LENS_SCHEMA_VERSION, TunedLensArtifact, TunedLensGateConfig,
            TunedLensProvenance, TunedLensReleaseGates, Vector, apply_softcap, cross_entropy,
            cross_entropy_logits, dot, evaluate_lens_quality, extract_gguf_head_weights,
            fit_affine_ridge, fit_tuned_lens, fit_unembed_rows, invert_softcap, kl_divergence,
            kl_divergence_logits, nll_for_logits, recover_output_norm_weight, verify_file_sha256,
        },
    },
};
use std::{collections::HashSet, fs, sync::Mutex};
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

struct SyntheticDataset {
    h18: Matrix,
    h30: Matrix,
    h30_norm: Matrix,
    logits: Matrix,
    true_norm: Vector,
    true_unembed: Matrix,
}

/// Deterministic analytic fixture shared bit-for-bit with Python `unridden.api.snapshots.lens`.
fn analytic_lens_dataset(n_samples: usize, n_embd: usize, n_labels: usize) -> SyntheticDataset {
    let true_w: Matrix = (0..n_embd)
        .map(|r| {
            (0..n_embd)
                .map(|c| {
                    let diag = if r == c { 1.0 } else { 0.0 };
                    diag + 0.08 * ((r + 1) as f64 * 3.1 + (c + 1) as f64 * 1.7).sin()
                })
                .collect()
        })
        .collect();
    let true_b: Vector = (0..n_embd)
        .map(|r| 0.05 * ((r + 1) as f64 * 2.3).cos())
        .collect();
    let true_norm: Vector = (0..n_embd).map(|j| 0.85 + 0.06 * j as f64).collect();
    let true_unembed: Matrix = (0..n_labels)
        .map(|k| {
            (0..n_embd)
                .map(|j| 2.0 * ((k + 1) as f64 * 4.1 + (j + 1) as f64 * 1.3).sin())
                .collect()
        })
        .collect();

    let mut h18 = Vec::with_capacity(n_samples);
    let mut h30 = Vec::with_capacity(n_samples);
    let mut h30_norm = Vec::with_capacity(n_samples);
    let mut logits = Vec::with_capacity(n_samples);

    for i in 0..n_samples {
        let row18: Vector = (0..n_embd)
            .map(|j| {
                ((i + 1) as f64 * 0.73 + (j + 1) as f64 * 1.19).sin()
                    + 0.5 * ((i + 1) as f64 * 1.31 - (j + 1) as f64 * 0.61).cos()
            })
            .collect();
        let row30: Vector = (0..n_embd)
            .map(|r| {
                dot(&true_w[r], &row18).unwrap()
                    + true_b[r]
                    + 0.004 * ((i + 1) as f64 * 5.7 + (r + 1) as f64 * 2.9).sin()
            })
            .collect();
        let mean_sq = row30.iter().map(|x| x * x).sum::<f64>() / (n_embd as f64);
        let rms = (mean_sq + 1e-6).sqrt();
        let row_norm: Vector = (0..n_embd)
            .map(|j| (row30[j] / rms) * true_norm[j])
            .collect();
        let raw_logits: Vector = (0..n_labels)
            .map(|k| dot(&true_unembed[k], &row_norm).unwrap())
            .collect();
        let capped = apply_softcap(&raw_logits, 30.0).unwrap();

        h18.push(row18);
        h30.push(row30);
        h30_norm.push(row_norm);
        logits.push(capped);
    }

    SyntheticDataset {
        h18,
        h30,
        h30_norm,
        logits,
        true_norm,
        true_unembed,
    }
}

// ---------------------------------------------------------------------------
// Part A: Tuned Lens (`sidepull::snapshots::lens`)
// ---------------------------------------------------------------------------

#[test]
fn lens_tensor_roundtrip_validation_and_digest() {
    let matrix = vec![
        vec![0.0, 1.0, 2.0, 3.0],
        vec![4.0, 5.0, 6.0, 7.0],
        vec![8.0, 9.0, 10.0, 11.0],
    ];
    let tensor = LensTensor::from_matrix(&matrix).unwrap();
    assert_eq!(tensor.dtype, "f32");
    assert_eq!(tensor.byte_order, "little");
    assert_eq!(tensor.shape, vec![3, 4]);
    let decoded = tensor.to_matrix().unwrap();
    for (row_dec, row_exp) in decoded.iter().zip(matrix.iter()) {
        for (&val_dec, &val_exp) in row_dec.iter().zip(row_exp.iter()) {
            approx(val_dec, val_exp, 1e-6);
        }
    }
    let digest = tensor.raw_sha256_hex().unwrap();
    assert_eq!(digest.len(), 64);

    // 1D tensor rejects to_matrix()
    let vec_tensor = LensTensor::from_floats(&[1.0, 2.5], &[2]).unwrap();
    assert!(vec_tensor.to_matrix().is_err());

    // Reject non-finite values and f32 overflow
    assert!(LensTensor::from_floats(&[1.0, f64::NAN], &[2]).is_err());
    assert!(LensTensor::from_floats(&[1.0, f64::INFINITY], &[2]).is_err());
    assert!(LensTensor::from_floats(&[1.0, 1e39], &[2]).is_err());

    // Reject ragged, empty, zero-dim, and 3D shapes
    assert!(LensTensor::from_matrix(&[vec![1.0, 2.0], vec![3.0]]).is_err());
    assert!(LensTensor::from_matrix(&[]).is_err());
    assert!(LensTensor::from_floats(&[], &[0]).is_err());
    assert!(LensTensor::from_floats(&[1.0; 8], &[2, 2, 2]).is_err());

    // Reject corrupted base64, wrong byte length, non-finite raw float32 bytes, bad dtype/order
    let mut bad_b64 = vec_tensor.clone();
    bad_b64.base64 = "!!!not-base64!!!".to_owned();
    assert!(bad_b64.validate().is_err());

    let mut wrong_len = vec_tensor.clone();
    wrong_len.shape = vec![3];
    assert!(wrong_len.validate().is_err());

    let mut nan_bytes = Vec::new();
    nan_bytes.extend_from_slice(&1.0_f32.to_le_bytes());
    nan_bytes.extend_from_slice(&f32::NAN.to_le_bytes());
    let nan_tensor = LensTensor {
        dtype: "f32".to_owned(),
        byte_order: "little".to_owned(),
        shape: vec![2],
        base64: BASE64_STANDARD.encode(&nan_bytes),
    };
    assert!(nan_tensor.validate().is_err());

    let mut bad_dtype = vec_tensor.clone();
    bad_dtype.dtype = "f16".to_owned();
    assert!(bad_dtype.validate().is_err());

    let mut bad_order = vec_tensor;
    bad_order.byte_order = "big".to_owned();
    assert!(bad_order.validate().is_err());
}

#[test]
fn softcap_inverse_and_loss_helpers() {
    let values = [-20.0, -3.5, 0.0, 4.2, 18.0];
    let capped = apply_softcap(&values, 30.0).unwrap();
    let recovered = invert_softcap(&capped, 30.0).unwrap();
    for (&rec, &exp) in recovered.iter().zip(values.iter()) {
        approx(rec, exp, 1e-5);
    }

    // softcap == 0 is identity
    assert_eq!(apply_softcap(&values, 0.0).unwrap(), values);
    assert_eq!(invert_softcap(&values, 0.0).unwrap(), values);
    assert!(apply_softcap(&[1.0, f64::NAN], 30.0).is_err());
    assert!(invert_softcap(&[1.0, f64::INFINITY], 30.0).is_err());
    assert!(apply_softcap(&values, -1.0).is_err());

    // KL / CE / NLL consistency
    let logits_a = [3.0, 1.0, -1.0];
    let logits_b = [2.5, 1.2, -0.5];
    approx(
        kl_divergence_logits(&logits_a, &logits_a).unwrap(),
        0.0,
        1e-12,
    );
    let kl_ab = kl_divergence_logits(&logits_a, &logits_b).unwrap();
    assert!(kl_ab > 0.0);
    let ce_ab = cross_entropy_logits(&logits_a, &logits_b).unwrap();
    let ce_aa = cross_entropy_logits(&logits_a, &logits_a).unwrap();
    approx(ce_ab - ce_aa, kl_ab, 1e-12);

    let p = [0.7, 0.2, 0.1];
    let q = [0.5, 0.3, 0.2];
    approx(
        cross_entropy(&p, &q).unwrap() - cross_entropy(&p, &p).unwrap(),
        kl_divergence(&p, &q).unwrap(),
        1e-12,
    );
    let nll0 = nll_for_logits(&[4.0, 0.0], 0).unwrap();
    let nll1 = nll_for_logits(&[4.0, 0.0], 1).unwrap();
    assert!(nll0 > 0.0 && nll0 < 0.05);
    assert!(nll1 > 4.0);
}

struct Lcg(u64);

impl Lcg {
    fn next_u01(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = (self.0 >> 11) as f64 / ((1u64 << 53) as f64);
        bits.clamp(1e-12, 1.0 - 1e-12)
    }

    fn next_gauss(&mut self, std_dev: f64) -> f64 {
        let u1 = self.next_u01();
        let u2 = self.next_u01();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos() * std_dev
    }
}

/// Full-rank deterministic pseudo-random dataset (LCG + Box-Muller, no external RNG crate).
fn full_rank_lens_dataset(
    n_samples: usize,
    n_embd: usize,
    n_labels: usize,
    seed: u64,
) -> SyntheticDataset {
    let mut rng = Lcg(seed);

    let true_w: Matrix = (0..n_embd)
        .map(|r| {
            (0..n_embd)
                .map(|c| (if r == c { 1.0 } else { 0.0 }) + rng.next_gauss(0.08))
                .collect()
        })
        .collect();
    let true_b: Vector = (0..n_embd).map(|_| rng.next_gauss(0.05)).collect();
    let true_norm: Vector = (0..n_embd).map(|_| 0.8 + 0.6 * rng.next_u01()).collect();
    let true_unembed: Matrix = (0..n_labels)
        .map(|_| (0..n_embd).map(|_| rng.next_gauss(2.2)).collect())
        .collect();

    let mut h18 = Vec::with_capacity(n_samples);
    let mut h30 = Vec::with_capacity(n_samples);
    let mut h30_norm = Vec::with_capacity(n_samples);
    let mut logits = Vec::with_capacity(n_samples);

    for _ in 0..n_samples {
        let row18: Vector = (0..n_embd).map(|_| rng.next_gauss(1.0)).collect();
        let row30: Vector = (0..n_embd)
            .map(|r| dot(&true_w[r], &row18).unwrap() + true_b[r] + rng.next_gauss(0.005))
            .collect();
        let mean_sq = row30.iter().map(|x| x * x).sum::<f64>() / (n_embd as f64);
        let rms = (mean_sq + 1e-6).sqrt();
        let row_norm: Vector = (0..n_embd)
            .map(|j| (row30[j] / rms) * true_norm[j])
            .collect();
        let raw_logits: Vector = (0..n_labels)
            .map(|k| dot(&true_unembed[k], &row_norm).unwrap())
            .collect();
        let capped = apply_softcap(&raw_logits, 30.0).unwrap();

        h18.push(row18);
        h30.push(row30);
        h30_norm.push(row_norm);
        logits.push(capped);
    }

    SyntheticDataset {
        h18,
        h30,
        h30_norm,
        logits,
        true_norm,
        true_unembed,
    }
}

#[test]
fn recover_output_norm_unembed_and_affine_ridge_identity_prior() {
    let data = full_rank_lens_dataset(40, 12, 4, 42);
    let norm_weight = recover_output_norm_weight(&data.h30, &data.h30_norm, 1e-6).unwrap();
    for (&fit_val, &true_val) in norm_weight.iter().zip(data.true_norm.iter()) {
        approx(fit_val, true_val, 1e-4);
    }

    let unembed =
        fit_unembed_rows(&data.h30, &norm_weight, &data.logits, 1e-6, 30.0, 1e-6).unwrap();
    for (fit_row, true_row) in unembed.iter().zip(data.true_unembed.iter()) {
        for (&fit_val, &true_val) in fit_row.iter().zip(true_row.iter()) {
            approx(fit_val, true_val, 1e-3);
        }
    }

    // Identity prior: h18 == h30 recovers exact W = I, b = 0
    let h_same = data.h18[..8].to_vec();
    let (w_id, b_id) = fit_affine_ridge(&h_same, &h_same, 100.0, true).unwrap();
    for (r, row) in w_id.iter().enumerate() {
        approx(b_id[r], 0.0, 1e-6);
        for (c, &val) in row.iter().enumerate() {
            approx(val, if r == c { 1.0 } else { 0.0 }, 1e-6);
        }
    }

    // Reconstruction MSE on paired dataset
    let (w_fit, b_fit) = fit_affine_ridge(&data.h18[..32], &data.h30[..32], 0.05, true).unwrap();
    let mut sq_err = 0.0;
    let mut count = 0usize;
    for (row18, row30) in data.h18[..32].iter().zip(data.h30[..32].iter()) {
        for r in 0..12 {
            let pred = dot(&w_fit[r], row18).unwrap() + b_fit[r];
            sq_err += (pred - row30[r]).powi(2);
            count += 1;
        }
    }
    assert!((sq_err / count as f64) < 1e-3);

    // Zero-prior mode also runs cleanly and rejects non-finite inputs
    let (w_zero, _) = fit_affine_ridge(&h_same, &h_same, 1.0, false).unwrap();
    assert_eq!(w_zero.len(), 12);
    assert!(fit_affine_ridge(&h_same, &h_same, 0.0, true).is_err());
    assert!(fit_affine_ridge(&h_same[..1], &h_same[..1], 1.0, true).is_err());
}

#[test]
fn fit_tuned_lens_python_numeric_and_json_parity() {
    let data = analytic_lens_dataset(32, 8, 4);

    // Exact Python oracle outputs captured from `unridden.api.snapshots.lens`
    // using strictly training-split rows (`..24`) for head recovery.
    let norm_rec = recover_output_norm_weight(&data.h30[..24], &data.h30_norm[..24], 1e-6).unwrap();
    for (&got, &exp) in norm_rec[..4].iter().zip(
        [
            0.849_999_999_999_999_9,
            0.910_000_000_000_000_4,
            0.969_999_999_999_999_9,
            1.029_999_999_999_999_8,
        ]
        .iter(),
    ) {
        approx(got, exp, 1e-12);
    }

    let (w_fit, b_fit) = fit_affine_ridge(&data.h18[..24], &data.h30[..24], 0.5, true).unwrap();
    for (&got, &exp) in b_fit[..4].iter().zip(
        [
            -0.033248270616289696,
            -0.005686926795824184,
            0.04086710715176638,
            -0.04881247984105376,
        ]
        .iter(),
    ) {
        approx(got, exp, 1e-12);
    }
    for (&got, &exp) in w_fit[0][..4].iter().zip(
        [
            0.9854354893391248,
            0.04236676459028153,
            0.04269940672051121,
            0.00877444174195716,
        ]
        .iter(),
    ) {
        approx(got, exp, 1e-12);
    }

    let unembed_fit = fit_unembed_rows(
        &data.h30[..24],
        &norm_rec,
        &data.logits[..24],
        1e-6,
        30.0,
        1e-4,
    )
    .unwrap();
    for (&got, &exp) in unembed_fit[0][..4].iter().zip(
        [
            -1.262_446_906_407_507_5,
            1.042_818_841_324_355_5,
            1.795_513_133_629_771,
            0.380_468_617_374_692_3,
        ]
        .iter(),
    ) {
        approx(got, exp, 1e-11);
    }

    let mut cfg = FitTunedLensConfig::new("a".repeat(64), vec![11, 12, 13, 14]);
    cfg.h30_normalized = Some(&data.h30_norm[..24]);
    cfg.all_h30_for_head = Some(&data.h30[..24]);
    cfg.all_target_logits_for_head = Some(&data.logits[..24]);
    cfg.ridge_alpha = 0.5;
    cfg.gate = TunedLensGateConfig::new(0.5, 0.1).unwrap();
    cfg.thresholds = LensQualityThresholds {
        min_top1_agreement: 0.85,
        max_mean_kl: 0.15,
        min_gated_agreement: 0.85,
        min_gated_coverage: 0.25,
    };

    let artifact = fit_tuned_lens(
        &data.h18[..24],
        &data.h30[..24],
        &data.h18[24..],
        &data.h30[24..],
        &data.logits[24..],
        &cfg,
    )
    .unwrap();

    // Exact bit-for-bit f32 base64 parity with Python
    assert_eq!(&artifact.w.base64[..24], "gEV8P8aILT2T5S49rcIPPNz7");
    assert_eq!(
        artifact.b.base64,
        "Vy8IvWZZurtFZCc9mO9HvdNbxjwYXYc8t1o9vaq5OD0="
    );

    // Release gates match Python train-only oracle
    assert!(artifact.release_gates.passed);
    assert_eq!(artifact.release_gates.eval_samples, 8);
    approx(artifact.release_gates.top1_agreement, 1.0, 1e-12);
    approx(
        artifact.release_gates.mean_kl_divergence,
        4.209_571_434_474_517e-6,
        1e-11,
    );
    approx(
        artifact.release_gates.cosine_similarity,
        0.999_959_970_041_624_4,
        1e-12,
    );
    approx(artifact.release_gates.gated_coverage, 0.875, 1e-12);
    approx(artifact.release_gates.gated_top1_agreement, 1.0, 1e-12);

    // Forward logits and gate evaluation match Python train-only oracle
    let pred0 = artifact.predict_label_logits(&data.h18[24], None).unwrap();
    for (&got, &exp) in pred0.iter().zip(
        [
            4.380_024_590_379_276,
            -8.680_422_942_691_163,
            5.787_806_836_066_220_5,
            2.193_308_098_188_845_5,
        ]
        .iter(),
    ) {
        approx(got, exp, 1e-11);
    }
    let gate0 = artifact.evaluate_gate(&pred0).unwrap();
    assert!(gate0.passed);
    approx(gate0.logit_margin, 1.407_782_245_686_944_7, 1e-11);
    approx(gate0.entropy_concentration, 0.575_038_070_846_354_3, 1e-11);
    approx(gate0.top_probability, 0.786_064_456_834_687_8, 1e-11);

    // Save / load / SHA-256 verification / JSON key order parity
    let dir = tempdir().unwrap();
    let artifact_path = dir.path().join("nested").join("lens.json");
    artifact.save(&artifact_path).unwrap();
    let expected_sha = artifact.canonical_sha256_hex().unwrap();
    assert_eq!(
        verify_file_sha256(&artifact_path, &expected_sha).unwrap(),
        expected_sha
    );

    let loaded = TunedLensArtifact::load(&artifact_path).unwrap();
    assert_eq!(loaded, artifact);
    let verified = TunedLensArtifact::load_verified(&artifact_path, &expected_sha).unwrap();
    assert_eq!(verified, artifact);
    assert!(TunedLensArtifact::load_verified(&artifact_path, &"0".repeat(64)).is_err());

    let json_val: Value =
        serde_json::from_str(&fs::read_to_string(&artifact_path).unwrap()).unwrap();
    let keys: Vec<&str> = json_val
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(
        keys,
        vec![
            "schema_version",
            "profile",
            "model_sha256",
            "source_block",
            "target_block",
            "n_embd",
            "rms_norm_eps",
            "final_logit_softcapping",
            "ridge_alpha",
            "label_token_ids",
            "gate",
            "release_gates",
            "w",
            "b",
            "output_norm",
            "unembed",
        ]
    );

    // Strict provenance binding checks
    let good_sha = "a".repeat(64);
    let wrong_sha = "b".repeat(64);
    loaded.require_releasable(Some(&good_sha)).unwrap();
    assert!(loaded.require_releasable(Some(&wrong_sha)).is_err());

    loaded
        .verify_provenance(&TunedLensProvenance {
            model_sha256: Some(&good_sha),
            profile: Some(SPLIT_PROFILE_ID),
            source_block: Some(18),
            target_block: Some(30),
            n_embd: Some(8),
            label_token_ids: Some(&[11, 12, 13, 14]),
        })
        .unwrap();
    assert!(
        loaded
            .verify_provenance(&TunedLensProvenance {
                profile: Some("full-v1"),
                ..Default::default()
            })
            .is_err()
    );
    assert!(
        loaded
            .verify_provenance(&TunedLensProvenance {
                source_block: Some(17),
                ..Default::default()
            })
            .is_err()
    );
    assert!(
        loaded
            .verify_provenance(&TunedLensProvenance {
                target_block: Some(42),
                ..Default::default()
            })
            .is_err()
    );
    assert!(
        loaded
            .verify_provenance(&TunedLensProvenance {
                n_embd: Some(2816),
                ..Default::default()
            })
            .is_err()
    );
    assert!(
        loaded
            .verify_provenance(&TunedLensProvenance {
                label_token_ids: Some(&[11, 12, 13, 99]),
                ..Default::default()
            })
            .is_err()
    );
}

#[test]
fn artifact_schema_validation_rejects_extra_fields_nonfinite_shapes_and_unreleased() {
    let data = analytic_lens_dataset(24, 6, 3);
    let mut cfg = FitTunedLensConfig::new("a".repeat(64), vec![10, 11, 12]);
    cfg.output_norm_weight = Some(&data.true_norm);
    cfg.unembed_weight = Some(&data.true_unembed);
    cfg.ridge_alpha = 0.5;
    cfg.thresholds = LensQualityThresholds {
        min_top1_agreement: 1.0,
        max_mean_kl: 0.0,
        min_gated_agreement: 1.0,
        min_gated_coverage: 1.0,
    };
    let artifact = fit_tuned_lens(
        &data.h18[..18],
        &data.h30[..18],
        &data.h18[18..],
        &data.h30[18..],
        &data.logits[18..],
        &cfg,
    )
    .unwrap();
    assert!(!artifact.release_gates.passed);
    assert!(artifact.require_releasable(None).is_err());

    let base_json = artifact.to_json_pretty().unwrap();
    assert_eq!(artifact.schema_version, TUNED_LENS_SCHEMA_VERSION);

    // Extra top-level field rejected
    let mut with_extra: Value = serde_json::from_str(&base_json).unwrap();
    with_extra["unexpected"] = json!(true);
    assert!(TunedLensArtifact::from_json_str(&with_extra.to_string()).is_err());

    // Non-finite JSON constant rejected
    let with_nan = base_json.replace("\"ridge_alpha\": 0.5", "\"ridge_alpha\": NaN");
    assert!(TunedLensArtifact::from_json_str(&with_nan).is_err());
    let with_inf = base_json.replace("\"ridge_alpha\": 0.5", "\"ridge_alpha\": Infinity");
    assert!(TunedLensArtifact::from_json_str(&with_inf).is_err());

    // Wrong model_sha256 (uppercase) rejected
    let mut bad_sha = artifact.clone();
    bad_sha.model_sha256 = "A".repeat(64);
    assert!(bad_sha.validate().is_err());

    // source_block >= target_block rejected
    let mut bad_blocks = artifact.clone();
    bad_blocks.source_block = 30;
    bad_blocks.target_block = 30;
    assert!(bad_blocks.validate().is_err());

    // Duplicate label_token_ids rejected
    let mut dup_labels = artifact.clone();
    dup_labels.label_token_ids = vec![10, 10, 12];
    assert!(dup_labels.validate().is_err());

    // Wrong tensor shape rejected
    let mut bad_shape = artifact;
    bad_shape.b = LensTensor::from_floats(&[0.0; 5], &[5]).unwrap();
    assert!(bad_shape.validate().is_err());

    // Invalid release gates rejected
    let bad_gates = TunedLensReleaseGates {
        eval_samples: 0,
        top1_agreement: 0.9,
        mean_kl_divergence: 0.1,
        cosine_similarity: 0.9,
        gated_coverage: 0.5,
        gated_top1_agreement: 0.95,
        passed: true,
    };
    assert!(bad_gates.validate().is_err());
}

#[test]
fn fit_tuned_lens_prevents_validation_leakage_and_rejects_missing_or_pooled_training_arrays() {
    // 8 orthogonal basis states: 0..4 train, 4..8 val.
    // Reversing only validation logits must leave all four fitted tensors byte-identical
    // and fail held-out release gates honestly instead of passing via leakage.
    let states: Matrix = (0..8)
        .map(|i| (0..8).map(|j| f64::from(i == j)).collect())
        .collect();
    let rms_inv = 1.0 / (1.0_f64 / 8.0 + 1e-6).sqrt();
    let normed: Matrix = states
        .iter()
        .map(|row| row.iter().map(|&v| v * rms_inv).collect())
        .collect();
    let logits_regular: Matrix = (0..8)
        .map(|i| {
            if i % 2 == 0 {
                vec![5.0, -5.0]
            } else {
                vec![-5.0, 5.0]
            }
        })
        .collect();
    let mut logits_flipped = logits_regular.clone();
    for row in &mut logits_flipped[4..] {
        row.reverse();
    }

    let (train, val) = states.split_at(4);
    let mut cfg_regular = FitTunedLensConfig::new("a".repeat(64), vec![11, 12]);
    cfg_regular.h30_normalized = Some(&normed[..4]);
    cfg_regular.all_h30_for_head = Some(train);
    cfg_regular.all_target_logits_for_head = Some(&logits_regular[..4]);

    let regular =
        fit_tuned_lens(train, train, val, val, &logits_regular[4..], &cfg_regular).unwrap();

    let mut cfg_flipped = FitTunedLensConfig::new("a".repeat(64), vec![11, 12]);
    cfg_flipped.h30_normalized = Some(&normed[..4]);
    cfg_flipped.all_h30_for_head = Some(train);
    cfg_flipped.all_target_logits_for_head = Some(&logits_flipped[..4]);

    let flipped =
        fit_tuned_lens(train, train, val, val, &logits_flipped[4..], &cfg_flipped).unwrap();

    assert_eq!(regular.w, flipped.w);
    assert_eq!(regular.b, flipped.b);
    assert_eq!(regular.output_norm, flipped.output_norm);
    assert_eq!(regular.unembed, flipped.unembed);

    for art in [&regular, &flipped] {
        assert!(!art.release_gates.passed);
        approx(art.release_gates.top1_agreement, 0.5, 1e-12);
        approx(art.release_gates.gated_coverage, 0.0, 1e-12);
        approx(art.release_gates.mean_kl_divergence, 0.692_647_803_0, 1e-6);
    }

    // Omitting `all_h30_for_head` while supplying training-only logits uses `train_h30` cleanly
    let mut cfg_default_h30 = FitTunedLensConfig::new("a".repeat(64), vec![11, 12]);
    cfg_default_h30.h30_normalized = Some(&normed[..4]);
    cfg_default_h30.all_target_logits_for_head = Some(&logits_regular[..4]);
    let via_default_h30 = fit_tuned_lens(
        train,
        train,
        val,
        val,
        &logits_regular[4..],
        &cfg_default_h30,
    )
    .unwrap();
    assert_eq!(via_default_h30.w, regular.w);
    assert_eq!(via_default_h30.b, regular.b);
    assert_eq!(via_default_h30.output_norm, regular.output_norm);
    assert_eq!(via_default_h30.unembed, regular.unembed);

    // Reject implicit fallback when training target logits are omitted (must never read val logits)
    let mut cfg_implicit = FitTunedLensConfig::new("a".repeat(64), vec![11, 12]);
    let fixed_norm = vec![1.0; 8];
    cfg_implicit.output_norm_weight = Some(&fixed_norm);
    assert!(fit_tuned_lens(train, train, val, val, &logits_regular[4..], &cfg_implicit).is_err());

    // Reject missing h30_normalized when output_norm_weight is omitted
    let mut cfg_no_norm = FitTunedLensConfig::new("a".repeat(64), vec![11, 12]);
    cfg_no_norm.all_h30_for_head = Some(train);
    cfg_no_norm.all_target_logits_for_head = Some(&logits_regular[..4]);
    assert!(fit_tuned_lens(train, train, val, val, &logits_regular[4..], &cfg_no_norm).is_err());

    // Reject pooled train+val arrays for all_h30_for_head, all_target_logits_for_head, or h30_normalized
    let mut cfg_pooled = FitTunedLensConfig::new("a".repeat(64), vec![11, 12]);
    cfg_pooled.output_norm_weight = Some(&fixed_norm);
    cfg_pooled.all_h30_for_head = Some(&states);
    cfg_pooled.all_target_logits_for_head = Some(&logits_regular);
    assert!(fit_tuned_lens(train, train, val, val, &logits_regular[4..], &cfg_pooled).is_err());

    let mut cfg_pooled_logits = FitTunedLensConfig::new("a".repeat(64), vec![11, 12]);
    cfg_pooled_logits.output_norm_weight = Some(&fixed_norm);
    cfg_pooled_logits.all_target_logits_for_head = Some(&logits_regular);
    assert!(
        fit_tuned_lens(
            train,
            train,
            val,
            val,
            &logits_regular[4..],
            &cfg_pooled_logits
        )
        .is_err()
    );

    let mut cfg_pooled_norm = FitTunedLensConfig::new("a".repeat(64), vec![11, 12]);
    cfg_pooled_norm.h30_normalized = Some(&normed);
    cfg_pooled_norm.all_target_logits_for_head = Some(&logits_regular[..4]);
    assert!(
        fit_tuned_lens(
            train,
            train,
            val,
            val,
            &logits_regular[4..],
            &cfg_pooled_norm
        )
        .is_err()
    );

    // Reject validation rows disguised as head training H30 even when lengths match
    let mut cfg_val_as_head = FitTunedLensConfig::new("a".repeat(64), vec![11, 12]);
    cfg_val_as_head.output_norm_weight = Some(&fixed_norm);
    cfg_val_as_head.all_h30_for_head = Some(val);
    cfg_val_as_head.all_target_logits_for_head = Some(&logits_regular[4..]);
    assert!(
        fit_tuned_lens(
            train,
            train,
            val,
            val,
            &logits_regular[4..],
            &cfg_val_as_head
        )
        .is_err()
    );
}

#[test]
fn evaluate_branch_early_exit_cascade_fallback_and_save_as() {
    let data = analytic_lens_dataset(48, 8, 4);
    let mut cfg = FitTunedLensConfig::new("a".repeat(64), vec![11, 12, 13, 14]);
    cfg.output_norm_weight = Some(&data.true_norm);
    cfg.unembed_weight = Some(&data.true_unembed);
    cfg.ridge_alpha = 0.5;
    cfg.gate = TunedLensGateConfig::new(0.5, 0.15).unwrap();
    cfg.thresholds = LensQualityThresholds {
        min_top1_agreement: 0.80,
        max_mean_kl: 0.25,
        min_gated_agreement: 0.80,
        min_gated_coverage: 0.10,
    };
    let artifact = fit_tuned_lens(
        &data.h18[..36],
        &data.h30[..36],
        &data.h18[36..],
        &data.h30[36..],
        &data.logits[36..],
        &cfg,
    )
    .unwrap();
    assert!(
        evaluate_lens_quality(
            &artifact,
            &data.h18[36..],
            &data.h30[36..],
            &data.logits[36..],
            None,
            &cfg.thresholds,
        )
        .unwrap()
        .passed
    );

    let confident_h18: Vector = data.h18[0].iter().map(|x| x * 4.0).collect();
    let early = artifact
        .evaluate_branch(&confident_h18, &[0, 1], 120, 15, None, false)
        .unwrap();
    assert_eq!(early.readout_source, ReadoutSource::TunedLens18);
    assert!(early.gate.passed);
    assert_eq!(early.lower_tokens, 15);
    assert_eq!(early.upper_tokens, 0);
    early.validate().unwrap();

    // Flat zero residual forces gate deferral -> cascade_fallback_30
    let zero_w: Matrix = (0..8)
        .map(|r| (0..8).map(|c| if r == c { 1.0 } else { 0.0 }).collect())
        .collect();
    let mut flat = artifact.clone();
    flat.w = LensTensor::from_matrix(&zero_w).unwrap();
    flat.b = LensTensor::from_floats(&[0.0; 8], &[8]).unwrap();

    let fallback_logits = [3.0, 0.5];
    // Missing fallback when gate defers -> error
    assert!(
        flat.evaluate_branch(&[0.0; 8], &[0, 1], 120, 15, None, false)
            .is_err()
    );
    let cascaded = flat
        .evaluate_branch(&[0.0; 8], &[0, 1], 120, 15, Some(&fallback_logits), false)
        .unwrap();
    assert_eq!(cascaded.readout_source, ReadoutSource::CascadeFallback30);
    assert!(!cascaded.gate.passed);
    assert_eq!(cascaded.label_logits, fallback_logits);
    assert_eq!(cascaded.lower_tokens, 15);
    assert_eq!(cascaded.upper_tokens, 135);

    // save_as=true always cascades to block 30 even when gate passes
    let saved = artifact
        .evaluate_branch(
            &confident_h18,
            &[0, 1],
            120,
            15,
            Some(&fallback_logits),
            true,
        )
        .unwrap();
    assert_eq!(saved.readout_source, ReadoutSource::CascadeFallback30);
    assert_eq!(saved.lower_tokens, 15);
    assert_eq!(saved.upper_tokens, 135);

    // Non-positive token counts or mismatched fallback length rejected
    assert!(
        artifact
            .evaluate_branch(&confident_h18, &[0, 1], 0, 15, None, false)
            .is_err()
    );
    assert!(
        artifact
            .evaluate_branch(
                &confident_h18,
                &[0, 1],
                120,
                15,
                Some(&[1.0, 2.0, 3.0]),
                true
            )
            .is_err()
    );
}

#[test]
fn extract_gguf_head_weights_f32_f16_and_q8_0() {
    let dir = tempdir().unwrap();
    let n_embd = 32usize;
    let norm_expected: Vec<f32> = (0..n_embd).map(|i| 1.0 + 0.05 * i as f32).collect();
    let scale0_bits: u16 = 0x3800; // 0.5 in IEEE-754 f16
    let quants0: Vec<i8> = (0..n_embd).map(|i| (i as i8) - 16).collect();
    let scale1_bits: u16 = 0x3400; // 0.25 in IEEE-754 f16
    let quants1: Vec<i8> = (0..n_embd).map(|i| 16 - (i as i8)).collect();

    let push_gguf_str = |buf: &mut Vec<u8>, text: &str| {
        buf.extend_from_slice(&(text.len() as u64).to_le_bytes());
        buf.extend_from_slice(text.as_bytes());
    };

    // File 1: F32 output_norm.weight + Q8_0 token_embd.weight
    let mut header = Vec::new();
    header.extend_from_slice(b"GGUF");
    header.extend_from_slice(&3u32.to_le_bytes());
    header.extend_from_slice(&2u64.to_le_bytes());
    header.extend_from_slice(&1u64.to_le_bytes());
    push_gguf_str(&mut header, "general.alignment");
    header.extend_from_slice(&4u32.to_le_bytes());
    header.extend_from_slice(&32u32.to_le_bytes());
    // Tensor 0: output_norm.weight (1D F32, offset 0)
    push_gguf_str(&mut header, "output_norm.weight");
    header.extend_from_slice(&1u32.to_le_bytes());
    header.extend_from_slice(&(n_embd as u64).to_le_bytes());
    header.extend_from_slice(&0u32.to_le_bytes());
    header.extend_from_slice(&0u64.to_le_bytes());
    // Tensor 1: token_embd.weight (2D Q8_0 [32, 3], offset 128)
    push_gguf_str(&mut header, "token_embd.weight");
    header.extend_from_slice(&2u32.to_le_bytes());
    header.extend_from_slice(&(n_embd as u64).to_le_bytes());
    header.extend_from_slice(&3u64.to_le_bytes());
    header.extend_from_slice(&8u32.to_le_bytes());
    header.extend_from_slice(&((n_embd * 4) as u64).to_le_bytes());

    let pad = (header.len().div_ceil(32) * 32) - header.len();
    header.extend(std::iter::repeat_n(0u8, pad));

    let mut data = Vec::new();
    for &x in &norm_expected {
        data.extend_from_slice(&x.to_le_bytes());
    }
    data.extend_from_slice(&scale0_bits.to_le_bytes());
    for &q in &quants0 {
        data.push(q as u8);
    }
    data.extend_from_slice(&scale1_bits.to_le_bytes());
    for &q in &quants1 {
        data.push(q as u8);
    }
    data.extend_from_slice(&0x3c00u16.to_le_bytes()); // 1.0
    data.extend(std::iter::repeat_n(0u8, n_embd));

    let mut bytes = header;
    bytes.extend_from_slice(&data);
    let gguf_file = dir.path().join("tiny.gguf");
    fs::write(&gguf_file, &bytes).unwrap();

    let (norm_w, unembed) = extract_gguf_head_weights(&gguf_file, &[2, 0], n_embd).unwrap();
    for (&got, &exp) in norm_w.iter().zip(norm_expected.iter()) {
        approx(got, f64::from(exp), 1e-6);
    }
    assert_eq!(unembed.len(), 2);
    for &v in &unembed[0] {
        approx(v, 0.0, 1e-6);
    }
    for (&got, &q) in unembed[1].iter().zip(quants0.iter()) {
        approx(got, 0.5 * f64::from(q), 1e-4);
    }

    // Out-of-range token id rejected
    assert!(extract_gguf_head_weights(&gguf_file, &[3], n_embd).is_err());

    // File 2: F16 output_norm.weight + F16 output.weight
    let mut hdr2 = Vec::new();
    hdr2.extend_from_slice(b"GGUF");
    hdr2.extend_from_slice(&3u32.to_le_bytes());
    hdr2.extend_from_slice(&2u64.to_le_bytes());
    hdr2.extend_from_slice(&0u64.to_le_bytes());
    push_gguf_str(&mut hdr2, "output_norm.weight");
    hdr2.extend_from_slice(&1u32.to_le_bytes());
    hdr2.extend_from_slice(&4u64.to_le_bytes());
    hdr2.extend_from_slice(&1u32.to_le_bytes()); // F16
    hdr2.extend_from_slice(&0u64.to_le_bytes());
    push_gguf_str(&mut hdr2, "output.weight");
    hdr2.extend_from_slice(&2u32.to_le_bytes());
    hdr2.extend_from_slice(&4u64.to_le_bytes());
    hdr2.extend_from_slice(&2u64.to_le_bytes());
    hdr2.extend_from_slice(&1u32.to_le_bytes()); // F16
    hdr2.extend_from_slice(&8u64.to_le_bytes());
    let pad2 = (hdr2.len().div_ceil(32) * 32) - hdr2.len();
    hdr2.extend(std::iter::repeat_n(0u8, pad2));
    // norm: [1.0, 0.5, 0.25, -1.0]
    for bits in [0x3c00u16, 0x3800, 0x3400, 0xbc00] {
        hdr2.extend_from_slice(&bits.to_le_bytes());
    }
    // row 0: [1.0; 4], row 1: [-0.5; 4]
    for bits in [0x3c00u16; 4] {
        hdr2.extend_from_slice(&bits.to_le_bytes());
    }
    for bits in [0xb800u16; 4] {
        hdr2.extend_from_slice(&bits.to_le_bytes());
    }
    let f16_file = dir.path().join("f16.gguf");
    fs::write(&f16_file, &hdr2).unwrap();
    let (norm16, embd16) = extract_gguf_head_weights(&f16_file, &[1, 0], 4).unwrap();
    assert_eq!(norm16, vec![1.0, 0.5, 0.25, -1.0]);
    assert_eq!(embd16[0], vec![-0.5, -0.5, -0.5, -0.5]);
    assert_eq!(embd16[1], vec![1.0, 1.0, 1.0, 1.0]);

    // Invalid magic rejected
    let bad_file = dir.path().join("bad.gguf");
    fs::write(&bad_file, b"NOPE0000000000000000000000").unwrap();
    assert!(extract_gguf_head_weights(&bad_file, &[0], 4).is_err());
}

// ---------------------------------------------------------------------------
// Part B: Deliberation (`sidepull::snapshots::deliberation`)
// ---------------------------------------------------------------------------

fn choice_q(instructions: Value, criteria: &[(&str, &str)]) -> GateQuestion {
    let mut map = OrderedMap::with_capacity(criteria.len());
    for &(k, v) in criteria {
        map.insert(k.to_owned(), Value::String(v.to_owned()));
    }
    GateQuestion::Choice(ChoiceQuestion {
        instructions: Some(instructions),
        criteria: map,
    })
}

fn noul_q(instructions: Value) -> GateQuestion {
    GateQuestion::Noul(NoulQuestion {
        instructions: Some(instructions),
        criteria: None,
    })
}

fn score_q(instructions: Value, criteria: &[&str]) -> GateQuestion {
    GateQuestion::Score(ScoreQuestion {
        instructions: Some(instructions),
        criteria: criteria
            .iter()
            .map(|s| Value::String((*s).to_owned()))
            .collect(),
    })
}

fn choice_ans(choice: &str, probs: &[(&str, f64)], conf: f64) -> GateAnswer {
    let mut map = OrderedMap::with_capacity(probs.len());
    for &(k, p) in probs {
        map.insert(k.to_owned(), p);
    }
    GateAnswer::Choice(ChoiceAnswer {
        choice: choice.to_owned(),
        probabilities: map,
        confidence: conf,
    })
}

fn noul_ans(p: f64) -> GateAnswer {
    GateAnswer::Noul(NoulAnswer { noul: p })
}

fn score_ans(score: f64, probs: &[(&str, f64)], conf: f64) -> GateAnswer {
    let mut legend = OrderedMap::with_capacity(probs.len());
    let mut map = OrderedMap::with_capacity(probs.len());
    for &(k, p) in probs {
        legend.insert(k.to_owned(), Value::String(k.to_owned()));
        map.insert(k.to_owned(), p);
    }
    GateAnswer::Score(ScoreAnswer {
        score,
        legend,
        probabilities: map,
        confidence: conf,
    })
}

fn date_questions() -> OrderedMap<GateQuestion> {
    let mut qs = OrderedMap::new();
    qs.insert(
        "mode".to_owned(),
        choice_q(
            json!([
                "Report this component exactly as the target expression writes it.",
                "Classify how the state writes the proposed meeting date.",
            ]),
            &[
                (
                    "absolute_full",
                    "A specific calendar date with month, day and year",
                ),
                (
                    "absolute_partial",
                    "A calendar date missing month, day or year",
                ),
                (
                    "relative_offset",
                    "Anchored to a named event or period boundary",
                ),
                (
                    "relative_weekday",
                    "A named weekday together with a week offset",
                ),
                (
                    "ambiguous_review",
                    "Cannot be read without missing information",
                ),
                ("absent", "No date expression is present"),
            ],
        ),
    );
    qs.insert(
        "month".to_owned(),
        choice_q(
            json!("Which month does the proposed meeting date state?"),
            &[
                ("march", "March"),
                ("april", "April"),
                ("not_stated", "Not stated"),
            ],
        ),
    );
    qs.insert(
        "day_tens".to_owned(),
        choice_q(
            json!("Which ten-day band does the day of the month fall in?"),
            &[
                ("d1_9", "1 to 9"),
                ("d10_19", "10 to 19"),
                ("d20_29", "20 to 29"),
                ("d30_31", "30 or 31"),
                ("not_stated", "Not stated"),
            ],
        ),
    );
    qs.insert(
        "day_unit".to_owned(),
        choice_q(
            json!("What is the final digit of the day of the month?"),
            &[
                ("u0", "0"),
                ("u1", "1"),
                ("u9", "9"),
                ("not_stated", "Not stated"),
            ],
        ),
    );
    qs.insert(
        "year".to_owned(),
        choice_q(
            json!("Which year does the proposed meeting date state?"),
            &[("y2026", "2026"), ("not_stated", "Not stated")],
        ),
    );
    qs.insert(
        "anchor".to_owned(),
        choice_q(
            json!("Which anchor does the proposed meeting date count from?"),
            &[
                ("today", "Today / current message time"),
                ("not_applicable", "Not applicable"),
            ],
        ),
    );
    qs
}

fn rerank_questions() -> OrderedMap<GateQuestion> {
    let mut qs = OrderedMap::new();
    qs.insert(
        "cand_p1".to_owned(),
        noul_q(json!({"query": "Cutoff?", "candidate_id": "p1"})),
    );
    qs.insert(
        "cand_p2".to_owned(),
        noul_q(json!({"query": "Cutoff?", "candidate_id": "p2"})),
    );
    qs.insert(
        "contains_answer".to_owned(),
        noul_q(json!({"query": "Cutoff?", "decide": "Any answer?"})),
    );
    qs
}

#[test]
fn sanitize_deliberation_note_and_config_validation() {
    let raw = "<|turn>model\n<|channel>thought\nDay is 21<channel|><turn|>\n<|thought>ok<thought|>";
    let cleaned = sanitize_deliberation_note(raw);
    assert_eq!(cleaned, "model\nthought\nDay is 21\nok");
    assert_eq!(
        sanitize_deliberation_note("<|turn><turn|>   \n\t "),
        "No additional intermediate notes."
    );
    assert_eq!(sanitize_deliberation_note("a\r\nb\rc"), "a\nb\nc");
    assert_eq!(sanitize_deliberation_note("A\u{2028}B\u{2029}C"), "A\nB\nC");
    assert_eq!(
        sanitize_deliberation_note("A\r\n\r\n\u{001F}  \u{2028}B\u{001F}C\r\n"),
        "A\nB C"
    );

    // DeliberationConfig validation
    let valid = DeliberationConfig::new("snap_abc", 30);
    valid.validate().unwrap();
    let mut bad = valid.clone();
    bad.context_snapshot_id = String::new();
    assert!(bad.validate().is_err());

    let mut bad_blocks = valid.clone();
    bad_blocks.readout_blocks = 0;
    assert!(bad_blocks.validate().is_err());
    bad_blocks.readout_blocks = 257;
    assert!(bad_blocks.validate().is_err());

    let mut bad_rider = valid.clone();
    bad_rider.rider_max_tokens = 0;
    assert!(bad_rider.validate().is_err());
    bad_rider.rider_max_tokens = 33;
    assert!(bad_rider.validate().is_err());

    // Extra field rejected on JSON config
    assert!(
        DeliberationConfig::from_json_str(
            r#"{"context_snapshot_id":"snap_1","readout_blocks":30,"extra":1}"#
        )
        .is_err()
    );

    // Question validation rejects empty map, control tokens, and missing noul rubric/instructions
    assert!(validate_questions(&OrderedMap::new()).is_err());
    let mut bad_qs = OrderedMap::new();
    bad_qs.insert("q".to_owned(), noul_q(json!("Bad <|turn> token")));
    assert!(validate_questions(&bad_qs).is_err());
    let mut empty_noul = OrderedMap::new();
    empty_noul.insert(
        "q".to_owned(),
        GateQuestion::Noul(NoulQuestion {
            instructions: None,
            criteria: None,
        }),
    );
    assert!(validate_questions(&empty_noul).is_err());
}

#[test]
fn plan_two_stage_questions_and_prompts_match_python_oracle() {
    let date_qs = date_questions();
    let date_plan = plan_two_stage_questions(&date_qs);
    assert_eq!(date_plan.family, DeliberationFamily::DateSpan);
    assert!(date_plan.auxiliary_questions.contains_key(AUX_DAY_LOW_ID));
    assert!(date_plan.auxiliary_questions.contains_key(AUX_DAY_HIGH_ID));

    // Exact JSON parity against Python oracle for AUX_DAY_LOW_ID
    let aux_low_json =
        serde_json::to_value(&date_plan.auxiliary_questions[AUX_DAY_LOW_ID]).unwrap();
    assert_eq!(
        aux_low_json["instructions"],
        json!([
            "Report the literal day-of-month number only if the target date expression itself writes an explicit calendar day of the month (and its day/month order is not unrecoverably ambiguous). If the record states a date convention (such as DD/MM/YYYY or MM/DD/YYYY), follow that stated day/month/year order.",
            "[\"Report this component exactly as the target expression writes it.\",\"Classify how the state writes the proposed meeting date.\"]",
            "Which day number between 1 and 15 is written in the target date expression?"
        ])
    );
    assert_eq!(
        aux_low_json["criteria"]["d1"],
        json!("The target expression explicitly writes day 1 (or 01) of the month")
    );
    assert_eq!(
        aux_low_json["criteria"]["not_1_15"],
        json!(
            "The day of the month is 16 to 31, not stated in the target expression, or ambiguous"
        )
    );
    assert_eq!(
        build_micro_rider_prompt(&date_qs),
        "[\"Report this component exactly as the target expression writes it.\",\"Classify how the state writes the proposed meeting date.\"] Quote the exact date phrase from the state and write its mode, month, day number, and year in one short line."
    );

    let rerank_qs = rerank_questions();
    let rerank_plan = plan_two_stage_questions(&rerank_qs);
    assert_eq!(rerank_plan.family, DeliberationFamily::PassageSearch);
    assert!(
        rerank_plan
            .auxiliary_questions
            .contains_key(AUX_BEST_CANDIDATE_ID)
    );
    let rerank_aux_json =
        serde_json::to_value(&rerank_plan.auxiliary_questions[AUX_BEST_CANDIDATE_ID]).unwrap();
    assert_eq!(
        rerank_aux_json,
        json!({
            "type": "choice",
            "instructions": {
                "task": "Select the single candidate passage that directly states the fact the query asks for.",
                "query": "Cutoff?",
                "rule": "Select none when no candidate passage directly states the requested fact."
            },
            "criteria": {
                "p1": "Candidate passage p1 directly states the fact the query asks for",
                "p2": "Candidate passage p2 directly states the fact the query asks for",
                "none": "No candidate passage states the fact the query asks for"
            }
        })
    );
    assert_eq!(
        build_micro_rider_prompt(&rerank_qs),
        "Query: Cutoff?\nName the exact candidate id or line id (or none) that states this fact in one short line."
    );

    // General family fallback
    let mut general_qs = OrderedMap::new();
    general_qs.insert("q".to_owned(), noul_q(json!("Is it valid?")));
    let general_plan = plan_two_stage_questions(&general_qs);
    assert_eq!(general_plan.family, DeliberationFamily::General);
    assert!(general_plan.auxiliary_questions.is_empty());
    assert!(build_micro_rider_prompt(&general_qs).contains("one short line"));
}

#[test]
fn deliberation_python_splitlines_and_whitespace_parity_across_all_15_separators() {
    let separators: [(&str, bool); 15] = [
        ("\n", true),
        ("\r", true),
        ("\r\n", true),
        ("\u{000B}", true),
        ("\u{000C}", true),
        ("\u{001C}", true),
        ("\u{001D}", true),
        ("\u{001E}", true),
        ("\u{001F}", false),
        ("\u{0085}", true),
        ("\u{2028}", true),
        ("\u{2029}", true),
        ("\t", false),
        ("\u{00A0}", false),
        ("\u{3000}", false),
    ];

    for (sep, is_line_break) in separators {
        let note_input = format!("A{sep}B");
        let expected_note = if is_line_break { "A\nB" } else { "A B" };
        assert_eq!(
            sanitize_deliberation_note(&note_input),
            expected_note,
            "sanitize_deliberation_note mismatch for separator {sep:?}"
        );

        let mut qs = date_questions();
        let target_instr = format!("Header{sep}Target");
        if let Some(GateQuestion::Choice(mut mode_q)) = qs.get("mode").cloned() {
            mode_q.instructions = Some(json!(target_instr));
            qs.insert("mode".to_owned(), GateQuestion::Choice(mode_q));
        }

        let expected_target = if is_line_break {
            "Target".to_owned()
        } else {
            format!("Header{sep}Target")
        };

        let rider_prompt = build_micro_rider_prompt(&qs);
        assert_eq!(
            rider_prompt,
            format!(
                "{expected_target} Quote the exact date phrase from the state and write its \
mode, month, day number, and year in one short line."
            ),
            "micro-rider prompt mismatch for separator {sep:?}"
        );

        let plan = plan_two_stage_questions(&qs);
        for aux_id in [AUX_DAY_LOW_ID, AUX_DAY_HIGH_ID] {
            let aux_json = serde_json::to_value(&plan.auxiliary_questions[aux_id]).unwrap();
            assert_eq!(
                aux_json["instructions"][1],
                json!(expected_target),
                "auxiliary prompt {aux_id} mismatch for separator {sep:?}"
            );
        }
    }

    // Blank lines and U+001F whitespace trimming/collapsing without splitting lines
    let mut trimmed_qs = date_questions();
    if let Some(GateQuestion::Choice(mut mode_q)) = trimmed_qs.get("mode").cloned() {
        mode_q.instructions = Some(json!(
            "Header\u{2028}\u{001F}Target\u{001F}\r\n\u{001F} \t\r\n"
        ));
        trimmed_qs.insert("mode".to_owned(), GateQuestion::Choice(mode_q));
    }
    let expected_rider = "Target Quote the exact date phrase from the state and write its \
mode, month, day number, and year in one short line.";
    assert_eq!(build_micro_rider_prompt(&trimmed_qs), expected_rider);
    let trimmed_plan = plan_two_stage_questions(&trimmed_qs);
    for aux_id in [AUX_DAY_LOW_ID, AUX_DAY_HIGH_ID] {
        let aux_json = serde_json::to_value(&trimmed_plan.auxiliary_questions[aux_id]).unwrap();
        assert_eq!(aux_json["instructions"][1], json!("Target"));
    }
}

#[test]
fn select_stage2_date_span_rules_and_stated_convention_guard() {
    // 1. Relative weekday inconsistencies
    let qs = date_questions();
    let plan = plan_two_stage_questions(&qs);
    let mut s1 = OrderedMap::new();
    s1.insert(
        "mode".to_owned(),
        choice_ans(
            "relative_weekday",
            &[("relative_weekday", 0.95), ("absolute_full", 0.05)],
            0.95,
        ),
    );
    s1.insert(
        "month".to_owned(),
        choice_ans("april", &[("april", 0.9), ("not_stated", 0.1)], 0.9),
    );
    s1.insert(
        "day_tens".to_owned(),
        choice_ans("d10_19", &[("d10_19", 0.7), ("not_stated", 0.3)], 0.7),
    );
    s1.insert(
        "day_unit".to_owned(),
        choice_ans("not_stated", &[("not_stated", 0.9), ("u0", 0.1)], 0.9),
    );
    s1.insert(
        "year".to_owned(),
        choice_ans("y2026", &[("y2026", 0.95), ("not_stated", 0.05)], 0.95),
    );
    s1.insert(
        "anchor".to_owned(),
        choice_ans(
            "not_applicable",
            &[("not_applicable", 0.6), ("today", 0.4)],
            0.6,
        ),
    );
    let (flagged, note) = select_stage2_and_compile_summary(&plan, &qs, &s1, &OrderedMap::new());
    let flagged_set: HashSet<&str> = flagged.iter().map(String::as_str).collect();
    assert_eq!(
        flagged_set,
        HashSet::from(["month", "day_tens", "year", "anchor"])
    );
    assert!(note.contains("relative_weekday"));
    assert!(note.contains("not_stated"));

    // 2. Auxiliary day mismatch + components_written
    let mut qs_comp = date_questions();
    qs_comp.insert(
        "components_written".to_owned(),
        score_q(
            json!("How many of month, day and year are written?"),
            &["0", "1", "2", "3"],
        ),
    );
    let plan_comp = plan_two_stage_questions(&qs_comp);
    let mut s1_comp = OrderedMap::new();
    s1_comp.insert(
        "mode".to_owned(),
        choice_ans(
            "absolute_full",
            &[("absolute_full", 0.98), ("relative_weekday", 0.02)],
            0.98,
        ),
    );
    s1_comp.insert(
        "month".to_owned(),
        choice_ans("march", &[("march", 0.99), ("not_stated", 0.01)], 0.99),
    );
    s1_comp.insert(
        "day_tens".to_owned(),
        choice_ans("d10_19", &[("d10_19", 0.8), ("d20_29", 0.2)], 0.8),
    );
    s1_comp.insert(
        "day_unit".to_owned(),
        choice_ans("u1", &[("u1", 0.9), ("u2", 0.1)], 0.9),
    );
    s1_comp.insert(
        "year".to_owned(),
        choice_ans("y2026", &[("y2026", 0.99), ("not_stated", 0.01)], 0.99),
    );
    s1_comp.insert(
        "anchor".to_owned(),
        choice_ans(
            "not_applicable",
            &[("not_applicable", 0.99), ("today", 0.01)],
            0.99,
        ),
    );
    s1_comp.insert(
        "components_written".to_owned(),
        score_ans(2.0, &[("0", 0.0), ("1", 0.0), ("2", 0.8), ("3", 0.2)], 0.8),
    );
    let mut aux_comp = OrderedMap::new();
    aux_comp.insert(
        AUX_DAY_LOW_ID.to_owned(),
        choice_ans("not_1_15", &[("not_1_15", 0.95), ("d1", 0.05)], 0.95),
    );
    aux_comp.insert(
        AUX_DAY_HIGH_ID.to_owned(),
        choice_ans("d21", &[("d21", 0.92), ("not_16_31", 0.08)], 0.92),
    );
    let (flagged2, note2) =
        select_stage2_and_compile_summary(&plan_comp, &qs_comp, &s1_comp, &aux_comp);
    let flagged2_set: HashSet<&str> = flagged2.iter().map(String::as_str).collect();
    assert_eq!(
        flagged2_set,
        HashSet::from(["day_tens", "components_written"])
    );
    assert!(note2.contains("day 21"));
    assert!(note2.contains("d20_29"));

    // 3. Stated convention guard preserves Stage-1 day_unit='u3' and flags only day_tens
    let mut qs_conv = date_questions();
    qs_conv.insert(
        "convention_stated".to_owned(),
        noul_q(json!("Does the record state a date convention?")),
    );
    let plan_conv = plan_two_stage_questions(&qs_conv);
    let mut s1_conv = OrderedMap::new();
    s1_conv.insert(
        "mode".to_owned(),
        choice_ans(
            "absolute_full",
            &[("absolute_full", 0.99), ("relative_weekday", 0.01)],
            0.99,
        ),
    );
    s1_conv.insert(
        "month".to_owned(),
        choice_ans("april", &[("april", 0.99), ("not_stated", 0.01)], 0.99),
    );
    s1_conv.insert(
        "day_tens".to_owned(),
        choice_ans("d10_19", &[("d10_19", 0.97), ("d1_9", 0.03)], 0.97),
    );
    s1_conv.insert(
        "day_unit".to_owned(),
        choice_ans("u3", &[("u3", 0.84), ("u4", 0.16)], 0.84),
    );
    s1_conv.insert(
        "year".to_owned(),
        choice_ans("y2026", &[("y2026", 0.99), ("not_stated", 0.01)], 0.99),
    );
    s1_conv.insert(
        "anchor".to_owned(),
        choice_ans(
            "not_applicable",
            &[("not_applicable", 0.99), ("today", 0.01)],
            0.99,
        ),
    );
    s1_conv.insert("convention_stated".to_owned(), noul_ans(0.95));

    let mut aux_conv = OrderedMap::new();
    aux_conv.insert(
        AUX_DAY_LOW_ID.to_owned(),
        choice_ans("d4", &[("d4", 0.90), ("not_1_15", 0.10)], 0.90),
    );
    aux_conv.insert(
        AUX_DAY_HIGH_ID.to_owned(),
        choice_ans("not_16_31", &[("not_16_31", 0.99), ("d16", 0.01)], 0.99),
    );
    let (flagged3, note3) =
        select_stage2_and_compile_summary(&plan_conv, &qs_conv, &s1_conv, &aux_conv);
    assert_eq!(flagged3, vec!["day_tens"]);
    assert!(note3.contains("day 3"));
    assert!(note3.contains("u3"));

    // 4. Unrecoverable convention forces mode=ambiguous_review and calendar fields not_stated
    let mut qs_unrec = date_questions();
    qs_unrec.insert(
        "convention_recoverable".to_owned(),
        noul_q(json!("Is convention recoverable?")),
    );
    let plan_unrec = plan_two_stage_questions(&qs_unrec);
    let mut s1_unrec = s1_conv;
    s1_unrec.insert("convention_recoverable".to_owned(), noul_ans(0.1));
    let (flagged4, note4) =
        select_stage2_and_compile_summary(&plan_unrec, &qs_unrec, &s1_unrec, &OrderedMap::new());
    assert_eq!(flagged4, vec!["mode", "month", "day_tens", "day_unit"]);
    assert!(note4.contains("ambiguous_review"));
}

#[test]
fn select_stage2_block_structure_and_passage_search_rules() {
    // Block structure rules
    let mut block_qs = OrderedMap::new();
    block_qs.insert(
        "line_1_type".to_owned(),
        choice_q(
            json!("Line 1 type?"),
            &[("heading", "Heading"), ("body", "Body")],
        ),
    );
    block_qs.insert("join_1_2".to_owned(), noul_q(json!("Join 1 and 2?")));
    block_qs.insert(
        "block_r_type".to_owned(),
        choice_q(
            json!("Block R type?"),
            &[("ordered_list", "Ordered list"), ("prose", "Prose")],
        ),
    );
    block_qs.insert(
        "block_s_type".to_owned(),
        choice_q(
            json!("Block S type?"),
            &[("ordered_list", "Ordered list"), ("prose", "Prose")],
        ),
    );
    block_qs.insert("both_numbered".to_owned(), noul_q(json!("Both numbered?")));

    let block_plan = plan_two_stage_questions(&block_qs);
    assert_eq!(block_plan.family, DeliberationFamily::BlockStructure);
    let mut block_s1 = OrderedMap::new();
    block_s1.insert(
        "line_1_type".to_owned(),
        choice_ans("heading", &[("heading", 0.99), ("body", 0.01)], 0.99),
    );
    block_s1.insert("join_1_2".to_owned(), noul_ans(0.99));
    block_s1.insert(
        "block_r_type".to_owned(),
        choice_ans(
            "ordered_list",
            &[("ordered_list", 0.99), ("prose", 0.01)],
            0.99,
        ),
    );
    block_s1.insert(
        "block_s_type".to_owned(),
        choice_ans(
            "ordered_list",
            &[("ordered_list", 0.99), ("prose", 0.01)],
            0.99,
        ),
    );
    block_s1.insert("both_numbered".to_owned(), noul_ans(0.20));

    let (b_flagged, b_note) =
        select_stage2_and_compile_summary(&block_plan, &block_qs, &block_s1, &OrderedMap::new());
    let b_set: HashSet<&str> = b_flagged.iter().map(String::as_str).collect();
    assert_eq!(b_set, HashSet::from(["join_1_2", "both_numbered"]));
    assert!(b_note.contains("join_1_2 is false"));
    assert!(b_note.contains("both_numbered is true"));

    // Passage search consistency: single positive cand_p2 + contains_answer=false
    let rerank_qs = rerank_questions();
    let rerank_plan = plan_two_stage_questions(&rerank_qs);
    let mut r_s1 = OrderedMap::new();
    r_s1.insert("cand_p1".to_owned(), noul_ans(0.05));
    r_s1.insert("cand_p2".to_owned(), noul_ans(0.96));
    r_s1.insert("contains_answer".to_owned(), noul_ans(0.12));
    let mut r_aux = OrderedMap::new();
    r_aux.insert(
        AUX_BEST_CANDIDATE_ID.to_owned(),
        choice_ans("p2", &[("p2", 0.94), ("p1", 0.03), ("none", 0.03)], 0.94),
    );
    let (r_flagged, r_note) =
        select_stage2_and_compile_summary(&rerank_plan, &rerank_qs, &r_s1, &r_aux);
    assert_eq!(r_flagged, vec!["contains_answer"]);
    assert!(r_note.contains("contains_answer"));

    // Multiple positive candidates disambiguated by AUX_BEST_CANDIDATE_ID
    r_s1.insert("cand_p1".to_owned(), noul_ans(0.85));
    r_s1.insert("contains_answer".to_owned(), noul_ans(0.95));
    let (decoy_flagged, decoy_note) =
        select_stage2_and_compile_summary(&rerank_plan, &rerank_qs, &r_s1, &r_aux);
    assert_eq!(decoy_flagged, vec!["cand_p1"]);
    assert!(decoy_note.contains("cand_p2 is true"));

    // Already consistent Stage-1 skips Stage 2
    r_s1.insert("cand_p1".to_owned(), noul_ans(0.05));
    let (none_flagged, none_note) =
        select_stage2_and_compile_summary(&rerank_plan, &rerank_qs, &r_s1, &r_aux);
    assert!(none_flagged.is_empty());
    assert!(none_note.is_empty());
}

#[test]
fn select_stage2_additional_branch_coverage() {
    // 1. DateSpan ambiguous_review recoveries: absolute_partial, relative_weekday, relative_offset
    let mut qs = date_questions();
    qs.insert(
        "week_offset".to_owned(),
        choice_q(
            json!("Week offset?"),
            &[("next", "Next"), ("not_applicable", "N/A")],
        ),
    );
    qs.insert(
        "offset_unit".to_owned(),
        choice_q(
            json!("Offset unit?"),
            &[("days", "Days"), ("not_applicable", "N/A")],
        ),
    );
    qs.insert(
        "offset_count".to_owned(),
        choice_q(
            json!("Offset count?"),
            &[("c1", "1"), ("not_applicable", "N/A")],
        ),
    );
    qs.insert(
        "weekday".to_owned(),
        choice_q(
            json!("Weekday?"),
            &[("friday", "Friday"), ("not_stated", "Not stated")],
        ),
    );
    qs.insert(
        "part_of_day_named".to_owned(),
        noul_q(json!("Part of day named?")),
    );
    qs.insert("weekday_named".to_owned(), noul_q(json!("Weekday named?")));
    qs.insert(
        "rejects_nearest_occurrence".to_owned(),
        noul_q(json!("Rejects nearest?")),
    );
    qs.insert(
        "time_of_day_stated".to_owned(),
        noul_q(json!("Time of day stated?")),
    );
    let plan = plan_two_stage_questions(&qs);

    // 1a: ambiguous_review -> absolute_partial
    let mut s1_ap = OrderedMap::new();
    s1_ap.insert(
        "mode".to_owned(),
        choice_ans("ambiguous_review", &[("ambiguous_review", 0.9)], 0.9),
    );
    s1_ap.insert(
        "month".to_owned(),
        choice_ans("march", &[("march", 0.9)], 0.9),
    );
    s1_ap.insert(
        "year".to_owned(),
        choice_ans("not_stated", &[("not_stated", 0.9)], 0.9),
    );
    s1_ap.insert(
        "week_offset".to_owned(),
        choice_ans("not_applicable", &[("not_applicable", 0.9)], 0.9),
    );
    s1_ap.insert(
        "anchor".to_owned(),
        choice_ans("not_applicable", &[("not_applicable", 0.9)], 0.9),
    );
    s1_ap.insert(
        "offset_unit".to_owned(),
        choice_ans("not_applicable", &[("not_applicable", 0.9)], 0.9),
    );
    s1_ap.insert(
        "offset_count".to_owned(),
        choice_ans("not_applicable", &[("not_applicable", 0.9)], 0.9),
    );
    let (f_ap, n_ap) = select_stage2_and_compile_summary(&plan, &qs, &s1_ap, &OrderedMap::new());
    assert!(f_ap.contains(&"mode".to_owned()));
    assert!(n_ap.contains("absolute_partial"));

    // 1b: ambiguous_review -> relative_weekday with rejects_nearest + missing weekday
    let mut s1_rw = OrderedMap::new();
    s1_rw.insert(
        "mode".to_owned(),
        choice_ans("ambiguous_review", &[("ambiguous_review", 0.8)], 0.8),
    );
    s1_rw.insert(
        "month".to_owned(),
        choice_ans("not_stated", &[("not_stated", 0.9)], 0.9),
    );
    s1_rw.insert(
        "day_tens".to_owned(),
        choice_ans("not_stated", &[("not_stated", 0.9)], 0.9),
    );
    s1_rw.insert(
        "day_unit".to_owned(),
        choice_ans("not_stated", &[("not_stated", 0.9)], 0.9),
    );
    s1_rw.insert(
        "year".to_owned(),
        choice_ans("not_stated", &[("not_stated", 0.9)], 0.9),
    );
    s1_rw.insert(
        "week_offset".to_owned(),
        choice_ans("next", &[("next", 0.85)], 0.85),
    );
    s1_rw.insert(
        "weekday".to_owned(),
        choice_ans("not_stated", &[("not_stated", 0.7)], 0.7),
    );
    s1_rw.insert(
        "anchor".to_owned(),
        choice_ans("today", &[("today", 0.9)], 0.9),
    );
    s1_rw.insert("rejects_nearest_occurrence".to_owned(), noul_ans(0.9));
    let (f_rw, n_rw) = select_stage2_and_compile_summary(&plan, &qs, &s1_rw, &OrderedMap::new());
    assert!(f_rw.contains(&"mode".to_owned()));
    assert!(f_rw.contains(&"weekday".to_owned()));
    assert!(n_rw.contains("relative_weekday"));

    // 1c: ambiguous_review -> relative_offset
    let mut s1_ro = OrderedMap::new();
    s1_ro.insert(
        "mode".to_owned(),
        choice_ans("ambiguous_review", &[("ambiguous_review", 0.8)], 0.8),
    );
    s1_ro.insert(
        "month".to_owned(),
        choice_ans("not_stated", &[("not_stated", 0.9)], 0.9),
    );
    s1_ro.insert(
        "day_tens".to_owned(),
        choice_ans("d1_9", &[("d1_9", 0.6)], 0.6),
    );
    s1_ro.insert(
        "day_unit".to_owned(),
        choice_ans("not_stated", &[("not_stated", 0.9)], 0.9),
    );
    s1_ro.insert(
        "year".to_owned(),
        choice_ans("not_stated", &[("not_stated", 0.9)], 0.9),
    );
    s1_ro.insert("part_of_day_named".to_owned(), noul_ans(0.9));
    s1_ro.insert("weekday_named".to_owned(), noul_ans(0.1));
    let (f_ro, n_ro) = select_stage2_and_compile_summary(&plan, &qs, &s1_ro, &OrderedMap::new());
    for expected in ["mode", "anchor", "offset_unit", "offset_count", "day_tens"] {
        assert!(f_ro.contains(&expected.to_owned()), "missing {expected}");
    }
    assert!(n_ro.contains("relative_offset"));

    // 1d: absolute_full flags relative fields and hallucinated weekday on ISO date
    let mut s1_af = OrderedMap::new();
    s1_af.insert(
        "mode".to_owned(),
        choice_ans("absolute_full", &[("absolute_full", 0.99)], 0.99),
    );
    s1_af.insert(
        "month".to_owned(),
        choice_ans("march", &[("march", 0.99)], 0.99),
    );
    s1_af.insert(
        "day_tens".to_owned(),
        choice_ans("d1_9", &[("d1_9", 0.99)], 0.99),
    );
    s1_af.insert(
        "day_unit".to_owned(),
        choice_ans("u9", &[("u9", 0.99)], 0.99),
    );
    s1_af.insert(
        "year".to_owned(),
        choice_ans("y2026", &[("y2026", 0.99)], 0.99),
    );
    s1_af.insert(
        "weekday".to_owned(),
        choice_ans("friday", &[("friday", 0.8)], 0.8),
    );
    s1_af.insert(
        "anchor".to_owned(),
        choice_ans("today", &[("today", 0.7)], 0.7),
    );
    s1_af.insert(
        "week_offset".to_owned(),
        choice_ans("not_applicable", &[("not_applicable", 0.9)], 0.9),
    );
    s1_af.insert(
        "offset_unit".to_owned(),
        choice_ans("not_applicable", &[("not_applicable", 0.9)], 0.9),
    );
    s1_af.insert(
        "offset_count".to_owned(),
        choice_ans("not_applicable", &[("not_applicable", 0.9)], 0.9),
    );
    let (f_af, n_af) = select_stage2_and_compile_summary(&plan, &qs, &s1_af, &OrderedMap::new());
    assert!(f_af.contains(&"anchor".to_owned()));
    assert!(f_af.contains(&"weekday".to_owned()));
    assert!(n_af.contains("YYYY-MM-DD"));

    // 2. BlockStructure: table_row, callout_admonition, section_heading
    let mut bqs = OrderedMap::new();
    bqs.insert(
        "block_type".to_owned(),
        choice_q(
            json!("Block type?"),
            &[
                ("table_row", "Table row"),
                ("callout_admonition", "Callout"),
                ("section_heading", "Heading"),
            ],
        ),
    );
    bqs.insert(
        "heading_level".to_owned(),
        choice_q(
            json!("Heading level?"),
            &[("h3", "h3"), ("not_applicable", "N/A")],
        ),
    );
    bqs.insert(
        "callout_kind".to_owned(),
        choice_q(
            json!("Callout kind?"),
            &[("note", "Note"), ("not_applicable", "N/A")],
        ),
    );
    bqs.insert("ordered_steps".to_owned(), noul_q(json!("Ordered steps?")));
    let bplan = plan_two_stage_questions(&bqs);

    let mut b_tbl = OrderedMap::new();
    b_tbl.insert(
        "block_type".to_owned(),
        choice_ans("table_row", &[("table_row", 0.95)], 0.95),
    );
    b_tbl.insert(
        "heading_level".to_owned(),
        choice_ans("h3", &[("h3", 0.8)], 0.8),
    );
    b_tbl.insert(
        "callout_kind".to_owned(),
        choice_ans("note", &[("note", 0.8)], 0.8),
    );
    let (ft, nt) = select_stage2_and_compile_summary(&bplan, &bqs, &b_tbl, &OrderedMap::new());
    assert_eq!(ft, vec!["heading_level", "callout_kind"]);
    assert!(nt.contains("table_row"));

    let mut b_call = OrderedMap::new();
    b_call.insert(
        "block_type".to_owned(),
        choice_ans("callout_admonition", &[("callout_admonition", 0.95)], 0.95),
    );
    b_call.insert(
        "callout_kind".to_owned(),
        choice_ans("note", &[("note", 0.9)], 0.9),
    );
    b_call.insert("ordered_steps".to_owned(), noul_ans(0.8));
    let (fc, nc) = select_stage2_and_compile_summary(&bplan, &bqs, &b_call, &OrderedMap::new());
    assert_eq!(fc, vec!["ordered_steps"]);
    assert!(nc.contains("callout_admonition"));

    let mut b_head = OrderedMap::new();
    b_head.insert(
        "block_type".to_owned(),
        choice_ans("section_heading", &[("section_heading", 0.95)], 0.95),
    );
    b_head.insert(
        "heading_level".to_owned(),
        choice_ans("h3", &[("h3", 0.6)], 0.6),
    );
    b_head.insert("ordered_steps".to_owned(), noul_ans(0.7));
    let (fh, nh) = select_stage2_and_compile_summary(&bplan, &bqs, &b_head, &OrderedMap::new());
    assert_eq!(fh, vec!["ordered_steps", "heading_level"]);
    assert!(nh.contains("section_heading"));

    // 3. PassageSearch: best_candidate, answer_line, and zero-pos high-conf aux recall
    let mut p_bc = rerank_questions();
    p_bc.insert(
        "best_candidate".to_owned(),
        choice_q(
            json!("Best?"),
            &[("p1", "p1"), ("p2", "p2"), ("none", "none")],
        ),
    );
    let plan_bc = plan_two_stage_questions(&p_bc);
    assert!(plan_bc.auxiliary_questions.is_empty());
    let mut s1_bc = OrderedMap::new();
    s1_bc.insert(
        "best_candidate".to_owned(),
        choice_ans("p2", &[("p2", 0.95)], 0.95),
    );
    s1_bc.insert("cand_p1".to_owned(), noul_ans(0.1));
    s1_bc.insert("cand_p2".to_owned(), noul_ans(0.2));
    s1_bc.insert("contains_answer".to_owned(), noul_ans(0.2));
    let (fbc, nbc) = select_stage2_and_compile_summary(&plan_bc, &p_bc, &s1_bc, &OrderedMap::new());
    assert_eq!(fbc, vec!["contains_answer", "cand_p2"]);
    assert!(nbc.contains("best_candidate resolved to 'p2'"));

    let mut p_line = OrderedMap::new();
    p_line.insert(
        "answer_line".to_owned(),
        choice_q(json!("Line?"), &[("L1", "L1"), ("none", "none")]),
    );
    p_line.insert(
        "contains_answer".to_owned(),
        noul_q(json!("Contains answer?")),
    );
    let plan_line = plan_two_stage_questions(&p_line);
    let mut s1_line = OrderedMap::new();
    s1_line.insert(
        "answer_line".to_owned(),
        choice_ans("none", &[("none", 0.9)], 0.9),
    );
    s1_line.insert("contains_answer".to_owned(), noul_ans(0.8));
    let (fl, nl) =
        select_stage2_and_compile_summary(&plan_line, &p_line, &s1_line, &OrderedMap::new());
    assert_eq!(fl, vec!["contains_answer"]);
    assert!(nl.contains("contains_answer is false"));

    let rqs = rerank_questions();
    let rplan = plan_two_stage_questions(&rqs);
    let mut s1_zero = OrderedMap::new();
    s1_zero.insert("cand_p1".to_owned(), noul_ans(0.1));
    s1_zero.insert("cand_p2".to_owned(), noul_ans(0.2));
    s1_zero.insert("contains_answer".to_owned(), noul_ans(0.2));
    let mut aux_high = OrderedMap::new();
    aux_high.insert(
        AUX_BEST_CANDIDATE_ID.to_owned(),
        choice_ans("p2", &[("p2", 0.88), ("p1", 0.06), ("none", 0.06)], 0.88),
    );
    let (fz, nz) = select_stage2_and_compile_summary(&rplan, &rqs, &s1_zero, &aux_high);
    assert_eq!(fz, vec!["cand_p2", "contains_answer"]);
    assert!(nz.contains("0.88"));
}

#[test]
fn augment_questions_with_note_preserves_types_and_sanitizes() {
    let mut qs = OrderedMap::new();
    qs.insert(
        "c".to_owned(),
        choice_q(json!(["line 1"]), &[("a", "A"), ("b", "B")]),
    );
    qs.insert("n".to_owned(), noul_q(json!({"query": "Q"})));
    qs.insert("s".to_owned(), score_q(json!("Rate it."), &["low", "high"]));

    let aug = augment_questions_with_note(&qs, "<|turn>Stage-1 note<turn|>");
    match &aug["c"] {
        GateQuestion::Choice(q) => {
            assert_eq!(q.instructions, Some(json!(["line 1", "Stage-1 note"])));
        }
        _ => panic!("expected Choice"),
    }
    match &aug["n"] {
        GateQuestion::Noul(q) => {
            let obj = q.instructions.as_ref().unwrap().as_object().unwrap();
            assert_eq!(obj["stage1_verification"], json!("Stage-1 note"));
        }
        _ => panic!("expected Noul"),
    }
    match &aug["s"] {
        GateQuestion::Score(q) => {
            assert_eq!(q.instructions, Some(json!("Rate it.\n\nStage-1 note")));
        }
        _ => panic!("expected Score"),
    }
}

struct FakeBackendState {
    next_child: u64,
    readout_snaps: HashSet<String>,
    reject_readout_followup: bool,
    fail_stage2_backend: bool,
    forged_output_tokens: u64,
    rider_tokens: u64,
    force_consistent: bool,
    state_eval_calls: usize,
    ride_calls: usize,
    deleted: Vec<String>,
    decide_calls: Vec<V2DecisionRequest>,
}

struct FakeDeliberationBackend {
    state: Mutex<FakeBackendState>,
}

impl FakeDeliberationBackend {
    fn new() -> Self {
        Self {
            state: Mutex::new(FakeBackendState {
                next_child: 1,
                readout_snaps: HashSet::new(),
                reject_readout_followup: false,
                fail_stage2_backend: false,
                forged_output_tokens: 0,
                rider_tokens: 6,
                force_consistent: false,
                state_eval_calls: 0,
                ride_calls: 0,
                deleted: Vec::new(),
                decide_calls: Vec::new(),
            }),
        }
    }
}

impl DeliberationBackend for FakeDeliberationBackend {
    async fn decide(
        &self,
        request: V2DecisionRequest,
    ) -> sidepull::snapshots::deliberation::Result<V2DecisionResponse> {
        let mut st = self.state.lock().unwrap();
        let is_readout_child = st.readout_snaps.contains(&request.snapshot.id);
        st.decide_calls.push(request.clone());
        if is_readout_child && st.reject_readout_followup {
            return Err(DeliberationError::followup_unsupported(
                "The template cannot continue this readout snapshot",
            ));
        }
        if is_readout_child && st.fail_stage2_backend {
            return Err(DeliberationError::backend("simulated stage-2 failure"));
        }

        let mut answers = OrderedMap::with_capacity(request.questions.len());
        let mut suffix_tokens = OrderedMap::with_capacity(request.questions.len());
        let mut sources = OrderedMap::with_capacity(request.questions.len());
        let mut total_in = 0u64;

        for (qid, question) in request.questions.iter() {
            let suffix = 10u64;
            total_in += suffix;
            suffix_tokens.insert(qid.to_owned(), suffix);
            sources.insert(qid.to_owned(), SnapshotReadoutSource::Final30);
            let ans = match question {
                GateQuestion::Noul(_) => {
                    let has_note = is_readout_child
                        || matches!(
                            question,
                            GateQuestion::Noul(q) if q.instructions.as_ref()
                                .and_then(Value::as_object)
                                .is_some_and(|m| m.contains_key("stage1_verification"))
                        );
                    let prob = match qid {
                        "cand_p1" => 0.05,
                        "cand_p2" => 0.96,
                        "contains_answer" => {
                            if st.force_consistent || has_note {
                                0.95
                            } else {
                                0.12
                            }
                        }
                        _ => 0.5,
                    };
                    noul_ans(prob)
                }
                GateQuestion::Choice(q) => {
                    let winner = if q.criteria.contains_key("p2") {
                        "p2"
                    } else {
                        q.criteria.keys().next().unwrap()
                    };
                    let mut probs = OrderedMap::with_capacity(q.criteria.len());
                    for key in q.criteria.keys() {
                        probs.insert(key.to_owned(), if key == winner { 0.94 } else { 0.03 });
                    }
                    GateAnswer::Choice(ChoiceAnswer {
                        choice: winner.to_owned(),
                        probabilities: probs,
                        confidence: 0.94,
                    })
                }
                GateQuestion::Score(q) => {
                    let mut probs = OrderedMap::with_capacity(q.criteria.len());
                    let mut legend = OrderedMap::with_capacity(q.criteria.len());
                    for (idx, desc) in q.criteria.iter().enumerate() {
                        let k = idx.to_string();
                        legend.insert(k.clone(), desc.clone());
                        probs.insert(k, if idx == 0 { 1.0 } else { 0.0 });
                    }
                    GateAnswer::Score(ScoreAnswer {
                        score: 0.0,
                        legend,
                        probabilities: probs,
                        confidence: 1.0,
                    })
                }
            };
            answers.insert(qid.to_owned(), ans);
        }

        Ok(V2DecisionResponse {
            model: GEMMA.to_owned(),
            answers,
            usage: DecisionUsage {
                input_tokens: total_in,
                output_tokens: st.forged_output_tokens,
            },
            snapshot_usage: SnapshotUsage {
                requested_parent: request.snapshot.id.clone(),
                effective_parent: request.snapshot.id,
                promotion: Promotion::None,
                profile: SPLIT_PROFILE_ID.to_owned(),
                suffix_tokens,
                block_tokens: BlockTokens {
                    lower: total_in,
                    upper: total_in,
                },
                reused_prefix_tokens: 50,
                restored_bytes: 0,
                timing: SnapshotTiming {
                    restore_ms: 0.1,
                    promotion_ms: 0.0,
                    inference_ms: 1.0,
                },
                readout_source: Some(sources),
                child: None,
            },
        })
    }

    async fn state_eval(
        &self,
        request: StateEvaluationRequest,
    ) -> sidepull::snapshots::deliberation::Result<StateEvaluationOutcome> {
        let mut st = self.state.lock().unwrap();
        st.state_eval_calls += 1;
        let child = if request.save_result_snapshot {
            let id = format!("snap_child_{}", st.next_child);
            st.next_child += 1;
            st.readout_snaps.insert(id.clone());
            Some(id)
        } else {
            None
        };
        Ok(StateEvaluationOutcome { child })
    }

    async fn ride(
        &self,
        _request: RiderRequest,
    ) -> sidepull::snapshots::deliberation::Result<RiderOutcome> {
        let mut st = self.state.lock().unwrap();
        st.ride_calls += 1;
        Ok(RiderOutcome {
            text: "<|turn>Candidate p2 states the cutoff.<turn|>".to_owned(),
            output_tokens: st.rider_tokens,
        })
    }

    async fn delete(&self, snapshot_id: &str) -> sidepull::snapshots::deliberation::Result<()> {
        let mut st = self.state.lock().unwrap();
        st.deleted.push(snapshot_id.to_owned());
        st.readout_snaps.remove(snapshot_id);
        Ok(())
    }
}

#[tokio::test]
async fn run_two_stage_deliberation_modes_fallback_cleanup_and_invariants() {
    let qs = rerank_questions();

    // 1. Single-pass baseline
    let backend = FakeDeliberationBackend::new();
    let mut cfg = DeliberationConfig::new("snap_ctx", 30);
    cfg.mode = DeliberationMode::SinglePass;
    let sp = run_two_stage_deliberation(&backend, &qs, &cfg)
        .await
        .unwrap();
    assert_eq!(sp.deliberation.mode, DeliberationMode::SinglePass);
    assert!(!sp.deliberation.triggered_stage2);
    assert_eq!(sp.deliberation.continuation, None);
    assert_eq!(sp.response.usage.output_tokens, 0);
    assert_eq!(sp.deliberation.decision_output_tokens, 0);
    assert_eq!(sp.deliberation.rider_generated_tokens, 0);
    assert_eq!(sp.response.answers.len(), 3);

    // 2. Discrete two-stage: consistent Stage-1 skips Stage 2 & strips auxiliary answers
    let consistent_backend = FakeDeliberationBackend::new();
    consistent_backend.state.lock().unwrap().force_consistent = true;
    let mut d2_cfg = DeliberationConfig::new("snap_ctx", 30);
    d2_cfg.mode = DeliberationMode::DiscreteTwoStage;
    let skipped = run_two_stage_deliberation(&consistent_backend, &qs, &d2_cfg)
        .await
        .unwrap();
    assert!(!skipped.deliberation.triggered_stage2);
    assert_eq!(skipped.deliberation.continuation, None);
    assert_eq!(
        skipped.deliberation.auxiliary_question_ids,
        vec![AUX_BEST_CANDIDATE_ID]
    );
    assert!(skipped.deliberation.stage2_question_ids.is_empty());
    assert!(!skipped.response.answers.contains_key(AUX_BEST_CANDIDATE_ID));
    assert!(
        !skipped
            .response
            .snapshot_usage
            .suffix_tokens
            .contains_key(AUX_BEST_CANDIDATE_ID)
    );
    assert_eq!(consistent_backend.state.lock().unwrap().state_eval_calls, 0);

    // 3. Discrete two-stage: inconsistent Stage-1 triggers Stage 2 via state_eval_child,
    //    repairs `contains_answer`, strips aux, merges tokens, and deletes child snapshot
    let d2_backend = FakeDeliberationBackend::new();
    let d2 = run_two_stage_deliberation(&d2_backend, &qs, &d2_cfg)
        .await
        .unwrap();
    assert!(d2.deliberation.triggered_stage2);
    assert_eq!(
        d2.deliberation.continuation,
        Some(ContinuationMode::StateEvalChild)
    );
    assert_eq!(d2.deliberation.stage2_question_ids, vec!["contains_answer"]);
    assert_eq!(d2.response.usage.output_tokens, 0);
    assert_eq!(d2.deliberation.rider_generated_tokens, 0);
    assert!(!d2.response.answers.contains_key(AUX_BEST_CANDIDATE_ID));
    assert_eq!(d2.response.answers["contains_answer"], noul_ans(0.95));
    // Stage 1 ran 4 questions (3 caller + 1 aux = 40), Stage 2 ran 1 question (10) -> 50
    assert_eq!(d2.response.usage.input_tokens, 50);
    assert_eq!(d2.response.snapshot_usage.block_tokens.lower, 50);
    assert_eq!(d2.response.snapshot_usage.block_tokens.upper, 50);
    let child_id = d2.deliberation.state_eval_snapshot_id.as_ref().unwrap();
    assert_eq!(
        d2_backend.state.lock().unwrap().deleted,
        vec![child_id.clone()]
    );

    // 4. Discrete two-stage with ContextInstructions avoids state_eval completely
    let ci_backend = FakeDeliberationBackend::new();
    let mut ci_cfg = d2_cfg.clone();
    ci_cfg.continuation = ContinuationMode::ContextInstructions;
    let ci = run_two_stage_deliberation(&ci_backend, &qs, &ci_cfg)
        .await
        .unwrap();
    assert!(ci.deliberation.triggered_stage2);
    assert_eq!(
        ci.deliberation.continuation,
        Some(ContinuationMode::ContextInstructions)
    );
    assert_eq!(ci.deliberation.state_eval_snapshot_id, None);
    assert_eq!(ci_backend.state.lock().unwrap().state_eval_calls, 0);
    assert_eq!(ci.response.answers["contains_answer"], noul_ans(0.95));

    // 5. Micro-Rider mode: bounded tokens, control-token sanitization, zero decision output tokens
    let mr_backend = FakeDeliberationBackend::new();
    let mut mr_cfg = DeliberationConfig::new("snap_ctx", 30);
    mr_cfg.mode = DeliberationMode::MicroRider;
    mr_cfg.rider_max_tokens = 8;
    let mr = run_two_stage_deliberation(&mr_backend, &qs, &mr_cfg)
        .await
        .unwrap();
    assert_eq!(mr.deliberation.mode, DeliberationMode::MicroRider);
    assert!(mr.deliberation.triggered_stage2);
    assert_eq!(
        mr.deliberation.continuation,
        Some(ContinuationMode::StateEvalChild)
    );
    assert_eq!(mr.response.usage.output_tokens, 0);
    assert_eq!(mr.deliberation.decision_output_tokens, 0);
    assert_eq!(mr.deliberation.rider_generated_tokens, 6);
    assert!(!mr.deliberation.deliberation_note.contains("<|turn>"));
    assert!(mr.deliberation.deliberation_note.contains("Candidate p2"));
    assert_eq!(mr_backend.state.lock().unwrap().deleted.len(), 1);

    // 6. FollowupUnsupported triggers automatic fallback to ContextInstructions and cleans up child
    let fb_backend = FakeDeliberationBackend::new();
    fb_backend.state.lock().unwrap().reject_readout_followup = true;
    let fb = run_two_stage_deliberation(&fb_backend, &qs, &mr_cfg)
        .await
        .unwrap();
    assert_eq!(
        fb.deliberation.continuation,
        Some(ContinuationMode::ContextInstructions)
    );
    assert_eq!(fb.response.answers.len(), 3);
    assert_eq!(fb_backend.state.lock().unwrap().deleted.len(), 1);

    // 7. Child snapshot is still cleaned up if Stage 2 fails with a backend error
    let err_backend = FakeDeliberationBackend::new();
    err_backend.state.lock().unwrap().fail_stage2_backend = true;
    assert!(
        run_two_stage_deliberation(&err_backend, &qs, &d2_cfg)
            .await
            .is_err()
    );
    assert_eq!(err_backend.state.lock().unwrap().deleted.len(), 1);

    // 8. Reject non-zero output_tokens on decision path and runaway rider generation
    let bad_out = FakeDeliberationBackend::new();
    bad_out.state.lock().unwrap().forged_output_tokens = 1;
    assert!(
        run_two_stage_deliberation(&bad_out, &qs, &cfg)
            .await
            .is_err()
    );

    let runaway_rider = FakeDeliberationBackend::new();
    runaway_rider.state.lock().unwrap().rider_tokens = 12;
    assert!(
        run_two_stage_deliberation(&runaway_rider, &qs, &mr_cfg)
            .await
            .is_err()
    );
}

#[tokio::test]
async fn run_two_stage_deliberation_rejects_auxiliary_key_overlap_before_backend_calls() {
    let assert_zero_backend_calls = |backend: &FakeDeliberationBackend| {
        let st = backend.state.lock().unwrap();
        assert!(st.decide_calls.is_empty(), "expected 0 decide calls");
        assert_eq!(st.state_eval_calls, 0, "expected 0 state_eval calls");
        assert_eq!(st.ride_calls, 0, "expected 0 ride calls");
        assert!(st.deleted.is_empty(), "expected 0 delete calls");
    };

    let day_unit_q = || {
        choice_q(
            json!("Report the final digit of the day."),
            &[("u1", "1"), ("u2", "2"), ("not_stated", "not stated")],
        )
    };

    let mut d2_cfg = DeliberationConfig::new("snap_ctx", 30);
    d2_cfg.mode = DeliberationMode::DiscreteTwoStage;
    let mut sp_cfg = DeliberationConfig::new("snap_ctx", 30);
    sp_cfg.mode = DeliberationMode::SinglePass;

    // 1. `_aux_day_1_15` and `_aux_day_16_31` colliding individually and together on a `day_unit` request
    for colliding_keys in [
        vec![AUX_DAY_LOW_ID],
        vec![AUX_DAY_HIGH_ID],
        vec![AUX_DAY_LOW_ID, AUX_DAY_HIGH_ID],
    ] {
        let mut qs = OrderedMap::new();
        qs.insert("day_unit".to_owned(), day_unit_q());
        for &key in &colliding_keys {
            qs.insert(key.to_owned(), noul_q(json!("Caller proposition")));
        }

        let backend = FakeDeliberationBackend::new();
        let err = run_two_stage_deliberation(&backend, &qs, &d2_cfg)
            .await
            .unwrap_err();
        assert!(
            matches!(err, DeliberationError::Invalid(_)),
            "expected Invalid error for {colliding_keys:?}, got {err:?}"
        );
        let msg = err.to_string();
        for &key in &colliding_keys {
            assert!(
                msg.contains(key),
                "expected error {msg:?} to name colliding key {key:?}"
            );
        }
        assert_zero_backend_calls(&backend);

        // Single-pass mode is unaffected and preserves the caller's Noul answers
        let sp_backend = FakeDeliberationBackend::new();
        let sp = run_two_stage_deliberation(&sp_backend, &qs, &sp_cfg)
            .await
            .unwrap();
        assert_eq!(sp.response.usage.output_tokens, 0);
        for &key in &colliding_keys {
            assert!(matches!(
                sp.response.answers.get(key),
                Some(GateAnswer::Noul(_))
            ));
        }
    }

    // 2. `_aux_best_candidate` colliding with `cand_p1` + `cand_p2`
    let mut cand_qs = OrderedMap::new();
    cand_qs.insert("cand_p1".to_owned(), noul_q(json!({"query": "Cutoff?"})));
    cand_qs.insert("cand_p2".to_owned(), noul_q(json!({"query": "Cutoff?"})));
    cand_qs.insert(
        AUX_BEST_CANDIDATE_ID.to_owned(),
        noul_q(json!("Caller proposition")),
    );

    let cand_backend = FakeDeliberationBackend::new();
    let cand_err = run_two_stage_deliberation(&cand_backend, &cand_qs, &d2_cfg)
        .await
        .unwrap_err();
    assert!(matches!(cand_err, DeliberationError::Invalid(_)));
    assert!(
        cand_err.to_string().contains(AUX_BEST_CANDIDATE_ID),
        "expected error {:?} to name {AUX_BEST_CANDIDATE_ID}",
        cand_err.to_string()
    );
    assert_zero_backend_calls(&cand_backend);

    // Single-pass succeeds for `_aux_best_candidate` and preserves Noul type
    let cand_sp_backend = FakeDeliberationBackend::new();
    let cand_sp = run_two_stage_deliberation(&cand_sp_backend, &cand_qs, &sp_cfg)
        .await
        .unwrap();
    assert!(matches!(
        cand_sp.response.answers.get(AUX_BEST_CANDIDATE_ID),
        Some(GateAnswer::Noul(_))
    ));

    // 3. Unrelated IDs (including auxiliary names belonging to a different family or general requests) succeed
    let mut general_qs = OrderedMap::new();
    general_qs.insert("q".to_owned(), noul_q(json!("General check")));
    general_qs.insert(
        AUX_DAY_LOW_ID.to_owned(),
        noul_q(json!("Not a date request")),
    );
    let general_backend = FakeDeliberationBackend::new();
    let general_res = run_two_stage_deliberation(&general_backend, &general_qs, &d2_cfg)
        .await
        .unwrap();
    assert!(matches!(
        general_res.response.answers.get(AUX_DAY_LOW_ID),
        Some(GateAnswer::Noul(_))
    ));

    let mut cross_family_qs = OrderedMap::new();
    cross_family_qs.insert("day_unit".to_owned(), day_unit_q());
    cross_family_qs.insert(
        AUX_BEST_CANDIDATE_ID.to_owned(),
        noul_q(json!("Unrelated id on date request")),
    );
    let cross_backend = FakeDeliberationBackend::new();
    let cross_res = run_two_stage_deliberation(&cross_backend, &cross_family_qs, &d2_cfg)
        .await
        .unwrap();
    assert!(matches!(
        cross_res.response.answers.get(AUX_BEST_CANDIDATE_ID),
        Some(GateAnswer::Noul(_))
    ));
    assert_eq!(cross_res.response.answers.len(), 2);
}

#[test]
fn deliberation_result_json_shape_parity_with_python() {
    let mut answers = OrderedMap::new();
    answers.insert("cand_p1".to_owned(), noul_ans(0.25));
    let mut suffix = OrderedMap::new();
    suffix.insert("cand_p1".to_owned(), 12);
    let mut sources = OrderedMap::new();
    sources.insert("cand_p1".to_owned(), SnapshotReadoutSource::Final30);

    let result = DeliberationResult {
        response: V2DecisionResponse {
            model: GEMMA.to_owned(),
            answers,
            usage: DecisionUsage {
                input_tokens: 12,
                output_tokens: 0,
            },
            snapshot_usage: SnapshotUsage {
                requested_parent: "snap_parent".to_owned(),
                effective_parent: "snap_parent".to_owned(),
                promotion: Promotion::None,
                profile: SPLIT_PROFILE_ID.to_owned(),
                suffix_tokens: suffix,
                block_tokens: BlockTokens {
                    lower: 12,
                    upper: 12,
                },
                reused_prefix_tokens: 50,
                restored_bytes: 0,
                timing: SnapshotTiming {
                    restore_ms: 0.1,
                    promotion_ms: 0.0,
                    inference_ms: 1.2,
                },
                readout_source: Some(sources),
                child: None,
            },
        },
        deliberation: DeliberationStepUsage {
            mode: DeliberationMode::DiscreteTwoStage,
            continuation: Some(ContinuationMode::StateEvalChild),
            triggered_stage2: true,
            stage1_question_ids: vec!["cand_p1".to_owned()],
            auxiliary_question_ids: vec![AUX_BEST_CANDIDATE_ID.to_owned()],
            stage2_question_ids: vec!["cand_p1".to_owned()],
            deliberation_note: "Stage-1 verification: test.".to_owned(),
            state_eval_snapshot_id: Some("snap_child".to_owned()),
            decision_output_tokens: 0,
            rider_generated_tokens: 0,
            stage1_ms: 1.0,
            state_eval_ms: 0.5,
            stage2_ms: 0.8,
            total_ms: 2.3,
        },
    };

    let expected = json!({
        "response": {
            "model": "local-gemma-unridden-v1",
            "answers": {
                "cand_p1": {
                    "type": "noul",
                    "noul": 0.25
                }
            },
            "usage": {
                "input_tokens": 12,
                "output_tokens": 0
            },
            "snapshot_usage": {
                "requested_parent": "snap_parent",
                "effective_parent": "snap_parent",
                "promotion": "none",
                "profile": "split18-30-v1",
                "suffix_tokens": {
                    "cand_p1": 12
                },
                "block_tokens": {
                    "lower": 12,
                    "upper": 12
                },
                "reused_prefix_tokens": 50,
                "restored_bytes": 0,
                "timing": {
                    "restore_ms": 0.1,
                    "promotion_ms": 0.0,
                    "inference_ms": 1.2
                },
                "readout_source": {
                    "cand_p1": "final_30"
                },
                "child": null
            }
        },
        "deliberation": {
            "mode": "discrete_two_stage",
            "continuation": "state_eval_child",
            "triggered_stage2": true,
            "stage1_question_ids": ["cand_p1"],
            "auxiliary_question_ids": ["_aux_best_candidate"],
            "stage2_question_ids": ["cand_p1"],
            "deliberation_note": "Stage-1 verification: test.",
            "state_eval_snapshot_id": "snap_child",
            "decision_output_tokens": 0,
            "rider_generated_tokens": 0,
            "stage1_ms": 1.0,
            "state_eval_ms": 0.5,
            "stage2_ms": 0.8,
            "total_ms": 2.3
        }
    });

    let serialized = result.to_json_pretty().unwrap();
    let parsed_val: Value = serde_json::from_str(&serialized).unwrap();
    assert_eq!(parsed_val, expected);
    assert_eq!(
        DeliberationResult::from_json_str(&serialized).unwrap(),
        result
    );

    // Strict validation rejects extra fields and non-zero decision_output_tokens
    let mut with_extra = parsed_val.clone();
    with_extra["deliberation"]["extra"] = json!(1);
    assert!(DeliberationResult::from_json_str(&with_extra.to_string()).is_err());

    let mut bad_tokens = parsed_val;
    bad_tokens["deliberation"]["decision_output_tokens"] = json!(1);
    assert!(DeliberationResult::from_json_str(&bad_tokens.to_string()).is_err());
}

// ---------------------------------------------------------------------------
// Part C: Served `Snapshots` boundary & live CPU worker integration
// ---------------------------------------------------------------------------

#[cfg(unix)]
#[tokio::test]
async fn served_snapshots_refuses_early_readout_and_supports_deliberation_trait() {
    use sidepull::{
        NativeConfig,
        snapshots::{SnapshotConfig, Snapshots},
    };
    use std::os::unix::fs::PermissionsExt;

    let dir = tempdir().unwrap();
    let root = dir.path();

    // 1. Verify Snapshots refuses a worker advertising early_head='tuned-lens-v1'
    let tuned_worker = root.join("tuned_worker");
    fs::write(
        &tuned_worker,
        r#"#!/usr/bin/env python3
import json, sys
def arg(name): return sys.argv[sys.argv.index(name) + 1]
print(json.dumps({
    "type": "hello",
    "protocol": "unridden-snapshot-v1",
    "profile": "split18-30-v1",
    "model_id": "local-gemma-unridden-v1",
    "model_name": "fixture",
    "model_sha256": arg("--model-sha256"),
    "runtime_sha256": arg("--runtime-sha256"),
    "labels": list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
    "label_token_ids": list(range(10, 36)),
    "context_size": int(arg("--context")),
    "batch_size": int(arg("--batch")),
    "ubatch_size": int(arg("--ubatch")),
    "threads": int(arg("--threads")),
    "n_layer": 30,
    "n_embd": 2816,
    "split_block": 18,
    "reference_context": False,
    "context_prompt_version": "unridden-gemma-context-v1",
    "generated_tokens": 0,
    "rider_mode": True,
    "early_head": "tuned-lens-v1",
    "steering_mode": True,
    "callbacks_enabled": False
}), flush=True)
"#,
    )
    .unwrap();
    fs::set_permissions(&tuned_worker, fs::Permissions::from_mode(0o700)).unwrap();

    let model = root.join("model");
    fs::write(&model, GEMMA).unwrap();
    fs::create_dir(root.join("runtime")).unwrap();
    fs::write(root.join("runtime/lib"), b"fixture").unwrap();
    let inventory = json!({"lib": sha256_bytes(b"fixture")});

    let tuned_manifest = root.join("tuned_build.json");
    fs::write(
        &tuned_manifest,
        json!({
            "schema_version": 2,
            "executable": "tuned_worker",
            "executable_sha256": sha256_bytes(&fs::read(&tuned_worker).unwrap()),
            "runtime_dir": "runtime",
            "runtime_sha256": inventory,
            "runtime_bundle_sha256": sha256_bytes(inventory.to_string().as_bytes()),
            "protocol": "unridden-snapshot-v1",
            "profiles": {"split18-30-v1": "split18-30", "full-v1": "full"},
            "generated_tokens": 0,
            "callbacks_enabled": false,
            "llama_revision": "fixture"
        })
        .to_string(),
    )
    .unwrap();

    let refused = Snapshots::start(SnapshotConfig {
        native: NativeConfig {
            manifest: tuned_manifest,
            model: model.clone(),
            model_sha256: Some(sha256_bytes(GEMMA.as_bytes())),
            log: root.join("tuned.log"),
            ..Default::default()
        },
        store: root.join("tuned_store"),
        ..Default::default()
    })
    .await;
    assert!(
        refused.is_err(),
        "served Snapshots must refuse workers advertising early_head='tuned-lens-v1'"
    );

    // 2. Verify standard snapshot worker refuses readout.completed_blocks=18 AND
    //    works end-to-end with `run_two_stage_deliberation(&snapshots, ...)`
    //    (pure Python stdlib worker so tests stay self-contained without venv)
    let std_worker_script = br#"#!/usr/bin/env python3
import hashlib, json, sys

def arg(name):
    return sys.argv[sys.argv.index(name) + 1]

def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def out(obj):
    print(json.dumps(obj), flush=True)

labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
ids = list(range(10, 36))
model_sha = arg("--model-sha256")
runtime_sha = arg("--runtime-sha256")

out({
    "type": "hello",
    "protocol": "unridden-snapshot-v1",
    "profile": "split18-30-v1",
    "model_id": "local-gemma-unridden-v1",
    "model_name": "fixture",
    "model_sha256": model_sha,
    "runtime_sha256": runtime_sha,
    "labels": labels,
    "label_token_ids": ids,
    "context_size": int(arg("--context")),
    "batch_size": int(arg("--batch")),
    "ubatch_size": int(arg("--ubatch")),
    "threads": int(arg("--threads")),
    "n_layer": 30,
    "n_embd": 2816,
    "split_block": 18,
    "reference_context": False,
    "context_prompt_version": "unridden-gemma-context-v1",
    "generated_tokens": 0,
    "rider_mode": True,
    "early_head": "none",
    "steering_mode": True,
    "callbacks_enabled": False,
})

snaps = {}
for line in sys.stdin:
    req = json.loads(line)
    op = req["type"]
    cid = req["id"]
    if op == "create":
        content = "".join(m["content"] for m in req["messages"]) + req["answer_prefix"]
        toks = max(1, len(content.split()))
        digest = sha(content)
        rows = []
        cps = req["checkpoints"]
        for b_str in sorted(cps.keys(), key=int):
            b = int(b_str)
            sid = cps[b_str]
            parent = cps.get("18") if (b == 30 and "18" in cps) else None
            snaps[sid] = {"tokens": toks, "content": content, "kind": req["freeze"]["kind"]}
            rows.append({
                "snapshot_id": sid,
                "completed_blocks": b,
                "parent": parent,
                "tokens": toks,
                "bytes": {
                    "lower_kv": 16,
                    "upper_kv": 0 if b == 18 else 16,
                    "h18": 0 if parent else 16,
                    "h30": 0 if b == 18 else 16,
                },
                "kind": req["freeze"]["kind"],
                "prompt_sha256": digest,
            })
        out({
            "type": "created",
            "id": cid,
            "prompt_sha256": digest,
            "tokens": toks,
            "snapshots": rows,
            "readout": None,
            "block_tokens": {"lower": toks, "upper": toks},
            "timing_ms": {"lower": 0.5, "upper": 0.5, "total": 1.0},
            "generated_tokens": 0,
        })
    elif op == "evaluate":
        pid = req["snapshot_id"]
        reused = snaps[pid]["tokens"]
        rows = []
        for q in req["questions"]:
            content = "".join(m["content"] for m in q["messages"]) + q["answer_prefix"]
            suffix = max(1, len(q["messages"][-1]["content"].split()))
            n = len(q["labels"])
            digest = sha(content)
            logits = [float(int(digest[i], 16) % 5) for i in range(n)]
            rows.append({
                "id": q["id"],
                "label_logits": logits,
                "label_token_ids": ids[:n],
                "allowed_label_mass": 0.9,
                "full_vocabulary_argmax": {"token_id": ids[0], "logit": max(logits)},
                "prompt_sha256": digest,
                "prompt_tokens": reused + suffix,
                "processed_tokens": suffix,
                "reused_tokens": reused,
                "cache_cleared": False,
                "evaluation_mode": "sequential",
                "batch_sequences": 1,
                "timing_ms": 0.5,
                "snapshot": {
                    "parent": pid,
                    "suffix_tokens": suffix,
                    "block_tokens": {"lower": suffix, "upper": suffix},
                    "restore": "resident",
                    "restored_bytes": 0,
                    "restore_ms": 0.0,
                    "inference_ms": 0.5,
                    "readout_source": "final_30",
                    "child": None,
                },
            })
        out({
            "type": "result",
            "id": cid,
            "model_sha256": model_sha,
            "runtime_sha256": runtime_sha,
            "generated_tokens": 0,
            "callbacks_enabled": False,
            "execution_mode": "split18-30",
            "questions": rows,
        })
    elif op == "state_eval":
        pid = req["snapshot_id"]
        reused = snaps[pid]["tokens"]
        content = "".join(m["content"] for m in req["messages"])
        suffix = max(1, len(req["messages"][-1]["content"].split()))
        digest = sha(content)
        child_row = None
        if req.get("save_as"):
            child_id = req["save_as"]
            snaps[child_id] = {"tokens": reused + suffix, "content": content, "kind": "readout"}
            child_row = {
                "snapshot_id": child_id,
                "completed_blocks": 30,
                "parent": pid,
                "tokens": reused + suffix,
                "bytes": {"lower_kv": 16, "upper_kv": 16, "h18": 16, "h30": 16},
                "kind": "readout",
                "prompt_sha256": digest,
            }
        out({
            "type": "state",
            "id": cid,
            "parent": pid,
            "suffix_tokens": suffix,
            "prompt_sha256": digest,
            "prompt_tokens": reused + suffix,
            "block_tokens": {"lower": suffix, "upper": suffix},
            "restore": "resident",
            "restored_bytes": 0,
            "restore_ms": 0.0,
            "inference_ms": 0.4,
            "timing_ms": 0.4,
            "vectors": {},
            "top_logits": [],
            "child": child_row,
            "generated_tokens": 0,
        })
    elif op == "ride":
        pid = req["snapshot_id"]
        reused = snaps[pid]["tokens"]
        content = "".join(m["content"] for m in req["messages"])
        suffix = max(1, len(req["messages"][-1]["content"].split()))
        n_gen = min(3, int(req["max_tokens"]))
        out({
            "type": "ride_result",
            "id": cid,
            "mode": "snapshot",
            "execution_mode": "split18-30",
            "text": "p2 states cutoff",
            "token_ids": list(range(100, 100 + n_gen)),
            "stop_reason": "eog",
            "prompt_sha256": sha(content),
            "prompt_tokens": reused + suffix,
            "reused_tokens": reused,
            "prefilled_tokens": suffix,
            "generated_tokens": n_gen,
            "block_tokens": {"lower": suffix + n_gen, "upper": suffix + n_gen},
            "restore": "resident",
            "restored_bytes": 0,
            "timing_ms": {"restore": 0.0, "time_to_first_token": 0.2, "decode": 0.3, "total": 0.5},
            "decode_tokens_per_second": 100.0,
            "steps": [],
        })
    elif op == "drop":
        snaps.pop(req["snapshot_id"], None)
        out({"type": "dropped", "id": cid, "snapshot_id": req["snapshot_id"], "freed_bytes": 64})
"#;
    let std_worker = root.join("worker");
    fs::write(&std_worker, std_worker_script).unwrap();
    fs::set_permissions(&std_worker, fs::Permissions::from_mode(0o700)).unwrap();
    let std_manifest = root.join("build.json");
    fs::write(
        &std_manifest,
        json!({
            "schema_version": 2,
            "executable": "worker",
            "executable_sha256": sha256_bytes(std_worker_script),
            "runtime_dir": "runtime",
            "runtime_sha256": inventory,
            "runtime_bundle_sha256": sha256_bytes(inventory.to_string().as_bytes()),
            "protocol": "unridden-snapshot-v1",
            "profiles": {"split18-30-v1": "split18-30", "full-v1": "full"},
            "generated_tokens": 0,
            "callbacks_enabled": false,
            "llama_revision": "fixture"
        })
        .to_string(),
    )
    .unwrap();

    let snapshots = Snapshots::start(SnapshotConfig {
        native: NativeConfig {
            manifest: std_manifest,
            model,
            model_sha256: Some(sha256_bytes(GEMMA.as_bytes())),
            log: root.join("std.log"),
            ..Default::default()
        },
        store: root.join("store"),
        ..Default::default()
    })
    .await
    .unwrap();

    let models = snapshots.models();
    assert_eq!(models["models"][0]["capabilities"]["early_head"], "none");
    assert_eq!(
        models["models"][0]["capabilities"]["readout_blocks"],
        json!([30])
    );

    let created = snapshots
        .create(json!({
            "model": GEMMA,
            "input": {"kind": "context", "state": "Test state text for deliberation"},
            "checkpoints": [18, 30],
            "ttl_seconds": 300
        }))
        .await
        .unwrap();
    let snap18_id = created["snapshots"][0]["id"].as_str().unwrap().to_owned();
    let snap30_id = created["snapshots"][1]["id"].as_str().unwrap().to_owned();

    // Served Snapshots refuses block-18 early readout with 422 capability_unavailable
    let early_err = snapshots
        .decide(json!({
            "model": GEMMA,
            "snapshot": {"id": snap18_id, "relationship": "followup"},
            "readout": {"completed_blocks": 18},
            "questions": {
                "q": {
                    "type": "choice",
                    "instructions": "Pick one",
                    "criteria": {"a": "alpha", "b": "beta"}
                }
            }
        }))
        .await
        .unwrap_err();
    assert_eq!(early_err.status, 422);
    assert_eq!(early_err.code, "capability_unavailable");

    // End-to-end deliberation over real `Snapshots` via `DeliberationBackend` trait
    let qs = rerank_questions();
    let mut d2_cfg = DeliberationConfig::new(&snap30_id, 30);
    d2_cfg.mode = DeliberationMode::DiscreteTwoStage;
    let d2 = run_two_stage_deliberation(&snapshots, &qs, &d2_cfg)
        .await
        .unwrap();
    assert_eq!(d2.response.usage.output_tokens, 0);
    assert_eq!(d2.deliberation.rider_generated_tokens, 0);
    assert!(!d2.response.answers.contains_key(AUX_BEST_CANDIDATE_ID));
    assert_eq!(d2.response.answers.len(), 3);

    let mut mr_cfg = DeliberationConfig::new(&snap30_id, 30);
    mr_cfg.mode = DeliberationMode::MicroRider;
    mr_cfg.rider_max_tokens = 8;
    let mr = run_two_stage_deliberation(&snapshots, &qs, &mr_cfg)
        .await
        .unwrap();
    assert_eq!(mr.response.usage.output_tokens, 0);
    assert_eq!(mr.deliberation.decision_output_tokens, 0);
    assert!(mr.deliberation.rider_generated_tokens > 0);
    assert!(mr.deliberation.rider_generated_tokens <= 8);

    snapshots.close().await;
}
