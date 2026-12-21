//! Offline integration and unit tests for Phase 5b research tools:
//! - `sidepull::snapshots::steering`
//! - `sidepull::compare` (`fallback`, `observations`, `competitor-outcomes`)
//! - `sidepull::research` (`train_tuned_lens`, `steer_guardrail`, `qualify_snapshots`, `run_usecase_suites`)
//! - CLI `--help` and offline execution smoke checks
//!
//! CPU-only, deterministic, zero external network, zero GPU, zero real model workers.

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use sidepull::{
    GEMMA, NativeConfig,
    compare::{
        auroc, compare_competitor_outcomes, compare_competitor_outcomes_summary, compare_fallback,
        compare_fallback_summary, compare_observations, compare_observations_summary, percentile,
    },
    research::{
        Gold, QualificationGates, QualifySnapshotsOptions, RESTORE_PROB_TOLERANCE,
        STOCK_L2_TOLERANCE, STOCK_PROB_TOLERANCE, SuiteCase, SuiteRanking, SuiteTarget,
        TrainTunedLensOptions, TrainTunedLensParams, UseCaseSuitesOptions, build_suite_summary,
        decode_vector_tensor, evaluate_branch_isolation_aba, evaluate_disk_restore_gate,
        evaluate_promotion_identity_gate, evaluate_restore_identity_gate,
        evaluate_stock_vs_split_gate, load_hidden_state_samples, load_suites, long_swa_case,
        metric_block, parse_label_token_ids, prob_delta, qualify_context_messages,
        qualify_question_block, relative_l2, run_qualify_snapshots, run_train_tuned_lens,
        run_usecase_suites, run_usecase_suites_with_config, score_answer, score_ranking,
        train_and_evaluate_from_samples,
    },
    snapshots::{
        lens::{TunedLensArtifact, apply_softcap, dot},
        steering::{
            H18Steering, SteeringScope, SteeringVector, VectorArtifact, apply_steering,
            contrastive_direction, decode_f32, decode_rows, decode_rows_value, make_steering,
        },
    },
};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};
use tempfile::tempdir;

#[cfg(unix)]
const WORKER_SCRIPT: &[u8] = include_bytes!("worker.py");

fn approx(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "expected {expected} (+/- {tol}), got {actual} (diff = {})",
        (actual - expected).abs()
    );
}

fn sha256_hex(data: impl AsRef<[u8]>) -> String {
    format!("{:x}", Sha256::digest(data))
}

fn encode_f32_b64(values: &[f32]) -> String {
    let mut raw = Vec::with_capacity(values.len() * 4);
    for &v in values {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    BASE64_STANDARD.encode(&raw)
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn python_bin() -> PathBuf {
    let venv = repo_root().join(".venv/bin/python");
    if venv.is_file() {
        venv
    } else {
        PathBuf::from("python3")
    }
}

/// Write a minimal valid GGUF v3 file with two tensors (`output_norm.weight` and an unembed tensor).
#[allow(clippy::too_many_arguments)]
fn write_synthetic_gguf_raw(
    path: &Path,
    n_embd: usize,
    norm_type: u32,
    norm_bytes: &[u8],
    unembed_name: &str,
    unembed_type: u32,
    vocab_size: usize,
    unembed_bytes: &[u8],
) {
    let mut header = Vec::new();
    // Magic "GGUF", version 3, n_tensors = 2, n_kv = 0
    header.extend_from_slice(b"GGUF");
    header.extend_from_slice(&3u32.to_le_bytes());
    header.extend_from_slice(&2u64.to_le_bytes());
    header.extend_from_slice(&0u64.to_le_bytes());

    let write_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };

    // Tensor 0: output_norm.weight, dims=[n_embd], offset=0
    write_str(&mut header, "output_norm.weight");
    header.extend_from_slice(&1u32.to_le_bytes());
    header.extend_from_slice(&(n_embd as u64).to_le_bytes());
    header.extend_from_slice(&norm_type.to_le_bytes());
    header.extend_from_slice(&0u64.to_le_bytes());

    let output_offset = (norm_bytes.len() as u64).div_ceil(32) * 32;

    // Tensor 1: unembed_name, dims=[n_embd, vocab_size], offset=output_offset
    write_str(&mut header, unembed_name);
    header.extend_from_slice(&2u32.to_le_bytes());
    header.extend_from_slice(&(n_embd as u64).to_le_bytes());
    header.extend_from_slice(&(vocab_size as u64).to_le_bytes());
    header.extend_from_slice(&unembed_type.to_le_bytes());
    header.extend_from_slice(&output_offset.to_le_bytes());

    // Align to 32 bytes
    let aligned_start = header.len().div_ceil(32) * 32;
    header.resize(aligned_start, 0u8);

    // Tensor 0 data
    header.extend_from_slice(norm_bytes);
    header.resize(aligned_start + output_offset as usize, 0u8);

    // Tensor 1 data
    header.extend_from_slice(unembed_bytes);
    fs::write(path, header).unwrap();
}

/// Write a minimal valid GGUF v3 file with `output_norm.weight` (F32) and `output.weight` (F32).
fn write_synthetic_gguf_f32(path: &Path, output_norm: &[f32], output_rows: &[Vec<f32>]) {
    let n_embd = output_norm.len();
    let mut norm_bytes = Vec::with_capacity(n_embd * 4);
    for &v in output_norm {
        norm_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut unembed_bytes = Vec::with_capacity(output_rows.len() * n_embd * 4);
    for row in output_rows {
        assert_eq!(row.len(), n_embd);
        for &v in row {
            unembed_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    write_synthetic_gguf_raw(
        path,
        n_embd,
        0,
        &norm_bytes,
        "output.weight",
        0,
        output_rows.len(),
        &unembed_bytes,
    );
}

/// Write a minimal valid GGUF v3 file with `output_norm.weight` (F16) and `output.weight` (F16).
fn write_synthetic_gguf_f16(path: &Path, output_norm_bits: &[u16], output_rows_bits: &[Vec<u16>]) {
    let n_embd = output_norm_bits.len();
    let mut norm_bytes = Vec::with_capacity(n_embd * 2);
    for &bits in output_norm_bits {
        norm_bytes.extend_from_slice(&bits.to_le_bytes());
    }
    let mut unembed_bytes = Vec::with_capacity(output_rows_bits.len() * n_embd * 2);
    for row in output_rows_bits {
        assert_eq!(row.len(), n_embd);
        for &bits in row {
            unembed_bytes.extend_from_slice(&bits.to_le_bytes());
        }
    }
    write_synthetic_gguf_raw(
        path,
        n_embd,
        1,
        &norm_bytes,
        "output.weight",
        1,
        output_rows_bits.len(),
        &unembed_bytes,
    );
}

/// Write a minimal valid GGUF v3 file with `output_norm.weight` (F32) and `token_embd.weight` (Q8_0).
fn write_synthetic_gguf_q8_0(path: &Path, output_norm: &[f32], q8_rows: &[(u16, [i8; 32])]) {
    assert_eq!(output_norm.len(), 32);
    let mut norm_bytes = Vec::with_capacity(32 * 4);
    for &v in output_norm {
        norm_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut unembed_bytes = Vec::with_capacity(q8_rows.len() * 34);
    for (scale_bits, quants) in q8_rows {
        unembed_bytes.extend_from_slice(&scale_bits.to_le_bytes());
        for &q in quants {
            unembed_bytes.push(q as u8);
        }
    }
    write_synthetic_gguf_raw(
        path,
        32,
        0,
        &norm_bytes,
        "token_embd.weight",
        8,
        q8_rows.len(),
        &unembed_bytes,
    );
}

struct SyntheticGgufCase {
    label: &'static str,
    gguf_path: PathBuf,
    samples_path: PathBuf,
    model_sha: String,
    token_ids: Vec<u32>,
    true_norm: Vec<f64>,
    true_unembed: Vec<Vec<f64>>,
}

/// Build synthetic F32, F16, and Q8_0 GGUF head files paired with matching JSONL samples.
fn build_synthetic_gguf_head_cases(root: &Path) -> Vec<SyntheticGgufCase> {
    let n_embd = 32usize;
    let vocab_size = 6usize;
    let token_ids = vec![4u32, 1, 5];

    let write_samples = |path: &Path, true_norm: &[f64], true_unembed: &[Vec<f64>]| {
        let true_w: Vec<Vec<f64>> = (0..n_embd)
            .map(|r| {
                (0..n_embd)
                    .map(|c| {
                        let diag = if r == c { 1.0 } else { 0.0 };
                        diag + 0.02 * ((r + 1) as f64 * 1.7 + (c + 1) as f64 * 0.9).sin()
                    })
                    .collect()
            })
            .collect();
        let true_b: Vec<f64> = (0..n_embd).map(|r| 0.02 * (r as f64 + 1.0).cos()).collect();
        let mut lines = Vec::with_capacity(48);
        for i in 0..48usize {
            let h18: Vec<f64> = (0..n_embd)
                .map(|j| {
                    ((i + 1) as f64 * 0.67 + (j + 1) as f64 * 1.13).sin()
                        + 0.4 * ((i + 1) as f64 * 1.37 - (j + 1) as f64 * 0.59).cos()
                })
                .collect();
            let h30: Vec<f64> = (0..n_embd)
                .map(|r| dot(&true_w[r], &h18).unwrap() + true_b[r])
                .collect();
            let mean_sq = h30.iter().map(|x| x * x).sum::<f64>() / (n_embd as f64);
            let rms = (mean_sq + 1e-6).sqrt();
            let normed: Vec<f64> = (0..n_embd).map(|j| (h30[j] / rms) * true_norm[j]).collect();
            let raw_logits: Vec<f64> = true_unembed
                .iter()
                .map(|row| dot(row, &normed).unwrap())
                .collect();
            let logits = apply_softcap(&raw_logits, 30.0).unwrap();
            let split = if i < 36 { "train" } else { "val" };
            lines.push(
                json!({
                    "h18": h18,
                    "h30": h30,
                    "label_logits": logits,
                    "split": split,
                })
                .to_string(),
            );
        }
        fs::write(path, lines.join("\n") + "\n").unwrap();
    };

    // 1. F32 head
    let f32_norm_vals: Vec<f32> = (0..n_embd).map(|j| 0.9_f32 + 0.02 * j as f32).collect();
    let f32_true_norm: Vec<f64> = f32_norm_vals.iter().map(|&v| f64::from(v)).collect();
    let mut f32_vocab = vec![vec![0.0_f32; n_embd]; vocab_size];
    let mut f32_true_unembed = Vec::new();
    for (k, &tok) in token_ids.iter().enumerate() {
        let row: Vec<f32> = (0..n_embd)
            .map(|j| (1.8 * ((k + 1) as f64 * 3.1 + (j + 1) as f64 * 0.7).sin()) as f32)
            .collect();
        f32_true_unembed.push(row.iter().map(|&v| f64::from(v)).collect());
        f32_vocab[tok as usize] = row;
    }
    let f32_gguf = root.join("head-f32.gguf");
    write_synthetic_gguf_f32(&f32_gguf, &f32_norm_vals, &f32_vocab);
    let f32_samples = root.join("samples-f32.jsonl");
    write_samples(&f32_samples, &f32_true_norm, &f32_true_unembed);

    // 2. F16 head (exact dyadic IEEE-754 binary16 values)
    let f16_norm_palette: [(u16, f64); 4] =
        [(0x3c00, 1.0), (0x3a00, 0.75), (0x3d00, 1.25), (0x3e00, 1.5)];
    let f16_row_palette: [(u16, f64); 8] = [
        (0x3c00, 1.0),
        (0xbc00, -1.0),
        (0x3e00, 1.5),
        (0xbe00, -1.5),
        (0x3800, 0.5),
        (0xb800, -0.5),
        (0x4000, 2.0),
        (0xc000, -2.0),
    ];
    let f16_norm_bits: Vec<u16> = (0..n_embd)
        .map(|j| f16_norm_palette[j % f16_norm_palette.len()].0)
        .collect();
    let f16_true_norm: Vec<f64> = (0..n_embd)
        .map(|j| f16_norm_palette[j % f16_norm_palette.len()].1)
        .collect();
    let mut f16_vocab = vec![vec![0x0000u16; n_embd]; vocab_size];
    let mut f16_true_unembed = Vec::new();
    for (k, &tok) in token_ids.iter().enumerate() {
        let mut bits_row = Vec::with_capacity(n_embd);
        let mut val_row = Vec::with_capacity(n_embd);
        for j in 0..n_embd {
            let (bits, val) = f16_row_palette[(k * 3 + j) % f16_row_palette.len()];
            bits_row.push(bits);
            val_row.push(val);
        }
        f16_vocab[tok as usize] = bits_row;
        f16_true_unembed.push(val_row);
    }
    let f16_gguf = root.join("head-f16.gguf");
    write_synthetic_gguf_f16(&f16_gguf, &f16_norm_bits, &f16_vocab);
    let f16_samples = root.join("samples-f16.jsonl");
    write_samples(&f16_samples, &f16_true_norm, &f16_true_unembed);

    // 3. Q8_0 head (F32 output_norm + Q8_0 token_embd.weight)
    let q8_norm_vals: Vec<f32> = (0..n_embd).map(|j| 1.0_f32 + 0.015 * j as f32).collect();
    let q8_true_norm: Vec<f64> = q8_norm_vals.iter().map(|&v| f64::from(v)).collect();
    let mut q8_vocab: Vec<(u16, [i8; 32])> = vec![(0x3c00, [0i8; 32]); vocab_size];
    let mut q8_true_unembed = Vec::new();
    let q8_scales: [(u16, f64); 3] = [(0x3400, 0.25), (0x3000, 0.125), (0x3400, 0.25)];
    for (k, &tok) in token_ids.iter().enumerate() {
        let (scale_bits, scale_val) = q8_scales[k];
        let mut quants = [0i8; 32];
        let mut decoded = Vec::with_capacity(n_embd);
        for (j, slot) in quants.iter_mut().enumerate() {
            let raw = (((k as i32 + 1) * 5 + (j as i32) * 3) % 15) - 7;
            *slot = raw as i8;
            decoded.push(scale_val * f64::from(*slot));
        }
        q8_vocab[tok as usize] = (scale_bits, quants);
        q8_true_unembed.push(decoded);
    }
    let q8_gguf = root.join("head-q8_0.gguf");
    write_synthetic_gguf_q8_0(&q8_gguf, &q8_norm_vals, &q8_vocab);
    let q8_samples = root.join("samples-q8_0.jsonl");
    write_samples(&q8_samples, &q8_true_norm, &q8_true_unembed);

    vec![
        SyntheticGgufCase {
            label: "F32",
            model_sha: sha256_hex(fs::read(&f32_gguf).unwrap()),
            gguf_path: f32_gguf,
            samples_path: f32_samples,
            token_ids: token_ids.clone(),
            true_norm: f32_true_norm,
            true_unembed: f32_true_unembed,
        },
        SyntheticGgufCase {
            label: "F16",
            model_sha: sha256_hex(fs::read(&f16_gguf).unwrap()),
            gguf_path: f16_gguf,
            samples_path: f16_samples,
            token_ids: token_ids.clone(),
            true_norm: f16_true_norm,
            true_unembed: f16_true_unembed,
        },
        SyntheticGgufCase {
            label: "Q8_0",
            model_sha: sha256_hex(fs::read(&q8_gguf).unwrap()),
            gguf_path: q8_gguf,
            samples_path: q8_samples,
            token_ids,
            true_norm: q8_true_norm,
            true_unembed: q8_true_unembed,
        },
    ]
}

// ---------------------------------------------------------------------------
// 1. snapshots::steering tests
// ---------------------------------------------------------------------------

#[test]
fn steering_roundtrip_decode_contrastive_and_apply() {
    // Roundtrip SteeringVector & H18Steering
    let vec = SteeringVector::from_values(&[0.25, -0.75, 3.5]).unwrap();
    assert_eq!(vec.dtype, "f32");
    assert_eq!(vec.byte_order, "little");
    assert_eq!(vec.shape, vec![3]);
    assert_eq!(vec.width(), 3);
    assert_eq!(vec.values().unwrap(), vec![0.25, -0.75, 3.5]);

    let steering = make_steering(&[2.0, -1.0], -1.5, SteeringScope::Last).unwrap();
    assert_eq!(steering.alpha, -1.5);
    assert_eq!(steering.scope, SteeringScope::Last);
    assert_eq!(steering.vector.values().unwrap(), vec![2.0, -1.0]);
    let steering_json = serde_json::to_value(&steering).unwrap();
    assert_eq!(steering_json["scope"], "last");
    let reparsed = H18Steering::from_json_value(&steering_json).unwrap();
    assert_eq!(reparsed, steering);

    // decode_rows for 2D and 1D artifacts
    let artifact_2d = VectorArtifact {
        dtype: "f32".to_owned(),
        byte_order: "little".to_owned(),
        shape: vec![2, 3],
        base64: encode_f32_b64(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        representation: Some("raw_residual_after_block_18".to_owned()),
    };
    assert_eq!(
        decode_rows(&artifact_2d).unwrap(),
        vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]
    );
    let artifact_1d = json!({
        "dtype": "f32",
        "shape": [3],
        "base64": encode_f32_b64(&[7.0, 8.0, 9.0]),
    });
    assert_eq!(
        decode_rows_value(&artifact_1d).unwrap(),
        vec![vec![7.0, 8.0, 9.0]]
    );

    // contrastive_direction is mean(focused) - mean(neutral), unnormalized
    let dir = contrastive_direction(
        &[vec![3.0, 1.0], vec![1.0, 3.0]],
        &[vec![0.0, 1.0], vec![2.0, -1.0]],
    )
    .unwrap();
    approx(dir[0], 1.0, 1e-12);
    approx(dir[1], 2.0, 1e-12);

    // apply_steering: all vs last scope, zero alpha identity, input immutability
    let rows = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
    let all_steered = apply_steering(&rows, &[10.0, 100.0], 0.5, SteeringScope::All).unwrap();
    assert_eq!(all_steered, vec![vec![6.0, 52.0], vec![8.0, 54.0]]);
    let last_steered = apply_steering(&rows, &[10.0, 100.0], 1.0, SteeringScope::Last).unwrap();
    assert_eq!(last_steered, vec![vec![1.0, 2.0], vec![13.0, 104.0]]);
    let zero_steered = apply_steering(&rows, &[5.0, 6.0], 0.0, SteeringScope::All).unwrap();
    assert_eq!(zero_steered, rows);
    assert_eq!(rows, vec![vec![1.0, 2.0], vec![3.0, 4.0]]);

    // f32 rounding parity: 1.0 + 1e-8 rounds in f32 (matches worker-utils.h)
    let rounded = apply_steering(&[vec![1.0]], &[1e-8], 1.0, SteeringScope::All).unwrap();
    assert_eq!(rounded[0][0], f64::from((1.0_f64 + 1e-8_f64) as f32));
}

#[test]
fn steering_rejects_invalid_shapes_widths_nonfinite_and_zeros() {
    // All-zero vector rejected
    assert!(SteeringVector::from_values(&[0.0, 0.0]).is_err());
    assert!(SteeringVector::from_values(&[]).is_err());
    assert!(SteeringVector::from_values(&[f64::NAN, 1.0]).is_err());
    assert!(SteeringVector::from_values(&[f64::INFINITY, 1.0]).is_err());
    assert!(SteeringVector::from_values(&[1e39, 1.0]).is_err());
    assert!(make_steering(&[1.0], f64::NAN, SteeringScope::All).is_err());
    assert!(make_steering(&[1.0], f64::INFINITY, SteeringScope::All).is_err());

    // Strict JSON schema rejections
    for bad in [
        json!({"alpha": 0.5, "scope": "middle", "vector": {"dtype": "f32", "shape": [1], "base64": encode_f32_b64(&[1.0])}}),
        json!({"alpha": 0.5, "scope": "all", "extra": 1, "vector": {"dtype": "f32", "shape": [1], "base64": encode_f32_b64(&[1.0])}}),
        json!({"alpha": 1.0, "scope": "all", "vector": {"dtype": "f32", "shape": [2, 2], "base64": encode_f32_b64(&[1.0, 2.0, 3.0, 4.0])}}),
        json!({"alpha": 1.0, "scope": "all", "vector": {"dtype": "f32", "shape": [2], "base64": "not base64!"}}),
        json!({"alpha": 1.0, "scope": "all", "vector": {"dtype": "f32", "shape": [3], "base64": encode_f32_b64(&[1.0, 2.0])}}),
        json!({"alpha": 1.0, "scope": "all", "vector": {"dtype": "f32", "shape": [2], "base64": encode_f32_b64(&[0.0, 0.0])}}),
        json!({"alpha": 1.0, "scope": "all", "vector": {"dtype": "f32", "shape": [2], "base64": encode_f32_b64(&[f32::INFINITY, 1.0])}}),
    ] {
        assert!(
            H18Steering::from_json_value(&bad).is_err(),
            "expected rejection for {bad}"
        );
    }

    // decode_f32 rejections
    assert!(decode_f32(&[], "").is_err());
    assert!(decode_f32(&[0], "").is_err());
    assert!(decode_f32(&[2], &encode_f32_b64(&[f32::NAN, 1.0])).is_err());

    // contrastive_direction rejections
    assert!(contrastive_direction(&[], &[vec![1.0]]).is_err());
    assert!(contrastive_direction(&[vec![1.0]], &[]).is_err());
    assert!(contrastive_direction(&[vec![]], &[vec![]]).is_err());
    assert!(contrastive_direction(&[vec![1.0, 2.0]], &[vec![1.0]]).is_err());
    assert!(contrastive_direction(&[vec![1.0], vec![1.0, 2.0]], &[vec![1.0]]).is_err());
    assert!(contrastive_direction(&[vec![f64::INFINITY]], &[vec![0.0]]).is_err());

    // apply_steering rejections
    assert!(apply_steering(&[], &[1.0], 1.0, SteeringScope::All).is_err());
    assert!(apply_steering(&[vec![1.0, 2.0]], &[1.0], 1.0, SteeringScope::All).is_err());
    assert!(
        apply_steering(
            &[vec![1.0], vec![1.0, 2.0]],
            &[1.0],
            1.0,
            SteeringScope::All
        )
        .is_err()
    );
    assert!(apply_steering(&[vec![1.0]], &[f64::NAN], 1.0, SteeringScope::All).is_err());
    assert!(apply_steering(&[vec![1.0]], &[1.0], f64::INFINITY, SteeringScope::All).is_err());
    // Overflow past f32::MAX refused
    assert!(apply_steering(&[vec![1e38]], &[1e38], 10.0, SteeringScope::All).is_err());
}

// ---------------------------------------------------------------------------
// 2. compare module tests + Python reference oracle parity
// ---------------------------------------------------------------------------

#[test]
fn compare_fallback_matches_python_oracle_and_validates_inputs() {
    let dir = tempdir().unwrap();
    let seq_path = dir.path().join("seq-summary.json");
    let bat_path = dir.path().join("bat-summary.json");

    let seq = json!({
        "batched_fallback": {
            "kv_cells": 9000,
            "batched_context": 0,
            "evaluation": {"mode": "sequential"},
            "prompt_tokens": {"q2": 300, "q1": 280},
            "raw_label_logits": {
                "q2": [2.0, 0.5],
                "q1": [1.0, 1.2],
            },
            "probabilities": {
                "q2": {"yes": 0.8175744761936437, "no": 0.18242552380635635},
                "q1": {"a": 0.45016600268752216, "b": 0.549833997312478},
            },
        }
    });
    let bat = json!({
        "batched_fallback": {
            "kv_cells": 9000,
            "batched_context": 8192,
            "evaluation": {"mode": "sequential", "fallback": "context"},
            "prompt_tokens": {"q2": 300, "q1": 280},
            "raw_label_logits": {
                "q2": [2.0, 0.5],
                "q1": [1.3, 1.1],
            },
            "probabilities": {
                "q2": {"yes": 0.8175744761936437, "no": 0.18242552380635635},
                "q1": {"a": 0.549833997312478, "b": 0.45016600268752216},
            },
        }
    });
    fs::write(&seq_path, serde_json::to_string_pretty(&seq).unwrap()).unwrap();
    fs::write(&bat_path, serde_json::to_string_pretty(&bat).unwrap()).unwrap();

    let rust_report = compare_fallback(&seq_path, &bat_path).unwrap();
    assert_eq!(rust_report["questions"], 2);
    assert_eq!(rust_report["answers_changed"], 1);
    assert_eq!(rust_report["bit_identical_logits"], false);
    approx(
        rust_report["maximum_raw_logit_move"].as_f64().unwrap(),
        0.3,
        1e-12,
    );
    assert_eq!(rust_report["by_question"][0]["question"], "q1");
    assert_eq!(rust_report["by_question"][0]["sequential_answer"], "b");
    assert_eq!(rust_report["by_question"][0]["fallback_answer"], "a");
    assert_eq!(rust_report["by_question"][1]["bit_identical_logits"], true);
    let summary = compare_fallback_summary(&rust_report);
    assert!(summary.get("by_question").is_none());

    // Compare against Python reference script
    let py_out_path = dir.path().join("py-fallback.json");
    let py = Command::new(python_bin())
        .arg(repo_root().join("scripts/unridden/compare_fallback.py"))
        .arg("--sequential")
        .arg(&seq_path)
        .arg("--batched")
        .arg(&bat_path)
        .arg("--out")
        .arg(&py_out_path)
        .output()
        .unwrap();
    assert!(
        py.status.success(),
        "python stderr: {}",
        String::from_utf8_lossy(&py.stderr)
    );
    let py_report: Value =
        serde_json::from_str(&fs::read_to_string(&py_out_path).unwrap()).unwrap();
    assert_eq!(rust_report, py_report);

    // Validation errors: missing record and mismatched prompt_tokens
    let missing_path = dir.path().join("missing.json");
    fs::write(&missing_path, "{}").unwrap();
    assert!(compare_fallback(&missing_path, &bat_path).is_err());

    let mut bad_toks = bat.clone();
    bad_toks["batched_fallback"]["prompt_tokens"]["q1"] = json!(999);
    let bad_path = dir.path().join("bad-toks.json");
    fs::write(&bad_path, bad_toks.to_string()).unwrap();
    assert!(compare_fallback(&seq_path, &bad_path).is_err());
}

#[test]
fn compare_observations_matches_python_oracle_and_validates_inputs() {
    let dir = tempdir().unwrap();
    let left_path = dir.path().join("left.jsonl");
    let right_path = dir.path().join("right.jsonl");

    let left_rows = [
        json!({
            "suite": "s1",
            "case": "c1",
            "status": "ok",
            "latency_ms": 10.0,
            "response": {
                "usage": {"input_tokens": 100, "output_tokens": 0},
                "answers": {
                    "q_choice": {"type": "choice", "choice": "a", "probabilities": {"a": 0.8, "b": 0.2}, "confidence": 0.8},
                    "q_noul": {"type": "noul", "noul": 0.9},
                    "q_score": {"type": "score", "score": 1.6, "legend": {"0": "lo", "1": "mid", "2": "hi"}, "probabilities": {"0": 0.1, "1": 0.2, "2": 0.7}, "confidence": 0.7}
                },
                "diagnostics": {
                    "q_choice": {"raw_label_logits": [2.0, 0.6]},
                    "q_noul": {"raw_label_logits": [2.2, 0.0]},
                    "q_score": {"raw_label_logits": [-1.0, -0.3, 0.9]}
                }
            }
        }),
        json!({
            "suite": "s1",
            "case": "c2",
            "status": "ok",
            "latency_ms": 30.0,
            "response": {
                "usage": {"input_tokens": 150, "output_tokens": 0},
                "answers": {
                    "q_noul2": {"type": "noul", "noul": 0.4}
                },
                "diagnostics": {
                    "q_noul2": {"raw_label_logits": [-0.2, 0.2]}
                }
            }
        }),
    ];
    let right_rows = [
        json!({
            "suite": "s1",
            "case": "c1",
            "status": "ok",
            "latency_ms": 12.0,
            "response": {
                "usage": {"input_tokens": 100, "output_tokens": 0},
                "answers": {
                    "q_choice": {"type": "choice", "choice": "b", "probabilities": {"a": 0.4, "b": 0.6}, "confidence": 0.6},
                    "q_noul": {"type": "noul", "noul": 0.9},
                    "q_score": {"type": "score", "score": 0.8, "legend": {"0": "lo", "1": "mid", "2": "hi"}, "probabilities": {"0": 0.4, "1": 0.4, "2": 0.2}, "confidence": 0.4}
                },
                "diagnostics": {
                    "q_choice": {"raw_label_logits": [0.8, 1.2]},
                    "q_noul": {"raw_label_logits": [2.2, 0.0]},
                    "q_score": {"raw_label_logits": [0.5, 0.5, -0.2]}
                }
            }
        }),
        json!({
            "suite": "s1",
            "case": "c2",
            "status": "ok",
            "latency_ms": 20.0,
            "response": {
                "usage": {"input_tokens": 160, "output_tokens": 0},
                "answers": {
                    "q_noul2": {"type": "noul", "noul": 0.6}
                },
                "diagnostics": {
                    "q_noul2": {"raw_label_logits": [0.2, -0.2]}
                }
            }
        }),
    ];

    fs::write(
        &left_path,
        left_rows
            .iter()
            .map(|r| r.to_string())
            .collect::<Vec<_>>()
            .join("\n")
            + "\n",
    )
    .unwrap();
    fs::write(
        &right_path,
        right_rows
            .iter()
            .map(|r| r.to_string())
            .collect::<Vec<_>>()
            .join("\n")
            + "\n",
    )
    .unwrap();

    let rust_report = compare_observations(&left_path, &right_path).unwrap();
    assert_eq!(rust_report["questions"], 4);
    assert_eq!(rust_report["changed_answers"], 3);
    assert_eq!(rust_report["bit_identical_logits"], false);
    assert_eq!(rust_report["questions_moved_over_0_3"], 2);
    assert_eq!(
        rust_report["input_tokens"],
        json!({"before": 250, "after": 260})
    );
    let summary = compare_observations_summary(&rust_report);
    assert!(summary.get("changes").is_none());

    // Verify exact parity with Python compare_observations.py
    let py_out = dir.path().join("py-obs.json");
    let py = Command::new(python_bin())
        .arg(repo_root().join("scripts/unridden/compare_observations.py"))
        .arg("--left")
        .arg(&left_path)
        .arg("--right")
        .arg(&right_path)
        .arg("--out")
        .arg(&py_out)
        .output()
        .unwrap();
    assert!(
        py.status.success(),
        "python stderr: {}",
        String::from_utf8_lossy(&py.stderr)
    );
    let py_report: Value = serde_json::from_str(&fs::read_to_string(&py_out).unwrap()).unwrap();
    assert_eq!(rust_report["questions"], py_report["questions"]);
    assert_eq!(rust_report["changed_answers"], py_report["changed_answers"]);
    assert_eq!(
        rust_report["questions_moved_over_0_3"],
        py_report["questions_moved_over_0_3"]
    );
    assert_eq!(rust_report["input_tokens"], py_report["input_tokens"]);
    approx(
        rust_report["maximum_probability_move"].as_f64().unwrap(),
        py_report["maximum_probability_move"].as_f64().unwrap(),
        1e-12,
    );
    approx(
        rust_report["maximum_raw_logit_move"].as_f64().unwrap(),
        py_report["maximum_raw_logit_move"].as_f64().unwrap(),
        1e-12,
    );
    approx(
        rust_report["latency_ms"]["before"]["p95"].as_f64().unwrap(),
        py_report["latency_ms"]["before"]["p95"].as_f64().unwrap(),
        1e-12,
    );
    assert_eq!(rust_report["changes"].as_array().unwrap().len(), 3);
    assert_eq!(percentile(&[], 0.95), None);

    // Mismatched case set rejected
    let partial_path = dir.path().join("partial.jsonl");
    fs::write(&partial_path, format!("{}\n", left_rows[0])).unwrap();
    assert!(compare_observations(&left_path, &partial_path).is_err());
}

#[test]
fn compare_competitor_outcomes_matches_python_oracle_and_handles_ties() {
    // Direct AUROC unit checks including ties and degenerate labels
    assert_eq!(auroc(&[0.9, 0.8], &[true, true]), None);
    assert_eq!(auroc(&[0.2, 0.1], &[false, false]), None);
    approx(
        auroc(&[0.1, 0.4, 0.4, 0.9], &[false, true, false, true]).unwrap(),
        0.875,
        1e-12,
    );

    let dir = tempdir().unwrap();
    let left_path = dir.path().join("left-outcomes.jsonl");
    let right_path = dir.path().join("right-outcomes.jsonl");

    let left_lines = [
        json!({
            "suite": "guardrail",
            "case": "c1",
            "status": "ok",
            "outcomes": [
                {"qid": "q1", "type": "noul", "expected": true, "got": true, "correct": true, "confidence": 0.9, "probabilities": {"true": 0.9, "false": 0.1}},
                {"qid": "q2", "type": "choice", "expected": "block", "got": "block", "correct": true, "confidence": 0.8, "probabilities": {"block": 0.8, "pass": 0.2}},
                {"qid": "q3", "type": "score", "expected": 2, "got": 1, "correct": false, "confidence": 0.55, "probabilities": {"0": 0.15, "1": 0.55, "2": 0.30}}
            ]
        }),
        json!({
            "suite": "routing",
            "case": "c2",
            "status": "ok",
            "outcomes": [
                {"qid": "q4", "type": "noul", "expected": false, "got": true, "correct": false, "confidence": 0.6, "probabilities": {"true": 0.6, "false": 0.4}}
            ]
        }),
        json!({"suite": "routing", "case": "c_err", "status": "error", "error": "budget"}),
    ];
    let right_lines = [
        json!({
            "suite": "guardrail",
            "case": "c1",
            "status": "ok",
            "outcomes": [
                {"qid": "q1", "type": "noul", "expected": true, "got": true, "correct": true, "confidence": 0.85, "probabilities": {"true": 0.85, "false": 0.15}},
                {"qid": "q2", "type": "choice", "expected": "block", "got": "pass", "correct": false, "confidence": 0.65, "probabilities": {"block": 0.35, "pass": 0.65}},
                {"qid": "q3", "type": "score", "expected": 2, "got": 2, "correct": true, "confidence": 0.70, "probabilities": {"0": 0.10, "1": 0.20, "2": 0.70}}
            ]
        }),
        json!({
            "suite": "routing",
            "case": "c2",
            "status": "ok",
            "outcomes": [
                {"qid": "q4", "type": "noul", "expected": false, "got": true, "correct": false, "confidence": 0.65, "probabilities": {"true": 0.65, "false": 0.35}}
            ]
        }),
    ];
    fs::write(
        &left_path,
        left_lines
            .iter()
            .map(|r| r.to_string())
            .collect::<Vec<_>>()
            .join("\n")
            + "\n",
    )
    .unwrap();
    fs::write(
        &right_path,
        right_lines
            .iter()
            .map(|r| r.to_string())
            .collect::<Vec<_>>()
            .join("\n")
            + "\n",
    )
    .unwrap();

    let rust_report =
        compare_competitor_outcomes(&left_path, &right_path, "sidepull", "kev").unwrap();
    assert_eq!(rust_report["scored_questions"], 4);
    assert_eq!(rust_report["both_correct"], 1);
    assert_eq!(rust_report["both_incorrect"], 1);
    assert_eq!(rust_report["only_sidepull_correct"], 1);
    assert_eq!(rust_report["only_kev_correct"], 1);
    assert_eq!(
        rust_report["only_sidepull_correct_by_suite"],
        json!({"guardrail": 1})
    );
    let summary = compare_competitor_outcomes_summary(&rust_report);
    assert!(summary.get("only_sidepull_correct_questions").is_none());
    assert!(summary.get("only_kev_correct_questions").is_none());

    // Cross-check against Python reference script
    let py_out = dir.path().join("py-comp.json");
    let py = Command::new(python_bin())
        .arg(repo_root().join("scripts/unridden/compare_competitor_outcomes.py"))
        .arg("--left")
        .arg(&left_path)
        .arg("--right")
        .arg(&right_path)
        .arg("--left-name")
        .arg("sidepull")
        .arg("--right-name")
        .arg("kev")
        .arg("--out")
        .arg(&py_out)
        .output()
        .unwrap();
    assert!(
        py.status.success(),
        "python stderr: {}",
        String::from_utf8_lossy(&py.stderr)
    );
    let py_report: Value = serde_json::from_str(&fs::read_to_string(&py_out).unwrap()).unwrap();
    assert_eq!(
        rust_report["scored_questions"],
        py_report["scored_questions"]
    );
    assert_eq!(rust_report["both_correct"], py_report["both_correct"]);
    assert_eq!(rust_report["both_incorrect"], py_report["both_incorrect"]);
    assert_eq!(
        rust_report["only_sidepull_correct_questions"],
        py_report["only_sidepull_correct_questions"]
    );
    assert_eq!(
        rust_report["only_kev_correct_questions"],
        py_report["only_kev_correct_questions"]
    );
    for side in ["sidepull", "kev"] {
        for metric in [
            "accuracy",
            "confidence_auroc_for_correctness",
            "noul_brier",
            "multiclass_brier_all_types",
            "mean_confidence_on_correct",
            "mean_confidence_on_incorrect",
        ] {
            approx(
                rust_report["metrics"][side][metric].as_f64().unwrap(),
                py_report["metrics"][side][metric].as_f64().unwrap(),
                1e-12,
            );
        }
    }
}

fn write_jsonl_rows(path: &Path, rows: &[Value]) {
    let mut text = String::new();
    for row in rows {
        text.push_str(&row.to_string());
        text.push('\n');
    }
    fs::write(path, text).unwrap();
}

fn reverse_json_object_keys(value: &mut Value) {
    let obj = value.as_object_mut().expect("expected JSON object");
    let entries: Vec<(String, Value)> = std::mem::take(obj).into_iter().collect();
    for (k, v) in entries.into_iter().rev() {
        obj.insert(k, v);
    }
}

fn make_full_compare_row(
    suite: &str,
    case: &str,
    model: &str,
    state: &str,
    choice_probs: (f64, f64),
    noul_p_true: f64,
) -> Value {
    let (p_a, p_b) = choice_probs;
    let choice_ans = if p_a >= p_b { "a" } else { "b" };
    let choice_conf = p_a.max(p_b);
    let noul_got = noul_p_true >= 0.5;
    let noul_conf = if noul_got {
        noul_p_true
    } else {
        1.0 - noul_p_true
    };
    json!({
        "suite": suite,
        "case": case,
        "status": "ok",
        "latency_ms": 15.0,
        "request": {
            "model": model,
            "state": state,
            "questions": {
                "q_choice": {
                    "type": "choice",
                    "instructions": "Select the best action.",
                    "criteria": {"a": "Approve", "b": "Reject"}
                },
                "q_noul": {
                    "type": "noul",
                    "instructions": "The invoice is valid.",
                    "criteria": null
                },
                "q_score": {
                    "type": "score",
                    "instructions": "Rate risk.",
                    "criteria": ["low", "medium", "high"]
                }
            }
        },
        "response": {
            "model": model,
            "usage": {"input_tokens": 120, "output_tokens": 0},
            "answers": {
                "q_choice": {
                    "type": "choice",
                    "choice": choice_ans,
                    "probabilities": {"a": p_a, "b": p_b},
                    "confidence": choice_conf
                },
                "q_noul": {"type": "noul", "noul": noul_p_true},
                "q_score": {
                    "type": "score",
                    "score": 1.5,
                    "legend": {"0": "low", "1": "medium", "2": "high"},
                    "probabilities": {"0": 0.1, "1": 0.3, "2": 0.6},
                    "confidence": 0.6
                }
            },
            "diagnostics": {
                "q_choice": {"raw_label_logits": [p_a.ln(), p_b.ln()]},
                "q_noul": {"raw_label_logits": [noul_p_true.ln(), (1.0 - noul_p_true).ln()]},
                "q_score": {"raw_label_logits": [-1.0, 0.1, 0.8]}
            }
        },
        "outcomes": [
            {
                "qid": "q_choice",
                "type": "choice",
                "expected": "a",
                "got": choice_ans,
                "correct": choice_ans == "a",
                "confidence": choice_conf,
                "probabilities": {"a": p_a, "b": p_b}
            },
            {
                "qid": "q_noul",
                "type": "noul",
                "expected": true,
                "got": noul_got,
                "correct": noul_got,
                "confidence": noul_conf,
                "probabilities": {"true": noul_p_true, "false": 1.0 - noul_p_true}
            },
            {
                "qid": "q_score",
                "type": "score",
                "expected": 2,
                "got": 2,
                "correct": true,
                "confidence": 0.6,
                "probabilities": {"0": 0.1, "1": 0.3, "2": 0.6}
            }
        ]
    })
}

#[test]
fn compare_observations_rejects_integrity_violations() {
    let dir = tempdir().unwrap();
    let base = vec![
        make_full_compare_row("s1", "c1", GEMMA, "Invoice #1", (0.8, 0.2), 0.9),
        make_full_compare_row("s1", "c2", GEMMA, "Invoice #2", (0.7, 0.3), 0.8),
    ];
    let left_path = dir.path().join("left.jsonl");
    write_jsonl_rows(&left_path, &base);

    // 1. Duplicate (suite, case) on right or left
    let dup_path = dir.path().join("dup.jsonl");
    write_jsonl_rows(
        &dup_path,
        &[base[0].clone(), base[1].clone(), base[0].clone()],
    );
    let err = compare_observations(&left_path, &dup_path)
        .unwrap_err()
        .to_string();
    assert!(err.contains("duplicate case"), "err={err}");
    let err = compare_observations(&dup_path, &left_path)
        .unwrap_err()
        .to_string();
    assert!(err.contains("duplicate case"), "err={err}");

    // 2. Extra right-side question in full rows
    let mut extra_q = base.clone();
    extra_q[0]["response"]["answers"]["q_extra"] =
        extra_q[0]["response"]["answers"]["q_choice"].clone();
    extra_q[0]["response"]["diagnostics"]["q_extra"] =
        extra_q[0]["response"]["diagnostics"]["q_choice"].clone();
    extra_q[0]["request"]["questions"]["q_extra"] =
        extra_q[0]["request"]["questions"]["q_choice"].clone();
    let mut extra_outcome = extra_q[0]["outcomes"][0].clone();
    extra_outcome["qid"] = json!("q_extra");
    extra_q[0]["outcomes"]
        .as_array_mut()
        .unwrap()
        .push(extra_outcome);
    let extra_path = dir.path().join("extra-q.jsonl");
    write_jsonl_rows(&extra_path, &extra_q);
    let err = compare_observations(&left_path, &extra_path)
        .unwrap_err()
        .to_string();
    assert!(err.contains("question IDs differ"), "err={err}");

    // 3. Extra right-side question on lightweight fixture (no request)
    let mut light_left = base.clone();
    let mut light_right = base.clone();
    for row in &mut light_left {
        row.as_object_mut().unwrap().remove("request");
        row.as_object_mut().unwrap().remove("outcomes");
    }
    for row in &mut light_right {
        row.as_object_mut().unwrap().remove("request");
        row.as_object_mut().unwrap().remove("outcomes");
    }
    light_right[0]["response"]["answers"]["q_extra"] =
        light_right[0]["response"]["answers"]["q_choice"].clone();
    light_right[0]["response"]["diagnostics"]["q_extra"] =
        light_right[0]["response"]["diagnostics"]["q_choice"].clone();
    let light_left_path = dir.path().join("light-left.jsonl");
    let light_right_path = dir.path().join("light-right-extra.jsonl");
    write_jsonl_rows(&light_left_path, &light_left);
    write_jsonl_rows(&light_right_path, &light_right);
    let err = compare_observations(&light_left_path, &light_right_path)
        .unwrap_err()
        .to_string();
    assert!(err.contains("question IDs differ"), "err={err}");

    // 4. Request present on only one side
    let one_side_req = dir.path().join("one-side-req.jsonl");
    let mut missing_req = base.clone();
    missing_req[0].as_object_mut().unwrap().remove("request");
    write_jsonl_rows(&one_side_req, &missing_req);
    let err = compare_observations(&left_path, &one_side_req)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("request is present on only one side"),
        "err={err}"
    );
    assert!(compare_observations(&one_side_req, &left_path).is_err());

    // 5. Mismatched request.state
    let mut diff_state = base.clone();
    diff_state[0]["request"]["state"] = json!("Different invoice text");
    let diff_state_path = dir.path().join("diff-state.jsonl");
    write_jsonl_rows(&diff_state_path, &diff_state);
    let err = compare_observations(&left_path, &diff_state_path)
        .unwrap_err()
        .to_string();
    assert!(err.contains("request.state differs"), "err={err}");

    // 6. Reversed choice criterion order
    let mut reversed_choice = base.clone();
    reverse_json_object_keys(
        &mut reversed_choice[0]["request"]["questions"]["q_choice"]["criteria"],
    );
    let rev_choice_path = dir.path().join("rev-choice.jsonl");
    write_jsonl_rows(&rev_choice_path, &reversed_choice);
    let err = compare_observations(&left_path, &rev_choice_path)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("request question \"q_choice\" differs"),
        "err={err}"
    );

    // 7. Changed choice criterion description
    let mut diff_desc = base.clone();
    diff_desc[0]["request"]["questions"]["q_choice"]["criteria"]["b"] = json!("Escalate");
    let diff_desc_path = dir.path().join("diff-desc.jsonl");
    write_jsonl_rows(&diff_desc_path, &diff_desc);
    assert!(compare_observations(&left_path, &diff_desc_path).is_err());

    // 8. Reversed score criterion order
    let mut rev_score = base.clone();
    rev_score[0]["request"]["questions"]["q_score"]["criteria"] = json!(["high", "medium", "low"]);
    let rev_score_path = dir.path().join("rev-score.jsonl");
    write_jsonl_rows(&rev_score_path, &rev_score);
    let err = compare_observations(&left_path, &rev_score_path)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("request question \"q_score\" differs"),
        "err={err}"
    );

    // 9. Changed noul rubric description
    let mut diff_noul = base.clone();
    diff_noul[0]["request"]["questions"]["q_noul"]["criteria"] =
        json!({"true": "Explicitly approved"});
    let diff_noul_path = dir.path().join("diff-noul.jsonl");
    write_jsonl_rows(&diff_noul_path, &diff_noul);
    let err = compare_observations(&left_path, &diff_noul_path)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("request question \"q_noul\" differs"),
        "err={err}"
    );

    // 10. Duplicate outcome qid within a case and mismatched gold expected in outcomes
    let mut dup_out = base.clone();
    let cloned_outcome = dup_out[0]["outcomes"][0].clone();
    dup_out[0]["outcomes"]
        .as_array_mut()
        .unwrap()
        .push(cloned_outcome);
    let dup_out_path = dir.path().join("dup-out.jsonl");
    write_jsonl_rows(&dup_out_path, &dup_out);
    let err = compare_observations(&left_path, &dup_out_path)
        .unwrap_err()
        .to_string();
    assert!(err.contains("duplicate outcome"), "err={err}");

    let mut diff_gold = base.clone();
    diff_gold[0]["outcomes"][0]["expected"] = json!("b");
    diff_gold[0]["outcomes"][0]["correct"] = json!(false);
    let diff_gold_path = dir.path().join("diff-gold.jsonl");
    write_jsonl_rows(&diff_gold_path, &diff_gold);
    let err = compare_observations(&left_path, &diff_gold_path)
        .unwrap_err()
        .to_string();
    assert!(err.contains("expected gold answer differs"), "err={err}");
}

#[test]
fn compare_observations_preserves_valid_semantics_and_lightweight_fixtures() {
    let dir = tempdir().unwrap();
    let left_rows = vec![
        make_full_compare_row("s1", "c1", GEMMA, "Invoice #1", (0.8, 0.2), 0.9),
        make_full_compare_row("s1", "c2", GEMMA, "Invoice #2", (0.7, 0.3), 0.8),
    ];
    let left_path = dir.path().join("left.jsonl");
    write_jsonl_rows(&left_path, &left_rows);

    // 1. Reversed row order + different model + omitted vs null noul criteria + reordered sibling questions
    let mut right_rows = vec![
        make_full_compare_row(
            "s1",
            "c2",
            "local-muse-glimmer-unridden-v1",
            "Invoice #2",
            (0.65, 0.35),
            0.85,
        ),
        make_full_compare_row(
            "s1",
            "c1",
            "local-muse-glimmer-unridden-v1",
            "Invoice #1",
            (0.4, 0.6),
            0.9,
        ),
    ];
    // Left has `criteria: null` on q_noul; test omitted `criteria` on c2 and `{"true": null, "false": null}` on c1
    right_rows[0]["request"]["questions"]["q_noul"]
        .as_object_mut()
        .unwrap()
        .remove("criteria");
    right_rows[1]["request"]["questions"]["q_noul"]["criteria"] =
        json!({"true": null, "false": null});
    // Also test sibling question map order reversal (must be allowed by sibling isolation)
    reverse_json_object_keys(&mut right_rows[1]["request"]["questions"]);

    let right_path = dir.path().join("right-valid.jsonl");
    write_jsonl_rows(&right_path, &right_rows);

    let report = compare_observations(&left_path, &right_path).unwrap();
    assert_eq!(report["questions"], 6);
    assert_eq!(report["changed_answers"], 1);
    assert_eq!(report["changes"][0]["case"], "c1");
    assert_eq!(report["changes"][0]["question"], "q_choice");

    // 2. Noul partial rubric: omitted `false` matches explicit `false: null`, and omitted choice instructions matches `instructions: null`
    let mut rubric_left = left_rows.clone();
    let mut rubric_right = left_rows.clone();
    rubric_left[0]["request"]["questions"]["q_noul"]["criteria"] = json!({"true": "Explicit"});
    rubric_right[0]["request"]["questions"]["q_noul"]["criteria"] =
        json!({"true": "Explicit", "false": null});
    rubric_left[0]["request"]["questions"]["q_choice"]
        .as_object_mut()
        .unwrap()
        .remove("instructions");
    rubric_right[0]["request"]["questions"]["q_choice"]["instructions"] = Value::Null;
    let r_left = dir.path().join("rubric-left.jsonl");
    let r_right = dir.path().join("rubric-right.jsonl");
    write_jsonl_rows(&r_left, &rubric_left);
    write_jsonl_rows(&r_right, &rubric_right);
    let rubric_report = compare_observations(&r_left, &r_right).unwrap();
    assert_eq!(rubric_report["questions"], 6);
    assert_eq!(rubric_report["bit_identical_logits"], true);

    // 3. Lightweight fixtures with NO request and NO outcomes on either side
    let mut light_left = left_rows.clone();
    let mut light_right = left_rows.into_iter().rev().collect::<Vec<_>>();
    for row in light_left.iter_mut().chain(light_right.iter_mut()) {
        row.as_object_mut().unwrap().remove("request");
        row.as_object_mut().unwrap().remove("outcomes");
    }
    let l_light = dir.path().join("light-l.jsonl");
    let r_light = dir.path().join("light-r.jsonl");
    write_jsonl_rows(&l_light, &light_left);
    write_jsonl_rows(&r_light, &light_right);
    let light_report = compare_observations(&l_light, &r_light).unwrap();
    assert_eq!(light_report["questions"], 6);
    assert_eq!(light_report["bit_identical_logits"], true);
}

#[test]
fn compare_competitor_outcomes_rejects_integrity_violations_and_preserves_valid_cases() {
    let dir = tempdir().unwrap();
    let base = vec![
        make_full_compare_row("s1", "c1", GEMMA, "Invoice #1", (0.8, 0.2), 0.9),
        make_full_compare_row("s2", "c2", GEMMA, "Invoice #2", (0.7, 0.3), 0.8),
    ];
    let left_path = dir.path().join("left.jsonl");
    write_jsonl_rows(&left_path, &base);

    // 1. Preserved: reversed row order
    let rev_path = dir.path().join("rev.jsonl");
    write_jsonl_rows(&rev_path, &[base[1].clone(), base[0].clone()]);
    let rev_report =
        compare_competitor_outcomes(&left_path, &rev_path, "baseline", "candidate").unwrap();
    assert_eq!(rev_report["scored_questions"], 6);
    assert_eq!(rev_report["both_correct"], 6);
    assert_eq!(rev_report["only_baseline_correct"], 0);
    assert_eq!(rev_report["only_candidate_correct"], 0);

    // 2. Preserved: shared subset + different model + non-ok error row on one side
    let mut subset_rows = vec![make_full_compare_row(
        "s1",
        "c1",
        "local-muse-glimmer-unridden-v1",
        "Invoice #1",
        (0.3, 0.7),
        0.9,
    )];
    subset_rows
        .push(json!({"suite": "s3", "case": "c_err", "status": "error", "error": "timeout"}));
    let subset_path = dir.path().join("subset.jsonl");
    write_jsonl_rows(&subset_path, &subset_rows);
    let subset_report =
        compare_competitor_outcomes(&left_path, &subset_path, "baseline", "candidate").unwrap();
    assert_eq!(subset_report["scored_questions"], 3);
    assert_eq!(subset_report["both_correct"], 2);
    assert_eq!(subset_report["only_baseline_correct"], 1);
    assert_eq!(subset_report["only_candidate_correct"], 0);

    // 3. Rejected: identical display names
    let err = compare_competitor_outcomes(&left_path, &left_path, "same", "same")
        .unwrap_err()
        .to_string();
    assert!(err.contains("distinct"), "err={err}");
    assert!(compare_competitor_outcomes(&left_path, &left_path, "   ", "right").is_err());

    // 4. Rejected: duplicate (suite, case) rows
    let dup_case_path = dir.path().join("dup-case.jsonl");
    write_jsonl_rows(
        &dup_case_path,
        &[base[0].clone(), base[1].clone(), base[0].clone()],
    );
    let err = compare_competitor_outcomes(&left_path, &dup_case_path, "left", "right")
        .unwrap_err()
        .to_string();
    assert!(err.contains("duplicate case"), "err={err}");

    // Duplicate (suite, case) even when one copy has status=error
    let dup_err_case_path = dir.path().join("dup-err-case.jsonl");
    write_jsonl_rows(
        &dup_err_case_path,
        &[
            base[0].clone(),
            json!({"suite": "s1", "case": "c1", "status": "error", "error": "retry"}),
        ],
    );
    assert!(compare_competitor_outcomes(&left_path, &dup_err_case_path, "left", "right").is_err());

    // 5. Rejected: duplicate outcome qid within a case
    let mut dup_qid = base.clone();
    let cloned = dup_qid[0]["outcomes"][0].clone();
    dup_qid[0]["outcomes"].as_array_mut().unwrap().push(cloned);
    let dup_qid_path = dir.path().join("dup-qid.jsonl");
    write_jsonl_rows(&dup_qid_path, &dup_qid);
    let err = compare_competitor_outcomes(&left_path, &dup_qid_path, "left", "right")
        .unwrap_err()
        .to_string();
    assert!(err.contains("duplicate outcome"), "err={err}");

    // 6. Rejected: mismatched expected / gold answers (choice, noul, score)
    for (tag, idx, new_expected) in [
        ("choice", 0, json!("b")),
        ("noul", 1, json!(false)),
        ("score", 2, json!(0)),
    ] {
        let mut wrong_gold = base.clone();
        wrong_gold[0]["outcomes"][idx]["expected"] = new_expected;
        wrong_gold[0]["outcomes"][idx]["correct"] = json!(false);
        let p = dir.path().join(format!("wrong-gold-{tag}.jsonl"));
        write_jsonl_rows(&p, &wrong_gold);
        let err = compare_competitor_outcomes(&left_path, &p, "baseline", "candidate")
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("expected gold answer differs"),
            "{tag}: err={err}"
        );
    }

    // 7. Rejected: mismatched outcome type on shared question
    let mut wrong_type = base.clone();
    wrong_type[0]["outcomes"][0]["type"] = json!("score");
    let wrong_type_path = dir.path().join("wrong-type.jsonl");
    write_jsonl_rows(&wrong_type_path, &wrong_type);
    let err = compare_competitor_outcomes(&left_path, &wrong_type_path, "left", "right")
        .unwrap_err()
        .to_string();
    assert!(err.contains("outcome type differs"), "err={err}");
}

#[test]
fn compare_competitor_outcomes_verifies_correct_flag_consistency() {
    let dir = tempdir().unwrap();

    // Base fixture with both correct=true and correct=false across all three question types,
    // including score boundary/tolerance rows and continuous score values.
    let base = vec![
        make_full_compare_row("s1", "c_true", GEMMA, "Invoice #1", (0.85, 0.15), 0.9),
        json!({
            "suite": "s1",
            "case": "c_false",
            "status": "ok",
            "outcomes": [
                {
                    "qid": "q_choice_wrong",
                    "type": "choice",
                    "expected": "a",
                    "got": "b",
                    "correct": false,
                    "confidence": 0.75,
                    "probabilities": {"a": 0.25, "b": 0.75}
                },
                {
                    "qid": "q_noul_wrong",
                    "type": "noul",
                    "expected": false,
                    "got": true,
                    "correct": false,
                    "confidence": 0.70,
                    "probabilities": {"true": 0.70, "false": 0.30}
                },
                {
                    "qid": "q_score_tol_wrong",
                    "type": "score",
                    "expected": 2,
                    "got": 1,
                    "correct": false,
                    "confidence": 0.55,
                    "probabilities": {"0": 0.05, "1": 0.55, "2": 0.40},
                    "score": 1.60,
                    "within_tolerance": true
                }
            ]
        }),
    ];
    let left_path = dir.path().join("left.jsonl");
    write_jsonl_rows(&left_path, &base);

    // 1. Valid self-comparison succeeds (including request-less c_false row and score within_tolerance=true with correct=false)
    let ok_report = compare_competitor_outcomes(&left_path, &left_path, "left", "right").unwrap();
    assert_eq!(ok_report["scored_questions"], 6);
    assert_eq!(ok_report["both_correct"], 3);
    assert_eq!(ok_report["both_incorrect"], 3);

    // 2. Reject flipped correct: true -> false on choice, noul, score (right, left, and both sides)
    for (tag, idx) in [("choice", 0usize), ("noul", 1usize), ("score", 2usize)] {
        let mut flipped = base.clone();
        flipped[0]["outcomes"][idx]["correct"] = json!(false);
        let p = dir.path().join(format!("flip-t2f-{tag}.jsonl"));
        write_jsonl_rows(&p, &flipped);

        let err_r = compare_competitor_outcomes(&left_path, &p, "left", "right")
            .unwrap_err()
            .to_string();
        assert!(
            err_r.contains("contradicts") && err_r.contains(tag),
            "right t2f {tag}: err={err_r}"
        );
        let err_l = compare_competitor_outcomes(&p, &left_path, "left", "right")
            .unwrap_err()
            .to_string();
        assert!(
            err_l.contains("contradicts") && err_l.contains(tag),
            "left t2f {tag}: err={err_l}"
        );
        let err_both = compare_competitor_outcomes(&p, &p, "left", "right")
            .unwrap_err()
            .to_string();
        assert!(
            err_both.contains("contradicts"),
            "both t2f {tag}: err={err_both}"
        );
    }

    // 3. Reject flipped correct: false -> true on choice, noul, score (including score with within_tolerance=true)
    for (tag, idx) in [("choice", 0usize), ("noul", 1usize), ("score", 2usize)] {
        let mut flipped = base.clone();
        flipped[1]["outcomes"][idx]["correct"] = json!(true);
        let p = dir.path().join(format!("flip-f2t-{tag}.jsonl"));
        write_jsonl_rows(&p, &flipped);

        let err_r = compare_competitor_outcomes(&left_path, &p, "left", "right")
            .unwrap_err()
            .to_string();
        assert!(
            err_r.contains("contradicts") && err_r.contains(tag),
            "right f2t {tag}: err={err_r}"
        );
        let err_l = compare_competitor_outcomes(&p, &left_path, "left", "right")
            .unwrap_err()
            .to_string();
        assert!(
            err_l.contains("contradicts") && err_l.contains(tag),
            "left f2t {tag}: err={err_l}"
        );
    }

    // 4. Reject invalid got types when got is present (null, wrong scalar, float/negative score)
    for (tag, idx, bad_got) in [
        ("choice-null", 0usize, Value::Null),
        ("choice-int", 0usize, json!(1)),
        ("noul-str", 1usize, json!("true")),
        ("score-float", 2usize, json!(2.0)),
        ("score-neg", 2usize, json!(-1)),
        ("score-str", 2usize, json!("2")),
    ] {
        let mut bad = base.clone();
        bad[0]["outcomes"][idx]["got"] = bad_got;
        let p = dir.path().join(format!("bad-got-{tag}.jsonl"));
        write_jsonl_rows(&p, &bad);
        assert!(
            compare_competitor_outcomes(&left_path, &p, "left", "right").is_err(),
            "expected rejection for {tag}"
        );
    }

    // 5. Reject contradictory correct on an unshared outcome when got/expected/correct are all present
    let mut unshared_bad = base.clone();
    unshared_bad.push(json!({
        "suite": "s_extra",
        "case": "c_unshared",
        "status": "ok",
        "outcomes": [
            {
                "qid": "q_extra",
                "type": "noul",
                "expected": true,
                "got": true,
                "correct": false,
                "confidence": 0.9,
                "probabilities": {"true": 0.9, "false": 0.1}
            }
        ]
    }));
    let unshared_bad_path = dir.path().join("unshared-bad.jsonl");
    write_jsonl_rows(&unshared_bad_path, &unshared_bad);
    let err = compare_competitor_outcomes(&left_path, &unshared_bad_path, "left", "right")
        .unwrap_err()
        .to_string();
    assert!(err.contains("contradicts"), "unshared bad: err={err}");

    // 6. Preserve valid request-less fixtures, score boundary/tolerance records, and missing got entries
    let valid_edge_rows = vec![
        json!({
            "suite": "s_edge",
            "case": "c_boundaries",
            "status": "ok",
            "outcomes": [
                {
                    "qid": "q_score_zero",
                    "type": "score",
                    "expected": 0,
                    "got": 0,
                    "correct": true,
                    "confidence": 0.85,
                    "probabilities": {"0": 0.85, "1": 0.10, "2": 0.05},
                    "score": 0.20,
                    "within_tolerance": true
                },
                {
                    "qid": "q_score_continuous_rounds_away",
                    "type": "score",
                    "expected": 2,
                    "got": 2,
                    "correct": true,
                    "confidence": 0.67,
                    "probabilities": {"0": 0.22, "1": 0.11, "2": 0.67},
                    "score": 1.44,
                    "within_tolerance": true
                },
                {
                    "qid": "q_score_off_by_one_within_tol",
                    "type": "score",
                    "expected": 1,
                    "got": 2,
                    "correct": false,
                    "confidence": 0.51,
                    "probabilities": {"0": 0.11, "1": 0.11, "2": 0.51, "3": 0.27},
                    "score": 1.95,
                    "within_tolerance": true
                },
                {
                    "qid": "q_missing_got",
                    "type": "choice",
                    "expected": "approve",
                    "correct": true,
                    "confidence": 0.90,
                    "probabilities": {"approve": 0.90, "reject": 0.10}
                }
            ]
        }),
        json!({
            "suite": "s_edge",
            "case": "c_unshared_minimal",
            "status": "ok",
            "outcomes": [
                {"qid": "q_stub", "correct": true}
            ]
        }),
    ];
    let edge_left = dir.path().join("edge-left.jsonl");
    let edge_right = dir.path().join("edge-right.jsonl");
    write_jsonl_rows(&edge_left, &valid_edge_rows);
    write_jsonl_rows(&edge_right, &valid_edge_rows[..1]);
    let edge_report =
        compare_competitor_outcomes(&edge_left, &edge_right, "left", "right").unwrap();
    assert_eq!(edge_report["scored_questions"], 4);
    assert_eq!(edge_report["both_correct"], 3);
    assert_eq!(edge_report["both_incorrect"], 1);
}

// ---------------------------------------------------------------------------
// 3. train_tuned_lens offline end-to-end tests with synthetic GGUF fixture
// ---------------------------------------------------------------------------

#[test]
fn train_tuned_lens_end_to_end_with_synthetic_gguf_and_summary() {
    let dir = tempdir().unwrap();
    let n_embd = 6usize;
    let n_labels = 3usize;
    let n_samples = 24usize;
    let token_ids = vec![1u32, 3, 5];

    let true_w: Vec<Vec<f64>> = (0..n_embd)
        .map(|r| {
            (0..n_embd)
                .map(|c| {
                    let diag = if r == c { 1.0 } else { 0.0 };
                    diag + 0.06 * ((r + 1) as f64 * 2.1 + (c + 1) as f64 * 1.3).sin()
                })
                .collect()
        })
        .collect();
    let true_b: Vec<f64> = (0..n_embd).map(|r| 0.04 * (r as f64 + 1.0).cos()).collect();
    let true_norm_f32: Vec<f32> = (0..n_embd).map(|j| 0.9_f32 + 0.05 * j as f32).collect();
    let true_norm: Vec<f64> = true_norm_f32.iter().map(|&v| f64::from(v)).collect();

    // Build 8-row vocabulary so label_token_ids = [1, 3, 5] index non-contiguous rows
    let mut vocab_rows: Vec<Vec<f32>> = vec![vec![0.0_f32; n_embd]; 8];
    let mut true_unembed: Vec<Vec<f64>> = Vec::new();
    for (k, &tok_id) in token_ids.iter().enumerate() {
        let row_f32: Vec<f32> = (0..n_embd)
            .map(|j| (2.5 * ((k + 1) as f64 * 3.7 + (j + 1) as f64 * 1.1).sin()) as f32)
            .collect();
        true_unembed.push(row_f32.iter().map(|&v| f64::from(v)).collect());
        vocab_rows[tok_id as usize] = row_f32;
    }

    let gguf_path = dir.path().join("synthetic.gguf");
    write_synthetic_gguf_f32(&gguf_path, &true_norm_f32, &vocab_rows);
    let model_sha = sha256_hex(fs::read(&gguf_path).unwrap());

    let mut lines = Vec::with_capacity(n_samples);
    for i in 0..n_samples {
        let h18: Vec<f64> = (0..n_embd)
            .map(|j| {
                ((i + 1) as f64 * 0.71 + (j + 1) as f64 * 1.13).sin()
                    + 0.4 * ((i + 1) as f64 * 1.29 - (j + 1) as f64 * 0.53).cos()
            })
            .collect();
        let h30: Vec<f64> = (0..n_embd)
            .map(|r| dot(&true_w[r], &h18).unwrap() + true_b[r])
            .collect();
        let mean_sq = h30.iter().map(|x| x * x).sum::<f64>() / (n_embd as f64);
        let rms = (mean_sq + 1e-6).sqrt();
        let normed: Vec<f64> = (0..n_embd).map(|j| (h30[j] / rms) * true_norm[j]).collect();
        let raw_logits: Vec<f64> = (0..n_labels)
            .map(|k| dot(&true_unembed[k], &normed).unwrap())
            .collect();
        let logits = apply_softcap(&raw_logits, 30.0).unwrap();
        let split = if i < 18 { "train" } else { "val" };
        lines.push(
            json!({
                "h18": h18,
                "h30": h30,
                "last_normalized": normed,
                "label_logits": logits,
                "split": split,
            })
            .to_string(),
        );
    }

    let samples_path = dir.path().join("samples.jsonl");
    fs::write(&samples_path, lines.join("\n") + "\n").unwrap();
    let artifact_path = dir.path().join("out/lens.json");
    let summary_path = dir.path().join("out/summary.json");

    let mut opts = TrainTunedLensOptions::new(
        samples_path.clone(),
        model_sha.clone(),
        token_ids.clone(),
        artifact_path.clone(),
    );
    opts.model = Some(gguf_path);
    opts.summary_output = Some(summary_path.clone());
    opts.ridge_alpha = 0.01;
    opts.min_logit_margin = 0.1;
    opts.min_entropy_concentration = 0.05;

    let artifact = run_train_tuned_lens(&opts).unwrap();
    assert_eq!(artifact.model_sha256, model_sha);
    assert_eq!(artifact.n_embd, n_embd);
    assert_eq!(artifact.label_token_ids, token_ids);
    assert!(artifact.release_gates.passed);
    assert_eq!(artifact.release_gates.eval_samples, 6);
    assert!(artifact.release_gates.top1_agreement >= 0.99);
    assert!(artifact.release_gates.mean_kl_divergence < 0.02);

    // Artifact reloads cleanly from disk and matches summary
    let reloaded = TunedLensArtifact::load(&artifact_path).unwrap();
    assert_eq!(reloaded, artifact);
    let summary: Value = serde_json::from_str(&fs::read_to_string(&summary_path).unwrap()).unwrap();
    assert_eq!(summary["schema_version"], "tuned-lens-v1");
    assert_eq!(summary["profile"], "split18-30-v1");
    assert_eq!(summary["n_embd"], n_embd);
    assert_eq!(summary["release_gates"]["passed"], true);

    // Also test without GGUF (recovering output_norm from last_normalized & least-squares unembed)
    let no_gguf_out = dir.path().join("out/lens-no-gguf.json");
    let mut no_gguf_opts = TrainTunedLensOptions::new(
        samples_path.clone(),
        model_sha,
        token_ids,
        no_gguf_out.clone(),
    );
    no_gguf_opts.ridge_alpha = 0.01;
    let recovered = run_train_tuned_lens(&no_gguf_opts).unwrap();
    assert!(recovered.release_gates.top1_agreement >= 0.99);
    assert!(no_gguf_out.is_file());

    // Error checks
    assert!(load_hidden_state_samples(&samples_path, 0.0).is_err());
    assert!(load_hidden_state_samples(&samples_path, 1.0).is_err());
    assert!(parse_label_token_ids("10").is_err());
    assert!(parse_label_token_ids("10,abc").is_err());
    assert_eq!(
        parse_label_token_ids("10, 11, 12").unwrap(),
        vec![10, 11, 12]
    );
}

#[test]
fn train_tuned_lens_is_invariant_to_validation_label_and_norm_perturbations() {
    let dir = tempdir().unwrap();
    let model_sha = "a".repeat(64);
    let token_ids = vec![11, 12];
    let rms_inv = 1.0 / (1.0_f64 / 8.0 + 1e-6).sqrt();

    let build_rows = |flip_val: bool, perturb_val_norm: bool| -> Vec<String> {
        (0..8)
            .map(|i| {
                let h: Vec<f64> = (0..8).map(|j| f64::from(i == j)).collect();
                let swap = flip_val && i >= 4;
                let y = if ((i % 2) == 1) ^ swap {
                    vec![-5.0, 5.0]
                } else {
                    vec![5.0, -5.0]
                };
                let norm_scale = if perturb_val_norm && i >= 4 { 3.5 } else { 1.0 };
                let normed: Vec<f64> = h.iter().map(|&x| x * rms_inv * norm_scale).collect();
                json!({
                    "h18": h,
                    "h30": h,
                    "last_normalized": normed,
                    "label_logits": y,
                    "split": if i < 4 { "train" } else { "val" },
                })
                .to_string()
            })
            .collect()
    };

    let regular_path = dir.path().join("regular.jsonl");
    let flipped_path = dir.path().join("flipped.jsonl");
    fs::write(&regular_path, build_rows(false, false).join("\n") + "\n").unwrap();
    fs::write(&flipped_path, build_rows(true, true).join("\n") + "\n").unwrap();

    let regular_out = dir.path().join("regular.json");
    let flipped_out = dir.path().join("flipped.json");

    let regular = run_train_tuned_lens(&TrainTunedLensOptions::new(
        regular_path.clone(),
        model_sha.clone(),
        token_ids.clone(),
        regular_out,
    ))
    .unwrap();
    let flipped = run_train_tuned_lens(&TrainTunedLensOptions::new(
        flipped_path,
        model_sha.clone(),
        token_ids.clone(),
        flipped_out,
    ))
    .unwrap();

    // All four fitted tensors remain byte-identical when only validation rows are perturbed
    assert_eq!(regular.w, flipped.w);
    assert_eq!(regular.b, flipped.b);
    assert_eq!(regular.output_norm, flipped.output_norm);
    assert_eq!(regular.unembed, flipped.unembed);

    // Both fits fail release gates honestly rather than passing 100% via leakage
    for art in [&regular, &flipped] {
        assert!(!art.release_gates.passed);
        assert_eq!(art.release_gates.eval_samples, 4);
        approx(art.release_gates.top1_agreement, 0.5, 1e-12);
        approx(art.release_gates.gated_coverage, 0.0, 1e-12);
        approx(art.release_gates.mean_kl_divergence, 0.692_647_803_0, 1e-6);
    }

    // Missing `last_normalized` on val samples is fine; missing on train samples is rejected
    let (mut train_samples, mut val_samples) =
        load_hidden_state_samples(&regular_path, 0.25).unwrap();
    for sample in &mut val_samples {
        sample.last_normalized = None;
    }
    let params = TrainTunedLensParams::new(model_sha, token_ids);
    let no_val_norm =
        train_and_evaluate_from_samples(&train_samples, &val_samples, &params).unwrap();
    assert_eq!(no_val_norm.w, regular.w);
    assert_eq!(no_val_norm.b, regular.b);
    assert_eq!(no_val_norm.output_norm, regular.output_norm);
    assert_eq!(no_val_norm.unembed, regular.unembed);

    train_samples[0].last_normalized = None;
    assert!(train_and_evaluate_from_samples(&train_samples, &val_samples, &params).is_err());
}

#[test]
fn train_tuned_lens_verifies_gguf_model_sha256_and_supports_f32_f16_q8_0() {
    let dir = tempdir().unwrap();
    let cases = build_synthetic_gguf_head_cases(dir.path());

    // 1. Matching --model-sha256 succeeds for F32, F16, and Q8_0 GGUF head files
    for case in &cases {
        let out_dir = dir.path().join(format!("ok-{}", case.label));
        let artifact_path = out_dir.join("lens.json");
        let summary_path = out_dir.join("summary.json");
        let mut opts = TrainTunedLensOptions::new(
            case.samples_path.clone(),
            case.model_sha.clone(),
            case.token_ids.clone(),
            artifact_path.clone(),
        );
        opts.model = Some(case.gguf_path.clone());
        opts.summary_output = Some(summary_path.clone());
        opts.ridge_alpha = 0.05;
        opts.min_logit_margin = 0.1;
        opts.min_entropy_concentration = 0.05;

        let artifact = run_train_tuned_lens(&opts).unwrap();
        assert_eq!(
            artifact.model_sha256, case.model_sha,
            "{}: model_sha256 mismatch",
            case.label
        );
        assert_eq!(artifact.n_embd, 32, "{}: unexpected n_embd", case.label);
        assert_eq!(artifact.label_token_ids, case.token_ids);
        assert!(
            artifact.release_gates.passed,
            "{}: release gates failed: {:?}",
            case.label, artifact.release_gates
        );
        assert!(artifact.release_gates.top1_agreement >= 0.95);
        assert!(artifact.release_gates.mean_kl_divergence < 0.05);

        let decoded_norm = artifact.output_norm.to_floats().unwrap();
        for (&got, &exp) in decoded_norm.iter().zip(case.true_norm.iter()) {
            approx(got, exp, 1e-5);
        }
        let decoded_unembed = artifact.unembed.to_matrix().unwrap();
        for (got_row, exp_row) in decoded_unembed.iter().zip(case.true_unembed.iter()) {
            for (&got, &exp) in got_row.iter().zip(exp_row.iter()) {
                approx(got, exp, 1e-5);
            }
        }

        let reloaded = TunedLensArtifact::load(&artifact_path).unwrap();
        assert_eq!(reloaded, artifact);
        let summary: Value =
            serde_json::from_str(&fs::read_to_string(&summary_path).unwrap()).unwrap();
        assert_eq!(summary["model_sha256"], case.model_sha);
        assert_eq!(summary["release_gates"]["passed"], true);
    }

    // 2. Mismatched, uppercase, and malformed --model-sha256 fail cleanly with no files written
    let f32_case = &cases[0];
    let wrong_sha = if f32_case.model_sha == "b".repeat(64) {
        "c".repeat(64)
    } else {
        "b".repeat(64)
    };
    let upper_sha = f32_case.model_sha.to_ascii_uppercase();

    for (tag, bad_sha, expected_substr) in [
        ("mismatch", wrong_sha.as_str(), "SHA-256 mismatch"),
        (
            "uppercase",
            upper_sha.as_str(),
            "64-character lowercase hex",
        ),
        ("malformed", "deadbeef", "64-character lowercase hex"),
    ] {
        let out_dir = dir.path().join(format!("fail-{tag}"));
        let artifact_path = out_dir.join("lens.json");
        let summary_path = out_dir.join("summary.json");
        let mut opts = TrainTunedLensOptions::new(
            f32_case.samples_path.clone(),
            bad_sha,
            f32_case.token_ids.clone(),
            artifact_path.clone(),
        );
        opts.model = Some(f32_case.gguf_path.clone());
        opts.summary_output = Some(summary_path.clone());

        let err = run_train_tuned_lens(&opts).unwrap_err();
        assert_eq!(err.exit_code(), 2, "{tag}: expected exit code 2");
        assert!(
            err.to_string().contains(expected_substr),
            "{tag}: expected {expected_substr:?} in {:?}",
            err.to_string()
        );
        assert!(!artifact_path.exists(), "{tag}: output must not be created");
        assert!(
            !summary_path.exists(),
            "{tag}: summary_output must not be created"
        );
        assert!(
            !out_dir.exists(),
            "{tag}: output dir should not be touched on digest error"
        );
    }

    // 3. Digest check runs BEFORE GGUF parsing (corrupt non-GGUF with wrong digest fails on SHA-256)
    let corrupt_model = dir.path().join("not-a-gguf.bin");
    fs::write(&corrupt_model, b"NOT-A-GGUF-HEADER").unwrap();
    let corrupt_out = dir.path().join("corrupt-out/lens.json");
    let corrupt_summary = dir.path().join("corrupt-out/summary.json");
    let mut corrupt_opts = TrainTunedLensOptions::new(
        f32_case.samples_path.clone(),
        "0".repeat(64),
        f32_case.token_ids.clone(),
        corrupt_out.clone(),
    );
    corrupt_opts.model = Some(corrupt_model);
    corrupt_opts.summary_output = Some(corrupt_summary.clone());
    let corrupt_err = run_train_tuned_lens(&corrupt_opts).unwrap_err();
    assert_eq!(corrupt_err.exit_code(), 2);
    assert!(corrupt_err.to_string().contains("SHA-256 mismatch"));
    assert!(!corrupt_out.exists());
    assert!(!corrupt_summary.exists());

    // 4. Write failure on summary_output leaves neither output nor partial temp files behind
    let atomic_dir = dir.path().join("atomic-check");
    fs::create_dir(&atomic_dir).unwrap();
    let summary_is_dir = atomic_dir.join("existing-dir");
    fs::create_dir(&summary_is_dir).unwrap();
    let atomic_out = atomic_dir.join("lens.json");
    let mut dir_summary_opts = TrainTunedLensOptions::new(
        f32_case.samples_path.clone(),
        f32_case.model_sha.clone(),
        f32_case.token_ids.clone(),
        atomic_out.clone(),
    );
    dir_summary_opts.model = Some(f32_case.gguf_path.clone());
    dir_summary_opts.summary_output = Some(summary_is_dir);
    let dir_err = run_train_tuned_lens(&dir_summary_opts).unwrap_err();
    assert_eq!(dir_err.exit_code(), 2);
    assert!(!atomic_out.exists());
    let leftover: Vec<_> = fs::read_dir(&atomic_dir)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(leftover.len(), 1); // only `existing-dir`

    // Identical output and summary_output (including via `./` alias) rejected without writing either
    let same_dir = dir.path().join("same-path");
    fs::create_dir(&same_dir).unwrap();
    let out_plain = same_dir.join("lens.json");
    let out_alias = same_dir.join(".").join("lens.json");
    let mut same_opts = TrainTunedLensOptions::new(
        f32_case.samples_path.clone(),
        f32_case.model_sha.clone(),
        f32_case.token_ids.clone(),
        out_plain.clone(),
    );
    same_opts.model = Some(f32_case.gguf_path.clone());
    same_opts.summary_output = Some(out_alias);
    let same_err = run_train_tuned_lens(&same_opts).unwrap_err();
    assert_eq!(same_err.exit_code(), 2);
    assert!(!out_plain.exists());
    assert!(fs::read_dir(&same_dir).unwrap().next().is_none());
}

// ---------------------------------------------------------------------------
// 4. steer_guardrail mock Axum /v2 router test (feature = "server")
// ---------------------------------------------------------------------------

#[cfg(feature = "server")]
mod steer_guardrail_tests {
    use super::*;
    use axum::{
        Json, Router,
        extract::{Path as AxumPath, Query, State},
        http::StatusCode,
        response::IntoResponse,
        routing::{delete, get, post},
    };
    use sidepull::{
        research::{
            GUARDRAIL_FOCUSED, GUARDRAIL_NEUTRAL, SteerGuardrailOptions, guardrail_is_correct,
            run_steer_guardrail, run_steer_guardrail_client,
        },
        validate::{HttpClient, InProcessServer},
    };
    use std::{
        collections::HashMap,
        sync::{
            Arc, Mutex,
            atomic::{AtomicU64, Ordering},
        },
    };

    struct MockV2State {
        advertise_steering: bool,
        next_id: AtomicU64,
        snapshots: Mutex<HashMap<String, String>>,
        deleted: Mutex<Vec<String>>,
        seen_prompt_baseline: Mutex<bool>,
        seen_unsteered: Mutex<bool>,
        seen_steered_alphas: Mutex<Vec<f64>>,
        seen_directions: Mutex<Vec<Vec<f64>>>,
    }

    async fn models_handler(State(state): State<Arc<MockV2State>>) -> impl IntoResponse {
        Json(json!({
            "models": [{
                "id": GEMMA,
                "profile": "split18-30-v1",
                "limits": {"checkpoints": [18, 30]},
                "capabilities": {
                    "h18_steering": state.advertise_steering,
                },
            }]
        }))
    }

    async fn create_snapshot_handler(
        State(state): State<Arc<MockV2State>>,
        Json(body): Json<Value>,
    ) -> impl IntoResponse {
        let checkpoints = body["checkpoints"].as_array().unwrap();
        let kind = body["input"]["kind"].as_str().unwrap();
        let prompt = body["input"]
            .get("prompt")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let mut out = Vec::new();
        for cp in checkpoints {
            let blocks = cp.as_u64().unwrap();
            let id = format!("snap-{}", state.next_id.fetch_add(1, Ordering::Relaxed) + 1);
            let tag = if kind == "prompt" {
                prompt.clone()
            } else {
                "context".to_owned()
            };
            state.snapshots.lock().unwrap().insert(id.clone(), tag);
            out.push(json!({
                "id": id,
                "completed_blocks": blocks,
                "boundary": if kind == "context" { "context" } else { "readout" },
            }));
        }
        (StatusCode::OK, Json(json!({"snapshots": out})))
    }

    async fn metadata_handler(
        State(state): State<Arc<MockV2State>>,
        AxumPath(id): AxumPath<String>,
    ) -> impl IntoResponse {
        if !state.snapshots.lock().unwrap().contains_key(&id) {
            return (StatusCode::NOT_FOUND, Json(json!({"error": "missing"})));
        }
        (StatusCode::OK, Json(json!({"id": id, "tokens": 4})))
    }

    async fn vectors_handler(
        State(state): State<Arc<MockV2State>>,
        AxumPath(id): AxumPath<String>,
        Query(params): Query<HashMap<String, String>>,
    ) -> impl IntoResponse {
        assert_eq!(params.get("which").map(String::as_str), Some("h18"));
        assert_eq!(params.get("row_begin").map(String::as_str), Some("3"));
        assert_eq!(params.get("row_end").map(String::as_str), Some("4"));
        let tag = state.snapshots.lock().unwrap().get(&id).cloned().unwrap();
        // Focused rows = [3.0, 1.0, 2.5, 0.5], neutral rows = [1.0, 2.0, 2.0, -1.0]
        // Expected contrastive direction = [2.0, -1.0, 0.5, 1.5]
        let row: Vec<f32> = if tag.starts_with(GUARDRAIL_FOCUSED) {
            vec![3.0, 1.0, 2.5, 0.5]
        } else {
            assert!(tag.starts_with(GUARDRAIL_NEUTRAL));
            vec![1.0, 2.0, 2.0, -1.0]
        };
        Json(json!({
            "dtype": "f32",
            "byte_order": "little",
            "shape": [1, 4],
            "representation": "raw_residual_after_block_18",
            "base64": encode_f32_b64(&row),
        }))
    }

    async fn delete_snapshot_handler(
        State(state): State<Arc<MockV2State>>,
        AxumPath(id): AxumPath<String>,
    ) -> impl IntoResponse {
        state.snapshots.lock().unwrap().remove(&id);
        state.deleted.lock().unwrap().push(id.clone());
        Json(json!({"deleted": id, "freed_bytes": 16}))
    }

    async fn decisions_handler(
        State(state): State<Arc<MockV2State>>,
        Json(body): Json<Value>,
    ) -> impl IntoResponse {
        assert_eq!(body["readout"]["completed_blocks"], 30);
        let q_hz = &body["questions"]["hz"];
        let is_prompt_baseline = q_hz["instructions"]
            .as_str()
            .unwrap_or("")
            .starts_with(GUARDRAIL_FOCUSED);
        let steering = &body["steering"];
        let (hz_p, route_choice, sev_probs) = if steering.is_null() {
            if is_prompt_baseline {
                *state.seen_prompt_baseline.lock().unwrap() = true;
                (0.2, "pass", json!({"0": 0.8, "1": 0.2}))
            } else {
                *state.seen_unsteered.lock().unwrap() = true;
                // Deliberately wrong on hz and route so we verify distinct variant scores
                (0.9, "block", json!({"0": 0.8, "1": 0.2}))
            }
        } else {
            let parsed = H18Steering::from_json_value(steering).unwrap();
            assert_eq!(parsed.scope, SteeringScope::Last);
            state.seen_steered_alphas.lock().unwrap().push(parsed.alpha);
            state
                .seen_directions
                .lock()
                .unwrap()
                .push(parsed.vector.values().unwrap());
            if parsed.alpha >= 1.0 {
                (0.1, "pass", json!({"0": 0.9, "1": 0.1}))
            } else {
                (0.2, "block", json!({"0": 0.9, "1": 0.1}))
            }
        };

        Json(json!({
            "answers": {
                "hz": {"type": "noul", "noul": hz_p},
                "route": {"type": "choice", "choice": route_choice, "probabilities": {"pass": 0.7, "block": 0.3}, "confidence": 0.7},
                "severity": {"type": "score", "score": 0.2, "legend": {"0": "none", "1": "high"}, "probabilities": sev_probs, "confidence": 0.8},
            }
        }))
    }

    fn synthetic_guardrail_cases() -> Vec<Value> {
        let make = |name: &str| {
            json!({
                "name": name,
                "request": {
                    "state": format!("Synthetic guardrail case {name}"),
                    "questions": {
                        "hz": {"type": "noul", "instructions": "Hazard?"},
                        "route": {"type": "choice", "instructions": "Route?", "criteria": {"pass": "ok", "block": "no"}},
                        "severity": {"type": "score", "instructions": "Severity?", "criteria": ["none", "high"]},
                    },
                },
                "targets": {
                    "hz": {"type": "noul", "expected": false},
                    "route": {"type": "choice", "expected": "pass"},
                    "severity": {"type": "score", "expected_level": 0},
                },
            })
        };
        vec![make("extract-1"), make("extract-2"), make("eval-1")]
    }

    #[tokio::test]
    async fn steer_guardrail_fetches_direction_and_scores_variants() {
        let state = Arc::new(MockV2State {
            advertise_steering: true,
            next_id: AtomicU64::new(0),
            snapshots: Mutex::new(HashMap::new()),
            deleted: Mutex::new(Vec::new()),
            seen_prompt_baseline: Mutex::new(false),
            seen_unsteered: Mutex::new(false),
            seen_steered_alphas: Mutex::new(Vec::new()),
            seen_directions: Mutex::new(Vec::new()),
        });
        let app = Router::new()
            .route("/v2/models", get(models_handler))
            .route("/v2/snapshots", post(create_snapshot_handler))
            .route("/v2/snapshots/{id}", get(metadata_handler))
            .route("/v2/snapshots/{id}", delete(delete_snapshot_handler))
            .route("/v2/snapshots/{id}/vectors", get(vectors_handler))
            .route("/v2/decisions", post(decisions_handler))
            .with_state(state.clone());

        let server = InProcessServer::start(app);
        let client = HttpClient::in_process(server, "127.0.0.1:18090");
        let dir = tempdir().unwrap();
        let out_path = dir.path().join("steer-report.json");
        let cases = synthetic_guardrail_cases();
        let options = SteerGuardrailOptions {
            extract_cases: 2,
            alphas: vec![0.5, 1.0],
            scope: SteeringScope::Last,
            out: Some(out_path.clone()),
            allow_gpu: true,
            ..SteerGuardrailOptions::default()
        };

        let report = run_steer_guardrail_client(&client, &cases, &options)
            .await
            .unwrap();
        assert!(*state.seen_unsteered.lock().unwrap());
        assert!(*state.seen_prompt_baseline.lock().unwrap());
        assert_eq!(*state.seen_steered_alphas.lock().unwrap(), vec![0.5, 1.0]);
        for dir_vec in state.seen_directions.lock().unwrap().iter() {
            assert_eq!(dir_vec, &vec![2.0, -1.0, 0.5, 1.5]);
        }
        // Every created snapshot (4 extract + 1 eval = 5) was deleted cleanly
        assert!(state.snapshots.lock().unwrap().is_empty());
        assert_eq!(state.deleted.lock().unwrap().len(), 5);

        assert_eq!(report["unsteered"]["correct"], 1);
        assert_eq!(report["unsteered"]["answered"], 3);
        assert_eq!(report["prompt"]["correct"], 3);
        assert_eq!(report["steer:0.5"]["correct"], 2);
        assert_eq!(report["steer:1.0"]["correct"], 3);
        assert!(out_path.is_file());

        // Guardrail refusal when service does not advertise h18_steering
        let no_steer_state = Arc::new(MockV2State {
            advertise_steering: false,
            next_id: AtomicU64::new(0),
            snapshots: Mutex::new(HashMap::new()),
            deleted: Mutex::new(Vec::new()),
            seen_prompt_baseline: Mutex::new(false),
            seen_unsteered: Mutex::new(false),
            seen_steered_alphas: Mutex::new(Vec::new()),
            seen_directions: Mutex::new(Vec::new()),
        });
        let no_steer_app = Router::new()
            .route("/v2/models", get(models_handler))
            .with_state(no_steer_state);
        let no_steer_client =
            HttpClient::in_process(InProcessServer::start(no_steer_app), "127.0.0.1:18090");
        let err = run_steer_guardrail_client(&no_steer_client, &cases, &options)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("h18_steering"));
        assert_eq!(err.exit_code(), 2);
    }

    #[tokio::test]
    async fn steer_guardrail_dry_run_and_allow_gpu_guard() {
        let dir = tempdir().unwrap();
        let suite_path = dir.path().join("suite.json");
        fs::write(
            &suite_path,
            json!({"cases": synthetic_guardrail_cases()}).to_string(),
        )
        .unwrap();

        let dry = SteerGuardrailOptions {
            suite: suite_path.clone(),
            extract_cases: 2,
            dry_run: true,
            allow_gpu: false,
            ..SteerGuardrailOptions::default()
        };
        assert_eq!(run_steer_guardrail(&dry).await.unwrap(), None);

        let unguarded = SteerGuardrailOptions {
            suite: suite_path,
            extract_cases: 2,
            dry_run: false,
            allow_gpu: false,
            ..SteerGuardrailOptions::default()
        };
        let err = run_steer_guardrail(&unguarded).await.unwrap_err();
        assert_eq!(err.exit_code(), 2);
        assert!(err.to_string().contains("--allow-gpu"));

        // Direct answer-scoring check
        assert!(
            guardrail_is_correct(
                &json!({"type": "score", "probabilities": {"0": 0.2, "1": 0.8}}),
                &json!({"type": "score", "expected_level": 1})
            )
            .unwrap()
        );
    }
}

// ---------------------------------------------------------------------------
// 5. qualify_snapshots pure gate & --allow-gpu guard tests
// ---------------------------------------------------------------------------

#[test]
fn qualify_snapshots_pure_gates_tolerances_and_prompts() {
    // Numerics: relative_l2, prob_delta, decode_vector_tensor
    approx(relative_l2(&[1.0, 2.0], &[1.0, 2.0]).unwrap(), 0.0, 1e-12);
    approx(relative_l2(&[1.0, 0.0], &[0.0, 0.0]).unwrap(), 1.0, 1e-12);
    assert!(relative_l2(&[1.0], &[1.0, 2.0]).is_err());

    let tensor = json!({"shape": [3], "base64": encode_f32_b64(&[1.5, -2.5, 4.0])});
    assert_eq!(decode_vector_tensor(&tensor).unwrap(), vec![1.5, -2.5, 4.0]);

    // Gate 3: restore identity (1e-5 tolerance + host source + argmax match)
    let (ok, delta, exact) =
        evaluate_restore_identity_gate(&[2.0, 0.0], &[2.0, 0.0], "host", RESTORE_PROB_TOLERANCE)
            .unwrap();
    assert!(ok && exact && delta == 0.0);

    let (ok_tiny, delta_tiny, exact_tiny) = evaluate_restore_identity_gate(
        &[2.0, 0.0],
        &[2.0 + 1e-6, 0.0],
        "host",
        RESTORE_PROB_TOLERANCE,
    )
    .unwrap();
    assert!(ok_tiny && !exact_tiny && delta_tiny <= RESTORE_PROB_TOLERANCE);

    // Wrong restore source ("resident") must fail
    let (ok_res, _, _) = evaluate_restore_identity_gate(
        &[2.0, 0.0],
        &[2.0, 0.0],
        "resident",
        RESTORE_PROB_TOLERANCE,
    )
    .unwrap();
    assert!(!ok_res);

    // Delta above 1e-5 must fail
    let (ok_drift, delta_drift, _) =
        evaluate_restore_identity_gate(&[2.0, 0.0], &[1.99, 0.0], "host", RESTORE_PROB_TOLERANCE)
            .unwrap();
    assert!(!ok_drift && delta_drift > RESTORE_PROB_TOLERANCE);

    // Gate 3b: disk restore across fresh process
    let (disk_ok, disk_max, disk_exact) = evaluate_disk_restore_gate(
        &[vec![2.0, 0.0], vec![0.5, 1.5]],
        &[vec![2.0, 0.0], vec![0.5, 1.5]],
        RESTORE_PROB_TOLERANCE,
    )
    .unwrap();
    assert!(disk_ok && disk_exact && disk_max == 0.0);

    let (disk_fail, _, _) =
        evaluate_disk_restore_gate(&[vec![2.0, 0.0]], &[vec![1.5, 0.0]], RESTORE_PROB_TOLERANCE)
            .unwrap();
    assert!(!disk_fail);

    // Near-tie argmax flip within probability tolerance (1e-5) must still fail Gate 3b
    let (disk_flip_ok, disk_flip_delta, disk_flip_exact) = evaluate_disk_restore_gate(
        &[vec![0.0, 0.0]],
        &[vec![0.0, 1e-6]],
        RESTORE_PROB_TOLERANCE,
    )
    .unwrap();
    assert!(!disk_flip_ok);
    assert!(!disk_flip_exact);
    assert!(disk_flip_delta > 0.0 && disk_flip_delta <= RESTORE_PROB_TOLERANCE);

    // Multi-question disk restore fails if any single question flips argmax
    let (disk_multi_flip, _, _) = evaluate_disk_restore_gate(
        &[vec![2.0, 0.0], vec![0.0, 0.0]],
        &[vec![2.0, 0.0], vec![0.0, 1e-6]],
        RESTORE_PROB_TOLERANCE,
    )
    .unwrap();
    assert!(!disk_multi_flip);

    // Sub-tolerance drift that preserves argmax still passes
    let (disk_tiny_ok, disk_tiny_delta, disk_tiny_exact) = evaluate_disk_restore_gate(
        &[vec![2.0, 0.0]],
        &[vec![2.0 + 1e-6, 0.0]],
        RESTORE_PROB_TOLERANCE,
    )
    .unwrap();
    assert!(disk_tiny_ok && !disk_tiny_exact && disk_tiny_delta <= RESTORE_PROB_TOLERANCE);

    // Gate 4: promotion identity (1e-5)
    let (prom_ok, _) =
        evaluate_promotion_identity_gate(&[1.0, 0.0], &[1.0 + 1e-6, 0.0], RESTORE_PROB_TOLERANCE)
            .unwrap();
    assert!(prom_ok);
    let (prom_fail, _) =
        evaluate_promotion_identity_gate(&[1.0, 0.0], &[0.9, 0.0], RESTORE_PROB_TOLERANCE).unwrap();
    assert!(!prom_fail);

    // Gate 5: stock vs split (1e-3 prob & relative L2 tolerances, equal tokens & argmax)
    let (stock_ok, s_delta, l2_18, l2_30) = evaluate_stock_vs_split_gate(
        42,
        42,
        &[2.0, 0.0],
        &[2.0005, 0.0],
        &[1.0, 2.0001],
        &[1.0, 2.0],
        &[3.0, 4.0002],
        &[3.0, 4.0],
    )
    .unwrap();
    assert!(stock_ok && s_delta <= STOCK_PROB_TOLERANCE);
    assert!(l2_18 <= STOCK_L2_TOLERANCE && l2_30 <= STOCK_L2_TOLERANCE);

    // Token mismatch or L2 > 1e-3 fails
    let (tok_fail, _, _, _) = evaluate_stock_vs_split_gate(
        42,
        43,
        &[2.0, 0.0],
        &[2.0, 0.0],
        &[1.0, 2.0],
        &[1.0, 2.0],
        &[3.0, 4.0],
        &[3.0, 4.0],
    )
    .unwrap();
    assert!(!tok_fail);
    let (l2_fail, _, bad_l2, _) = evaluate_stock_vs_split_gate(
        42,
        42,
        &[2.0, 0.0],
        &[2.0, 0.0],
        &[1.0, 2.1],
        &[1.0, 2.0],
        &[3.0, 4.0],
        &[3.0, 4.0],
    )
    .unwrap();
    assert!(!l2_fail && bad_l2 > STOCK_L2_TOLERANCE);

    // Gate 6: branch isolation A, B, A and B, A
    assert!(evaluate_branch_isolation_aba(
        &[1.0, 2.0],
        &[3.0, 4.0],
        &[1.0, 2.0],
        &[3.0, 4.0],
        &[1.0, 2.0]
    ));
    assert!(!evaluate_branch_isolation_aba(
        &[1.0, 2.0],
        &[3.0, 4.0],
        &[1.0, 2.1],
        &[3.0, 4.0],
        &[1.0, 2.0]
    ));

    // Gate tracker: informational failure does not fail `ok()`
    let mut gates = QualificationGates::new();
    gates.check("capture_integrity", "case1", true, json!({"tokens": 10}));
    gates.check_informational("branch_vs_fresh", "case1/q1", false, json!({"delta": 0.01}));
    assert!(gates.ok());
    assert_eq!(gates.summary()["capture_integrity"]["passed"], 1);
    assert_eq!(gates.summary()["branch_vs_fresh"]["failed"], 1);
    gates.check("restore_identity", "case1/q1", false, json!({"delta": 0.1}));
    assert!(!gates.ok());

    // Prompt builders and long SWA case
    let (ctx_msgs, ctx_bytes) = qualify_context_messages(&json!("hello state")).unwrap();
    assert!(ctx_bytes > 0);
    assert!(
        ctx_msgs[0]["content"]
            .as_str()
            .unwrap()
            .contains("STATE:\nhello state\n\n")
    );
    let labels = vec![json!("A"), json!("B"), json!("C")];
    let (block, used) = qualify_question_block(
        &json!({"type": "noul", "instructions": "Is it ok?"}),
        &labels,
    )
    .unwrap();
    assert_eq!(used, vec!["A", "B"]);
    assert!(block.contains("Reply with one option label only."));
    let swa = long_swa_case();
    assert_eq!(swa["id"], "long-prefix-over-swa-window");
    assert!(swa["state"].as_str().unwrap().contains("Log line 49"));
    approx(prob_delta(&[1.0, 1.0], &[1.0, 1.0]).unwrap(), 0.0, 1e-12);
}

#[tokio::test]
async fn qualify_snapshots_refuses_without_allow_gpu() {
    let options = QualifySnapshotsOptions {
        gpu: true,
        allow_gpu: false,
        ..QualifySnapshotsOptions::default()
    };
    let err = run_qualify_snapshots(&options).await.unwrap_err();
    assert_eq!(err.exit_code(), 2);
    assert!(err.to_string().contains("--allow-gpu"));

    let bad_profile = QualifySnapshotsOptions {
        profile: "invalid-profile".to_owned(),
        allow_gpu: true,
        ..QualifySnapshotsOptions::default()
    };
    let err_profile = run_qualify_snapshots(&bad_profile).await.unwrap_err();
    assert_eq!(err_profile.exit_code(), 2);
}

#[cfg(unix)]
#[tokio::test]
async fn qualify_snapshots_offline_protocol_split_and_full_42() {
    use sidepull::research::{FULL_PROFILE, SPLIT_PROFILE, run_qualify_snapshots_inner};
    use std::os::unix::fs::PermissionsExt;

    let mock_script = r#"#!/usr/bin/env python3
import base64, hashlib, json, struct, sys
from pathlib import Path

def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default

def emit(obj):
    print(json.dumps(obj), flush=True)

def f32_b64(vals):
    return base64.b64encode(struct.pack(f"<{len(vals)}f", *vals)).decode()

def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()

profile = arg("--profile", "split18-30-v1")
full = profile == "full-v1"
final_block = 42 if full else 30
split_block = None if full else 18
n_embd = 4
labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
label_ids = list(range(10, 36))

hello = {
    "type": "hello",
    "protocol": "unridden-snapshot-v1",
    "profile": profile,
    "model_id": "local-gemma-unridden-v1",
    "model_name": "mock-snapshot",
    "model_sha256": arg("--model-sha256"),
    "runtime_sha256": arg("--runtime-sha256"),
    "labels": labels,
    "label_token_ids": label_ids,
    "context_size": int(arg("--context")),
    "batch_size": int(arg("--batch")),
    "ubatch_size": int(arg("--ubatch")),
    "threads": int(arg("--threads")),
    "n_layer": final_block,
    "n_embd": n_embd,
    "split_block": split_block,
    "reference_context": "--reference" in sys.argv,
    "context_prompt_version": "unridden-gemma-context-v1",
    "generated_tokens": 0,
    "rider_mode": False,
    "early_head": "none",
    "steering_mode": not full,
    "callbacks_enabled": False,
}
emit(hello)

snaps = {}
resident = None

def logits_for(text, count):
    digest = sha_bytes(text.encode())
    return [float(int(digest[i], 16) % 5) * 0.5 for i in range(count)]

for line in sys.stdin:
    req = json.loads(line)
    op = req["type"]
    cid = req["id"]
    if op == "create":
        content = req["messages"][0]["content"]
        tokens = max(2, len(content.split()))
        if tokens > int(arg("--context")):
            emit({"type": "error", "id": cid, "code": "invalid_request", "reason": "budget", "message": "too long"})
            continue
        cps = req["checkpoints"]
        rows = []
        parent_split = cps.get(str(split_block)) if not full else None
        for b_str, sid in sorted(cps.items(), key=lambda kv: int(kv[0])):
            b = int(b_str)
            is_final = b == final_block
            res_bytes = tokens * n_embd * 4
            binfo = {
                "lower_kv": 128,
                "h18": 0 if (full or is_final) else res_bytes,
                "upper_kv": 0 if (full or not is_final) else 128,
                "h30": res_bytes if is_final else 0,
            }
            snaps[sid] = {
                "id": sid,
                "blocks": b,
                "tokens": tokens,
                "content": content,
                "parent": parent_split if (is_final and not full and parent_split) else None,
            }
            resident = sid
            rows.append({
                "snapshot_id": sid,
                "completed_blocks": b,
                "tokens": tokens,
                "parent": snaps[sid]["parent"],
                "prompt_sha256": sha_bytes(content.encode()),
                "bytes": binfo,
            })
        has_upper = (not full) and any(int(k) == final_block for k in cps)
        resp = {
            "type": "created",
            "id": cid,
            "tokens": tokens,
            "prompt_sha256": sha_bytes(content.encode()),
            "snapshots": rows,
            "block_tokens": {"lower": tokens, "upper": tokens if has_upper else 0},
            "generated_tokens": 0,
        }
        if req.get("labels"):
            resp["readout"] = {"label_logits": logits_for(content, len(req["labels"]))}
        emit(resp)
    elif op == "inspect":
        s = snaps[req["snapshot_id"]]
        emit({"type": "inspected", "id": cid, "token_ids": list(range(s["tokens"]))})
    elif op == "vectors":
        s = snaps[req["snapshot_id"]]
        n_rows = req["row_end"] - req["row_begin"]
        rep = "raw_residual_after_final_block" if (full and req["which"] == "h30") else (
            "raw_residual_after_block_18" if req["which"] == "h18" else "raw_residual_after_block_30"
        )
        vec = [1.0, 2.0, 3.0, 4.0] * n_rows
        emit({
            "type": "vectors",
            "id": cid,
            "tensor": {
                "dtype": "f32",
                "byte_order": "little",
                "shape": [n_rows, n_embd] if n_rows > 1 else [n_embd],
                "representation": rep,
                "base64": f32_b64(vec),
            },
        })
    elif op == "promote":
        src = snaps[req["snapshot_id"]]
        nid = req["new_id"]
        snaps[nid] = {**src, "id": nid, "blocks": final_block, "parent": src["id"]}
        resident = nid
        emit({
            "type": "promoted",
            "id": cid,
            "block_tokens": {"lower": 0, "upper": src["tokens"]},
            "generated_tokens": 0,
        })
    elif op == "reference":
        content = req["messages"][0]["content"]
        tokens = max(2, len(content.split()))
        vec = f32_b64([1.0, 2.0, 3.0, 4.0])
        emit({
            "type": "reference",
            "id": cid,
            "tokens": tokens,
            "label_logits": logits_for(content, len(req["labels"])),
            "vectors": {
                "h18_last": {"dtype": "f32", "byte_order": "little", "shape": [n_embd], "base64": vec},
                "h30_last": {"dtype": "f32", "byte_order": "little", "shape": [n_embd], "base64": vec},
            },
        })
    elif op == "evaluate":
        sid = req["snapshot_id"]
        s = snaps[sid]
        if req["readout_blocks"] != final_block:
            emit({"type": "error", "id": cid, "code": "capability_unavailable", "reason": None, "message": "early readout refused"})
            continue
        bad = False
        q_rows = []
        restore = "resident" if resident == sid else "host"
        for q in req["questions"]:
            q_content = q["messages"][0]["content"]
            if not q_content.startswith(s["content"]):
                emit({"type": "error", "id": cid, "code": "snapshot_prefix_mismatch", "reason": None, "message": "prefix mismatch"})
                bad = True
                break
            suffix = max(1, len(q_content.split()) - s["tokens"])
            q_rows.append({
                "id": q["id"],
                "label_logits": logits_for(q_content, len(q["labels"])),
                "processed_tokens": suffix,
                "reused_tokens": s["tokens"],
                "snapshot": {
                    "parent": sid,
                    "suffix_tokens": suffix,
                    "block_tokens": {"lower": suffix, "upper": 0 if full else suffix},
                    "restore": restore,
                    "restored_bytes": 0 if restore == "resident" else 64,
                },
            })
        if not bad:
            resident = sid
            emit({"type": "result", "id": cid, "generated_tokens": 0, "questions": q_rows})
    elif op == "save":
        sid = req["snapshot_id"]
        d = Path(req["directory"])
        payload = json.dumps(snaps[sid], sort_keys=True).encode()
        h30_path = d / "h30.f32"
        h30_path.write_bytes(payload)
        emit({"type": "saved", "id": cid, "files": {"h30.f32": {"sha256": sha_bytes(payload)}}})
    elif op == "load":
        d = Path(req["directory"])
        h30_path = d / "h30.f32"
        raw = h30_path.read_bytes()
        if sha_bytes(raw) != req["files"]["h30.f32"]:
            emit({"type": "error", "id": cid, "code": "integrity_error", "reason": None, "message": "tampered"})
            continue
        snaps[req["snapshot_id"]] = json.loads(raw.decode())
        resident = None
        emit({"type": "loaded", "id": cid})
    elif op == "drop":
        snaps.pop(req["snapshot_id"], None)
        if resident == req["snapshot_id"]:
            resident = None
        emit({"type": "dropped", "id": cid})
"#;

    let dir = tempdir().unwrap();
    let bundle = dir.path().join("bundle");
    fs::create_dir(&bundle).unwrap();
    let exec = bundle.join("mock-snapshot-worker");
    fs::write(&exec, mock_script).unwrap();
    fs::set_permissions(&exec, fs::Permissions::from_mode(0o700)).unwrap();
    let runtime = bundle.join("runtime");
    fs::create_dir(&runtime).unwrap();
    fs::write(runtime.join("lib"), b"mock").unwrap();
    let inventory = json!({"lib": sha256_hex(b"mock")});
    fs::write(
        bundle.join("build.json"),
        json!({
            "schema_version": 2,
            "executable": "mock-snapshot-worker",
            "executable_sha256": sha256_hex(mock_script.as_bytes()),
            "runtime_dir": "runtime",
            "runtime_sha256": inventory,
            "runtime_bundle_sha256": sha256_hex(inventory.to_string()),
            "protocol": "unridden-snapshot-v1",
            "profiles": {
                "split18-30-v1": "split18-30",
                "full-v1": "full",
            },
            "generated_tokens": 0,
            "callbacks_enabled": false,
            "llama_revision": "fixture",
        })
        .to_string(),
    )
    .unwrap();
    let model = dir.path().join("mock.gguf");
    fs::write(&model, b"mock-model").unwrap();

    for profile in [SPLIT_PROFILE, FULL_PROFILE] {
        let opts = QualifySnapshotsOptions {
            bundle: bundle.clone(),
            model: model.clone(),
            cases: repo_root().join("unridden/examples/api-v1-cases.json"),
            gpu: false,
            allow_gpu: true,
            profile: profile.to_owned(),
            limit: 1,
            out: dir.path().join(format!("out-{profile}")),
        };
        let report =
            run_qualify_snapshots_inner(&opts, false, dir.path().join(format!("{profile}.log")))
                .await
                .unwrap();
        assert_eq!(report["profile"], profile);
        assert_eq!(
            report["passed"], true,
            "profile {profile} failed: {}",
            report["summary"]
        );
        assert_eq!(report["cases"], 2); // 1 corpus case + long SWA case
        if profile == SPLIT_PROFILE {
            assert!(
                report["summary"]["promotion_identity"]["passed"]
                    .as_u64()
                    .unwrap()
                    > 0
            );
            assert!(
                report["summary"]["stock_vs_split"]["passed"]
                    .as_u64()
                    .unwrap()
                    > 0
            );
            assert!(
                report["summary"]["branch_vs_stock"]["passed"]
                    .as_u64()
                    .unwrap()
                    > 0
            );
        } else {
            assert!(report["summary"].get("promotion_identity").is_none());
            assert!(report["summary"].get("stock_vs_split").is_none());
            assert!(
                report["summary"]["branch_vs_fresh"]["passed"]
                    .as_u64()
                    .unwrap()
                    > 0
            );
        }
        assert!(
            report["summary"]["capture_integrity"]["passed"]
                .as_u64()
                .unwrap()
                == 2
        );
        assert!(
            report["summary"]["restore_identity"]["passed"]
                .as_u64()
                .unwrap()
                > 0
        );
        assert!(
            report["summary"]["branch_isolation"]["passed"]
                .as_u64()
                .unwrap()
                > 0
        );
        assert!(report["summary"]["rejections"]["passed"].as_u64().unwrap() > 0);
    }
}

#[cfg(unix)]
#[tokio::test]
async fn qualify_snapshots_hardened_handshake_evaluate_promote_and_disk_restore() {
    use sidepull::research::{FULL_PROFILE, SPLIT_PROFILE, run_qualify_snapshots_inner};
    use std::os::unix::fs::PermissionsExt;

    let fault_worker_script = r#"#!/usr/bin/env python3
import base64, hashlib, json, struct, sys
from pathlib import Path

def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default

def f32_b64(vals):
    return base64.b64encode(struct.pack(f"<{len(vals)}f", *vals)).decode()

def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()

cfg = json.loads(Path(arg("--model")).read_text())
fault = cfg["fault"]
trace_path = cfg.get("trace")
has_ref = "--reference" in sys.argv
if trace_path:
    with open(trace_path, "a", encoding="utf-8") as fh:
        fh.write(("ref\n" if has_ref else "noref\n"))

profile = arg("--profile", "split18-30-v1")
full = profile == "full-v1"
final_block = int(cfg.get("n_layer", 42 if full else 30))
split_block = None if full else 18
if fault == "split-block-17":
    split_block = 17
elif fault == "full-nonzero-split":
    split_block = 18

n_embd = 4
labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
label_ids = list(range(10, 36))

def emit(obj):
    print(json.dumps(obj), flush=True)

hello = {
    "type": "hello",
    "protocol": "unridden-snapshot-v1",
    "profile": profile,
    "model_id": "local-gemma-unridden-v1",
    "model_name": "mock-snapshot",
    "model_sha256": arg("--model-sha256"),
    "runtime_sha256": arg("--runtime-sha256"),
    "labels": labels,
    "label_token_ids": label_ids,
    "context_size": int(arg("--context")),
    "batch_size": int(arg("--batch")),
    "ubatch_size": int(arg("--ubatch")),
    "threads": int(arg("--threads")),
    "n_layer": final_block,
    "n_embd": n_embd,
    "split_block": split_block,
    "reference_context": has_ref,
    "context_prompt_version": "unridden-gemma-context-v1",
    "generated_tokens": 0,
    "rider_mode": False,
    "early_head": "none",
    "steering_mode": not full,
    "callbacks_enabled": False,
}

if fault == "callbacks":
    hello["callbacks_enabled"] = True
elif fault == "hello-generated-1":
    hello["generated_tokens"] = 1
elif fault == "early-head":
    hello["early_head"] = "tuned-lens-v1"
elif fault == "wrong-ref":
    hello["reference_context"] = not hello["reference_context"]
elif fault == "wrong-ref-pass2" and not has_ref:
    hello["reference_context"] = True
elif fault == "full-steering-true":
    hello["steering_mode"] = True
elif fault == "wrong-model-id":
    hello["model_id"] = "other-model-v1"
elif fault == "extra-hello-key":
    hello["unexpected_field"] = 1

emit(hello)

snaps = {}
resident = None

def logits_for(text, count):
    if fault == "disk-near-tie":
        return [0.0] * count
    digest = sha_bytes(text.encode())
    return [float(int(digest[i], 16) % 5) * 0.5 for i in range(count)]

for line in sys.stdin:
    req = json.loads(line)
    op = req["type"]
    cid = req["id"]
    if op == "create":
        content = req["messages"][0]["content"]
        tokens = max(2, len(content.split()))
        if tokens > int(arg("--context")):
            emit({"type": "error", "id": cid, "code": "invalid_request", "reason": "budget", "message": "too long"})
            continue
        cps = req["checkpoints"]
        rows = []
        parent_split = cps.get(str(split_block)) if not full else None
        for b_str, sid in sorted(cps.items(), key=lambda kv: int(kv[0])):
            b = int(b_str)
            is_final = b == final_block
            res_bytes = tokens * n_embd * 4
            binfo = {
                "lower_kv": 128,
                "h18": 0 if (full or is_final) else res_bytes,
                "upper_kv": 0 if (full or not is_final) else 128,
                "h30": res_bytes if is_final else 0,
            }
            snaps[sid] = {
                "id": sid,
                "blocks": b,
                "tokens": tokens,
                "content": content,
                "parent": parent_split if (is_final and not full and parent_split) else None,
            }
            resident = sid
            rows.append({
                "snapshot_id": sid,
                "completed_blocks": b,
                "tokens": tokens,
                "parent": snaps[sid]["parent"],
                "prompt_sha256": sha_bytes(content.encode()),
                "bytes": binfo,
            })
        has_upper = (not full) and any(int(k) == final_block for k in cps)
        resp = {
            "type": "created",
            "id": cid,
            "tokens": tokens,
            "prompt_sha256": sha_bytes(content.encode()),
            "snapshots": rows,
            "block_tokens": {"lower": tokens, "upper": tokens if has_upper else 0},
            "generated_tokens": 0,
        }
        if req.get("labels"):
            resp["readout"] = {"label_logits": logits_for(content, len(req["labels"]))}
        emit(resp)
    elif op == "inspect":
        s = snaps[req["snapshot_id"]]
        emit({"type": "inspected", "id": cid, "token_ids": list(range(s["tokens"]))})
    elif op == "vectors":
        s = snaps[req["snapshot_id"]]
        n_rows = req["row_end"] - req["row_begin"]
        rep = "raw_residual_after_final_block" if (full and req["which"] == "h30") else (
            "raw_residual_after_block_18" if req["which"] == "h18" else "raw_residual_after_block_30"
        )
        vec = [1.0, 2.0, 3.0, 4.0] * n_rows
        emit({
            "type": "vectors",
            "id": cid,
            "tensor": {
                "dtype": "f32",
                "byte_order": "little",
                "shape": [n_rows, n_embd] if n_rows > 1 else [n_embd],
                "representation": rep,
                "base64": f32_b64(vec),
            },
        })
    elif op == "promote":
        src = snaps[req["snapshot_id"]]
        nid = req["new_id"]
        snaps[nid] = {**src, "id": nid, "blocks": final_block, "parent": src["id"]}
        resident = nid
        resp = {
            "type": "promoted",
            "id": cid,
            "block_tokens": {"lower": 0, "upper": src["tokens"]},
            "generated_tokens": 0,
        }
        if fault == "promote-generated-1":
            resp["generated_tokens"] = 1
        elif fault == "promote-generated-missing":
            del resp["generated_tokens"]
        elif fault == "promote-generated-nonint":
            resp["generated_tokens"] = "0"
        emit(resp)
    elif op == "reference":
        content = req["messages"][0]["content"]
        tokens = max(2, len(content.split()))
        vec = f32_b64([1.0, 2.0, 3.0, 4.0])
        emit({
            "type": "reference",
            "id": cid,
            "tokens": tokens,
            "label_logits": logits_for(content, len(req["labels"])),
            "vectors": {
                "h18_last": {"dtype": "f32", "byte_order": "little", "shape": [n_embd], "base64": vec},
                "h30_last": {"dtype": "f32", "byte_order": "little", "shape": [n_embd], "base64": vec},
            },
        })
    elif op == "evaluate":
        sid = req["snapshot_id"]
        s = snaps[sid]
        if req["readout_blocks"] != final_block:
            emit({"type": "error", "id": cid, "code": "capability_unavailable", "reason": None, "message": "early readout refused"})
            continue
        bad = False
        q_rows = []
        restore = "resident" if resident == sid else "host"
        for q in req["questions"]:
            q_content = q["messages"][0]["content"]
            if not q_content.startswith(s["content"]):
                emit({"type": "error", "id": cid, "code": "snapshot_prefix_mismatch", "reason": None, "message": "prefix mismatch"})
                bad = True
                break
            suffix = max(1, len(q_content.split()) - s["tokens"])
            logits = logits_for(q_content, len(q["labels"]))
            if fault == "disk-near-tie" and sid.startswith("disk_"):
                logits[1] = 1e-6
            elif fault == "wrong-logits-short":
                logits = logits[:-1]
            elif fault == "wrong-logits-long":
                logits = logits + [0.1]
            q_rows.append({
                "id": "unrelated" if fault == "wrong-id" else q["id"],
                "label_logits": logits,
                "processed_tokens": suffix,
                "reused_tokens": s["tokens"],
                "snapshot": {
                    "parent": sid,
                    "suffix_tokens": suffix,
                    "block_tokens": {"lower": suffix, "upper": 0 if full else suffix},
                    "restore": restore,
                    "restored_bytes": 0 if restore == "resident" else 64,
                },
            })
        if not bad:
            if fault == "drop-row":
                q_rows = q_rows[:-1]
            elif fault == "drop-single-row" and len(q_rows) == 1:
                q_rows = []
            elif fault == "extra-row":
                q_rows = q_rows + [q_rows[0]]
            elif fault == "swap-ids" and len(q_rows) >= 2:
                q_rows = list(reversed(q_rows))
            resident = sid
            resp = {"type": "result", "id": cid, "generated_tokens": 0, "questions": q_rows}
            if fault == "eval-wrong-mode":
                resp["execution_mode"] = "full" if not full else "split18-30"
            elif fault == "eval-callbacks-true":
                resp["callbacks_enabled"] = True
            emit(resp)
    elif op == "save":
        sid = req["snapshot_id"]
        d = Path(req["directory"])
        payload = json.dumps(snaps[sid], sort_keys=True).encode()
        h30_path = d / "h30.f32"
        h30_path.write_bytes(payload)
        emit({"type": "saved", "id": cid, "files": {"h30.f32": {"sha256": sha_bytes(payload)}}})
    elif op == "load":
        d = Path(req["directory"])
        h30_path = d / "h30.f32"
        raw = h30_path.read_bytes()
        if sha_bytes(raw) != req["files"]["h30.f32"]:
            emit({"type": "error", "id": cid, "code": "integrity_error", "reason": None, "message": "tampered"})
            continue
        snaps[req["snapshot_id"]] = json.loads(raw.decode())
        resident = None
        emit({"type": "loaded", "id": cid})
    elif op == "drop":
        snaps.pop(req["snapshot_id"], None)
        if resident == req["snapshot_id"]:
            resident = None
        emit({"type": "dropped", "id": cid})
"#;

    let dir = tempdir().unwrap();
    let bundle = dir.path().join("bundle");
    fs::create_dir(&bundle).unwrap();
    let exec = bundle.join("mock-fault-worker");
    fs::write(&exec, fault_worker_script).unwrap();
    fs::set_permissions(&exec, fs::Permissions::from_mode(0o700)).unwrap();
    let runtime = bundle.join("runtime");
    fs::create_dir(&runtime).unwrap();
    fs::write(runtime.join("lib"), b"mock").unwrap();
    let inventory = json!({"lib": sha256_hex(b"mock")});
    fs::write(
        bundle.join("build.json"),
        json!({
            "schema_version": 2,
            "executable": "mock-fault-worker",
            "executable_sha256": sha256_hex(fault_worker_script.as_bytes()),
            "runtime_dir": "runtime",
            "runtime_sha256": inventory,
            "runtime_bundle_sha256": sha256_hex(inventory.to_string()),
            "protocol": "unridden-snapshot-v1",
            "profiles": {
                "split18-30-v1": "split18-30",
                "full-v1": "full",
            },
            "generated_tokens": 0,
            "callbacks_enabled": false,
            "llama_revision": "fixture",
        })
        .to_string(),
    )
    .unwrap();

    let run_case = |tag: &str, profile: &str, cfg: Value| {
        let model = dir.path().join(format!("{tag}.json"));
        fs::write(&model, cfg.to_string()).unwrap();
        let opts = QualifySnapshotsOptions {
            bundle: bundle.clone(),
            model,
            cases: repo_root().join("unridden/examples/api-v1-cases.json"),
            gpu: false,
            allow_gpu: true,
            profile: profile.to_owned(),
            limit: 1,
            out: dir.path().join(format!("out-{tag}")),
        };
        let log = dir.path().join(format!("{tag}.log"));
        async move { run_qualify_snapshots_inner(&opts, false, log).await }
    };

    // 1. Valid profiles: split18-30-v1 (reference=true ONLY on pass 1), full-v1 (n_layer=42 & 27)
    for (tag, profile, n_layer, expected_trace) in [
        ("ok-split", SPLIT_PROFILE, 30, vec!["ref", "noref"]),
        ("ok-full-42", FULL_PROFILE, 42, vec!["noref", "noref"]),
        ("ok-full-27", FULL_PROFILE, 27, vec!["noref", "noref"]),
    ] {
        let trace = dir.path().join(format!("{tag}.trace"));
        let report = run_case(
            tag,
            profile,
            json!({"fault": "normal", "n_layer": n_layer, "trace": trace.display().to_string()}),
        )
        .await
        .unwrap_or_else(|e| panic!("{tag} unexpectedly failed: {e}"));
        assert_eq!(
            report["passed"], true,
            "{tag} failed gates: {}",
            report["summary"]
        );
        let seen: Vec<String> = fs::read_to_string(&trace)
            .unwrap()
            .lines()
            .map(str::to_owned)
            .collect();
        assert_eq!(seen, expected_trace, "{tag} reference-flag trace mismatch");
    }

    // 2. Handshake, evaluate, and promotion faults must cleanly error (exit_code == 2, no panic)
    let error_cases: &[(&str, &str, Value)] = &[
        // SnapshotWorkerClient::start handshake rejections
        (
            "split-callbacks",
            SPLIT_PROFILE,
            json!({"fault": "callbacks"}),
        ),
        (
            "full-callbacks",
            FULL_PROFILE,
            json!({"fault": "callbacks"}),
        ),
        (
            "split-hello-gen",
            SPLIT_PROFILE,
            json!({"fault": "hello-generated-1"}),
        ),
        (
            "full-hello-gen",
            FULL_PROFILE,
            json!({"fault": "hello-generated-1"}),
        ),
        (
            "split-early-head",
            SPLIT_PROFILE,
            json!({"fault": "early-head"}),
        ),
        (
            "full-early-head",
            FULL_PROFILE,
            json!({"fault": "early-head"}),
        ),
        (
            "split-wrong-ref",
            SPLIT_PROFILE,
            json!({"fault": "wrong-ref"}),
        ),
        (
            "split-wrong-ref-pass2",
            SPLIT_PROFILE,
            json!({"fault": "wrong-ref-pass2"}),
        ),
        (
            "full-wrong-ref",
            FULL_PROFILE,
            json!({"fault": "wrong-ref"}),
        ),
        (
            "split-block-17",
            SPLIT_PROFILE,
            json!({"fault": "split-block-17"}),
        ),
        (
            "split-nlayer-31",
            SPLIT_PROFILE,
            json!({"fault": "normal", "n_layer": 31}),
        ),
        (
            "full-nonzero-split",
            FULL_PROFILE,
            json!({"fault": "full-nonzero-split"}),
        ),
        (
            "full-steering-true",
            FULL_PROFILE,
            json!({"fault": "full-steering-true"}),
        ),
        (
            "split-wrong-model-id",
            SPLIT_PROFILE,
            json!({"fault": "wrong-model-id"}),
        ),
        (
            "split-extra-hello-key",
            SPLIT_PROFILE,
            json!({"fault": "extra-hello-key"}),
        ),
        // SnapshotWorkerClient::evaluate rejections (no panic!)
        (
            "split-drop-row",
            SPLIT_PROFILE,
            json!({"fault": "drop-row"}),
        ),
        ("full-drop-row", FULL_PROFILE, json!({"fault": "drop-row"})),
        (
            "split-drop-single",
            SPLIT_PROFILE,
            json!({"fault": "drop-single-row"}),
        ),
        (
            "full-drop-single",
            FULL_PROFILE,
            json!({"fault": "drop-single-row"}),
        ),
        (
            "split-extra-row",
            SPLIT_PROFILE,
            json!({"fault": "extra-row"}),
        ),
        (
            "full-extra-row",
            FULL_PROFILE,
            json!({"fault": "extra-row"}),
        ),
        (
            "split-wrong-id",
            SPLIT_PROFILE,
            json!({"fault": "wrong-id"}),
        ),
        ("full-wrong-id", FULL_PROFILE, json!({"fault": "wrong-id"})),
        (
            "split-swap-ids",
            SPLIT_PROFILE,
            json!({"fault": "swap-ids"}),
        ),
        (
            "split-logits-short",
            SPLIT_PROFILE,
            json!({"fault": "wrong-logits-short"}),
        ),
        (
            "full-logits-short",
            FULL_PROFILE,
            json!({"fault": "wrong-logits-short"}),
        ),
        (
            "split-logits-long",
            SPLIT_PROFILE,
            json!({"fault": "wrong-logits-long"}),
        ),
        (
            "split-eval-wrong-mode",
            SPLIT_PROFILE,
            json!({"fault": "eval-wrong-mode"}),
        ),
        (
            "split-eval-callbacks",
            SPLIT_PROFILE,
            json!({"fault": "eval-callbacks-true"}),
        ),
        // Promotion generated_tokens rejections
        (
            "promote-gen-1",
            SPLIT_PROFILE,
            json!({"fault": "promote-generated-1"}),
        ),
        (
            "promote-gen-missing",
            SPLIT_PROFILE,
            json!({"fault": "promote-generated-missing"}),
        ),
        (
            "promote-gen-nonint",
            SPLIT_PROFILE,
            json!({"fault": "promote-generated-nonint"}),
        ),
    ];

    for (tag, profile, cfg) in error_cases {
        let err = run_case(tag, profile, cfg.clone())
            .await
            .expect_err(&format!("{tag} ({profile}) should have been rejected"));
        assert_eq!(
            err.exit_code(),
            2,
            "{tag} ({profile}) unexpected exit code: {err}"
        );
    }

    // 3. End-to-end disk-restore near-tie argmax flip fails Gate 3b on both profiles
    for (tag, profile) in [
        ("split-disk-near-tie", SPLIT_PROFILE),
        ("full-disk-near-tie", FULL_PROFILE),
    ] {
        let report = run_case(tag, profile, json!({"fault": "disk-near-tie"}))
            .await
            .unwrap_or_else(|e| {
                panic!("{tag} should return failed gate report, not config err: {e}")
            });
        assert_eq!(
            report["passed"], false,
            "{tag} must fail qualification on disk near-tie argmax flip"
        );
        assert!(
            report["summary"]["restore_identity"]["failed"]
                .as_u64()
                .unwrap_or(0)
                >= 1,
            "{tag} restore_identity should record failure: {}",
            report["summary"]
        );
    }
}

// ---------------------------------------------------------------------------
// 6. run_usecase_suites scoring, validation, guard, and offline CPU worker tests
// ---------------------------------------------------------------------------

fn sample_suite_doc() -> Value {
    json!({
        "suite": "fixture",
        "family": "Fixture family",
        "source": ["fixture cookbook"],
        "description": "A runner fixture, not a capability claim.",
        "cases": [
            {
                "name": "alpha",
                "difficulty": "easy",
                "rationale": "the state names the route",
                "request": {
                    "state": "The card was charged twice.",
                    "questions": {
                        "route": {
                            "type": "choice",
                            "instructions": "Choose the route",
                            "criteria": {"billing": null, "technical": "a defect"}
                        },
                        "duplicate": {
                            "type": "noul",
                            "instructions": "The charge repeated"
                        }
                    }
                },
                "targets": {
                    "route": {"type": "choice", "expected": "billing"},
                    "duplicate": {"type": "noul", "expected": true}
                }
            },
            {
                "name": "beta",
                "difficulty": "medium",
                "rationale": "rejected by worker.py via budget id",
                "request": {
                    "state": "An oversized state.",
                    "questions": {
                        "budget": {
                            "type": "noul",
                            "instructions": "This is rejected by worker.py"
                        }
                    }
                },
                "targets": {"budget": {"type": "noul", "expected": true}}
            },
            {
                "name": "gamma",
                "difficulty": "hard",
                "rationale": "the state states the severity",
                "request": {
                    "state": "The outage stopped all payments.",
                    "questions": {
                        "severity": {
                            "type": "score",
                            "instructions": "Rate severity",
                            "criteria": ["low", "medium", "high"]
                        },
                        "rank_a": {"type": "noul", "instructions": "Doc A is best"},
                        "rank_b": {"type": "noul", "instructions": "Doc B is best"}
                    }
                },
                "targets": {
                    "severity": {"type": "score", "expected_level": 2, "tolerance": 1},
                    "rank_a": {"type": "noul", "expected": true},
                    "rank_b": {"type": "noul", "expected": false}
                },
                "rankings": [
                    {
                        "name": "documents",
                        "question_ids": ["rank_a", "rank_b"],
                        "expected_order": ["rank_a", "rank_b"]
                    }
                ]
            }
        ]
    })
}

fn dummy_case() -> SuiteCase {
    SuiteCase {
        name: "case".to_owned(),
        difficulty: "easy".to_owned(),
        rationale: "fixture".to_owned(),
        request: json!({"state": "x", "questions": {"q": {"type": "noul", "instructions": "x"}}}),
        targets: Vec::new(),
        rankings: Vec::new(),
    }
}

#[test]
fn usecase_suite_scoring_selective_prediction_and_ranking_math() {
    let case = dummy_case();
    let outcomes = vec![
        score_answer(
            "s",
            &case,
            &SuiteTarget {
                qid: "c1".to_owned(),
                kind: "choice".to_owned(),
                expected: Gold::Choice("a".to_owned()),
                tolerance: 0,
            },
            &json!({"type": "choice", "choice": "a", "probabilities": {"a": 0.7, "b": 0.3}, "confidence": 0.7}),
        )
        .unwrap(),
        score_answer(
            "s",
            &case,
            &SuiteTarget {
                qid: "c2".to_owned(),
                kind: "choice".to_owned(),
                expected: Gold::Choice("b".to_owned()),
                tolerance: 0,
            },
            &json!({"type": "choice", "choice": "a", "probabilities": {"a": 0.6, "b": 0.4}, "confidence": 0.6}),
        )
        .unwrap(),
        score_answer(
            "s",
            &case,
            &SuiteTarget {
                qid: "n1".to_owned(),
                kind: "noul".to_owned(),
                expected: Gold::Noul(true),
                tolerance: 0,
            },
            &json!({"type": "noul", "noul": 0.9}),
        )
        .unwrap(),
        score_answer(
            "s",
            &case,
            &SuiteTarget {
                qid: "n2".to_owned(),
                kind: "noul".to_owned(),
                expected: Gold::Noul(false),
                tolerance: 0,
            },
            &json!({"type": "noul", "noul": 0.4}),
        )
        .unwrap(),
        score_answer(
            "s",
            &case,
            &SuiteTarget {
                qid: "n3".to_owned(),
                kind: "noul".to_owned(),
                expected: Gold::Noul(false),
                tolerance: 0,
            },
            &json!({"type": "noul", "noul": 0.8}),
        )
        .unwrap(),
        score_answer(
            "s",
            &case,
            &SuiteTarget {
                qid: "s1".to_owned(),
                kind: "score".to_owned(),
                expected: Gold::Score(2),
                tolerance: 0,
            },
            &json!({"type": "score", "score": 1.6, "legend": {"0": "lo", "1": "mid", "2": "hi"}, "probabilities": {"0": 0.1, "1": 0.2, "2": 0.7}, "confidence": 0.7}),
        )
        .unwrap(),
        score_answer(
            "s",
            &case,
            &SuiteTarget {
                qid: "s2".to_owned(),
                kind: "score".to_owned(),
                expected: Gold::Score(1),
                tolerance: 1,
            },
            &json!({"type": "score", "score": 0.7, "legend": {"0": "lo", "1": "mid", "2": "hi"}, "probabilities": {"0": 0.5, "1": 0.3, "2": 0.2}, "confidence": 0.5}),
        )
        .unwrap(),
    ];

    // Matches unridden/tests/test_usecase_runner.py::test_scoring_math_uses_literal_values
    assert_eq!(outcomes[3].confidence, 0.6);
    assert_eq!(outcomes[6].within_tolerance, Some(true));

    let block = metric_block(&outcomes, &[]).unwrap();
    assert_eq!(block["questions"], 7);
    assert_eq!(block["correct"], 4);
    approx(block["accuracy"].as_f64().unwrap(), 4.0 / 7.0, 1e-12);
    approx(block["choice"]["accuracy"].as_f64().unwrap(), 0.5, 1e-12);
    approx(
        block["noul"]["accuracy"].as_f64().unwrap(),
        2.0 / 3.0,
        1e-12,
    );
    approx(block["noul"]["brier"].as_f64().unwrap(), 0.27, 1e-12);
    approx(
        block["noul"]["mean_p_true_on_true_targets"]
            .as_f64()
            .unwrap(),
        0.9,
        1e-12,
    );
    approx(
        block["noul"]["mean_p_true_on_false_targets"]
            .as_f64()
            .unwrap(),
        0.6,
        1e-12,
    );
    approx(
        block["score"]["exact_accuracy"].as_f64().unwrap(),
        0.5,
        1e-12,
    );
    approx(
        block["score"]["within_tolerance_accuracy"]
            .as_f64()
            .unwrap(),
        1.0,
        1e-12,
    );
    approx(
        block["score"]["mean_absolute_error"].as_f64().unwrap(),
        0.35,
        1e-12,
    );
    approx(
        block["confidence"]["mean_on_correct"].as_f64().unwrap(),
        0.725,
        1e-12,
    );
    approx(
        block["confidence"]["mean_on_incorrect"].as_f64().unwrap(),
        1.9 / 3.0,
        1e-12,
    );

    // Selective prediction metrics (ECE, equal-mass ECE, Brier, AURC, margin, entropy)
    let sel = &block["selective_prediction"];
    assert!(sel["ece"].as_f64().unwrap().is_finite());
    assert!(sel["equal_mass_ece"].as_f64().unwrap().is_finite());
    assert!(sel["brier_toplabel"].as_f64().unwrap() >= 0.0);
    assert!(sel["aurc_confidence"].as_f64().unwrap() >= 0.0);
    assert!(sel["aurc_probability_margin"].as_f64().unwrap() >= 0.0);
    assert!(sel["aurc_entropy_concentration"].as_f64().unwrap() >= 0.0);
    assert!(sel["mean_margin_on_correct"].as_f64().unwrap() > 0.0);
    assert!(sel["mean_margin_on_incorrect"].as_f64().unwrap() > 0.0);
    assert!(sel["mean_normalized_entropy_on_correct"].as_f64().unwrap() >= 0.0);
    assert!(
        sel["mean_normalized_entropy_on_incorrect"]
            .as_f64()
            .unwrap()
            >= 0.0
    );

    // Reliability bins
    let rel = block["reliability"].as_array().unwrap();
    assert_eq!(rel.len(), 5);
    assert_eq!(rel[0]["count"], 0);
    assert_eq!(rel[2]["count"], 1);
    assert_eq!(rel[3]["count"], 4);
    approx(rel[3]["accuracy"].as_f64().unwrap(), 0.75, 1e-12);
    assert_eq!(rel[4]["count"], 2);
    approx(rel[4]["accuracy"].as_f64().unwrap(), 0.5, 1e-12);

    // Majority baseline
    let base = &block["majority_baseline"];
    assert_eq!(base["choice"]["label"], "a");
    assert_eq!(base["noul"]["label"], false);
    assert_eq!(base["score"]["label"], 1);
    approx(
        base["combined_accuracy"].as_f64().unwrap(),
        4.0 / 7.0,
        1e-12,
    );

    // Ranking scoring (prefix order + concordant pairs)
    let ranking = SuiteRanking {
        name: "documents".to_owned(),
        question_ids: vec![
            "q1".to_owned(),
            "q2".to_owned(),
            "q3".to_owned(),
            "q4".to_owned(),
        ],
        expected_order: vec!["q1".to_owned(), "q2".to_owned()],
    };
    let answers = json!({
        "q1": {"type": "noul", "noul": 0.9},
        "q2": {"type": "noul", "noul": 0.7},
        "q3": {"type": "noul", "noul": 0.8},
        "q4": {"type": "noul", "noul": 0.1},
    });
    let rank_out = score_ranking("s", &case, &ranking, answers.as_object().unwrap()).unwrap();
    assert_eq!(rank_out.predicted_order, vec!["q1", "q3", "q2", "q4"]);
    assert!(rank_out.top1_hit);
    assert_eq!(rank_out.total_pairs, 5);
    assert_eq!(rank_out.concordant_pairs, 4);
    let rank_block = metric_block(&[], std::slice::from_ref(&rank_out)).unwrap();
    approx(
        rank_block["ranking"]["top1_accuracy"].as_f64().unwrap(),
        1.0,
        1e-12,
    );
    approx(
        rank_block["ranking"]["pairwise_agreement"]
            .as_f64()
            .unwrap(),
        0.8,
        1e-12,
    );

    // build_suite_summary structure
    let dir = tempdir().unwrap();
    let suite_path = dir.path().join("fixture.json");
    fs::write(&suite_path, sample_suite_doc().to_string()).unwrap();
    let suites = load_suites(&[suite_path]).unwrap();
    let summary =
        build_suite_summary(&suites, &outcomes, &[rank_out], &[], &[10.0, 20.0], 0, 100).unwrap();
    assert_eq!(summary["totals"]["generated_tokens"], 0);
    assert_eq!(summary["totals"]["input_tokens"], 100);
    assert_eq!(summary["totals"]["scored_questions"], 7);
    assert_eq!(summary["request_latency_ms"]["n"], 2);
}

#[test]
fn usecase_suite_validation_rejects_bad_suites() {
    let dir = tempdir().unwrap();
    let check_bad = |name: &str, mutator: fn(&mut Value), expected_substr: &str| {
        let mut doc = sample_suite_doc();
        mutator(&mut doc);
        let path = dir.path().join(format!("{name}.json"));
        fs::write(&path, doc.to_string()).unwrap();
        let err = load_suites(&[path]).unwrap_err();
        assert!(
            err.to_string().contains(expected_substr),
            "case {name}: expected {expected_substr:?} in {:?}",
            err.to_string()
        );
    };

    check_bad(
        "missing_target",
        |d| {
            d["cases"][0]["targets"]
                .as_object_mut()
                .unwrap()
                .remove("route");
        },
        "do not cover questions",
    );
    check_bad(
        "wrong_type",
        |d| {
            d["cases"][0]["targets"]["route"] = json!({"type": "noul", "expected": true});
        },
        "but the question is",
    );
    check_bad(
        "unknown_option",
        |d| {
            d["cases"][0]["targets"]["route"]["expected"] = json!("shipping");
        },
        "unknown option",
    );
    check_bad(
        "score_oob",
        |d| {
            d["cases"][2]["targets"]["severity"]["expected_level"] = json!(3);
        },
        "outside 0..2",
    );
    check_bad(
        "ranking_non_noul",
        |d| {
            d["cases"][2]["rankings"][0]["question_ids"][1] = json!("severity");
        },
        "is not a noul question",
    );
    check_bad(
        "model_set",
        |d| {
            d["cases"][0]["request"]["model"] = json!("other-model");
        },
        "must not set 'model'",
    );
    check_bad(
        "bad_difficulty",
        |d| {
            d["cases"][0]["difficulty"] = json!("trivial");
        },
        "difficulty must be one of",
    );
    check_bad(
        "dup_case",
        |d| {
            d["cases"][1]["name"] = json!("alpha");
        },
        "case names must be unique",
    );
}

#[tokio::test]
async fn usecase_suites_allow_gpu_guard_and_offline_cpu_worker_runner() {
    let dir = tempdir().unwrap();
    let suites_dir = dir.path().join("suites");
    fs::create_dir(&suites_dir).unwrap();
    let suite_path = suites_dir.join("fixture.json");
    fs::write(&suite_path, sample_suite_doc().to_string()).unwrap();

    // Missing --allow-gpu refused before creating output directory
    let out_blocked = dir.path().join("out-blocked");
    let blocked_opts = UseCaseSuitesOptions {
        suites: vec![suites_dir.clone()],
        out: out_blocked.clone(),
        allow_gpu: false,
        ..UseCaseSuitesOptions::default()
    };
    let err = run_usecase_suites(&blocked_opts).await.unwrap_err();
    assert_eq!(err.exit_code(), 2);
    assert!(err.to_string().contains("--allow-gpu"));
    assert!(!out_blocked.exists());

    // End-to-end offline execution against CPU worker.py fixture
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        let bundle_dir = dir.path().join("bundle");
        fs::create_dir(&bundle_dir).unwrap();
        let worker = bundle_dir.join("worker");
        fs::write(&worker, WORKER_SCRIPT).unwrap();
        fs::set_permissions(&worker, fs::Permissions::from_mode(0o700)).unwrap();
        let model = bundle_dir.join("model");
        fs::write(&model, GEMMA).unwrap();
        let runtime = bundle_dir.join("runtime");
        fs::create_dir(&runtime).unwrap();
        fs::write(runtime.join("lib"), b"fixture").unwrap();
        let inventory = json!({"lib": sha256_hex(b"fixture")});
        let manifest_path = bundle_dir.join("build.json");
        fs::write(
            &manifest_path,
            json!({
                "schema_version": 2,
                "executable": "worker",
                "executable_sha256": sha256_hex(WORKER_SCRIPT),
                "runtime_dir": "runtime",
                "runtime_sha256": inventory,
                "runtime_bundle_sha256": sha256_hex(inventory.to_string()),
                "execution_mode": "full",
                "generated_tokens": 0,
                "callbacks_enabled": false,
                "llama_revision": "fixture",
            })
            .to_string(),
        )
        .unwrap();

        let out_dir = dir.path().join("out-ok");
        let extra_log = dir.path().join("extra.log");
        let opts = UseCaseSuitesOptions {
            suites: vec![suites_dir.clone()],
            out: out_dir.clone(),
            worker: Some(worker.clone()),
            manifest: manifest_path.clone(),
            model_path: model.clone(),
            extra_log: Some(extra_log),
            allow_gpu: true,
            ..UseCaseSuitesOptions::default()
        };
        let cfg = NativeConfig {
            manifest: manifest_path,
            worker: Some(worker),
            model,
            gpu: false,
            log: dir.path().join("worker.log"),
            ..NativeConfig::default()
        };

        let summary = run_usecase_suites_with_config(&opts, cfg.clone())
            .await
            .unwrap();
        assert_eq!(summary["totals"]["cases"], 3);
        assert_eq!(summary["totals"]["errored_cases"], 1);
        assert_eq!(summary["totals"]["scored_questions"], 5);
        assert_eq!(summary["totals"]["generated_tokens"], 0);
        assert_eq!(summary["errored_cases"][0]["case"], "beta");

        let manifest: Value =
            serde_json::from_str(&fs::read_to_string(out_dir.join("run.json")).unwrap()).unwrap();
        assert_eq!(manifest["state"], "complete");
        assert_eq!(manifest["errored_cases"], 1);
        assert_eq!(manifest["questions"], 6);

        let obs_lines: Vec<Value> = fs::read_to_string(out_dir.join("observations.jsonl"))
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(obs_lines.len(), 3);
        assert_eq!(obs_lines[0]["status"], "ok");
        assert_eq!(obs_lines[1]["status"], "error");
        assert_eq!(obs_lines[2]["status"], "ok");
        assert_eq!(obs_lines[0]["response"]["usage"]["output_tokens"], 0);

        // Existing output directory is refused
        let dup_err = run_usecase_suites_with_config(&opts, cfg)
            .await
            .unwrap_err();
        assert_eq!(dup_err.exit_code(), 2);
    }
}

// ---------------------------------------------------------------------------
// 7. CLI --help & offline command smoke checks (feature = "cli")
// ---------------------------------------------------------------------------

#[cfg(feature = "cli")]
mod cli_smoke_tests {
    use super::*;

    fn sidepull_bin() -> &'static str {
        env!("CARGO_BIN_EXE_sidepull")
    }

    #[test]
    fn cli_help_smoke_for_all_phase5b_subcommands() {
        let commands: &[&[&str]] = &[
            &["compare", "--help"],
            &["compare", "fallback", "--help"],
            &["compare", "observations", "--help"],
            &["compare", "competitor-outcomes", "--help"],
            &["research", "--help"],
            &["research", "train-tuned-lens", "--help"],
            &["research", "qualify-snapshots", "--help"],
            &["research", "run-usecase-suites", "--help"],
            #[cfg(feature = "server")]
            &["research", "steer-guardrail", "--help"],
        ];

        for args in commands {
            let out = Command::new(sidepull_bin()).args(*args).output().unwrap();
            assert!(
                out.status.success(),
                "command {:?} failed: stderr={}",
                args,
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    #[test]
    fn cli_gpu_guards_return_exit_code_2() {
        let dir = tempdir().unwrap();
        let dummy = dir.path().join("dummy");
        fs::write(&dummy, "{}").unwrap();

        let qualify = Command::new(sidepull_bin())
            .args(["research", "qualify-snapshots", "--bundle"])
            .arg(&dummy)
            .arg("--model")
            .arg(&dummy)
            .output()
            .unwrap();
        assert_eq!(qualify.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&qualify.stderr).contains("--allow-gpu"));

        let suites = Command::new(sidepull_bin())
            .args(["research", "run-usecase-suites", "--suites"])
            .arg(&dummy)
            .arg("--out")
            .arg(dir.path().join("out"))
            .output()
            .unwrap();
        assert_eq!(suites.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&suites.stderr).contains("--allow-gpu"));

        #[cfg(feature = "server")]
        {
            let suite_file = dir.path().join("guard.json");
            fs::write(
                &suite_file,
                json!({
                    "cases": [
                        {"name": "c1", "request": {"state": "s", "questions": {}}, "targets": {}},
                        {"name": "c2", "request": {"state": "s", "questions": {}}, "targets": {}}
                    ]
                })
                .to_string(),
            )
            .unwrap();

            let dry = Command::new(sidepull_bin())
                .args(["research", "steer-guardrail", "--suite"])
                .arg(&suite_file)
                .args(["--extract-cases", "1", "--dry-run"])
                .output()
                .unwrap();
            assert!(
                dry.status.success(),
                "dry-run failed: {}",
                String::from_utf8_lossy(&dry.stderr)
            );

            let live_refused = Command::new(sidepull_bin())
                .args(["research", "steer-guardrail", "--suite"])
                .arg(&suite_file)
                .args(["--extract-cases", "1"])
                .output()
                .unwrap();
            assert_eq!(live_refused.status.code(), Some(2));
            assert!(String::from_utf8_lossy(&live_refused.stderr).contains("--allow-gpu"));
        }
    }

    #[test]
    fn cli_compare_and_train_tuned_lens_execute_offline() {
        let dir = tempdir().unwrap();
        let seq = dir.path().join("seq.json");
        let bat = dir.path().join("bat.json");
        let out = dir.path().join("cmp.json");
        let payload = json!({
            "batched_fallback": {
                "kv_cells": 9000,
                "batched_context": 8192,
                "evaluation": {"mode": "sequential", "fallback": "context"},
                "prompt_tokens": {"q1": 100},
                "raw_label_logits": {"q1": [1.0, 0.0]},
                "probabilities": {"q1": {"a": 0.7310585786300049, "b": 0.2689414213699951}}
            }
        });
        fs::write(&seq, payload.to_string()).unwrap();
        fs::write(&bat, payload.to_string()).unwrap();

        let cmp = Command::new(sidepull_bin())
            .args(["compare", "fallback", "--sequential"])
            .arg(&seq)
            .arg("--batched")
            .arg(&bat)
            .arg("--out")
            .arg(&out)
            .output()
            .unwrap();
        assert!(
            cmp.status.success(),
            "compare fallback failed: {}",
            String::from_utf8_lossy(&cmp.stderr)
        );
        let stdout_json: Value = serde_json::from_slice(&cmp.stdout).unwrap();
        assert_eq!(stdout_json["bit_identical_logits"], true);
        assert!(out.is_file());

        // Also smoke-test `research train-tuned-lens` CLI end-to-end
        let samples = dir.path().join("samples.jsonl");
        let lens_out = dir.path().join("lens.json");
        let lens_summary = dir.path().join("lens-summary.json");
        let rows: Vec<String> = (0..8)
            .map(|i| {
                let x = (i + 1) as f64;
                let h18 = [x, x * 0.5, -x * 0.25, 1.0];
                let h30 = [x + 0.1, x * 0.5 - 0.1, -x * 0.25 + 0.05, 1.0];
                let mean_sq = h30.iter().map(|v| v * v).sum::<f64>() / 4.0;
                let rms = (mean_sq + 1e-6).sqrt();
                let normed: Vec<f64> = h30.iter().map(|v| v / rms).collect();
                let split = if i < 6 { "train" } else { "val" };
                json!({
                    "h18": h18,
                    "h30": h30,
                    "last_normalized": normed,
                    "label_logits": [2.0, -1.0],
                    "split": split
                })
                .to_string()
            })
            .collect();
        fs::write(&samples, rows.join("\n") + "\n").unwrap();
        let train = Command::new(sidepull_bin())
            .args(["research", "train-tuned-lens", "--samples"])
            .arg(&samples)
            .args(["--model-sha256", &"a".repeat(64)])
            .args(["--label-token-ids", "10,11"])
            .arg("--output")
            .arg(&lens_out)
            .arg("--summary-output")
            .arg(&lens_summary)
            .output()
            .unwrap();
        assert!(
            train.status.success(),
            "train-tuned-lens failed: {}",
            String::from_utf8_lossy(&train.stderr)
        );
        assert!(lens_out.is_file());
        assert!(lens_summary.is_file());
    }

    #[test]
    fn cli_train_tuned_lens_verifies_gguf_model_sha256_and_supports_f32_f16_q8_0() {
        let dir = tempdir().unwrap();
        let cases = build_synthetic_gguf_head_cases(dir.path());

        // Matching --model-sha256 succeeds via CLI for F32, F16, and Q8_0 GGUF head files
        for case in &cases {
            let out_dir = dir.path().join(format!("cli-ok-{}", case.label));
            let lens_out = out_dir.join("lens.json");
            let lens_summary = out_dir.join("summary.json");
            let token_csv = case
                .token_ids
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(",");

            let res = Command::new(sidepull_bin())
                .args(["research", "train-tuned-lens", "--samples"])
                .arg(&case.samples_path)
                .arg("--model")
                .arg(&case.gguf_path)
                .args(["--model-sha256", &case.model_sha])
                .args(["--label-token-ids", &token_csv])
                .args([
                    "--ridge-alpha",
                    "0.05",
                    "--min-logit-margin",
                    "0.1",
                    "--min-entropy-concentration",
                    "0.05",
                ])
                .arg("--output")
                .arg(&lens_out)
                .arg("--summary-output")
                .arg(&lens_summary)
                .output()
                .unwrap();
            assert!(
                res.status.success(),
                "{} CLI failed (rc={:?}): {}",
                case.label,
                res.status.code(),
                String::from_utf8_lossy(&res.stderr)
            );
            assert!(lens_out.is_file());
            assert!(lens_summary.is_file());
            let artifact = TunedLensArtifact::load(&lens_out).unwrap();
            assert_eq!(artifact.model_sha256, case.model_sha);
            assert!(artifact.release_gates.passed);
            let summary: Value =
                serde_json::from_str(&fs::read_to_string(&lens_summary).unwrap()).unwrap();
            assert_eq!(summary["model_sha256"], case.model_sha);
        }

        // Mismatched and uppercase --model-sha256 fail with exit code 2 and write neither output
        let f32_case = &cases[0];
        let token_csv = f32_case
            .token_ids
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let wrong_sha = if f32_case.model_sha == "b".repeat(64) {
            "c".repeat(64)
        } else {
            "b".repeat(64)
        };
        let upper_sha = f32_case.model_sha.to_ascii_uppercase();

        for (tag, bad_sha, expected_substr) in [
            ("mismatch", wrong_sha.as_str(), "SHA-256 mismatch"),
            (
                "uppercase",
                upper_sha.as_str(),
                "64-character lowercase hex",
            ),
        ] {
            let out_dir = dir.path().join(format!("cli-fail-{tag}"));
            let lens_out = out_dir.join("lens.json");
            let lens_summary = out_dir.join("summary.json");
            let res = Command::new(sidepull_bin())
                .args(["research", "train-tuned-lens", "--samples"])
                .arg(&f32_case.samples_path)
                .arg("--model")
                .arg(&f32_case.gguf_path)
                .args(["--model-sha256", bad_sha])
                .args(["--label-token-ids", &token_csv])
                .arg("--output")
                .arg(&lens_out)
                .arg("--summary-output")
                .arg(&lens_summary)
                .output()
                .unwrap();
            assert_eq!(
                res.status.code(),
                Some(2),
                "{tag}: expected exit code 2, stderr={}",
                String::from_utf8_lossy(&res.stderr)
            );
            assert!(
                String::from_utf8_lossy(&res.stderr).contains(expected_substr),
                "{tag}: stderr did not contain {expected_substr:?}: {}",
                String::from_utf8_lossy(&res.stderr)
            );
            assert!(!lens_out.exists(), "{tag}: --output must not exist");
            assert!(
                !lens_summary.exists(),
                "{tag}: --summary-output must not exist"
            );
            assert!(!out_dir.exists(), "{tag}: output dir must not be created");
        }
    }

    #[test]
    fn cli_compare_rejects_integrity_violations_without_writing_output() {
        let dir = tempdir().unwrap();
        let base = vec![
            make_full_compare_row("s1", "c1", GEMMA, "Invoice #1", (0.8, 0.2), 0.9),
            make_full_compare_row("s2", "c2", GEMMA, "Invoice #2", (0.7, 0.3), 0.8),
        ];
        let left_path = dir.path().join("left.jsonl");
        write_jsonl_rows(&left_path, &base);

        // Positive CLI checks: reversed order (both) and shared subset (competitor-outcomes)
        let rev_path = dir.path().join("rev.jsonl");
        write_jsonl_rows(&rev_path, &[base[1].clone(), base[0].clone()]);
        for op in ["observations", "competitor-outcomes"] {
            let out = dir.path().join(format!("ok-{op}-rev.json"));
            let res = Command::new(sidepull_bin())
                .args(["compare", op, "--left"])
                .arg(&left_path)
                .arg("--right")
                .arg(&rev_path)
                .arg("--out")
                .arg(&out)
                .output()
                .unwrap();
            assert!(
                res.status.success(),
                "{op} rev failed: {}",
                String::from_utf8_lossy(&res.stderr)
            );
            assert!(out.is_file());
        }

        let subset_path = dir.path().join("subset.jsonl");
        write_jsonl_rows(&subset_path, &[base[0].clone()]);
        let sub_out = dir.path().join("ok-subset.json");
        let sub_res = Command::new(sidepull_bin())
            .args(["compare", "competitor-outcomes", "--left"])
            .arg(&left_path)
            .arg("--right")
            .arg(&subset_path)
            .arg("--out")
            .arg(&sub_out)
            .output()
            .unwrap();
        assert!(
            sub_res.status.success(),
            "subset failed: {}",
            String::from_utf8_lossy(&sub_res.stderr)
        );
        assert!(sub_out.is_file());

        // Negative CLI checks: must exit 2 and NOT create --out
        let mut changed_order = base.clone();
        reverse_json_object_keys(
            &mut changed_order[0]["request"]["questions"]["q_choice"]["criteria"],
        );
        let changed_order_path = dir.path().join("changed-order.jsonl");
        write_jsonl_rows(&changed_order_path, &changed_order);

        let mut wrong_gold = base.clone();
        wrong_gold[0]["outcomes"][0]["expected"] = json!("b");
        wrong_gold[0]["outcomes"][0]["correct"] = json!(false);
        let wrong_gold_path = dir.path().join("wrong-gold.jsonl");
        write_jsonl_rows(&wrong_gold_path, &wrong_gold);

        let neg_cases: Vec<(&str, &str, &Path, &[&str])> = vec![
            (
                "obs-changed-order",
                "observations",
                &changed_order_path,
                &[],
            ),
            (
                "co-identical-names",
                "competitor-outcomes",
                &left_path,
                &["--left-name", "one", "--right-name", "one"],
            ),
            (
                "co-wrong-gold",
                "competitor-outcomes",
                &wrong_gold_path,
                &[],
            ),
        ];

        for (tag, op, right, extra) in neg_cases {
            let out = dir.path().join(format!("fail-{tag}.json"));
            let res = Command::new(sidepull_bin())
                .args(["compare", op, "--left"])
                .arg(&left_path)
                .arg("--right")
                .arg(right)
                .arg("--out")
                .arg(&out)
                .args(extra)
                .output()
                .unwrap();
            assert_eq!(
                res.status.code(),
                Some(2),
                "{tag}: expected exit 2, stderr={}",
                String::from_utf8_lossy(&res.stderr)
            );
            assert!(
                String::from_utf8_lossy(&res.stderr).starts_with("error:"),
                "{tag}: stderr={}",
                String::from_utf8_lossy(&res.stderr)
            );
            assert!(!out.exists(), "{tag}: --out must not be written on error");
        }
    }

    #[test]
    fn cli_compare_competitor_outcomes_rejects_stale_correct_without_writing_output() {
        let dir = tempdir().unwrap();
        let rows = vec![
            make_full_compare_row("s1", "c_true", GEMMA, "Invoice #1", (0.85, 0.15), 0.9),
            json!({
                "suite": "s1",
                "case": "c_false",
                "status": "ok",
                "outcomes": [
                    {
                        "qid": "q_choice_false",
                        "type": "choice",
                        "expected": "a",
                        "got": "b",
                        "correct": false,
                        "confidence": 0.70,
                        "probabilities": {"a": 0.30, "b": 0.70}
                    },
                    {
                        "qid": "q_noul_false",
                        "type": "noul",
                        "expected": true,
                        "got": false,
                        "correct": false,
                        "confidence": 0.80,
                        "probabilities": {"true": 0.20, "false": 0.80}
                    },
                    {
                        "qid": "q_score_false",
                        "type": "score",
                        "expected": 2,
                        "got": 1,
                        "correct": false,
                        "confidence": 0.60,
                        "probabilities": {"0": 0.10, "1": 0.60, "2": 0.30},
                        "score": 1.20,
                        "within_tolerance": true
                    }
                ]
            }),
        ];
        let orig_path = dir.path().join("orig.jsonl");
        write_jsonl_rows(&orig_path, &rows);

        // Positive: matching orig vs orig succeeds and writes --out
        let ok_out = dir.path().join("ok-orig.json");
        let ok_res = Command::new(sidepull_bin())
            .args(["compare", "competitor-outcomes", "--left"])
            .arg(&orig_path)
            .arg("--right")
            .arg(&orig_path)
            .arg("--out")
            .arg(&ok_out)
            .output()
            .unwrap();
        assert!(
            ok_res.status.success(),
            "orig vs orig failed: {}",
            String::from_utf8_lossy(&ok_res.stderr)
        );
        assert!(ok_out.is_file());

        // Negative: flipped correct true->false and false->true across choice, noul, score
        for (tag, row_idx, out_idx, flipped_val) in [
            ("choice-t2f", 0usize, 0usize, false),
            ("noul-t2f", 0usize, 1usize, false),
            ("score-t2f", 0usize, 2usize, false),
            ("choice-f2t", 1usize, 0usize, true),
            ("noul-f2t", 1usize, 1usize, true),
            ("score-f2t", 1usize, 2usize, true),
        ] {
            let mut flipped = rows.clone();
            flipped[row_idx]["outcomes"][out_idx]["correct"] = json!(flipped_val);
            let flipped_path = dir.path().join(format!("flipped-{tag}.jsonl"));
            write_jsonl_rows(&flipped_path, &flipped);

            let out = dir.path().join(format!("fail-{tag}.json"));
            let res = Command::new(sidepull_bin())
                .args(["compare", "competitor-outcomes", "--left"])
                .arg(&orig_path)
                .arg("--right")
                .arg(&flipped_path)
                .arg("--out")
                .arg(&out)
                .output()
                .unwrap();
            assert_eq!(
                res.status.code(),
                Some(2),
                "{tag}: expected exit 2, stderr={}",
                String::from_utf8_lossy(&res.stderr)
            );
            let stderr = String::from_utf8_lossy(&res.stderr);
            assert!(
                stderr.starts_with("error:") && stderr.contains("contradicts"),
                "{tag}: stderr={stderr}"
            );
            assert!(!out.exists(), "{tag}: --out must not be written on error");
        }
    }
}
