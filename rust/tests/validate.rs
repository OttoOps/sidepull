//! Offline integration and unit tests for Phase 4b validation and parity drivers
//! (`sidepull::validate` and `sidepull validate <subcommand>`).
//!
//! Zero external network, zero GPU, zero real model workers.

mod support;

use axum::{
    Json, Router,
    extract::{Path as AxumPath, Query, State},
    http::StatusCode,
    response::IntoResponse,
    routing::{get, post},
};
use base64::Engine as _;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use sidepull::{
    GEMMA, HarnessConfig, HarnessService, NativeConfig, PREPARED_VERSION, PROMPT_VERSION,
    harness_router, start_cleanup_task,
    validate::{
        ApiFailuresArgs, ApiV1Args, ApiV1RunOptions, ApiV2Args, CONTAMINATION_TARGET, Distribution,
        FROZEN_CASES_SHA256, FailureScenarioSpec, HarnessValidateArgs, HttpClient, InProcessServer,
        MODEL_ID, ParityArgs, TOLERANCE, audit_contamination_regime, audit_diagnostics,
        audit_response, benchmark_payload, compare_diagnostics, compare_distributions,
        compare_parity, contamination_payload, digest, distribution, failure_payload,
        fallback_payload, latency_summary, parity_question, parity_questions, parity_requests,
        parity_states, probability, run_api_failures, run_api_failures_scenario, run_api_v1,
        run_api_v1_with_config, run_api_v2, run_api_v2_client, run_harness_automatic_inner,
        run_harness_with_expiry_wait, run_parity, semantic_results, verify_parity_prepared,
    },
};
use std::{
    collections::{BTreeMap, HashMap},
    fs,
    net::SocketAddr,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};
use tempfile::{TempDir, tempdir};

fn sha256_hex(data: impl AsRef<[u8]>) -> String {
    format!("{:x}", Sha256::digest(data))
}

fn v1_fixture(model_id: &str, batched: bool) -> (TempDir, NativeConfig, PathBuf) {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let worker = root.join("worker");
    support::install_fixture_worker(&worker);
    let model = root.join("model");
    fs::write(&model, model_id).unwrap();
    let inventory = json!({"lib": sha256_hex(b"fixture")});
    fs::create_dir(root.join("runtime")).unwrap();
    fs::write(root.join("runtime/lib"), b"fixture").unwrap();
    let manifest_val = json!({
        "schema_version": 2,
        "executable": "worker",
        "executable_sha256": support::fixture_worker_sha256(),
        "runtime_dir": "runtime",
        "runtime_sha256": inventory,
        "runtime_bundle_sha256": sha256_hex(inventory.to_string()),
        "execution_mode": "full",
        "generated_tokens": 0,
        "callbacks_enabled": false,
        "llama_revision": "fixture",
    });
    let manifest = root.join("build.json");
    fs::write(&manifest, manifest_val.to_string()).unwrap();
    let config = NativeConfig {
        manifest,
        worker: Some(worker.clone()),
        model,
        model_sha256: Some(sha256_hex(model_id)),
        batched,
        log: root.join("fixture.log"),
        ..NativeConfig::default()
    };
    (dir, config, worker)
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

// ---------------------------------------------------------------------------
// 1. validate_api_v1 pure audit, distribution, tolerance & diagnostics tests
// ---------------------------------------------------------------------------

#[test]
fn api_v1_probability_and_distribution_validation() {
    assert_eq!(probability(&json!(0)).unwrap(), 0.0);
    assert_eq!(probability(&json!(1.0)).unwrap(), 1.0);
    assert!((probability(&json!(0.42)).unwrap() - 0.42).abs() < 1e-12);
    for bad in [
        json!(true),
        json!(false),
        json!("0.5"),
        json!(-0.01),
        json!(1.01),
        json!(null),
    ] {
        assert!(probability(&bad).is_err(), "expected error for {bad}");
    }

    // Choice preserves question criterion key order
    let choice_q = json!({
        "type": "choice",
        "criteria": {"z": "first", "a": "second"},
    });
    let choice_a = json!({
        "type": "choice",
        "choice": "z",
        "probabilities": {"z": 0.7, "a": 0.3},
        "confidence": 0.7,
    });
    let dist = distribution(&choice_q, &choice_a).unwrap();
    assert_eq!(dist.keys(), vec!["z", "a"]);
    assert_eq!(dist.argmax(), Some("z"));

    // Wrong argmax choice rejected
    let mut bad_choice = choice_a.clone();
    bad_choice["choice"] = json!("a");
    assert!(distribution(&choice_q, &bad_choice).is_err());

    // Sum outside tolerance rejected
    let mut bad_sum = choice_a.clone();
    bad_sum["probabilities"]["a"] = json!(0.31);
    assert!(distribution(&choice_q, &bad_sum).is_err());

    // Score verifies zero-based expected value and exact legend
    let score_q = json!({
        "type": "score",
        "criteria": ["low", "mid", "high"],
    });
    let score_a = json!({
        "type": "score",
        "score": 1.3,
        "legend": {"0": "low", "1": "mid", "2": "high"},
        "probabilities": {"0": 0.2, "1": 0.3, "2": 0.5},
        "confidence": 0.5,
    });
    let score_dist = distribution(&score_q, &score_a).unwrap();
    assert_eq!(score_dist.keys(), vec!["0", "1", "2"]);

    // Rescaled 0..100 score rejected
    let mut bad_score = score_a.clone();
    bad_score["score"] = json!(65.0);
    assert!(distribution(&score_q, &bad_score).is_err());

    // Noul rejects confidence field
    let noul_q = json!({"type": "noul", "instructions": "Is it true?"});
    let noul_a = json!({"type": "noul", "noul": 0.8});
    let noul_dist = distribution(&noul_q, &noul_a).unwrap();
    assert!((noul_dist.get("true").unwrap() - 0.8).abs() < 1e-12);
    assert!((noul_dist.get("false").unwrap() - 0.2).abs() < 1e-12);

    let bad_noul = json!({"type": "noul", "noul": 0.8, "confidence": 0.8});
    assert!(distribution(&noul_q, &bad_noul).is_err());
}

#[test]
fn api_v1_compare_distributions_strict_vs_batched() {
    let mut left = BTreeMap::new();
    left.insert(
        "q1".to_owned(),
        Distribution::new(vec![("green".to_owned(), 0.7), ("red".to_owned(), 0.3)]),
    );
    let mut within_tol = BTreeMap::new();
    within_tol.insert(
        "q1".to_owned(),
        Distribution::new(vec![
            ("green".to_owned(), 0.7 - 5e-7),
            ("red".to_owned(), 0.3 + 5e-7),
        ]),
    );
    let delta = compare_distributions(&left, &within_tol, None, true).unwrap();
    assert!(delta <= TOLERANCE);

    // Exceeds tolerance: strict fails, batched (strict = false) returns delta
    let mut drifted = BTreeMap::new();
    drifted.insert(
        "renamed_0".to_owned(),
        Distribution::new(vec![("green".to_owned(), 0.4), ("red".to_owned(), 0.6)]),
    );
    let mut mapping = BTreeMap::new();
    mapping.insert("q1".to_owned(), "renamed_0".to_owned());
    assert!(compare_distributions(&left, &drifted, Some(&mapping), true).is_err());
    let batched_delta = compare_distributions(&left, &drifted, Some(&mapping), false).unwrap();
    assert!((batched_delta - 0.3).abs() < 1e-12);
}

#[test]
fn api_v1_audit_response_diagnostics_and_contamination_regime() {
    let model_hash = sha256_hex("test-model");
    let prompt_hash = sha256_hex("prompt-1");
    let runtime_hash = sha256_hex("runtime-1");

    let logits = [2.0f64, 0.0f64];
    let e0 = 1.0f64;
    let e1 = (-2.0f64).exp();
    let p0 = e0 / (e0 + e1);
    let p1 = e1 / (e0 + e1);
    let entropy = (-(p0 * p0.ln() + p1 * p1.ln()) / 2.0f64.ln()).clamp(0.0, 1.0);

    let req = json!({
        "model": MODEL_ID,
        "state": "The flag is green.",
        "questions": {
            "c": {"type": "choice", "criteria": {"green": "green", "red": "red"}},
            "n": {"type": "noul", "instructions": "Green?"},
        },
    });
    let make_detail = |reused: u64, mode: &str, batch_seq: u64| {
        json!({
            "raw_label_logits": logits,
            "logit_margin": logits[0] - logits[1],
            "probability_margin": p0 - p1,
            "normalized_entropy": entropy,
            "token_mapping": {"A": 10, "B": 11},
            "coverage": 0.9,
            "full_vocabulary_argmax": {"token_id": 10, "logit": 2.0},
            "conditional_score_semantics": "softmax_over_allowed_single_token_labels_v1",
            "confidence_formula": "max_probability_v1",
            "prompt_sha256": prompt_hash,
            "prompt_version": PROMPT_VERSION,
            "cache_cleared": reused == 0,
            "prompt_tokens": 50,
            "processed_tokens": 50 - reused,
            "reused_tokens": reused,
            "evaluation_mode": mode,
            "batch_sequences": batch_seq,
            "timing_ms": 1.25,
            "model_sha256": model_hash,
            "runtime_sha256": runtime_hash,
            "execution_mode": "full",
            "generated_tokens": 0,
            "callbacks_enabled": false,
        })
    };
    let resp = json!({
        "model": MODEL_ID,
        "answers": {
            "c": {
                "type": "choice",
                "choice": "green",
                "probabilities": {"green": p0, "red": p1},
                "confidence": p0,
            },
            "n": {"type": "noul", "noul": p0},
        },
        "usage": {"input_tokens": 70, "output_tokens": 0},
        "diagnostics": {
            "c": make_detail(0, "sequential", 1),
            "n": make_detail(30, "sequential", 1),
        },
    });
    let dists = audit_response(&req, &resp).unwrap();
    assert_eq!(dists.len(), 2);
    audit_diagnostics(&req, &resp, &model_hash, false).unwrap();
    audit_contamination_regime(&req, &resp, false, "seq/wall").unwrap();

    // Nonzero generated_tokens rejected
    let mut bad_gen = resp.clone();
    bad_gen["diagnostics"]["c"]["generated_tokens"] = json!(1);
    assert!(audit_diagnostics(&req, &bad_gen, &model_hash, false).is_err());

    // Wrong model_sha256 rejected
    assert!(audit_diagnostics(&req, &resp, &sha256_hex("other"), false).is_err());

    // Batched contamination regime checks
    let mut batched_resp = resp.clone();
    batched_resp["evaluation"] = json!({"mode": "batched"});
    batched_resp["diagnostics"]["c"] = make_detail(0, "batched", 2);
    batched_resp["diagnostics"]["n"] = make_detail(30, "batched", 2);
    audit_diagnostics(&req, &batched_resp, &model_hash, true).unwrap();
    audit_contamination_regime(&req, &batched_resp, true, "batched/wall").unwrap();

    // Batched probe that fell back to sequential is rejected by audit_contamination_regime
    let mut fallback_resp = batched_resp.clone();
    fallback_resp["evaluation"] = json!({"mode": "sequential", "fallback": "context"});
    assert!(audit_contamination_regime(&req, &fallback_resp, true, "batched/fallback").is_err());

    // compare_diagnostics strict vs non-strict
    let mut shifted = resp.clone();
    shifted["diagnostics"]["c"]["raw_label_logits"] = json!([2.5, 0.0]);
    let mut map = BTreeMap::new();
    map.insert("c".to_owned(), "c".to_owned());
    assert!(compare_diagnostics(&resp, &shifted, &map, true).is_err());
    let raw_delta = compare_diagnostics(&resp, &shifted, &map, false).unwrap();
    assert!((raw_delta - 0.5).abs() < 1e-12);

    // semantic_results & latency_summary & frozen cases SHA-256
    let case = json!({
        "id": "smoke",
        "questions": req["questions"],
        "expected": {"c": "green", "n": true},
    });
    let sem = semantic_results(&case, &resp).unwrap();
    assert_eq!(sem.len(), 2);
    assert!(sem.iter().all(|r| r["correct"] == true));

    let lat = latency_summary(&[10.0, 20.0, 30.0, 40.0]);
    assert_eq!(lat["n"], 4);
    assert!((lat["mean_ms"].as_f64().unwrap() - 25.0).abs() < 1e-12);
    assert!((lat["median_ms"].as_f64().unwrap() - 25.0).abs() < 1e-12);
    assert!((lat["p95_ms"].as_f64().unwrap() - 38.5).abs() < 1e-12);

    let cases_path = repo_root().join("examples/api-v1-cases.json");
    assert_eq!(digest(&cases_path).unwrap(), FROZEN_CASES_SHA256);

    // Payload builders
    let bench = benchmark_payload(3, 5);
    assert_eq!(bench["questions"].as_object().unwrap().len(), 3);
    let cont_first = contamination_payload("flag", "target_first", 8);
    assert_eq!(
        cont_first["questions"]
            .as_object()
            .unwrap()
            .keys()
            .next()
            .map(String::as_str),
        Some(CONTAMINATION_TARGET)
    );
    let cont_last = contamination_payload("flag", "target_last", 8);
    assert_eq!(
        cont_last["questions"]
            .as_object()
            .unwrap()
            .keys()
            .next()
            .map(String::as_str),
        Some("sibling")
    );
    let fb = fallback_payload(6, 10);
    assert_eq!(fb["questions"].as_object().unwrap().len(), 6);
}

#[tokio::test]
async fn api_v1_refuses_missing_consent_and_runs_in_process_on_cpu_fixture() {
    let dir = tempdir().unwrap();
    let missing_consent = run_api_v1(&ApiV1Args {
        model: dir.path().join("model"),
        worker: dir.path().join("worker"),
        manifest: dir.path().join("build.json"),
        cases: repo_root().join("examples/api-v1-cases.json"),
        out: dir.path().join("out"),
        extra_log: None,
        threads: NativeConfig::DEFAULT_THREADS,
        allow_cpu: false,
        allow_gpu: false,
        batched: false,
        batched_context: 8192,
    })
    .await
    .unwrap_err();
    assert_eq!(missing_consent.exit_code(), 2);
    assert!(missing_consent.message().contains("--allow-gpu"));

    // End-to-end in-process validation against CPU fake worker (no GPU, no port bound)
    let (_fix_dir, config, worker) = v1_fixture(MODEL_ID, false);
    let cases_path = dir.path().join("mini-cases.json");
    fs::write(
        &cases_path,
        json!({
            "schema_version": 1,
            "model": MODEL_ID,
            "cases": [{
                "id": "mini-smoke",
                "state": "The flag is green and the receipt is attached.",
                "questions": {
                    "route": {
                        "type": "choice",
                        "instructions": "Choose route",
                        "criteria": {"billing": "billing", "support": "support"}
                    },
                    "attached": {
                        "type": "noul",
                        "instructions": "Is the receipt attached?"
                    },
                    "severity": {
                        "type": "score",
                        "criteria": ["low", "medium", "high"]
                    }
                },
                "expected": {"route": "billing", "attached": true, "severity": 0}
            }]
        })
        .to_string(),
    )
    .unwrap();
    let out_dir = dir.path().join("v1-evidence");
    let opts = ApiV1RunOptions {
        cases: cases_path,
        out: out_dir.clone(),
        worker,
        extra_log: None,
        batched: false,
        batched_context: 8192,
        check_frozen_hash: false,
        verify_worker_exe: false,
        sample_gpu: false,
        run_contamination: false,
        run_fallback: true,
        run_overlap: false,
        run_benchmarks: false,
        assert_plain_markup_green: false,
        assert_reused_tokens: true,
    };
    let summary = run_api_v1_with_config(config, opts).await.unwrap();
    assert_eq!(summary["generated_tokens"], 0);
    assert!(summary["reused_input_tokens"].as_u64().unwrap() > 0);
    assert_eq!(summary["isolation"]["asserted_exactly_zero"], true);
    assert_eq!(summary["isolation"]["maximum_probability_delta"], 0.0);
    assert_eq!(summary["isolation"]["maximum_raw_logit_delta"], 0.0);
    for file in [
        "run.json",
        "models.json",
        "health-ready.json",
        "health-after-rejections.json",
        "health-after-shutdown.json",
        "observations.jsonl",
        "summary.json",
    ] {
        assert!(out_dir.join(file).is_file(), "missing evidence file {file}");
    }
    let run_manifest: Value =
        serde_json::from_str(&fs::read_to_string(out_dir.join("run.json")).unwrap()).unwrap();
    assert_eq!(run_manifest["state"], "complete");
    assert_eq!(run_manifest["worker_reaped"], true);
}

// ---------------------------------------------------------------------------
// 2. validate_api_failures offline tests (guard + timeout 408 + SIGKILL 500)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn api_failures_refuses_missing_consent_and_exercises_timeout_and_kill() {
    let dir = tempdir().unwrap();
    let err = run_api_failures(&ApiFailuresArgs {
        model: dir.path().join("model"),
        worker: dir.path().join("worker"),
        manifest: dir.path().join("build.json"),
        out: dir.path().join("out"),
        extra_log: None,
        threads: NativeConfig::DEFAULT_THREADS,
        allow_cpu: false,
        allow_gpu: false,
    })
    .await
    .unwrap_err();
    assert_eq!(err.exit_code(), 2);
    assert!(err.message().contains("--allow-gpu"));

    // Scenario 1: request timeout -> 408 + child reaped + 529
    let (_d1, mut cfg1, worker1) = v1_fixture(MODEL_ID, false);
    cfg1.request_timeout = Duration::from_millis(100);
    let hang_payload = json!({
        "model": MODEL_ID,
        "state": "The flag is green.",
        "questions": {
            "hang": {
                "type": "choice",
                "criteria": {"green": "green", "red": "red"}
            }
        }
    });
    let timeout_rec = run_api_failures_scenario(&FailureScenarioSpec {
        name: "timeout-408".to_owned(),
        config: cfg1,
        worker_path: worker1,
        verify_exe: cfg!(target_os = "linux"),
        kill_child: false,
        expected_status: 408,
        expected_code: "timeout".to_owned(),
        warm_payload: failure_payload(1),
        fail_payload: hang_payload,
        after_payload: failure_payload(1),
    })
    .await
    .unwrap();
    assert_eq!(timeout_rec["failure_status"], 408);
    assert_eq!(timeout_rec["child_reaped"], true);
    assert_eq!(timeout_rec["health_after"][0], 529);
    assert_eq!(timeout_rec["next_request"][0], 529);

    // Scenario 2: kill child by exact PID -> 500 + child reaped + 529
    let (_d2, cfg2, worker2) = v1_fixture(MODEL_ID, false);
    let killed_rec = run_api_failures_scenario(&FailureScenarioSpec {
        name: "worker-killed-500".to_owned(),
        config: cfg2,
        worker_path: worker2,
        verify_exe: cfg!(target_os = "linux"),
        kill_child: true,
        expected_status: 500,
        expected_code: "internal_error".to_owned(),
        warm_payload: failure_payload(1),
        fail_payload: failure_payload(2),
        after_payload: failure_payload(1),
    })
    .await
    .unwrap();
    assert_eq!(killed_rec["warm_request_status"], 200);
    assert_eq!(killed_rec["failure_status"], 500);
    assert_eq!(killed_rec["child_reaped"], true);
    assert_eq!(killed_rec["health_after"][0], 529);
    assert_eq!(killed_rec["next_request"][0], 529);
}

// ---------------------------------------------------------------------------
// 3. Mock /v2 snapshot server supporting split18-30-v1 AND full-v1 (42 blocks)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct MockSnap {
    completed_blocks: u64,
    boundary: String,
    parent: Option<String>,
    context_parent: Option<String>,
    state_repr: String,
}

struct MockV2State {
    profile: String,
    checkpoints: Vec<u64>,
    final_block: u64,
    vectors: Vec<String>,
    force_wrong_answer: bool,
    next_id: AtomicU64,
    snaps: Mutex<HashMap<String, MockSnap>>,
    promotions: Mutex<HashMap<String, String>>,
}

impl MockV2State {
    fn split18_30() -> Arc<Self> {
        Arc::new(Self {
            profile: "split18-30-v1".to_owned(),
            checkpoints: vec![18, 30],
            final_block: 30,
            vectors: vec![
                "h18".to_owned(),
                "h30".to_owned(),
                "last_normalized".to_owned(),
            ],
            force_wrong_answer: false,
            next_id: AtomicU64::new(1),
            snaps: Mutex::new(HashMap::new()),
            promotions: Mutex::new(HashMap::new()),
        })
    }

    fn full_42() -> Arc<Self> {
        Arc::new(Self {
            profile: "full-v1".to_owned(),
            checkpoints: vec![42],
            final_block: 42,
            vectors: vec!["final".to_owned(), "last_normalized".to_owned()],
            force_wrong_answer: false,
            next_id: AtomicU64::new(1),
            snaps: Mutex::new(HashMap::new()),
            promotions: Mutex::new(HashMap::new()),
        })
    }

    fn snap_count(&self) -> usize {
        self.snaps.lock().unwrap().len()
    }
}

fn mock_answer(state_repr: &str, question: &Value, force_wrong: bool) -> Value {
    match question["type"].as_str().unwrap_or("") {
        "choice" => {
            let criteria = question["criteria"].as_object().unwrap();
            let keys: Vec<&String> = criteria.keys().collect();
            let preferred = if !force_wrong && criteria.contains_key("missing_refund") {
                Some("missing_refund")
            } else {
                None
            };
            let digest = Sha256::digest(format!("{state_repr}:{question}").as_bytes());
            let seed = u64::from_le_bytes(digest[..8].try_into().unwrap());
            let mut weights = Vec::with_capacity(keys.len());
            for (idx, k) in keys.iter().enumerate() {
                let w = if preferred == Some(k.as_str()) {
                    500.0
                } else {
                    (((seed.wrapping_add((idx as u64 + 1) * 17)) % 50) + 5) as f64
                };
                weights.push(w);
            }
            if force_wrong && criteria.contains_key("missing_refund") {
                for (idx, k) in keys.iter().enumerate() {
                    if k.as_str() == "missing_refund" {
                        weights[idx] = 1.0;
                    } else {
                        weights[idx] = 100.0;
                    }
                }
            }
            let sum: f64 = weights.iter().sum();
            let mut probs = Map::new();
            let mut best_idx = 0usize;
            let mut best_p = -1.0f64;
            for (idx, key) in keys.iter().enumerate() {
                let p = weights[idx] / sum;
                if p > best_p {
                    best_p = p;
                    best_idx = idx;
                }
                probs.insert((*key).clone(), json!(p));
            }
            json!({
                "type": "choice",
                "choice": keys[best_idx],
                "probabilities": Value::Object(probs),
                "confidence": best_p,
            })
        }
        "score" => {
            let criteria = question["criteria"].as_array().unwrap();
            let digest = Sha256::digest(format!("{state_repr}:{question}").as_bytes());
            let seed = u64::from_le_bytes(digest[..8].try_into().unwrap());
            let mut weights = Vec::with_capacity(criteria.len());
            for idx in 0..criteria.len() {
                weights.push((((seed.wrapping_add((idx as u64 + 1) * 31)) % 89) + 5) as f64);
            }
            let sum: f64 = weights.iter().sum();
            let mut legend = Map::new();
            let mut probs = Map::new();
            let mut score = 0.0f64;
            let mut best_p = -1.0f64;
            for (idx, desc) in criteria.iter().enumerate() {
                let p = weights[idx] / sum;
                score += idx as f64 * p;
                if p > best_p {
                    best_p = p;
                }
                legend.insert(idx.to_string(), desc.clone());
                probs.insert(idx.to_string(), json!(p));
            }
            json!({
                "type": "score",
                "score": score,
                "legend": Value::Object(legend),
                "probabilities": Value::Object(probs),
                "confidence": best_p,
            })
        }
        _ => {
            let digest = Sha256::digest(format!("{state_repr}:{question}").as_bytes());
            let seed = u64::from_le_bytes(digest[..8].try_into().unwrap());
            let p = (((seed % 80) + 10) as f64) / 100.0;
            json!({"type": "noul", "noul": p})
        }
    }
}

fn mock_v2_router(state: Arc<MockV2State>) -> Router {
    Router::new()
        .route(
            "/health",
            get(|| async { Json(json!({"status": "ok", "model": GEMMA})) }),
        )
        .route(
            "/v2/models",
            get(|State(s): State<Arc<MockV2State>>| async move {
                let ops = if s.checkpoints.len() > 1 {
                    json!(["continue", "promote", "inspect"])
                } else {
                    json!(["continue", "inspect"])
                };
                Json(json!({
                    "models": [{
                        "id": GEMMA,
                        "profile": s.profile,
                        "prompt_version": "unridden-gemma-context-v1",
                        "limits": {
                            "checkpoints": s.checkpoints,
                            "context_tokens": 2048,
                            "questions": 32,
                            "vector_rows": 64,
                            "host_bytes": 2147483648u64,
                        },
                        "capabilities": {
                            "operations": ops,
                            "readout_blocks": [s.final_block],
                            "vectors": s.vectors,
                            "generation": false,
                            "early_head": "none",
                        }
                    }]
                }))
            }),
        )
        .route(
            "/v2/snapshots",
            post(
                |State(s): State<Arc<MockV2State>>, Json(body): Json<Value>| async move {
                    let state_str = body["input"]["state"].to_string();
                    if state_str.len() > 8000 {
                        return (
                            StatusCode::UNPROCESSABLE_ENTITY,
                            Json(json!({
                                "error": {
                                    "code": "budget_error",
                                    "message": "context exceeds budget",
                                    "retryable": false
                                }
                            })),
                        )
                            .into_response();
                    }
                    let req_cps: Vec<u64> = body["checkpoints"]
                        .as_array()
                        .map(|a| a.iter().filter_map(Value::as_u64).collect())
                        .unwrap_or_default();
                    if req_cps.is_empty() || req_cps.iter().any(|c| !s.checkpoints.contains(c)) {
                        return (
                            StatusCode::UNPROCESSABLE_ENTITY,
                            Json(json!({
                                "error": {
                                    "code": "capability_unavailable",
                                    "message": "requested checkpoint is unavailable",
                                    "retryable": false
                                }
                            })),
                        )
                            .into_response();
                    }
                    let mut out = Vec::new();
                    let mut prev_id: Option<String> = None;
                    let mut snaps = s.snaps.lock().unwrap();
                    for cp in req_cps {
                        let id = format!("snap_{:032x}", s.next_id.fetch_add(1, Ordering::Relaxed));
                        let snap = MockSnap {
                            completed_blocks: cp,
                            boundary: "context".to_owned(),
                            parent: prev_id.clone(),
                            context_parent: None,
                            state_repr: state_str.clone(),
                        };
                        snaps.insert(id.clone(), snap);
                        out.push(json!({
                            "id": id,
                            "completed_blocks": cp,
                            "boundary": "context",
                            "parent": prev_id,
                            "context_parent": null,
                            "capabilities": if cp < s.final_block {
                                json!(["continue", "promote", "inspect"])
                            } else {
                                json!(["continue", "inspect"])
                            },
                        }));
                        prev_id = Some(id);
                    }
                    Json(json!({"snapshots": out, "usage": {"generated_tokens": 0}}))
                        .into_response()
                },
            ),
        )
        .route(
            "/v2/decisions",
            post(
                |State(s): State<Arc<MockV2State>>, Json(body): Json<Value>| async move {
                    let req_blocks = body["readout"]["completed_blocks"].as_u64().unwrap_or(0);
                    if req_blocks != s.final_block {
                        return (
                            StatusCode::UNPROCESSABLE_ENTITY,
                            Json(json!({
                                "error": {
                                    "code": "capability_unavailable",
                                    "message": "early readout is not available",
                                    "retryable": false
                                }
                            })),
                        )
                            .into_response();
                    }
                    let req_id = body["snapshot"]["id"].as_str().unwrap_or("").to_owned();
                    let relationship = body["snapshot"]["relationship"]
                        .as_str()
                        .unwrap_or("followup");
                    let snap = {
                        let snaps = s.snaps.lock().unwrap();
                        snaps.get(&req_id).cloned()
                    };
                    let Some(snap) = snap else {
                        return (
                            StatusCode::NOT_FOUND,
                            Json(json!({
                                "error": {
                                    "code": "snapshot_not_found",
                                    "message": "snapshot is unknown",
                                    "retryable": false
                                }
                            })),
                        )
                            .into_response();
                    };

                    let (effective_parent, effective_snap, promotion) =
                        if relationship == "replace_question" {
                            let ctx_id = snap
                                .context_parent
                                .clone()
                                .unwrap_or_else(|| req_id.clone());
                            let ctx_snap = s
                                .snaps
                                .lock()
                                .unwrap()
                                .get(&ctx_id)
                                .cloned()
                                .unwrap_or(snap);
                            (ctx_id, ctx_snap, "none")
                        } else if snap.completed_blocks < s.final_block {
                            let mut promos = s.promotions.lock().unwrap();
                            if let Some(existing) = promos.get(&req_id).cloned() {
                                let promoted = s
                                    .snaps
                                    .lock()
                                    .unwrap()
                                    .get(&existing)
                                    .cloned()
                                    .unwrap_or(snap);
                                (existing, promoted, "reused")
                            } else {
                                let promo_id = format!(
                                    "snap_{:032x}",
                                    s.next_id.fetch_add(1, Ordering::Relaxed)
                                );
                                let promoted = MockSnap {
                                    completed_blocks: s.final_block,
                                    boundary: snap.boundary.clone(),
                                    parent: Some(req_id.clone()),
                                    context_parent: None,
                                    state_repr: snap.state_repr.clone(),
                                };
                                s.snaps
                                    .lock()
                                    .unwrap()
                                    .insert(promo_id.clone(), promoted.clone());
                                promos.insert(req_id.clone(), promo_id.clone());
                                (promo_id, promoted, "performed")
                            }
                        } else {
                            (req_id.clone(), snap, "none")
                        };

                    let qs = body["questions"].as_object().unwrap();
                    let mut answers = Map::new();
                    let mut suffix_tokens = Map::new();
                    let mut readout_source = Map::new();
                    let source = if s.profile == "full-v1" {
                        "full"
                    } else {
                        "final_30"
                    };
                    let mut total_input = 0u64;
                    for (k, q) in qs {
                        answers.insert(
                            k.clone(),
                            mock_answer(&effective_snap.state_repr, q, s.force_wrong_answer),
                        );
                        suffix_tokens.insert(k.clone(), json!(12));
                        readout_source.insert(k.clone(), json!(source));
                        total_input += 12;
                    }
                    Json(json!({
                        "model": GEMMA,
                        "answers": Value::Object(answers),
                        "usage": {"input_tokens": total_input, "output_tokens": 0},
                        "snapshot_usage": {
                            "requested_parent": req_id,
                            "effective_parent": effective_parent,
                            "promotion": promotion,
                            "profile": s.profile,
                            "suffix_tokens": Value::Object(suffix_tokens),
                            "block_tokens": {"lower": total_input, "upper": 0},
                            "reused_prefix_tokens": 20,
                            "restored_bytes": 1024,
                            "timing": {
                                "restore_ms": 0.4,
                                "promotion_ms": if promotion == "performed" { 1.0 } else { 0.0 },
                                "inference_ms": 1.1,
                            },
                            "readout_source": Value::Object(readout_source),
                            "child": null,
                        }
                    }))
                    .into_response()
                },
            ),
        )
        .route(
            "/v2/state-evaluations",
            post(
                |State(s): State<Arc<MockV2State>>, Json(body): Json<Value>| async move {
                    let parent_id = body["snapshot"]["id"].as_str().unwrap_or("").to_owned();
                    let parent = s.snaps.lock().unwrap().get(&parent_id).cloned();
                    let Some(parent) = parent else {
                        return (
                            StatusCode::NOT_FOUND,
                            Json(json!({
                                "error": {
                                    "code": "snapshot_not_found",
                                    "message": "snapshot is unknown",
                                    "retryable": false
                                }
                            })),
                        )
                            .into_response();
                    };
                    let child_id = if body["save_result_snapshot"].as_bool() == Some(true) {
                        let id = format!("snap_{:032x}", s.next_id.fetch_add(1, Ordering::Relaxed));
                        s.snaps.lock().unwrap().insert(
                            id.clone(),
                            MockSnap {
                                completed_blocks: s.final_block,
                                boundary: "prompt_readout".to_owned(),
                                parent: Some(parent_id.clone()),
                                context_parent: Some(parent_id.clone()),
                                state_repr: parent.state_repr,
                            },
                        );
                        Some(id)
                    } else {
                        None
                    };
                    let top_n = body["readout"]["top_logits"].as_u64().unwrap_or(5) as usize;
                    let top_logits: Vec<Value> = (0..top_n)
                        .map(|i| json!({"token_id": 10 + i, "logit": 5.0 - i as f64 * 0.25}))
                        .collect();
                    let vec_b64 = base64::engine::general_purpose::STANDARD.encode([0u8; 16]);
                    Json(json!({
                        "model": GEMMA,
                        "usage": {"input_tokens": 16, "output_tokens": 0},
                        "vectors": {
                            "last_residual": {"encoding": "base64", "data": vec_b64},
                            "last_normalized": {"encoding": "base64", "data": vec_b64},
                        },
                        "top_logits": top_logits,
                        "child": child_id,
                    }))
                    .into_response()
                },
            ),
        )
        .route(
            "/v2/snapshots/{id}",
            get(|State(s): State<Arc<MockV2State>>, AxumPath(id): AxumPath<String>| async move {
                let snap = s.snaps.lock().unwrap().get(&id).cloned();
                match snap {
                    Some(snap) => Json(json!({
                        "id": id,
                        "completed_blocks": snap.completed_blocks,
                        "boundary": snap.boundary,
                        "parent": snap.parent,
                        "context_parent": snap.context_parent,
                    }))
                    .into_response(),
                    None => (
                        StatusCode::NOT_FOUND,
                        Json(json!({
                            "error": {
                                "code": "snapshot_not_found",
                                "message": "snapshot is unknown",
                                "retryable": false
                            }
                        })),
                    )
                        .into_response(),
                }
            })
            .delete(
                |State(s): State<Arc<MockV2State>>, AxumPath(id): AxumPath<String>| async move {
                    let removed = s.snaps.lock().unwrap().remove(&id);
                    if removed.is_none() {
                        return (
                            StatusCode::NOT_FOUND,
                            Json(json!({
                                "error": {
                                    "code": "snapshot_not_found",
                                    "message": "snapshot is unknown",
                                    "retryable": false
                                }
                            })),
                        )
                            .into_response();
                    }
                    Json(json!({"deleted": id, "freed_bytes": 1024})).into_response()
                },
            ),
        )
        .route(
            "/v2/snapshots/{id}/vectors",
            get(
                |State(s): State<Arc<MockV2State>>,
                 AxumPath(id): AxumPath<String>,
                 Query(params): Query<HashMap<String, String>>| async move {
                    if !s.snaps.lock().unwrap().contains_key(&id) {
                        return (
                            StatusCode::NOT_FOUND,
                            Json(json!({"error": {"code": "snapshot_not_found", "message": "missing", "retryable": false}})),
                        )
                            .into_response();
                    }
                    let which = params.get("which").cloned().unwrap_or_default();
                    let begin: u64 = params
                        .get("row_begin")
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0);
                    let end: u64 = params
                        .get("row_end")
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0);
                    if !s.vectors.contains(&which) || end <= begin || end - begin > 64 {
                        return (
                            StatusCode::UNPROCESSABLE_ENTITY,
                            Json(json!({"error": {"code": "invalid_request", "message": "invalid vector slice", "retryable": false}})),
                        )
                            .into_response();
                    }
                    let b64 = base64::engine::general_purpose::STANDARD.encode([1u8; 32]);
                    Json(json!({
                        "which": which,
                        "row_begin": begin,
                        "row_end": end,
                        "encoding": "base64",
                        "data": b64,
                    }))
                    .into_response()
                },
            ),
        )
        .with_state(state)
}

#[tokio::test]
async fn api_v2_validates_split18_30_and_full_42_without_hardcoded_depth() {
    // 1. split18-30-v1 (checkpoints [18, 30])
    let split_state = MockV2State::split18_30();
    let split_srv = InProcessServer::start(mock_v2_router(split_state));
    let split_client = HttpClient::in_process(split_srv, "mock-v2-split");
    let split_report = run_api_v2_client(&split_client).await.unwrap();
    assert_eq!(split_report.profile.as_deref(), Some("split18-30-v1"));
    assert_eq!(split_report.checkpoints, vec![18, 30]);
    assert_eq!(split_report.failed, 0, "checks={:?}", split_report.checks);
    assert!(
        split_report
            .checks
            .iter()
            .any(|c| c.name == "decide from 18 promotes" && c.passed)
    );
    assert!(
        split_report
            .checks
            .iter()
            .any(|c| c.name == "promotion memoized" && c.passed)
    );
    assert!(
        split_report
            .checks
            .iter()
            .any(|c| c.name == "vectors h18" && c.passed)
    );

    // 2. full-v1 (checkpoints [42] - proves no hardcoded block 30!)
    let full_state = MockV2State::full_42();
    let full_srv = InProcessServer::start(mock_v2_router(full_state));
    let full_client = HttpClient::in_process(full_srv, "mock-v2-full");
    let full_report = run_api_v2_client(&full_client).await.unwrap();
    assert_eq!(full_report.profile.as_deref(), Some("full-v1"));
    assert_eq!(full_report.checkpoints, vec![42]);
    assert_eq!(full_report.failed, 0, "checks={:?}", full_report.checks);
    assert!(
        full_report
            .checks
            .iter()
            .any(|c| c.name == "vectors final" && c.passed)
    );
    assert!(
        full_report
            .checks
            .iter()
            .all(|c| !c.name.contains("30") && !c.name.contains("18")),
        "full-v1 checks must not hardcode 18 or 30: {:?}",
        full_report.checks
    );

    // 3. Failing check increments failed count cleanly
    let bad_state = Arc::new(MockV2State::full_42().clone_with_wrong_answer());
    let bad_srv = InProcessServer::start(mock_v2_router(bad_state));
    let bad_client = HttpClient::in_process(bad_srv, "mock-v2-bad");
    let bad_report = run_api_v2_client(&bad_client).await.unwrap();
    assert!(bad_report.failed >= 1);
    assert!(
        bad_report
            .checks
            .iter()
            .any(|c| c.name == "expected answer" && !c.passed)
    );
}

impl MockV2State {
    fn clone_with_wrong_answer(&self) -> Self {
        Self {
            profile: self.profile.clone(),
            checkpoints: self.checkpoints.clone(),
            final_block: self.final_block,
            vectors: self.vectors.clone(),
            force_wrong_answer: true,
            next_id: AtomicU64::new(1),
            snaps: Mutex::new(HashMap::new()),
            promotions: Mutex::new(HashMap::new()),
        }
    }
}

// ---------------------------------------------------------------------------
// 4. validate_harness (TCP & UDS) + validate_harness_automatic against real harness_router
// ---------------------------------------------------------------------------

async fn spawn_tcp_router(app: Router) -> (SocketAddr, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (addr, task)
}

#[tokio::test]
async fn validate_harness_and_automatic_end_to_end_over_tcp() {
    let backend_state = MockV2State::full_42();
    let (backend_addr, backend_task) =
        spawn_tcp_router(mock_v2_router(backend_state.clone())).await;

    let harness_cfg = HarnessConfig {
        backend_url: format!("http://{backend_addr}"),
        cleanup_interval: 0.05,
        ..HarnessConfig::default()
    };
    let service = Arc::new(HarnessService::new(harness_cfg).unwrap());
    let cleanup_task = start_cleanup_task(&service);
    let (front_addr, front_task) = spawn_tcp_router(harness_router(service.clone())).await;

    let dir = tempdir().unwrap();
    let hello_path = repo_root().join("examples/hello.json");
    let out_harness = dir.path().join("harness-tcp.json");

    // 1. validate_harness over TCP
    let harness_args = HarnessValidateArgs {
        front: format!("http://{front_addr}"),
        backend: format!("http://{backend_addr}"),
        backend_uds: None,
        pairs: 4,
        output: Some(out_harness.clone()),
        hello: hello_path.clone(),
    };
    let harness_res = run_harness_with_expiry_wait(&harness_args, Duration::from_millis(1250))
        .await
        .unwrap();
    assert_eq!(harness_res["profile"], "full-v1");
    assert_eq!(harness_res["completed_blocks"], 42);
    assert_eq!(harness_res["paired_requests"], 4);
    assert_eq!(harness_res["checks"]["context_boundary"], true);
    assert_eq!(harness_res["checks"]["aba_identity"], true);
    assert_eq!(harness_res["checks"]["paired_answers_identical"], true);
    assert_eq!(harness_res["checks"]["zero_generated_tokens"], true);
    assert_eq!(
        harness_res["checks"]["delete_removed_backend_snapshot"],
        true
    );
    assert_eq!(harness_res["checks"]["idle_expiry_cleanup"], true);
    assert!(out_harness.is_file());
    assert_eq!(backend_state.snap_count(), 0);
    assert_eq!(service.entry_count(), 0);

    // Invalid pairs refused with Config error (exit 2)
    for bad_pairs in [0usize, 101] {
        let mut bad_args = harness_args.clone();
        bad_args.pairs = bad_pairs;
        let err = run_harness_with_expiry_wait(&bad_args, Duration::from_millis(10))
            .await
            .unwrap_err();
        assert_eq!(err.exit_code(), 2);
    }

    // 2. validate_harness_automatic over TCP
    let out_auto = dir.path().join("automatic.json");
    let auto_res = run_harness_automatic_inner(
        &format!("http://{front_addr}"),
        &format!("http://{backend_addr}"),
        None,
        &hello_path,
        Some(&out_auto),
    )
    .await
    .unwrap();
    assert_eq!(auto_res["automatic_first_capture"], true);
    assert_eq!(auto_res["automatic_resume"], true);
    assert_eq!(auto_res["client_isolation"], true);
    assert_eq!(auto_res["question_branch_identity"], true);
    assert_eq!(auto_res["lost_snapshot_recovery"], true);
    assert_eq!(auto_res["instruction_invalidation"], true);
    assert_eq!(auto_res["stateless_request_reports_miss"], true);
    assert_eq!(auto_res["independent_bundle_questions"], 34);
    assert_eq!(auto_res["independent_bundle_backend_batches"], 2);
    assert_eq!(auto_res["independent_bundle_matches_native"], true);
    assert!(out_auto.is_file());
    assert_eq!(backend_state.snap_count(), 0);
    assert_eq!(service.entry_count(), 0);

    cleanup_task.abort();
    front_task.abort();
    backend_task.abort();
}

#[cfg(unix)]
#[tokio::test]
async fn validate_harness_end_to_end_over_uds_backend() {
    let dir = tempdir().unwrap();
    let uds_path = dir.path().join("backend.sock");
    let backend_state = MockV2State::split18_30();
    let listener = tokio::net::UnixListener::bind(&uds_path).unwrap();
    let backend_app = mock_v2_router(backend_state.clone());
    let backend_task = tokio::spawn(async move {
        let _ = axum::serve(listener, backend_app).await;
    });

    let harness_cfg = HarnessConfig {
        backend_url: "http://127.0.0.1:8091".to_owned(),
        backend_uds: Some(uds_path.clone()),
        cleanup_interval: 0.05,
        ..HarnessConfig::default()
    };
    let service = Arc::new(HarnessService::new(harness_cfg).unwrap());
    let cleanup_task = start_cleanup_task(&service);
    let (front_addr, front_task) = spawn_tcp_router(harness_router(service.clone())).await;

    let args = HarnessValidateArgs {
        front: format!("http://{front_addr}"),
        backend: "http://127.0.0.1:8091".to_owned(),
        backend_uds: Some(uds_path.clone()),
        pairs: 3,
        output: None,
        hello: repo_root().join("examples/hello.json"),
    };
    let res = run_harness_with_expiry_wait(&args, Duration::from_millis(1250))
        .await
        .unwrap();
    assert_eq!(res["profile"], "split18-30-v1");
    assert_eq!(res["completed_blocks"], 30);
    assert_eq!(res["paired_requests"], 3);
    assert_eq!(res["checks"]["idle_expiry_cleanup"], true);
    assert_eq!(backend_state.snap_count(), 0);

    cleanup_task.abort();
    front_task.abort();
    backend_task.abort();
}

// ---------------------------------------------------------------------------
// 5. validate_parity unit and CPU fixture tests
// ---------------------------------------------------------------------------

#[test]
fn parity_compare_and_prepared_verification_rules() {
    // Ignores timing_ms and allows <= 1e-12 float drift outside raw_label_logits
    let a = json!({
        "timing_ms": 1.0,
        "confidence": 0.75,
        "diagnostics": {
            "topic": {
                "timing_ms": 0.4,
                "raw_label_logits": [1.5, -0.25],
                "probability_margin": 0.5,
            }
        }
    });
    let b = json!({
        "timing_ms": 99.9,
        "confidence": 0.75 + 5e-13,
        "diagnostics": {
            "topic": {
                "timing_ms": 12.3,
                "raw_label_logits": [1.5, -0.25],
                "probability_margin": 0.5 - 5e-13,
            }
        }
    });
    compare_parity(&a, &b, "result").unwrap();

    // Rejects > 1e-12 float drift outside raw_label_logits
    let mut drift = b.clone();
    drift["confidence"] = json!(0.75 + 1e-10);
    assert!(compare_parity(&a, &drift, "result").is_err());

    // Enforces exact equality inside raw_label_logits (even tiny float drift fails!)
    let mut logit_drift = b.clone();
    logit_drift["diagnostics"]["topic"]["raw_label_logits"] = json!([1.5 + 1e-15, -0.25]);
    let err = compare_parity(&a, &logit_drift, "result").unwrap_err();
    assert_eq!(err.exit_code(), 1);
    assert!(err.message().contains("raw_label_logits"));

    // Constants match Python rust_parity.py
    assert_eq!(parity_question()["criteria"].as_object().unwrap().len(), 6);
    assert_eq!(parity_states().len(), 3);
    assert_eq!(parity_questions().as_object().unwrap().len(), 3);
    assert_eq!(parity_requests().len(), 3);

    // verify_parity_prepared checks prefix reuse and zero generated tokens
    let make_row = |state_tag: &str, reused: u64, prompt_version: &str, out_toks: u64| {
        json!({
            "answers": {"topic": {"type": "choice", "choice": "gardening"}},
            "usage": {"input_tokens": 50 - reused, "output_tokens": out_toks},
            "diagnostics": {
                "topic": {
                    "prompt_sha256": sha256_hex(state_tag),
                    "raw_label_logits": [3.0, 1.0],
                    "prompt_tokens": 50,
                    "reused_tokens": reused,
                    "token_mapping": {"A": 10, "B": 11},
                    "model_sha256": sha256_hex("m"),
                    "runtime_sha256": sha256_hex("r"),
                    "generated_tokens": 0,
                    "callbacks_enabled": false,
                    "prompt_version": prompt_version,
                }
            }
        })
    };
    let cold = vec![
        make_row("s0", 0, PREPARED_VERSION, 0),
        make_row("s1", 0, PREPARED_VERSION, 0),
    ];
    let warm = vec![
        make_row("s0", 0, PREPARED_VERSION, 0),
        make_row("s1", 20, PREPARED_VERSION, 0),
        make_row("s1", 20, PREPARED_VERSION, 0),
        make_row("s0", 20, PREPARED_VERSION, 0),
    ];
    verify_parity_prepared(&cold, &warm).unwrap();

    // Reject nonzero output_tokens
    let mut bad_out = warm.clone();
    bad_out[1]["usage"]["output_tokens"] = json!(1);
    assert!(verify_parity_prepared(&cold, &bad_out).is_err());

    // Reject missing reuse on warm[1]
    let mut bad_reuse = warm.clone();
    bad_reuse[1]["diagnostics"]["topic"]["reused_tokens"] = json!(0);
    assert!(verify_parity_prepared(&cold, &bad_reuse).is_err());

    // Reject wrong prompt_version
    let mut bad_ver = warm.clone();
    bad_ver[0]["diagnostics"]["topic"]["prompt_version"] = json!(PROMPT_VERSION);
    assert!(verify_parity_prepared(&cold, &bad_ver).is_err());
}

#[tokio::test]
async fn parity_fixture_runs_end_to_end_and_rejects_bad_flags() {
    // Missing mode -> Config error (exit 2)
    let err = run_parity(&ParityArgs {
        threads: NativeConfig::DEFAULT_THREADS,
        allow_cpu: false,
        fixture: false,
        allow_gpu: false,
        manifest: None,
        model: None,
        binary: None,
    })
    .await
    .unwrap_err();
    assert_eq!(err.exit_code(), 2);

    // --allow-gpu without --manifest/--model -> Config error (exit 2)
    let err = run_parity(&ParityArgs {
        threads: NativeConfig::DEFAULT_THREADS,
        allow_cpu: false,
        fixture: false,
        allow_gpu: true,
        manifest: None,
        model: None,
        binary: None,
    })
    .await
    .unwrap_err();
    assert_eq!(err.exit_code(), 2);

    // Missing binary -> Config error (exit 2)
    let err = run_parity(&ParityArgs {
        threads: NativeConfig::DEFAULT_THREADS,
        allow_cpu: false,
        fixture: true,
        allow_gpu: false,
        manifest: None,
        model: None,
        binary: Some(PathBuf::from("/nonexistent/parity/binary")),
    })
    .await
    .unwrap_err();
    assert_eq!(err.exit_code(), 2);

    // Full CPU fixture run
    let summary = run_parity(&ParityArgs {
        threads: NativeConfig::DEFAULT_THREADS,
        allow_cpu: false,
        fixture: true,
        allow_gpu: false,
        manifest: None,
        model: None,
        binary: None,
    })
    .await
    .unwrap();
    assert_eq!(summary.ordinary, 3);
    assert_eq!(summary.cold, 3);
    assert_eq!(summary.prepared, 6);
    assert!(summary.reversed);
}

#[tokio::test]
async fn api_v2_rejects_invalid_url_with_config_error() {
    let err = run_api_v2(&ApiV2Args {
        url: "ftp://invalid".to_owned(),
        uds: None,
    })
    .await
    .unwrap_err();
    assert_eq!(err.exit_code(), 2);
}

// ---------------------------------------------------------------------------
// 6. CLI smoke and exit-code checks (`sidepull validate ...`)
// ---------------------------------------------------------------------------

#[cfg(feature = "cli")]
mod cli_tests {
    use super::*;
    use std::process::Command;

    fn sidepull_bin() -> &'static str {
        env!("CARGO_BIN_EXE_sidepull")
    }

    #[test]
    fn cli_validate_help_smoke_all_subcommands() {
        let bin = sidepull_bin();
        for (args, expected_flags) in [
            (
                &["validate", "--help"][..],
                &[
                    "api-v1",
                    "api-v2",
                    "api-failures",
                    "harness",
                    "harness-automatic",
                    "parity",
                    "upgrade",
                ][..],
            ),
            (
                &["validate", "api-v1", "--help"][..],
                &[
                    "--model",
                    "--worker",
                    "--manifest",
                    "--cases",
                    "--out",
                    "--threads",
                    "--allow-cpu",
                    "--allow-gpu",
                    "--batched",
                    "--batched-context",
                ][..],
            ),
            (
                &["validate", "api-v2", "--help"][..],
                &["--url", "--uds"][..],
            ),
            (
                &["validate", "api-failures", "--help"][..],
                &[
                    "--model",
                    "--worker",
                    "--manifest",
                    "--out",
                    "--threads",
                    "--allow-cpu",
                    "--allow-gpu",
                ][..],
            ),
            (
                &["validate", "harness", "--help"][..],
                &[
                    "--front",
                    "--backend",
                    "--backend-uds",
                    "--pairs",
                    "--output",
                ][..],
            ),
            (
                &["validate", "harness-automatic", "--help"][..],
                &["--front", "--backend", "--backend-uds", "--output"][..],
            ),
            (
                &["validate", "parity", "--help"][..],
                &[
                    "--fixture",
                    "--allow-cpu",
                    "--allow-gpu",
                    "--threads",
                    "--manifest",
                    "--model",
                    "--binary",
                ][..],
            ),
            (
                &["validate", "upgrade", "--help"][..],
                &[
                    "--threads",
                    "--allow-cpu",
                    "--allow-gpu",
                    "--prepared-binary",
                ][..],
            ),
        ] {
            let out = Command::new(bin).args(args).output().unwrap();
            assert!(
                out.status.success(),
                "args={args:?} stderr={}",
                String::from_utf8_lossy(&out.stderr)
            );
            let stdout = String::from_utf8_lossy(&out.stdout);
            for flag in expected_flags {
                assert!(
                    stdout.contains(flag),
                    "missing {flag} in `sidepull {}`:\n{stdout}",
                    args.join(" ")
                );
            }
        }
    }

    #[test]
    fn cli_validate_exit_codes_for_config_guards_and_parity_fixture() {
        let bin = sidepull_bin();
        let dir = tempdir().unwrap();

        let out = Command::new(bin)
            .args([
                "validate",
                "api-v1",
                "--model",
                dir.path().join("m").to_str().unwrap(),
                "--worker",
                dir.path().join("w").to_str().unwrap(),
                "--manifest",
                dir.path().join("b.json").to_str().unwrap(),
                "--out",
                dir.path().join("o").to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&out.stderr).contains("--allow-gpu"));

        let out = Command::new(bin)
            .args([
                "validate",
                "api-failures",
                "--model",
                dir.path().join("m").to_str().unwrap(),
                "--worker",
                dir.path().join("w").to_str().unwrap(),
                "--manifest",
                dir.path().join("b.json").to_str().unwrap(),
                "--out",
                dir.path().join("o2").to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&out.stderr).contains("--allow-gpu"));

        // Out-of-range --pairs on harness -> exit 2
        let out = Command::new(bin)
            .args(["validate", "harness", "--pairs", "0"])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2));

        let out = Command::new(bin)
            .args(["validate", "parity"])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2));

        for invalid in ["0", "2147483648"] {
            let out = Command::new(bin)
                .args(["validate", "parity", "--fixture", "--threads", invalid])
                .output()
                .unwrap();
            assert_eq!(out.status.code(), Some(2));
            assert!(String::from_utf8_lossy(&out.stderr).contains("--threads"));
            assert!(out.stdout.is_empty());
        }

        // Passing CPU parity --fixture -> exit 0
        let out = Command::new(bin)
            .args(["validate", "parity", "--fixture"])
            .output()
            .unwrap();
        assert_eq!(
            out.status.code(),
            Some(0),
            "stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains("PASS ordinary=3 cold=3 prepared=6 reversed=yes"),
            "stdout={stdout}"
        );
    }

    #[tokio::test]
    async fn cli_validate_api_v2_returns_exit_0_on_pass_and_exit_1_on_failure() {
        let bin = sidepull_bin();

        let (ok_addr, ok_task) = spawn_tcp_router(mock_v2_router(MockV2State::full_42())).await;
        let ok_url = format!("http://{ok_addr}");
        let ok_out = tokio::task::spawn_blocking(move || {
            Command::new(bin)
                .args(["validate", "api-v2", "--url", &ok_url])
                .output()
                .unwrap()
        })
        .await
        .unwrap();
        assert_eq!(
            ok_out.status.code(),
            Some(0),
            "stdout={} stderr={}",
            String::from_utf8_lossy(&ok_out.stdout),
            String::from_utf8_lossy(&ok_out.stderr)
        );
        assert!(String::from_utf8_lossy(&ok_out.stdout).contains("{\"failed\":0}"));
        assert!(String::from_utf8_lossy(&ok_out.stderr).contains("live model service"));
        assert!(!String::from_utf8_lossy(&ok_out.stdout).contains("live model service"));
        ok_task.abort();

        let bad_state = Arc::new(MockV2State::full_42().clone_with_wrong_answer());
        let (bad_addr, bad_task) = spawn_tcp_router(mock_v2_router(bad_state)).await;
        let bad_url = format!("http://{bad_addr}");
        let bad_out = tokio::task::spawn_blocking(move || {
            Command::new(bin)
                .args(["validate", "api-v2", "--url", &bad_url])
                .output()
                .unwrap()
        })
        .await
        .unwrap();
        assert_eq!(
            bad_out.status.code(),
            Some(1),
            "stdout={} stderr={}",
            String::from_utf8_lossy(&bad_out.stdout),
            String::from_utf8_lossy(&bad_out.stderr)
        );
        assert!(String::from_utf8_lossy(&bad_out.stdout).contains("FAIL expected answer"));
        bad_task.abort();
    }

    #[test]
    fn cli_validate_parity_standalone_ignores_planted_neighbor_workers_and_fails_bad_override() {
        let bin = env!("CARGO_BIN_EXE_sidepull");
        let tmp = tempdir().unwrap();
        let private_dir = tmp.path().join("private");
        fs::create_dir_all(&private_dir).unwrap();
        let standalone = private_dir.join(format!("sidepull{}", std::env::consts::EXE_SUFFIX));
        fs::copy(bin, &standalone).unwrap();

        let marker = tmp.path().join("planted-ran");
        let planted_script = format!("#!/bin/sh\necho ran > '{}'\nexit 1\n", marker.display());
        let worker_name = format!("sidepull-fixture-worker{}", std::env::consts::EXE_SUFFIX);
        for target in [
            tmp.path().join(&worker_name),
            private_dir.join(&worker_name),
        ] {
            fs::write(&target, &planted_script).unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(&target, fs::Permissions::from_mode(0o755)).unwrap();
            }
        }

        let out = Command::new(&standalone)
            .env_remove("SIDEPULL_FIXTURE_WORKER")
            .args(["validate", "parity", "--fixture"])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !marker.exists(),
            "standalone sidepull must never execute a planted neighbor fixture worker"
        );
        assert!(String::from_utf8_lossy(&out.stdout).contains("PASS ordinary=3"));

        let missing = tmp.path().join("does-not-exist");
        let bad = Command::new(&standalone)
            .env("SIDEPULL_FIXTURE_WORKER", &missing)
            .args(["validate", "parity", "--fixture"])
            .output()
            .unwrap();
        assert_eq!(bad.status.code(), Some(2));
        assert!(
            String::from_utf8_lossy(&bad.stderr)
                .contains("SIDEPULL_FIXTURE_WORKER does not point to an existing file")
        );
    }
}
