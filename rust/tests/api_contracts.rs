//! Pure-Rust integration and contract test suite porting:
//! - `unridden/tests/test_api_app.py` (20 cases)
//! - `unridden/tests/test_api_contract.py` (19 cases)
//! - `unridden/tests/test_api_native_backend.py` (24 cases)
//! - `unridden/tests/test_worker_logging.py` (5 cases)
//! - `unridden/tests/test_sidepull.py` (3 cases)
//! - HTTP `?probe=true` and `/v1/models` calibration exposure (`test_calibration.py`)
//!
//! 100% Python-free, CPU-only, zero hardcoded TCP ports (uses `127.0.0.1:0` and temp UDS).

#![forbid(unsafe_code)]
#![cfg(unix)]

mod support;

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use sidepull::{
    CAPABILITY, Engine, GEMMA, GLIMMER, NativeConfig, Options, PREPARED_VERSION, PROMPT_VERSION,
    QWEN4,
    gate::{
        DEFAULT_BUDGETS, calibrated_probabilities, evaluate_paired_runs, fit_from_observations,
        stable_softmax,
    },
    research::{UseCaseSuitesOptions, run_usecase_suites_with_config},
    router,
    server::LogLevel,
    snapshot_router,
    snapshots::{SnapshotConfig, Snapshots},
    validate::{CANONICAL_WORKER_LOG, FROZEN_CASES_SHA256, MODEL_ID, digest as file_digest},
};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::Arc,
    time::{Duration, Instant},
};
use support::http::{ChildGuard, ServerGuard, TestHttpClient, wait_for_uds};
use tempfile::{TempDir, tempdir};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const TESTED_LLAMA_REVISION: &str = "b29c606e28a01b1bc8c1351026a0fa6e616bf6c4";

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn sha256_bytes(data: impl AsRef<[u8]>) -> String {
    format!("{:x}", Sha256::digest(data))
}

fn sha256_file(path: &Path) -> String {
    sha256_bytes(fs::read(path).expect("read file for sha256"))
}

fn approx_eq(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "expected {expected} (+/- {tol}), got {actual}"
    );
}

fn assert_pid_reaped(pid: u32) {
    #[cfg(target_os = "linux")]
    {
        let proc_dir = PathBuf::from(format!("/proc/{pid}"));
        let deadline = Instant::now() + Duration::from_secs(2);
        while proc_dir.exists() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            !proc_dir.exists(),
            "owned worker pid={pid} should have been reaped"
        );
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pid;
    }
}

fn sample_request() -> Value {
    json!({
        "state": "payment duplicated",
        "questions": {
            "route": {
                "type": "choice",
                "instructions": "pick",
                "criteria": {"refund": null, "duplicate": null},
            },
            "severity": {
                "type": "score",
                "instructions": null,
                "criteria": ["low", "medium", "high"],
            },
            "true_check": {
                "type": "noul",
                "instructions": "A duplicate exists",
            },
        },
    })
}

fn contract_request() -> Value {
    json!({
        "state": {"ticket": "email bounced", "attempts": [1, 2]},
        "questions": {
            "route": {
                "type": "choice",
                "instructions": ["Pick", {"best": true}],
                "criteria": {
                    "support": null,
                    "sales": {"when": "new business"},
                },
            },
            "severity": {
                "type": "score",
                "instructions": null,
                "criteria": ["low", {"name": "medium"}, ["high"]],
            },
            "urgent": {
                "type": "noul",
                "instructions": "The ticket is urgent",
            },
        },
    })
}

fn with_override(mut base: Value, key: &str, val: Value) -> Value {
    base.as_object_mut().unwrap().insert(key.to_owned(), val);
    base
}

fn obj_keys(v: &Value) -> Vec<String> {
    v.as_object().unwrap().keys().cloned().collect()
}

struct V1Fixture {
    dir: TempDir,
    config: NativeConfig,
    manifest_json: Value,
    model_sha: String,
    runtime_sha: String,
}

fn build_v1_fixture(
    model_cfg: Value,
    revision: &str,
    schema_version: u64,
    snapshot: bool,
) -> V1Fixture {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let worker = root.join("worker");
    support::install_fixture_worker(&worker);
    let model = root.join("model.gguf");
    let model_text = if let Some(s) = model_cfg.as_str() {
        s.to_owned()
    } else {
        model_cfg.to_string()
    };
    fs::write(&model, model_text.as_bytes()).unwrap();
    let model_sha = sha256_file(&model);

    let runtime = root.join("runtime");
    fs::create_dir(&runtime).unwrap();
    let lib = runtime.join("libfixture.so");
    fs::write(&lib, b"runtime").unwrap();
    let checksums = json!({"libfixture.so": sha256_file(&lib)});
    let runtime_sha = sha256_bytes(checksums.to_string());

    let relative = schema_version == 2;
    let mut manifest = json!({
        "schema_version": schema_version,
        "llama_revision": revision,
        "runtime_dir": if relative { "runtime".to_owned() } else { runtime.to_string_lossy().into_owned() },
        "runtime_sha256": checksums,
        "runtime_bundle_sha256": runtime_sha,
        "executable": if relative { "worker".to_owned() } else { worker.to_string_lossy().into_owned() },
        "executable_sha256": support::fixture_worker_sha256(),
        "generated_tokens": 0,
        "callbacks_enabled": false,
        "execution_mode": "full",
    });
    if snapshot {
        manifest["protocol"] = json!("unridden-snapshot-v1");
        manifest["profiles"] = json!({"split18-30-v1": "split18-30", "full-v1": "full"});
    }
    let manifest_path = root.join("build.json");
    fs::write(&manifest_path, manifest.to_string()).unwrap();

    let config = NativeConfig {
        manifest: manifest_path,
        worker: Some(worker),
        model,
        startup_timeout: Duration::from_secs(5),
        request_timeout: Duration::from_secs(5),
        log: root.join("worker.log"),
        ..NativeConfig::default()
    };

    V1Fixture {
        dir,
        config,
        manifest_json: manifest,
        model_sha,
        runtime_sha,
    }
}

fn deterministic_model(model_id: &str) -> Value {
    json!({
        "model_id": model_id,
        "labels": ["A", "B", "C"],
        "label_token_ids": [11, 12, 13],
        "logits_mode": "deterministic",
    })
}

async fn start_http_v1(config: NativeConfig) -> (Arc<Engine>, ServerGuard, TestHttpClient) {
    let engine = Arc::new(Engine::start(config).await.expect("start v1 engine"));
    let server = ServerGuard::spawn(router(engine.clone())).await;
    let client = TestHttpClient::tcp(server.addr());
    (engine, server, client)
}

// ===========================================================================
// PART 1: unridden/tests/test_api_app.py (20 cases)
// ===========================================================================

#[tokio::test]
async fn app_01_routes_return_typed_results_profile_and_readiness() {
    let fx = build_v1_fixture(deterministic_model(GEMMA), TESTED_LLAMA_REVISION, 2, false);
    let (engine, _srv, mut client) = start_http_v1(fx.config).await;

    let health = client.get("/health").await;
    assert_eq!(health.status, 200);
    assert_eq!(
        health.json(),
        json!({"status": "ok", "model": "local-gemma-unridden-v1"})
    );

    let models = client.get("/v1/models").await;
    assert_eq!(models.status, 200);
    let profile = &models.json()["models"][0];
    assert_eq!(profile["id"], "local-gemma-unridden-v1");
    assert_eq!(
        profile["limits"],
        json!({
            "protocol_choice_options": 255,
            "backend_options": 3,
            "score_levels": 10,
            "context_tokens": 2048,
            "questions": 32,
            "request_bytes": 1048576,
            "concurrency": 1,
        })
    );
    assert_eq!(profile["capabilities"]["execution"], "full_only");
    assert_eq!(profile["capabilities"]["confidence"], "max_probability_v1");
    assert_eq!(
        profile["capabilities"]["score"],
        "zero_based_expected_value"
    );

    let resp = client
        .post_json("/v1/decisions?diagnostics=true", &sample_request())
        .await;
    assert_eq!(resp.status, 200, "{}", resp.text());
    let body = resp.json();
    assert_eq!(body["answers"]["route"]["choice"], "duplicate");
    approx_eq(
        body["answers"]["severity"]["score"].as_f64().unwrap(),
        1.3,
        1e-12,
    );
    assert_eq!(body["answers"]["true_check"]["type"], "noul");
    assert!(body["answers"]["true_check"].get("confidence").is_none());
    approx_eq(
        body["answers"]["true_check"]["noul"].as_f64().unwrap(),
        0.268_941_421_37,
        1e-9,
    );
    assert_eq!(
        body["usage"],
        json!({"input_tokens": 33, "output_tokens": 0})
    );
    assert_eq!(
        obj_keys(&body["diagnostics"]),
        vec!["route", "severity", "true_check"]
    );

    engine.close().await;
    assert_eq!(client.get("/health").await.status, 529);
}

#[tokio::test]
async fn app_02_compatibility_alias_answers_exactly_like_primary_route() {
    let fx = build_v1_fixture(deterministic_model(GEMMA), TESTED_LLAMA_REVISION, 2, false);
    let (engine, _srv, mut client) = start_http_v1(fx.config).await;

    let req = sample_request();
    let primary = client
        .post_json("/v1/decisions?diagnostics=true", &req)
        .await;
    let alias = client
        .post_json("/v1/systemone?diagnostics=true", &req)
        .await;
    assert_eq!(primary.status, 200, "{}", primary.text());
    assert_eq!(alias.status, 200, "{}", alias.text());
    assert_eq!(alias.json(), primary.json());

    engine.close().await;
}

#[tokio::test]
async fn app_03_compatibility_alias_enforces_same_request_bounds() {
    let mut fx = build_v1_fixture(deterministic_model(GEMMA), TESTED_LLAMA_REVISION, 2, false);
    fx.config.max_request_bytes = 200;
    let (engine, _srv, mut client) = start_http_v1(fx.config).await;

    let media = client
        .post_raw("/v1/systemone", b"x".to_vec(), "text/plain")
        .await;
    let mut big = vec![b'{'];
    big.extend(vec![b' '; 201]);
    let oversized = client
        .post_raw("/v1/systemone", big, "application/json")
        .await;
    let unknown = client
        .post_json(
            "/v1/systemone",
            &json!({
                "model": "some-other-model",
                "state": "x",
                "questions": {"q": {"type": "noul", "instructions": "x"}},
            }),
        )
        .await;

    assert_eq!(media.status, 415);
    assert_eq!(oversized.status, 413);
    assert_eq!(unknown.status, 404);
    assert_eq!(unknown.json()["error"]["code"], "unknown_model");

    engine.close().await;
}

#[tokio::test]
async fn app_04_request_and_transport_errors_are_structured() {
    let mut fx = build_v1_fixture(deterministic_model(GEMMA), TESTED_LLAMA_REVISION, 2, false);
    fx.config.max_request_bytes = 200;
    let (engine, _srv, mut client) = start_http_v1(fx.config).await;

    let malformed = client
        .post_raw("/v1/decisions", b"{".to_vec(), "application/json")
        .await;
    let media = client
        .post_raw("/v1/decisions", b"x".to_vec(), "text/plain")
        .await;
    let invalid = client
        .post_json("/v1/decisions", &json!({"state": "x", "questions": {}}))
        .await;
    let unknown = client
        .post_json(
            "/v1/decisions",
            &json!({
                "model": "some-other-model",
                "state": "x",
                "questions": {"q": {"type": "noul", "instructions": "x"}},
            }),
        )
        .await;
    let mut big = vec![b'{'];
    big.extend(vec![b' '; 201]);
    let oversized = client
        .post_raw("/v1/decisions", big, "application/json")
        .await;
    let empty_body = client
        .post_raw("/v1/decisions", Vec::new(), "application/json")
        .await;
    let bad_flag = client
        .post_json(
            "/v1/decisions?diagnostics=maybe",
            &json!({"state": "x", "questions": {"q": {"type": "noul", "instructions": "x"}}}),
        )
        .await;

    assert_eq!(malformed.status, 400);
    assert_eq!(malformed.json()["error"]["code"], "malformed_json");
    assert_eq!(media.status, 415);
    assert_eq!(media.json()["error"]["retryable"], false);
    assert_eq!(invalid.status, 422);
    assert_eq!(invalid.json()["error"]["field"], "body.questions");
    assert_eq!(unknown.status, 404);
    assert_eq!(unknown.json()["error"]["code"], "unknown_model");
    assert_eq!(oversized.status, 413);
    assert_eq!(oversized.json()["error"]["code"], "request_too_large");
    assert_eq!(empty_body.status, 422);
    assert_eq!(empty_body.json()["error"]["field"], "body");
    assert_eq!(bad_flag.status, 422);
    assert_eq!(bad_flag.json()["error"]["field"], "query.diagnostics");

    engine.close().await;
}

#[tokio::test]
async fn app_05_concurrency_limit_rejects_busy_without_partial_work() {
    let gate_dir = tempdir().unwrap();
    let entered = gate_dir.path().join("entered");
    let release = gate_dir.path().join("release");
    let mut model = deterministic_model(GEMMA);
    model["gate_entered_file"] = json!(entered.to_string_lossy());
    model["gate_release_file"] = json!(release.to_string_lossy());
    let fx = build_v1_fixture(model, TESTED_LLAMA_REVISION, 2, false);
    let (engine, srv, _client) = start_http_v1(fx.config).await;
    let addr = srv.addr();

    let first = tokio::spawn(async move {
        let mut c1 = TestHttpClient::tcp(addr);
        c1.post_json("/v1/decisions", &sample_request()).await
    });

    let deadline = Instant::now() + Duration::from_secs(5);
    while !entered.exists() {
        assert!(
            Instant::now() < deadline,
            "first request never entered worker"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    let mut c2 = TestHttpClient::tcp(addr);
    let second = c2.post_json("/v1/decisions", &sample_request()).await;
    fs::write(&release, b"go").unwrap();
    let completed = first.await.unwrap();

    assert_eq!(second.status, 429, "{}", second.text());
    assert_eq!(
        second.json()["error"],
        json!({
            "code": "busy",
            "message": "the model is serving another request",
            "retryable": true,
        })
    );
    assert_eq!(completed.status, 200, "{}", completed.text());

    engine.close().await;
}

#[tokio::test]
async fn app_06_startup_failure_cleans_up_and_refuses_bad_calibration_early() {
    // 1. Malformed calibration table (including JSON array `[]`) and malformed
    // gate config (`[]`) fail BEFORE spawning the worker.
    let echo_path = tempdir().unwrap();
    let echo_file = echo_path.path().join("echo.jsonl");
    let mut model = deterministic_model(GEMMA);
    model["echo_path"] = json!(echo_file.to_string_lossy());
    let mut fx = build_v1_fixture(model, TESTED_LLAMA_REVISION, 2, false);
    let bad_table = fx.dir.path().join("bad-table.json");
    let array_bucket_table = json!({
        "model_sha256": fx.model_sha,
        "runtime_sha256": fx.runtime_sha,
        "prompt_version": PROMPT_VERSION,
        "buckets": {
            "score:3": ["score", 3, 10, 1.5, 1.5, false, null, 1.2, 1.1]
        }
    })
    .to_string();
    for payload in ["[]", "{", r#"{"buckets": 3}"#, array_bucket_table.as_str()] {
        fs::write(&bad_table, payload).unwrap();
        assert!(
            sidepull::gate::load_calibration_table(&bad_table).is_err(),
            "payload={payload}"
        );
        fx.config.calibration_table = Some(bad_table.clone());
        assert!(
            Engine::start(fx.config.clone()).await.is_err(),
            "payload={payload}"
        );
    }
    fx.config.calibration_table = Some(fx.dir.path().join("missing-table.json"));
    assert!(Engine::start(fx.config.clone()).await.is_err());
    assert!(
        !echo_file.exists(),
        "bad calibration table should fail before spawning worker"
    );

    let good_table = fx.dir.path().join("good-table.json");
    write_calibration_table(&good_table, &fx.model_sha, &fx.runtime_sha);
    let mut null_warning_table: Value =
        serde_json::from_str(&fs::read_to_string(&good_table).unwrap()).unwrap();
    null_warning_table["buckets"]["choice:2"]["warning"] = Value::Null;
    fs::write(&good_table, null_warning_table.to_string()).unwrap();
    assert!(sidepull::gate::load_calibration_table(&good_table).is_ok());
    let bad_gate = fx.dir.path().join("bad-gate.json");
    for payload in [
        "[]",
        r#"{"high_margin_threshold": 0.1, "low_margin_threshold": 0.5}"#,
    ] {
        fs::write(&bad_gate, payload).unwrap();
        assert!(
            sidepull::gate::load_gate_config(Some(&bad_gate)).is_err(),
            "gate payload={payload}"
        );
        fx.config.calibration_table = Some(good_table.clone());
        fx.config.gate_config = Some(bad_gate.clone());
        assert!(
            Engine::start(fx.config.clone()).await.is_err(),
            "gate payload={payload}"
        );
    }
    assert!(
        !echo_file.exists(),
        "bad gate config should fail before spawning worker"
    );
    fx.config.gate_config = None;

    // 2. Foreign provenance calibration fails AFTER handshake and drops the worker cleanly.
    let foreign_table = fx.dir.path().join("foreign-table.json");
    fs::write(
        &foreign_table,
        json!({
            "model_sha256": "f".repeat(64),
            "runtime_sha256": fx.runtime_sha,
            "prompt_version": PROMPT_VERSION,
        })
        .to_string(),
    )
    .unwrap();
    fx.config.calibration_table = Some(foreign_table);
    assert!(Engine::start(fx.config).await.is_err());
    assert!(
        echo_file.exists(),
        "worker completed handshake before provenance refusal"
    );
}

#[tokio::test]
async fn app_07_chunked_body_stops_reading_at_size_limit() {
    let mut fx = build_v1_fixture(deterministic_model(GEMMA), TESTED_LLAMA_REVISION, 2, false);
    fx.config.max_request_bytes = 200;
    let (engine, srv, _client) = start_http_v1(fx.config).await;

    let mut stream = tokio::net::TcpStream::connect(srv.addr()).await.unwrap();
    // Send two chunks totaling 250 bytes (> 200) and intentionally withhold the
    // terminating 0-length chunk: the server must reject with 413 immediately.
    let chunk1 = format!("{{{}", " ".repeat(149));
    let chunk2 = " ".repeat(100);
    let raw = format!(
        "POST /v1/decisions HTTP/1.1\r\nHost: local\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{}\r\n{:x}\r\n{}\r\n",
        chunk1.len(),
        chunk1,
        chunk2.len(),
        chunk2
    );
    stream.write_all(raw.as_bytes()).await.unwrap();
    stream.flush().await.unwrap();

    let mut buf = vec![0u8; 4096];
    let n = tokio::time::timeout(Duration::from_secs(3), stream.read(&mut buf))
        .await
        .expect("server must return 413 without waiting for further chunks")
        .unwrap();
    let response = String::from_utf8_lossy(&buf[..n]);
    assert!(
        response.starts_with("HTTP/1.1 413"),
        "expected 413 response, got: {response}"
    );
    assert!(
        response.contains("request_too_large"),
        "expected request_too_large error code, got: {response}"
    );

    engine.close().await;
}

#[tokio::test]
async fn app_08_09_internal_failures_structured_and_corruption_closes_backend() {
    // Non-corrupt internal failure (`reason: "internal"`) returns 500 and keeps backend ready.
    let mut non_corrupt = deterministic_model(GEMMA);
    non_corrupt["fail_mode"] = json!("stderr-fail");
    let fx_ok = build_v1_fixture(non_corrupt, TESTED_LLAMA_REVISION, 2, false);
    let (eng_ok, _srv_ok, mut client_ok) = start_http_v1(fx_ok.config).await;
    let resp_ok = client_ok
        .post_json("/v1/decisions", &sample_request())
        .await;
    assert_eq!(resp_ok.status, 500);
    assert_eq!(
        resp_ok.json()["error"],
        json!({
            "code": "internal_error",
            "message": "request failed internally",
            "retryable": false,
        })
    );
    assert!(!resp_ok.text().contains("private fixture detail"));
    assert_eq!(client_ok.get("/health").await.status, 200);
    eng_ok.close().await;

    // Protocol corruption (`wrong-qid`) returns 500 AND closes/reaps the backend (health -> 529).
    let mut corrupt = deterministic_model(GEMMA);
    corrupt["fail_mode"] = json!("wrong-qid");
    let fx_bad = build_v1_fixture(corrupt, TESTED_LLAMA_REVISION, 2, false);
    let (eng_bad, _srv_bad, mut client_bad) = start_http_v1(fx_bad.config).await;
    let pid = eng_bad.worker_pid().await.unwrap();
    let resp_bad = client_bad
        .post_json("/v1/decisions", &sample_request())
        .await;
    assert_eq!(resp_bad.status, 500);
    assert_eq!(
        resp_bad.json()["error"],
        json!({
            "code": "internal_error",
            "message": "request failed internally",
            "retryable": false,
        })
    );
    assert_eq!(client_bad.get("/health").await.status, 529);
    assert!(eng_bad.worker_pid().await.is_none());
    assert_pid_reaped(pid);
}

#[tokio::test]
async fn app_10_control_token_content_is_distinct_client_error() {
    let mut model = deterministic_model(GEMMA);
    model["fail_mode"] = json!("control");
    let fx = build_v1_fixture(model, TESTED_LLAMA_REVISION, 2, false);
    let (engine, _srv, mut client) = start_http_v1(fx.config).await;

    let resp = client.post_json("/v1/decisions", &sample_request()).await;
    let health = client.get("/health").await;
    assert_eq!(resp.status, 422);
    assert_eq!(resp.json()["error"]["code"], "unsupported_content");
    assert_eq!(health.status, 200);

    engine.close().await;
}

#[tokio::test]
async fn app_11_batched_opt_in_is_reported_and_off_by_default() {
    assert!(!NativeConfig::default().batched);
    let fx = build_v1_fixture(deterministic_model(GEMMA), TESTED_LLAMA_REVISION, 2, false);
    let (engine, _srv, mut client) = start_http_v1(fx.config.clone()).await;
    let models = client.get("/v1/models").await.json();
    let runtime = &models["models"][0]["runtime"];
    assert_eq!(runtime["batched"], false);
    assert_eq!(runtime["batched_context"], 0);
    engine.close().await;

    // Valid batched bounds: context_size..=max_questions * context_size.
    let mut valid_4096 = fx.config.clone();
    valid_4096.batched = true;
    valid_4096.batched_context = 4096;
    let e = Engine::start(valid_4096).await.unwrap();
    assert_eq!(e.profile()["batched_mode"], true);
    assert_eq!(e.profile()["batched_context"], 4096);
    e.close().await;

    // Below context_size (1024 < 2048) -> rejected.
    let mut too_small = fx.config.clone();
    too_small.batched = true;
    too_small.batched_context = 1024;
    assert!(Engine::start(too_small).await.is_err());

    // Exact upper bound (32 * 2048) -> accepted.
    let mut exact_max = fx.config.clone();
    exact_max.batched = true;
    exact_max.batched_context = 32 * 2048;
    let e_max = Engine::start(exact_max).await.unwrap();
    e_max.close().await;

    // Above upper bound (32 * 2048 + 1) -> rejected.
    let mut too_large = fx.config;
    too_large.batched = true;
    too_large.batched_context = 32 * 2048 + 1;
    assert!(Engine::start(too_large).await.is_err());
}

#[tokio::test]
async fn app_12_batched_cache_bounds_do_not_constrain_sequential_worker() {
    let fx = build_v1_fixture(deterministic_model(GEMMA), TESTED_LLAMA_REVISION, 2, false);

    // Sequential worker with small context_size or max_questions succeeds despite default batched_context=8192.
    let mut small_ctx = fx.config.clone();
    small_ctx.context_size = 128;
    let e1 = Engine::start(small_ctx.clone()).await.unwrap();
    assert_eq!(e1.profile()["batched_mode"], false);
    e1.close().await;

    let mut small_q = fx.config.clone();
    small_q.max_questions = 3;
    let e2 = Engine::start(small_q.clone()).await.unwrap();
    assert_eq!(e2.profile()["batched_mode"], false);
    e2.close().await;

    // Enabling batching on the exact same two configs trips the cap.
    small_ctx.batched = true;
    assert!(Engine::start(small_ctx).await.is_err());

    small_q.batched = true;
    assert!(Engine::start(small_q).await.is_err());
}

#[tokio::test]
async fn app_13_batched_worker_names_its_regime_in_public_body() {
    let fx_seq = build_v1_fixture(deterministic_model(GEMMA), TESTED_LLAMA_REVISION, 2, false);
    let (e_seq, _s1, mut c_seq) = start_http_v1(fx_seq.config).await;
    let seq_resp = c_seq.post_json("/v1/decisions", &sample_request()).await;
    assert_eq!(seq_resp.status, 200);
    assert!(seq_resp.json().get("evaluation").is_none());
    e_seq.close().await;

    let mut fx_bat = build_v1_fixture(deterministic_model(GEMMA), TESTED_LLAMA_REVISION, 2, false);
    fx_bat.config.batched = true;
    let (e_bat, _s2, mut c_bat) = start_http_v1(fx_bat.config).await;
    let bat_resp = c_bat.post_json("/v1/decisions", &sample_request()).await;
    assert_eq!(bat_resp.status, 200);
    assert_eq!(bat_resp.json()["evaluation"], json!({"mode": "batched"}));
    e_bat.close().await;

    let mut fb_model = deterministic_model(GEMMA);
    fb_model["force_fallback"] = json!(true);
    let mut fx_fb = build_v1_fixture(fb_model, TESTED_LLAMA_REVISION, 2, false);
    fx_fb.config.batched = true;
    let (e_fb, _s3, mut c_fb) = start_http_v1(fx_fb.config).await;
    let fb_resp = c_fb.post_json("/v1/decisions", &sample_request()).await;
    assert_eq!(fb_resp.status, 200);
    assert_eq!(
        fb_resp.json()["evaluation"],
        json!({"mode": "sequential", "fallback": "context"})
    );
    e_fb.close().await;
}

#[tokio::test]
async fn app_14_media_type_matching_ignores_case() {
    let fx = build_v1_fixture(deterministic_model(GEMMA), TESTED_LLAMA_REVISION, 2, false);
    let (engine, _srv, mut client) = start_http_v1(fx.config).await;

    let resp = client
        .post_raw(
            "/v1/decisions",
            serde_json::to_vec(&sample_request()).unwrap(),
            "Application/JSON; charset=utf-8",
        )
        .await;
    assert_eq!(resp.status, 200, "{}", resp.text());
    engine.close().await;
}

#[tokio::test]
async fn app_15_16_17_qwen4_and_gemma_model_id_routing_and_service_resolution() {
    // Qwen4 routes: explicit + omitted succeed identically, Gemma rejected with 404.
    let fx_q = build_v1_fixture(deterministic_model(QWEN4), TESTED_LLAMA_REVISION, 2, false);
    let (engine_q, _srv_q, mut client_q) = start_http_v1(fx_q.config).await;

    assert_eq!(
        client_q.get("/health").await.json(),
        json!({"status": "ok", "model": QWEN4})
    );
    assert_eq!(
        client_q.get("/v1/models").await.json()["models"][0]["id"],
        QWEN4
    );

    let req = sample_request();
    let with_qwen4 = with_override(req.clone(), "model", json!(QWEN4));
    let with_gemma = with_override(req.clone(), "model", json!(GEMMA));

    let explicit_dec = client_q.post_json("/v1/decisions", &with_qwen4).await;
    let explicit_alias = client_q.post_json("/v1/systemone", &with_qwen4).await;
    let omitted_dec = client_q.post_json("/v1/decisions", &req).await;
    let omitted_alias = client_q.post_json("/v1/systemone", &req).await;
    let wrong_dec = client_q.post_json("/v1/decisions", &with_gemma).await;
    let wrong_alias = client_q.post_json("/v1/systemone", &with_gemma).await;

    assert_eq!(explicit_dec.status, 200);
    assert_eq!(explicit_dec.json()["model"], QWEN4);
    assert_eq!(explicit_alias.json(), explicit_dec.json());
    assert_eq!(omitted_dec.json(), explicit_dec.json());
    assert_eq!(omitted_alias.json(), explicit_dec.json());
    assert_eq!(wrong_dec.status, 404);
    assert_eq!(wrong_dec.json()["error"]["code"], "unknown_model");
    assert_eq!(wrong_alias.status, 404);
    assert_eq!(wrong_alias.json()["error"]["code"], "unknown_model");

    // Direct Engine::decide service resolution (app case 17).
    let direct = engine_q
        .decide(req.clone(), Options::default())
        .await
        .unwrap();
    assert_eq!(direct["model"], QWEN4);
    let direct_err = engine_q
        .decide(with_gemma, Options::default())
        .await
        .unwrap_err();
    assert_eq!(direct_err.status, 404);
    assert_eq!(direct_err.code, "unknown_model");
    engine_q.close().await;

    // Gemma routes reject explicit Qwen4 on both endpoints (app case 16).
    let fx_g = build_v1_fixture(deterministic_model(GEMMA), TESTED_LLAMA_REVISION, 2, false);
    let (engine_g, _srv_g, mut client_g) = start_http_v1(fx_g.config).await;
    let g_dec = client_g.post_json("/v1/decisions", &with_qwen4).await;
    let g_alias = client_g.post_json("/v1/systemone", &with_qwen4).await;
    assert_eq!(g_dec.status, 404);
    assert_eq!(g_dec.json()["error"]["code"], "unknown_model");
    assert_eq!(g_alias.status, 404);
    assert_eq!(g_alias.json()["error"]["code"], "unknown_model");
    engine_g.close().await;
}

#[tokio::test]
async fn app_18_19_20_muse_glimmer_routes_sequential_batched_and_gemma_rejection() {
    // Muse Glimmer sequential (app case 18).
    let fx_m = build_v1_fixture(
        deterministic_model(GLIMMER),
        TESTED_LLAMA_REVISION,
        2,
        false,
    );
    let (engine_m, _srv_m, mut client_m) = start_http_v1(fx_m.config).await;

    assert_eq!(
        client_m.get("/health").await.json(),
        json!({"status": "ok", "model": GLIMMER})
    );
    assert_eq!(
        client_m.get("/v1/models").await.json()["models"][0]["id"],
        GLIMMER
    );
    let req = sample_request();
    let with_glimmer = with_override(req.clone(), "model", json!(GLIMMER));
    let explicit_dec = client_m.post_json("/v1/decisions", &with_glimmer).await;
    let explicit_alias = client_m.post_json("/v1/systemone", &with_glimmer).await;
    let omitted_dec = client_m.post_json("/v1/decisions", &req).await;
    let omitted_alias = client_m.post_json("/v1/systemone", &req).await;
    let wrong_gemma = client_m
        .post_json(
            "/v1/decisions",
            &with_override(req.clone(), "model", json!(GEMMA)),
        )
        .await;
    let wrong_qwen4 = client_m
        .post_json(
            "/v1/systemone",
            &with_override(req.clone(), "model", json!(QWEN4)),
        )
        .await;

    assert_eq!(explicit_dec.status, 200);
    assert_eq!(explicit_dec.json()["model"], GLIMMER);
    assert_eq!(explicit_alias.json(), explicit_dec.json());
    assert_eq!(omitted_dec.json(), explicit_dec.json());
    assert_eq!(omitted_alias.json(), explicit_dec.json());
    assert_eq!(wrong_gemma.status, 404);
    assert_eq!(wrong_gemma.json()["error"]["code"], "unknown_model");
    assert_eq!(wrong_qwen4.status, 404);
    assert_eq!(wrong_qwen4.json()["error"]["code"], "unknown_model");
    engine_m.close().await;

    // Muse Glimmer batched + fallback (app case 19).
    let mut fx_mb = build_v1_fixture(
        deterministic_model(GLIMMER),
        TESTED_LLAMA_REVISION,
        2,
        false,
    );
    fx_mb.config.batched = true;
    let (e_mb, _s_mb, mut c_mb) = start_http_v1(fx_mb.config).await;
    let m_profile = &c_mb.get("/v1/models").await.json()["models"][0];
    assert_eq!(m_profile["id"], GLIMMER);
    assert_eq!(m_profile["runtime"]["batched"], true);
    let batched = c_mb.post_json("/v1/decisions", &req).await;
    assert_eq!(batched.status, 200);
    assert_eq!(batched.json()["model"], GLIMMER);
    assert_eq!(batched.json()["evaluation"], json!({"mode": "batched"}));
    e_mb.close().await;

    let mut fb_glimmer = deterministic_model(GLIMMER);
    fb_glimmer["force_fallback"] = json!(true);
    let mut fx_mfb = build_v1_fixture(fb_glimmer, TESTED_LLAMA_REVISION, 2, false);
    fx_mfb.config.batched = true;
    let (e_mfb, _s_mfb, mut c_mfb) = start_http_v1(fx_mfb.config).await;
    let declined = c_mfb.post_json("/v1/systemone", &with_glimmer).await;
    assert_eq!(declined.status, 200);
    assert_eq!(declined.json()["model"], GLIMMER);
    assert_eq!(
        declined.json()["evaluation"],
        json!({"mode": "sequential", "fallback": "context"})
    );
    e_mfb.close().await;

    // Gemma rejects explicit Muse Glimmer (app case 20).
    let fx_g = build_v1_fixture(deterministic_model(GEMMA), TESTED_LLAMA_REVISION, 2, false);
    let (e_g, _s_g, mut c_g) = start_http_v1(fx_g.config).await;
    assert_eq!(
        c_g.post_json("/v1/decisions", &with_glimmer).await.status,
        404
    );
    assert_eq!(
        c_g.post_json("/v1/systemone", &with_glimmer).await.status,
        404
    );
    e_g.close().await;
}

// ===========================================================================
// PART 2: unridden/tests/test_api_contract.py (19 cases)
// ===========================================================================

#[test]
fn contract_01_gpu_validator_accepts_shipped_frozen_cases() {
    let path = repo_root().join("unridden/examples/api-v1-cases.json");
    assert_eq!(file_digest(&path).unwrap(), FROZEN_CASES_SHA256);
    let parsed: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    assert_eq!(parsed["model"], MODEL_ID);
    assert_eq!(MODEL_ID, GEMMA);
}

#[tokio::test]
async fn contract_02_08_schema_preservation_and_invalid_rejections() {
    let fx = build_v1_fixture(
        json!({
            "model_id": GEMMA,
            "labels": ["A", "B", "C", "D"],
            "label_token_ids": [101, 102, 103, 104],
            "logits_mode": "deterministic",
        }),
        TESTED_LLAMA_REVISION,
        2,
        false,
    );
    let (engine, _srv, mut client) = start_http_v1(fx.config).await;

    // Preserves structured values, question order, option key order, and score legend.
    let ok = client.post_json("/v1/decisions", &contract_request()).await;
    assert_eq!(ok.status, 200, "{}", ok.text());
    let body = ok.json();
    assert_eq!(
        obj_keys(&body["answers"]),
        vec!["route", "severity", "urgent"]
    );
    assert_eq!(
        obj_keys(&body["answers"]["route"]["probabilities"]),
        vec!["support", "sales"]
    );
    assert_eq!(
        body["answers"]["severity"]["legend"],
        json!({"0": "low", "1": {"name": "medium"}, "2": ["high"]})
    );

    // 6 invalid/ambiguous payloads rejected with 422.
    let invalid_raws: &[&[u8]] = &[
        br#"{"state":7,"questions":{"q":{"type":"noul","instructions":"x"}}}"#,
        br#"{"state":"x","questions":{}}"#,
        br#"{"state":"x","questions":{"q":{"type":"choice","instructions":null,"criteria":{"only":"one"}}}}"#,
        br#"{"state":"x","questions":{"q":{"type":"noul","instructions":null,"criteria":null}}}"#,
        br#"{"state":{"bad":Infinity},"questions":{"q":{"type":"noul","instructions":"x"}}}"#,
        br#"{"state":"x","questions":{"q":{"type":"noul","instructions":"x","extra":1}}}"#,
    ];
    for (idx, payload) in invalid_raws.iter().enumerate() {
        let resp = client
            .post_raw("/v1/decisions", payload.to_vec(), "application/json")
            .await;
        assert_eq!(resp.status, 422, "invalid case {idx}: {}", resp.text());
        assert_eq!(resp.json()["error"]["code"], "invalid_request");
    }

    engine.close().await;
}

#[tokio::test]
async fn contract_09_10_17_compiler_prompt_exclusion_capacity_and_shared_prefix() {
    let echo_dir = tempdir().unwrap();
    let echo_file = echo_dir.path().join("echo.jsonl");
    let fx = build_v1_fixture(
        json!({
            "model_id": GEMMA,
            "labels": ["A", "B", "C", "D"],
            "label_token_ids": [101, 102, 103, 104],
            "echo_path": echo_file.to_string_lossy(),
        }),
        TESTED_LLAMA_REVISION,
        2,
        false,
    );
    let engine = Engine::start(fx.config).await.unwrap();

    // Case 9 & 17: evaluate contract_request, then evaluate renamed single choice question.
    let req = contract_request();
    let r1 = engine
        .decide(
            req.clone(),
            Options {
                diagnostics: true,
                probe: false,
            },
        )
        .await
        .unwrap();
    let renamed = json!({
        "state": req["state"],
        "questions": {"different-id": req["questions"]["route"]},
    });
    let r2 = engine
        .decide(
            renamed,
            Options {
                diagnostics: true,
                probe: false,
            },
        )
        .await
        .unwrap();

    // Exact prompt invariance when renaming question ID.
    assert_eq!(
        r1["diagnostics"]["route"]["prompt_sha256"],
        r2["diagnostics"]["different-id"]["prompt_sha256"]
    );
    assert_eq!(
        r1["diagnostics"]["route"]["raw_label_logits"],
        r2["diagnostics"]["different-id"]["raw_label_logits"]
    );

    // Inspect echoed compiled worker payloads directly.
    let events: Vec<Value> = fs::read_to_string(&echo_file)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .filter(|v: &Value| v["event"] == "request")
        .collect();
    assert_eq!(events.len(), 2);
    let batch1 = events[0]["request"]["questions"].as_array().unwrap();
    let route = &batch1[0];
    let content = route["messages"][0]["content"].as_str().unwrap();
    assert_eq!(route["id"], "route");
    assert!(content.contains("A: support"));
    assert!(content.contains(r#"B: sales - {"when":"new business"}"#));
    assert!(!content.contains("route"));
    assert!(content.contains("email bounced"));
    assert_eq!(route["answer_prefix"], "Answer:\n");
    assert_eq!(route["labels"], json!(["A", "B"]));
    assert_eq!(route["prompt_version"], PROMPT_VERSION);

    let renamed_q = &events[1]["request"]["questions"][0];
    assert_eq!(renamed_q["messages"], route["messages"]);

    // Case 17: shared_prefix_bytes marks the exact identical prefix ending in "\nQUESTION:\n".
    let mut heads = std::collections::HashSet::new();
    for q in batch1 {
        let text = q["messages"][0]["content"].as_str().unwrap();
        let n = q["shared_prefix_bytes"].as_u64().unwrap() as usize;
        let head = std::str::from_utf8(&text.as_bytes()[..n]).unwrap();
        assert!(head.ends_with("\nQUESTION:\n"), "head={head:?}");
        heads.insert(head.to_owned());
    }
    assert_eq!(heads.len(), 1);

    // Case 10: cardinality above backend capacity (5 > 4) -> 422 budget_error.
    let mut five = Map::new();
    for i in 0..5 {
        five.insert(i.to_string(), Value::Null);
    }
    let over_cap = engine
        .decide(
            json!({
                "state": "x",
                "questions": {
                    "q": {"type": "choice", "instructions": "pick", "criteria": Value::Object(five)}
                }
            }),
            Options::default(),
        )
        .await
        .unwrap_err();
    assert_eq!(over_cap.status, 422);
    assert_eq!(over_cap.code, "budget_error");

    engine.close().await;
}

#[tokio::test]
async fn contract_11_mapping_typed_answers_literal_score_and_no_carryover_reuse() {
    let fx = build_v1_fixture(
        json!({
            "model_id": GEMMA,
            "labels": ["A", "B", "C", "D"],
            "label_token_ids": [101, 102, 103, 104],
            "question_overrides": {
                "route": {
                    "label_logits": [0.0, 3.0_f64.ln()],
                    "allowed_label_mass": 0.25,
                    "full_vocabulary_argmax": {"token_id": 999, "logit": 8.0},
                    "prompt_tokens": 19,
                    "processed_tokens": 19,
                    "reused_tokens": 0,
                    "cache_cleared": true,
                    "timing_ms": 2.5,
                },
                "severity": {
                    "label_logits": [0.2_f64.ln(), 0.3_f64.ln(), 0.5_f64.ln()],
                    "allowed_label_mass": 0.9,
                    "full_vocabulary_argmax": {"token_id": 103, "logit": 4.0},
                    "prompt_tokens": 20,
                    "processed_tokens": 8,
                    "reused_tokens": 12,
                    "cache_cleared": false,
                    "timing_ms": 3.0,
                },
                "urgent": {
                    "label_logits": [0.8_f64.ln(), 0.2_f64.ln()],
                    "allowed_label_mass": 0.7,
                    "full_vocabulary_argmax": {"token_id": 101, "logit": 3.0},
                    "prompt_tokens": 18,
                    "processed_tokens": 6,
                    "reused_tokens": 12,
                    "cache_cleared": false,
                    "timing_ms": 2.0,
                },
            },
        }),
        TESTED_LLAMA_REVISION,
        2,
        false,
    );
    let engine = Engine::start(fx.config).await.unwrap();
    let resp = engine
        .decide(
            contract_request(),
            Options {
                diagnostics: true,
                probe: false,
            },
        )
        .await
        .unwrap();

    let choice = &resp["answers"]["route"];
    assert_eq!(choice["type"], "choice");
    assert_eq!(choice["choice"], "sales");
    approx_eq(
        choice["probabilities"]["support"].as_f64().unwrap(),
        0.25,
        1e-12,
    );
    approx_eq(
        choice["probabilities"]["sales"].as_f64().unwrap(),
        0.75,
        1e-12,
    );
    approx_eq(choice["confidence"].as_f64().unwrap(), 0.75, 1e-12);

    let score = &resp["answers"]["severity"];
    assert_eq!(score["type"], "score");
    approx_eq(score["score"].as_f64().unwrap(), 1.3, 1e-12);
    assert_eq!(
        score["legend"],
        json!({"0": "low", "1": {"name": "medium"}, "2": ["high"]})
    );
    approx_eq(score["confidence"].as_f64().unwrap(), 0.5, 1e-12);

    let noul = &resp["answers"]["urgent"];
    assert_eq!(noul["type"], "noul");
    assert!(noul.get("confidence").is_none());
    approx_eq(noul["noul"].as_f64().unwrap(), 0.8, 1e-12);

    assert_eq!(
        resp["usage"],
        json!({"input_tokens": 33, "output_tokens": 0})
    );

    let diag = &resp["diagnostics"]["route"];
    assert_eq!(diag["token_mapping"], json!({"A": 101, "B": 102}));
    approx_eq(diag["logit_margin"].as_f64().unwrap(), 3.0_f64.ln(), 1e-12);
    approx_eq(diag["probability_margin"].as_f64().unwrap(), 0.5, 1e-12);
    let expected_ent = -(0.25 * 0.25_f64.ln() + 0.75 * 0.75_f64.ln()) / 2.0_f64.ln();
    approx_eq(
        diag["normalized_entropy"].as_f64().unwrap(),
        expected_ent,
        1e-12,
    );
    assert_eq!(
        diag["conditional_score_semantics"],
        "softmax_over_allowed_single_token_labels_v1"
    );
    assert_eq!(diag["prompt_version"], PROMPT_VERSION);
    assert_eq!(diag["cache_cleared"], true);
    assert_eq!(diag["reused_tokens"], 0);

    let reused = &resp["diagnostics"]["severity"];
    approx_eq(
        reused["logit_margin"].as_f64().unwrap(),
        0.5_f64.ln() - 0.3_f64.ln(),
        1e-12,
    );
    approx_eq(reused["probability_margin"].as_f64().unwrap(), 0.2, 1e-12);
    assert_eq!(reused["prompt_tokens"], 20);
    assert_eq!(reused["processed_tokens"], 8);
    assert_eq!(reused["cache_cleared"], false);
    assert_eq!(reused["reused_tokens"], 12);

    // Carried-over reuse on the first question (`leak`) is rejected with 500 and reaps worker.
    let leak_err = engine
        .decide(
            json!({
                "state": "x",
                "questions": {"leak": {"type": "noul", "instructions": "carried"}}
            }),
            Options::default(),
        )
        .await
        .unwrap_err();
    assert_eq!(leak_err.status, 500);
    assert_eq!(engine.health().unwrap_err().status, 529);
}

#[tokio::test]
async fn contract_12_18_inconsistent_token_accounting_and_partial_batches_rejected() {
    for fault in [
        "bad-tokens-sum",
        "bad-cache-cleared",
        "bad-batch-seq",
        "empty-questions",
    ] {
        let mut model = deterministic_model(GEMMA);
        model["fail_mode"] = json!(fault);
        let fx = build_v1_fixture(model, TESTED_LLAMA_REVISION, 2, false);
        let engine = Engine::start(fx.config).await.unwrap();
        let err = engine
            .decide(sample_request(), Options::default())
            .await
            .unwrap_err();
        assert_eq!(err.status, 500, "fault={fault}");
        assert_eq!(engine.health().unwrap_err().status, 529, "fault={fault}");
    }
}

#[tokio::test]
async fn contract_13_14_15_16_batched_mapping_fallbacks_contradictions_and_handshake() {
    // Case 13: batched reports siblings cleanly and charges shared prefix once.
    let mut fx_b = build_v1_fixture(
        json!({
            "model_id": GEMMA,
            "labels": ["A", "B", "C", "D"],
            "label_token_ids": [101, 102, 103, 104],
            "question_overrides": {
                "route": {"prompt_tokens": 20, "processed_tokens": 20, "reused_tokens": 0, "cache_cleared": true},
                "severity": {"prompt_tokens": 20, "processed_tokens": 8, "reused_tokens": 12, "cache_cleared": false},
                "urgent": {"prompt_tokens": 20, "processed_tokens": 8, "reused_tokens": 12, "cache_cleared": false},
            },
        }),
        TESTED_LLAMA_REVISION,
        2,
        false,
    );
    fx_b.config.batched = true;
    let e_b = Engine::start(fx_b.config).await.unwrap();
    let resp = e_b
        .decide(
            contract_request(),
            Options {
                diagnostics: true,
                probe: false,
            },
        )
        .await
        .unwrap();
    for key in ["route", "severity", "urgent"] {
        assert_eq!(resp["diagnostics"][key]["evaluation_mode"], "batched");
        assert_eq!(resp["diagnostics"][key]["batch_sequences"], 3);
    }
    assert_eq!(resp["usage"]["input_tokens"], 36);
    assert_eq!(resp["evaluation"], json!({"mode": "batched"}));
    e_b.close().await;

    // Case 14 (valid named fallback): batched worker answers sequentially with reason "context".
    let mut fb_cfg = deterministic_model(GEMMA);
    fb_cfg["force_fallback"] = json!(true);
    let mut fx_fb = build_v1_fixture(fb_cfg, TESTED_LLAMA_REVISION, 2, false);
    fx_fb.config.batched = true;
    let e_fb = Engine::start(fx_fb.config).await.unwrap();
    let fb = e_fb
        .decide(
            sample_request(),
            Options {
                diagnostics: true,
                probe: false,
            },
        )
        .await
        .unwrap();
    for key in ["route", "severity", "true_check"] {
        assert_eq!(fb["diagnostics"][key]["evaluation_mode"], "sequential");
    }
    assert_eq!(
        fb["evaluation"],
        json!({"mode": "sequential", "fallback": "context"})
    );
    e_fb.close().await;

    // Cases 14 & 15: self-contradicting batched/sequential worker reports are all rejected (500 + reap).
    for (batched, fault) in [
        (true, "silent-fallback"),
        (false, "seq-claims-batched"),
        (false, "seq-claims-fallback"),
        (true, "mixed-eval-modes"),
        (true, "fallback-not-taken"),
        (true, "bad-sibling-count"),
    ] {
        let mut cfg = deterministic_model(GEMMA);
        cfg["fail_mode"] = json!(fault);
        let mut fx = build_v1_fixture(cfg, TESTED_LLAMA_REVISION, 2, false);
        fx.config.batched = batched;
        let e = Engine::start(fx.config).await.unwrap();
        let err = e
            .decide(sample_request(), Options::default())
            .await
            .unwrap_err();
        assert_eq!(err.status, 500, "batched={batched} fault={fault}");
        assert_eq!(e.health().unwrap_err().status, 529);
    }

    // Case 16: handshake batched_context contradicting mode is rejected at startup.
    let mut bad_seq_hello = deterministic_model(GEMMA);
    bad_seq_hello["batched_context_override"] = json!(8192);
    let fx_h1 = build_v1_fixture(bad_seq_hello, TESTED_LLAMA_REVISION, 2, false);
    assert!(Engine::start(fx_h1.config).await.is_err());

    let mut bad_bat_hello = deterministic_model(GEMMA);
    bad_bat_hello["batched_context_override"] = json!(1024);
    let mut fx_h2 = build_v1_fixture(bad_bat_hello, TESTED_LLAMA_REVISION, 2, false);
    fx_h2.config.batched = true;
    fx_h2.config.batched_context = 4096;
    assert!(Engine::start(fx_h2.config).await.is_err());
}

#[test]
fn contract_19_softmax_does_not_create_negative_tail_probability() {
    let probs = stable_softmax(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -100.0]).unwrap();
    assert!(probs.iter().all(|&p| p >= 0.0));
    approx_eq(probs.iter().sum::<f64>(), 1.0, 1e-12);
    assert!(*probs.last().unwrap() > 0.0);
}

// ===========================================================================
// PART 3: unridden/tests/test_api_native_backend.py (24 cases)
// ===========================================================================

#[tokio::test]
async fn native_01_owns_one_correlated_child_and_records_stderr_diagnostic() {
    let mut cfg = deterministic_model(GEMMA);
    cfg["stderr_hello"] = json!("fixture native diagnostic");
    let fx = build_v1_fixture(cfg, TESTED_LLAMA_REVISION, 2, false);
    let log_path = fx.config.log.clone();
    let engine = Engine::start(fx.config).await.unwrap();

    let owned_pid = engine.worker_pid().await.expect("live worker pid");
    assert!(owned_pid > 0);
    let result = engine
        .decide(
            json!({
                "model": GEMMA,
                "state": "x",
                "questions": {
                    "q": {"type": "choice", "instructions": "pick", "criteria": {"left": null, "right": null}}
                }
            }),
            Options::default(),
        )
        .await
        .unwrap();
    assert!(result["answers"].get("q").is_some());

    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let log = fs::read_to_string(&log_path).unwrap_or_default();
        if log.contains("fixture native diagnostic") {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "stderr diagnostic never reached log"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    engine.close().await;
    assert!(engine.worker_pid().await.is_none());
    assert_eq!(engine.health().unwrap_err().status, 529);
    assert_pid_reaped(owned_pid);
}

#[tokio::test]
async fn native_02_05_protocol_corruption_or_timeout_reaps_owned_child() {
    for (mode, expected_status) in [
        ("junk", 500u16),
        ("oversize", 500),
        ("hang", 408),
        ("flood", 408),
    ] {
        let mut cfg = deterministic_model(GEMMA);
        cfg["fail_mode"] = json!(mode);
        let mut fx = build_v1_fixture(cfg, TESTED_LLAMA_REVISION, 2, false);
        fx.config.max_response_bytes = 2048;
        fx.config.request_timeout = if matches!(mode, "hang" | "flood") {
            Duration::from_millis(300)
        } else {
            Duration::from_secs(2)
        };
        let log_path = fx.config.log.clone();
        let engine = Engine::start(fx.config).await.unwrap();
        let owned_pid = engine.worker_pid().await.expect("worker pid");

        let err = engine
            .decide(sample_request(), Options::default())
            .await
            .unwrap_err();
        assert_eq!(err.status, expected_status, "mode={mode}");
        assert!(engine.worker_pid().await.is_none(), "mode={mode}");
        assert_eq!(engine.health().unwrap_err().status, 529, "mode={mode}");
        assert_pid_reaped(owned_pid);
        if mode == "flood" {
            let log = fs::read_to_string(&log_path).unwrap_or_default();
            assert!(log.len() >= 5000, "flood stderr should have drained to log");
        }
    }
}

#[tokio::test]
async fn native_06_07_batched_opt_in_and_sequential_default_held_to_handshake() {
    // Batched reaches child and reports batched.
    let fx = build_v1_fixture(deterministic_model(GEMMA), TESTED_LLAMA_REVISION, 2, false);
    let mut batched_cfg = fx.config.clone();
    batched_cfg.batched = true;
    batched_cfg.batched_context = 4096;
    let e_bat = Engine::start(batched_cfg).await.unwrap();
    assert_eq!(e_bat.profile()["batched_mode"], true);
    assert_eq!(e_bat.profile()["batched_context"], 4096);
    let r_bat = e_bat
        .decide(
            sample_request(),
            Options {
                diagnostics: true,
                probe: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(r_bat["diagnostics"]["route"]["evaluation_mode"], "batched");
    e_bat.close().await;

    // Sequential default never asks child for batched work.
    let e_seq = Engine::start(fx.config).await.unwrap();
    assert_eq!(e_seq.profile()["batched_mode"], false);
    assert_eq!(e_seq.profile()["batched_context"], 0);
    let r_seq = e_seq
        .decide(
            sample_request(),
            Options {
                diagnostics: true,
                probe: false,
            },
        )
        .await
        .unwrap();
    assert_eq!(
        r_seq["diagnostics"]["route"]["evaluation_mode"],
        "sequential"
    );
    assert_eq!(r_seq["diagnostics"]["route"]["batch_sequences"], 1);
    e_seq.close().await;

    // Mismatched handshake (worker reports batched_mode=false when config requested true) -> refused.
    let mut mismatch = deterministic_model(GEMMA);
    mismatch["batched_mode_override"] = json!(false);
    let mut fx_mis = build_v1_fixture(mismatch, TESTED_LLAMA_REVISION, 2, false);
    fx_mis.config.batched = true;
    assert!(Engine::start(fx_mis.config).await.is_err());
}

#[tokio::test]
async fn native_08_09_model_hash_pin_and_control_token_keeps_child_alive() {
    // Model hash pin refuses different model before launching.
    let mut fx_pin = build_v1_fixture(deterministic_model(GEMMA), TESTED_LLAMA_REVISION, 2, false);
    fx_pin.config.model_sha256 = Some("0".repeat(64));
    assert!(Engine::start(fx_pin.config).await.is_err());

    // Control-token rejection keeps the child alive and names unsupported_content.
    let mut fx_ctl = build_v1_fixture(deterministic_model(GEMMA), TESTED_LLAMA_REVISION, 2, false);
    fx_ctl.config.model_sha256 = Some(fx_ctl.model_sha.clone());
    let engine = Engine::start(fx_ctl.config).await.unwrap();
    let pid_before = engine.worker_pid().await.unwrap();

    let err = engine
        .decide(
            json!({
                "state": "x",
                "questions": {"control": {"type": "noul", "instructions": "check"}}
            }),
            Options::default(),
        )
        .await
        .unwrap_err();
    assert_eq!(err.status, 422);
    assert_eq!(err.code, "unsupported_content");
    assert!(engine.health().is_ok());
    assert_eq!(engine.worker_pid().await, Some(pid_before));

    // Subsequent ordinary request still succeeds on the exact same child.
    let ok = engine
        .decide(sample_request(), Options::default())
        .await
        .unwrap();
    assert_eq!(ok["usage"]["output_tokens"], 0);
    engine.close().await;
}

#[tokio::test]
async fn native_10_11_tested_and_untested_revisions_provenance() {
    #[cfg(feature = "fetch")]
    assert_eq!(
        TESTED_LLAMA_REVISION,
        sidepull::fetch::TESTED_LLAMA_REVISION
    );

    let fx_tested = build_v1_fixture(deterministic_model(GEMMA), TESTED_LLAMA_REVISION, 2, false);
    let e_tested = Engine::start(fx_tested.config).await.unwrap();
    assert_eq!(e_tested.profile()["llama_revision"], TESTED_LLAMA_REVISION);
    assert_eq!(e_tested.profile()["tested_revision"], true);
    assert_eq!(
        e_tested.models()["models"][0]["runtime"]["tested_revision"],
        true
    );
    e_tested.close().await;

    let other = "0".repeat(40);
    let fx_untested = build_v1_fixture(deterministic_model(GEMMA), &other, 2, false);
    let e_untested = Engine::start(fx_untested.config).await.unwrap();
    assert_eq!(e_untested.profile()["llama_revision"], other);
    assert_eq!(e_untested.profile()["tested_revision"], false);
    assert_eq!(
        e_untested.models()["models"][0]["runtime"]["tested_revision"],
        false
    );
    // Untested revision is provenance-only, never a refusal.
    let ok = e_untested
        .decide(sample_request(), Options::default())
        .await
        .unwrap();
    assert_eq!(ok["usage"]["output_tokens"], 0);
    e_untested.close().await;
}

#[tokio::test]
async fn native_12_14_corrupted_manifest_refused() {
    for corruption in ["runtime", "executable", "revision"] {
        let fx = build_v1_fixture(deterministic_model(GEMMA), TESTED_LLAMA_REVISION, 2, false);
        let manifest_path = fx.dir.path().join("build.json");
        let mut recorded = fx.manifest_json.clone();
        match corruption {
            "runtime" => {
                fs::write(fx.dir.path().join("runtime/libfixture.so"), b"tampered").unwrap();
            }
            "executable" => {
                recorded["executable_sha256"] = json!("0".repeat(64));
                fs::write(&manifest_path, recorded.to_string()).unwrap();
            }
            "revision" => {
                recorded.as_object_mut().unwrap().remove("llama_revision");
                fs::write(&manifest_path, recorded.to_string()).unwrap();
            }
            _ => unreachable!(),
        }
        assert!(
            Engine::start(fx.config).await.is_err(),
            "corruption={corruption} should be refused"
        );
    }
}

#[tokio::test]
async fn named_workers_cannot_substitute_for_each_other_even_with_identical_hashes() {
    let fx = build_v1_fixture(deterministic_model(GEMMA), TESTED_LLAMA_REVISION, 2, false);
    let root = fx.dir.path();
    fs::create_dir(root.join("build")).unwrap();
    let mut config = fx.config;
    let mut manifest = fx.manifest_json;
    for product in ["sidepull", "unridden"] {
        for kind in ["worker", "snapshot-worker"] {
            support::install_fixture_worker(&root.join(format!("build/{product}-{kind}")));
        }
    }
    for (product, other) in [("sidepull", "unridden"), ("unridden", "sidepull")] {
        let declared = format!("build/{product}-worker");
        manifest["executable"] = json!(declared);
        fs::write(&config.manifest, manifest.to_string()).unwrap();
        config.worker = Some(root.join(format!("build/{other}-worker")));
        let error = Engine::start(config.clone())
            .await
            .err()
            .expect("wrong path");
        assert!(error.message.contains("worker path mismatch"));

        config.worker = Some(root.join(declared));
        let engine = Engine::start(config.clone()).await.unwrap();
        engine.close().await;

        manifest["executable"] = json!(format!("build/{product}-snapshot-worker"));
        fs::write(&config.manifest, manifest.to_string()).unwrap();
        config.worker = None;
        let error = Engine::start(config.clone())
            .await
            .err()
            .expect("wrong kind");
        assert!(error.message.contains("kind"));
    }
}

#[tokio::test]
async fn native_15_16_17_18_19_manifest_relocation_schema1_and_schema_validation() {
    // Case 15: relocatable schema 2 install verifies after moving to another directory.
    let parent = tempdir().unwrap();
    let origin = parent.path().join("origin");
    fs::create_dir(&origin).unwrap();
    let fx_src = build_v1_fixture(deterministic_model(GEMMA), TESTED_LLAMA_REVISION, 2, false);
    for entry in fs::read_dir(fx_src.dir.path()).unwrap() {
        let entry = entry.unwrap();
        let dest = origin.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            fs::create_dir(&dest).unwrap();
            for sub in fs::read_dir(entry.path()).unwrap() {
                let sub = sub.unwrap();
                fs::copy(sub.path(), dest.join(sub.file_name())).unwrap();
            }
        } else {
            fs::copy(entry.path(), &dest).unwrap();
            #[cfg(unix)]
            if entry.file_name() == "worker" {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(&dest, fs::Permissions::from_mode(0o700)).unwrap();
            }
        }
    }
    let moved = parent.path().join("moved");
    fs::rename(&origin, &moved).unwrap();
    let build_text = fs::read_to_string(moved.join("build.json")).unwrap();
    assert!(!build_text.contains("origin"));
    let moved_cfg = NativeConfig {
        manifest: moved.join("build.json"),
        worker: Some(moved.join("worker")),
        model: moved.join("model.gguf"),
        log: moved.join("worker.log"),
        startup_timeout: Duration::from_secs(5),
        request_timeout: Duration::from_secs(5),
        ..NativeConfig::default()
    };
    let e_moved = Engine::start(moved_cfg).await.unwrap();
    assert_eq!(
        e_moved
            .decide(sample_request(), Options::default())
            .await
            .unwrap()["usage"]["output_tokens"],
        0
    );
    e_moved.close().await;

    // Case 16: legacy absolute schema 1 install still starts.
    let fx_s1 = build_v1_fixture(deterministic_model(GEMMA), TESTED_LLAMA_REVISION, 1, false);
    assert_eq!(fx_s1.manifest_json["schema_version"], 1);
    let e_s1 = Engine::start(fx_s1.config).await.unwrap();
    assert_eq!(
        e_s1.decide(sample_request(), Options::default())
            .await
            .unwrap()["usage"]["output_tokens"],
        0
    );
    e_s1.close().await;

    // Cases 17 & 18: absolute executable or runtime_dir in schema 2 manifest is refused.
    for field in ["executable", "runtime_dir"] {
        let fx_abs = build_v1_fixture(deterministic_model(GEMMA), TESTED_LLAMA_REVISION, 2, false);
        let manifest_path = fx_abs.dir.path().join("build.json");
        let mut recorded = fx_abs.manifest_json.clone();
        let rel = recorded[field].as_str().unwrap().to_owned();
        recorded[field] = json!(fx_abs.dir.path().join(rel).to_string_lossy());
        fs::write(&manifest_path, recorded.to_string()).unwrap();
        assert!(
            Engine::start(fx_abs.config).await.is_err(),
            "absolute {field} in schema 2 must be refused"
        );
    }

    // Case 19: unknown schema version (3) is refused.
    let fx_s3 = build_v1_fixture(deterministic_model(GEMMA), TESTED_LLAMA_REVISION, 2, false);
    let mut recorded = fx_s3.manifest_json.clone();
    recorded["schema_version"] = json!(3);
    fs::write(fx_s3.dir.path().join("build.json"), recorded.to_string()).unwrap();
    assert!(Engine::start(fx_s3.config).await.is_err());
}

#[tokio::test]
async fn native_20_internal_preflight_disagreement_is_500_and_keeps_child_alive() {
    let fx = build_v1_fixture(deterministic_model(GEMMA), TESTED_LLAMA_REVISION, 2, false);
    let engine = Engine::start(fx.config).await.unwrap();
    let pid_before = engine.worker_pid().await.unwrap();

    let err = engine
        .decide(
            json!({
                "state": "x",
                "questions": {"internal": {"type": "noul", "instructions": "x"}}
            }),
            Options::default(),
        )
        .await
        .unwrap_err();
    assert_eq!(err.status, 500);
    assert_eq!(err.code, "internal_error");
    assert!(engine.health().is_ok());
    assert_eq!(engine.worker_pid().await, Some(pid_before));
    engine.close().await;
}

#[tokio::test]
async fn native_21_22_shard_forwarding_and_missing_shard_refusal() {
    let echo_dir = tempdir().unwrap();
    let echo_file = echo_dir.path().join("echo.jsonl");
    let mut fx = build_v1_fixture(
        json!({
            "labels": ["A", "B", "C"],
            "label_token_ids": [11, 12, 13],
            "logits_mode": "deterministic",
            "echo_path": echo_file.to_string_lossy(),
        }),
        TESTED_LLAMA_REVISION,
        2,
        false,
    );
    let shard = fx.dir.path().join("engram.gguf_file");
    fs::write(&shard, b"engram-fixture").unwrap();
    fx.config.shard = Some(shard.clone());

    let engine = Engine::start(fx.config.clone()).await.unwrap();
    assert_eq!(engine.profile()["model_id"], QWEN4);
    let res = engine
        .decide(
            json!({
                "model": QWEN4,
                "state": "x",
                "questions": {"q": {"type": "choice", "instructions": "pick", "criteria": {"left": null, "right": null}}}
            }),
            Options::default(),
        )
        .await
        .unwrap();
    assert_eq!(res["model"], QWEN4);
    engine.close().await;

    let first_event: Value = serde_json::from_str(
        fs::read_to_string(&echo_file)
            .unwrap()
            .lines()
            .next()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(first_event["shard"], shard.to_string_lossy().as_ref());

    // Case 22: missing shard is refused before launch.
    let echo_missing = echo_dir.path().join("echo-missing.jsonl");
    let mut fx_miss = build_v1_fixture(
        json!({"echo_path": echo_missing.to_string_lossy()}),
        TESTED_LLAMA_REVISION,
        2,
        false,
    );
    fx_miss.config.shard = Some(fx_miss.dir.path().join("missing.gguf_file"));
    assert!(Engine::start(fx_miss.config).await.is_err());
    assert!(
        !echo_missing.exists(),
        "missing shard must fail before spawn"
    );
}

#[tokio::test]
async fn native_23_24_muse_glimmer_sequential_and_batched() {
    for batched in [false, true] {
        let mut fx = build_v1_fixture(
            deterministic_model(GLIMMER),
            TESTED_LLAMA_REVISION,
            2,
            false,
        );
        fx.config.batched = batched;
        fx.config.batched_context = if batched { 4096 } else { 8192 };
        let engine = Engine::start(fx.config).await.unwrap();
        assert_eq!(engine.profile()["model_id"], GLIMMER);
        assert_eq!(engine.profile()["batched_mode"], batched);
        assert_eq!(
            engine.profile()["batched_context"],
            if batched { 4096 } else { 0 }
        );

        let res = engine
            .decide(
                json!({
                    "model": GLIMMER,
                    "state": "x",
                    "questions": {
                        "q1": {"type": "choice", "instructions": "pick", "criteria": {"left": null, "right": null}},
                        "q2": {"type": "noul", "instructions": "confirm"},
                    }
                }),
                Options {
                    diagnostics: true,
                    probe: false,
                },
            )
            .await
            .unwrap();
        assert_eq!(obj_keys(&res["answers"]), vec!["q1", "q2"]);
        assert_eq!(res["usage"]["output_tokens"], 0);
        let expected_mode = if batched { "batched" } else { "sequential" };
        let expected_seq = if batched { 2 } else { 1 };
        for qid in ["q1", "q2"] {
            assert_eq!(res["diagnostics"][qid]["evaluation_mode"], expected_mode);
            assert_eq!(res["diagnostics"][qid]["batch_sequences"], expected_seq);
        }
        engine.close().await;
    }
}

// ===========================================================================
// PART 4: unridden/tests/test_worker_logging.py (5 cases)
// ===========================================================================

#[tokio::test]
async fn logging_01_02_worker_stderr_failure_lines_reach_canonical_log() {
    assert_eq!(CANONICAL_WORKER_LOG, "/tmp/llama-server.log");
    assert_eq!(
        NativeConfig::default().log,
        PathBuf::from("/tmp/llama-server.log")
    );

    // Snapshot worker writes both load chatter and REQUEST_FAILED lines to its log file.
    let fx = build_v1_fixture(
        json!({
            "mode": "parity",
            "stderr_hello": "llama_model_loader: chatter\nREQUEST_FAILED invalid_request save needs an absolute dir",
        }),
        TESTED_LLAMA_REVISION,
        2,
        true,
    );
    let log_path = fx.config.log.clone();
    let cfg = SnapshotConfig {
        native: fx.config,
        store: fx.dir.path().join("snap"),
        profile: "split18-30-v1".to_owned(),
        ..SnapshotConfig::default()
    };
    let snaps = Snapshots::start(cfg).await.unwrap();
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let content = fs::read_to_string(&log_path).unwrap_or_default();
        if content.contains("REQUEST_FAILED invalid_request save needs an absolute dir") {
            assert!(content.contains("llama_model_loader: chatter"));
            break;
        }
        assert!(
            Instant::now() < deadline,
            "snapshot stderr did not flush to log"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    snaps.close().await;
}

#[tokio::test]
async fn logging_03_500_sanitizes_http_wire_and_records_cause_in_worker_log() {
    let fx = build_v1_fixture(
        json!({"mode": "parity", "fail_create": "execution"}),
        TESTED_LLAMA_REVISION,
        2,
        true,
    );
    let log_path = fx.config.log.clone();
    let cfg = SnapshotConfig {
        native: fx.config,
        store: fx.dir.path().join("snap"),
        profile: "split18-30-v1".to_owned(),
        ..SnapshotConfig::default()
    };
    let snaps = Arc::new(Snapshots::start(cfg).await.unwrap());
    let srv = ServerGuard::spawn(snapshot_router(None, snaps.clone())).await;
    let mut client = TestHttpClient::tcp(srv.addr());

    let resp = client
        .post_json(
            "/v2/snapshots",
            &json!({
                "input": {"kind": "context", "state": "refund not arrived"},
                "checkpoints": [18, 30],
                "ttl_seconds": 600,
            }),
        )
        .await;
    assert_eq!(resp.status, 500);
    assert_eq!(resp.json()["error"]["code"], "internal_error");
    assert_eq!(resp.json()["error"]["message"], "request failed internally");
    assert!(
        !resp.text().contains("worker preflight rejected a request"),
        "wire 500 must not leak internal worker detail"
    );

    let log = fs::read_to_string(&log_path).unwrap_or_default();
    assert!(
        log.contains("REQUEST_FAILED execution_error worker preflight rejected a request"),
        "worker log must retain root cause, got: {log:?}"
    );
    snaps.close().await;
}

#[tokio::test]
async fn logging_04_refused_create_sends_no_cleanup_drop() {
    let trace_dir = tempdir().unwrap();
    let trace_file = trace_dir.path().join("ops.jsonl");
    let fx = build_v1_fixture(
        json!({
            "mode": "parity",
            "fail_create": "budget",
            "trace_file": trace_file.to_string_lossy(),
        }),
        TESTED_LLAMA_REVISION,
        2,
        true,
    );
    let cfg = SnapshotConfig {
        native: fx.config,
        store: fx.dir.path().join("snap"),
        profile: "split18-30-v1".to_owned(),
        ..SnapshotConfig::default()
    };
    let snaps = Arc::new(Snapshots::start(cfg).await.unwrap());
    let srv = ServerGuard::spawn(snapshot_router(None, snaps.clone())).await;
    let mut client = TestHttpClient::tcp(srv.addr());

    let resp = client
        .post_json(
            "/v2/snapshots",
            &json!({
                "input": {"kind": "context", "state": "refund not arrived"},
                "checkpoints": [18, 30],
                "ttl_seconds": 600,
            }),
        )
        .await;
    assert_eq!(resp.status, 422);
    assert_eq!(resp.json()["error"]["code"], "budget_error");
    snaps.close().await;

    let ops: Vec<String> = fs::read_to_string(&trace_file)
        .unwrap()
        .lines()
        .map(|l| {
            serde_json::from_str::<Value>(l).unwrap()["op"]
                .as_str()
                .unwrap()
                .to_owned()
        })
        .collect();
    assert_eq!(ops, vec!["create"]);
}

#[tokio::test]
async fn logging_05_server_log_level_controls_stderr_output() {
    assert_eq!(LogLevel::Debug.as_str(), "debug");
    assert_eq!(LogLevel::Info.as_str(), "info");
    assert_eq!(LogLevel::Warning.as_str(), "warning");
    assert_eq!(LogLevel::Error.as_str(), "error");

    for (level, expect_debug) in [("debug", true), ("info", false)] {
        let fx = build_v1_fixture(json!(GEMMA), TESTED_LLAMA_REVISION, 2, false);
        let sock = fx.dir.path().join("s");
        let err_path = fx.dir.path().join("server.err");
        let err_file = fs::File::create(&err_path).unwrap();
        let child = Command::new(env!("CARGO_BIN_EXE_sidepull-server"))
            .args([
                "--uds",
                &sock.to_string_lossy(),
                "--model-path",
                &fx.config.model.to_string_lossy(),
                "--manifest",
                &fx.config.manifest.to_string_lossy(),
                "--log-level",
                level,
            ])
            .env("CUDA_VISIBLE_DEVICES", "")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::from(err_file))
            .spawn()
            .unwrap();
        let mut guard = ChildGuard::new(child);
        wait_for_uds(&sock, &mut guard).await;
        let mut client = TestHttpClient::uds(sock);
        assert_eq!(client.get("/health").await.status, 200);
        guard.stop();

        let stderr = fs::read_to_string(&err_path).unwrap();
        assert_eq!(
            stderr.contains("debug: sidepull serving unix socket"),
            expect_debug,
            "level={level} stderr={stderr:?}"
        );
    }
}

// ===========================================================================
// PART 5: unridden/tests/test_sidepull.py (3 cases)
// ===========================================================================

#[tokio::test]
async fn sidepull_01_exports_and_evaluates_hello_json_example() {
    let example = repo_root().join("unridden/examples/hello.json");
    let req: Value = serde_json::from_slice(&fs::read(&example).unwrap()).unwrap();
    assert_eq!(req["model"], GEMMA);
    assert_eq!(GEMMA, "local-gemma-unridden-v1");

    let fx = build_v1_fixture(deterministic_model(GEMMA), TESTED_LLAMA_REVISION, 2, false);
    let (engine, _srv, mut client) = start_http_v1(fx.config).await;
    let resp = client.post_json("/v1/decisions", &req).await;
    assert_eq!(resp.status, 200, "{}", resp.text());
    let body = resp.json();
    assert_eq!(body["model"], GEMMA);
    assert_eq!(
        obj_keys(&body["answers"]),
        vec!["route", "urgency", "duplicate_charge"]
    );
    assert_eq!(body["usage"]["output_tokens"], 0);
    engine.close().await;
}

#[tokio::test]
async fn sidepull_02_renaming_preserves_artifact_and_wire_identifiers() {
    assert_eq!(GEMMA, "local-gemma-unridden-v1");
    assert_eq!(GLIMMER, "local-muse-glimmer-unridden-v1");
    assert_eq!(QWEN4, "local-qwen4-unridden-v1");
    assert_eq!(PROMPT_VERSION, "unridden-gemma-choice-v1");
    assert_eq!(PREPARED_VERSION, "unridden-rubric-first-v1");
    assert_eq!(CAPABILITY, "rubric-prefix-v1");

    // Verify snapshot protocol & context prompt version directly from live /v2/models.
    let fx = build_v1_fixture(json!({"mode": "parity"}), TESTED_LLAMA_REVISION, 2, true);
    let cfg = SnapshotConfig {
        native: fx.config,
        store: fx.dir.path().join("snap"),
        profile: "split18-30-v1".to_owned(),
        ..SnapshotConfig::default()
    };
    let snaps = Snapshots::start(cfg).await.unwrap();
    assert_eq!(snaps.profile()["protocol"], "unridden-snapshot-v1");
    assert_eq!(
        snaps.profile()["context_prompt_version"],
        "unridden-gemma-context-v1"
    );
    assert_eq!(
        snaps.models()["models"][0]["prompt_version"],
        "unridden-gemma-context-v1"
    );
    snaps.close().await;

    #[cfg(feature = "fetch")]
    {
        assert_eq!(
            sidepull::bundle::legacy_asset_name("0.6.1", "cpu", "worker").unwrap(),
            "unridden-worker-0.6.1-linux-x64-cpu.tar.gz"
        );
        assert_eq!(
            sidepull::fetch::release_tag(None),
            format!("v{}", env!("CARGO_PKG_VERSION"))
        );
    }
}

#[test]
fn sidepull_03_installs_both_sidepull_and_unridden_server_binaries() {
    for bin in [
        Path::new(env!("CARGO_BIN_EXE_sidepull-server")),
        Path::new(env!("CARGO_BIN_EXE_unridden-server")),
    ] {
        assert!(bin.is_file(), "missing binary {}", bin.display());
        let out = Command::new(bin).arg("--version").output().unwrap();
        assert!(out.status.success());
        let ver = String::from_utf8_lossy(&out.stdout);
        assert!(ver.contains(env!("CARGO_PKG_VERSION")), "ver={ver:?}");
    }
}

// ===========================================================================
// PART 6: HTTP `?probe=true` and `/v1/models` calibration exposure
// (unridden/tests/test_calibration.py HTTP & startup binding contract)
// ===========================================================================

fn write_calibration_table(path: &Path, model_sha: &str, runtime_sha: &str) {
    let table = json!({
        "model_sha256": model_sha,
        "runtime_sha256": runtime_sha,
        "prompt_version": PROMPT_VERSION,
        "buckets": {
            "choice:2": {
                "question_type": "choice",
                "option_count": 2,
                "sample_count": 40,
                "raw_temperature": 1.5,
                "temperature": 1.5,
                "clamped": false,
                "raw_nll": 0.4,
                "calibrated_nll": 0.3,
            }
        },
        "type_fallbacks": {"score": 2.0},
        "default_temperature": 1.0,
    });
    fs::write(path, table.to_string()).unwrap();
}

#[tokio::test]
async fn http_calibration_uncalibrated_models_and_probe_refusals() {
    let fx = build_v1_fixture(deterministic_model(GEMMA), TESTED_LLAMA_REVISION, 2, false);
    let (engine, _srv, mut client) = start_http_v1(fx.config).await;

    let models = client.get("/v1/models").await.json();
    let m0 = &models["models"][0];
    assert!(m0["capabilities"]["calibrated_confidence"].is_null());
    assert_eq!(m0["capabilities"]["escalation_gate"], false);
    assert_eq!(m0["capabilities"]["permutation_probe"], false);
    assert!(m0["calibration"].is_null());

    let plain = client
        .post_json("/v1/decisions?diagnostics=true", &sample_request())
        .await;
    assert_eq!(plain.status, 200);
    for qid in ["route", "severity", "true_check"] {
        assert!(
            plain.json()["diagnostics"][qid]
                .get("calibration")
                .is_none()
        );
        assert!(plain.json()["diagnostics"][qid].get("gate").is_none());
    }

    // ?diagnostics=true&probe=true without table -> 422 capability_unavailable on field "probe".
    let probe_unavail = client
        .post_json(
            "/v1/decisions?diagnostics=true&probe=true",
            &sample_request(),
        )
        .await;
    assert_eq!(probe_unavail.status, 422);
    assert_eq!(
        probe_unavail.json()["error"]["code"],
        "capability_unavailable"
    );
    assert_eq!(probe_unavail.json()["error"]["field"], "probe");

    // ?probe=true without diagnostics=true -> 422 invalid_request on field "probe".
    let probe_no_diag = client
        .post_json("/v1/decisions?probe=true", &sample_request())
        .await;
    assert_eq!(probe_no_diag.status, 422);
    assert_eq!(
        probe_no_diag.json()["error"],
        json!({
            "code": "invalid_request",
            "message": "probe=true requires diagnostics=true",
            "field": "probe",
            "retryable": false,
        })
    );

    engine.close().await;
}

#[tokio::test]
async fn http_calibration_additive_diagnostics_models_and_probe_flip() {
    let mut fx = build_v1_fixture(deterministic_model(GEMMA), TESTED_LLAMA_REVISION, 2, false);
    let table_path = fx.dir.path().join("table.json");
    write_calibration_table(&table_path, &fx.model_sha, &fx.runtime_sha);
    fx.config.calibration_table = Some(table_path);
    let (engine, _srv, mut client) = start_http_v1(fx.config).await;

    // /v1/models calibration metadata & capability flags.
    let models = client.get("/v1/models").await.json();
    let m0 = &models["models"][0];
    assert_eq!(m0["capabilities"]["confidence"], "max_probability_v1");
    assert_eq!(
        m0["capabilities"]["calibrated_confidence"],
        "temperature_scaled_max_probability_v1"
    );
    assert_eq!(m0["capabilities"]["escalation_gate"], true);
    assert_eq!(m0["capabilities"]["permutation_probe"], true);
    assert_eq!(m0["calibration"]["model_sha256"], fx.model_sha);
    assert_eq!(m0["calibration"]["runtime_sha256"], fx.runtime_sha);
    assert_eq!(m0["calibration"]["prompt_version"], PROMPT_VERSION);
    assert_eq!(m0["calibration"]["buckets"], 1);
    approx_eq(
        m0["calibration"]["gate"]["high_margin_threshold"]
            .as_f64()
            .unwrap(),
        0.6,
        1e-12,
    );

    let req = sample_request();
    let bare = client.post_json("/v1/decisions", &req).await;
    let diag = client
        .post_json("/v1/decisions?diagnostics=true", &req)
        .await;
    assert_eq!(bare.status, 200);
    assert_eq!(diag.status, 200);
    let bare_json = bare.json();
    let diag_json = diag.json();
    assert!(bare_json.get("diagnostics").is_none());
    assert_eq!(diag_json["answers"], bare_json["answers"]);
    assert_eq!(diag_json["usage"], bare_json["usage"]);
    approx_eq(
        diag_json["answers"]["route"]["confidence"]
            .as_f64()
            .unwrap(),
        0.731_058_578_6,
        1e-9,
    );

    // Bucket calibration on choice:2 (T=1.5), type_fallback on score:3 (T=2.0), default on noul:2 (T=1.0).
    let route = &diag_json["diagnostics"]["route"];
    assert_eq!(route["confidence_formula"], "max_probability_v1");
    let cal = &route["calibration"];
    assert_eq!(
        cal["confidence_formula"],
        "temperature_scaled_max_probability_v1"
    );
    assert_eq!(cal["table_status"], "fitted_requires_held_out_validation");
    assert_eq!(cal["bucket"], "choice:2");
    assert_eq!(cal["temperature"], 1.5);
    assert_eq!(cal["temperature_source"], "bucket");
    let expected = calibrated_probabilities(&[0.0, 1.0], 1.5).unwrap();
    approx_eq(
        cal["calibrated_probabilities"]["refund"].as_f64().unwrap(),
        expected[0],
        1e-12,
    );
    approx_eq(
        cal["calibrated_probabilities"]["duplicate"]
            .as_f64()
            .unwrap(),
        expected[1],
        1e-12,
    );
    approx_eq(
        cal["calibrated_confidence"].as_f64().unwrap(),
        expected[1],
        1e-12,
    );
    approx_eq(
        cal["calibrated_probability_margin"].as_f64().unwrap(),
        expected[1] - expected[0],
        1e-12,
    );
    approx_eq(
        cal["scaled_logit_margin"].as_f64().unwrap(),
        1.0 / 1.5,
        1e-12,
    );
    assert_eq!(
        route["gate"],
        json!({"action": "run_permutation_probe", "reason": "borderline_margin"})
    );

    let severity_cal = &diag_json["diagnostics"]["severity"]["calibration"];
    assert_eq!(severity_cal["bucket"], "score:3");
    assert_eq!(severity_cal["temperature"], 2.0);
    assert_eq!(severity_cal["temperature_source"], "type_fallback");
    assert_eq!(
        obj_keys(&severity_cal["calibrated_probabilities"]),
        vec!["0", "1", "2"]
    );

    let noul = &diag_json["diagnostics"]["true_check"];
    assert_eq!(noul["calibration"]["bucket"], "noul:2");
    assert_eq!(noul["calibration"]["temperature"], 1.0);
    assert_eq!(noul["calibration"]["temperature_source"], "default");
    assert_eq!(
        obj_keys(&noul["calibration"]["calibrated_probabilities"]),
        vec!["true", "false"]
    );
    assert_eq!(
        noul["gate"],
        json!({"action": "escalate", "reason": "low_calibrated_margin"})
    );

    // ?diagnostics=true&probe=true re-asks borderline choice with reversed options and catches flip.
    let probed = client
        .post_json("/v1/decisions?diagnostics=true&probe=true", &req)
        .await;
    assert_eq!(probed.status, 200, "{}", probed.text());
    let probed_json = probed.json();
    assert_eq!(probed_json["answers"], diag_json["answers"]);
    assert_eq!(probed_json["usage"]["output_tokens"], 0);
    assert_eq!(
        probed_json["usage"]["input_tokens"],
        diag_json["usage"]["input_tokens"].as_u64().unwrap() + 10
    );

    let route_gate = &probed_json["diagnostics"]["route"]["gate"];
    assert_eq!(route_gate["action"], "escalate");
    assert_eq!(route_gate["reason"], "permutation_flip");
    assert_eq!(route_gate["probe"]["flipped"], true);
    assert_eq!(route_gate["probe"]["permuted_top1"], "refund");
    approx_eq(
        route_gate["probe"]["realigned_probabilities"]["refund"]
            .as_f64()
            .unwrap(),
        0.731_058_578_6,
        1e-9,
    );
    approx_eq(
        route_gate["probe"]["realigned_probabilities"]["duplicate"]
            .as_f64()
            .unwrap(),
        0.268_941_421_4,
        1e-9,
    );
    assert_eq!(route_gate["probe"]["generated_tokens"], 0);
    assert_eq!(route_gate["probe"]["processed_tokens"], 10);
    assert_eq!(
        probed_json["diagnostics"]["severity"]["gate"],
        json!({"action": "escalate", "reason": "low_calibrated_margin"})
    );
    assert_eq!(
        probed_json["diagnostics"]["true_check"]["gate"],
        json!({"action": "escalate", "reason": "low_calibrated_margin"})
    );

    engine.close().await;
}

#[tokio::test]
async fn http_calibration_custom_gate_thresholds_and_gate_without_table_refusal() {
    let mut fx = build_v1_fixture(deterministic_model(GEMMA), TESTED_LLAMA_REVISION, 2, false);
    let table_path = fx.dir.path().join("table.json");
    let gate_path = fx.dir.path().join("gate.json");
    write_calibration_table(&table_path, &fx.model_sha, &fx.runtime_sha);
    fs::write(
        &gate_path,
        json!({"high_margin_threshold": 0.3, "low_margin_threshold": 0.1}).to_string(),
    )
    .unwrap();

    // gate_config without calibration_table must be refused.
    let mut missing_table = fx.config.clone();
    missing_table.gate_config = Some(gate_path.clone());
    assert!(Engine::start(missing_table).await.is_err());

    // With custom thresholds (high=0.3), margin 0.32 clears high threshold: accepted, zero probe tokens.
    fx.config.calibration_table = Some(table_path);
    fx.config.gate_config = Some(gate_path);
    let (engine, _srv, mut client) = start_http_v1(fx.config).await;

    let models = client.get("/v1/models").await.json();
    approx_eq(
        models["models"][0]["calibration"]["gate"]["high_margin_threshold"]
            .as_f64()
            .unwrap(),
        0.3,
        1e-12,
    );
    let resp = client
        .post_json(
            "/v1/decisions?diagnostics=true&probe=true",
            &sample_request(),
        )
        .await;
    assert_eq!(resp.status, 200);
    let body = resp.json();
    assert_eq!(
        body["diagnostics"]["route"]["gate"],
        json!({"action": "accept_primary", "reason": "high_calibrated_margin"})
    );
    assert_eq!(
        body["usage"],
        json!({"input_tokens": 33, "output_tokens": 0})
    );

    engine.close().await;
}

const GLIMMER_IDENTITY: &str = "sidepull-glimmer-choice-2026-12-21-v1";
const LEGACY_IDENTITY: &str = "unridden-gemma-choice-v1";
const PREPARED_IDENTITY: &str = "unridden-rubric-first-v1";

fn build_glimmer_fixture(prompt_version: Option<&str>) -> V1Fixture {
    let mut model = json!({"model_id": GLIMMER});
    if let Some(version) = prompt_version {
        model["prompt_version"] = json!(version);
    }
    let mut fx = build_v1_fixture(model, TESTED_LLAMA_REVISION, 2, false);
    fx.manifest_json["prepared_capability"] = json!(CAPABILITY);
    fs::write(&fx.config.manifest, fx.manifest_json.to_string()).unwrap();
    fx
}

#[tokio::test]
async fn http_calibration_glimmer_refuses_tables_from_another_prompt_identity() {
    let mismatch = |table: &str, backend: &str| {
        format!(
            "fitted on a different configuration: prompt_version (table {table:?}, backend {backend:?})"
        )
    };
    let lacks = || "lacks provenance: prompt_version".to_owned();
    let current = Some(GLIMMER_IDENTITY);
    for (worker, table_identity, reason) in [
        (
            current,
            json!({"prompt_version": LEGACY_IDENTITY}),
            mismatch(LEGACY_IDENTITY, GLIMMER_IDENTITY),
        ),
        (
            current,
            json!({"prompt_version": PREPARED_IDENTITY}),
            mismatch(PREPARED_IDENTITY, GLIMMER_IDENTITY),
        ),
        (current, json!({}), lacks()),
        (current, json!({"prompt_version": null}), lacks()),
        (
            None,
            json!({"prompt_version": GLIMMER_IDENTITY}),
            mismatch(GLIMMER_IDENTITY, LEGACY_IDENTITY),
        ),
    ] {
        let mut fx = build_glimmer_fixture(worker);
        let mut table = table_identity.clone();
        table["model_sha256"] = json!(fx.model_sha);
        table["runtime_sha256"] = json!(fx.runtime_sha);
        table["type_fallbacks"] = json!({"choice": 2.0});
        let path = fx.dir.path().join("table.json");
        fs::write(&path, table.to_string()).unwrap();
        fx.config.calibration_table = Some(path);

        let err = Engine::start(fx.config)
            .await
            .err()
            .unwrap_or_else(|| panic!("worker {worker:?} loaded table {table_identity}"));
        assert!(
            err.message.ends_with(&reason),
            "worker {worker:?} table {table_identity}: {}",
            err.message
        );
    }
}

#[tokio::test]
async fn http_calibration_glimmer_refit_loads_and_disables_prepared_questions() {
    let mut fx = build_glimmer_fixture(Some(GLIMMER_IDENTITY));
    let question = json!({
        "type": "choice",
        "instructions": "pick",
        "criteria": {"a": null, "b": null, "c": null},
    });

    let uncalibrated = Engine::start(fx.config.clone()).await.unwrap();
    assert_eq!(uncalibrated.prepared_capability(), Some(CAPABILITY));
    assert!(uncalibrated.prepare("owner", question.clone()).is_ok());
    uncalibrated.close().await;

    let suites = repo_root().join("unridden/examples/usecases");
    let options = UseCaseSuitesOptions {
        suites: vec![
            suites.join("claim-support-verification.json"),
            suites.join("tool-and-argument-selection.json"),
        ],
        out: fx.dir.path().join("run"),
        ..UseCaseSuitesOptions::default()
    };
    run_usecase_suites_with_config(&options, fx.config.clone())
        .await
        .unwrap();
    let observations = options.out.join("observations.jsonl");
    let table = fit_from_observations(&observations, 10).unwrap();
    assert_eq!(table.prompt_version.as_deref(), Some(GLIMMER_IDENTITY));
    let (report, _) =
        evaluate_paired_runs(&observations, &observations, DEFAULT_BUDGETS, 10).unwrap();
    assert_eq!(report.calibration_held_out_leave_one_suite_out.folds, 2);

    let path = fx.dir.path().join("table.json");
    fs::write(&path, serde_json::to_string(&table).unwrap()).unwrap();
    fx.config.calibration_table = Some(path);
    let (engine, _srv, mut client) = start_http_v1(fx.config).await;
    let models = client.get("/v1/models").await.json();
    assert_eq!(
        models["models"][0]["calibration"]["prompt_version"],
        GLIMMER_IDENTITY
    );

    assert_eq!(engine.profile()["prepared_capability"], CAPABILITY);
    assert_eq!(engine.prepared_capability(), None);
    let refused = engine.prepare("owner", question.clone()).err().unwrap();
    assert_eq!(refused.code, "capability_unavailable");

    let answer = client
        .post_json(
            "/v1/decisions?diagnostics=true",
            &json!({"state": "note", "questions": {"q": question}}),
        )
        .await;
    assert_eq!(answer.status, 200, "{}", answer.text());
    let diag = &answer.json()["diagnostics"]["q"];
    assert_eq!(diag["prompt_version"], GLIMMER_IDENTITY);
    assert_eq!(diag["calibration"]["temperature_source"], "bucket");
    assert_eq!(
        diag["calibration"]["temperature"],
        table.buckets.get("choice:3").unwrap().temperature
    );
    engine.close().await;
}

#[tokio::test]
async fn contract_serde_rejects_positional_array_worker_question_row() {
    let mut model = deterministic_model(GEMMA);
    model["fail_mode"] = json!("array-question-row");
    let fx = build_v1_fixture(model, TESTED_LLAMA_REVISION, 2, false);
    let engine = Engine::start(fx.config).await.unwrap();
    let err = engine
        .decide(sample_request(), Options::default())
        .await
        .unwrap_err();
    assert_eq!(err.status, 500);
    assert_eq!(err.code, "internal_error");
    engine.close().await;
}
