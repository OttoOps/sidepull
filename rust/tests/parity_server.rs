//! Pure-Rust end-to-end integration tests porting all 21 cases from
//! `rust/tests/test_parity.py` (plus `unridden-server` alias verification)
//! against compiled `sidepull-server` and `unridden-server` binaries over
//! temporary Unix domain sockets with zero Python on `PATH`.

#![forbid(unsafe_code)]
#![cfg(unix)]

mod support;

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use sidepull::{GEMMA, GLIMMER, PROMPT_VERSION, QWEN4};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{Duration, Instant},
};
use support::http::{ChildGuard, TestHttpClient, finish_sending_after_answer, wait_for_uds};
use tempfile::tempdir;

fn sidepull_server_bin() -> &'static Path {
    Path::new(env!("CARGO_BIN_EXE_sidepull-server"))
}

fn unridden_server_bin() -> &'static Path {
    Path::new(env!("CARGO_BIN_EXE_unridden-server"))
}

fn sha256_bytes(data: impl AsRef<[u8]>) -> String {
    format!("{:x}", Sha256::digest(data))
}

fn sha256_file(path: &Path) -> String {
    sha256_bytes(fs::read(path).expect("read file for sha256"))
}

fn choice_q() -> Value {
    json!({
        "type": "choice",
        "instructions": "Choose",
        "criteria": {"z": "first", "a": null, "b": {"é": [2, 1]}},
    })
}

fn score_q() -> Value {
    json!({"type": "score", "criteria": ["bad", "fine", "great"]})
}

fn noul_q() -> Value {
    json!({"type": "noul", "criteria": {"true": "yes", "false": "no"}})
}

fn base_body() -> Value {
    json!({
        "state": {"β": [1e-6, 1e20, null, false], "a": "café\n東京"},
        "questions": {
            "hidden-id": choice_q(),
            "score": score_q(),
            "binary": noul_q(),
        },
    })
}

fn with_override(mut base: Value, key: &str, val: Value) -> Value {
    base.as_object_mut().unwrap().insert(key.to_owned(), val);
    base
}

fn install_fixture(root: &Path, model_contents: &str, snapshot: bool) -> Value {
    let worker = root.join("worker");
    support::install_fixture_worker(&worker);
    fs::write(root.join("model"), model_contents).expect("write model fixture");
    let runtime = root.join("runtime");
    fs::create_dir_all(&runtime).expect("create runtime dir");
    let lib = runtime.join("lib");
    fs::write(&lib, b"fixture").expect("write runtime lib");
    let checksums = json!({"lib": sha256_file(&lib)});
    let mut manifest = json!({
        "schema_version": 2,
        "executable": "worker",
        "executable_sha256": support::fixture_worker_sha256(),
        "runtime_dir": "runtime",
        "runtime_sha256": checksums,
        "runtime_bundle_sha256": sha256_bytes(checksums.to_string()),
        "llama_revision": "fixture",
        "execution_mode": "full",
        "generated_tokens": 0,
        "callbacks_enabled": false,
    });
    if snapshot {
        manifest["protocol"] = json!("unridden-snapshot-v1");
        manifest["profiles"] = json!({"split18-30-v1": "split18-30", "full-v1": "full"});
    }
    fs::write(root.join("build.json"), manifest.to_string()).expect("write build.json");
    manifest
}

struct ServerOpts<'a> {
    binary: &'a Path,
    model: &'a str,
    profile: Option<&'a str>,
    calibrate: bool,
    batched: bool,
    host_bytes: u64,
    gateway: bool,
    combined: bool,
    store_dir: &'a str,
    sock_name: &'a str,
}

impl<'a> Default for ServerOpts<'a> {
    fn default() -> Self {
        Self {
            binary: sidepull_server_bin(),
            model: GEMMA,
            profile: None,
            calibrate: false,
            batched: false,
            host_bytes: 1u64 << 31,
            gateway: false,
            combined: false,
            store_dir: "rust-store",
            sock_name: "s",
        }
    }
}

async fn start_server(root: &Path, opts: ServerOpts<'_>) -> (ChildGuard, PathBuf) {
    let manifest = install_fixture(root, opts.model, opts.profile.is_some());
    let sock = root.join(opts.sock_name);
    let _ = fs::remove_file(&sock);
    let manifest_path = root.join("build.json");
    let model_path = root.join("model");
    let table_path = root.join("table.json");
    let gate_path = root.join("gate.json");

    let mut args: Vec<String> = vec![
        "--uds".into(),
        sock.to_string_lossy().into_owned(),
        "--model-path".into(),
        model_path.to_string_lossy().into_owned(),
        "--manifest".into(),
        manifest_path.to_string_lossy().into_owned(),
    ];
    if opts.batched {
        args.push("--batched".into());
    }
    if opts.calibrate {
        let table = json!({
            "model_sha256": sha256_file(&model_path),
            "runtime_sha256": manifest["runtime_bundle_sha256"],
            "prompt_version": PROMPT_VERSION,
            "type_fallbacks": {"choice": 1.25},
            "buckets": {
                "score:3": {
                    "question_type": "score",
                    "option_count": 3,
                    "sample_count": 10,
                    "raw_temperature": 1.5,
                    "temperature": 1.5,
                    "clamped": false,
                    "raw_nll": 1.2,
                    "calibrated_nll": 1.1,
                }
            },
        });
        fs::write(&table_path, table.to_string()).expect("write calibration table");
        fs::write(
            &gate_path,
            json!({"high_margin_threshold": 1.0, "low_margin_threshold": 0.0}).to_string(),
        )
        .expect("write gate config");
        args.extend([
            "--calibration-table".into(),
            table_path.to_string_lossy().into_owned(),
            "--gate-config".into(),
            gate_path.to_string_lossy().into_owned(),
        ]);
    }
    if let Some(profile) = opts.profile {
        if !opts.combined {
            args.push("--no-v1".into());
        }
        args.extend([
            "--snapshots".into(),
            "--snapshot-profile".into(),
            profile.to_owned(),
            "--snapshot-manifest".into(),
            manifest_path.to_string_lossy().into_owned(),
            "--snapshot-store-dir".into(),
            opts.store_dir.to_owned(),
            "--snapshot-host-bytes".into(),
            opts.host_bytes.to_string(),
        ]);
    }
    if opts.gateway {
        args.push("--gateway".into());
    }

    let child = Command::new(opts.binary)
        .args(&args)
        .current_dir(root)
        .env("CUDA_VISIBLE_DEVICES", "")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap_or_else(|err| panic!("spawn {}: {err}", opts.binary.display()));
    let mut guard = ChildGuard::new(child);
    wait_for_uds(&sock, &mut guard).await;
    (guard, sock)
}

fn question_keys(v: &Value) -> Vec<String> {
    v.as_object().expect("object").keys().cloned().collect()
}

// ---------------------------------------------------------------------------
// 1-4. test_v1 parametrized across (Gemma, Glimmer+cal, Qwen4, Gemma+batched)
// ---------------------------------------------------------------------------

async fn run_v1_matrix(model: &str, batched: bool, calibrate: bool) {
    let dir = tempdir().unwrap();
    let (_guard, sock) = start_server(
        dir.path(),
        ServerOpts {
            model,
            batched,
            calibrate,
            ..Default::default()
        },
    )
    .await;
    let mut client = TestHttpClient::uds(sock);

    let health = client.get("/health").await;
    assert_eq!(health.status, 200);
    assert_eq!(health.json(), json!({"status": "ok", "model": model}));

    let models = client.get("/v1/models").await;
    assert_eq!(models.status, 200);
    let m0 = &models.json()["models"][0];
    assert_eq!(m0["id"], model);
    assert_eq!(m0["runtime"]["batched"], batched);
    assert_eq!(
        m0["runtime"]["batched_context"],
        if batched { 8192 } else { 0 }
    );
    assert_eq!(m0["capabilities"]["escalation_gate"], calibrate);
    assert_eq!(m0["capabilities"]["permutation_probe"], calibrate);
    assert_eq!(m0["calibration"].is_object(), calibrate);

    let mut twenty_seven = Map::new();
    for i in 0..27 {
        twenty_seven.insert(i.to_string(), Value::Null);
    }

    let body = base_body();
    let cases: Vec<(&str, Value, u16, Option<&str>)> = vec![
        ("", body.clone(), 200, None),
        ("?diagnostics=true", body.clone(), 200, None),
        (
            "?diagnostics=true&probe=true",
            body.clone(),
            if calibrate { 200 } else { 422 },
            if calibrate {
                None
            } else {
                Some("capability_unavailable")
            },
        ),
        ("?probe=true", body.clone(), 422, Some("invalid_request")),
        (
            "",
            with_override(body.clone(), "model", json!("unknown")),
            404,
            Some("unknown_model"),
        ),
        (
            "",
            with_override(body.clone(), "extra", json!(false)),
            422,
            Some("invalid_request"),
        ),
        (
            "",
            with_override(body.clone(), "questions", json!({})),
            422,
            Some("invalid_request"),
        ),
        (
            "",
            with_override(body.clone(), "state", Value::Null),
            422,
            Some("invalid_request"),
        ),
        (
            "",
            with_override(body.clone(), "state", json!(1)),
            422,
            Some("invalid_request"),
        ),
        (
            "",
            with_override(
                body.clone(),
                "questions",
                json!({"q": with_override(score_q(), "criteria", json!([null, "ok"]))}),
            ),
            422,
            Some("invalid_request"),
        ),
        (
            "",
            with_override(
                body.clone(),
                "questions",
                json!({"q": with_override(choice_q(), "instructions", json!(false))}),
            ),
            422,
            Some("invalid_request"),
        ),
        (
            "",
            with_override(
                body.clone(),
                "questions",
                json!({"q": with_override(choice_q(), "instructions", json!({"text": "<|thought>"}))}),
            ),
            422,
            Some("unsupported_content"),
        ),
        (
            "",
            with_override(body.clone(), "state", json!("<|turn>")),
            422,
            Some("unsupported_content"),
        ),
        (
            "",
            with_override(body.clone(), "questions", json!({"n": {"type": "noul"}})),
            422,
            Some("invalid_request"),
        ),
        (
            "",
            with_override(
                body.clone(),
                "questions",
                json!({"q": {"type": "choice", "criteria": {"a": "x"}}}),
            ),
            422,
            Some("invalid_request"),
        ),
        (
            "",
            with_override(
                body.clone(),
                "questions",
                json!({"a": {"type": "choice", "criteria": Value::Object(twenty_seven)}}),
            ),
            422,
            Some("budget_error"),
        ),
        (
            "",
            with_override(body.clone(), "questions", json!({"budget": score_q()})),
            422,
            Some("budget_error"),
        ),
        (
            "?diagnostics=1",
            with_override(
                body.clone(),
                "questions",
                json!({"fallback": choice_q(), "q": score_q()}),
            ),
            200,
            None,
        ),
        (
            "?diagnostics=1",
            with_override(
                body.clone(),
                "questions",
                json!({"x": noul_q(), "y": choice_q()}),
            ),
            200,
            None,
        ),
        (
            "?diagnostics=1",
            with_override(body.clone(), "questions", json!({"x": choice_q()})),
            200,
            None,
        ),
        (
            "",
            with_override(body.clone(), "questions", json!({"corrupt": choice_q()})),
            500,
            Some("internal_error"),
        ),
    ];

    let mut plain_diag_answers: Option<Value> = None;
    let mut plain_diag_tokens: u64 = 0;

    for (i, (query, req_body, expected_status, expected_code)) in cases.iter().enumerate() {
        let route = if i % 2 == 0 {
            format!("/v1/systemone{query}")
        } else {
            format!("/v1/decisions{query}")
        };
        let resp = client.post_json(&route, req_body).await;
        assert_eq!(
            resp.status,
            *expected_status,
            "case {i} ({route}) body={}",
            resp.text()
        );
        let parsed = resp.json();
        if let Some(code) = expected_code {
            assert_eq!(parsed["error"]["code"], *code, "case {i} ({route})");
        }
        if *expected_status == 200 {
            assert_eq!(parsed["model"], model);
            assert_eq!(parsed["usage"]["output_tokens"], 0);
            assert_eq!(
                question_keys(&parsed["answers"]),
                question_keys(&req_body["questions"]),
                "case {i} key order"
            );
            if let Some(diag) = parsed.get("diagnostics") {
                let first_q = question_keys(&req_body["questions"])[0].clone();
                assert_eq!(diag[&first_q]["reused_tokens"], 0);
                if calibrate {
                    assert!(diag[&first_q]["calibration"].is_object());
                    assert!(diag[&first_q]["gate"].is_object());
                } else {
                    assert!(diag[&first_q].get("calibration").is_none());
                    assert!(diag[&first_q].get("gate").is_none());
                }
            }
            if i == 1 {
                plain_diag_answers = Some(parsed["answers"].clone());
                plain_diag_tokens = parsed["usage"]["input_tokens"].as_u64().unwrap();
            }
            if i == 2 && calibrate {
                assert_eq!(parsed["answers"], plain_diag_answers.clone().unwrap());
                assert!(parsed["usage"]["input_tokens"].as_u64().unwrap() > plain_diag_tokens);
                assert_eq!(
                    parsed["diagnostics"]["hidden-id"]["gate"]["probe"]["generated_tokens"],
                    0
                );
                assert_eq!(
                    parsed["diagnostics"]["score"]["gate"]["probe"]["generated_tokens"],
                    0
                );
            }
            if i == 17 {
                if batched {
                    assert_eq!(
                        parsed["evaluation"],
                        json!({"mode": "sequential", "fallback": "context"})
                    );
                    assert_eq!(
                        parsed["diagnostics"]["fallback"]["evaluation_mode"],
                        "sequential"
                    );
                } else {
                    assert!(parsed.get("evaluation").is_none());
                }
            }
            if i == 18 {
                if batched {
                    assert_eq!(parsed["evaluation"], json!({"mode": "batched"}));
                    assert_eq!(parsed["diagnostics"]["x"]["evaluation_mode"], "batched");
                    assert_eq!(parsed["diagnostics"]["x"]["batch_sequences"], 2);
                } else {
                    assert!(parsed.get("evaluation").is_none());
                }
            }
        }
    }

    // Corrupt reply at case 20 must have reaped the worker.
    assert_eq!(client.get("/health").await.status, 529);
}

#[tokio::test]
async fn parity_v1_gemma_sequential() {
    run_v1_matrix(GEMMA, false, false).await;
}

#[tokio::test]
async fn parity_v1_glimmer_calibrated() {
    run_v1_matrix(GLIMMER, false, true).await;
}

#[tokio::test]
async fn parity_v1_qwen4_sequential() {
    run_v1_matrix(QWEN4, false, false).await;
}

#[tokio::test]
async fn parity_v1_gemma_batched() {
    run_v1_matrix(GEMMA, true, false).await;
}

// ---------------------------------------------------------------------------
// 5-6. test_snapshots (split18-30-v1 depth=30 & full-v1 depth=42) + restart
// ---------------------------------------------------------------------------

async fn run_snapshot_lifecycle(profile: &str, depth: u64) {
    let dir = tempdir().unwrap();
    let body = base_body();
    let baseline_answers: Value;
    let persisted_root_sid: String;

    {
        let (_guard, sock) = start_server(
            dir.path(),
            ServerOpts {
                profile: Some(profile),
                ..Default::default()
            },
        )
        .await;
        let mut client = TestHttpClient::uds(sock);

        let models = client.get("/v2/models").await;
        assert_eq!(models.status, 200);
        let m0 = &models.json()["models"][0];
        assert_eq!(m0["profile"], profile);
        assert_eq!(m0["capabilities"]["readout_blocks"], json!([depth]));
        assert_eq!(m0["capabilities"]["generation"], false);

        let create_cfg = json!({
            "input": {"kind": "context", "state": body["state"]},
            "ttl_seconds": 600,
            "checkpoints": [if depth == 30 { 18 } else { depth }],
            "persistence": "disk",
        });

        let bad_cp = client
            .post_json(
                "/v2/snapshots",
                &with_override(create_cfg.clone(), "checkpoints", json!([12])),
            )
            .await;
        assert_eq!(bad_cp.status, 422);
        assert_eq!(bad_cp.json()["error"]["code"], "capability_unavailable");

        let created = client.post_json("/v2/snapshots", &create_cfg).await;
        assert_eq!(created.status, 200, "{}", created.text());
        let created_json = created.json();
        assert_eq!(created_json["usage"]["generated_tokens"], 0);
        let sid = created_json["snapshots"][0]["id"]
            .as_str()
            .unwrap()
            .to_owned();
        persisted_root_sid = sid.clone();
        let parent_url = format!("/v2/snapshots/{sid}");
        let snap_ref = json!({"id": sid, "relationship": "followup"});
        let req = json!({
            "snapshot": snap_ref,
            "questions": body["questions"],
            "readout": {"completed_blocks": depth},
        });

        // Early readout at block 18 must be refused.
        let early = client
            .post_json(
                "/v2/decisions",
                &with_override(req.clone(), "readout", json!({"completed_blocks": 18})),
            )
            .await;
        assert_eq!(early.status, 422);
        assert_eq!(early.json()["error"]["code"], "capability_unavailable");

        let meta_before = client.get(&parent_url).await.json();
        let first = client.post_json("/v2/decisions", &req).await;
        assert_eq!(first.status, 200, "{}", first.text());
        let first_json = first.json();
        assert_eq!(first_json["usage"]["output_tokens"], 0);
        assert_eq!(
            first_json["snapshot_usage"]["promotion"],
            if depth == 30 { "performed" } else { "none" }
        );

        let mid = client
            .post_json(
                "/v2/decisions",
                &with_override(req.clone(), "questions", json!({"another": score_q()})),
            )
            .await;
        assert_eq!(mid.status, 200, "{}", mid.text());

        let again = client.post_json("/v2/decisions", &req).await;
        assert_eq!(again.status, 200, "{}", again.text());
        let again_json = again.json();
        assert_eq!(first_json["answers"], again_json["answers"]);
        assert_eq!(meta_before, client.get(&parent_url).await.json());
        assert_eq!(
            again_json["snapshot_usage"]["promotion"],
            if depth == 30 { "reused" } else { "none" }
        );
        baseline_answers = first_json["answers"].clone();

        // Save result snapshot child, then test followup + replace_question.
        let saved = client
            .post_json(
                "/v2/decisions",
                &json!({
                    "snapshot": snap_ref,
                    "questions": {"x": choice_q()},
                    "readout": {"completed_blocks": depth},
                    "save_result_snapshot": true,
                }),
            )
            .await;
        assert_eq!(saved.status, 200, "{}", saved.text());
        let child = saved.json()["snapshot_usage"]["child"]["x"]
            .as_str()
            .unwrap()
            .to_owned();

        for relationship in ["followup", "replace_question"] {
            let r = client
                .post_json(
                    "/v2/decisions",
                    &with_override(
                        req.clone(),
                        "snapshot",
                        json!({"id": child, "relationship": relationship}),
                    ),
                )
                .await;
            assert_eq!(r.status, 200, "relationship={relationship}: {}", r.text());
        }

        // replace_question on a context parent has no context_parent -> 409.
        let bad_replace = client
            .post_json(
                "/v2/decisions",
                &with_override(
                    req.clone(),
                    "snapshot",
                    json!({"id": sid, "relationship": "replace_question"}),
                ),
            )
            .await;
        assert_eq!(bad_replace.status, 409);
        assert_eq!(bad_replace.json()["error"]["code"], "followup_unsupported");

        // Missing snapshot -> 404.
        let missing = client
            .post_json(
                "/v2/decisions",
                &with_override(
                    req.clone(),
                    "snapshot",
                    json!({"id": "missing", "relationship": "followup"}),
                ),
            )
            .await;
        assert_eq!(missing.status, 404);
        assert_eq!(missing.json()["error"]["code"], "snapshot_not_found");

        // state-evaluations with exports and save_result_snapshot.
        let se = client
            .post_json(
                "/v2/state-evaluations",
                &json!({
                    "snapshot": snap_ref,
                    "prompt": "read",
                    "readout": {
                        "completed_blocks": depth,
                        "export": ["last_residual", "top_logits"],
                        "top_logits": 2,
                    },
                    "save_result_snapshot": true,
                }),
            )
            .await;
        assert_eq!(se.status, 200, "{}", se.text());
        let se_json = se.json();
        assert_eq!(se_json["usage"]["output_tokens"], 0);
        assert_eq!(se_json["top_logits"].as_array().unwrap().len(), 2);
        assert!(se_json["child"].is_string());

        // rider continuation.
        let ride = client
            .post_json(
                "/v2/rider",
                &json!({
                    "snapshot": snap_ref,
                    "prompt": "read",
                    "max_tokens": 2,
                    "top_logits": 1,
                }),
            )
            .await;
        assert_eq!(ride.status, 200, "{}", ride.text());
        let ride_json = ride.json();
        assert_eq!(ride_json["usage"]["output_tokens"], 2);
        assert_eq!(ride_json["token_ids"], json!([100, 101]));

        // vectors endpoint.
        let which = if depth == 30 { "h18" } else { "final" };
        let vecs = client
            .get(&format!("{parent_url}/vectors?which={which}&row_end=2"))
            .await;
        assert_eq!(vecs.status, 200, "{}", vecs.text());
        assert_eq!(
            vecs.json()["representation"],
            if depth == 30 {
                "raw_residual_after_block_18"
            } else {
                "raw_residual_after_final_block"
            }
        );

        // Parent still referenced -> 409; child delete -> 200 -> 404.
        assert_eq!(client.delete(&parent_url).await.status, 409);
        assert_eq!(
            client
                .delete(&format!("/v2/snapshots/{child}"))
                .await
                .status,
            200
        );
        assert_eq!(
            client.get(&format!("/v2/snapshots/{child}")).await.status,
            404
        );
    }

    // Restart a fresh server against the exact same durable disk store.
    let (_guard, sock) = start_server(
        dir.path(),
        ServerOpts {
            profile: Some(profile),
            ..Default::default()
        },
    )
    .await;
    let mut client = TestHttpClient::uds(sock);

    let mut root_ids = Vec::new();
    for entry in fs::read_dir(dir.path().join("rust-store")).unwrap() {
        let entry = entry.unwrap();
        let manifest_file = entry.path().join("manifest.json");
        if manifest_file.is_file() {
            let m: Value = serde_json::from_slice(&fs::read(&manifest_file).unwrap()).unwrap();
            if m["parent"].is_null() {
                root_ids.push(m["snapshot_id"].as_str().unwrap().to_owned());
            }
        }
    }
    assert_eq!(root_ids, vec![persisted_root_sid.clone()]);

    let reopened = client
        .post_json(
            "/v2/decisions",
            &json!({
                "snapshot": {"id": persisted_root_sid, "relationship": "followup"},
                "questions": body["questions"],
                "readout": {"completed_blocks": depth},
            }),
        )
        .await;
    assert_eq!(reopened.status, 200, "{}", reopened.text());
    let reopened_json = reopened.json();
    assert_eq!(
        reopened_json["snapshot_usage"]["promotion"],
        if depth == 30 { "reused" } else { "none" }
    );
    assert_eq!(reopened_json["answers"], baseline_answers);
}

#[tokio::test]
async fn parity_snapshots_split18_30_and_restart() {
    run_snapshot_lifecycle("split18-30-v1", 30).await;
}

#[tokio::test]
async fn parity_snapshots_full_v1_and_restart() {
    run_snapshot_lifecycle("full-v1", 42).await;
}

// ---------------------------------------------------------------------------
// 7. test_store_full
// ---------------------------------------------------------------------------

#[tokio::test]
async fn parity_store_full() {
    let dir = tempdir().unwrap();
    let (_guard, sock) = start_server(
        dir.path(),
        ServerOpts {
            profile: Some("split18-30-v1"),
            host_bytes: 1,
            ..Default::default()
        },
    )
    .await;
    let mut client = TestHttpClient::uds(sock);

    let resp = client
        .post_json(
            "/v2/snapshots",
            &json!({
                "input": {"kind": "context", "state": "state"},
                "checkpoints": [18, 30],
                "ttl_seconds": 5,
            }),
        )
        .await;
    assert_eq!(resp.status, 507, "{}", resp.text());
    let body = resp.json();
    assert_eq!(body["error"]["code"], "snapshot_store_full");
    assert_eq!(body["error"]["retryable"], true);
}

// ---------------------------------------------------------------------------
// 8. test_gateway
// ---------------------------------------------------------------------------

#[tokio::test]
async fn parity_gateway_full_lifecycle() {
    let dir = tempdir().unwrap();
    let (_guard, sock) = start_server(
        dir.path(),
        ServerOpts {
            profile: Some("full-v1"),
            gateway: true,
            ..Default::default()
        },
    )
    .await;
    let mut client = TestHttpClient::uds(sock).with_cookies();

    let models = client.get("/v1/models").await;
    assert_eq!(models.status, 200);
    assert_eq!(models.json()["harness"]["version"], "decision-gateway-v1");
    assert_eq!(
        models.json()["models"][0]["limits"]["checkpoints"],
        json!([42])
    );

    let health = client.get("/health").await;
    assert_eq!(health.status, 200);
    assert_eq!(health.json(), json!({"status": "ok", "backend": "ok"}));

    // Gateway must never proxy raw /v2/* or /v1/systemone.
    for route in [
        "/v2/snapshots",
        "/v2/rider",
        "/v2/state-evaluations",
        "/v1/systemone",
    ] {
        assert_eq!(
            client.post_json(route, &json!({})).await.status,
            404,
            "{route}"
        );
    }

    let body = base_body();
    let created = client
        .post_json("/v1/contexts", &json!({"state": body["state"]}))
        .await;
    assert_eq!(created.status, 201, "{}", created.text());
    let cid = created.json()["context_id"].as_str().unwrap().to_owned();

    let meta = client.get(&format!("/v1/contexts/{cid}")).await;
    assert_eq!(meta.status, 200);
    assert_eq!(meta.json()["completed_blocks"], 42);

    let mut qs = Map::new();
    for i in 0..33 {
        qs.insert(i.to_string(), choice_q());
    }
    let expected_keys: Vec<String> = qs.keys().cloned().collect();
    let manual = client
        .post_json(
            "/v1/decisions",
            &json!({"questions": Value::Object(qs), "context_id": cid}),
        )
        .await;
    assert_eq!(manual.status, 200, "{}", manual.text());
    let result = manual.json();
    assert_eq!(result["execution"]["decision_batches"], 2);
    assert_eq!(result["usage"]["output_tokens"], 0);
    assert_eq!(question_keys(&result["answers"]), expected_keys);

    let deleted = client.delete(&format!("/v1/contexts/{cid}")).await;
    assert_eq!(deleted.status, 200);
    assert_eq!(deleted.json(), json!({"deleted": cid}));
    assert_eq!(client.get(&format!("/v1/contexts/{cid}")).await.status, 404);

    // Automatic cookie-scoped session lifecycle: miss -> hit -> miss -> miss.
    let sequence = [
        body.clone(),
        with_override(body.clone(), "questions", json!({"x": score_q()})),
        with_override(body.clone(), "state", json!("changed")),
        body.clone(),
    ];
    let mut cache_events = Vec::new();
    let mut reasons = Vec::new();
    for req in &sequence {
        let reply = client.post_json("/v1/decisions", req).await;
        assert_eq!(reply.status, 200, "{}", reply.text());
        assert_eq!(reply.header("cache-control"), Some("no-store"));
        let set_cookie = reply
            .header("set-cookie")
            .expect("automatic session must set cookie")
            .to_ascii_lowercase();
        assert!(set_cookie.contains("httponly"), "set-cookie={set_cookie}");
        let data = reply.json();
        assert_eq!(data["usage"]["output_tokens"], 0);
        let usage = &data["context_usage"];
        assert!(usage.get("context_id").is_none());
        cache_events.push(usage["cache"].as_str().unwrap().to_owned());
        reasons.push(usage["capture_reason"].as_str().unwrap().to_owned());
    }
    assert_eq!(cache_events, vec!["miss", "hit", "miss", "miss"]);
    assert_eq!(
        reasons,
        vec![
            "new_session",
            "same_stable_context",
            "state_or_profile_changed",
            "state_or_profile_changed",
        ]
    );
}

// ---------------------------------------------------------------------------
// 9-10. test_steering_and_bounds (split18-30-v1 & full-v1)
// ---------------------------------------------------------------------------

async fn run_steering_and_bounds(profile: &str, depth: u64, width: usize, perturb_steering: bool) {
    let dir = tempdir().unwrap();
    let model_cfg = if perturb_steering {
        Some(
            json!({
                "mode": "parity",
                "profile": profile,
                "perturb_steering": true,
            })
            .to_string(),
        )
    } else {
        None
    };
    let (_guard, sock) = start_server(
        dir.path(),
        ServerOpts {
            model: model_cfg.as_deref().unwrap_or(GEMMA),
            profile: Some(profile),
            ..Default::default()
        },
    )
    .await;
    let mut client = TestHttpClient::uds(sock);

    let mut raw = Vec::with_capacity(width * 4);
    for _ in 0..width {
        raw.extend_from_slice(&1.0_f32.to_le_bytes());
    }
    let vector = json!({
        "dtype": "f32",
        "shape": [width],
        "base64": BASE64_STANDARD.encode(&raw),
    });
    let steering = json!({"alpha": -0.5, "scope": "last", "vector": vector});
    let mut bad_raw = Vec::with_capacity((width - 1) * 4);
    for _ in 0..(width - 1) {
        bad_raw.extend_from_slice(&1.0_f32.to_le_bytes());
    }
    let bad_steering = json!({
        "alpha": -0.5,
        "scope": "last",
        "vector": {
            "dtype": "f32",
            "shape": [width - 1],
            "base64": BASE64_STANDARD.encode(&bad_raw),
        },
    });

    let created = client
        .post_json(
            "/v2/snapshots",
            &json!({
                "input": {"kind": "context", "state": "x"},
                "checkpoints": if depth == 30 { json!([18, 30]) } else { json!([42]) },
                "ttl_seconds": 300,
            }),
        )
        .await;
    assert_eq!(created.status, 200, "{}", created.text());
    let sid = created.json()["snapshots"][0]["id"]
        .as_str()
        .unwrap()
        .to_owned();
    let req = json!({
        "snapshot": {"id": sid, "relationship": "followup"},
        "questions": {"n": noul_q()},
        "readout": {"completed_blocks": depth},
    });

    let r0 = client.post_json("/v2/decisions", &req).await;
    let r1 = client
        .post_json(
            "/v2/decisions",
            &with_override(req.clone(), "steering", steering),
        )
        .await;
    let r2 = client.post_json("/v2/decisions", &req).await;
    let r3 = client
        .post_json(
            "/v2/decisions",
            &with_override(req.clone(), "steering", bad_steering),
        )
        .await;

    let statuses = [r0.status, r1.status, r2.status, r3.status];
    assert_eq!(
        statuses,
        [200, if depth == 30 { 200 } else { 422 }, 200, 422]
    );
    let a0 = r0.json()["answers"].clone();
    let a2 = r2.json()["answers"].clone();
    assert_eq!(a0, a2, "parent snapshot must stay unmutated after steering");
    if depth == 30 {
        if perturb_steering {
            assert_ne!(
                r1.json()["answers"],
                a0,
                "opt-in perturbed steering branch should reflect applied alpha"
            );
        } else {
            assert_eq!(
                r1.json()["answers"],
                a0,
                "default parity fixture records steering without altering logits"
            );
        }
        assert_eq!(r3.json()["error"]["code"], "budget_error");
    } else {
        assert_eq!(r1.json()["error"]["code"], "capability_unavailable");
        assert_eq!(r3.json()["error"]["code"], "capability_unavailable");
    }
}

#[tokio::test]
async fn parity_steering_and_bounds_split18_30() {
    run_steering_and_bounds("split18-30-v1", 30, 2816, false).await;
}

#[tokio::test]
async fn parity_steering_and_bounds_split18_30_perturbed() {
    run_steering_and_bounds("split18-30-v1", 30, 2816, true).await;
}

#[tokio::test]
async fn parity_steering_and_bounds_full_v1() {
    run_steering_and_bounds("full-v1", 42, 2560, false).await;
}

// ---------------------------------------------------------------------------
// 11. test_transport
// ---------------------------------------------------------------------------

#[tokio::test]
async fn parity_transport_errors() {
    let dir = tempdir().unwrap();
    let (_guard, sock) = start_server(dir.path(), ServerOpts::default()).await;
    let mut client = TestHttpClient::uds(sock);

    let oversized = vec![b' '; 1_048_577];
    let cases: Vec<(Vec<u8>, &str, u16, &str)> = vec![
        (b"bad".to_vec(), "text/plain", 415, "unsupported_media_type"),
        (b"{".to_vec(), "application/json", 400, "malformed_json"),
        (b"{}".to_vec(), "application/json", 422, "invalid_request"),
        (
            b"{\"state\": [NaN]}".to_vec(),
            "application/json",
            422,
            "invalid_request",
        ),
        (
            b"{\"state\": [-Infinity]}".to_vec(),
            "application/json",
            422,
            "invalid_request",
        ),
        (
            b"{\"state\": [Infinity]}".to_vec(),
            "application/json",
            422,
            "invalid_request",
        ),
        (
            b"{\"state\": [1e999]}".to_vec(),
            "application/json",
            422,
            "invalid_request",
        ),
        (
            b"{\"state\": \"NaN\", \"questions\":".to_vec(),
            "application/json",
            400,
            "malformed_json",
        ),
        (oversized, "application/json", 413, "request_too_large"),
    ];

    for (i, (payload, media, status, code)) in cases.into_iter().enumerate() {
        let resp = client.post_raw("/v1/decisions", payload, media).await;
        assert_eq!(resp.status, status, "case {i}: {}", resp.text());
        assert_eq!(resp.json()["error"]["code"], code, "case {i}");
    }
}

#[tokio::test]
async fn refused_client_can_finish_sending() {
    let dir = tempdir().unwrap();
    let (_guard, sock) = start_server(dir.path(), ServerOpts::default()).await;

    let chunk = |bytes: usize| format!("{bytes:x}\r\n{}\r\n", " ".repeat(bytes));
    let rest = " ".repeat(4 << 20);
    for (media, framing, start, rest, status, code) in [
        (
            "application/json",
            format!("Content-Length: {}", rest.len() + 1),
            " ".to_owned(),
            rest.clone(),
            413,
            "request_too_large",
        ),
        (
            "text/plain",
            format!("Content-Length: {}", rest.len() + 1),
            " ".to_owned(),
            rest.clone(),
            415,
            "unsupported_media_type",
        ),
        (
            "application/json",
            "Transfer-Encoding: chunked".to_owned(),
            chunk((1 << 20) + 1),
            format!("{}0\r\n\r\n", chunk(4 << 20)),
            413,
            "request_too_large",
        ),
    ] {
        let answer = finish_sending_after_answer(
            tokio::net::UnixStream::connect(&sock).await.unwrap(),
            format!(
                "POST /v1/decisions HTTP/1.1\r\nHost: local\r\nConnection: close\r\n\
                 Content-Type: {media}\r\n{framing}\r\n\r\n{start}"
            )
            .as_bytes(),
            rest.as_bytes(),
        )
        .await;
        assert!(
            answer.starts_with(&format!("HTTP/1.1 {status}")),
            "{framing}: {answer}"
        );
        assert!(answer.contains(code), "{framing}: {answer}");
    }
}

// ---------------------------------------------------------------------------
// 12. test_uncertain_parent_and_recovery
// ---------------------------------------------------------------------------

#[tokio::test]
async fn parity_uncertain_parent_and_recovery() {
    let dir = tempdir().unwrap();
    let (_guard, sock) = start_server(
        dir.path(),
        ServerOpts {
            profile: Some("full-v1"),
            ..Default::default()
        },
    )
    .await;
    let mut client = TestHttpClient::uds(sock);

    let made = client
        .post_json(
            "/v2/snapshots",
            &json!({
                "input": {"kind": "context", "state": "immutable"},
                "checkpoints": [42],
                "ttl_seconds": 600,
                "persistence": "disk",
            }),
        )
        .await;
    assert_eq!(made.status, 200);
    let sid = made.json()["snapshots"][0]["id"]
        .as_str()
        .unwrap()
        .to_owned();
    let req = json!({
        "snapshot": {"id": sid, "relationship": "followup"},
        "readout": {"completed_blocks": 42},
        "questions": {"topic": choice_q()},
    });

    let initial = client.post_json("/v2/decisions", &req).await;
    assert_eq!(initial.status, 200);

    let bad = client
        .post_json(
            "/v2/decisions",
            &with_override(
                req.clone(),
                "questions",
                json!({"wrong-parent": choice_q()}),
            ),
        )
        .await;
    assert_eq!(bad.status, 500);
    assert_eq!(bad.json()["error"]["code"], "internal_error");

    let recovered = client.post_json("/v2/decisions", &req).await;
    assert_eq!(recovered.status, 200, "{}", recovered.text());
    assert_eq!(initial.json()["answers"], recovered.json()["answers"]);
}

// ---------------------------------------------------------------------------
// 13. test_shared_store_migration (cross-binary & directory swap)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn parity_shared_store_migration() {
    let dir = tempdir().unwrap();
    let (sid_a, ans_a) = {
        let (_guard, sock) = start_server(
            dir.path(),
            ServerOpts {
                binary: sidepull_server_bin(),
                profile: Some("full-v1"),
                store_dir: "store-a",
                sock_name: "sa",
                ..Default::default()
            },
        )
        .await;
        let mut client = TestHttpClient::uds(sock);
        let made = client
            .post_json(
                "/v2/snapshots",
                &json!({
                    "input": {"kind": "context", "state": "immutable-a"},
                    "checkpoints": [42],
                    "ttl_seconds": 600,
                    "persistence": "disk",
                }),
            )
            .await;
        assert_eq!(made.status, 200);
        let sid = made.json()["snapshots"][0]["id"]
            .as_str()
            .unwrap()
            .to_owned();
        let ans = client
            .post_json(
                "/v2/decisions",
                &json!({
                    "snapshot": {"id": sid, "relationship": "followup"},
                    "questions": {"q": choice_q()},
                    "readout": {"completed_blocks": 42},
                }),
            )
            .await
            .json()["answers"]
            .clone();
        (sid, ans)
    };

    let (sid_b, ans_b) = {
        let (_guard, sock) = start_server(
            dir.path(),
            ServerOpts {
                binary: unridden_server_bin(),
                profile: Some("full-v1"),
                store_dir: "store-b",
                sock_name: "sb",
                ..Default::default()
            },
        )
        .await;
        let mut client = TestHttpClient::uds(sock);
        let made = client
            .post_json(
                "/v2/snapshots",
                &json!({
                    "input": {"kind": "context", "state": "immutable-b"},
                    "checkpoints": [42],
                    "ttl_seconds": 600,
                    "persistence": "disk",
                }),
            )
            .await;
        assert_eq!(made.status, 200);
        let sid = made.json()["snapshots"][0]["id"]
            .as_str()
            .unwrap()
            .to_owned();
        let ans = client
            .post_json(
                "/v2/decisions",
                &json!({
                    "snapshot": {"id": sid, "relationship": "followup"},
                    "questions": {"q": choice_q()},
                    "readout": {"completed_blocks": 42},
                }),
            )
            .await
            .json()["answers"]
            .clone();
        (sid, ans)
    };

    // Swap store directories on disk so each binary reloads the other's durable store.
    fs::rename(dir.path().join("store-a"), dir.path().join("store-tmp")).unwrap();
    fs::rename(dir.path().join("store-b"), dir.path().join("store-a")).unwrap();
    fs::rename(dir.path().join("store-tmp"), dir.path().join("store-b")).unwrap();

    for (binary, store_dir, sock_name, sid, expected) in [
        (sidepull_server_bin(), "store-a", "sa2", &sid_b, &ans_b),
        (unridden_server_bin(), "store-b", "sb2", &sid_a, &ans_a),
    ] {
        let (_guard, sock) = start_server(
            dir.path(),
            ServerOpts {
                binary,
                profile: Some("full-v1"),
                store_dir,
                sock_name,
                ..Default::default()
            },
        )
        .await;
        let mut client = TestHttpClient::uds(sock);
        let got = client
            .post_json(
                "/v2/decisions",
                &json!({
                    "snapshot": {"id": sid, "relationship": "followup"},
                    "questions": {"q": choice_q()},
                    "readout": {"completed_blocks": 42},
                }),
            )
            .await;
        assert_eq!(got.status, 200, "{}", got.text());
        assert_eq!(&got.json()["answers"], expected);
    }
}

// ---------------------------------------------------------------------------
// 14. test_expiry
// ---------------------------------------------------------------------------

#[tokio::test]
async fn parity_expiry() {
    let dir = tempdir().unwrap();
    let (_guard, sock) = start_server(
        dir.path(),
        ServerOpts {
            profile: Some("full-v1"),
            ..Default::default()
        },
    )
    .await;
    let mut client = TestHttpClient::uds(sock);

    let created = client
        .post_json(
            "/v2/snapshots",
            &json!({
                "input": {"kind": "context", "state": "brief"},
                "checkpoints": [42],
                "ttl_seconds": 1,
                "persistence": "disk",
            }),
        )
        .await;
    assert_eq!(created.status, 200);
    let sid = created.json()["snapshots"][0]["id"]
        .as_str()
        .unwrap()
        .to_owned();

    tokio::time::sleep(Duration::from_millis(1150)).await;

    let got = client.get(&format!("/v2/snapshots/{sid}")).await;
    assert_eq!(got.status, 404, "{}", got.text());
    assert_eq!(got.json()["error"]["code"], "snapshot_not_found");

    let remaining: Vec<_> = fs::read_dir(dir.path().join("rust-store"))
        .unwrap()
        .filter_map(Result::ok)
        .filter(|e| e.file_name().to_string_lossy().starts_with("snap_"))
        .collect();
    assert!(
        remaining.is_empty(),
        "expired disk snapshot directory should be removed"
    );
}

// ---------------------------------------------------------------------------
// 15. test_disk_integrity
// ---------------------------------------------------------------------------

#[tokio::test]
async fn parity_disk_integrity() {
    let dir = tempdir().unwrap();
    let sid = {
        let (_guard, sock) = start_server(
            dir.path(),
            ServerOpts {
                profile: Some("full-v1"),
                ..Default::default()
            },
        )
        .await;
        let mut client = TestHttpClient::uds(sock);
        let made = client
            .post_json(
                "/v2/snapshots",
                &json!({
                    "input": {"kind": "context", "state": "immutable"},
                    "checkpoints": [42],
                    "ttl_seconds": 600,
                    "persistence": "disk",
                }),
            )
            .await;
        assert_eq!(made.status, 200);
        made.json()["snapshots"][0]["id"]
            .as_str()
            .unwrap()
            .to_owned()
    };

    // Corrupt state.json in place preserving its byte length.
    let state_file = dir.path().join("rust-store").join(&sid).join("state.json");
    let size = fs::metadata(&state_file).unwrap().len() as usize;
    fs::write(&state_file, vec![b'x'; size]).unwrap();

    let (_guard, sock) = start_server(
        dir.path(),
        ServerOpts {
            profile: Some("full-v1"),
            ..Default::default()
        },
    )
    .await;
    let mut client = TestHttpClient::uds(sock);
    let resp = client
        .post_json(
            "/v2/decisions",
            &json!({
                "snapshot": {"id": sid, "relationship": "followup"},
                "questions": {"q": choice_q()},
                "readout": {"completed_blocks": 42},
            }),
        )
        .await;
    assert_eq!(resp.status, 500, "{}", resp.text());
    assert_eq!(resp.json()["error"]["code"], "internal_error");
}

// ---------------------------------------------------------------------------
// 16. test_snapshot_crash
// ---------------------------------------------------------------------------

#[tokio::test]
async fn parity_snapshot_crash_recovery() {
    let dir = tempdir().unwrap();
    let (_guard, sock) = start_server(
        dir.path(),
        ServerOpts {
            profile: Some("full-v1"),
            ..Default::default()
        },
    )
    .await;
    let mut client = TestHttpClient::uds(sock);

    let mut ids = Vec::new();
    for policy in ["memory", "disk"] {
        let made = client
            .post_json(
                "/v2/snapshots",
                &json!({
                    "input": {"kind": "context", "state": "durable"},
                    "checkpoints": [42],
                    "ttl_seconds": 600,
                    "persistence": policy,
                }),
            )
            .await;
        assert_eq!(made.status, 200);
        ids.push(
            made.json()["snapshots"][0]["id"]
                .as_str()
                .unwrap()
                .to_owned(),
        );
    }

    let req = json!({
        "snapshot": {"id": ids[1], "relationship": "followup"},
        "readout": {"completed_blocks": 42},
        "questions": {"q": choice_q()},
    });
    let baseline = client.post_json("/v2/decisions", &req).await;
    assert_eq!(baseline.status, 200);

    let crash = client
        .post_json(
            "/v2/decisions",
            &with_override(req.clone(), "questions", json!({"crash": choice_q()})),
        )
        .await;
    assert_eq!(crash.status, 529, "{}", crash.text());
    assert_eq!(crash.json()["error"]["code"], "unavailable");

    let health = client.get("/health").await;
    assert_eq!(health.status, 529);
    assert_eq!(health.json()["error"]["code"], "unavailable");

    let deadline = Instant::now() + Duration::from_secs(8);
    loop {
        if client.get("/health").await.status == 200 {
            break;
        }
        assert!(Instant::now() < deadline, "timed out waiting for recovery");
        tokio::time::sleep(Duration::from_millis(30)).await;
    }

    assert_eq!(
        client
            .get(&format!("/v2/snapshots/{}", ids[0]))
            .await
            .status,
        404
    );
    let recovered = client.post_json("/v2/decisions", &req).await;
    assert_eq!(recovered.status, 200, "{}", recovered.text());
    assert_eq!(baseline.json()["answers"], recovered.json()["answers"]);
}

// ---------------------------------------------------------------------------
// 17-18. test_modes (combined=true vs combined=false)
// ---------------------------------------------------------------------------

async fn run_mode_check(combined: bool) {
    let dir = tempdir().unwrap();
    let (_guard, sock) = start_server(
        dir.path(),
        ServerOpts {
            profile: Some("full-v1"),
            combined,
            ..Default::default()
        },
    )
    .await;
    let mut client = TestHttpClient::uds(sock);

    assert_eq!(client.get("/health").await.status, 200);
    let v1_models = client.get("/v1/models").await;
    assert_eq!(v1_models.status, 200);
    assert_eq!(
        v1_models.json()["models"].as_array().unwrap().len(),
        usize::from(combined)
    );
    let v2_models = client.get("/v2/models").await;
    assert_eq!(v2_models.status, 200);
    assert_eq!(v2_models.json()["models"][0]["profile"], "full-v1");

    let body = base_body();
    for path in ["/v1/decisions", "/v1/systemone"] {
        let ok_or_down = client.post_json(path, &body).await;
        assert_eq!(
            ok_or_down.status,
            if combined { 200 } else { 529 },
            "path={path} combined={combined}: {}",
            ok_or_down.text()
        );
        if !combined {
            assert_eq!(ok_or_down.json()["error"]["code"], "unavailable");
        }
        let invalid = client.post_json(path, &json!({})).await;
        assert_eq!(invalid.status, 422);
        assert_eq!(invalid.json()["error"]["code"], "invalid_request");
    }
}

#[tokio::test]
async fn parity_mode_combined_v1_and_snapshots() {
    run_mode_check(true).await;
}

#[tokio::test]
async fn parity_mode_snapshots_only_no_v1() {
    run_mode_check(false).await;
}

// ---------------------------------------------------------------------------
// 19-21. test_v1_worker_loss (crash, junk, wrong)
// ---------------------------------------------------------------------------

async fn run_v1_worker_loss(fault: &str) {
    let dir = tempdir().unwrap();
    let (_guard, sock) = start_server(dir.path(), ServerOpts::default()).await;
    let mut client = TestHttpClient::uds(sock);

    let req = with_override(base_body(), "questions", json!({(fault): choice_q()}));
    let first = client.post_json("/v1/decisions", &req).await;
    assert_eq!(first.status, 500, "fault={fault}: {}", first.text());
    assert_eq!(first.json()["error"]["code"], "internal_error");

    let health = client.get("/health").await;
    assert_eq!(health.status, 529, "fault={fault}");
    assert_eq!(health.json()["error"]["code"], "unavailable");

    let after = client.post_json("/v1/systemone", &req).await;
    assert_eq!(after.status, 529, "fault={fault}");
    assert_eq!(after.json()["error"]["code"], "unavailable");
}

#[tokio::test]
async fn parity_v1_worker_loss_crash() {
    run_v1_worker_loss("crash").await;
}

#[tokio::test]
async fn parity_v1_worker_loss_junk() {
    run_v1_worker_loss("junk").await;
}

#[tokio::test]
async fn parity_v1_worker_loss_wrong() {
    run_v1_worker_loss("wrong").await;
}

// ---------------------------------------------------------------------------
// Bonus: unridden-server compatibility binary alias check
// ---------------------------------------------------------------------------

#[tokio::test]
async fn unridden_server_alias_matches_sidepull_server() {
    for bin in [sidepull_server_bin(), unridden_server_bin()] {
        let out = Command::new(bin)
            .arg("--version")
            .output()
            .expect("run --version");
        assert!(out.status.success());
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains(env!("CARGO_PKG_VERSION")),
            "expected version {} in {stdout:?}",
            env!("CARGO_PKG_VERSION")
        );
    }

    let dir_a = tempdir().unwrap();
    let dir_b = tempdir().unwrap();
    let (_ga, sock_a) = start_server(
        dir_a.path(),
        ServerOpts {
            binary: sidepull_server_bin(),
            ..Default::default()
        },
    )
    .await;
    let (_gb, sock_b) = start_server(
        dir_b.path(),
        ServerOpts {
            binary: unridden_server_bin(),
            ..Default::default()
        },
    )
    .await;

    let mut ca = TestHttpClient::uds(sock_a);
    let mut cb = TestHttpClient::uds(sock_b);
    assert_eq!(
        ca.get("/health").await.json(),
        cb.get("/health").await.json()
    );
    assert_eq!(
        ca.get("/v1/models").await.json(),
        cb.get("/v1/models").await.json()
    );
    let body = base_body();
    let da = ca.post_json("/v1/decisions?diagnostics=true", &body).await;
    let db = cb.post_json("/v1/decisions?diagnostics=true", &body).await;
    assert_eq!(da.status, 200);
    assert_eq!(db.status, 200);
    assert_eq!(da.json(), db.json());
    let sa = ca.post_json("/v1/systemone?diagnostics=true", &body).await;
    let sb = cb.post_json("/v1/systemone?diagnostics=true", &body).await;
    assert_eq!(sa.json(), sb.json());
}
