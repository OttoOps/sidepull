//! Offline integration tests for Phase 2: SemIf interchange, `sidepull run`,
//! native worker builder, base runtime builder, Linux page-cache eviction, and CLI help.
//!
//! Zero network calls, zero `git`, zero `cmake`, zero GPU.

mod support;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use sidepull::{
    CAPABILITY, Engine, GEMMA, GLIMMER, NativeConfig, Options,
    build_base::{
        self, BaseBuildEnv, BaseBuildOptions, CommandOutput, ConfigureOptions, MAX_JOBS,
        UPSTREAM_REPOSITORY, backend_libraries, check_backend_host, check_tested_ref,
        configure_options, export_headers_from_tar, match_cuda_redistributables, parse_ldd_output,
        parse_otool_output,
    },
    build_worker::{
        self, BUILDER_SOURCE_KEY, BuildError, CommandRunner, SNAPSHOT_BINARY_NAME,
        SNAPSHOT_EXECUTABLE_RELATIVE, SNAPSHOT_FULL_PROFILE, SNAPSHOT_PATCH_NAME, SNAPSHOT_PROFILE,
        SNAPSHOT_PROTOCOL, TESTED_LLAMA_REVISION, TESTED_LLAMA_TAG, UPSTREAM_LLAMA_REVISION,
        UPSTREAM_LLAMA_TAG, build_snapshot_from_source, builder_source_sha256, default_source_dir,
        is_tested_revision, require_layer_range_base, sha256_helper, snapshot_patch_path,
        stage_runtime, validate_base,
    },
    bundle::{self, MANIFEST_NAME, MANIFEST_SCHEMA_VERSION, RUNTIME_RELATIVE, WORKER_RELATIVE},
    cache, fetch,
    semif::{
        SemIfDirection, SemIfError, convert_jsonl, export_semif_row, import_semif_row,
        parse_strict_json,
    },
    snapshots::{SnapshotConfig, Snapshots},
};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::Mutex,
};
use tar::{Builder, EntryType, Header};
use tempfile::{TempDir, tempdir};

const RELEASE_CUDA_ARCHITECTURES: &str = "80;86;89;90;100;120";

fn sha256_bytes(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

fn sidepull_bin() -> &'static str {
    env!("CARGO_BIN_EXE_sidepull")
}

// ---------------------------------------------------------------------------
// SemIf interchange tests (mirroring unridden/tests/test_api_cli_semif.py)
// ---------------------------------------------------------------------------

#[test]
fn semif_roundtrip_preserves_row_id_state_option_order_and_nulls() {
    let row = json!({
        "id": "span-choice",
        "state": {"email": "Send it to billing@example.com"},
        "question": ["Which", "span"],
        "options": [
            {"id": "billing@example.com", "description": null},
            {"id": "sales@example.com", "description": "sales span"},
        ],
    });

    let request = import_semif_row(&row).unwrap();
    assert_eq!(request["model"], GEMMA);
    let questions = request["questions"].as_object().unwrap();
    let keys: Vec<&String> = questions.keys().collect();
    assert_eq!(keys, vec!["span-choice"]);
    let q = &questions["span-choice"];
    assert_eq!(q["type"], "choice");
    assert_eq!(q["instructions"], json!(["Which", "span"]));
    let criteria = q["criteria"].as_object().unwrap();
    let opt_keys: Vec<&String> = criteria.keys().collect();
    assert_eq!(opt_keys, vec!["billing@example.com", "sales@example.com"]);
    assert!(criteria["billing@example.com"].is_null());
    assert_eq!(criteria["sales@example.com"], "sales span");

    let exported = export_semif_row(&request).unwrap();
    assert_eq!(exported, row);

    // Null question instructions roundtrip explicitly as null.
    let null_question = json!({
        "id": "q-null",
        "state": "some text",
        "question": null,
        "options": [
            {"id": "first", "description": null},
            {"id": "second", "description": null},
        ],
    });
    let imported_null = import_semif_row(&null_question).unwrap();
    assert!(
        imported_null["questions"]["q-null"]
            .as_object()
            .unwrap()
            .contains_key("instructions")
    );
    assert!(imported_null["questions"]["q-null"]["instructions"].is_null());
    assert_eq!(export_semif_row(&imported_null).unwrap(), null_question);
}

#[test]
fn semif_rejects_option_counts_outside_2_to_16_and_duplicate_or_empty_ids() {
    for count in [0usize, 1, 17] {
        let options: Vec<Value> = (0..count)
            .map(|i| json!({"id": i.to_string(), "description": null}))
            .collect();
        let row = json!({
            "id": "q",
            "state": "x",
            "question": "pick",
            "options": options,
        });
        let err = import_semif_row(&row).unwrap_err();
        assert!(err.to_string().contains("2 to 16"), "err={err}");
    }

    // Duplicate option IDs
    let dup = json!({
        "id": "q",
        "state": "x",
        "question": "pick",
        "options": [
            {"id": "same", "description": null},
            {"id": "same", "description": "other"},
        ],
    });
    let err = import_semif_row(&dup).unwrap_err();
    assert!(err.to_string().contains("unique"), "err={err}");

    // Empty row id and empty option id
    let empty_row_id = json!({
        "id": "",
        "state": "x",
        "question": "pick",
        "options": [
            {"id": "a", "description": null},
            {"id": "b", "description": null},
        ],
    });
    assert!(import_semif_row(&empty_row_id).is_err());

    let empty_opt_id = json!({
        "id": "q",
        "state": "x",
        "question": "pick",
        "options": [
            {"id": "", "description": null},
            {"id": "b", "description": null},
        ],
    });
    assert!(import_semif_row(&empty_opt_id).is_err());

    // Extra fields forbidden on row and option
    let extra_row = json!({
        "id": "q",
        "state": "x",
        "question": "pick",
        "extra": 1,
        "options": [
            {"id": "a", "description": null},
            {"id": "b", "description": null},
        ],
    });
    assert!(import_semif_row(&extra_row).is_err());

    let extra_opt = json!({
        "id": "q",
        "state": "x",
        "question": "pick",
        "options": [
            {"id": "a", "description": null, "bonus": true},
            {"id": "b", "description": null},
        ],
    });
    assert!(import_semif_row(&extra_opt).is_err());

    // Non-State / non-Entry types rejected
    let bad_state = json!({
        "id": "q",
        "state": 42,
        "question": "pick",
        "options": [
            {"id": "a", "description": null},
            {"id": "b", "description": null},
        ],
    });
    assert!(import_semif_row(&bad_state).is_err());
}

#[test]
fn semif_export_rejects_non_choice_multi_question_and_over_16_options() {
    let multi = json!({
        "state": "x",
        "questions": {
            "q1": {"type": "choice", "criteria": {"a": null, "b": null}},
            "q2": {"type": "choice", "criteria": {"a": null, "b": null}},
        }
    });
    let err = export_semif_row(&multi).unwrap_err();
    assert!(
        err.to_string().contains("exactly one question"),
        "err={err}"
    );

    let noul = json!({
        "state": "x",
        "questions": {
            "q1": {"type": "noul", "instructions": "is it true?"}
        }
    });
    let err = export_semif_row(&noul).unwrap_err();
    assert!(err.to_string().contains("Choice question"), "err={err}");

    let score = json!({
        "state": "x",
        "questions": {
            "q1": {"type": "score", "criteria": ["low", "high"]}
        }
    });
    let err = export_semif_row(&score).unwrap_err();
    assert!(err.to_string().contains("Choice question"), "err={err}");

    let mut big_criteria = serde_json::Map::new();
    for i in 0..17 {
        big_criteria.insert(format!("o{i}"), Value::Null);
    }
    let too_many = json!({
        "state": "x",
        "questions": {
            "q1": {"type": "choice", "criteria": Value::Object(big_criteria)}
        }
    });
    let err = export_semif_row(&too_many).unwrap_err();
    assert!(err.to_string().contains("2 to 16"), "err={err}");
}

#[test]
fn semif_rejects_control_tokens_and_nonfinite_json() {
    for mark in [
        "<|turn>",
        "<turn|>",
        "<|channel>",
        "<channel|>",
        "<|thought>",
        "<thought|>",
    ] {
        let bad_state = json!({
            "id": "q",
            "state": format!("hello {mark} world"),
            "question": "pick",
            "options": [{"id": "a", "description": null}, {"id": "b", "description": null}],
        });
        assert!(matches!(
            import_semif_row(&bad_state),
            Err(SemIfError::ControlTokens)
        ));

        let bad_opt_id = json!({
            "id": "q",
            "state": "ok",
            "question": "pick",
            "options": [{"id": mark, "description": null}, {"id": "b", "description": null}],
        });
        assert!(matches!(
            import_semif_row(&bad_opt_id),
            Err(SemIfError::ControlTokens)
        ));

        let bad_desc = json!({
            "id": "q",
            "state": "ok",
            "question": "pick",
            "options": [{"id": "a", "description": {"nested": [mark]}}, {"id": "b", "description": null}],
        });
        assert!(matches!(
            import_semif_row(&bad_desc),
            Err(SemIfError::ControlTokens)
        ));
    }

    for raw in [
        r#"{"state":{"x":NaN}}"#,
        r#"{"state":{"x":Infinity}}"#,
        r#"{"state":{"x":-Infinity}}"#,
        r#"{"state":{"x":1e500}}"#,
    ] {
        let err = parse_strict_json(raw).unwrap_err();
        assert!(err.contains("nonfinite"), "raw={raw} err={err}");
    }
}

#[test]
fn semif_convert_jsonl_handles_errors_exclusive_output_and_preserves_nulls() {
    let dir = tempdir().unwrap();

    // Empty JSONL refused
    let empty = dir.path().join("empty.jsonl");
    fs::write(&empty, "\n   \n").unwrap();
    let err =
        convert_jsonl(SemIfDirection::ToApi, &empty, &dir.path().join("out.jsonl")).unwrap_err();
    assert!(err.to_string().contains("empty"), "err={err}");

    // Malformed JSONL reports 1-indexed line number
    let malformed = dir.path().join("bad.jsonl");
    fs::write(
        &malformed,
        "{\"id\":\"q\",\"state\":\"ok\",\"question\":null,\"options\":[{\"id\":\"a\",\"description\":null},{\"id\":\"b\",\"description\":null}]}\n{not json\n",
    )
    .unwrap();
    let err = convert_jsonl(
        SemIfDirection::ToApi,
        &malformed,
        &dir.path().join("out2.jsonl"),
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("invalid JSONL at line 2"),
        "err={err}"
    );

    // Nonfinite JSONL line rejected with line number and nonfinite
    let nonfinite = dir.path().join("nan.jsonl");
    fs::write(&nonfinite, "\n{\"state\":{\"v\":NaN}}\n").unwrap();
    let err = convert_jsonl(
        SemIfDirection::ToApi,
        &nonfinite,
        &dir.path().join("out3.jsonl"),
    )
    .unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("line 2") && msg.contains("nonfinite"),
        "msg={msg}"
    );

    // Roundtrip via CLI `sidepull semif to-api` and `from-api`, preserving explicit nulls
    let semif_in = dir.path().join("semif.jsonl");
    let api_out = dir.path().join("api.jsonl");
    let semif_out = dir.path().join("semif-roundtrip.jsonl");
    let row = json!({
        "id": "q1",
        "state": "text",
        "question": null,
        "options": [
            {"id": "left", "description": null},
            {"id": "right", "description": "desc"},
        ]
    });
    fs::write(&semif_in, format!("{row}\n")).unwrap();

    let to_api = Command::new(sidepull_bin())
        .args(["semif", "to-api", "--input"])
        .arg(&semif_in)
        .arg("--output")
        .arg(&api_out)
        .output()
        .unwrap();
    assert!(
        to_api.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&to_api.stderr)
    );
    let api_text = fs::read_to_string(&api_out).unwrap();
    assert!(api_text.contains("\"instructions\":null"), "api={api_text}");
    assert!(api_text.contains("\"left\":null"), "api={api_text}");

    // Existing output refused with exit code 2
    let existing = Command::new(sidepull_bin())
        .args(["semif", "to-api", "--input"])
        .arg(&semif_in)
        .arg("--output")
        .arg(&api_out)
        .output()
        .unwrap();
    assert_eq!(existing.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&existing.stderr).starts_with("error:"));

    // Roundtrip back with `from-api`
    let from_api = Command::new(sidepull_bin())
        .args(["semif", "from-api", "--input"])
        .arg(&api_out)
        .arg("--output")
        .arg(&semif_out)
        .output()
        .unwrap();
    assert!(
        from_api.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&from_api.stderr)
    );
    let rt_text = fs::read_to_string(&semif_out).unwrap();
    assert!(rt_text.contains("\"question\":null"), "rt={rt_text}");
    assert!(rt_text.contains("\"description\":null"), "rt={rt_text}");
    let rt_val: Value = serde_json::from_str(rt_text.trim()).unwrap();
    assert_eq!(rt_val, row);
}

#[cfg(unix)]
#[tokio::test]
async fn semif_to_api_output_works_identically_on_glimmer_when_model_omitted_or_set() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let worker = root.join("worker");
    support::install_fixture_worker(&worker);

    let model = root.join("model");
    fs::write(&model, GLIMMER).unwrap();
    let model_hash = sha256_bytes(GLIMMER.as_bytes());

    let runtime = root.join("runtime");
    fs::create_dir(&runtime).unwrap();
    fs::write(runtime.join("lib"), b"fixture").unwrap();
    let inventory = json!({"lib": sha256_bytes(b"fixture")});
    let manifest_path = root.join("build.json");
    fs::write(
        &manifest_path,
        json!({
            "schema_version": 2,
            "executable": "worker",
            "executable_sha256": support::fixture_worker_sha256(),
            "runtime_dir": "runtime",
            "runtime_sha256": inventory,
            "runtime_bundle_sha256": sha256_bytes(inventory.to_string().as_bytes()),
            "execution_mode": "full",
            "generated_tokens": 0,
            "callbacks_enabled": false,
            "llama_revision": "fixture",
            "prepared_capability": CAPABILITY
        })
        .to_string(),
    )
    .unwrap();

    let semif_in = root.join("semif.jsonl");
    let api_out = root.join("api.jsonl");
    let semif_row = json!({
        "id": "topic",
        "state": "Planted two rows of squash.",
        "question": "Select the closest subject.",
        "options": [
            {"id": "gardening", "description": "Growing plants and tending a garden."},
            {"id": "cooking", "description": "Preparing a meal in a kitchen."},
            {"id": "music", "description": "Playing or listening to music."}
        ]
    });
    fs::write(&semif_in, format!("{semif_row}\n")).unwrap();

    let to_api = Command::new(sidepull_bin())
        .args(["semif", "to-api", "--input"])
        .arg(&semif_in)
        .arg("--output")
        .arg(&api_out)
        .output()
        .unwrap();
    assert!(
        to_api.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&to_api.stderr)
    );

    let default_request: Value =
        serde_json::from_str(fs::read_to_string(&api_out).unwrap().trim()).unwrap();
    assert_eq!(default_request["model"], GEMMA);

    let mut omitted_model = default_request.clone();
    omitted_model.as_object_mut().unwrap().remove("model");

    let mut glimmer_model = default_request.clone();
    glimmer_model["model"] = json!(GLIMMER);

    let engine = Engine::start(NativeConfig {
        manifest: manifest_path,
        model,
        log: root.join("glimmer.log"),
        model_sha256: Some(model_hash),
        ..Default::default()
    })
    .await
    .unwrap();
    let diag = Options {
        diagnostics: true,
        probe: false,
    };

    // Default GEMMA model ID is rejected on a Glimmer server (404 unknown_model).
    let mismatch = engine.decide(default_request, diag).await.unwrap_err();
    assert_eq!(mismatch.status, 404);
    assert_eq!(mismatch.code, "unknown_model");

    // Omitting `model` or setting `model` to `local-muse-glimmer-unridden-v1`
    // both succeed with identical answers, raw logits, prompt hashes, and 0 output tokens.
    let resp_omitted = engine.decide(omitted_model, diag).await.unwrap();
    let resp_explicit = engine.decide(glimmer_model, diag).await.unwrap();
    engine.close().await;

    assert_eq!(resp_omitted["model"], GLIMMER);
    assert_eq!(resp_explicit["model"], GLIMMER);
    assert_eq!(resp_omitted["usage"]["output_tokens"], 0);
    assert_eq!(resp_explicit["usage"]["output_tokens"], 0);
    assert_eq!(resp_omitted["answers"], resp_explicit["answers"]);
    assert_eq!(
        resp_omitted["diagnostics"]["topic"]["raw_label_logits"],
        resp_explicit["diagnostics"]["topic"]["raw_label_logits"]
    );
    assert_eq!(
        resp_omitted["diagnostics"]["topic"]["prompt_sha256"],
        resp_explicit["diagnostics"]["topic"]["prompt_sha256"]
    );
}

// ---------------------------------------------------------------------------
// `sidepull run` tests against deterministic pure-Rust fixture worker
// ---------------------------------------------------------------------------

#[cfg(unix)]
fn create_worker_fixture() -> (TempDir, PathBuf, PathBuf, String) {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let worker = root.join("worker");
    support::install_fixture_worker(&worker);

    let model = root.join("model");
    fs::write(&model, GEMMA).unwrap();
    let model_hash = sha256_bytes(GEMMA.as_bytes());

    let runtime = root.join("runtime");
    fs::create_dir(&runtime).unwrap();
    fs::write(runtime.join("lib"), b"fixture").unwrap();
    let inventory = json!({"lib": sha256_bytes(b"fixture")});

    let manifest = json!({
        "schema_version": 2,
        "executable": "worker",
        "executable_sha256": support::fixture_worker_sha256(),
        "runtime_dir": "runtime",
        "runtime_sha256": inventory,
        "runtime_bundle_sha256": sha256_bytes(inventory.to_string().as_bytes()),
        "execution_mode": "full",
        "generated_tokens": 0,
        "callbacks_enabled": false,
        "llama_revision": "fixture",
    });
    let manifest_path = root.join("build.json");
    fs::write(&manifest_path, manifest.to_string()).unwrap();

    (dir, manifest_path, model, model_hash)
}

#[cfg(unix)]
#[test]
fn sidepull_run_handles_single_array_jsonl_diagnostics_and_guards() {
    let (dir, manifest, model, _) = create_worker_fixture();
    let trace = dir.path().join("trace.jsonl");
    let settings = json!({"model_id": GEMMA, "echo_path": trace}).to_string();
    fs::write(&model, &settings).unwrap();
    let model_hash = sha256_bytes(settings.as_bytes());
    let req1 = json!({
        "state": "first",
        "questions": {
            "q": {
                "type": "choice",
                "instructions": "pick",
                "criteria": {"left": null, "right": "other"}
            }
        }
    });
    let req2 = json!({
        "state": "second",
        "questions": {
            "q": {
                "type": "choice",
                "instructions": "pick",
                "criteria": {"left": null, "right": "other"}
            }
        }
    });

    // 1. Single JSON object, without --diagnostics: omits diagnostics and evaluation nulls
    let single_in = dir.path().join("single.json");
    let single_out = dir.path().join("single-out.jsonl");
    fs::write(&single_in, req1.to_string()).unwrap();
    let out = Command::new(sidepull_bin())
        .args(["run", "--manifest"])
        .arg(&manifest)
        .arg("--model-path")
        .arg(&model)
        .args(["--model-sha256", &model_hash])
        .arg("--input")
        .arg(&single_in)
        .arg("--output")
        .arg(&single_out)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out.stderr.is_empty() && out.stdout.is_empty());
    let lines: Vec<String> = fs::read_to_string(&single_out)
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect();
    assert_eq!(lines.len(), 1);
    let parsed: Value = serde_json::from_str(&lines[0]).unwrap();
    assert_eq!(parsed["model"], GEMMA);
    assert_eq!(parsed["usage"]["output_tokens"], 0);
    assert!(parsed.get("diagnostics").is_none());
    assert!(parsed.get("evaluation").is_none());
    assert!(
        !lines[0].contains("null"),
        "unexpected null in {}",
        lines[0]
    );

    // 2. JSON array with --diagnostics and empty --model-sha256 "" (skips pin)
    let array_in = dir.path().join("array.json");
    let array_out = dir.path().join("array-out.jsonl");
    fs::write(&array_in, json!([req1, req2]).to_string()).unwrap();
    let out = Command::new(sidepull_bin())
        .args(["run", "--manifest"])
        .arg(&manifest)
        .arg("--model-path")
        .arg(&model)
        .args([
            "--model-sha256",
            "",
            "--threads",
            "5",
            "--diagnostics",
            "--input",
        ])
        .arg(&array_in)
        .arg("--output")
        .arg(&array_out)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let array_lines: Vec<String> = fs::read_to_string(&array_out)
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect();
    assert_eq!(array_lines.len(), 2);
    for line in &array_lines {
        let resp: Value = serde_json::from_str(line).unwrap();
        assert_eq!(resp["usage"]["output_tokens"], 0);
        assert!(resp["diagnostics"]["q"].is_object());
        assert_eq!(resp["diagnostics"]["q"]["generated_tokens"], 0);
        assert_eq!(resp["diagnostics"]["q"]["callbacks_enabled"], false);
        assert!(resp["diagnostics"]["q"].get("calibration").is_none());
        assert!(resp["diagnostics"]["q"].get("gate").is_none());
    }

    // 3. JSONL input
    let jsonl_in = dir.path().join("batch.jsonl");
    let jsonl_out = dir.path().join("batch-out.jsonl");
    fs::write(&jsonl_in, format!("{req1}\n\n{req2}\n")).unwrap();
    let out = Command::new(sidepull_bin())
        .args(["run", "--manifest"])
        .arg(&manifest)
        .arg("--model-path")
        .arg(&model)
        .arg("--input")
        .arg(&jsonl_in)
        .arg("--output")
        .arg(&jsonl_out)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(fs::read_to_string(&jsonl_out).unwrap().lines().count(), 2);
    let threads: Vec<_> = fs::read_to_string(trace)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .filter(|event| event["event"] == "hello")
        .map(|event| event["threads"].as_u64().unwrap())
        .collect();
    assert_eq!(threads, [2, 5, 2]);

    // 4. --probe without --diagnostics is refused BEFORE starting worker
    let bogus_manifest = dir.path().join("does-not-exist.json");
    let probe_err = Command::new(sidepull_bin())
        .args(["run", "--manifest"])
        .arg(&bogus_manifest)
        .arg("--model-path")
        .arg(&model)
        .arg("--probe")
        .arg("--input")
        .arg(&single_in)
        .arg("--output")
        .arg(dir.path().join("never-created.jsonl"))
        .output()
        .unwrap();
    assert_eq!(probe_err.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&probe_err.stderr);
    assert!(
        stderr.contains("--probe requires --diagnostics"),
        "stderr={stderr}"
    );

    // 5. Existing --output is refused BEFORE starting worker (even with missing manifest)
    let exists_err = Command::new(sidepull_bin())
        .args(["run", "--manifest"])
        .arg(&bogus_manifest)
        .arg("--model-path")
        .arg(&model)
        .arg("--input")
        .arg(&single_in)
        .arg("--output")
        .arg(&single_out)
        .output()
        .unwrap();
    assert_eq!(exists_err.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&exists_err.stderr);
    assert!(stderr.contains("output exists"), "stderr={stderr}");

    // 6. Nonfinite JSON and empty JSONL refused BEFORE starting worker
    let nan_in = dir.path().join("nan.json");
    fs::write(
        &nan_in,
        r#"{"state":{"x":NaN},"questions":{"q":{"type":"noul","instructions":"x"}}}"#,
    )
    .unwrap();
    let nan_err = Command::new(sidepull_bin())
        .args(["run", "--manifest"])
        .arg(&bogus_manifest)
        .arg("--model-path")
        .arg(&model)
        .arg("--input")
        .arg(&nan_in)
        .arg("--output")
        .arg(dir.path().join("nan-out.jsonl"))
        .output()
        .unwrap();
    assert_eq!(nan_err.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&nan_err.stderr);
    assert!(stderr.contains("nonfinite"), "stderr={stderr}");

    let empty_in = dir.path().join("empty.jsonl");
    fs::write(&empty_in, "   \n\n").unwrap();
    let empty_err = Command::new(sidepull_bin())
        .args(["run", "--manifest"])
        .arg(&bogus_manifest)
        .arg("--model-path")
        .arg(&model)
        .arg("--input")
        .arg(&empty_in)
        .arg("--output")
        .arg(dir.path().join("empty-out.jsonl"))
        .output()
        .unwrap();
    assert_eq!(empty_err.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&empty_err.stderr);
    assert!(stderr.contains("no requests"), "stderr={stderr}");

    // 7. Mismatched --model-sha256 is refused (vs empty string which skips pin)
    let wrong_pin = Command::new(sidepull_bin())
        .args(["run", "--manifest"])
        .arg(&manifest)
        .arg("--model-path")
        .arg(&model)
        .args(["--model-sha256", &"0".repeat(64), "--input"])
        .arg(&single_in)
        .arg("--output")
        .arg(dir.path().join("wrong-pin-out.jsonl"))
        .output()
        .unwrap();
    assert_eq!(wrong_pin.status.code(), Some(2));
    assert!(!dir.path().join("wrong-pin-out.jsonl").exists());
}

#[cfg(all(unix, feature = "server"))]
#[test]
fn sidepull_serve_uds_health_and_empty_model_sha256_pin() {
    use std::{
        io::{Read, Write},
        os::unix::net::UnixStream,
        thread,
        time::{Duration, Instant},
    };

    let (dir, manifest, model, _) = create_worker_fixture();
    let sock = dir.path().join("sidepull.sock");
    let mut child = Command::new(sidepull_bin())
        .args(["serve", "--uds"])
        .arg(&sock)
        .arg("--manifest")
        .arg(&manifest)
        .arg("--model-path")
        .arg(&model)
        .args(["--model-sha256", "", "--log-level", "info"])
        .spawn()
        .unwrap();

    let deadline = Instant::now() + Duration::from_secs(10);
    while !sock.exists() && Instant::now() < deadline {
        assert!(
            child.try_wait().unwrap().is_none(),
            "sidepull serve exited before binding UDS"
        );
        thread::sleep(Duration::from_millis(25));
    }
    assert!(sock.exists(), "UDS socket was not created");

    let mut stream = UnixStream::connect(&sock).unwrap();
    stream
        .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();

    let _ = child.kill();
    let _ = child.wait();

    assert!(response.starts_with("HTTP/1.1 200"), "response={response}");
    assert!(
        response.contains("\"status\":\"ok\""),
        "response={response}"
    );
}

// ---------------------------------------------------------------------------
// `build_worker` & `build_base` offline tests (mirroring test_native_build.py)
// ---------------------------------------------------------------------------

#[cfg(unix)]
fn write_library_files(bin_dir: &Path, name: &str, suffix: &str) {
    let version = if matches!(name, "llama" | "llama-common") {
        "0.4.1"
    } else {
        "0.24.0"
    };
    let major = version.split('.').next().unwrap();
    let (real, middle) = if suffix == ".dylib" {
        (
            format!("lib{name}.{version}.dylib"),
            format!("lib{name}.{major}.dylib"),
        )
    } else {
        (
            format!("lib{name}.so.{version}"),
            format!("lib{name}.so.{major}"),
        )
    };
    fs::write(bin_dir.join(&real), format!("{name}{suffix}").as_bytes()).unwrap();
    std::os::unix::fs::symlink(&real, bin_dir.join(&middle)).unwrap();
    std::os::unix::fs::symlink(&middle, bin_dir.join(format!("lib{name}{suffix}"))).unwrap();
}

fn make_headers_tar(include_llama_h: bool, helper_rel: Option<&str>) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut builder = Builder::new(&mut out);

        // Include a git-archive style pax_global_header entry to ensure it is skipped cleanly.
        let mut pax_hdr = Header::new_ustar();
        pax_hdr.set_entry_type(EntryType::XGlobalHeader);
        pax_hdr.set_size(0);
        pax_hdr.set_mode(0o644);
        pax_hdr.set_cksum();
        builder
            .append_data(&mut pax_hdr, "pax_global_header", &[][..])
            .unwrap();

        if include_llama_h {
            let content = b"// llama.h fixture\n";
            let mut hdr = Header::new_ustar();
            hdr.set_size(content.len() as u64);
            hdr.set_mode(0o644);
            hdr.set_cksum();
            builder
                .append_data(&mut hdr, "include/llama.h", &content[..])
                .unwrap();
        }
        if let Some(rel) = helper_rel {
            for ext in ["c", "h"] {
                let content = format!("// sha256.{ext}\n");
                let mut hdr = Header::new_ustar();
                hdr.set_size(content.len() as u64);
                hdr.set_mode(0o644);
                hdr.set_cksum();
                builder
                    .append_data(&mut hdr, format!("{rel}/sha256.{ext}"), content.as_bytes())
                    .unwrap();
            }
        }
        builder.finish().unwrap();
    }
    out
}

fn raw_tar_bytes(raw_name: &str, typeflag: u8, linkname: Option<&str>) -> Vec<u8> {
    let mut block = [0u8; 512];
    let name_bytes = raw_name.as_bytes();
    assert!(name_bytes.len() <= 100);
    block[..name_bytes.len()].copy_from_slice(name_bytes);
    block[100..108].copy_from_slice(b"0000644\0");
    block[108..116].copy_from_slice(b"0000000\0");
    block[116..124].copy_from_slice(b"0000000\0");
    block[124..136].copy_from_slice(b"00000000000\0");
    block[136..148].copy_from_slice(b"00000000000\0");
    block[148..156].fill(b' ');
    block[156] = typeflag;
    if let Some(target) = linkname {
        let target_bytes = target.as_bytes();
        assert!(target_bytes.len() <= 100);
        block[157..157 + target_bytes.len()].copy_from_slice(target_bytes);
    }
    block[257..263].copy_from_slice(b"ustar\0");
    block[263..265].copy_from_slice(b"00");
    let checksum: u32 = block.iter().map(|&b| u32::from(b)).sum();
    let checksum_str = format!("{checksum:06o}\0 ");
    block[148..156].copy_from_slice(checksum_str.as_bytes());
    let mut bytes = Vec::with_capacity(1536);
    bytes.extend_from_slice(&block);
    bytes.extend_from_slice(&[0u8; 1024]);
    bytes
}

struct FakeWorkerRunner {
    calls: Mutex<Vec<(String, Vec<String>)>>,
    fail_on_ctest: bool,
    fail_on_build: bool,
}

impl FakeWorkerRunner {
    fn new() -> Self {
        Self {
            calls: Mutex::new(Vec::new()),
            fail_on_ctest: false,
            fail_on_build: false,
        }
    }

    fn calls(&self) -> Vec<(String, Vec<String>)> {
        self.calls.lock().unwrap().clone()
    }

    fn configured_args(&self) -> Vec<String> {
        self.calls
            .lock()
            .unwrap()
            .iter()
            .find(|(p, args)| p == "cmake" && args.iter().any(|a| a == "-S"))
            .map(|(_, args)| args.clone())
            .unwrap_or_default()
    }
}

impl CommandRunner for FakeWorkerRunner {
    fn run(&self, program: &str, args: &[String]) -> build_worker::Result<()> {
        self.calls
            .lock()
            .unwrap()
            .push((program.to_owned(), args.to_vec()));
        if program == "cmake" && args.first().map(String::as_str) == Some("--build") {
            let scratch = PathBuf::from(&args[1]);
            fs::create_dir_all(&scratch)?;
            if self.fail_on_build {
                return Err(BuildError::command("cmake", Some(1), "build failed"));
            }
            let target = args
                .iter()
                .position(|a| a == "--target")
                .and_then(|i| args.get(i + 1))
                .map(String::as_str)
                .unwrap_or("sidepull-worker");
            fs::write(scratch.join(target), format!("{target}-binary"))?;
        }
        if program == "ctest" && self.fail_on_ctest {
            return Err(BuildError::command("ctest", Some(1), "test failed"));
        }
        Ok(())
    }
}

#[cfg(unix)]
struct FakeBaseEnv {
    host: String,
    suffix: String,
    commit: String,
    configured: Mutex<Vec<String>>,
    targets: Mutex<Vec<String>>,
    archived_ref: Mutex<Option<String>>,
    otool_deps: Mutex<BTreeMap<String, Vec<String>>>,
    ldd_map: Mutex<BTreeMap<String, PathBuf>>,
    fail_on_fetch: bool,
}

#[cfg(unix)]
impl FakeBaseEnv {
    fn new(host: &str, suffix: &str) -> Self {
        Self {
            host: host.to_owned(),
            suffix: suffix.to_owned(),
            commit: TESTED_LLAMA_REVISION.to_owned(),
            configured: Mutex::new(Vec::new()),
            targets: Mutex::new(Vec::new()),
            archived_ref: Mutex::new(None),
            otool_deps: Mutex::new(BTreeMap::new()),
            ldd_map: Mutex::new(BTreeMap::new()),
            fail_on_fetch: false,
        }
    }
}

#[cfg(unix)]
impl BaseBuildEnv for FakeBaseEnv {
    fn host_platform(&self) -> String {
        self.host.clone()
    }

    fn run(&self, program: &str, args: &[String]) -> build_worker::Result<()> {
        if program == "git" {
            if self.fail_on_fetch {
                panic!("fetch should not have been called");
            }
            return Ok(());
        }
        if program == "patch" {
            return Ok(());
        }
        if program == "cmake" {
            if let Some(pos) = args.iter().position(|a| a == "--build") {
                let runtime = PathBuf::from(&args[pos + 1]);
                let target_pos = args.iter().position(|a| a == "--target").unwrap();
                let jobs_pos = args.iter().position(|a| a == "-j").unwrap();
                let targets: Vec<String> = args[target_pos + 1..jobs_pos].to_vec();
                *self.targets.lock().unwrap() = targets.clone();
                let bin_dir = runtime.join("bin");
                fs::create_dir_all(&bin_dir)?;
                for name in &targets {
                    write_library_files(&bin_dir, name, &self.suffix);
                }
            } else {
                *self.configured.lock().unwrap() = args.to_vec();
            }
        }
        Ok(())
    }

    fn capture(&self, program: &str, args: &[String]) -> build_worker::Result<CommandOutput> {
        assert_eq!(program, "git");
        if args.iter().any(|a| a == "cat-file") {
            return Ok(CommandOutput {
                success: true,
                code: Some(0),
                stdout: b"commit\n".to_vec(),
                stderr: Vec::new(),
            });
        }
        if args.iter().any(|a| a == "rev-parse") {
            return Ok(CommandOutput {
                success: true,
                code: Some(0),
                stdout: format!("{}\n", self.commit).into_bytes(),
                stderr: Vec::new(),
            });
        }
        if args.iter().any(|a| a == "archive") {
            *self.archived_ref.lock().unwrap() = args.last().cloned();
            return Ok(CommandOutput {
                success: true,
                code: Some(0),
                stdout: make_headers_tar(true, Some("vendor/hash/sha256")),
                stderr: Vec::new(),
            });
        }
        panic!("unexpected capture: {program} {args:?}");
    }

    fn linked_libraries(&self, _library: &Path) -> build_worker::Result<BTreeMap<String, PathBuf>> {
        Ok(self.ldd_map.lock().unwrap().clone())
    }

    fn macos_dependencies(&self, library: &Path) -> build_worker::Result<Vec<String>> {
        if !self.host.starts_with("macos-") {
            panic!("otool is macOS only");
        }
        let name = library.file_name().unwrap().to_string_lossy().into_owned();
        if let Some(deps) = self.otool_deps.lock().unwrap().get(&name) {
            return Ok(deps.clone());
        }
        Ok(vec![
            "@rpath/libggml-base.0.dylib".to_owned(),
            "/usr/lib/libc++.1.dylib".to_owned(),
        ])
    }
}

#[test]
fn build_worker_sha256_helper_both_layouts_and_missing() {
    let dir = tempdir().unwrap();

    // Missing helper rejected
    let empty = dir.path().join("empty");
    fs::create_dir(&empty).unwrap();
    assert!(sha256_helper(&empty).is_err());

    // Legacy layout: examples/gguf-hash/deps/sha256/sha256.c
    let legacy = dir.path().join("legacy");
    let legacy_file = legacy.join("examples/gguf-hash/deps/sha256/sha256.c");
    fs::create_dir_all(legacy_file.parent().unwrap()).unwrap();
    fs::write(&legacy_file, b"legacy").unwrap();
    assert_eq!(sha256_helper(&legacy).unwrap(), legacy_file);

    // Vendor layout preferred when both exist
    let vendor_file = legacy.join("vendor/hash/sha256/sha256.c");
    fs::create_dir_all(vendor_file.parent().unwrap()).unwrap();
    fs::write(&vendor_file, b"vendor").unwrap();
    assert_eq!(sha256_helper(&legacy).unwrap(), vendor_file);
}

#[test]
fn build_worker_tested_revision_checks() {
    assert!(is_tested_revision(TESTED_LLAMA_REVISION));
    assert!(!is_tested_revision(UPSTREAM_LLAMA_REVISION));
    assert!(!is_tested_revision(&"a".repeat(40)));
}

#[cfg(unix)]
#[test]
fn build_worker_stage_runtime_preserves_symlinks_and_detects_tampering() {
    let dir = tempdir().unwrap();
    let src = dir.path().join("bin");
    fs::create_dir(&src).unwrap();
    write_library_files(&src, "ggml-base", ".so");

    let real = src.join("libggml-base.so.0.24.0");
    let mut checksums = BTreeMap::new();
    checksums.insert(
        "libggml-base.so.0.24.0".to_owned(),
        bundle::digest(&real).unwrap(),
    );

    let dst = dir.path().join("runtime");
    stage_runtime(&src, &dst, &checksums).unwrap();
    assert!(
        fs::symlink_metadata(dst.join("libggml-base.so"))
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert!(
        fs::symlink_metadata(dst.join("libggml-base.so.0"))
            .unwrap()
            .file_type()
            .is_symlink()
    );

    // Tampered expected checksum fails post-copy verification
    let mut bad = checksums;
    bad.insert("libggml-base.so.0.24.0".to_owned(), "0".repeat(64));
    let err = stage_runtime(&src, &dir.path().join("runtime-bad"), &bad).unwrap_err();
    assert!(err.to_string().contains("differs"), "err={err}");
}

#[cfg(unix)]
#[test]
fn build_worker_validate_base_and_full_build_contracts() {
    let dir = tempdir().unwrap();
    let env = FakeBaseEnv::new("macos-arm64", ".dylib");
    let base = dir.path().join("base");
    let base_opts = BaseBuildOptions {
        out: base.clone(),
        revision: TESTED_LLAMA_TAG.to_owned(),
        repository: "https://example.invalid/llama.cpp.git".to_owned(),
        cuda_redistributables: false,
        metal: true,
        host: Some("macos-arm64".to_owned()),
        ..Default::default()
    };
    build_base::build_with(&base_opts, &env).unwrap();

    // validate_base succeeds
    let (bm, headers, libraries) = validate_base(&base).unwrap();
    assert_eq!(bm["backend"], "metal");
    assert!(headers.is_dir());
    assert!(libraries.is_dir());

    // Tampering a base library causes validate_base to fail
    let lib_file = libraries.join("libggml-metal.0.24.0.dylib");
    let original = fs::read(&lib_file).unwrap();
    fs::write(&lib_file, b"tampered").unwrap();
    let err = validate_base(&base).unwrap_err();
    assert!(
        err.to_string().contains("Base runtime changed"),
        "err={err}"
    );
    fs::write(&lib_file, original).unwrap();

    // Build without --check-glimmer
    let runner = FakeWorkerRunner::new();
    let output = dir.path().join("api-worker");
    let manifest = build_worker::build(&base, &output, false, &runner).unwrap();

    let configured = runner.configured_args();
    assert!(configured.contains(&"-DCMAKE_OSX_DEPLOYMENT_TARGET=14.0".to_owned()));
    assert!(!configured.contains(&"-DSIDEPULL_CHECK_GLIMMER=ON".to_owned()));
    assert!(
        !output.join("cmake").exists(),
        "cmake scratch must be removed"
    );
    assert_eq!(WORKER_RELATIVE, "build/sidepull-worker");
    assert_eq!(
        fs::read(output.join(WORKER_RELATIVE)).unwrap(),
        b"sidepull-worker-binary"
    );
    assert!(!output.join("build/unridden-worker").exists());
    assert!(
        fs::symlink_metadata(output.join(RUNTIME_RELATIVE).join("libggml-metal.dylib"))
            .unwrap()
            .file_type()
            .is_symlink()
    );

    // Exact schema 2 manifest provenance keys and NO machine-local base path
    assert_eq!(manifest["schema_version"], MANIFEST_SCHEMA_VERSION);
    assert_eq!(manifest["llama_revision"], TESTED_LLAMA_REVISION);
    assert_eq!(manifest["llama_ref"], TESTED_LLAMA_TAG);
    assert_eq!(manifest["tested_llama_tag"], TESTED_LLAMA_TAG);
    assert_eq!(manifest["tested_llama_revision"], TESTED_LLAMA_REVISION);
    assert_eq!(manifest["tested_revision"], true);
    assert_eq!(manifest["platform"], "macos-arm64");
    assert_eq!(manifest["backend"], "metal");
    assert_eq!(manifest["macos_deployment_target"], "14.0");
    assert_eq!(manifest["executable"], WORKER_RELATIVE);
    assert_eq!(manifest["runtime_dir"], RUNTIME_RELATIVE);
    assert_eq!(manifest["prepared_capability"], CAPABILITY);
    assert_eq!(
        manifest["runtime_config"]["threads"],
        sidepull::NativeConfig::DEFAULT_THREADS
    );
    assert_eq!(manifest["callbacks_enabled"], false);
    assert_eq!(manifest["generated_tokens"], 0);
    assert_eq!(manifest["execution_mode"], "full");
    assert!(manifest["base_build_json_sha256"].is_string());
    assert!(manifest["helper_sha256"]["sha256.c"].is_string());
    assert!(manifest["helper_sha256"]["sha256.h"].is_string());
    let expected_builder_sha = builder_source_sha256();
    assert_eq!(
        expected_builder_sha,
        bundle::digest(&Path::new(env!("CARGO_MANIFEST_DIR")).join("rust/src/build_worker.rs"))
            .unwrap()
    );
    let src_hashes = manifest["source_sha256"].as_object().unwrap();
    let src_keys: Vec<&str> = src_hashes.keys().map(String::as_str).collect();
    assert_eq!(
        src_keys,
        vec![
            "CMakeLists.txt",
            "worker.cpp",
            "worker-tokenizer.h",
            "worker-utils.h",
            "worker-utils-test.cpp",
            BUILDER_SOURCE_KEY,
        ]
    );
    assert_eq!(src_hashes[BUILDER_SOURCE_KEY], expected_builder_sha);
    assert!(src_hashes.get("build.py").is_none());
    assert!(src_hashes.get("glimmer-vocab-test.cpp").is_none());

    let serialized = fs::read_to_string(output.join(MANIFEST_NAME)).unwrap();
    assert!(
        !serialized.contains(&base.display().to_string()),
        "manifest must not leak machine-local base path"
    );
    assert_eq!(bundle::verify(&output).unwrap()["backend"], "metal");

    // Existing output refused
    assert!(build_worker::build(&base, &output, false, &runner).is_err());

    // Build with --check-glimmer adds flag and hashes glimmer-vocab-test.cpp
    let runner_glimmer = FakeWorkerRunner::new();
    let glimmer_out = dir.path().join("api-worker-glimmer");
    let manifest_glimmer = build_worker::build(&base, &glimmer_out, true, &runner_glimmer).unwrap();
    assert!(
        runner_glimmer
            .configured_args()
            .contains(&"-DSIDEPULL_CHECK_GLIMMER=ON".to_owned())
    );
    assert!(manifest_glimmer["source_sha256"]["glimmer-vocab-test.cpp"].is_string());

    // Failed ctest leaves cmake/ scratch in place for diagnosis
    let mut failing_runner = FakeWorkerRunner::new();
    failing_runner.fail_on_ctest = true;
    let failed_out = dir.path().join("api-worker-failed");
    assert!(build_worker::build(&base, &failed_out, false, &failing_runner).is_err());
    assert!(failed_out.join("cmake").is_dir());

    // Legacy pre-macOS base manifest (no platform/backend/macos_deployment_target) reads as linux-x64 cpu
    let linux_env = FakeBaseEnv::new("linux-x64", ".so");
    let linux_base = dir.path().join("linux-base");
    build_base::build_with(
        &BaseBuildOptions {
            out: linux_base.clone(),
            revision: TESTED_LLAMA_TAG.to_owned(),
            repository: "https://example.invalid/llama.cpp.git".to_owned(),
            cuda_redistributables: false,
            host: Some("linux-x64".to_owned()),
            ..Default::default()
        },
        &linux_env,
    )
    .unwrap();
    let mut legacy_manifest = bundle::read_manifest(&linux_base.join(MANIFEST_NAME)).unwrap();
    for field in ["platform", "backend", "macos_deployment_target"] {
        legacy_manifest.as_object_mut().unwrap().remove(field);
    }
    fs::write(
        linux_base.join(MANIFEST_NAME),
        serde_json::to_string_pretty(&legacy_manifest).unwrap(),
    )
    .unwrap();
    let legacy_runner = FakeWorkerRunner::new();
    let legacy_out = dir.path().join("legacy-worker");
    let legacy_built =
        build_worker::build(&linux_base, &legacy_out, false, &legacy_runner).unwrap();
    assert!(
        !legacy_runner
            .configured_args()
            .iter()
            .any(|o| o.contains("OSX"))
    );
    assert_eq!(legacy_built["platform"], "linux-x64");
    assert_eq!(legacy_built["backend"], "cpu");
    assert!(legacy_built["macos_deployment_target"].is_null());
}

#[test]
fn build_worker_require_layer_range_base_checks() {
    let dir = tempdir().unwrap();
    let native_dir = dir.path().join("native");
    let patch_path = snapshot_patch_path(&native_dir);
    assert_eq!(
        patch_path,
        native_dir.join("patches").join(SNAPSHOT_PATCH_NAME)
    );
    fs::create_dir_all(patch_path.parent().unwrap()).unwrap();
    fs::write(&patch_path, b"diff --git a/src/models/gemma4.cpp\n").unwrap();
    let expected = bundle::digest(&patch_path).unwrap();

    // Exact single patch match succeeds and returns expected SHA-256
    let exact = json!({
        "patches": {
            SNAPSHOT_PATCH_NAME: expected,
        }
    });
    assert_eq!(
        require_layer_range_base(&exact, &patch_path).unwrap(),
        expected
    );

    // Missing `patches` rejected
    let missing = json!({});
    let err = require_layer_range_base(&missing, &patch_path).unwrap_err();
    assert!(
        err.to_string().contains(SNAPSHOT_PATCH_NAME) && err.to_string().contains(&expected),
        "err={err}"
    );

    // Non-object `patches` rejected
    for bad in [json!({"patches": null}), json!({"patches": []})] {
        let err = require_layer_range_base(&bad, &patch_path).unwrap_err();
        assert!(err.to_string().contains(SNAPSHOT_PATCH_NAME), "err={err}");
    }

    // Wrong hash rejected
    let wrong_hash = json!({
        "patches": {
            SNAPSHOT_PATCH_NAME: "0".repeat(64),
        }
    });
    let err = require_layer_range_base(&wrong_hash, &patch_path).unwrap_err();
    assert!(err.to_string().contains(SNAPSHOT_PATCH_NAME), "err={err}");

    // Extra patch rejected even when layer-range hash matches
    let extra = json!({
        "patches": {
            SNAPSHOT_PATCH_NAME: expected,
            "extra.patch": "1".repeat(64),
        }
    });
    let err = require_layer_range_base(&extra, &patch_path).unwrap_err();
    assert!(
        err.to_string()
            .contains("patches other than the layer range"),
        "err={err}"
    );

    // Missing patch file on disk fails
    assert!(require_layer_range_base(&exact, &dir.path().join("missing.patch")).is_err());
}

#[cfg(unix)]
#[test]
fn build_worker_snapshot_from_source_contracts() {
    let dir = tempdir().unwrap();
    let native_dir = default_source_dir().unwrap();
    let patch_path = snapshot_patch_path(&native_dir);
    let patch_sha = bundle::digest(&patch_path).unwrap();

    // Build a patched Linux CUDA base runtime with CUDA redistributables
    let cuda_libs = dir.path().join("fake-cuda");
    fs::create_dir(&cuda_libs).unwrap();
    let cudart = cuda_libs.join("libcudart.so.13.0.1");
    let cublas = cuda_libs.join("libcublas.so.13.0.1");
    let cublas_lt = cuda_libs.join("libcublasLt.so.13.0.1");
    fs::write(&cudart, b"cudart").unwrap();
    fs::write(&cublas, b"cublas").unwrap();
    fs::write(&cublas_lt, b"cublasLt").unwrap();

    let cuda_env = FakeBaseEnv::new("linux-x64", ".so");
    {
        let mut ldd = cuda_env.ldd_map.lock().unwrap();
        ldd.insert("libcudart.so.13".to_owned(), cudart);
        ldd.insert("libcublas.so.13".to_owned(), cublas);
        ldd.insert("libcublasLt.so.13".to_owned(), cublas_lt);
    }
    let base = dir.path().join("base-split");
    build_base::build_with(
        &BaseBuildOptions {
            out: base.clone(),
            revision: TESTED_LLAMA_TAG.to_owned(),
            repository: "https://example.invalid/llama.cpp.git".to_owned(),
            cuda: true,
            cuda_architectures: Some(RELEASE_CUDA_ARCHITECTURES.to_owned()),
            native: Some(false),
            cuda_redistributables: true,
            patches: vec![patch_path.clone()],
            host: Some("linux-x64".to_owned()),
            ..Default::default()
        },
        &cuda_env,
    )
    .unwrap();

    let runner = FakeWorkerRunner::new();
    let output = dir.path().join("snapshot-worker");
    let manifest = build_snapshot_from_source(&base, &output, &native_dir, &runner).unwrap();

    // Verify exact cmake invocations (configure + --target sidepull-snapshot-worker -j 4, NO ctest)
    let calls = runner.calls();
    assert_eq!(calls.len(), 2, "calls={calls:?}");
    assert!(
        !calls.iter().any(|(program, _)| program == "ctest"),
        "snapshot build must not run ctest"
    );
    let resolved_base = base.canonicalize().unwrap();
    let resolved_output = output.canonicalize().unwrap();
    let expected_cmake_dir = resolved_output.join("cmake");
    assert_eq!(
        calls[0],
        (
            "cmake".to_owned(),
            vec![
                "-S".to_owned(),
                native_dir.display().to_string(),
                "-B".to_owned(),
                expected_cmake_dir.display().to_string(),
                format!("-DLLAMA_SOURCE={}", resolved_base.join("headers").display()),
                format!("-DLLAMA_BUILD={}", resolved_base.join("runtime").display()),
                "-DCMAKE_BUILD_TYPE=Release".to_owned(),
            ],
        )
    );
    assert_eq!(
        calls[1],
        (
            "cmake".to_owned(),
            vec![
                "--build".to_owned(),
                expected_cmake_dir.display().to_string(),
                "--target".to_owned(),
                SNAPSHOT_BINARY_NAME.to_owned(),
                "-j".to_owned(),
                "4".to_owned(),
            ],
        )
    );

    // Scratch removed, binary and runtime staged with symlinks, bundle verifies & packs cleanly
    assert!(
        !output.join("cmake").exists(),
        "cmake scratch must be removed"
    );
    assert_eq!(
        SNAPSHOT_EXECUTABLE_RELATIVE,
        "build/sidepull-snapshot-worker"
    );
    assert_eq!(
        fs::read(output.join(SNAPSHOT_EXECUTABLE_RELATIVE)).unwrap(),
        b"sidepull-snapshot-worker-binary"
    );
    assert!(!output.join("build/unridden-snapshot-worker").exists());
    assert!(
        fs::symlink_metadata(output.join(RUNTIME_RELATIVE).join("libggml-cuda.so"))
            .unwrap()
            .file_type()
            .is_symlink()
    );
    let verified = bundle::verify(&output).unwrap();
    assert_eq!(verified, manifest);
    let archive = dir.path().join("snapshot.tar.gz");
    bundle::pack(&output, &archive).unwrap();
    let unpacked = dir.path().join("snapshot-unpacked");
    bundle::unpack(&archive, &unpacked).unwrap();
    assert!(unpacked.join(SNAPSHOT_EXECUTABLE_RELATIVE).is_file());

    // Exact top-level keys matching `unridden/api/native/snapshots/build.py`
    let keys: Vec<&str> = manifest
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(
        keys,
        vec![
            "schema_version",
            "llama_revision",
            "llama_ref",
            "tested_llama_tag",
            "tested_llama_revision",
            "tested_revision",
            "base_build_json_sha256",
            "patches",
            "cuda",
            "cuda_architectures",
            "cuda_redistributables",
            "executable",
            "runtime_dir",
            "runtime_sha256",
            "runtime_bundle_sha256",
            "source_sha256",
            "helper_sha256",
            "executable_sha256",
            "runtime_config",
            "protocol",
            "profile",
            "profiles",
            "callbacks_enabled",
            "generated_tokens",
            "execution_mode",
        ]
    );

    // Every manifest value matches `snapshots/mod.rs` + `snapshots/build.py`
    assert_eq!(manifest["schema_version"], MANIFEST_SCHEMA_VERSION);
    assert_eq!(manifest["llama_revision"], TESTED_LLAMA_REVISION);
    assert_eq!(manifest["llama_ref"], TESTED_LLAMA_TAG);
    assert_eq!(manifest["tested_llama_tag"], TESTED_LLAMA_TAG);
    assert_eq!(manifest["tested_llama_revision"], TESTED_LLAMA_REVISION);
    assert_eq!(manifest["tested_revision"], true);
    assert_eq!(
        manifest["base_build_json_sha256"],
        bundle::digest(&base.join(MANIFEST_NAME)).unwrap()
    );
    assert_eq!(manifest["patches"], json!({SNAPSHOT_PATCH_NAME: patch_sha}));
    assert_eq!(manifest["cuda"], true);
    assert_eq!(manifest["cuda_architectures"], RELEASE_CUDA_ARCHITECTURES);
    assert_eq!(
        manifest["cuda_redistributables"],
        json!(["libcublas.so.13", "libcublasLt.so.13", "libcudart.so.13"])
    );
    assert_eq!(manifest["executable"], SNAPSHOT_EXECUTABLE_RELATIVE);
    assert_eq!(manifest["runtime_dir"], RUNTIME_RELATIVE);
    assert_eq!(
        manifest["executable_sha256"],
        bundle::digest(&output.join(SNAPSHOT_EXECUTABLE_RELATIVE)).unwrap()
    );
    assert_eq!(manifest["protocol"], SNAPSHOT_PROTOCOL);
    assert_eq!(manifest["profile"], SNAPSHOT_PROFILE);
    assert_eq!(
        manifest["profiles"],
        json!({
            SNAPSHOT_PROFILE: "split18-30",
            SNAPSHOT_FULL_PROFILE: "full",
        })
    );
    assert_eq!(manifest["callbacks_enabled"], false);
    assert_eq!(manifest["generated_tokens"], 0);
    assert_eq!(manifest["execution_mode"], "split18-30");
    assert_eq!(
        manifest["runtime_config"],
        json!({
            "context": 2048,
            "batch": 256,
            "ubatch": 256,
            "threads": sidepull::NativeConfig::DEFAULT_THREADS,
            "attention": "causal",
            "swa_full": true,
            "cuda_fusion": true,
            "cuda_graphs": true,
            "layer_ranges": {"lower": [0, 18], "upper": [18, 30]},
            "profile_layer_ranges": {
                SNAPSHOT_PROFILE: {"lower": [0, 18], "upper": [18, 30]},
                SNAPSHOT_FULL_PROFILE: {"lower": [0, -1]},
            },
        })
    );

    // `source_sha256` records deterministic Rust builder provenance (`build_worker.rs`)
    // plus the 4 native snapshot C++/CMake/patch inputs, with no `.py` file required.
    let src_hashes = manifest["source_sha256"].as_object().unwrap();
    let src_keys: Vec<&str> = src_hashes.keys().map(String::as_str).collect();
    assert_eq!(
        src_keys,
        vec![
            "CMakeLists.txt",
            "worker-utils.h",
            "snapshot-worker.cpp",
            BUILDER_SOURCE_KEY,
            SNAPSHOT_PATCH_NAME,
        ]
    );
    assert_eq!(
        src_hashes["CMakeLists.txt"],
        bundle::digest(&native_dir.join("CMakeLists.txt")).unwrap()
    );
    assert_eq!(
        src_hashes["worker-utils.h"],
        bundle::digest(&native_dir.join("worker-utils.h")).unwrap()
    );
    assert_eq!(
        src_hashes["snapshot-worker.cpp"],
        bundle::digest(&native_dir.join("snapshots/snapshot-worker.cpp")).unwrap()
    );
    let expected_builder_sha = builder_source_sha256();
    assert_eq!(
        expected_builder_sha,
        bundle::digest(&Path::new(env!("CARGO_MANIFEST_DIR")).join("rust/src/build_worker.rs"))
            .unwrap()
    );
    assert_eq!(src_hashes[BUILDER_SOURCE_KEY], expected_builder_sha);
    assert!(src_hashes.get("build.py").is_none());
    assert_eq!(src_hashes[SNAPSHOT_PATCH_NAME], patch_sha);
    assert!(manifest["helper_sha256"]["sha256.c"].is_string());
    assert!(manifest["helper_sha256"]["sha256.h"].is_string());

    // No machine-local base path in written `build.json`
    let serialized = fs::read_to_string(output.join(MANIFEST_NAME)).unwrap();
    assert!(
        !serialized.contains(&base.display().to_string())
            && !serialized.contains(&resolved_base.display().to_string()),
        "manifest must not leak machine-local base path"
    );

    // Refuses existing output before invoking cmake
    let no_call_runner = FakeWorkerRunner::new();
    let existing_err =
        build_snapshot_from_source(&base, &output, &native_dir, &no_call_runner).unwrap_err();
    assert!(
        existing_err.to_string().contains("Build output exists"),
        "err={existing_err}"
    );
    assert!(no_call_runner.calls().is_empty());

    // Refuses unpatched base before invoking cmake or creating output
    let unpatched_env = FakeBaseEnv::new("linux-x64", ".so");
    let unpatched_base = dir.path().join("base-unpatched");
    build_base::build_with(
        &BaseBuildOptions {
            out: unpatched_base.clone(),
            revision: TESTED_LLAMA_TAG.to_owned(),
            repository: "https://example.invalid/llama.cpp.git".to_owned(),
            cuda_redistributables: false,
            host: Some("linux-x64".to_owned()),
            ..Default::default()
        },
        &unpatched_env,
    )
    .unwrap();
    let unpatched_out = dir.path().join("snapshot-unpatched");
    let unpatched_err = build_snapshot_from_source(
        &unpatched_base,
        &unpatched_out,
        &native_dir,
        &no_call_runner,
    )
    .unwrap_err();
    assert!(
        unpatched_err.to_string().contains(SNAPSHOT_PATCH_NAME),
        "err={unpatched_err}"
    );
    assert!(no_call_runner.calls().is_empty());
    assert!(!unpatched_out.exists());

    // Failed cmake --build leaves cmake/ scratch in place for diagnosis
    let mut failing_runner = FakeWorkerRunner::new();
    failing_runner.fail_on_build = true;
    let failed_out = dir.path().join("snapshot-failed");
    assert!(build_snapshot_from_source(&base, &failed_out, &native_dir, &failing_runner).is_err());
    assert!(failed_out.join("cmake").is_dir());

    // CLI error path returns exit code 2 with `error: ...` on stderr
    let cli_err = Command::new(sidepull_bin())
        .args(["worker", "build-snapshot", "--base"])
        .arg(&unpatched_base)
        .arg("--output")
        .arg(&unpatched_out)
        .output()
        .unwrap();
    assert_eq!(cli_err.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&cli_err.stderr);
    assert!(
        stderr.starts_with("error:") && stderr.contains(SNAPSHOT_PATCH_NAME),
        "stderr={stderr}"
    );
}

#[test]
fn build_base_pure_helpers_jobs_host_ref_libraries_configure_and_cuda_redist() {
    // backend_libraries
    assert_eq!(
        backend_libraries("cpu"),
        vec!["llama", "llama-common", "ggml", "ggml-base", "ggml-cpu"]
    );
    assert_eq!(
        backend_libraries("cuda"),
        vec![
            "llama",
            "llama-common",
            "ggml",
            "ggml-base",
            "ggml-cpu",
            "ggml-cuda"
        ]
    );
    assert_eq!(
        backend_libraries("metal"),
        vec![
            "llama",
            "llama-common",
            "ggml",
            "ggml-base",
            "ggml-cpu",
            "ggml-metal",
            "ggml-blas"
        ]
    );

    // check_backend_host refusals
    assert!(check_backend_host("metal", "macos-arm64").is_ok());
    assert!(
        check_backend_host("metal", "linux-x64")
            .unwrap_err()
            .to_string()
            .contains("Apple Silicon macOS")
    );
    assert!(
        check_backend_host("metal", "macos-x64")
            .unwrap_err()
            .to_string()
            .contains("this machine is macos-x64")
    );
    assert!(
        check_backend_host("cuda", "macos-arm64")
            .unwrap_err()
            .to_string()
            .contains("does not build on macOS")
    );
    assert!(check_backend_host("cuda", "linux-x64").is_ok());
    assert!(check_backend_host("cpu", "linux-x64").is_ok());

    // check_tested_ref
    assert!(!check_tested_ref(UPSTREAM_LLAMA_REVISION, UPSTREAM_LLAMA_REVISION).unwrap());
    assert!(!check_tested_ref(UPSTREAM_LLAMA_TAG, UPSTREAM_LLAMA_REVISION).unwrap());
    assert!(check_tested_ref(TESTED_LLAMA_TAG, TESTED_LLAMA_REVISION).unwrap());
    for bad_ref in [
        UPSTREAM_LLAMA_TAG,
        UPSTREAM_LLAMA_REVISION,
        TESTED_LLAMA_REVISION,
        TESTED_LLAMA_TAG,
        &"a".repeat(40),
    ] {
        let err = check_tested_ref(bad_ref, &"0".repeat(40)).unwrap_err();
        assert!(
            err.to_string().contains("resolves to"),
            "ref={bad_ref} err={err}"
        );
    }

    // configure_options for cpu, cuda, metal
    let cpu_flags = configure_options(&ConfigureOptions {
        cuda: false,
        cuda_architectures: None,
        native: true,
        metal: false,
        macos_deployment_target: None,
    });
    assert!(cpu_flags.contains(&"-DGGML_CUDA=OFF".to_owned()));
    assert!(cpu_flags.contains(&"-DCMAKE_INSTALL_RPATH=$ORIGIN".to_owned()));
    assert!(!cpu_flags.contains(&"-DGGML_NATIVE=OFF".to_owned()));
    assert!(
        !cpu_flags
            .iter()
            .any(|o| o.contains("METAL") || o.contains("OSX"))
    );

    let cuda_flags = configure_options(&ConfigureOptions {
        cuda: true,
        cuda_architectures: Some(RELEASE_CUDA_ARCHITECTURES),
        native: false,
        metal: false,
        macos_deployment_target: None,
    });
    assert!(cuda_flags.contains(&"-DGGML_CUDA=ON".to_owned()));
    assert!(cuda_flags.contains(&"-DGGML_CUDA_NCCL=OFF".to_owned()));
    assert!(cuda_flags.contains(&"-DGGML_NATIVE=OFF".to_owned()));
    assert!(cuda_flags.contains(&format!(
        "-DCMAKE_CUDA_ARCHITECTURES={RELEASE_CUDA_ARCHITECTURES}"
    )));

    let metal_flags = configure_options(&ConfigureOptions {
        cuda: false,
        cuda_architectures: None,
        native: false,
        metal: true,
        macos_deployment_target: Some("14.0"),
    });
    assert!(!metal_flags.iter().any(|o| o.contains("$ORIGIN")));
    for expected in [
        "-DGGML_METAL=ON",
        "-DGGML_METAL_EMBED_LIBRARY=ON",
        "-DGGML_BLAS=ON",
        "-DGGML_BLAS_VENDOR=Apple",
        "-DGGML_OPENMP=OFF",
        "-DGGML_NATIVE=OFF",
        "-DGGML_CUDA=OFF",
        "-DCMAKE_OSX_ARCHITECTURES=arm64",
        "-DCMAKE_OSX_DEPLOYMENT_TARGET=14.0",
    ] {
        assert!(
            metal_flags.contains(&expected.to_owned()),
            "missing {expected}"
        );
    }

    // parse_ldd_output + match_cuda_redistributables (never matches libcuda.so.1)
    let ldd = "\
\tlinux-vdso.so.1 (0x00007fff)\n\
\tlibcudart.so.13 => /usr/local/cuda/lib64/libcudart.so.13.0.1 (0x0001)\n\
\tlibcublas.so.13 => /usr/local/cuda/lib64/libcublas.so.13.0.1 (0x0002)\n\
\tlibcublasLt.so.13 => /usr/local/cuda/lib64/libcublasLt.so.13.0.1 (0x0003)\n\
\tlibcuda.so.1 => /usr/lib/x86_64-linux-gnu/libcuda.so.1 (0x0004)\n";
    let linked = parse_ldd_output(ldd);
    let matched = match_cuda_redistributables("libggml-cuda.so", &linked).unwrap();
    let names: Vec<&str> = matched.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names,
        vec!["libcudart.so.13", "libcublas.so.13", "libcublasLt.so.13"]
    );

    // Missing or duplicate CUDA redistributable fails
    let mut missing = linked.clone();
    missing.remove("libcublas.so.13");
    assert!(match_cuda_redistributables("libggml-cuda.so", &missing).is_err());
    let mut duplicate = linked;
    duplicate.insert("libcudart.so.12".to_owned(), PathBuf::from("/tmp/x"));
    assert!(match_cuda_redistributables("libggml-cuda.so", &duplicate).is_err());

    // parse_otool_output
    let otool = "\
/tmp/libggml.0.24.0.dylib:\n\
\t@rpath/libggml.0.dylib (compatibility version 0.0.0, current 0.24.0)\n\
\t@rpath/libggml-base.0.dylib (compatibility version 0.0.0)\n\
\t/usr/lib/libc++.1.dylib (compatibility version 1.0.0)\n";
    assert_eq!(
        parse_otool_output(otool),
        vec![
            "@rpath/libggml.0.dylib",
            "@rpath/libggml-base.0.dylib",
            "/usr/lib/libc++.1.dylib",
        ]
    );
}

#[test]
fn build_base_safe_header_extraction_rejects_traversal_and_missing_files() {
    let dir = tempdir().unwrap();

    // Valid tar with pax_global_header + include/llama.h + vendor sha256 helper
    let valid_tar = make_headers_tar(true, Some("vendor/hash/sha256"));
    let ok_dir = dir.path().join("ok");
    export_headers_from_tar(&valid_tar, &ok_dir).unwrap();
    assert!(ok_dir.join("include/llama.h").is_file());
    assert!(ok_dir.join("vendor/hash/sha256/sha256.c").is_file());

    // Rejects `..` path traversal
    let traversal = raw_tar_bytes("../escape.txt", b'0', None);
    let trav_dir = dir.path().join("trav");
    let err = export_headers_from_tar(&traversal, &trav_dir).unwrap_err();
    assert!(err.to_string().contains("escapes"), "err={err}");
    assert!(!dir.path().join("escape.txt").exists());

    // Rejects absolute path
    let abs = raw_tar_bytes("/tmp/abs-escape.txt", b'0', None);
    let err = export_headers_from_tar(&abs, &dir.path().join("abs")).unwrap_err();
    assert!(err.to_string().contains("absolute"), "err={err}");

    // Rejects escaping symlink
    let sym = raw_tar_bytes("include/bad", b'2', Some("../../outside"));
    let err = export_headers_from_tar(&sym, &dir.path().join("sym")).unwrap_err();
    assert!(err.to_string().contains("escapes"), "err={err}");

    // Rejects missing include/llama.h
    let no_header = make_headers_tar(false, Some("vendor/hash/sha256"));
    let err = export_headers_from_tar(&no_header, &dir.path().join("no-h")).unwrap_err();
    assert!(err.to_string().contains("include/llama.h"), "err={err}");

    // Rejects missing sha256 helper
    let no_sha = make_headers_tar(true, None);
    let err = export_headers_from_tar(&no_sha, &dir.path().join("no-sha")).unwrap_err();
    assert!(err.to_string().contains("sha256 helper"), "err={err}");
}

#[cfg(unix)]
#[test]
fn build_base_end_to_end_jobs_cap_host_refusal_cuda_redist_and_macos_deps() {
    let dir = tempdir().unwrap();

    // --jobs cap 1..=4
    let env = FakeBaseEnv::new("linux-x64", ".so");
    for bad_jobs in [0usize, MAX_JOBS + 1, 16] {
        let err = build_base::build_with(
            &BaseBuildOptions {
                out: dir.path().join(format!("bad-jobs-{bad_jobs}")),
                jobs: bad_jobs,
                host: Some("linux-x64".to_owned()),
                ..Default::default()
            },
            &env,
        )
        .unwrap_err();
        assert!(err.to_string().contains("--jobs"), "err={err}");
    }

    // Host mismatch refuses BEFORE fetch
    let mut no_fetch = FakeBaseEnv::new("linux-x64", ".so");
    no_fetch.fail_on_fetch = true;
    let err = build_base::build_with(
        &BaseBuildOptions {
            out: dir.path().join("metal-on-linux"),
            metal: true,
            host: Some("linux-x64".to_owned()),
            ..Default::default()
        },
        &no_fetch,
    )
    .unwrap_err();
    assert!(err.to_string().contains("Apple Silicon"), "err={err}");

    // Both --cuda and --metal refused BEFORE fetch
    let err = build_base::build_with(
        &BaseBuildOptions {
            out: dir.path().join("both"),
            cuda: true,
            metal: true,
            host: Some("linux-x64".to_owned()),
            ..Default::default()
        },
        &no_fetch,
    )
    .unwrap_err();
    assert!(err.to_string().contains("pick one"), "err={err}");

    // Linux CUDA base with staged CUDA redistributables & export using resolved commit
    let cuda_libs = dir.path().join("fake-cuda");
    fs::create_dir(&cuda_libs).unwrap();
    let cudart = cuda_libs.join("libcudart.so.13.0.1");
    let cublas = cuda_libs.join("libcublas.so.13.0.1");
    let cublas_lt = cuda_libs.join("libcublasLt.so.13.0.1");
    fs::write(&cudart, b"cudart").unwrap();
    fs::write(&cublas, b"cublas").unwrap();
    fs::write(&cublas_lt, b"cublasLt").unwrap();

    let cuda_env = FakeBaseEnv::new("linux-x64", ".so");
    {
        let mut ldd = cuda_env.ldd_map.lock().unwrap();
        ldd.insert("libcudart.so.13".to_owned(), cudart);
        ldd.insert("libcublas.so.13".to_owned(), cublas);
        ldd.insert("libcublasLt.so.13".to_owned(), cublas_lt);
    }
    let cuda_out = dir.path().join("cuda-base");
    let manifest = build_base::build_with(
        &BaseBuildOptions {
            out: cuda_out.clone(),
            revision: "moving-branch".to_owned(),
            repository: UPSTREAM_REPOSITORY.to_owned(),
            cuda: true,
            cuda_architectures: Some(RELEASE_CUDA_ARCHITECTURES.to_owned()),
            native: Some(false),
            cuda_redistributables: true,
            jobs: 4,
            host: Some("linux-x64".to_owned()),
            ..Default::default()
        },
        &cuda_env,
    )
    .unwrap();
    assert_eq!(manifest["llama_ref"], "moving-branch");
    assert_eq!(manifest["llama_revision"], TESTED_LLAMA_REVISION);
    assert_eq!(
        cuda_env.archived_ref.lock().unwrap().as_deref(),
        Some(TESTED_LLAMA_REVISION)
    );
    assert_eq!(manifest["cuda"], true);
    assert_eq!(manifest["cuda_architectures"], RELEASE_CUDA_ARCHITECTURES);
    assert_eq!(
        manifest["cuda_redistributables"],
        json!(["libcublas.so.13", "libcublasLt.so.13", "libcudart.so.13"])
    );
    assert!(manifest["runtime_sha256"]["libcudart.so.13"].is_string());
    assert!(cuda_out.join("runtime/bin/libcudart.so.13").is_file());
    assert!(!cuda_out.join("llama.cpp-checkout").exists());

    // macOS external dependency (Homebrew libomp) fails
    let bad_macos = FakeBaseEnv::new("macos-arm64", ".dylib");
    bad_macos.otool_deps.lock().unwrap().insert(
        "libggml-cpu.0.24.0.dylib".to_owned(),
        vec!["/opt/homebrew/opt/libomp/lib/libomp.dylib".to_owned()],
    );
    let err = build_base::build_with(
        &BaseBuildOptions {
            out: dir.path().join("bad-omp"),
            revision: TESTED_LLAMA_TAG.to_owned(),
            metal: true,
            cuda_redistributables: false,
            host: Some("macos-arm64".to_owned()),
            ..Default::default()
        },
        &bad_macos,
    )
    .unwrap_err();
    assert!(
        err.to_string()
            .contains("libomp.dylib, outside the runtime"),
        "err={err}"
    );

    // macOS missing/escaping @rpath dependency fails
    for bad_dep in [
        "@rpath/libggml-vulkan.0.dylib",
        "@rpath/../../../escape/libggml-base.0.dylib",
    ] {
        let escaped = dir.path().join("escape");
        fs::create_dir_all(&escaped).unwrap();
        fs::write(escaped.join("libggml-base.0.dylib"), b"outside").unwrap();
        let bad_rpath = FakeBaseEnv::new("macos-arm64", ".dylib");
        bad_rpath
            .otool_deps
            .lock()
            .unwrap()
            .insert("libggml.0.24.0.dylib".to_owned(), vec![bad_dep.to_owned()]);
        let err = build_base::build_with(
            &BaseBuildOptions {
                out: dir
                    .path()
                    .join(format!("bad-rpath-{}", sha256_bytes(bad_dep.as_bytes()))),
                revision: TESTED_LLAMA_TAG.to_owned(),
                metal: true,
                cuda_redistributables: false,
                host: Some("macos-arm64".to_owned()),
                ..Default::default()
            },
            &bad_rpath,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("which is not in the runtime"),
            "dep={bad_dep} err={err}"
        );
    }

    // Patches (hashed in manifest, duplicate/missing rejected) + --llama-source + --keep-checkout
    let patch_file = dir.path().join("example.patch");
    fs::write(&patch_file, b"--- a/x\n+++ b/x\n").unwrap();
    let existing_clone = dir.path().join("existing-llama");
    fs::create_dir(&existing_clone).unwrap();
    let mut local_env = FakeBaseEnv::new("linux-x64", ".so");
    local_env.fail_on_fetch = true;
    let patched_out = dir.path().join("patched-base");
    let patched_manifest = build_base::build_with(
        &BaseBuildOptions {
            out: patched_out,
            revision: TESTED_LLAMA_TAG.to_owned(),
            llama_source: Some(existing_clone.clone()),
            cuda_redistributables: false,
            patches: vec![patch_file.clone()],
            host: Some("linux-x64".to_owned()),
            ..Default::default()
        },
        &local_env,
    )
    .unwrap();
    assert_eq!(
        patched_manifest["patches"]["example.patch"],
        bundle::digest(&patch_file).unwrap()
    );
    assert_eq!(
        patched_manifest["llama_repository"],
        existing_clone.canonicalize().unwrap().display().to_string()
    );
    assert!(existing_clone.is_dir());

    // Duplicate patch filename refused
    let dup_err = build_base::apply_patches(
        &dir.path().join("no-headers"),
        &[patch_file.clone(), patch_file],
        &local_env,
    )
    .unwrap_err();
    assert!(dup_err.to_string().contains("named twice"), "err={dup_err}");

    // Missing patch file refused
    let missing_patch = build_base::apply_patches(
        &dir.path().join("no-headers"),
        &[dir.path().join("missing.patch")],
        &local_env,
    )
    .unwrap_err();
    assert!(
        missing_patch.to_string().contains("does not exist"),
        "err={missing_patch}"
    );

    // --keep-checkout retains fetched checkout directory
    let keep_env = FakeBaseEnv::new("linux-x64", ".so");
    let keep_out = dir.path().join("keep-base");
    build_base::build_with(
        &BaseBuildOptions {
            out: keep_out.clone(),
            revision: TESTED_LLAMA_TAG.to_owned(),
            cuda_redistributables: false,
            keep_checkout: true,
            host: Some("linux-x64".to_owned()),
            ..Default::default()
        },
        &keep_env,
    )
    .unwrap();
    assert!(keep_out.join("llama.cpp-checkout").is_dir());
}

// ---------------------------------------------------------------------------
// `cache` (evict-cache) tests
// ---------------------------------------------------------------------------

#[test]
fn evict_cache_meminfo_parser_and_linux_eviction() {
    let sample =
        "MemTotal:       32768000 kB\nMemFree:         1024000 kB\nMemAvailable:   16777216 kB\n";
    let gib = cache::parse_meminfo_available_gib(sample);
    assert!((gib - 16.0).abs() < 1e-9, "gib={gib}");
    assert!(cache::parse_meminfo_available_gib("MemTotal: 100 kB\n").is_nan());

    #[cfg(target_os = "linux")]
    {
        let dir = tempdir().unwrap();
        let file = dir.path().join("weights.bin");
        let payload = vec![42u8; 4096];
        fs::write(&file, &payload).unwrap();
        let nested_dir = dir.path().join("nested");
        fs::create_dir(&nested_dir).unwrap();
        let nested_file = nested_dir.join("part.bin");
        fs::write(&nested_file, &payload).unwrap();

        let evicted_bytes = cache::evict(&file).unwrap();
        assert_eq!(evicted_bytes, 4096);

        let missing = dir.path().join("does-not-exist");
        let summary =
            cache::evict_paths(&[file.clone(), nested_dir.clone(), missing.clone()]).unwrap();
        assert_eq!(summary.files, 2);
        assert_eq!(summary.bytes, 8192);
        assert!(summary.before_gib.is_finite());
        assert!(summary.after_gib.is_finite());
        let line = summary.format_line();
        assert!(line.starts_with("evicted 2 files, 0.0 GiB advised; MemAvailable "));

        // CLI invocation prints summary and skips missing path cleanly
        let cli_out = Command::new(sidepull_bin())
            .arg("evict-cache")
            .arg(&file)
            .arg(&missing)
            .output()
            .unwrap();
        assert!(
            cli_out.status.success(),
            "stderr={}",
            String::from_utf8_lossy(&cli_out.stderr)
        );
        let stdout = String::from_utf8_lossy(&cli_out.stdout);
        assert!(
            stdout.contains("evicted 1 files, 0.0 GiB advised; MemAvailable "),
            "stdout={stdout}"
        );
    }
}

// ---------------------------------------------------------------------------
// `sidepull` CLI `--help` smoke checks for all subcommands
// ---------------------------------------------------------------------------

#[test]
fn sidepull_cli_help_smoke_all_subcommands() {
    let bin = sidepull_bin();
    let subcommands: &[&[&str]] = &[
        &["--help"],
        &["run", "--help"],
        &["semif", "--help"],
        &["worker", "--help"],
        &["worker", "fetch", "--help"],
        &["worker", "build", "--help"],
        &["worker", "build-snapshot", "--help"],
        &["worker", "build-base", "--help"],
        &["bundle", "--help"],
        &["bundle", "pack", "--help"],
        &["bundle", "unpack", "--help"],
        &["bundle", "verify", "--help"],
        &["bundle", "info", "--help"],
        &["evict-cache", "--help"],
        &["changelog-notes", "--help"],
        &["fit-calibration", "--help"],
        &["evaluate-gate", "--help"],
        #[cfg(feature = "server")]
        &["serve", "--help"],
        #[cfg(feature = "server")]
        &["gateway", "--help"],
        #[cfg(feature = "server")]
        &["validate", "--help"],
        #[cfg(feature = "server")]
        &["validate", "api-v1", "--help"],
        #[cfg(feature = "server")]
        &["validate", "api-v2", "--help"],
        #[cfg(feature = "server")]
        &["validate", "api-failures", "--help"],
        #[cfg(feature = "server")]
        &["validate", "harness", "--help"],
        #[cfg(feature = "server")]
        &["validate", "harness-automatic", "--help"],
        #[cfg(feature = "server")]
        &["validate", "parity", "--help"],
    ];

    for &args in subcommands {
        let out = Command::new(bin).args(args).output().unwrap();
        assert!(
            out.status.success(),
            "args={args:?} stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let snapshot_help = Command::new(bin)
        .args(["worker", "build-snapshot", "--help"])
        .output()
        .unwrap();
    let snapshot_stdout = String::from_utf8_lossy(&snapshot_help.stdout);
    for flag in ["--base", "--output"] {
        assert!(
            snapshot_stdout.contains(flag),
            "missing {flag} in worker build-snapshot --help"
        );
    }

    #[cfg(feature = "server")]
    {
        let serve_help = Command::new(bin)
            .args(["serve", "--help"])
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&serve_help.stdout);
        for flag in [
            "--host",
            "--port",
            "--log-level",
            "--gateway",
            "--snapshots",
        ] {
            assert!(stdout.contains(flag), "missing {flag} in serve --help");
        }

        // Container ENTRYPOINT passes default --gpu/--host/--port/--model-path before `"$@"`;
        // verify callers can override any of them on the command line (last value wins).
        let override_help = Command::new(bin)
            .args([
                "serve",
                "--gpu",
                "--host",
                "0.0.0.0",
                "--port",
                "8090",
                "--model-path",
                "/models/default.gguf",
                "--gpu",
                "--host",
                "127.0.0.1",
                "--port",
                "9090",
                "--model-path",
                "/models/custom.gguf",
                "--help",
            ])
            .output()
            .unwrap();
        assert!(
            override_help.status.success(),
            "stderr={}",
            String::from_utf8_lossy(&override_help.stderr)
        );
        assert!(String::from_utf8_lossy(&override_help.stdout).contains("--model-path"));
    }
}

#[test]
fn semif_rejects_positional_array_options_and_release_workflow_pins_cuda_archs() {
    // SemIf options must be JSON objects, never positional arrays
    let bad_row = json!({
        "id": "q",
        "state": "x",
        "question": "pick",
        "options": [["a", "first"], ["b", "second"]],
    });
    assert!(import_semif_row(&bad_row).is_err());

    // Mirrors `test_native_build.py::test_release_workflow_sets_cuda_architectures`
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let workflow_name = ".github/workflows/worker-bundles.yml";
    let workflow_path = root.join(workflow_name);
    let workflow = fs::read_to_string(&workflow_path).expect("read worker-bundles.yml");
    let setting = format!("  CUDA_ARCHITECTURES: \"{RELEASE_CUDA_ARCHITECTURES}\"");
    assert!(
        workflow.lines().any(|l| l == setting),
        "worker-bundles.yml missing {setting}"
    );
    let (triggers, bundle) = workflow
        .split_once("\n  bundle:\n")
        .expect("bundle job in worker-bundles.yml");
    let (_, after_include) = bundle
        .split_once("      matrix:\n        include:\n")
        .expect("matrix.include in bundle job");
    let (matrix_block, _) = after_include
        .split_once("\n    steps:\n")
        .expect("steps after matrix.include");
    let entries: Vec<&str> = matrix_block.split("          - kind: ").skip(1).collect();
    for (kind, flavor, cuda) in [
        ("worker", "cuda13", true),
        ("worker", "cuda12", true),
        ("worker", "cpu", false),
        ("snapshot-worker", "cuda13", true),
        ("snapshot-worker", "cuda12", true),
    ] {
        let matched = entries.iter().any(|entry| {
            let mut lines = entry.lines();
            let entry_kind = lines.next().map(str::trim);
            entry_kind == Some(kind)
                && lines.any(|l| l.trim() == format!("flavor: {flavor}"))
                && entry.lines().any(|l| l.trim() == format!("cuda: {cuda}"))
        });
        assert!(
            matched,
            "worker-bundles.yml bundle matrix missing entry kind={kind} flavor={flavor} cuda={cuda}"
        );
    }
    let (_, after_cuda_if) = bundle
        .split_once("if [ \"${{ matrix.cuda }}\" = \"true\" ]; then\n")
        .expect("CUDA condition in bundle job");
    let (cuda_branch, _) = after_cuda_if
        .split_once("\n          fi")
        .expect("closing fi for CUDA condition");
    assert!(
        cuda_branch.contains("args+=(--cuda --cuda-architectures \"${CUDA_ARCHITECTURES}\")"),
        "worker-bundles.yml bundle job must forward CUDA_ARCHITECTURES inside CUDA condition"
    );

    // main must refill the compiler cache whenever a file in its key changes,
    // or the next tag compiles everything.
    let (_, after_paths) = triggers
        .split_once("    paths:\n")
        .expect("push paths in worker-bundles.yml");
    let paths: BTreeSet<&str> = after_paths
        .lines()
        .map_while(|line| line.strip_prefix("      - "))
        .collect();
    let (_, after_sum) = bundle
        .split_once("sha256sum rust/")
        .expect("keyed files in worker-bundles.yml");
    let (keyed_text, _) = after_sum
        .split_once("\n          }")
        .expect("end of keyed files");
    let keyed_text = format!("rust/{keyed_text}");
    let mut keyed: BTreeSet<&str> = keyed_text
        .split_whitespace()
        .filter(|word| *word != "\\")
        .collect();
    for name in &keyed {
        assert!(root.join(name).is_file(), "keyed file {name} is missing");
    }
    for required in [
        "rust/src/build_base.rs",
        "rust/src/build_worker.rs",
        "native/patches/gemma4-layer-range.patch",
    ] {
        assert!(keyed.contains(required), "{required} is not in the key");
    }
    keyed.insert(workflow_name);
    assert_eq!(paths, keyed);
}

#[cfg(unix)]
#[tokio::test]
async fn build_worker_zero_python_sources_and_historical_build_py_manifest_compat() {
    let dir = tempdir().unwrap();

    // 1. Assemble a C++-only native source tree with ZERO `.py` files anywhere inside.
    let real_native = default_source_dir().unwrap();
    let py_free_native = dir.path().join("native-cpp-only");
    fs::create_dir_all(py_free_native.join("snapshots")).unwrap();
    fs::create_dir_all(py_free_native.join("patches")).unwrap();
    for rel in [
        "CMakeLists.txt",
        "worker.cpp",
        "worker-tokenizer.h",
        "worker-utils.h",
        "worker-utils-test.cpp",
        "glimmer-vocab-test.cpp",
        "snapshots/snapshot-worker.cpp",
        "patches/gemma4-layer-range.patch",
    ] {
        fs::copy(real_native.join(rel), py_free_native.join(rel)).unwrap();
    }
    assert!(
        !py_free_native.join("build.py").exists()
            && !py_free_native.join("snapshots/build.py").exists()
    );

    // Build both v1 (regular + check_glimmer) and snapshot bundles from the Python-free source tree.
    let linux_env = FakeBaseEnv::new("linux-x64", ".so");
    let v1_base = dir.path().join("v1-base");
    build_base::build_with(
        &BaseBuildOptions {
            out: v1_base.clone(),
            revision: TESTED_LLAMA_TAG.to_owned(),
            repository: "https://example.invalid/llama.cpp.git".to_owned(),
            cuda_redistributables: false,
            host: Some("linux-x64".to_owned()),
            ..Default::default()
        },
        &linux_env,
    )
    .unwrap();

    let runner = FakeWorkerRunner::new();
    let v1_out = dir.path().join("v1-bundle");
    let v1_manifest =
        build_worker::build_from_source(&py_free_native, &v1_base, &v1_out, true, &runner).unwrap();
    assert_eq!(
        v1_manifest["source_sha256"][BUILDER_SOURCE_KEY],
        builder_source_sha256()
    );
    assert!(v1_manifest["source_sha256"].get("build.py").is_none());
    assert!(v1_manifest["source_sha256"]["glimmer-vocab-test.cpp"].is_string());
    assert_eq!(bundle::verify(&v1_out).unwrap(), v1_manifest);
    fetch::check_bundle(
        &v1_manifest,
        "sidepull-worker-0.8.0-linux-x64-cpu.tar.gz",
        "worker",
        "cpu",
    )
    .unwrap();

    let patch_path = snapshot_patch_path(&py_free_native);
    let snap_env = FakeBaseEnv::new("linux-x64", ".so");
    let snap_base = dir.path().join("snap-base");
    build_base::build_with(
        &BaseBuildOptions {
            out: snap_base.clone(),
            revision: TESTED_LLAMA_TAG.to_owned(),
            repository: "https://example.invalid/llama.cpp.git".to_owned(),
            cuda_redistributables: false,
            patches: vec![patch_path],
            host: Some("linux-x64".to_owned()),
            ..Default::default()
        },
        &snap_env,
    )
    .unwrap();
    let snap_out = dir.path().join("snap-bundle");
    let snap_manifest =
        build_snapshot_from_source(&snap_base, &snap_out, &py_free_native, &runner).unwrap();
    assert_eq!(
        snap_manifest["source_sha256"][BUILDER_SOURCE_KEY],
        builder_source_sha256()
    );
    assert!(snap_manifest["source_sha256"].get("build.py").is_none());
    assert_eq!(bundle::verify(&snap_out).unwrap(), snap_manifest);
    fetch::check_bundle(
        &snap_manifest,
        "sidepull-snapshot-worker-0.8.0-linux-x64-cpu.tar.gz",
        "snapshot-worker",
        "cpu",
    )
    .unwrap();

    // 2. Historical Python-built manifests carrying `source_sha256["build.py"]` AND
    //    new Rust-built manifests carrying `source_sha256["build_worker.rs"]` both verify,
    //    pack/unpack, pass fetch checks, and start `Engine` and `Snapshots` cleanly.
    let historical_sha = sha256_bytes(b"historical-python-build-py");
    for (tag, product, source_key, val) in [
        (
            "historical-build-py",
            "unridden",
            "build.py",
            historical_sha,
        ),
        (
            "legacy-rust",
            "unridden",
            BUILDER_SOURCE_KEY,
            builder_source_sha256(),
        ),
        (
            "rust-build-worker-rs",
            "sidepull",
            BUILDER_SOURCE_KEY,
            builder_source_sha256(),
        ),
    ] {
        let v1_path = format!("build/{product}-worker");
        let snap_path = format!("build/{product}-snapshot-worker");

        // v1 worker manifest compatibility
        let v1_dir = dir.path().join(format!("v1-{tag}"));
        let v1_worker = v1_dir.join(&v1_path);
        fs::create_dir_all(v1_worker.parent().unwrap()).unwrap();
        support::install_fixture_worker(&v1_worker);
        let v1_runtime = v1_dir.join(RUNTIME_RELATIVE);
        fs::create_dir_all(&v1_runtime).unwrap();
        fs::write(v1_runtime.join("libfixture.so"), b"fixture").unwrap();
        let mut checksums = BTreeMap::new();
        checksums.insert(
            "libfixture.so".to_owned(),
            bundle::digest(&v1_runtime.join("libfixture.so")).unwrap(),
        );
        let v1_m = json!({
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "llama_revision": TESTED_LLAMA_REVISION,
            "platform": "linux-x64",
            "backend": "cpu",
            "cuda": false,
            "executable": v1_path,
            "executable_sha256": support::fixture_worker_sha256(),
            "runtime_dir": RUNTIME_RELATIVE,
            "runtime_sha256": checksums,
            "runtime_bundle_sha256": bundle::bundle_digest(&checksums),
            "source_sha256": {
                "CMakeLists.txt": sha256_bytes(b"cmake"),
                source_key: val,
            },
            "execution_mode": "full",
            "generated_tokens": 0,
            "callbacks_enabled": false,
            "prepared_capability": CAPABILITY,
        });
        fs::write(v1_dir.join(MANIFEST_NAME), format!("{v1_m}\n")).unwrap();
        assert_eq!(bundle::verify(&v1_dir).unwrap(), v1_m);
        let archive = dir.path().join(format!("v1-{tag}.tar.gz"));
        bundle::pack(&v1_dir, &archive).unwrap();
        let unpacked = dir.path().join(format!("v1-{tag}-unpacked"));
        bundle::unpack(&archive, &unpacked).unwrap();
        assert_eq!(bundle::verify(&unpacked).unwrap(), v1_m);
        fetch::check_bundle(
            &v1_m,
            &format!("{product}-worker-0.8.0-linux-x64-cpu.tar.gz"),
            "worker",
            "cpu",
        )
        .unwrap();

        let v1_model = dir.path().join(format!("v1-{tag}.gguf"));
        fs::write(&v1_model, GEMMA).unwrap();
        let engine = Engine::start(NativeConfig {
            manifest: unpacked.join(MANIFEST_NAME),
            model: v1_model,
            log: dir.path().join(format!("v1-{tag}.log")),
            ..Default::default()
        })
        .await
        .unwrap();
        assert_eq!(engine.health().unwrap()["status"], "ok");
        #[cfg(target_os = "linux")]
        assert_process_executable(engine.worker_pid().await.unwrap(), &unpacked.join(&v1_path));
        engine.close().await;
        assert_eq!(
            fs::read(unpacked.join(MANIFEST_NAME)).unwrap(),
            format!("{v1_m}\n").as_bytes()
        );

        // Snapshot worker manifest compatibility
        let snap_dir = dir.path().join(format!("snap-{tag}"));
        let snap_worker = snap_dir.join(&snap_path);
        fs::create_dir_all(snap_worker.parent().unwrap()).unwrap();
        support::install_fixture_worker(&snap_worker);
        let snap_runtime = snap_dir.join(RUNTIME_RELATIVE);
        fs::create_dir_all(&snap_runtime).unwrap();
        fs::write(snap_runtime.join("libfixture.so"), b"fixture").unwrap();
        let snap_m = json!({
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "llama_revision": TESTED_LLAMA_REVISION,
            "platform": "linux-x64",
            "backend": "cpu",
            "cuda": false,
            "executable": snap_path,
            "executable_sha256": support::fixture_worker_sha256(),
            "runtime_dir": RUNTIME_RELATIVE,
            "runtime_sha256": checksums,
            "runtime_bundle_sha256": bundle::bundle_digest(&checksums),
            "source_sha256": {
                "CMakeLists.txt": sha256_bytes(b"cmake"),
                source_key: val,
            },
            "protocol": SNAPSHOT_PROTOCOL,
            "profile": SNAPSHOT_PROFILE,
            "profiles": {
                SNAPSHOT_PROFILE: "split18-30",
                SNAPSHOT_FULL_PROFILE: "full",
            },
            "execution_mode": "split18-30",
            "generated_tokens": 0,
            "callbacks_enabled": false,
        });
        fs::write(snap_dir.join(MANIFEST_NAME), format!("{snap_m}\n")).unwrap();
        assert_eq!(bundle::verify(&snap_dir).unwrap(), snap_m);
        let snap_archive = dir.path().join(format!("snap-{tag}.tar.gz"));
        bundle::pack(&snap_dir, &snap_archive).unwrap();
        let snap_unpacked = dir.path().join(format!("snap-{tag}-unpacked"));
        bundle::unpack(&snap_archive, &snap_unpacked).unwrap();
        assert_eq!(bundle::verify(&snap_unpacked).unwrap(), snap_m);
        fetch::check_bundle(
            &snap_m,
            &format!("{product}-snapshot-worker-0.8.0-linux-x64-cpu.tar.gz"),
            "snapshot-worker",
            "cpu",
        )
        .unwrap();

        let snap_model = dir.path().join(format!("snap-{tag}.gguf"));
        fs::write(
            &snap_model,
            json!({
                "mode": "parity",
                "echo_file": dir.path().join(format!("snap-{tag}-echo.jsonl")),
                "resident_file": dir.path().join(format!("snap-{tag}-res.json")),
                "start_counter_file": dir.path().join(format!("snap-{tag}-starts.txt")),
                "control_file": dir.path().join(format!("snap-{tag}-ctrl.json")),
            })
            .to_string(),
        )
        .unwrap();
        let snapshots = Snapshots::start(SnapshotConfig {
            native: NativeConfig {
                manifest: snap_unpacked.join(MANIFEST_NAME),
                model: snap_model,
                log: dir.path().join(format!("snap-{tag}.log")),
                ..Default::default()
            },
            store: dir.path().join(format!("snap-{tag}-store")),
            ..Default::default()
        })
        .await
        .unwrap();
        assert_eq!(snapshots.health().await.unwrap()["status"], "ok");
        #[cfg(target_os = "linux")]
        assert_process_executable(
            snapshots.worker_pid().await.unwrap(),
            &snap_unpacked.join(&snap_path),
        );
        snapshots.close().await;
        assert_eq!(
            fs::read(snap_unpacked.join(MANIFEST_NAME)).unwrap(),
            format!("{snap_m}\n").as_bytes()
        );
    }
}

#[cfg(target_os = "linux")]
fn assert_process_executable(pid: u32, expected: &Path) {
    assert_eq!(
        fs::read_link(format!("/proc/{pid}/exe")).unwrap(),
        expected.canonicalize().unwrap()
    );
    let comm = fs::read_to_string(format!("/proc/{pid}/comm")).unwrap();
    let filename = expected.file_name().unwrap().to_str().unwrap();
    assert_eq!(comm.trim_end(), &filename[..filename.len().min(15)]);
}
