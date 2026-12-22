//! Pure-Rust `/v2` snapshots contract, backend, compiler, profile, schema,
//! native-shape, durable-store, steering, deliberation, and 422 field-precision
//! test suite.
//!
//! Ports all 131 collected pytest cases across the 9 Python snapshot test files:
//! - `unridden/tests/test_snapshots_app.py` (24 cases)
//! - `unridden/tests/test_snapshots_backend.py` (11 cases)
//! - `unridden/tests/test_snapshots_compiler.py` (9 cases)
//! - `unridden/tests/test_snapshots_full_profile.py` (13 cases)
//! - `unridden/tests/test_snapshots_native_shapes.py` (9 cases)
//! - `unridden/tests/test_snapshots_schema.py` (12 cases)
//! - `unridden/tests/test_snapshots_store.py` (18 cases; complemented by unit
//!   tests in `rust/src/snapshots/store.rs`)
//! - HTTP/service-level cases in `unridden/tests/test_snapshots_deliberation.py`
//!   and `unridden/tests/test_snapshots_steering.py`
//! - Plus explicit regression coverage for the 16 `/v2` 422 field-precision
//!   fixes and 4 preserved control-token refusals (`422 unsupported_content`).
//!
//! 100% Python-free, CPU-only, zero hardcoded TCP ports (ephemeral `127.0.0.1:0`).

#![forbid(unsafe_code)]
#![cfg(unix)]

mod support;

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use sidepull::{
    Engine, GEMMA, NativeConfig,
    gate::{GateQuestion, NoulQuestion, OrderedMap},
    router, snapshot_router,
    snapshots::{
        SnapshotConfig, Snapshots,
        deliberation::{
            AUX_BEST_CANDIDATE_ID, ContinuationMode, DeliberationConfig, DeliberationMode,
            run_two_stage_deliberation,
        },
    },
};
use std::{
    collections::BTreeSet,
    fs,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::Arc,
    time::{Duration, Instant},
};
use support::http::{ServerGuard, TestHttpClient};
use tempfile::{TempDir, tempdir};

const TESTED_LLAMA_REVISION: &str = "b29c606e28a01b1bc8c1351026a0fa6e616bf6c4";
const CONTEXT_INSTRUCTION: &str = "The following state is provided as reusable context. Read it carefully. A question or prompt about this state may follow.";

fn sha256_bytes(data: impl AsRef<[u8]>) -> String {
    format!("{:x}", Sha256::digest(data))
}

fn sha256_file(path: &Path) -> String {
    sha256_bytes(fs::read(path).expect("read file for sha256"))
}

fn encode_f32_b64(values: &[f32]) -> String {
    let mut raw = Vec::with_capacity(values.len() * 4);
    for &v in values {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    BASE64_STANDARD.encode(&raw)
}

fn steering_body(width: usize, alpha: f64, scope: &str) -> Value {
    json!({
        "alpha": alpha,
        "scope": scope,
        "vector": {
            "dtype": "f32",
            "shape": [width],
            "base64": encode_f32_b64(&vec![0.01_f32; width]),
        },
    })
}

fn context_body(checkpoints: Value) -> Value {
    json!({
        "input": {"kind": "context", "state": "refund not arrived"},
        "checkpoints": checkpoints,
        "ttl_seconds": 600,
    })
}

fn decision_body(snapshot_id: &str, question_id: &str, completed_blocks: u64) -> Value {
    json!({
        "snapshot": {"id": snapshot_id, "relationship": "followup"},
        "questions": {
            question_id: {
                "type": "choice",
                "instructions": "what to investigate?",
                "criteria": {
                    "new_request": "no refund",
                    "missing_refund": "lost",
                },
            }
        },
        "readout": {"completed_blocks": completed_blocks},
    })
}

fn with_override(mut base: Value, key: &str, val: Value) -> Value {
    base.as_object_mut().unwrap().insert(key.to_owned(), val);
    base
}

fn read_jsonl(path: &Path) -> Vec<Value> {
    if !path.exists() {
        return Vec::new();
    }
    fs::read_to_string(path)
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("valid jsonl line"))
        .collect()
}

fn read_resident_ids(path: &Path) -> BTreeSet<String> {
    if !path.exists() {
        return BTreeSet::new();
    }
    let arr: Vec<String> = serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap();
    arr.into_iter().collect()
}

fn start_count(path: &Path) -> usize {
    if !path.exists() {
        return 0;
    }
    fs::read_to_string(path)
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .count()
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
            "owned snapshot worker pid={pid} should have been reaped"
        );
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pid;
    }
}

struct SnapFixture {
    _dir: TempDir,
    config: SnapshotConfig,
    echo_file: PathBuf,
    resident_file: PathBuf,
    start_counter_file: PathBuf,
    control_file: PathBuf,
}

impl SnapFixture {
    fn new(
        profile: &str,
        mut model_cfg: Value,
        host_bytes: u64,
        profiles_field: Option<Value>,
    ) -> Self {
        let dir = tempdir().unwrap();
        let root = dir.path();
        let worker = root.join("worker");
        support::install_fixture_worker(&worker);

        let echo_file = root.join("echo.jsonl");
        let resident_file = root.join("resident.json");
        let start_counter_file = root.join("starts.log");
        let control_file = root.join("control.json");

        let obj = model_cfg.as_object_mut().expect("model_cfg object");
        obj.entry("mode").or_insert_with(|| json!("parity"));
        obj.entry("echo_file")
            .or_insert_with(|| json!(echo_file.to_string_lossy()));
        obj.entry("resident_file")
            .or_insert_with(|| json!(resident_file.to_string_lossy()));
        obj.entry("start_counter_file")
            .or_insert_with(|| json!(start_counter_file.to_string_lossy()));
        obj.entry("control_file")
            .or_insert_with(|| json!(control_file.to_string_lossy()));

        let model = root.join("model.gguf");
        fs::write(&model, model_cfg.to_string()).unwrap();

        let runtime = root.join("runtime");
        fs::create_dir(&runtime).unwrap();
        let lib = runtime.join("libfixture.so");
        fs::write(&lib, b"runtime").unwrap();
        let checksums = json!({"libfixture.so": sha256_file(&lib)});
        let runtime_sha = sha256_bytes(checksums.to_string());

        let mut manifest = json!({
            "schema_version": 2,
            "llama_revision": TESTED_LLAMA_REVISION,
            "runtime_dir": "runtime",
            "runtime_sha256": checksums,
            "runtime_bundle_sha256": runtime_sha,
            "executable": "worker",
            "executable_sha256": support::fixture_worker_sha256(),
            "protocol": "unridden-snapshot-v1",
            "profile": "split18-30-v1",
            "execution_mode": "split18-30",
            "generated_tokens": 0,
            "callbacks_enabled": false,
        });
        if let Some(profiles) = profiles_field {
            manifest["profiles"] = profiles;
        }
        let manifest_path = root.join("build.json");
        fs::write(&manifest_path, manifest.to_string()).unwrap();

        let config = SnapshotConfig {
            native: NativeConfig {
                manifest: manifest_path,
                worker: Some(worker),
                model,
                startup_timeout: Duration::from_secs(5),
                request_timeout: Duration::from_secs(5),
                log: root.join("worker.log"),
                ..NativeConfig::default()
            },
            store: root.join("snap"),
            host_bytes,
            default_ttl: 3600,
            profile: profile.to_owned(),
            reference: false,
        };

        Self {
            _dir: dir,
            config,
            echo_file,
            resident_file,
            start_counter_file,
            control_file,
        }
    }

    fn split(model_cfg: Value, host_bytes: u64) -> Self {
        Self::new(
            "split18-30-v1",
            model_cfg,
            host_bytes,
            Some(json!({"split18-30-v1": "split18-30", "full-v1": "full"})),
        )
    }

    fn full(model_cfg: Value, host_bytes: u64) -> Self {
        Self::new(
            "full-v1",
            model_cfg,
            host_bytes,
            Some(json!({"split18-30-v1": "split18-30", "full-v1": "full"})),
        )
    }

    fn write_control(&self, val: &Value) {
        fs::write(&self.control_file, val.to_string()).unwrap();
    }

    fn echo_requests(&self) -> Vec<Value> {
        read_jsonl(&self.echo_file)
    }

    fn promote_calls(&self) -> usize {
        self.echo_requests()
            .into_iter()
            .filter(|r| r["type"] == "promote")
            .count()
    }
}

async fn start_v2_http(config: SnapshotConfig) -> (Arc<Snapshots>, ServerGuard, TestHttpClient) {
    let snap = Arc::new(Snapshots::start(config).await.expect("start Snapshots"));
    let srv = ServerGuard::spawn(snapshot_router(None, snap.clone())).await;
    let client = TestHttpClient::tcp(srv.addr());
    (snap, srv, client)
}

fn build_v1_config(root: &Path) -> NativeConfig {
    let v1_dir = root.join("v1");
    fs::create_dir_all(&v1_dir).unwrap();
    let worker = v1_dir.join("worker");
    support::install_fixture_worker(&worker);
    let model = v1_dir.join("model.gguf");
    fs::write(&model, GEMMA).unwrap();
    let runtime = v1_dir.join("runtime");
    fs::create_dir(&runtime).unwrap();
    let lib = runtime.join("libfixture.so");
    fs::write(&lib, b"runtime").unwrap();
    let checksums = json!({"libfixture.so": sha256_file(&lib)});
    let manifest_path = v1_dir.join("build.json");
    fs::write(
        &manifest_path,
        json!({
            "schema_version": 2,
            "llama_revision": TESTED_LLAMA_REVISION,
            "runtime_dir": "runtime",
            "runtime_sha256": checksums,
            "runtime_bundle_sha256": sha256_bytes(checksums.to_string()),
            "executable": "worker",
            "executable_sha256": support::fixture_worker_sha256(),
            "execution_mode": "full",
            "generated_tokens": 0,
            "callbacks_enabled": false,
        })
        .to_string(),
    )
    .unwrap();
    NativeConfig {
        manifest: manifest_path,
        worker: Some(worker),
        model,
        startup_timeout: Duration::from_secs(5),
        request_timeout: Duration::from_secs(5),
        log: v1_dir.join("worker.log"),
        ..NativeConfig::default()
    }
}

// ===========================================================================
// PART 1: unridden/tests/test_snapshots_app.py (24 cases)
// ===========================================================================

#[tokio::test]
async fn app_01_create_returns_two_context_snapshots() {
    let fx = SnapFixture::split(json!({}), 1 << 30);
    let (snap, _srv, mut client) = start_v2_http(fx.config).await;

    let resp = client
        .post_json("/v2/snapshots", &context_body(json!([18, 30])))
        .await;
    assert_eq!(resp.status, 200, "{}", resp.text());
    let body = resp.json();
    assert_eq!(body["usage"], json!({"generated_tokens": 0}));
    let rows = body["snapshots"].as_array().unwrap();
    assert_eq!(rows.len(), 2);
    let s18 = rows.iter().find(|r| r["completed_blocks"] == 18).unwrap();
    let s30 = rows.iter().find(|r| r["completed_blocks"] == 30).unwrap();
    assert_eq!(s18["boundary"], "context");
    assert_eq!(
        s18["capabilities"],
        json!(["continue", "promote", "inspect"])
    );
    assert_eq!(s30["parent"], s18["id"]);
    snap.close().await;
}

#[tokio::test]
async fn app_02_pair_creation_fails_cleanly_when_budget_cannot_hold_parent() {
    let fx = SnapFixture::split(json!({"fixed_bytes": 25}), 80);
    let (snap, _srv, mut client) = start_v2_http(fx.config).await;

    // Pair needs 50 (18) + 50 (30) = 100 > 80.
    let resp = client
        .post_json("/v2/snapshots", &context_body(json!([18, 30])))
        .await;
    assert_eq!(resp.status, 507, "{}", resp.text());
    assert_eq!(resp.json()["error"]["code"], "snapshot_store_full");
    assert!(read_resident_ids(&fx.resident_file).is_empty());
    snap.close().await;
}

#[tokio::test]
async fn app_03_rejected_saved_children_do_not_accumulate_in_worker() {
    // Unpaired 30 with fixed_bytes=20 takes 4 * 20 = 80 bytes; child takes 2 * 20 = 40 bytes.
    // Budget 100 holds parent (80) but cannot hold parent + saved child (120).
    let fx = SnapFixture::split(json!({"fixed_bytes": 20}), 100);
    let (snap, _srv, mut client) = start_v2_http(fx.config).await;

    let created = client
        .post_json("/v2/snapshots", &context_body(json!([30])))
        .await;
    assert_eq!(created.status, 200, "{}", created.text());
    let snap_id = created.json()["snapshots"][0]["id"]
        .as_str()
        .unwrap()
        .to_owned();

    for _ in 0..2 {
        let req = with_override(
            decision_body(&snap_id, "status", 30),
            "save_result_snapshot",
            json!(true),
        );
        let rejected = client.post_json("/v2/decisions", &req).await;
        assert_eq!(rejected.status, 507, "{}", rejected.text());
    }
    let resident = read_resident_ids(&fx.resident_file);
    assert_eq!(resident, BTreeSet::from([snap_id]));
    snap.close().await;
}

#[tokio::test]
async fn app_04_decide_promotes_once_and_reuses() {
    let fx = SnapFixture::split(json!({}), 1 << 30);
    let (snap, _srv, mut client) = start_v2_http(fx.config.clone()).await;

    let created = client
        .post_json("/v2/snapshots", &context_body(json!([18, 30])))
        .await
        .json();
    let snap18 = created["snapshots"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["completed_blocks"] == 18)
        .unwrap()["id"]
        .as_str()
        .unwrap()
        .to_owned();

    let first = client
        .post_json("/v2/decisions", &decision_body(&snap18, "status", 30))
        .await;
    let second = client
        .post_json("/v2/decisions", &decision_body(&snap18, "status", 30))
        .await;

    assert_eq!(first.status, 200, "{}", first.text());
    let body = first.json();
    assert_eq!(body["usage"]["output_tokens"], 0);
    let usage = &body["snapshot_usage"];
    assert_eq!(usage["requested_parent"], snap18);
    assert_eq!(usage["promotion"], "performed");
    assert_ne!(usage["effective_parent"], snap18);
    assert_eq!(usage["profile"], "split18-30-v1");
    assert!(usage["suffix_tokens"].get("status").is_some());

    assert_eq!(second.status, 200);
    assert_eq!(second.json()["snapshot_usage"]["promotion"], "reused");
    assert_eq!(fx.promote_calls(), 1);
    snap.close().await;
}

#[tokio::test]
async fn app_05_durable_promotion_reused_after_fresh_service_and_worker() {
    let fx = SnapFixture::split(json!({}), 1 << 30);
    let (snap1, _srv1, mut client1) = start_v2_http(fx.config.clone()).await;

    let body = with_override(context_body(json!([18])), "persistence", json!("disk"));
    let created = client1.post_json("/v2/snapshots", &body).await;
    assert_eq!(created.status, 200, "{}", created.text());
    let snap18 = created.json()["snapshots"][0]["id"]
        .as_str()
        .unwrap()
        .to_owned();

    let first = client1
        .post_json("/v2/decisions", &decision_body(&snap18, "status", 30))
        .await;
    assert_eq!(first.status, 200, "{}", first.text());
    let first_json = first.json();
    let promoted = first_json["snapshot_usage"]["effective_parent"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_eq!(first_json["snapshot_usage"]["promotion"], "performed");
    assert_eq!(fx.promote_calls(), 1);
    snap1.close().await;

    let disk_ids: BTreeSet<String> = fs::read_dir(&fx.config.store)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(disk_ids, BTreeSet::from([snap18.clone(), promoted.clone()]));

    // Fresh service & worker over the same store directory.
    let (snap2, _srv2, mut client2) = start_v2_http(fx.config.clone()).await;
    let reused = client2
        .post_json("/v2/decisions", &decision_body(&snap18, "status", 30))
        .await;
    assert_eq!(reused.status, 200, "{}", reused.text());
    let reused_usage = &reused.json()["snapshot_usage"];
    assert_eq!(reused_usage["promotion"], "reused");
    assert_eq!(reused_usage["effective_parent"], promoted);
    assert_eq!(fx.promote_calls(), 1);

    let deleted = client2.delete(&format!("/v2/snapshots/{promoted}")).await;
    assert_eq!(deleted.status, 200, "{}", deleted.text());

    let recreated = client2
        .post_json("/v2/decisions", &decision_body(&snap18, "status", 30))
        .await;
    assert_eq!(recreated.status, 200, "{}", recreated.text());
    let fresh_usage = &recreated.json()["snapshot_usage"];
    assert_eq!(fresh_usage["promotion"], "performed");
    assert_ne!(fresh_usage["effective_parent"], promoted);
    assert_eq!(fx.promote_calls(), 2);
    assert_eq!(fs::read_dir(&fx.config.store).unwrap().count(), 2);
    snap2.close().await;
}

#[tokio::test]
async fn app_06_branches_are_isolated_and_parent_is_immutable() {
    let fx = SnapFixture::split(json!({}), 1 << 30);
    let (snap, _srv, mut client) = start_v2_http(fx.config).await;

    let created = client
        .post_json("/v2/snapshots", &context_body(json!([18, 30])))
        .await
        .json();
    let snap30 = created["snapshots"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["completed_blocks"] == 30)
        .unwrap()["id"]
        .as_str()
        .unwrap()
        .to_owned();

    let mut branch_b = decision_body(&snap30, "b", 30);
    branch_b["questions"]["b"]["instructions"] = json!("which carrier delay applies?");
    branch_b["questions"]["b"]["criteria"] = json!({
        "lost_parcel": "tracking stalled",
        "late_delivery": "past estimate",
    });

    let a1 = client
        .post_json("/v2/decisions", &decision_body(&snap30, "a", 30))
        .await;
    let b1 = client.post_json("/v2/decisions", &branch_b).await;
    let a2 = client
        .post_json("/v2/decisions", &decision_body(&snap30, "a", 30))
        .await;
    let meta = client.get(&format!("/v2/snapshots/{snap30}")).await;

    assert_eq!(a1.status, 200);
    assert_eq!(b1.status, 200);
    assert_eq!(a2.status, 200);
    let a1_ans = &a1.json()["answers"]["a"];
    let b1_ans = &b1.json()["answers"]["b"];
    assert_ne!(a1_ans, b1_ans, "branch B must evaluate a distinct suffix");
    assert_eq!(a1_ans, &a2.json()["answers"]["a"]);
    assert_eq!(meta.status, 200);
    assert_eq!(meta.json()["completed_blocks"], 30);
    assert_eq!(meta.json()["boundary"], "context");
    snap.close().await;
}

#[tokio::test]
async fn app_07_to_13_readout_replace_state_eval_rider_delete_models() {
    let fx = SnapFixture::split(json!({}), 1 << 30);
    let (snap, _srv, mut client) = start_v2_http(fx.config).await;

    // Models reports profile and no early head
    let models = client.get("/v2/models").await;
    assert_eq!(models.status, 200);
    let profile = &models.json()["models"][0];
    assert_eq!(profile["profile"], "split18-30-v1");
    assert_eq!(profile["capabilities"]["early_head"], "none");
    assert_eq!(profile["capabilities"]["h18_steering"], true);
    assert_eq!(profile["capabilities"]["readout_blocks"], json!([30]));
    assert_eq!(profile["capabilities"]["generation"], false);

    let created = client
        .post_json("/v2/snapshots", &context_body(json!([18, 30])))
        .await
        .json();
    let snap30 = created["snapshots"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["completed_blocks"] == 30)
        .unwrap()["id"]
        .as_str()
        .unwrap()
        .to_owned();

    // 18 readout refused
    let early = client
        .post_json("/v2/decisions", &decision_body(&snap30, "status", 18))
        .await;
    assert_eq!(early.status, 422);
    assert_eq!(early.json()["error"]["code"], "capability_unavailable");

    // Saved child supports replace_question -> branches from context anchor snap30
    let saved = client
        .post_json(
            "/v2/decisions",
            &with_override(
                decision_body(&snap30, "status", 30),
                "save_result_snapshot",
                json!(true),
            ),
        )
        .await;
    assert_eq!(saved.status, 200, "{}", saved.text());
    let child_id = saved.json()["snapshot_usage"]["child"]["status"]
        .as_str()
        .unwrap()
        .to_owned();
    let replaced = client
        .post_json(
            "/v2/decisions",
            &with_override(
                decision_body(&child_id, "status", 30),
                "snapshot",
                json!({"id": child_id, "relationship": "replace_question"}),
            ),
        )
        .await;
    assert_eq!(replaced.status, 200, "{}", replaced.text());
    assert_eq!(
        replaced.json()["snapshot_usage"]["effective_parent"],
        snap30
    );

    // Readout create has no context parent for replace_question -> 409 followup_unsupported
    let readout_created = client
        .post_json(
            "/v2/snapshots",
            &json!({
                "input": {
                    "kind": "decision",
                    "state": "s",
                    "question": {"type": "noul", "instructions": "urgent?"},
                },
                "checkpoints": [30],
                "ttl_seconds": 600,
            }),
        )
        .await;
    assert_eq!(readout_created.status, 200);
    let ro_snap = &readout_created.json()["snapshots"][0];
    assert_eq!(ro_snap["boundary"], "readout");
    let ro_id = ro_snap["id"].as_str().unwrap().to_owned();
    let bad_replace = client
        .post_json(
            "/v2/decisions",
            &with_override(
                decision_body(&ro_id, "status", 30),
                "snapshot",
                json!({"id": ro_id, "relationship": "replace_question"}),
            ),
        )
        .await;
    assert_eq!(bad_replace.status, 409);
    assert_eq!(bad_replace.json()["error"]["code"], "followup_unsupported");

    // State evaluation returns tagged vectors, top_logits, and saved child
    let state_resp = client
        .post_json(
            "/v2/state-evaluations",
            &json!({
                "snapshot": {"id": snap30, "relationship": "followup"},
                "prompt": "focus on the timeline",
                "readout": {
                    "completed_blocks": 30,
                    "export": ["last_residual", "last_normalized", "top_logits"],
                    "top_logits": 3,
                },
                "save_result_snapshot": true,
            }),
        )
        .await;
    assert_eq!(state_resp.status, 200, "{}", state_resp.text());
    let state_body = state_resp.json();
    assert_eq!(state_body["usage"]["output_tokens"], 0);
    assert_eq!(
        state_body["vectors"]["last_residual"]["representation"],
        "raw_residual_after_block_30"
    );
    assert_eq!(
        state_body["vectors"]["last_normalized"]["representation"],
        "post_final_norm_head_input"
    );
    assert_eq!(state_body["top_logits"].as_array().unwrap().len(), 3);
    assert!(state_body["child"].as_str().is_some());

    // Rider generates from a snapshot; max_tokens > 1024 rejected with 422
    let rider = client
        .post_json(
            "/v2/rider",
            &json!({
                "snapshot": {"id": snap30, "relationship": "followup"},
                "prompt": "draft a reply",
                "max_tokens": 4,
                "top_logits": 1,
            }),
        )
        .await;
    assert_eq!(rider.status, 200, "{}", rider.text());
    let rider_body = rider.json();
    assert_eq!(rider_body["token_ids"], json!([100, 101, 102, 103]));
    assert_eq!(rider_body["stop_reason"], "max_tokens");
    assert_eq!(rider_body["usage"]["output_tokens"], 4);
    assert!(rider_body["reused_prefix_tokens"].as_u64().unwrap() > 0);
    assert_eq!(rider_body["steps"].as_array().unwrap().len(), 4);

    let too_long = client
        .post_json(
            "/v2/rider",
            &json!({
                "snapshot": {"id": snap30, "relationship": "followup"},
                "prompt": "draft a reply",
                "max_tokens": 5000,
            }),
        )
        .await;
    assert_eq!(too_long.status, 422);

    // Unknown snapshot, vectors, delete, then 404
    let missing = client
        .get(&format!("/v2/snapshots/snap_{}", "0".repeat(32)))
        .await;
    assert_eq!(missing.status, 404);
    assert_eq!(missing.json()["error"]["code"], "snapshot_not_found");

    let vecs = client
        .get(&format!(
            "/v2/snapshots/{ro_id}/vectors?which=h30&row_begin=0&row_end=4"
        ))
        .await;
    assert_eq!(vecs.status, 200, "{}", vecs.text());
    assert_eq!(vecs.json()["representation"], "raw_residual_after_block_30");

    let deleted = client.delete(&format!("/v2/snapshots/{ro_id}")).await;
    assert_eq!(deleted.status, 200);
    let gone = client.get(&format!("/v2/snapshots/{ro_id}")).await;
    assert_eq!(gone.status, 404);
    snap.close().await;
}

#[tokio::test]
async fn app_14_15_steering_delivery_wrong_width_and_unsteerable_worker() {
    let fx = SnapFixture::split(json!({}), 1 << 30);
    let (snap, _srv, mut client) = start_v2_http(fx.config.clone()).await;

    let created = client
        .post_json("/v2/snapshots", &context_body(json!([18, 30])))
        .await
        .json();
    let snap18 = created["snapshots"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["completed_blocks"] == 18)
        .unwrap()["id"]
        .as_str()
        .unwrap()
        .to_owned();
    let snap30 = created["snapshots"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["completed_blocks"] == 30)
        .unwrap()["id"]
        .as_str()
        .unwrap()
        .to_owned();

    // Wrong width refused BEFORE planning: snap18 is never promoted.
    let wrong_width = client
        .post_json(
            "/v2/decisions",
            &with_override(
                decision_body(&snap18, "status", 30),
                "steering",
                steering_body(4, 0.5, "last"),
            ),
        )
        .await;
    assert_eq!(wrong_width.status, 422, "{}", wrong_width.text());
    assert_eq!(wrong_width.json()["error"]["code"], "budget_error");
    assert_eq!(fx.promote_calls(), 0);

    // Valid steering on evaluate and state_eval reaches the worker unchanged.
    let steer = steering_body(2816, 0.5, "last");
    let plain = client
        .post_json("/v2/decisions", &decision_body(&snap30, "status", 30))
        .await;
    let steered = client
        .post_json(
            "/v2/decisions",
            &with_override(
                decision_body(&snap30, "status", 30),
                "steering",
                steer.clone(),
            ),
        )
        .await;
    let state = client
        .post_json(
            "/v2/state-evaluations",
            &json!({
                "snapshot": {"id": snap30, "relationship": "followup"},
                "prompt": "focus on the hazard",
                "readout": {"completed_blocks": 30},
                "steering": steer,
            }),
        )
        .await;
    assert_eq!(plain.status, 200);
    assert_eq!(steered.status, 200);
    assert_eq!(state.status, 200);
    assert_eq!(fx.promote_calls(), 0);

    let echoed: Vec<Value> = fx
        .echo_requests()
        .into_iter()
        .filter(|r| matches!(r["type"].as_str(), Some("evaluate" | "state_eval")))
        .collect();
    assert_eq!(echoed.len(), 3);
    assert!(echoed[0]["steering"].is_null());
    assert_eq!(echoed[1]["steering"]["alpha"], 0.5);
    assert_eq!(echoed[1]["steering"]["scope"], "last");
    assert_eq!(echoed[1]["steering"]["vector"]["shape"], json!([2816]));
    assert_eq!(echoed[2]["steering"], echoed[1]["steering"]);
    snap.close().await;

    // Unsteerable worker (`steering_mode: false`) refuses steering and advertises false.
    let legacy_fx = SnapFixture::split(json!({"steering_mode": false}), 1 << 30);
    let (legacy_snap, _lsrv, mut lclient) = start_v2_http(legacy_fx.config).await;
    let lcreated = lclient
        .post_json("/v2/snapshots", &context_body(json!([30])))
        .await
        .json();
    let l30 = lcreated["snapshots"][0]["id"].as_str().unwrap().to_owned();
    let refused = lclient
        .post_json(
            "/v2/decisions",
            &with_override(
                decision_body(&l30, "status", 30),
                "steering",
                steering_body(2816, 0.5, "last"),
            ),
        )
        .await;
    assert_eq!(refused.status, 422);
    assert_eq!(refused.json()["error"]["code"], "capability_unavailable");
    let lmodels = lclient.get("/v2/models").await.json();
    assert_eq!(lmodels["models"][0]["capabilities"]["h18_steering"], false);
    legacy_snap.close().await;
}

#[tokio::test]
async fn app_16_busy_is_rejected_without_partial_work() {
    let gate_dir = tempdir().unwrap();
    let entered = gate_dir.path().join("entered");
    let release = gate_dir.path().join("release");
    let fx = SnapFixture::split(
        json!({
            "gate_entered_file": entered.to_string_lossy(),
            "gate_release_file": release.to_string_lossy(),
        }),
        1 << 30,
    );
    let (snap, srv, mut client) = start_v2_http(fx.config).await;
    let addr = srv.addr();

    let created = client
        .post_json("/v2/snapshots", &context_body(json!([30])))
        .await
        .json();
    let snap30 = created["snapshots"][0]["id"].as_str().unwrap().to_owned();

    let snap30_clone = snap30.clone();
    let first = tokio::spawn(async move {
        let mut c1 = TestHttpClient::tcp(addr);
        c1.post_json("/v2/decisions", &decision_body(&snap30_clone, "status", 30))
            .await
    });

    let deadline = Instant::now() + Duration::from_secs(5);
    while !entered.exists() && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(entered.exists(), "first request did not enter worker gate");

    let second = client
        .post_json("/v2/decisions", &decision_body(&snap30, "other", 30))
        .await;
    assert_eq!(second.status, 429);
    assert_eq!(second.json()["error"]["code"], "busy");

    fs::write(&release, b"go\n").unwrap();
    let first_resp = first.await.unwrap();
    assert_eq!(first_resp.status, 200);
    snap.close().await;
}

#[tokio::test]
async fn app_17_to_20_router_modes_and_cli_config_guards() {
    let dir = tempdir().unwrap();
    let v1_cfg = build_v1_config(dir.path());
    let v1_engine = Arc::new(Engine::start(v1_cfg).await.unwrap());
    let v1_srv = ServerGuard::spawn(router(v1_engine.clone())).await;
    let mut v1_client = TestHttpClient::tcp(v1_srv.addr());

    // v2 routes absent when snapshots disabled
    let absent = v1_client
        .post_json("/v2/snapshots", &context_body(json!([18, 30])))
        .await;
    assert_eq!(absent.status, 404);
    v1_engine.close().await;

    // Snapshots-only mode disables v1 but serves v2 and /health 200
    let fx = SnapFixture::split(json!({}), 1 << 30);
    let (snap, _srv, mut sclient) = start_v2_http(fx.config).await;
    let health = sclient.get("/health").await;
    assert_eq!(health.status, 200);
    assert_eq!(health.json()["status"], "ok");
    let v1_models = sclient.get("/v1/models").await;
    assert_eq!(v1_models.status, 200);
    assert_eq!(v1_models.json(), json!({"models": []}));
    let v1_req = json!({
        "state": "x",
        "questions": {"q": {"type": "noul", "instructions": "urgent?"}},
    });
    let v1_dec = sclient.post_json("/v1/decisions", &v1_req).await;
    let v1_alias = sclient.post_json("/v1/systemone", &v1_req).await;
    assert_eq!(v1_dec.status, 529);
    assert_eq!(v1_dec.json()["error"]["code"], "unavailable");
    assert_eq!(v1_alias.status, 529);
    let v2_ok = sclient
        .post_json("/v2/snapshots", &context_body(json!([30])))
        .await;
    assert_eq!(v2_ok.status, 200);
    snap.close().await;

    // Both v1 and snapshots disabled (`--no-v1` without `--snapshots`) is a config error
    let out = Command::new(env!("CARGO_BIN_EXE_sidepull-server"))
        .arg("--no-v1")
        .stdin(Stdio::null())
        .output()
        .expect("run sidepull-server --no-v1");
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("--snapshots"),
        "expected --snapshots requirement in stderr, got: {stderr}"
    );
}

#[tokio::test]
async fn app_21_dead_worker_restarted_by_next_request_keeps_disk_loses_memory() {
    let fx = SnapFixture::split(json!({}), 1 << 30);
    let (snap, _srv, mut client) = start_v2_http(fx.config.clone()).await;

    let memory = client
        .post_json("/v2/snapshots", &context_body(json!([18, 30])))
        .await
        .json();
    let disk = client
        .post_json(
            "/v2/snapshots",
            &with_override(context_body(json!([18, 30])), "persistence", json!("disk")),
        )
        .await
        .json();
    let memory_30 = memory["snapshots"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["completed_blocks"] == 30)
        .unwrap()["id"]
        .as_str()
        .unwrap()
        .to_owned();
    let disk_30 = disk["snapshots"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["completed_blocks"] == 30)
        .unwrap()["id"]
        .as_str()
        .unwrap()
        .to_owned();

    // Crash the worker via the `crash` question id (worker exits 1).
    let crashed = client
        .post_json("/v2/decisions", &decision_body(&disk_30, "crash", 30))
        .await;
    assert_eq!(crashed.status, 529);

    // Next request restarts worker: memory snapshot is 404, disk snapshot reloads 200.
    let lost = client
        .post_json("/v2/decisions", &decision_body(&memory_30, "status", 30))
        .await;
    assert_eq!(lost.status, 404);
    assert_eq!(lost.json()["error"]["code"], "snapshot_not_found");

    let kept = client
        .post_json("/v2/decisions", &decision_body(&disk_30, "status", 30))
        .await;
    assert_eq!(kept.status, 200, "{}", kept.text());

    let fresh = client
        .post_json("/v2/snapshots", &context_body(json!([30])))
        .await;
    assert_eq!(fresh.status, 200);
    assert_eq!(client.get("/health").await.status, 200);
    assert_eq!(start_count(&fx.start_counter_file), 2);
    snap.close().await;
}

#[tokio::test]
async fn app_22_failed_restart_backs_off() {
    let fx = SnapFixture::split(json!({}), 1 << 30);
    let (snap, _srv, mut client) = start_v2_http(fx.config.clone()).await;

    let created = client
        .post_json("/v2/snapshots", &context_body(json!([30])))
        .await
        .json();
    let snap30 = created["snapshots"][0]["id"].as_str().unwrap().to_owned();

    // Arm startup failure for next launch, then crash the live worker.
    fx.write_control(&json!({"fail_start": true}));
    assert_eq!(
        client
            .post_json("/v2/decisions", &decision_body(&snap30, "crash", 30))
            .await
            .status,
        529
    );

    let first = client
        .post_json("/v2/snapshots", &context_body(json!([30])))
        .await;
    let second = client
        .post_json("/v2/snapshots", &context_body(json!([30])))
        .await;
    assert_eq!(first.status, 529);
    assert_eq!(second.status, 529);
    // 1 initial startup + 1 recovery attempt; second request hit 10s backoff without spawning a 3rd.
    assert_eq!(start_count(&fx.start_counter_file), 2);
    snap.close().await;
}

#[tokio::test]
async fn app_23_restarted_worker_must_match_the_first() {
    let fx = SnapFixture::split(json!({}), 1 << 30);
    let (snap, _srv, mut client) = start_v2_http(fx.config.clone()).await;

    let created = client
        .post_json("/v2/snapshots", &context_body(json!([30])))
        .await
        .json();
    let snap30 = created["snapshots"][0]["id"].as_str().unwrap().to_owned();

    // Change model_name on restart so restarted hello != initial hello (while passing install check).
    fx.write_control(&json!({"hello_override": {"model_name": "different-worker"}}));
    assert_eq!(
        client
            .post_json("/v2/decisions", &decision_body(&snap30, "crash", 30))
            .await
            .status,
        529
    );

    let resp = client
        .post_json("/v2/snapshots", &context_body(json!([30])))
        .await;
    assert_eq!(resp.status, 529);
    assert_eq!(client.get("/health").await.status, 529);
    snap.close().await;
}

#[tokio::test]
async fn app_24_health_starts_recovery_of_a_dead_worker() {
    let fx = SnapFixture::split(json!({}), 1 << 30);
    let (snap, _srv, mut client) = start_v2_http(fx.config.clone()).await;

    let created = client
        .post_json("/v2/snapshots", &context_body(json!([30])))
        .await
        .json();
    let snap30 = created["snapshots"][0]["id"].as_str().unwrap().to_owned();

    assert_eq!(
        client
            .post_json("/v2/decisions", &decision_body(&snap30, "crash", 30))
            .await
            .status,
        529
    );

    let down = client.get("/health").await;
    assert_eq!(down.status, 529);

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut recovered = false;
    while Instant::now() < deadline {
        if client.get("/health").await.status == 200 {
            recovered = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(recovered, "/health did not recover the dead worker in time");
    assert_eq!(start_count(&fx.start_counter_file), 2);
    snap.close().await;
}

// ===========================================================================
// PART 2: unridden/tests/test_snapshots_backend.py (11 cases)
// ===========================================================================

#[tokio::test]
async fn backend_01_02_03_05_handshake_profiles_and_create_round_trip() {
    // 1. split18-30-v1 handshake & create round-trip
    let fx = SnapFixture::split(json!({}), 1 << 30);
    let snap = Snapshots::start(fx.config).await.unwrap();
    assert_eq!(snap.profile()["protocol"], "unridden-snapshot-v1");
    assert_eq!(snap.profile()["profile"], "split18-30-v1");
    assert_eq!(snap.profile()["n_layer"], 30);
    assert_eq!(snap.profile()["split_block"], 18);

    let created = snap.create(context_body(json!([18, 30]))).await.unwrap();
    let blocks: BTreeSet<u64> = created["snapshots"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["completed_blocks"].as_u64().unwrap())
        .collect();
    assert_eq!(blocks, BTreeSet::from([18, 30]));
    snap.close().await;

    // 2. full-v1 starts from a bundle advertising profiles.full-v1
    let full_fx = SnapFixture::full(json!({}), 1 << 30);
    let full_snap = Snapshots::start(full_fx.config).await.unwrap();
    assert_eq!(full_snap.profile()["profile"], "full-v1");
    assert_eq!(full_snap.profile()["n_layer"], 42);
    assert_eq!(
        full_snap.models()["models"][0]["limits"]["checkpoints"],
        json!([42])
    );
    full_snap.close().await;

    // 3. full-v1 is refused by a split-only bundle (no `profiles` map in manifest)
    let split_only = SnapFixture::new("full-v1", json!({}), 1 << 30, None);
    let err = Snapshots::start(split_only.config)
        .await
        .err()
        .expect("split-only bundle must refuse full-v1");
    assert_eq!(err.status, 529);
}

#[tokio::test]
async fn backend_04_request_deadline_covers_worker_that_stops_reading_stdin() {
    let mut fx = SnapFixture::split(json!({"fault": "block_stdin"}), 1 << 30);
    fx.config.native.request_timeout = Duration::from_millis(150);
    let snap = Snapshots::start(fx.config).await.unwrap();
    let pid = snap.worker_pid().await.expect("live worker pid");

    let big_state = "x".repeat(512 * 1024);
    let started = Instant::now();
    let err = snap
        .create(json!({
            "input": {"kind": "context", "state": big_state},
            "checkpoints": [30],
            "ttl_seconds": 60,
        }))
        .await
        .unwrap_err();
    assert_eq!(err.status, 408);
    assert_eq!(err.code, "timeout");
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "request deadline should bound blocked stdin write"
    );
    assert_pid_reaped(pid);
    snap.close().await;
}

#[tokio::test]
async fn backend_06_bad_hello_is_refused_and_reaped() {
    let fx = SnapFixture::split(json!({"hello_override": {"n_layer": 28}}), 1 << 30);
    let err = Snapshots::start(fx.config)
        .await
        .err()
        .expect("bad hello must fail startup");
    assert_eq!(err.status, 500);
    let starts = fs::read_to_string(&fx.start_counter_file).expect("worker recorded pid");
    let pid: u32 = starts
        .lines()
        .next()
        .expect("at least one worker pid")
        .trim()
        .parse()
        .expect("valid pid");
    assert_pid_reaped(pid);
}

#[tokio::test]
async fn backend_07_typed_worker_errors_leave_child_running() {
    let fx = SnapFixture::split(
        json!({"fail_create": "budget", "fault": "eval_execution_error"}),
        1 << 30,
    );
    let snap = Snapshots::start(fx.config.clone()).await.unwrap();
    let initial_pid = snap.worker_pid().await.expect("worker pid");

    // Budget error from worker create keeps child alive
    let budget_err = snap.create(context_body(json!([30]))).await.unwrap_err();
    assert_eq!(budget_err.status, 422);
    assert_eq!(budget_err.code, "budget_error");
    assert_eq!(snap.worker_pid().await, Some(initial_pid));

    // Switch control to allow create, then verify execution_error on evaluate keeps child alive
    let fx2 = SnapFixture::split(json!({"fault": "eval_execution_error"}), 1 << 30);
    let snap2 = Snapshots::start(fx2.config).await.unwrap();
    let pid2 = snap2.worker_pid().await.expect("worker pid");
    let created = snap2.create(context_body(json!([30]))).await.unwrap();
    let snap30 = created["snapshots"][0]["id"].as_str().unwrap().to_owned();
    let exec_err = snap2
        .decide(decision_body(&snap30, "status", 30))
        .await
        .unwrap_err();
    assert_eq!(exec_err.status, 500);
    assert_eq!(exec_err.code, "internal_error");
    assert_eq!(snap2.worker_pid().await, Some(pid2));
    assert!(snap2.health().await.is_ok());

    // Missing snapshot is 404 and leaves child running
    let not_found = snap2
        .metadata(&format!("snap_{}", "1".repeat(32)))
        .await
        .unwrap_err();
    assert_eq!(not_found.status, 404);
    assert_eq!(snap2.worker_pid().await, Some(pid2));
    snap.close().await;
    snap2.close().await;
}

#[tokio::test]
async fn backend_08_09_10_corrupt_badid_hang_reap_child() {
    // Corrupt JSON line
    let fx_corrupt = SnapFixture::split(json!({"fault": "corrupt"}), 1 << 30);
    let snap_c = Snapshots::start(fx_corrupt.config).await.unwrap();
    let pid_c = snap_c.worker_pid().await.unwrap();
    let err_c = snap_c.create(context_body(json!([30]))).await.unwrap_err();
    assert_eq!(err_c.status, 500);
    assert_pid_reaped(pid_c);
    snap_c.close().await;

    // Correlation id mismatch
    let fx_badid = SnapFixture::split(json!({"fault": "bad_id"}), 1 << 30);
    let snap_b = Snapshots::start(fx_badid.config).await.unwrap();
    let pid_b = snap_b.worker_pid().await.unwrap();
    let err_b = snap_b.create(context_body(json!([30]))).await.unwrap_err();
    assert_eq!(err_b.status, 500);
    assert_pid_reaped(pid_b);
    snap_b.close().await;

    // Hang times out and reaps
    let mut fx_hang = SnapFixture::split(json!({"fault": "hang"}), 1 << 30);
    fx_hang.config.native.request_timeout = Duration::from_millis(200);
    let snap_h = Snapshots::start(fx_hang.config).await.unwrap();
    let pid_h = snap_h.worker_pid().await.unwrap();
    let err_h = snap_h.create(context_body(json!([30]))).await.unwrap_err();
    assert_eq!(err_h.status, 408);
    assert_pid_reaped(pid_h);
    snap_h.close().await;
}

#[tokio::test]
async fn backend_11_save_load_drop_roundtrip_serves_store() {
    // Budget 500, fixed_bytes=100 -> unpaired 30 takes 400 bytes; second unpaired 30 forces spill+drop,
    // then evaluating first forces load, then delete triggers drop.
    let fx = SnapFixture::split(json!({"fixed_bytes": 100}), 500);
    let snap = Snapshots::start(fx.config.clone()).await.unwrap();

    let first = snap
        .create(with_override(
            context_body(json!([30])),
            "persistence",
            json!("disk"),
        ))
        .await
        .unwrap()["snapshots"][0]["id"]
        .as_str()
        .unwrap()
        .to_owned();
    let second = snap
        .create(with_override(
            context_body(json!([30])),
            "persistence",
            json!("disk"),
        ))
        .await
        .unwrap()["snapshots"][0]["id"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_eq!(snap.metadata(&first).await.unwrap()["resident"], false);
    assert_eq!(snap.metadata(&second).await.unwrap()["resident"], true);

    let decided = snap
        .decide(decision_body(&first, "status", 30))
        .await
        .unwrap();
    assert_eq!(decided["usage"]["output_tokens"], 0);
    assert_eq!(snap.metadata(&first).await.unwrap()["resident"], true);

    let deleted = snap.delete(&first).await.unwrap();
    assert_eq!(deleted["deleted"], first);
    assert_eq!(deleted["freed_bytes"], 10);

    let ops: Vec<String> = fx
        .echo_requests()
        .into_iter()
        .map(|r| r["type"].as_str().unwrap().to_owned())
        .collect();
    assert!(ops.contains(&"save".to_owned()));
    assert!(ops.contains(&"load".to_owned()));
    assert!(ops.contains(&"drop".to_owned()));
    snap.close().await;
}

// ===========================================================================
// PART 3: unridden/tests/test_snapshots_compiler.py (9 cases)
// ===========================================================================

#[tokio::test]
async fn compiler_01_to_09_exact_prefix_blocks_followups_capacity_and_noul() {
    let fx = SnapFixture::split(json!({}), 1 << 30);
    let snap = Snapshots::start(fx.config.clone()).await.unwrap();

    // 1. Structured state prefix and content_bytes are exact canonical JSON
    let _ = snap
        .create(json!({
            "input": {"kind": "context", "state": {"message": "refund not arrived"}},
            "checkpoints": [30],
            "ttl_seconds": 600,
        }))
        .await
        .unwrap();
    let expected_prefix =
        format!("{CONTEXT_INSTRUCTION}\n\nSTATE:\n{{\"message\":\"refund not arrived\"}}\n\n");
    let req0 = &fx.echo_requests()[0];
    assert_eq!(req0["type"], "create");
    assert_eq!(req0["messages"][0]["content"], expected_prefix);
    assert_eq!(req0["answer_prefix"], "");
    assert!(req0["labels"].is_null());
    assert_eq!(req0["freeze"]["kind"], "context");
    assert_eq!(req0["freeze"]["content_bytes"], expected_prefix.len());

    // 2. Context create freezes only the state prefix
    let ctx_str = snap
        .create(json!({
            "input": {"kind": "context", "state": "s"},
            "checkpoints": [30],
            "ttl_seconds": 600,
        }))
        .await
        .unwrap();
    let ctx_id = ctx_str["snapshots"][0]["id"].as_str().unwrap().to_owned();
    let s_prefix = format!("{CONTEXT_INSTRUCTION}\n\nSTATE:\ns\n\n");
    let req1 = &fx.echo_requests()[1];
    assert_eq!(req1["messages"][0]["content"], s_prefix);
    assert_eq!(req1["freeze"]["content_bytes"], s_prefix.len());

    // 3. Decision create appends v1 question block
    let dec_create = snap
        .create(json!({
            "input": {
                "kind": "decision",
                "state": "s",
                "question": {
                    "type": "choice",
                    "instructions": "What should the team investigate?",
                    "criteria": {
                        "new_request": "no refund yet",
                        "missing_refund": "refund lost",
                    },
                },
            },
            "checkpoints": [30],
            "ttl_seconds": 600,
        }))
        .await
        .unwrap();
    let ro_id = dec_create["snapshots"][0]["id"]
        .as_str()
        .unwrap()
        .to_owned();
    let req2 = &fx.echo_requests()[2];
    assert_eq!(req2["answer_prefix"], "Answer:\n");
    assert_eq!(req2["labels"], json!(["A", "B"]));
    assert_eq!(req2["freeze"]["kind"], "readout");
    let body2 = req2["messages"][0]["content"].as_str().unwrap();
    assert!(body2.starts_with(&s_prefix));
    let block = &body2[s_prefix.len()..];
    assert!(block.starts_with("QUESTION:\n"));
    assert!(block.contains("OPTIONS:"));
    assert!(block.contains("A: new_request - no refund yet"));
    assert!(block.contains("B: missing_refund - refund lost"));
    assert!(block.ends_with("Reply with one option label only."));

    // 4. Prompt create uses PROMPT:\n heading
    let _ = snap
        .create(json!({
            "input": {"kind": "prompt", "state": "s", "prompt": "focus on the timeline"},
            "checkpoints": [30],
            "ttl_seconds": 600,
        }))
        .await
        .unwrap();
    let req3 = &fx.echo_requests()[3];
    assert_eq!(req3["answer_prefix"], "");
    assert_eq!(req3["freeze"]["kind"], "readout");
    assert_eq!(
        req3["messages"][0]["content"],
        format!("{s_prefix}PROMPT:\nfocus on the timeline")
    );

    // 5. Context followup extends the frozen prefix verbatim
    let _ = snap
        .decide(decision_body(&ctx_id, "status", 30))
        .await
        .unwrap();
    let req4 = &fx.echo_requests()[4];
    assert_eq!(req4["type"], "evaluate");
    let q4 = &req4["questions"][0];
    assert_eq!(q4["answer_prefix"], "Answer:\n");
    assert_eq!(q4["labels"], json!(["A", "B"]));
    assert!(
        q4["messages"][0]["content"]
            .as_str()
            .unwrap()
            .starts_with(&s_prefix)
    );

    // 6. Readout followup closes stub without repeating STATE:
    let _ = snap
        .decide(decision_body(&ro_id, "again", 30))
        .await
        .unwrap();
    let req5 = &fx.echo_requests()[5];
    let msgs5 = req5["questions"][0]["messages"].as_array().unwrap();
    assert_eq!(msgs5.len(), 3);
    assert_eq!(msgs5[0]["role"], "user");
    assert_eq!(msgs5[1], json!({"role": "assistant", "content": "Answer:"}));
    assert_eq!(msgs5[2]["role"], "user");
    let turn2 = msgs5[2]["content"].as_str().unwrap();
    assert!(turn2.starts_with("QUESTION:\n"));
    assert!(!turn2.contains("STATE:"));

    // 7. Prompt branches on context and readout do not repeat state on readout
    let _ = snap
        .state_eval(json!({
            "snapshot": {"id": ctx_id, "relationship": "followup"},
            "prompt": "why",
            "readout": {"completed_blocks": 30},
        }))
        .await
        .unwrap();
    let req6 = &fx.echo_requests()[6];
    assert_eq!(req6["answer_prefix"], "");
    assert_eq!(
        req6["messages"][0]["content"],
        format!("{s_prefix}PROMPT:\nwhy")
    );

    let _ = snap
        .state_eval(json!({
            "snapshot": {"id": ro_id, "relationship": "followup"},
            "prompt": "why",
            "readout": {"completed_blocks": 30},
        }))
        .await
        .unwrap();
    let req7 = &fx.echo_requests()[7];
    let msgs7 = req7["messages"].as_array().unwrap();
    assert_eq!(msgs7[1]["role"], "assistant");
    assert_eq!(msgs7[2], json!({"role": "user", "content": "PROMPT:\nwhy"}));

    // 8. Compiler rejects more options than backend label capacity (5 > 4 labels A..D)
    let mut big_criteria = Map::new();
    for i in 0..5 {
        big_criteria.insert(i.to_string(), Value::Null);
    }
    let over_cap = snap
        .create(json!({
            "input": {
                "kind": "decision",
                "state": "s",
                "question": {
                    "type": "choice",
                    "instructions": "pick",
                    "criteria": big_criteria,
                },
            },
            "checkpoints": [30],
            "ttl_seconds": 600,
        }))
        .await
        .unwrap_err();
    assert_eq!(over_cap.status, 422);
    assert_eq!(over_cap.code, "budget_error");

    // 9. Noul question block uses A: true / B: false labels
    let _ = snap
        .create(json!({
            "input": {
                "kind": "decision",
                "state": "s",
                "question": {"type": "noul", "instructions": "urgent?"},
            },
            "checkpoints": [30],
            "ttl_seconds": 600,
        }))
        .await
        .unwrap();
    let last_req = fx.echo_requests().pop().unwrap();
    let noul_body = last_req["messages"][0]["content"].as_str().unwrap();
    let noul_block = &noul_body[s_prefix.len()..];
    assert!(noul_block.contains("A: true"));
    assert!(noul_block.contains("B: false"));
    snap.close().await;
}

// ===========================================================================
// PART 4: unridden/tests/test_snapshots_full_profile.py (13 cases)
// ===========================================================================

#[tokio::test]
async fn full_profile_01_hello_shape_enforcement() {
    // Valid full-v1 hello
    let ok_fx = SnapFixture::full(json!({}), 1 << 30);
    let ok = Snapshots::start(ok_fx.config).await.unwrap();
    assert_eq!(ok.profile()["n_layer"], 42);
    assert!(ok.profile()["split_block"].is_null());
    ok.close().await;

    // full-v1 with non-null split_block refused
    let bad_split = SnapFixture::full(json!({"hello_override": {"split_block": 18}}), 1 << 30);
    assert!(Snapshots::start(bad_split.config).await.is_err());

    // full-v1 with reference_context=true refused
    let mut bad_ref = SnapFixture::full(json!({}), 1 << 30);
    bad_ref.config.reference = true;
    assert!(Snapshots::start(bad_ref.config).await.is_err());

    // full-v1 with steering_mode=true refused
    let bad_steer = SnapFixture::full(json!({"hello_override": {"steering_mode": true}}), 1 << 30);
    assert!(Snapshots::start(bad_steer.config).await.is_err());

    // split18-30-v1 with n_layer=42 refused
    let bad_layers = SnapFixture::split(json!({"hello_override": {"n_layer": 42}}), 1 << 30);
    assert!(Snapshots::start(bad_layers.config).await.is_err());
}

#[tokio::test]
async fn full_profile_02_to_13_end_to_end_routes_and_disk_manifest() {
    let fx = SnapFixture::full(json!({}), 1 << 30);
    let (snap, _srv, mut client) = start_v2_http(fx.config.clone()).await;

    // Models reports full-v1 profile limits and capabilities
    let models = client.get("/v2/models").await.json();
    let profile = &models["models"][0];
    assert_eq!(profile["profile"], "full-v1");
    assert_eq!(profile["limits"]["checkpoints"], json!([42]));
    assert_eq!(
        profile["capabilities"]["operations"],
        json!(["continue", "inspect"])
    );
    assert_eq!(profile["capabilities"]["readout_blocks"], json!([42]));
    assert_eq!(
        profile["capabilities"]["vectors"],
        json!(["final", "last_normalized"])
    );
    assert_eq!(profile["capabilities"]["h18_steering"], false);

    // Create returns one whole-model snapshot at 42
    let created = client
        .post_json("/v2/snapshots", &context_body(json!([42])))
        .await;
    assert_eq!(created.status, 200, "{}", created.text());
    let rows = created.json()["snapshots"].as_array().unwrap().clone();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["completed_blocks"], 42);
    assert!(rows[0].get("parent").is_none());
    assert_eq!(rows[0]["capabilities"], json!(["continue", "inspect"]));
    let snap42 = rows[0]["id"].as_str().unwrap().to_owned();

    // Checkpoints full-v1 lacks are refused ([18], [30], [18, 42])
    for bad_cps in [json!([18]), json!([30]), json!([18, 42])] {
        let resp = client
            .post_json("/v2/snapshots", &context_body(bad_cps))
            .await;
        assert_eq!(resp.status, 422);
        assert_eq!(resp.json()["error"]["code"], "capability_unavailable");
    }

    // Decide reads out at 42 without promotion; readout at 30 is refused
    let decided = client
        .post_json("/v2/decisions", &decision_body(&snap42, "status", 42))
        .await;
    assert_eq!(decided.status, 200, "{}", decided.text());
    let usage = &decided.json()["snapshot_usage"];
    assert_eq!(usage["profile"], "full-v1");
    assert_eq!(usage["promotion"], "none");
    assert_eq!(usage["effective_parent"], snap42);
    assert_eq!(fx.promote_calls(), 0);

    let at_30 = client
        .post_json("/v2/decisions", &decision_body(&snap42, "status", 30))
        .await;
    assert_eq!(at_30.status, 422);
    assert_eq!(at_30.json()["error"]["code"], "capability_unavailable");

    // Saved child and replace_question at 42
    let saved = client
        .post_json(
            "/v2/decisions",
            &with_override(
                decision_body(&snap42, "status", 42),
                "save_result_snapshot",
                json!(true),
            ),
        )
        .await;
    assert_eq!(saved.status, 200);
    let child = saved.json()["snapshot_usage"]["child"]["status"]
        .as_str()
        .unwrap()
        .to_owned();
    let meta = client.get(&format!("/v2/snapshots/{child}")).await.json();
    assert_eq!(meta["completed_blocks"], 42);
    let replaced = client
        .post_json(
            "/v2/decisions",
            &with_override(
                decision_body(&child, "status", 42),
                "snapshot",
                json!({"id": child, "relationship": "replace_question"}),
            ),
        )
        .await;
    assert_eq!(replaced.status, 200);
    assert_eq!(
        replaced.json()["snapshot_usage"]["effective_parent"],
        snap42
    );

    // State evaluation tags the final residual
    let st = client
        .post_json(
            "/v2/state-evaluations",
            &json!({
                "snapshot": {"id": snap42, "relationship": "followup"},
                "prompt": "focus on the timeline",
                "readout": {"completed_blocks": 42, "export": ["last_residual"]},
            }),
        )
        .await;
    assert_eq!(st.status, 200);
    assert_eq!(
        st.json()["vectors"]["last_residual"]["representation"],
        "raw_residual_after_final_block"
    );

    // Vectors name `final` and refuse `h30` and `h18`
    let v_final = client
        .get(&format!(
            "/v2/snapshots/{snap42}/vectors?which=final&row_begin=0&row_end=4"
        ))
        .await;
    assert_eq!(v_final.status, 200);
    assert_eq!(
        v_final.json()["representation"],
        "raw_residual_after_final_block"
    );
    let v_h30 = client
        .get(&format!(
            "/v2/snapshots/{snap42}/vectors?which=h30&row_begin=0&row_end=4"
        ))
        .await;
    assert_eq!(v_h30.status, 422);

    // Rider continues full-depth snapshot
    let rider = client
        .post_json(
            "/v2/rider",
            &json!({
                "snapshot": {"id": snap42, "relationship": "followup"},
                "prompt": "draft a reply",
                "max_tokens": 3,
            }),
        )
        .await;
    assert_eq!(rider.status, 200);
    assert_eq!(rider.json()["token_ids"], json!([100, 101, 102]));

    // Disk manifest records the whole-model range [0, 42]
    let disk_created = client
        .post_json(
            "/v2/snapshots",
            &with_override(context_body(json!([42])), "persistence", json!("disk")),
        )
        .await;
    assert_eq!(disk_created.status, 200);
    let disk_id = disk_created.json()["snapshots"][0]["id"]
        .as_str()
        .unwrap()
        .to_owned();
    let manifest: Value = serde_json::from_str(
        &fs::read_to_string(fx.config.store.join(&disk_id).join("manifest.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(manifest["profile"], "full-v1");
    assert_eq!(manifest["layer_map"], json!({"lower": [0, 42]}));
    assert_eq!(manifest["completed_blocks"], 42);
    snap.close().await;

    // Split profile refuses a 42 checkpoint
    let split_fx = SnapFixture::split(json!({}), 1 << 30);
    let (split_snap, _ssrv, mut sclient) = start_v2_http(split_fx.config).await;
    let refused = sclient
        .post_json("/v2/snapshots", &context_body(json!([42])))
        .await;
    assert_eq!(refused.status, 422);
    assert_eq!(refused.json()["error"]["code"], "capability_unavailable");
    split_snap.close().await;
}

// ===========================================================================
// PART 5: test_snapshots_schema.py (12) + test_snapshots_native_shapes.py (9)
// ===========================================================================

#[tokio::test]
async fn schema_and_native_shapes_wire_validation_and_worker_faults() {
    // 1. Wire schema checks on a live split18-30-v1 router
    let fx = SnapFixture::split(json!({}), 1 << 30);
    let (snap, _srv, mut client) = start_v2_http(fx.config).await;

    // Unsorted checkpoints [30, 18] are sorted to [18, 30]
    let sorted = client
        .post_json("/v2/snapshots", &context_body(json!([30, 18])))
        .await;
    assert_eq!(sorted.status, 200);
    let cps: Vec<u64> = sorted.json()["snapshots"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["completed_blocks"].as_u64().unwrap())
        .collect();
    assert_eq!(cps, vec![18, 30]);
    let snap30 = sorted.json()["snapshots"][1]["id"]
        .as_str()
        .unwrap()
        .to_owned();

    // TTL bounds, extra fields, nonfinite JSON
    for bad_ttl in [
        json!(0),
        json!(-1),
        json!(86_401),
        json!(true),
        json!("60"),
        json!(1.5),
    ] {
        let r = client
            .post_json(
                "/v2/snapshots",
                &with_override(context_body(json!([18])), "ttl_seconds", bad_ttl),
            )
            .await;
        assert_eq!(r.status, 422);
        assert_eq!(r.json()["error"]["field"], "body.ttl_seconds");
    }
    let extra = client
        .post_json(
            "/v2/snapshots",
            &with_override(context_body(json!([18])), "extra", json!(1)),
        )
        .await;
    assert_eq!(extra.status, 422);
    assert_eq!(extra.json()["error"]["field"], "body.extra");

    let nonfinite = client
        .post_raw(
            "/v2/snapshots",
            br#"{"input":{"kind":"context","state":{"x":Infinity}},"checkpoints":[18],"ttl_seconds":5}"#.to_vec(),
            "application/json",
        )
        .await;
    assert_eq!(nonfinite.status, 422);

    // Decision relationship and empty question id
    let bad_rel = client
        .post_json(
            "/v2/decisions",
            &with_override(
                decision_body(&snap30, "q", 30),
                "snapshot",
                json!({"id": snap30, "relationship": "sideways"}),
            ),
        )
        .await;
    assert_eq!(bad_rel.status, 422);
    assert_eq!(
        bad_rel.json()["error"]["field"],
        "body.snapshot.relationship"
    );

    let empty_qid = client
        .post_json("/v2/decisions", &decision_body(&snap30, "", 30))
        .await;
    assert_eq!(empty_qid.status, 422);
    assert_eq!(empty_qid.json()["error"]["field"], "body.questions");

    // StateReadout top_logits coupling
    let missing_count = client
        .post_json(
            "/v2/state-evaluations",
            &json!({
                "snapshot": {"id": snap30, "relationship": "followup"},
                "prompt": "check",
                "readout": {"completed_blocks": 30, "export": ["top_logits"]},
            }),
        )
        .await;
    assert_eq!(missing_count.status, 422);
    assert_eq!(missing_count.json()["error"]["field"], "body.readout");

    let count_without_export = client
        .post_json(
            "/v2/state-evaluations",
            &json!({
                "snapshot": {"id": snap30, "relationship": "followup"},
                "prompt": "check",
                "readout": {"completed_blocks": 30, "top_logits": 5},
            }),
        )
        .await;
    assert_eq!(count_without_export.status, 422);
    assert_eq!(
        count_without_export.json()["error"]["field"],
        "body.readout"
    );
    snap.close().await;

    // 2. Worker hello rejections (bad split_block, misaligned labels, duplicate labels)
    for override_val in [
        json!({"split_block": 16}),
        json!({"label_token_ids": [11, 12, 13]}),
        json!({"labels": ["A", "A", "C", "D"]}),
        json!({"early_head": "tuned-lens-v1"}),
        json!({"generated_tokens": 1}),
        json!({"callbacks_enabled": true}),
    ] {
        let bad_fx = SnapFixture::split(json!({"hello_override": override_val}), 1 << 30);
        assert!(
            Snapshots::start(bad_fx.config).await.is_err(),
            "hello override {override_val} must be rejected"
        );
    }

    // 3. Worker message protocol-violation rejections
    // Paired 30 storing H18
    let f1 = SnapFixture::split(json!({"fault": "bad_created_h18"}), 1 << 30);
    let s1 = Snapshots::start(f1.config).await.unwrap();
    assert_eq!(
        s1.create(context_body(json!([18, 30])))
            .await
            .unwrap_err()
            .status,
        500
    );
    s1.close().await;

    // 18 snapshot reporting nonzero upper_kv
    let f2 = SnapFixture::split(json!({"fault": "bad_created_18_upper"}), 1 << 30);
    let s2 = Snapshots::start(f2.config).await.unwrap();
    assert_eq!(
        s2.create(context_body(json!([18])))
            .await
            .unwrap_err()
            .status,
        500
    );
    s2.close().await;

    // Readout produced on 18-only create
    let f3 = SnapFixture::split(json!({"fault": "bad_created_readout_on_18"}), 1 << 30);
    let s3 = Snapshots::start(f3.config).await.unwrap();
    assert_eq!(
        s3.create(context_body(json!([18])))
            .await
            .unwrap_err()
            .status,
        500
    );
    s3.close().await;

    // Misaligned readout label_logits vs label_token_ids
    let f4 = SnapFixture::split(json!({"fault": "bad_created_readout_misaligned"}), 1 << 30);
    let s4 = Snapshots::start(f4.config).await.unwrap();
    assert_eq!(
        s4.create(json!({
            "input": {
                "kind": "decision",
                "state": "s",
                "question": {"type": "noul", "instructions": "ok?"},
            },
            "checkpoints": [30],
            "ttl_seconds": 60,
        }))
        .await
        .unwrap_err()
        .status,
        500
    );
    s4.close().await;

    // Promote repeating lower blocks
    let f5 = SnapFixture::split(json!({"fault": "bad_promote_lower"}), 1 << 30);
    let s5 = Snapshots::start(f5.config).await.unwrap();
    let id18 = s5.create(context_body(json!([18]))).await.unwrap()["snapshots"][0]["id"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_eq!(
        s5.decide(decision_body(&id18, "q", 30))
            .await
            .unwrap_err()
            .status,
        500
    );
    s5.close().await;

    // Branch suffix_tokens mismatch & resident restored_bytes > 0
    for fault in ["bad_branch_suffix", "bad_branch_resident_bytes"] {
        let fb = SnapFixture::split(json!({"fault": fault}), 1 << 30);
        let sb = Snapshots::start(fb.config).await.unwrap();
        let id30 = sb.create(context_body(json!([30]))).await.unwrap()["snapshots"][0]["id"]
            .as_str()
            .unwrap()
            .to_owned();
        assert_eq!(
            sb.decide(decision_body(&id30, "q", 30))
                .await
                .unwrap_err()
                .status,
            500,
            "fault {fault} must fail with 500"
        );
        sb.close().await;
    }

    // Vectors wrong representation and wrong byte length
    for fault in ["bad_vector_rep", "bad_vector_len"] {
        let fv = SnapFixture::split(json!({"fault": fault}), 1 << 30);
        let sv = Snapshots::start(fv.config).await.unwrap();
        let id30 = sv.create(context_body(json!([30]))).await.unwrap()["snapshots"][0]["id"]
            .as_str()
            .unwrap()
            .to_owned();
        assert_eq!(
            sv.vectors(&id30, "h30", 0, 2).await.unwrap_err().status,
            500,
            "vector fault {fault} must fail with 500"
        );
        sv.close().await;
    }
}

// ===========================================================================
// PART 6: unridden/tests/test_snapshots_store.py (worker-backed invariants)
// ===========================================================================

#[tokio::test]
async fn store_durable_perms_0700_0600_relative_root_and_unsafe_native_filename() {
    // 1. Durable directory is 0o700 and manifest.json is 0o600
    let fx = SnapFixture::split(json!({"fixed_bytes": 15}), 100);
    let snap = Snapshots::start(fx.config.clone()).await.unwrap();
    let created = snap
        .create(with_override(
            context_body(json!([30])),
            "persistence",
            json!("disk"),
        ))
        .await
        .unwrap();
    let sid = created["snapshots"][0]["id"].as_str().unwrap().to_owned();
    let snap_dir = fx.config.store.join(&sid);
    let manifest_path = snap_dir.join("manifest.json");
    let dir_mode = fs::metadata(&snap_dir).unwrap().permissions().mode() & 0o777;
    let file_mode = fs::metadata(&manifest_path).unwrap().permissions().mode() & 0o777;
    assert_eq!(
        dir_mode & 0o077,
        0,
        "snapshot dir must be private (0o700), got {dir_mode:o}"
    );
    assert_eq!(
        file_mode & 0o077,
        0,
        "manifest.json must be private (0o600), got {file_mode:o}"
    );
    assert_eq!(dir_mode, 0o700);
    assert_eq!(file_mode, 0o600);
    snap.close().await;

    // 2. Relative store_root canonicalizes so the worker receives absolute paths on save & load
    struct RemoveDirGuard(PathBuf);
    impl Drop for RemoveDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let rel_name = format!("target/tmp-rel-snap-{}", uuid::Uuid::new_v4().simple());
    let rel_path = PathBuf::from(&rel_name);
    let _cleanup = RemoveDirGuard(rel_path.clone());
    let mut rel_fx = SnapFixture::split(json!({"fixed_bytes": 100}), 500);
    rel_fx.config.store = rel_path;
    {
        let s = Snapshots::start(rel_fx.config.clone()).await.unwrap();
        // First disk snap (400 bytes), second disk snap (400 bytes) spills first, then evaluate reloads first.
        let s1 = s
            .create(with_override(
                context_body(json!([30])),
                "persistence",
                json!("disk"),
            ))
            .await
            .unwrap()["snapshots"][0]["id"]
            .as_str()
            .unwrap()
            .to_owned();
        let _s2 = s
            .create(with_override(
                context_body(json!([30])),
                "persistence",
                json!("disk"),
            ))
            .await
            .unwrap();
        let _ = s.decide(decision_body(&s1, "q", 30)).await.unwrap();
        s.close().await;

        let save_load_dirs: Vec<String> = rel_fx
            .echo_requests()
            .into_iter()
            .filter(|r| matches!(r["type"].as_str(), Some("save" | "load")))
            .map(|r| r["directory"].as_str().unwrap().to_owned())
            .collect();
        assert!(save_load_dirs.len() >= 3);
        for d in &save_load_dirs {
            assert!(
                Path::new(d).is_absolute(),
                "worker must receive absolute path, got {d:?}"
            );
        }
    }

    // 3. Unsafe native filename (`../escape`) from worker `save` is refused and leaves store clean
    let bad_fx = SnapFixture::split(json!({"fault": "bad_save_name"}), 1 << 30);
    let bad_snap = Snapshots::start(bad_fx.config.clone()).await.unwrap();
    let err = bad_snap
        .create(with_override(
            context_body(json!([30])),
            "persistence",
            json!("disk"),
        ))
        .await
        .unwrap_err();
    assert_eq!(err.status, 500);
    assert_eq!(
        fs::read_dir(&bad_fx.config.store).unwrap().count(),
        0,
        "failed publish must leave zero files or staging directories behind"
    );
    bad_snap.close().await;
}

#[tokio::test]
async fn store_lru_eviction_refcounts_spill_restore_charge_and_integrity() {
    // 1. Memory budget evicts LRU (touch second -> first evicted)
    let fx_lru = SnapFixture::split(json!({"fixed_bytes": 15}), 150);
    let snap_lru = Snapshots::start(fx_lru.config).await.unwrap();
    // Unpaired 30 takes 4 * 15 = 60 bytes each. Budget 150 fits 2 (120), 3rd evicts LRU.
    let first = snap_lru.create(context_body(json!([30]))).await.unwrap()["snapshots"][0]["id"]
        .as_str()
        .unwrap()
        .to_owned();
    let second = snap_lru.create(context_body(json!([30]))).await.unwrap()["snapshots"][0]["id"]
        .as_str()
        .unwrap()
        .to_owned();
    let _ = snap_lru.metadata(&second).await.unwrap(); // touch second so first is LRU
    let third = snap_lru.create(context_body(json!([30]))).await.unwrap()["snapshots"][0]["id"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_eq!(snap_lru.metadata(&first).await.unwrap_err().status, 404);
    assert!(snap_lru.metadata(&second).await.is_ok());
    assert!(snap_lru.metadata(&third).await.is_ok());
    snap_lru.close().await;

    // 2. Refcounts block delete (409 snapshot_in_use) and protect memory parent (evicting child)
    // fixed_bytes=20: paired 18=40, paired 30=40 (total 80); budget 110; new 18=40 needs 120 > 110.
    let fx_ref = SnapFixture::split(json!({"fixed_bytes": 20}), 110);
    let snap_ref = Snapshots::start(fx_ref.config).await.unwrap();
    let pair = snap_ref
        .create(context_body(json!([18, 30])))
        .await
        .unwrap();
    let parent18 = pair["snapshots"][0]["id"].as_str().unwrap().to_owned();
    let child30 = pair["snapshots"][1]["id"].as_str().unwrap().to_owned();

    let in_use = snap_ref.delete(&parent18).await.unwrap_err();
    assert_eq!(in_use.status, 409);
    assert_eq!(in_use.code, "snapshot_in_use");

    // Registering another 18 (40 bytes) must skip referenced memory parent18 and evict child30!
    let other18 = snap_ref.create(context_body(json!([18]))).await.unwrap()["snapshots"][0]["id"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_eq!(snap_ref.metadata(&child30).await.unwrap_err().status, 404);
    assert!(snap_ref.metadata(&parent18).await.is_ok());
    assert!(snap_ref.metadata(&other18).await.is_ok());
    // Now parent18 has no children and can be deleted cleanly.
    assert!(snap_ref.delete(&parent18).await.is_ok());
    assert_eq!(snap_ref.metadata(&parent18).await.unwrap_err().status, 404);
    snap_ref.close().await;

    // 3. Restored child counts its new lower cache + disk parent spills after shared child spills
    // fixed_bytes=100 -> paired 18 = 200B, paired 30 = 200B; save_pad_bytes=350 -> restored 30 charges 350B!
    // Budget 600:
    // - create disk pair (18: 200, 30: 200 -> resident 400)
    // - create mem unpaired 30 (400 -> needs 400, avail 200 -> spills paired 30 (200), resident = 18(200)+mem(400)=600)
    // - restore paired 30 (charge=350 > 200) pins {30, 18}, evicts mem1(400) -> resident = 18(200)+30(350)=550!
    // - verify charge increased (> 200): a 100B snap would fail or spill because only 50B remains;
    //   create mem2 (400): spills paired 30(350) -> resident = 18(200)+mem2(400)=600.
    // - touch mem2, then create mem3 (18: 200 -> avail 400, resident 600 -> disk parent 18 has no resident shared child so 18 spills to disk!)
    let fx_spill = SnapFixture::split(json!({"fixed_bytes": 100, "save_pad_bytes": 350}), 600);
    let snap_sp = Snapshots::start(fx_spill.config.clone()).await.unwrap();
    let dpair = snap_sp
        .create(with_override(
            context_body(json!([18, 30])),
            "persistence",
            json!("disk"),
        ))
        .await
        .unwrap();
    let d18 = dpair["snapshots"][0]["id"].as_str().unwrap().to_owned();
    let d30 = dpair["snapshots"][1]["id"].as_str().unwrap().to_owned();

    let mem1 = snap_sp.create(context_body(json!([30]))).await.unwrap()["snapshots"][0]["id"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_eq!(snap_sp.metadata(&d30).await.unwrap()["resident"], false);
    assert_eq!(snap_sp.metadata(&d18).await.unwrap()["resident"], true);

    // Restoring d30 charges 60 (new lower cache) and pins d18, so mem1 (60) MUST be evicted!
    let _ = snap_sp.decide(decision_body(&d30, "q", 30)).await.unwrap();
    assert_eq!(snap_sp.metadata(&d30).await.unwrap()["resident"], true);
    assert_eq!(snap_sp.metadata(&d18).await.unwrap()["resident"], true);
    assert_eq!(snap_sp.metadata(&mem1).await.unwrap_err().status, 404);

    // Spill d30 again with mem2 (60), touch mem2, then add mem3 (18: 30) -> d18 spills to disk!
    let mem2 = snap_sp.create(context_body(json!([30]))).await.unwrap()["snapshots"][0]["id"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_eq!(snap_sp.metadata(&d30).await.unwrap()["resident"], false);
    let _ = snap_sp.metadata(&mem2).await.unwrap();
    let _mem3 = snap_sp.create(context_body(json!([18]))).await.unwrap();
    assert_eq!(snap_sp.metadata(&d18).await.unwrap()["resident"], false);
    assert_eq!(snap_sp.metadata(&mem2).await.unwrap()["resident"], true);

    // 4. Restore rejects tampered manifest.json and corrupted blob
    // First tamper d18's manifest.json while non-resident
    let d18_manifest_path = fx_spill.config.store.join(&d18).join("manifest.json");
    let mut m: Value =
        serde_json::from_str(&fs::read_to_string(&d18_manifest_path).unwrap()).unwrap();
    m["model_sha256"] = json!("0".repeat(64));
    fs::write(&d18_manifest_path, m.to_string()).unwrap();
    assert_eq!(
        snap_sp.vectors(&d18, "h18", 0, 1).await.unwrap_err().status,
        500
    );
    snap_sp.close().await;

    // Corrupted blob test on a fresh store
    let fx_blob = SnapFixture::split(json!({"fixed_bytes": 100}), 500);
    let snap_b = Snapshots::start(fx_blob.config.clone()).await.unwrap();
    let b1 = snap_b
        .create(with_override(
            context_body(json!([30])),
            "persistence",
            json!("disk"),
        ))
        .await
        .unwrap()["snapshots"][0]["id"]
        .as_str()
        .unwrap()
        .to_owned();
    let _b2 = snap_b
        .create(with_override(
            context_body(json!([30])),
            "persistence",
            json!("disk"),
        ))
        .await
        .unwrap();
    assert_eq!(snap_b.metadata(&b1).await.unwrap()["resident"], false);
    fs::write(
        fx_blob.config.store.join(&b1).join("state.json"),
        b"tampered",
    )
    .unwrap();
    assert_eq!(
        snap_b
            .decide(decision_body(&b1, "q", 30))
            .await
            .unwrap_err()
            .status,
        500
    );
    snap_b.close().await;
}

#[tokio::test]
async fn store_ttl_expiry_forgets_memory_and_removes_durable_snapshot() {
    let fx = SnapFixture::split(json!({}), 1 << 30);
    let snap = Snapshots::start(fx.config.clone()).await.unwrap();

    let mem_id = snap
        .create(json!({
            "input": {"kind": "context", "state": "mem"},
            "checkpoints": [30],
            "ttl_seconds": 1,
        }))
        .await
        .unwrap()["snapshots"][0]["id"]
        .as_str()
        .unwrap()
        .to_owned();
    let disk_id = snap
        .create(json!({
            "input": {"kind": "context", "state": "disk"},
            "checkpoints": [30],
            "persistence": "disk",
            "ttl_seconds": 1,
        }))
        .await
        .unwrap()["snapshots"][0]["id"]
        .as_str()
        .unwrap()
        .to_owned();
    let disk_dir = fx.config.store.join(&disk_id);
    assert!(disk_dir.is_dir());

    tokio::time::sleep(Duration::from_millis(1200)).await;
    // Trigger expiry sweep via any operation
    assert_eq!(snap.metadata(&mem_id).await.unwrap_err().status, 404);
    assert_eq!(snap.metadata(&disk_id).await.unwrap_err().status, 404);
    assert!(
        !disk_dir.exists(),
        "expired durable snapshot directory must be removed"
    );
    snap.close().await;
}

// ===========================================================================
// PART 7: 422 Field-Precision Regression + Preserved Control-Token Refusals
//         + Deliberation Fallback & HTTP Steering Matrix
// ===========================================================================

async fn verify_v2_422_precision_and_control_tokens(profile: &str, depth: u64, width: usize) {
    let fx = if profile == "full-v1" {
        SnapFixture::full(json!({}), 1 << 30)
    } else {
        SnapFixture::split(json!({}), 1 << 30)
    };
    let (snap, _srv, mut client) = start_v2_http(fx.config).await;

    let base_create = context_body(json!([depth]));
    let created = client.post_json("/v2/snapshots", &base_create).await;
    assert_eq!(created.status, 200, "{profile}: {}", created.text());
    let parent = created.json()["snapshots"][0]["id"]
        .as_str()
        .unwrap()
        .to_owned();

    // 1. Element-level checkpoint 422 field precision (5 cases per profile)
    for (cp, expected_field) in [
        (json!([0]), "body.checkpoints.0"),
        (json!([257]), "body.checkpoints.0"),
        (json!([depth, 18.0]), "body.checkpoints.1"),
        (json!(["30"]), "body.checkpoints.0"),
        (json!([false]), "body.checkpoints.0"),
    ] {
        let resp = client
            .post_json(
                "/v2/snapshots",
                &with_override(base_create.clone(), "checkpoints", cp.clone()),
            )
            .await;
        assert_eq!(resp.status, 422, "{profile} cp={cp}");
        let err = &resp.json()["error"];
        assert_eq!(err["code"], "invalid_request", "{profile} cp={cp}");
        assert_eq!(err["field"], expected_field, "{profile} cp={cp}");
    }

    // Aggregate checkpoint violations keep `body.checkpoints`
    for agg_cp in [
        json!([]),
        json!([depth, depth]),
        json!([depth, depth, depth]),
        json!("bad"),
    ] {
        let resp = client
            .post_json(
                "/v2/snapshots",
                &with_override(base_create.clone(), "checkpoints", agg_cp.clone()),
            )
            .await;
        assert_eq!(resp.status, 422, "{profile} agg={agg_cp}");
        assert_eq!(
            resp.json()["error"]["field"],
            "body.checkpoints",
            "{profile} agg={agg_cp}"
        );
    }

    // 2. Element-level state-evaluation export 422 field precision (1 case per profile + index 1)
    let state_base = json!({
        "snapshot": {"id": parent, "relationship": "followup"},
        "prompt": "Read the list",
        "readout": {"completed_blocks": depth},
    });
    for (exports, expected_field) in [
        (json!(["unsupported"]), "body.readout.export.0"),
        (
            json!(["last_residual", "unsupported"]),
            "body.readout.export.1",
        ),
        (json!([123]), "body.readout.export.0"),
    ] {
        let resp = client
            .post_json(
                "/v2/state-evaluations",
                &with_override(
                    state_base.clone(),
                    "readout",
                    json!({"completed_blocks": depth, "export": exports, "top_logits": 0}),
                ),
            )
            .await;
        assert_eq!(resp.status, 422, "{profile} exports={exports}");
        let err = &resp.json()["error"];
        assert_eq!(err["code"], "invalid_request");
        assert_eq!(err["field"], expected_field);
    }

    // Aggregate export violations keep `body.readout.export`
    for agg_exp in [
        json!(["last_normalized", "last_normalized"]),
        json!([
            "last_residual",
            "last_normalized",
            "top_logits",
            "last_residual"
        ]),
        json!("last_residual"),
    ] {
        let resp = client
            .post_json(
                "/v2/state-evaluations",
                &with_override(
                    state_base.clone(),
                    "readout",
                    json!({"completed_blocks": depth, "export": agg_exp, "top_logits": 0}),
                ),
            )
            .await;
        assert_eq!(resp.status, 422, "{profile} agg_exp={agg_exp}");
        assert_eq!(resp.json()["error"]["field"], "body.readout.export");
    }

    // 3. Steering vector field-precision on BOTH /v2/decisions AND /v2/state-evaluations
    let good_b64 = encode_f32_b64(&vec![1.0_f32; width]);
    let base_vec = json!({"dtype": "f32", "shape": [width], "base64": good_b64});
    let dec_base = decision_body(&parent, "q", depth);

    for (route, req_base) in [
        ("/v2/decisions", dec_base),
        ("/v2/state-evaluations", state_base.clone()),
    ] {
        // Wrong dtype -> body.steering.vector.dtype
        let bad_dtype = client
            .post_json(
                route,
                &with_override(
                    req_base.clone(),
                    "steering",
                    json!({
                        "alpha": -0.5,
                        "scope": "last",
                        "vector": with_override(base_vec.clone(), "dtype", json!("f16")),
                    }),
                ),
            )
            .await;
        assert_eq!(bad_dtype.status, 422, "{profile} {route}");
        assert_eq!(bad_dtype.json()["error"]["code"], "invalid_request");
        assert_eq!(
            bad_dtype.json()["error"]["field"],
            "body.steering.vector.dtype",
            "{profile} {route}"
        );

        // Wrong byte_order -> body.steering.vector.byte_order
        let bad_order = client
            .post_json(
                route,
                &with_override(
                    req_base.clone(),
                    "steering",
                    json!({
                        "alpha": -0.5,
                        "scope": "last",
                        "vector": with_override(base_vec.clone(), "byte_order", json!("big")),
                    }),
                ),
            )
            .await;
        assert_eq!(bad_order.status, 422);
        assert_eq!(
            bad_order.json()["error"]["field"],
            "body.steering.vector.byte_order"
        );

        // Extra field on vector -> body.steering.vector.extra
        let extra_vec = client
            .post_json(
                route,
                &with_override(
                    req_base.clone(),
                    "steering",
                    json!({
                        "alpha": -0.5,
                        "scope": "last",
                        "vector": with_override(base_vec.clone(), "extra", json!(1)),
                    }),
                ),
            )
            .await;
        assert_eq!(extra_vec.status, 422);
        assert_eq!(
            extra_vec.json()["error"]["field"],
            "body.steering.vector.extra"
        );

        // Bad shape dimensions -> body.steering.vector.shape
        for bad_shape in [json!([2, 2]), json!([0]), json!([])] {
            let r = client
                .post_json(
                    route,
                    &with_override(
                        req_base.clone(),
                        "steering",
                        json!({
                            "alpha": 1.0,
                            "scope": "all",
                            "vector": with_override(base_vec.clone(), "shape", bad_shape),
                        }),
                    ),
                )
                .await;
            assert_eq!(r.status, 422);
            assert_eq!(r.json()["error"]["field"], "body.steering.vector.shape");
        }

        // Aggregate vector decode/byte-len/nonfinite/all-zero violations -> body.steering.vector
        for bad_vec in [
            with_override(base_vec.clone(), "shape", json!([width - 1])),
            with_override(base_vec.clone(), "base64", json!("")),
            with_override(base_vec.clone(), "base64", json!("not base64!")),
            json!({"dtype": "f32", "shape": [1], "base64": encode_f32_b64(&[f32::INFINITY])}),
            json!({"dtype": "f32", "shape": [2], "base64": encode_f32_b64(&[0.0_f32, 0.0_f32])}),
        ] {
            let r = client
                .post_json(
                    route,
                    &with_override(
                        req_base.clone(),
                        "steering",
                        json!({"alpha": -0.5, "scope": "last", "vector": bad_vec}),
                    ),
                )
                .await;
            assert_eq!(r.status, 422, "{profile} {route}");
            assert_eq!(r.json()["error"]["field"], "body.steering.vector");
        }

        // Steering alpha and scope field precision
        let bad_alpha = client
            .post_json(
                route,
                &with_override(
                    req_base.clone(),
                    "steering",
                    json!({"alpha": "1.0", "scope": "last", "vector": base_vec}),
                ),
            )
            .await;
        assert_eq!(bad_alpha.status, 422);
        assert_eq!(bad_alpha.json()["error"]["field"], "body.steering.alpha");

        let bad_scope = client
            .post_json(
                route,
                &with_override(
                    req_base.clone(),
                    "steering",
                    json!({"alpha": 0.5, "scope": "middle", "vector": base_vec}),
                ),
            )
            .await;
        assert_eq!(bad_scope.status, 422);
        assert_eq!(bad_scope.json()["error"]["field"], "body.steering.scope");
    }

    // 4. Preserved stronger control-token refusals (`422 unsupported_content`)
    //    on BOTH context state create AND state-evaluations prompt (plus prompt create & rider)!
    let ctrl_create = client
        .post_json(
            "/v2/snapshots",
            &json!({
                "input": {"kind": "context", "state": "<|turn>"},
                "checkpoints": [depth],
                "ttl_seconds": 600,
            }),
        )
        .await;
    assert_eq!(ctrl_create.status, 422, "{profile} create control token");
    assert_eq!(ctrl_create.json()["error"]["code"], "unsupported_content");

    let ctrl_prompt_create = client
        .post_json(
            "/v2/snapshots",
            &json!({
                "input": {"kind": "prompt", "state": "ok", "prompt": "<|channel>"},
                "checkpoints": [depth],
                "ttl_seconds": 600,
            }),
        )
        .await;
    assert_eq!(ctrl_prompt_create.status, 422);
    assert_eq!(
        ctrl_prompt_create.json()["error"]["code"],
        "unsupported_content"
    );

    let ctrl_state = client
        .post_json(
            "/v2/state-evaluations",
            &with_override(state_base, "prompt", json!("<|thought>")),
        )
        .await;
    assert_eq!(ctrl_state.status, 422, "{profile} state-eval control token");
    assert_eq!(ctrl_state.json()["error"]["code"], "unsupported_content");

    let ctrl_rider = client
        .post_json(
            "/v2/rider",
            &json!({
                "snapshot": {"id": parent, "relationship": "followup"},
                "prompt": "<turn|>",
                "max_tokens": 4,
            }),
        )
        .await;
    assert_eq!(ctrl_rider.status, 422);
    assert_eq!(ctrl_rider.json()["error"]["code"], "unsupported_content");

    snap.close().await;
}

#[tokio::test]
async fn v2_422_field_precision_and_control_tokens_split18_30() {
    verify_v2_422_precision_and_control_tokens("split18-30-v1", 30, 2816).await;
}

#[tokio::test]
async fn v2_422_field_precision_and_control_tokens_full_v1() {
    verify_v2_422_precision_and_control_tokens("full-v1", 42, 2560).await;
}

#[tokio::test]
async fn deliberation_live_snapshots_modes_and_followup_unsupported_fallback() {
    // Exercises all 3 deliberation modes AND automatic FollowupUnsupported fallback
    // against real `Snapshots` + `sidepull-fixture-worker`.
    let fx = SnapFixture::split(json!({}), 1 << 30);
    let snap = Snapshots::start(fx.config).await.unwrap();
    let created = snap.create(context_body(json!([30]))).await.unwrap();
    let ctx_id = created["snapshots"][0]["id"].as_str().unwrap().to_owned();

    let mut rerank_qs = OrderedMap::new();
    rerank_qs.insert(
        "cand_p1".into(),
        GateQuestion::Noul(NoulQuestion {
            instructions: Some(json!({"query": "Cutoff?", "candidate_id": "p1"})),
            criteria: None,
        }),
    );
    rerank_qs.insert(
        "cand_p2".into(),
        GateQuestion::Noul(NoulQuestion {
            instructions: Some(json!({"query": "Cutoff?", "candidate_id": "p2"})),
            criteria: None,
        }),
    );
    rerank_qs.insert(
        "contains_answer".into(),
        GateQuestion::Noul(NoulQuestion {
            instructions: Some(json!({"query": "Cutoff?", "decide": "Any answer?"})),
            criteria: None,
        }),
    );

    // 1. single_pass
    let mut cfg_sp = DeliberationConfig::new(&ctx_id, 30);
    cfg_sp.mode = DeliberationMode::SinglePass;
    let sp = run_two_stage_deliberation(&snap, &rerank_qs, &cfg_sp)
        .await
        .unwrap();
    assert_eq!(sp.deliberation.mode, DeliberationMode::SinglePass);
    assert!(!sp.deliberation.triggered_stage2);
    assert_eq!(sp.response.usage.output_tokens, 0);
    assert_eq!(sp.deliberation.rider_generated_tokens, 0);

    // 2. discrete_two_stage
    let mut cfg_d2 = DeliberationConfig::new(&ctx_id, 30);
    cfg_d2.mode = DeliberationMode::DiscreteTwoStage;
    cfg_d2.continuation = ContinuationMode::StateEvalChild;
    let d2 = run_two_stage_deliberation(&snap, &rerank_qs, &cfg_d2)
        .await
        .unwrap();
    assert_eq!(d2.deliberation.mode, DeliberationMode::DiscreteTwoStage);
    assert_eq!(d2.response.usage.output_tokens, 0);
    assert_eq!(d2.deliberation.rider_generated_tokens, 0);
    assert!(d2.response.answers.get(AUX_BEST_CANDIDATE_ID).is_none());

    // 3. micro_rider
    let mut cfg_mr = DeliberationConfig::new(&ctx_id, 30);
    cfg_mr.mode = DeliberationMode::MicroRider;
    cfg_mr.continuation = ContinuationMode::StateEvalChild;
    cfg_mr.rider_max_tokens = 8;
    let mr = run_two_stage_deliberation(&snap, &rerank_qs, &cfg_mr)
        .await
        .unwrap();
    assert_eq!(mr.deliberation.mode, DeliberationMode::MicroRider);
    assert!(mr.deliberation.triggered_stage2);
    assert_eq!(mr.response.usage.output_tokens, 0);
    assert_eq!(mr.deliberation.decision_output_tokens, 0);
    assert!(mr.deliberation.rider_generated_tokens > 0);
    snap.close().await;

    // 4. Automatic fallback when readout continuation returns `followup_unsupported`
    let fb_fx = SnapFixture::split(json!({"fault": "eval_followup_unsupported"}), 1 << 30);
    let fb_snap = Snapshots::start(fb_fx.config).await.unwrap();
    let fb_ctx = fb_snap.create(context_body(json!([30]))).await.unwrap()["snapshots"][0]["id"]
        .as_str()
        .unwrap()
        .to_owned();
    let mut cfg_fb = DeliberationConfig::new(&fb_ctx, 30);
    cfg_fb.mode = DeliberationMode::MicroRider;
    cfg_fb.continuation = ContinuationMode::StateEvalChild;
    cfg_fb.rider_max_tokens = 8;
    let fb_res = run_two_stage_deliberation(&fb_snap, &rerank_qs, &cfg_fb)
        .await
        .unwrap();
    assert_eq!(
        fb_res.deliberation.continuation,
        Some(ContinuationMode::ContextInstructions)
    );
    assert_eq!(fb_res.response.usage.output_tokens, 0);
    fb_snap.close().await;
}
