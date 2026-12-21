//! Offline integration tests for Phase 5c benchmark drivers and Tetris simulator:
//! - `sidepull::bench` (`bench_snapshots`, `bench_harness`, `benchmark_micro_deliberation`,
//!   exact Python MT19937 PRNG, ties-to-even vs interpolated percentiles, arm summaries)
//! - `sidepull::tetris` (deterministic engine, ADR 0010 information boundary, NES realtime
//!   physics, knockout/score/strategy/lookahead controllers, mock Axum gateway/v1/v2 clients,
//!   exact JSONL replay trace schema for `tetris_replay.html`)
//! - CLI `--help` and offline execution smoke tests
//!
//! CPU-only, deterministic, zero GPU, zero external network.

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use sidepull::{
    GEMMA,
    bench::{
        BenchSnapshotsOptions, BenchmarkMicroDeliberationOptions, DEFAULT_DELIBERATION_ARMS,
        DeliberationArmAccumulator, MicroDeliberationService, PairedSample, PythonRandom,
        gateway_stats, interpolated_percentile, median_ms, paired_bootstrap_summary,
        run_bench_snapshots, run_benchmark_micro_deliberation, run_micro_deliberation_with_service,
        snapshot_percentile, snapshot_stats, summarize_deliberation_arm,
    },
    gate::{ChoiceAnswer, GateAnswer, NoulAnswer, OrderedMap},
    research::{FULL_PROFILE, Gold, SPLIT_PROFILE, Suite, SuiteCase, SuiteTarget},
    snapshots::deliberation::{
        BlockTokens, DecisionUsage, DeliberationBackend, DeliberationError, Promotion,
        RiderOutcome, RiderRequest, SnapshotTiming, SnapshotUsage, StateEvaluationOutcome,
        StateEvaluationRequest, V2DecisionRequest, V2DecisionResponse,
    },
    tetris::{
        BagStream, ClientStats, DecisionClient, GameHooks, HEIGHT, INFORMATION_RULES, MovementMode,
        Piece, PlayTetrisOptions, Status, TetrisAgent, TetrisApi, TetrisError, WELL, WIDTH,
        choose_choice, choose_plan, choose_score, decision_start, dominates, empty_board,
        placements, prune, realtime_landing, run_game, run_game_with_hooks, shift_frames,
        strategy_filter, strategy_state, two_move_plans,
    },
};
use std::{
    collections::{HashMap, HashSet},
    fs,
    path::{Path, PathBuf},
    sync::Mutex,
};
use tempfile::tempdir;

#[cfg(unix)]
use sidepull::bench::run_bench_snapshots_inner;

fn approx(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "expected {expected} (+/- {tol}), got {actual} (diff = {})",
        (actual - expected).abs()
    );
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn sha256_hex(data: impl AsRef<[u8]>) -> String {
    format!("{:x}", Sha256::digest(data))
}

// ---------------------------------------------------------------------------
// 1. PRNG, percentile definitions, and paired bootstrap controls
// ---------------------------------------------------------------------------

#[test]
fn python_random_matches_cpython_mt19937_and_bag_stream() {
    let mut r0 = PythonRandom::from_i64(0);
    assert_eq!(
        [r0.next_u32(), r0.next_u32(), r0.next_u32()],
        [3_626_764_237, 1_654_615_998, 3_255_389_356]
    );
    assert_eq!(r0.getrandbits(3), 7);
    assert_eq!(r0.getrandbits(1), 0);

    let mut r1 = PythonRandom::from_i64(1);
    let mut r_neg1 = PythonRandom::from_i64(-1);
    assert_eq!(
        [r1.next_u32(), r1.next_u32(), r1.next_u32()],
        [577_090_037, 2_444_712_010, 3_639_700_191]
    );
    assert_eq!(
        [r_neg1.next_u32(), r_neg1.next_u32(), r_neg1.next_u32()],
        [577_090_037, 2_444_712_010, 3_639_700_191]
    );

    let mut r_seed = PythonRandom::new(20_260_927);
    assert_eq!(
        [r_seed.next_u32(), r_seed.next_u32(), r_seed.next_u32()],
        [3_891_703_431, 1_026_030_233, 2_089_554_918]
    );
    assert_eq!(r_seed.getrandbits(3), 2);
    assert_eq!(r_seed.getrandbits(1), 1);

    let mut rf = PythonRandom::new(20_260_927);
    approx(rf.random(), 0.906_107_814_899_767, 1e-15);
    approx(rf.random(), 0.486_512_417_444_469_05, 1e-15);
    approx(rf.random(), 0.992_246_792_617_894_6, 1e-15);

    let first_14: String = BagStream::new(0).take(14).map(Piece::as_char).collect();
    assert_eq!(first_14, "ZTOIJSLOIZJLTS");
}

#[test]
fn snapshot_percentile_ties_to_even_differs_from_interpolated_percentile() {
    // n = 1
    let v1 = [4.25];
    assert_eq!(snapshot_percentile(&v1, 0.5).unwrap(), 4.25);
    assert_eq!(interpolated_percentile(&v1, 0.5).unwrap(), 4.25);

    // n = 2: share=0.5 -> index 0.5 rounds to even 0 (not 1 and not interpolated midpoint!)
    let v2 = [10.0, 0.0];
    assert_eq!(snapshot_percentile(&v2, 0.5).unwrap(), 0.0);
    assert_eq!(interpolated_percentile(&v2, 0.5).unwrap(), 5.0);
    assert_eq!(snapshot_percentile(&v2, 0.95).unwrap(), 10.0);
    approx(interpolated_percentile(&v2, 0.95).unwrap(), 9.5, 1e-12);
    let s2 = snapshot_stats(&v2).unwrap();
    assert_eq!(s2.n, 2);
    assert_eq!(s2.p50, 0.0);
    assert_eq!(s2.p95, 10.0);
    approx(s2.mean, 5.0, 1e-12);
    let g2 = gateway_stats(&v2).unwrap();
    approx(g2.median_ms, 5.0, 1e-12);
    approx(g2.p95_ms, 9.5, 1e-12);

    // n = 4: share=0.5 -> index 1.5 rounds to even 2 (5.0), whereas median is 3.5
    let v4 = [0.0, 2.0, 5.0, 10.0];
    assert_eq!(snapshot_percentile(&v4, 0.5).unwrap(), 5.0);
    approx(median_ms(&v4).unwrap(), 3.5, 1e-12);
    assert_eq!(snapshot_percentile(&v4, 0.95).unwrap(), 10.0);
    approx(interpolated_percentile(&v4, 0.95).unwrap(), 9.25, 1e-12);

    // n = 10: share=0.5 -> index 4.5 rounds to even 4 (4.0), whereas median is 4.5
    let v10: Vec<f64> = (0..10).map(|x| x as f64).collect();
    assert_eq!(snapshot_percentile(&v10, 0.5).unwrap(), 4.0);
    approx(median_ms(&v10).unwrap(), 4.5, 1e-12);

    // Validation errors
    assert!(snapshot_percentile(&[], 0.5).is_err());
    assert!(snapshot_percentile(&[f64::NAN], 0.5).is_err());
    assert!(snapshot_percentile(&[1.0], 1.5).is_err());
    assert!(interpolated_percentile(&[], 0.95).is_err());
    assert!(interpolated_percentile(&[f64::INFINITY], 0.95).is_err());
    assert!(interpolated_percentile(&[1.0], -0.1).is_err());
}

#[test]
fn paired_bootstrap_summary_recomputes_per_row_deltas_and_bounds_median() {
    // Construct paired rows where median(front) - median(direct) != median(front - direct),
    // proving per-row deltas are recomputed before resampling.
    let rows = vec![
        PairedSample {
            direct_ms: 10.0,
            front_ms: 15.0, // delta = +5
            local_ms: Some(0.2),
        },
        PairedSample {
            direct_ms: 20.0,
            front_ms: 21.0, // delta = +1
            local_ms: Some(0.3),
        },
        PairedSample {
            direct_ms: 30.0,
            front_ms: 31.0, // delta = +1
            local_ms: Some(0.4),
        },
        PairedSample {
            direct_ms: 100.0,
            front_ms: 101.0, // delta = +1
            local_ms: Some(0.5),
        },
        PairedSample {
            direct_ms: 12.0,
            front_ms: 24.0, // delta = +12
            local_ms: Some(0.6),
        },
    ];
    let summary = paired_bootstrap_summary(&rows).unwrap();
    // median(direct) = 20.0, median(front) = 24.0 (diff = 4.0),
    // while per-row deltas are [1, 1, 1, 5, 12] -> median = 1.0!
    approx(summary.direct.median_ms, 20.0, 1e-12);
    approx(summary.front.median_ms, 24.0, 1e-12);
    approx(summary.paired_delta.median_ms, 1.0, 1e-12);
    approx(summary.paired_delta_p05_ms, 1.0, 1e-12);
    let [lo, hi] = summary.paired_median_bootstrap_95_interval_ms;
    assert!(lo <= summary.paired_delta.median_ms && summary.paired_delta.median_ms <= hi);
    assert!(lo >= 1.0 && hi <= 12.0);
    let local = summary
        .front_local
        .as_ref()
        .expect("front_local should be populated");
    approx(local.median_ms, 0.4, 1e-12);

    // Deterministic across repeated runs (seeded at 20260927)
    let summary_again = paired_bootstrap_summary(&rows).unwrap();
    assert_eq!(summary, summary_again);

    // Capture-style rows without local_ms yield front_local = None
    let capture_rows: Vec<PairedSample> = rows
        .iter()
        .map(|r| PairedSample {
            direct_ms: r.direct_ms,
            front_ms: r.front_ms,
            local_ms: None,
        })
        .collect();
    let cap_summary = paired_bootstrap_summary(&capture_rows).unwrap();
    assert!(cap_summary.front_local.is_none());
    assert_eq!(
        cap_summary.paired_median_bootstrap_95_interval_ms,
        summary.paired_median_bootstrap_95_interval_ms
    );

    // Reject empty and non-finite inputs
    assert!(paired_bootstrap_summary(&[]).is_err());
    assert!(
        paired_bootstrap_summary(&[PairedSample {
            direct_ms: f64::NAN,
            front_ms: 1.0,
            local_ms: None,
        }])
        .is_err()
    );
}

// ---------------------------------------------------------------------------
// 2. bench_snapshots GPU guard and dynamic profile discovery (CPU fake worker)
// ---------------------------------------------------------------------------

#[cfg(unix)]
fn write_fake_snapshot_worker_bundle_with_fault(
    dir: &Path,
    profile: &str,
    n_layer: u64,
    split_block: Option<u64>,
    fault: &str,
) -> (PathBuf, PathBuf) {
    use std::os::unix::fs::PermissionsExt;

    let bundle_dir = dir.join(format!("bundle-{profile}-{n_layer}-{fault}"));
    let build_dir = bundle_dir.join("build");
    let runtime_dir = bundle_dir.join("runtime");
    fs::create_dir_all(&build_dir).unwrap();
    fs::create_dir_all(&runtime_dir).unwrap();

    let model_path = dir.join("fake-model.gguf");
    if !model_path.exists() {
        fs::write(&model_path, b"fake-gguf-content-for-bench-snapshots").unwrap();
    }
    let model_sha = sha256_hex(fs::read(&model_path).unwrap());

    let lib_path = runtime_dir.join("libfake.so");
    fs::write(&lib_path, b"fake-runtime-lib").unwrap();
    let lib_sha = sha256_hex(b"fake-runtime-lib");
    let runtime_map = json!({"libfake.so": lib_sha});
    let runtime_bundle_sha = sha256_hex(serde_json::to_string(&runtime_map).unwrap());

    let split_py = match split_block {
        Some(b) => b.to_string(),
        None => "None".to_owned(),
    };
    let worker_script = format!(
        r#"#!/usr/bin/env python3
import hashlib, json, os, sys
from pathlib import Path

profile = {profile:?}
n_layer = {n_layer}
split_block = {split_py}
model_sha = {model_sha:?}
runtime_sha = {runtime_bundle_sha:?}
fault = {fault:?}
reference = "--reference" in sys.argv

hello = {{
    "type": "hello",
    "protocol": "unridden-snapshot-v1",
    "profile": profile,
    "model_id": "local-gemma-unridden-v1",
    "model_name": "fake-gemma",
    "model_sha256": model_sha,
    "runtime_sha256": runtime_sha,
    "labels": ["A", "B", "C", "D"],
    "label_token_ids": [1, 2, 3, 4],
    "context_size": 2048,
    "batch_size": 256,
    "ubatch_size": 256,
    "threads": 8,
    "n_layer": n_layer,
    "n_embd": 8,
    "split_block": split_block,
    "reference_context": reference,
    "context_prompt_version": "unridden-gemma-context-v1",
    "generated_tokens": 0,
    "rider_mode": False,
    "early_head": "none",
    "steering_mode": False,
    "callbacks_enabled": False,
}}
print(json.dumps(hello), flush=True)

resident = None
snaps = {{}}

for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    req = json.loads(raw)
    rid = req.get("id", "0")
    op = req["type"]
    if op == "create":
        rows = []
        cps = req["checkpoints"]
        has_labels = req.get("labels") is not None
        toks = 80 if has_labels else 64
        for k, sid in cps.items():
            blk = int(k)
            snaps[sid] = blk
            rows.append({{
                "snapshot_id": sid,
                "completed_blocks": blk,
                "tokens": toks,
                "prompt_sha256": "a" * 64,
                "parent": None,
                "bytes": {{"lower_kv": 1024, "upper_kv": 512 if blk == n_layer and split_block else 0, "h18": 0, "h30": 256}},
            }})
            if blk == n_layer:
                resident = sid
        if split_block is not None and str(n_layer) not in cps:
            resident = None
        reply = {{
            "type": "created",
            "id": rid,
            "prompt_sha256": "a" * 64,
            "tokens": toks,
            "snapshots": rows,
            "readout": {{"label_logits": [1.5, 0.2]}} if has_labels else None,
            "block_tokens": {{"lower": toks, "upper": toks if (split_block and str(n_layer) in cps) else 0}},
            "timing_ms": {{"lower": 1.2, "upper": 0.8, "total": 2.0}},
            "generated_tokens": 0,
        }}
        if fault == "bad-id":
            reply["snapshots"][0]["snapshot_id"] = "other_888"
        elif fault == "bad-block":
            reply["snapshots"][0]["completed_blocks"] = 99
        elif fault == "empty-meta" and not has_labels:
            reply["snapshots"] = []
        elif fault == "missing-bytes":
            reply["snapshots"][0].pop("bytes")
        elif fault == "generation":
            reply["generated_tokens"] = 1
        elif fault == "fresh-bad-logits" and has_labels:
            reply["readout"]["label_logits"] = [1.5]
    elif op == "promote":
        new_id = req["new_id"]
        snaps[new_id] = n_layer
        resident = new_id
        reply = {{
            "type": "promoted",
            "id": rid,
            "snapshot": {{
                "snapshot_id": new_id,
                "completed_blocks": n_layer,
                "tokens": 64,
                "prompt_sha256": "a" * 64,
                "bytes": {{"lower_kv": 1024, "upper_kv": 512, "h18": 0, "h30": 256}},
            }},
            "block_tokens": {{"lower": 0, "upper": 64}},
            "timing_ms": {{"upper": 1.5, "total": 1.5}},
            "generated_tokens": 0,
        }}
        if fault == "bad-promote":
            reply["generated_tokens"] = 2
    elif op == "evaluate":
        sid = req["snapshot_id"]
        rb = req["readout_blocks"]
        assert rb == n_layer, f"expected dynamic readout_blocks={{n_layer}}, got {{rb}}"
        restore = "resident" if resident == sid else "host"
        resident = sid
        q_rows = []
        for q in req["questions"]:
            q_rows.append({{
                "id": q["id"],
                "prompt_tokens": 80,
                "reused_tokens": 64,
                "processed_tokens": 16,
                "label_logits": [1.5, 0.2],
                "timing_ms": 0.7 if restore == "resident" else 1.4,
                "snapshot": {{
                    "parent": sid,
                    "suffix_tokens": 16,
                    "restore": restore,
                    "restored_bytes": 0 if restore == "resident" else 1024,
                    "restore_ms": 0.0 if restore == "resident" else 0.5,
                    "inference_ms": 0.7,
                    "block_tokens": {{"lower": 16, "upper": 16 if split_block else 0}},
                }},
            }})
        reply = {{
            "type": "result",
            "id": rid,
            "model_sha256": model_sha,
            "runtime_sha256": runtime_sha,
            "generated_tokens": 0,
            "callbacks_enabled": False,
            "execution_mode": "split18-30" if split_block else "full",
            "questions": q_rows,
        }}
        q0 = reply["questions"][0]
        if fault == "wrong-qid":
            q0["id"] = "other"
        elif fault == "missing-row":
            reply["questions"] = []
        elif fault == "extra-row":
            reply["questions"].append(q0.copy())
        elif fault == "wrong-parent":
            q0["snapshot"]["parent"] = "unrelated"
        elif fault == "missing-logits":
            q0.pop("label_logits")
        elif fault == "short-logits":
            q0["label_logits"] = q0["label_logits"][:1]
        elif fault == "long-logits":
            q0["label_logits"] = [1.5, 0.2, 0.1]
        elif fault == "nonfinite-logits":
            q0["label_logits"] = [1.5, "nan"]
        elif fault == "nonzero-tokens":
            reply["generated_tokens"] = 1
        elif fault == "eval-callbacks":
            reply["callbacks_enabled"] = True
        elif fault == "eval-mode":
            reply["execution_mode"] = "other"
        elif fault == "eval-model":
            reply["model_sha256"] = "1" * 64
        elif fault == "eval-runtime":
            reply["runtime_sha256"] = "2" * 64
        elif fault == "wrong-disk-restore" and sid.endswith("_disk"):
            q0["snapshot"]["restore"] = "resident"
        elif fault == "wrong-host-restore":
            q0["snapshot"]["restore"] = "resident"
        elif fault == "wrong-processed-tokens":
            q0["processed_tokens"] = 999
        elif fault == "wrong-prompt-tokens":
            q0["prompt_tokens"] = 999
        elif fault == "wrong-reused-tokens":
            q0["reused_tokens"] = 12
    elif op == "save":
        d = Path(req["directory"])
        blob = d / "kv.bin"
        blob.write_bytes(b"snapshot-blob")
        h = hashlib.sha256(b"snapshot-blob").hexdigest()
        reply = {{
            "type": "saved",
            "id": rid,
            "files": {{"kv.bin": {{"sha256": h, "bytes": 13}}}},
        }}
    elif op == "load":
        sid = req["snapshot_id"]
        snaps[sid] = n_layer
        resident = None
        reply = {{"type": "loaded", "id": rid, "snapshot_id": sid}}
    elif op == "reference":
        reply = {{
            "type": "reference",
            "id": rid,
            "tokens": 80,
            "label_logits": [1.5, 0.2],
            "timing_ms": 3.2,
            "generated_tokens": 0,
        }}
        if fault == "reference-omitted-gen":
            reply.pop("generated_tokens", None)
        elif fault == "reference-nonzero-gen":
            reply["generated_tokens"] = 2
        elif fault == "reference-nonint-gen":
            reply["generated_tokens"] = "0"
        elif fault == "reference-short-logits":
            reply["label_logits"] = [1.5]
        elif fault == "reference-wrong-tokens":
            reply["tokens"] = 999
    elif op == "drop":
        sid = req["snapshot_id"]
        snaps.pop(sid, None)
        if resident == sid:
            resident = None
        reply = {{"type": "dropped", "id": rid, "snapshot_id": sid}}
    else:
        reply = {{"type": "error", "id": rid, "code": "invalid_request", "message": op}}
    print(json.dumps(reply), flush=True)
"#
    );

    let worker_path = build_dir.join("unridden-snapshot-worker");
    fs::write(&worker_path, worker_script.as_bytes()).unwrap();
    let mut perms = fs::metadata(&worker_path).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&worker_path, perms).unwrap();
    let worker_sha = sha256_hex(worker_script.as_bytes());

    let profiles_val = if split_block.is_some() {
        json!({
            "split18-30-v1": "split18-30",
            "full-v1": "full"
        })
    } else {
        json!({
            "full-v1": "full"
        })
    };
    let manifest = json!({
        "schema_version": 2,
        "protocol": "unridden-snapshot-v1",
        "backend": "cpu",
        "platform": "linux-x86_64",
        "llama_revision": "b29c606e28a01b1bc8c1351026a0fa6e616bf6c4",
        "generated_tokens": 0,
        "callbacks_enabled": false,
        "executable": "build/unridden-snapshot-worker",
        "executable_sha256": worker_sha,
        "runtime_dir": "runtime",
        "runtime_sha256": runtime_map,
        "runtime_bundle_sha256": runtime_bundle_sha,
        "profiles": profiles_val,
    });
    fs::write(
        bundle_dir.join("build.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();

    (bundle_dir, model_path)
}

#[cfg(unix)]
fn write_fake_snapshot_worker_bundle(
    dir: &Path,
    profile: &str,
    n_layer: u64,
    split_block: Option<u64>,
) -> (PathBuf, PathBuf) {
    write_fake_snapshot_worker_bundle_with_fault(dir, profile, n_layer, split_block, "valid")
}

#[tokio::test]
async fn bench_snapshots_requires_allow_gpu_and_supports_dynamic_blocks() {
    let tmp = tempdir().unwrap();
    let opts = BenchSnapshotsOptions {
        bundle: tmp.path().join("missing-bundle"),
        model: tmp.path().join("missing-model.gguf"),
        allow_gpu: false,
        ..BenchSnapshotsOptions::default()
    };
    let err = run_bench_snapshots(&opts).await.unwrap_err();
    assert_eq!(err.exit_code(), 2);
    assert!(err.to_string().contains("--allow-gpu"));

    #[cfg(unix)]
    {
        // Split profile (30 blocks, split at 18)
        let (split_bundle, model_path) =
            write_fake_snapshot_worker_bundle(tmp.path(), SPLIT_PROFILE, 30, Some(18));
        let split_opts = BenchSnapshotsOptions {
            bundle: split_bundle,
            model: model_path.clone(),
            gpu: false,
            allow_gpu: false,
            profile: SPLIT_PROFILE.to_owned(),
            repeats: 2,
            prefix_tokens: vec![128],
            out: tmp.path().join("out-split"),
        };
        let split_report =
            run_bench_snapshots_inner(&split_opts, false, tmp.path().join("worker-split.log"))
                .await
                .unwrap();
        assert_eq!(split_report["profile"], SPLIT_PROFILE);
        assert_eq!(split_report["final_block"], 30);
        assert_eq!(split_report["repeats"], 2);
        let row = &split_report["results"][0];
        assert_eq!(row["prefix_tokens"], 64);
        assert_eq!(row["suffix_tokens"], 16);
        assert!(row["bytes"]["18"].is_object());
        assert!(row["bytes"]["30"].is_object());
        for op in [
            "create_18_30",
            "create_18",
            "promote",
            "save",
            "load",
            "branch_resident",
            "branch_host",
            "branch_disk",
            "stock_full_prompt",
        ] {
            assert_eq!(row["ms"][op]["n"], 2, "missing stats for {op}");
        }

        // Full profile with 42 blocks (proves dynamic block discovery, no hardcoded 30)
        let (full_bundle, _) =
            write_fake_snapshot_worker_bundle(tmp.path(), FULL_PROFILE, 42, None);
        let full_opts = BenchSnapshotsOptions {
            bundle: full_bundle,
            model: model_path,
            gpu: false,
            allow_gpu: false,
            profile: FULL_PROFILE.to_owned(),
            repeats: 2,
            prefix_tokens: vec![128],
            out: tmp.path().join("out-full"),
        };
        let full_report =
            run_bench_snapshots_inner(&full_opts, false, tmp.path().join("worker-full.log"))
                .await
                .unwrap();
        assert_eq!(full_report["profile"], FULL_PROFILE);
        assert_eq!(full_report["final_block"], 42);
        let full_row = &full_report["results"][0];
        assert!(full_row["bytes"]["42"].is_object());
        for op in [
            "create_full",
            "save",
            "load",
            "branch_resident",
            "branch_host",
            "branch_disk",
            "fresh_readout",
        ] {
            assert_eq!(full_row["ms"][op]["n"], 2, "missing stats for {op}");
        }
    }
}

#[cfg(unix)]
#[tokio::test]
async fn bench_snapshots_validates_worker_replies_and_reference_omission() {
    let tmp = tempdir().unwrap();

    // 1. Split profile must accept omitted generated_tokens on reference replies
    let (omitted_bundle, model_path) = write_fake_snapshot_worker_bundle_with_fault(
        tmp.path(),
        SPLIT_PROFILE,
        30,
        Some(18),
        "reference-omitted-gen",
    );
    let omitted_opts = BenchSnapshotsOptions {
        bundle: omitted_bundle,
        model: model_path.clone(),
        gpu: false,
        allow_gpu: false,
        profile: SPLIT_PROFILE.to_owned(),
        repeats: 1,
        prefix_tokens: vec![128],
        out: tmp.path().join("out-ref-omitted"),
    };
    let omitted_report = run_bench_snapshots_inner(
        &omitted_opts,
        false,
        tmp.path().join("worker-ref-omitted.log"),
    )
    .await
    .expect("reference reply omitting generated_tokens must be accepted");
    assert_eq!(omitted_report["final_block"], 30);

    // 2. Shared fault matrix rejected on both split18-30-v1 (30) and full-v1 (42)
    let shared_faults = [
        "nonzero-tokens",
        "generation",
        "wrong-host-restore",
        "wrong-disk-restore",
        "missing-row",
        "extra-row",
        "wrong-qid",
        "wrong-parent",
        "missing-logits",
        "short-logits",
        "long-logits",
        "nonfinite-logits",
        "wrong-processed-tokens",
        "wrong-prompt-tokens",
        "wrong-reused-tokens",
        "eval-callbacks",
        "eval-mode",
        "eval-model",
        "eval-runtime",
        "bad-id",
        "bad-block",
        "empty-meta",
        "missing-bytes",
    ];

    for (profile, n_layer, split_block) in [(SPLIT_PROFILE, 30, Some(18)), (FULL_PROFILE, 42, None)]
    {
        for fault in shared_faults {
            let (bundle, _) = write_fake_snapshot_worker_bundle_with_fault(
                tmp.path(),
                profile,
                n_layer,
                split_block,
                fault,
            );
            let opts = BenchSnapshotsOptions {
                bundle,
                model: model_path.clone(),
                gpu: false,
                allow_gpu: false,
                profile: profile.to_owned(),
                repeats: 1,
                prefix_tokens: vec![128],
                out: tmp.path().join(format!("out-{n_layer}-{fault}")),
            };
            let err = run_bench_snapshots_inner(
                &opts,
                false,
                tmp.path().join(format!("worker-{n_layer}-{fault}.log")),
            )
            .await
            .expect_err(&format!("expected {profile} fault {fault} to fail"));
            assert_eq!(
                err.exit_code(),
                1,
                "{profile} fault {fault} exit code: {err}"
            );
        }
    }

    // 3. Split-only promote and reference faults
    for fault in [
        "bad-promote",
        "reference-nonzero-gen",
        "reference-nonint-gen",
        "reference-short-logits",
        "reference-wrong-tokens",
    ] {
        let (bundle, _) = write_fake_snapshot_worker_bundle_with_fault(
            tmp.path(),
            SPLIT_PROFILE,
            30,
            Some(18),
            fault,
        );
        let opts = BenchSnapshotsOptions {
            bundle,
            model: model_path.clone(),
            gpu: false,
            allow_gpu: false,
            profile: SPLIT_PROFILE.to_owned(),
            repeats: 1,
            prefix_tokens: vec![128],
            out: tmp.path().join(format!("out-30-{fault}")),
        };
        let err = run_bench_snapshots_inner(
            &opts,
            false,
            tmp.path().join(format!("worker-30-{fault}.log")),
        )
        .await
        .expect_err(&format!("expected split fault {fault} to fail"));
        assert_eq!(err.exit_code(), 1, "split fault {fault} exit code: {err}");
    }

    // 4. Full-only fresh readout logits fault
    let (fresh_bundle, _) = write_fake_snapshot_worker_bundle_with_fault(
        tmp.path(),
        FULL_PROFILE,
        42,
        None,
        "fresh-bad-logits",
    );
    let fresh_opts = BenchSnapshotsOptions {
        bundle: fresh_bundle,
        model: model_path,
        gpu: false,
        allow_gpu: false,
        profile: FULL_PROFILE.to_owned(),
        repeats: 1,
        prefix_tokens: vec![128],
        out: tmp.path().join("out-42-fresh-bad-logits"),
    };
    let fresh_err = run_bench_snapshots_inner(
        &fresh_opts,
        false,
        tmp.path().join("worker-42-fresh-bad-logits.log"),
    )
    .await
    .expect_err("expected full fresh-bad-logits fault to fail");
    assert_eq!(fresh_err.exit_code(), 1);
}

// ---------------------------------------------------------------------------
// 3. benchmark_micro_deliberation offline summaries, guards, and 5-arm loop
// ---------------------------------------------------------------------------

#[test]
fn deliberation_arm_summary_handles_empty_arm_and_reversals_exceeding_rescues() {
    let empty = DeliberationArmAccumulator::default();
    let empty_summary = summarize_deliberation_arm(&empty).unwrap();
    assert_eq!(empty_summary.correct, 0);
    assert_eq!(empty_summary.questions, 0);
    assert_eq!(empty_summary.accuracy, 0.0);
    assert_eq!(empty_summary.cases_all_correct, 0);
    assert_eq!(empty_summary.cases, 0);
    assert_eq!(empty_summary.case_accuracy, 0.0);
    assert_eq!(empty_summary.net_gain_vs_single, 0);
    assert_eq!(empty_summary.median_ms, 0.0);
    assert_eq!(empty_summary.mean_ms, 0.0);

    // Reversals exceed rescues -> negative net_gain_vs_single
    let regressed = DeliberationArmAccumulator {
        correct: 10,
        questions: 20,
        cases_all_correct: 6,
        cases: 20,
        rescues_vs_single: 2,
        reversals_vs_single: 4,
        triggered_stage2_cases: 10,
        decision_output_tokens: 0,
        rider_generated_tokens: 16,
        latencies_ms: vec![1.0, 2.5, 4.785, 9.0],
    };
    let summary = summarize_deliberation_arm(&regressed).unwrap();
    assert_eq!(summary.accuracy, 0.5);
    assert_eq!(summary.case_accuracy, 0.3);
    assert_eq!(summary.rescues_vs_single, 2);
    assert_eq!(summary.reversals_vs_single, 4);
    assert_eq!(summary.net_gain_vs_single, -2);
    assert_eq!(summary.decision_output_tokens, 0);
    assert_eq!(summary.rider_generated_tokens, 16);
    assert_eq!(summary.median_ms, 3.64);
    assert_eq!(summary.mean_ms, 4.32);

    // Reject non-finite latencies
    let bad = DeliberationArmAccumulator {
        latencies_ms: vec![f64::NAN],
        ..DeliberationArmAccumulator::default()
    };
    assert!(summarize_deliberation_arm(&bad).is_err());
}

#[tokio::test]
async fn micro_deliberation_dry_run_and_gpu_guard() {
    let suite_path =
        repo_root().join("unridden/examples/usecases/candidate-span-and-date-extraction.json");
    let dry_opts = BenchmarkMicroDeliberationOptions {
        suites: vec![suite_path.clone()],
        dry_run: true,
        allow_gpu: false,
        ..BenchmarkMicroDeliberationOptions::default()
    };
    let dry = run_benchmark_micro_deliberation(&dry_opts).await.unwrap();
    assert_eq!(dry["dry_run"], true);
    let suite_row = &dry["suites"][0];
    assert_eq!(suite_row["suite"], "candidate-span-and-date-extraction");
    assert!(suite_row["cases"].as_u64().unwrap() > 0);
    assert!(suite_row["total_aux_questions"].as_u64().unwrap() > 0);

    // Without --dry-run and without --allow-gpu -> exit 2 config error
    let guarded_opts = BenchmarkMicroDeliberationOptions {
        suites: vec![suite_path],
        dry_run: false,
        allow_gpu: false,
        ..BenchmarkMicroDeliberationOptions::default()
    };
    let err = run_benchmark_micro_deliberation(&guarded_opts)
        .await
        .unwrap_err();
    assert_eq!(err.exit_code(), 2);
    assert!(err.to_string().contains("--allow-gpu"));
}

struct FakeDeliberationService {
    final_block: u64,
    next_id: Mutex<usize>,
    created: Mutex<Vec<String>>,
    deleted: Mutex<Vec<String>>,
}

impl FakeDeliberationService {
    fn new(final_block: u64) -> Self {
        Self {
            final_block,
            next_id: Mutex::new(0),
            created: Mutex::new(Vec::new()),
            deleted: Mutex::new(Vec::new()),
        }
    }

    fn alloc_id(&self, prefix: &str) -> String {
        let mut guard = self.next_id.lock().unwrap();
        *guard += 1;
        let id = format!("{prefix}_{}", *guard);
        self.created.lock().unwrap().push(id.clone());
        id
    }
}

impl DeliberationBackend for FakeDeliberationService {
    async fn decide(
        &self,
        request: V2DecisionRequest,
    ) -> std::result::Result<V2DecisionResponse, DeliberationError> {
        assert_eq!(request.readout.completed_blocks, self.final_block);
        let is_rider_ctx = request.questions.values().any(|q| {
            serde_json::to_string(q)
                .unwrap_or_default()
                .contains("Intermediate scratchpad:")
        });
        let is_stage2_disc = request.snapshot.id.starts_with("se_")
            || request.questions.values().any(|q| {
                serde_json::to_string(q)
                    .unwrap_or_default()
                    .contains("Stage-1 verification:")
            });

        let mut answers = OrderedMap::new();
        let mut suffix_tokens = OrderedMap::new();
        for (qid, _) in request.questions.iter() {
            suffix_tokens.insert(qid.to_owned(), 8u64);
            match qid {
                "mode" => {
                    // Single pass picks wrong "absolute_full"; discrete Stage-2 rescues to
                    // "ambiguous_review"; micro_rider reverses or gets wrong.
                    let chosen = if is_stage2_disc {
                        "ambiguous_review"
                    } else if is_rider_ctx {
                        "relative"
                    } else {
                        "absolute_full"
                    };
                    let mut probs = OrderedMap::new();
                    probs.insert(
                        "absolute_full".to_owned(),
                        if chosen == "absolute_full" { 0.8 } else { 0.1 },
                    );
                    probs.insert(
                        "ambiguous_review".to_owned(),
                        if chosen == "ambiguous_review" {
                            0.8
                        } else {
                            0.1
                        },
                    );
                    probs.insert(
                        "relative".to_owned(),
                        if chosen == "relative" { 0.8 } else { 0.1 },
                    );
                    answers.insert(
                        qid.to_owned(),
                        GateAnswer::Choice(ChoiceAnswer {
                            choice: chosen.to_owned(),
                            probabilities: probs,
                            confidence: 0.8,
                        }),
                    );
                }
                "convention_recoverable" => {
                    // Single pass correctly says false (p=0.1); micro_rider reverses it to true (p=0.9)!
                    let p_true = if is_rider_ctx { 0.9 } else { 0.1 };
                    answers.insert(
                        qid.to_owned(),
                        GateAnswer::Noul(NoulAnswer { noul: p_true }),
                    );
                }
                _ => {
                    let mut probs = OrderedMap::new();
                    probs.insert("not_1_15".to_owned(), 0.9);
                    answers.insert(
                        qid.to_owned(),
                        GateAnswer::Choice(ChoiceAnswer {
                            choice: "not_1_15".to_owned(),
                            probabilities: probs,
                            confidence: 0.9,
                        }),
                    );
                }
            }
        }
        Ok(V2DecisionResponse {
            model: GEMMA.to_owned(),
            answers,
            usage: DecisionUsage {
                input_tokens: 16,
                output_tokens: 0,
            },
            snapshot_usage: SnapshotUsage {
                requested_parent: request.snapshot.id.clone(),
                effective_parent: request.snapshot.id,
                promotion: Promotion::None,
                profile: FULL_PROFILE.to_owned(),
                suffix_tokens,
                block_tokens: BlockTokens {
                    lower: 16,
                    upper: 0,
                },
                reused_prefix_tokens: 32,
                restored_bytes: 0,
                timing: SnapshotTiming {
                    restore_ms: 0.1,
                    promotion_ms: 0.0,
                    inference_ms: 1.0,
                },
                readout_source: None,
                child: None,
            },
        })
    }

    async fn state_eval(
        &self,
        _request: StateEvaluationRequest,
    ) -> std::result::Result<StateEvaluationOutcome, DeliberationError> {
        Ok(StateEvaluationOutcome {
            child: Some(self.alloc_id("se")),
        })
    }

    async fn ride(
        &self,
        request: RiderRequest,
    ) -> std::result::Result<RiderOutcome, DeliberationError> {
        Ok(RiderOutcome {
            text: "date=04/05/2026".to_owned(),
            output_tokens: request.max_tokens.min(6),
        })
    }

    async fn delete(&self, snapshot_id: &str) -> std::result::Result<(), DeliberationError> {
        self.deleted.lock().unwrap().push(snapshot_id.to_owned());
        Ok(())
    }
}

impl MicroDeliberationService for FakeDeliberationService {
    fn model_sha256(&self) -> String {
        "a".repeat(64)
    }

    fn runtime_sha256(&self) -> String {
        "b".repeat(64)
    }

    fn profile_name(&self) -> String {
        FULL_PROFILE.to_owned()
    }

    fn final_block(&self) -> u64 {
        self.final_block
    }

    async fn create_context_snapshot(
        &self,
        _state: &Value,
        checkpoint: u64,
        _ttl_seconds: u64,
    ) -> sidepull::bench::Result<String> {
        assert_eq!(checkpoint, self.final_block);
        Ok(self.alloc_id("ctx"))
    }
}

#[tokio::test]
async fn micro_deliberation_five_arm_loop_tracks_rescues_reversals_and_cleanup() {
    let suite = Suite {
        slug: "synthetic-date".to_owned(),
        family: "date_span".to_owned(),
        source: vec!["unit-test".to_owned()],
        description: "synthetic deliberation arm check".to_owned(),
        path: PathBuf::from("synthetic.json"),
        sha256: "c".repeat(64),
        cases: vec![SuiteCase {
            name: "ambiguous-date".to_owned(),
            difficulty: "hard".to_owned(),
            rationale: "tests stage-2 rescue and rider reversal".to_owned(),
            request: json!({
                "state": "Shipped on 04/05/2026.",
                "questions": {
                    "mode": {
                        "type": "choice",
                        "instructions": "Classify the date expression.",
                        "criteria": {
                            "absolute_full": "Full unambiguous date",
                            "ambiguous_review": "Ambiguous numeric format",
                            "relative": "Relative date"
                        }
                    },
                    "convention_recoverable": {
                        "type": "noul",
                        "instructions": "Is DD/MM vs MM/DD recoverable from the state?"
                    }
                }
            }),
            targets: vec![
                SuiteTarget {
                    qid: "mode".to_owned(),
                    kind: "choice".to_owned(),
                    expected: Gold::Choice("ambiguous_review".to_owned()),
                    tolerance: 0,
                },
                SuiteTarget {
                    qid: "convention_recoverable".to_owned(),
                    kind: "noul".to_owned(),
                    expected: Gold::Noul(false),
                    tolerance: 0,
                },
            ],
            rankings: Vec::new(),
        }],
    };

    let service = FakeDeliberationService::new(42);
    let report = run_micro_deliberation_with_service(
        &service,
        Path::new("fake-e4b.gguf"),
        &[suite],
        DEFAULT_DELIBERATION_ARMS,
    )
    .await
    .unwrap();

    assert_eq!(report["final_block"], 42);
    assert_eq!(report["profile"], FULL_PROFILE);

    let overall = &report["overall"];
    // single_pass: 1/2 (mode wrong, convention_recoverable right)
    assert_eq!(overall["single_pass"]["correct"], 1);
    assert_eq!(overall["single_pass"]["questions"], 2);
    assert_eq!(overall["single_pass"]["decision_output_tokens"], 0);
    assert_eq!(overall["single_pass"]["rider_generated_tokens"], 0);

    // discrete arms trigger stage 2 and rescue `mode` (+1 net)
    for arm in ["discrete_state_eval", "discrete_context_instr"] {
        assert_eq!(overall[arm]["correct"], 2);
        assert_eq!(overall[arm]["rescues_vs_single"], 1);
        assert_eq!(overall[arm]["reversals_vs_single"], 0);
        assert_eq!(overall[arm]["net_gain_vs_single"], 1);
        assert_eq!(overall[arm]["triggered_stage2_cases"], 1);
        assert_eq!(overall[arm]["decision_output_tokens"], 0);
        assert_eq!(overall[arm]["rider_generated_tokens"], 0);
    }

    // micro_rider arms reverse `convention_recoverable` (reversals=1 > rescues=0 -> net = -1)
    for arm in ["micro_rider_8", "micro_rider_16"] {
        assert_eq!(overall[arm]["correct"], 0);
        assert_eq!(overall[arm]["rescues_vs_single"], 0);
        assert_eq!(overall[arm]["reversals_vs_single"], 1);
        assert_eq!(overall[arm]["net_gain_vs_single"], -1);
        assert_eq!(overall[arm]["decision_output_tokens"], 0);
        assert_eq!(overall[arm]["rider_generated_tokens"], 6);
    }

    // Every created context and state_eval child snapshot was deleted
    let created: HashSet<String> = service.created.lock().unwrap().iter().cloned().collect();
    let deleted: HashSet<String> = service.deleted.lock().unwrap().iter().cloned().collect();
    assert_eq!(created, deleted);
}

#[tokio::test]
async fn micro_deliberation_uses_single_pass_baseline_regardless_of_arm_order() {
    let suite = Suite {
        slug: "synthetic-date".to_owned(),
        family: "date_span".to_owned(),
        source: vec!["unit-test".to_owned()],
        description: "synthetic deliberation arm ordering check".to_owned(),
        path: PathBuf::from("synthetic.json"),
        sha256: "c".repeat(64),
        cases: vec![SuiteCase {
            name: "ambiguous-date".to_owned(),
            difficulty: "hard".to_owned(),
            rationale: "tests baseline selection when single_pass is not first".to_owned(),
            request: json!({
                "state": "Shipped on 04/05/2026.",
                "questions": {
                    "mode": {
                        "type": "choice",
                        "instructions": "Classify the date expression.",
                        "criteria": {
                            "absolute_full": "Full unambiguous date",
                            "ambiguous_review": "Ambiguous numeric format",
                            "relative": "Relative date"
                        }
                    },
                    "convention_recoverable": {
                        "type": "noul",
                        "instructions": "Is DD/MM vs MM/DD recoverable from the state?"
                    }
                }
            }),
            targets: vec![
                SuiteTarget {
                    qid: "mode".to_owned(),
                    kind: "choice".to_owned(),
                    expected: Gold::Choice("ambiguous_review".to_owned()),
                    tolerance: 0,
                },
                SuiteTarget {
                    qid: "convention_recoverable".to_owned(),
                    kind: "noul".to_owned(),
                    expected: Gold::Noul(false),
                    tolerance: 0,
                },
            ],
            rankings: Vec::new(),
        }],
    };
    let custom_arms = [
        DEFAULT_DELIBERATION_ARMS[1], // discrete_state_eval before single_pass
        DEFAULT_DELIBERATION_ARMS[0], // single_pass second
        DEFAULT_DELIBERATION_ARMS[3], // micro_rider_8 third
    ];
    let service = FakeDeliberationService::new(42);
    let report = run_micro_deliberation_with_service(
        &service,
        Path::new("fake-e4b.gguf"),
        &[suite],
        &custom_arms,
    )
    .await
    .unwrap();
    let overall = &report["overall"];
    assert_eq!(overall["single_pass"]["rescues_vs_single"], 0);
    assert_eq!(overall["single_pass"]["reversals_vs_single"], 0);
    assert_eq!(overall["single_pass"]["net_gain_vs_single"], 0);
    assert_eq!(overall["discrete_state_eval"]["rescues_vs_single"], 1);
    assert_eq!(overall["discrete_state_eval"]["reversals_vs_single"], 0);
    assert_eq!(overall["discrete_state_eval"]["net_gain_vs_single"], 1);
    assert_eq!(overall["micro_rider_8"]["rescues_vs_single"], 0);
    assert_eq!(overall["micro_rider_8"]["reversals_vs_single"], 1);
    assert_eq!(overall["micro_rider_8"]["net_gain_vs_single"], -1);
}

// ---------------------------------------------------------------------------
// 4. Tetris core mechanics, real-time physics, and ADR 0010 boundary
// ---------------------------------------------------------------------------

#[test]
fn tetris_board_mechanics_placements_clear_prune_strategy_and_plans() {
    let counts: HashMap<char, usize> = Piece::ALL
        .iter()
        .map(|&p| (p.as_char(), placements(&empty_board(), p).len()))
        .collect();
    assert_eq!(counts[&'I'], 17);
    assert_eq!(counts[&'O'], 9);
    assert_eq!(counts[&'T'], 34);
    assert_eq!(counts[&'S'], 17);
    assert_eq!(counts[&'Z'], 17);
    assert_eq!(counts[&'J'], 34);
    assert_eq!(counts[&'L'], 34);

    // Horizontal I clears the bottom row
    let mut board = empty_board();
    for cell in &mut board[HEIGHT - 1][4..WIDTH] {
        *cell = '#';
    }
    let flat = placements(&board, Piece::I)
        .into_iter()
        .find(|p| p.key == "r0c0")
        .unwrap();
    assert_eq!(flat.features.lines, 1);
    assert!(flat.board.iter().flatten().all(|&ch| ch == '.'));

    // Strategy filter keeps the well open when 3 rows are ready
    let mut well_board = empty_board();
    for row in well_board.iter_mut().skip(HEIGHT - 3) {
        for cell in row.iter_mut().take(WIDTH - 1) {
            *cell = '#';
        }
        row[WELL] = '.';
    }
    let kept = strategy_filter(&well_board, &placements(&well_board, Piece::I));
    assert!(!kept.is_empty());
    assert!(
        kept.iter()
            .all(|p| !p.cells.iter().any(|&(_, c)| c == WELL))
    );
    assert!(kept.iter().all(|p| p.features.new_holes == 0));

    // Prune keeps only Pareto non-dominated placements
    let cands = placements(&empty_board(), Piece::T);
    let pruned = prune(&cands);
    assert!(!pruned.is_empty() && pruned.len() < cands.len());
    let kept_keys: HashSet<&str> = pruned.iter().map(|p| p.key.as_str()).collect();
    for p in &cands {
        if !kept_keys.contains(p.key.as_str()) {
            assert!(pruned.iter().any(|q| dominates(&q.features, &p.features)));
        }
    }

    // Two-move lookahead plans
    let (plans, parts) = two_move_plans(&empty_board(), Piece::T, Piece::I);
    assert_eq!(plans.len(), parts.len());
    assert!(plans.len() > 100);
    let kept_plans = prune(&plans);
    assert!((1..=26).contains(&kept_plans.len()));
    let (first, second) = &parts[&kept_plans[0].key];
    assert_eq!(kept_plans[0].key, format!("{}+{}", first.key, second.key));
    assert_eq!(kept_plans[0].board, second.board);
    assert!(
        placements(&empty_board(), Piece::T)
            .iter()
            .any(|p| p.key == first.key)
    );
}

#[test]
fn tetris_realtime_physics_and_nes_shift_schedules() {
    assert_eq!(shift_frames(3, MovementMode::Das, 15.0, 0), vec![0, 16, 22]);
    assert_eq!(
        shift_frames(3, MovementMode::Charged, 15.0, 16),
        vec![0, 6, 12]
    );
    assert_eq!(
        shift_frames(3, MovementMode::Charged, 15.0, 10),
        vec![6, 12, 18]
    );
    assert_eq!(shift_frames(3, MovementMode::Tap, 15.0, 0), vec![0, 4, 8]);
    assert_eq!(shift_frames(2, MovementMode::Tap, 60.0, 0), vec![0, 2]);

    let board = empty_board();
    let target = placements(&board, Piece::T).pop().unwrap();

    // On time at level 0
    let (landed, matched, info) =
        realtime_landing(&board, &target, 0.3, 0, MovementMode::Das, 15.0, 0);
    assert!(matched);
    assert_eq!(landed.key, target.key);
    assert_eq!(info.outcome, "on time");

    // Too slow at level 18 locks at spawn columns {3, 4, 5}
    let (slow_landed, slow_matched, slow_info) =
        realtime_landing(&board, &target, 1.5, 18, MovementMode::Das, 15.0, 0);
    assert!(!slow_matched);
    assert_eq!(slow_info.outcome, "landed before the decision");
    let cols: HashSet<usize> = slow_landed.cells.iter().map(|&(_, c)| c).collect();
    assert_eq!(cols, HashSet::from([3, 4, 5]));

    // At level 29, 15Hz tapping reaches r0c0 while DAS misses
    let i_target = placements(&board, Piece::I)
        .into_iter()
        .find(|p| p.key == "r0c0")
        .unwrap();
    let (_, held_ok, held_info) =
        realtime_landing(&board, &i_target, 0.0, 29, MovementMode::Das, 15.0, 0);
    let (_, tapped_ok, _) =
        realtime_landing(&board, &i_target, 0.0, 29, MovementMode::Tap, 15.0, 0);
    assert!(!held_ok && held_info.outcome != "on time");
    assert!(tapped_ok);
}

struct FakeTetrisClient {
    api: TetrisApi,
    decision_bodies: Vec<Value>,
    exchanges: Vec<Value>,
    calls: usize,
    tokens: u64,
    budget_fail_above: Option<usize>,
    flush_count: usize,
    closed: bool,
}

impl FakeTetrisClient {
    fn new(api: TetrisApi) -> Self {
        Self {
            api,
            decision_bodies: Vec::new(),
            exchanges: Vec::new(),
            calls: 0,
            tokens: 0,
            budget_fail_above: None,
            flush_count: 0,
            closed: false,
        }
    }
}

impl DecisionClient for FakeTetrisClient {
    async fn decide(
        &mut self,
        state: &str,
        questions: &Map<String, Value>,
        keep: bool,
    ) -> sidepull::tetris::Result<Map<String, Value>> {
        if let Some(limit) = self.budget_fail_above {
            for q in questions.values() {
                if q["type"] == "choice"
                    && q["criteria"].as_object().is_some_and(|m| m.len() > limit)
                {
                    return Err(TetrisError::budget("422 budget_error"));
                }
            }
        }
        let body = json!({
            "state": state,
            "questions": Value::Object(questions.clone()),
            "keep": keep,
        });
        self.decision_bodies.push(body.clone());

        let mut answers = Map::new();
        for (index, (qid, question)) in questions.iter().enumerate() {
            if question["type"] == "choice" {
                let keys: Vec<&str> = question["criteria"]
                    .as_object()
                    .unwrap()
                    .keys()
                    .map(String::as_str)
                    .collect();
                let mut probs = Map::new();
                for k in &keys {
                    probs.insert((*k).to_owned(), json!(1.0 / keys.len() as f64));
                }
                answers.insert(
                    qid.clone(),
                    json!({
                        "type": "choice",
                        "choice": keys.last().unwrap(),
                        "probabilities": Value::Object(probs),
                        "confidence": 1.0 / keys.len() as f64,
                    }),
                );
            } else {
                answers.insert(
                    qid.clone(),
                    json!({
                        "type": "score",
                        "score": index as f64,
                        "probabilities": {},
                        "legend": {},
                        "confidence": 1.0,
                    }),
                );
            }
        }
        let resp = json!({
            "answers": Value::Object(answers.clone()),
            "usage": {"input_tokens": 10, "output_tokens": 0},
        });
        self.exchanges.push(json!({
            "method": "POST",
            "path": "/v2/decisions",
            "status": 200,
            "ms": 1.0,
            "request": body,
            "response": resp,
        }));
        self.calls += 1;
        self.tokens += 10;
        Ok(answers)
    }

    async fn flush(&mut self) {
        self.flush_count += 1;
    }

    async fn close(&mut self) {
        self.closed = true;
    }

    fn clear_exchanges(&mut self) {
        self.exchanges.clear();
    }

    fn exchanges(&self) -> Vec<Value> {
        self.exchanges.clone()
    }

    fn stats(&self) -> ClientStats {
        ClientStats {
            api: self.api,
            calls: self.calls,
            tokens: self.tokens,
            seconds: 0.05,
        }
    }
}

struct DeterministicHooks {
    clock: f64,
    choose_step: f64,
    enum_step: f64,
    flush_step: f64,
    observed: Vec<Status>,
}

impl DeterministicHooks {
    fn new(choose_step: f64) -> Self {
        Self {
            clock: 0.0,
            choose_step,
            enum_step: 0.0,
            flush_step: 0.0,
            observed: Vec::new(),
        }
    }
}

impl GameHooks for DeterministicHooks {
    fn monotonic(&mut self) -> f64 {
        self.clock
    }

    fn unix_time(&mut self) -> f64 {
        0.0
    }

    fn on_enumerate_candidates(&mut self) {
        self.clock += self.enum_step;
    }

    fn on_choose_observe(&mut self, status: Status) {
        self.observed.push(status);
    }

    fn on_choose_complete(&mut self) {
        self.clock += self.choose_step;
    }

    fn on_flush_complete(&mut self) {
        self.clock += self.flush_step;
    }
}

fn realtime_test_options(trace: PathBuf) -> PlayTetrisOptions {
    PlayTetrisOptions {
        agent: TetrisAgent::Choice,
        url: Some("http://fake".to_owned()),
        api: TetrisApi::V2,
        seed: 0,
        max_pieces: 6,
        hints: false,
        rules: false,
        realtime: true,
        start_level: 0,
        prune: true,
        compact: true,
        lookahead: false,
        movement: MovementMode::Tap,
        tap_hz: 30.0,
        static_state: true,
        dense_board: true,
        nes_delays: true,
        pipeline: true,
        watch: false,
        delay: 0.0,
        verbose: false,
        trace: Some(trace),
        timeout_secs: 60.0,
    }
}

#[tokio::test]
async fn tetris_adr0010_every_policy_gets_only_legally_visible_information() {
    let tmp = tempdir().unwrap();
    let cases = [
        (TetrisAgent::Choice, false, false),
        (TetrisAgent::Choice, true, true),
        (TetrisAgent::Pruned, false, false),
        (TetrisAgent::Pruned, true, true),
        (TetrisAgent::Strategy, false, true),
        (TetrisAgent::Score, false, false),
        (TetrisAgent::Heuristic, false, false),
        (TetrisAgent::Rules, false, false),
        (TetrisAgent::Random, false, false),
    ];

    for (idx, (agent, lookahead, needs_preview)) in cases.into_iter().enumerate() {
        let trace = tmp.path().join(format!("policy-{idx}.jsonl"));
        let mut opts = realtime_test_options(trace.clone());
        opts.agent = agent;
        opts.lookahead = lookahead;

        let mut hooks = DeterministicHooks::new(0.05);
        let mut client = FakeTetrisClient::new(TetrisApi::V2);
        let _ = run_game_with_hooks(&opts, Some(&mut client), BagStream::new(0), &mut hooks)
            .await
            .unwrap();
        assert!(client.closed);

        let lines: Vec<Value> = fs::read_to_string(&trace)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines[0]["information_rules"], INFORMATION_RULES);
        let moves: Vec<&Value> = lines.iter().filter(|r| r["type"] == "move").collect();
        assert_eq!(moves.len(), 6);
        assert_eq!(hooks.observed.len(), 6);

        for (mv, status) in moves.iter().zip(hooks.observed.iter()) {
            let timing = &mv["realtime"];
            let start = timing["decision_start_s"].as_f64().unwrap();
            let board_avail = timing["board_available_s"].as_f64().unwrap();
            let piece_avail = timing["piece_available_s"].as_f64().unwrap();
            let next_avail = timing["next_piece_available_s"].as_f64().unwrap();
            assert!(start >= board_avail);
            assert!(start >= piece_avail);
            let visible = start >= next_avail;
            assert_eq!(timing["next_piece_visible"].as_bool().unwrap(), visible);
            assert_eq!(status.next_piece.is_some(), visible);
            assert_eq!(
                mv["next_piece"].as_str(),
                status.next_piece.map(Piece::as_str)
            );
            if needs_preview {
                assert!(visible);
                assert!(timing["head_start_ms"].as_f64().unwrap() <= 0.0);
            }
        }
        if !needs_preview {
            assert!(
                moves[1..]
                    .iter()
                    .any(|m| m["realtime"]["head_start_ms"].as_f64().unwrap() > 0.0)
            );
            assert!(hooks.observed[1..].iter().any(|s| s.next_piece.is_none()));
        }
    }
}

#[tokio::test]
async fn tetris_adr0010_unrevealed_piece_cannot_change_request_or_observation() {
    let tmp = tempdir().unwrap();
    let mut second_moves = Vec::new();
    for hidden in [Piece::J, Piece::L] {
        let trace = tmp.path().join(format!("hidden-{hidden}.jsonl"));
        let mut opts = realtime_test_options(trace.clone());
        opts.max_pieces = 2;
        let mut hooks = DeterministicHooks::new(0.05);
        let mut client = FakeTetrisClient::new(TetrisApi::V2);
        let stream = [Piece::T, Piece::I, hidden].into_iter();
        let _ = run_game_with_hooks(&opts, Some(&mut client), stream, &mut hooks)
            .await
            .unwrap();
        let moves: Vec<Value> = fs::read_to_string(&trace)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str::<Value>(l).unwrap())
            .filter(|r| r["type"] == "move")
            .collect();
        assert_eq!(moves.len(), 2);
        assert!(moves[1]["next_piece"].is_null());
        assert!(moves[1]["realtime"]["head_start_ms"].as_f64().unwrap() > 0.0);
        second_moves.push(moves[1].clone());
    }
    assert_eq!(second_moves[0]["exchanges"], second_moves[1]["exchanges"]);
    assert_eq!(second_moves[0]["pick"], second_moves[1]["pick"]);
    assert_eq!(
        second_moves[0]["board_after"],
        second_moves[1]["board_after"]
    );
}

#[tokio::test]
async fn tetris_adr0010_scheduling_cleanup_candidate_work_and_preview_refusals() {
    // Scheduling waits for an occupied agent
    for pipeline in [false, true] {
        for needs_preview in [false, true] {
            approx(
                decision_start(2.0, 1.0, 1.8, 2.4, pipeline, needs_preview),
                2.4,
                1e-12,
            );
        }
    }
    // No entry delay -> no confirmed-board head start
    approx(decision_start(2.0, 1.0, 2.0, 1.1, true, false), 2.0, 1e-12);

    // Cleanup occupies agent before next decision & candidate enumeration counts toward compute_ms
    let tmp = tempdir().unwrap();
    let trace = tmp.path().join("cleanup.jsonl");
    let mut opts = realtime_test_options(trace.clone());
    opts.max_pieces = 3;
    let mut hooks = DeterministicHooks::new(0.05);
    hooks.enum_step = 0.02;
    hooks.flush_step = 0.30;
    let mut client = FakeTetrisClient::new(TetrisApi::V2);
    let _ = run_game_with_hooks(&opts, Some(&mut client), BagStream::new(0), &mut hooks)
        .await
        .unwrap();
    let moves: Vec<Value> = fs::read_to_string(&trace)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .filter(|r| r["type"] == "move")
        .collect();
    assert_eq!(moves[0]["realtime"]["compute_ms"], 70.0);
    for pair in moves.windows(2) {
        assert_eq!(pair[0]["realtime"]["cleanup_ms"], 300.0);
        let prev_ready = pair[0]["realtime"]["decision_ready_s"].as_f64().unwrap();
        let next_start = pair[1]["realtime"]["decision_start_s"].as_f64().unwrap();
        assert!(next_start >= prev_ready + 0.3 - 0.000_002);
    }

    // Preview-dependent policies refuse an unseen preview
    let unseen = Status {
        score: 0,
        level: 0,
        lines: 0,
        next_piece: None,
        since_i: 0,
    };
    let err = strategy_state(&empty_board(), Piece::T, unseen).unwrap_err();
    assert!(err.to_string().contains("visible next-piece preview"));
    let mut rng = PythonRandom::new(0);
    let mut fake = FakeTetrisClient::new(TetrisApi::V2);
    let mut look_opts = realtime_test_options(tmp.path().join("unused.jsonl"));
    look_opts.lookahead = true;
    let err = choose_plan(
        &look_opts,
        Some(&mut fake),
        &mut rng,
        &empty_board(),
        Piece::T,
        unseen,
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("visible next-piece preview"));

    // Turn-based play sees current spawn preview and realtime is null
    for pipeline in [false, true] {
        let tb_trace = tmp.path().join(format!("turn-{pipeline}.jsonl"));
        let mut tb_opts = realtime_test_options(tb_trace.clone());
        tb_opts.realtime = false;
        tb_opts.pipeline = pipeline;
        tb_opts.lookahead = true;
        let mut fake_tb = FakeTetrisClient::new(TetrisApi::V2);
        let _ = run_game(&tb_opts, Some(&mut fake_tb)).await.unwrap();
        let tb_moves: Vec<Value> = fs::read_to_string(&tb_trace)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str::<Value>(l).unwrap())
            .filter(|r| r["type"] == "move")
            .collect();
        assert_eq!(tb_moves.len(), 6);
        assert!(tb_moves.iter().all(|m| m["next_piece"].is_string()));
        assert!(tb_moves.iter().all(|m| m["realtime"].is_null()));
    }
}

#[tokio::test]
async fn tetris_knockout_budget_halving_score_and_lookahead_prompts() {
    let board = empty_board();
    let t_cands = placements(&board, Piece::T);

    // 34 T placements -> g0, g1, final; each criteria <= 26; fake picks last option
    let mut client = FakeTetrisClient::new(TetrisApi::V2);
    let (pick, note, detail) = choose_choice(
        &mut client,
        &board,
        Piece::T,
        &t_cands,
        false,
        false,
        false,
        None,
    )
    .await
    .unwrap();
    assert!(note.starts_with("knockout"));
    let round_names: Vec<&str> = detail["rounds"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["name"].as_str().unwrap())
        .collect();
    assert_eq!(round_names, vec!["g0", "g1", "final"]);
    for body in &client.decision_bodies {
        for q in body["questions"].as_object().unwrap().values() {
            let n = q["criteria"].as_object().unwrap().len();
            assert!((2..=26).contains(&n));
        }
    }
    assert_eq!(pick.key, t_cands.last().unwrap().key);

    // BudgetError causes knockout to halve group size (26 -> 13 -> 6)
    let mut tight = FakeTetrisClient::new(TetrisApi::V2);
    tight.budget_fail_above = Some(8);
    let (_, tight_note, tight_detail) = choose_choice(
        &mut tight,
        &board,
        Piece::T,
        &t_cands,
        false,
        false,
        false,
        None,
    )
    .await
    .unwrap();
    assert!(tight_note.starts_with("knockout"));
    let first_round_groups = tight_detail["rounds"].as_array().unwrap().len() - 1;
    assert!(first_round_groups >= 5);

    // Score asks one question per placement
    let l_cands = placements(&board, Piece::L);
    let mut score_client = FakeTetrisClient::new(TetrisApi::V2);
    let (score_pick, _, score_detail) =
        choose_score(&mut score_client, &board, Piece::L, &l_cands, true)
            .await
            .unwrap();
    assert_eq!(
        score_detail["scores"].as_object().unwrap().len(),
        l_cands.len()
    );
    assert_eq!(score_pick.key, l_cands.last().unwrap().key);
    let first_q = score_client.decision_bodies[0]["questions"]
        .as_object()
        .unwrap()
        .values()
        .next()
        .unwrap();
    assert!(
        first_q["instructions"]
            .as_str()
            .unwrap()
            .contains("Outcome:")
    );

    // Lookahead choice asks about two-move plans with '+' keys
    let tmp = tempdir().unwrap();
    let trace = tmp.path().join("lookahead.jsonl");
    let mut look_opts = realtime_test_options(trace.clone());
    look_opts.realtime = false;
    look_opts.lookahead = true;
    look_opts.max_pieces = 4;
    let mut look_client = FakeTetrisClient::new(TetrisApi::V2);
    let _ = run_game(&look_opts, Some(&mut look_client)).await.unwrap();
    assert!(!look_client.decision_bodies.is_empty());
    for body in &look_client.decision_bodies {
        for q in body["questions"].as_object().unwrap().values() {
            assert!(
                q["instructions"]
                    .as_str()
                    .unwrap()
                    .contains("two-move plan")
            );
            assert!(
                q["criteria"]
                    .as_object()
                    .unwrap()
                    .keys()
                    .all(|k| k.contains('+'))
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Server-feature tests: mock Axum bench_harness & SidepullTetrisClient
// ---------------------------------------------------------------------------

#[cfg(feature = "server")]
mod server_tests {
    use super::*;
    use axum::{
        Json, Router,
        extract::{Path as AxumPath, State},
        http::{HeaderMap, StatusCode, header},
        response::IntoResponse,
        routing::{delete, get, post},
    };
    use sidepull::{
        bench::{BenchHarnessMode, BenchHarnessOptions, run_bench_harness_clients},
        harness::{HarnessConfig, HarnessService, harness_router},
        tetris::SidepullTetrisClient,
        validate::{HttpClient, InProcessServer},
    };
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    use tokio::net::TcpListener;

    #[derive(Clone)]
    struct MockV2State {
        readout_block: u64,
        profile: String,
        next_snap: Arc<AtomicUsize>,
        live_snaps: Arc<Mutex<HashSet<String>>>,
        models_calls: Arc<AtomicUsize>,
        decision_batches: Arc<Mutex<Vec<usize>>>,
    }

    impl MockV2State {
        fn new(readout_block: u64, profile: &str) -> Self {
            Self {
                readout_block,
                profile: profile.to_owned(),
                next_snap: Arc::new(AtomicUsize::new(0)),
                live_snaps: Arc::new(Mutex::new(HashSet::new())),
                models_calls: Arc::new(AtomicUsize::new(0)),
                decision_batches: Arc::new(Mutex::new(Vec::new())),
            }
        }
    }

    fn answer_questions(questions: &Map<String, Value>) -> Map<String, Value> {
        let mut answers = Map::new();
        for (idx, (qid, q)) in questions.iter().enumerate() {
            match q["type"].as_str().unwrap_or("") {
                "choice" => {
                    let keys: Vec<&str> = q["criteria"]
                        .as_object()
                        .unwrap()
                        .keys()
                        .map(String::as_str)
                        .collect();
                    let mut probs = Map::new();
                    for k in &keys {
                        probs.insert((*k).to_owned(), json!(1.0 / keys.len() as f64));
                    }
                    answers.insert(
                        qid.clone(),
                        json!({
                            "type": "choice",
                            "choice": keys.last().unwrap(),
                            "probabilities": Value::Object(probs),
                            "confidence": 1.0 / keys.len() as f64,
                        }),
                    );
                }
                "score" => {
                    let criteria = q["criteria"].as_array().unwrap();
                    let n = criteria.len();
                    let mut probs = Map::with_capacity(n);
                    let mut legend = Map::with_capacity(n);
                    for (i, criterion) in criteria.iter().enumerate() {
                        let key = i.to_string();
                        probs.insert(key.clone(), json!(1.0 / n as f64));
                        legend.insert(key, criterion.clone());
                    }
                    answers.insert(
                        qid.clone(),
                        json!({
                            "type": "score",
                            "score": ((idx as f64) / 64.0).min((n - 1) as f64),
                            "probabilities": Value::Object(probs),
                            "legend": Value::Object(legend),
                            "confidence": 1.0 / n as f64,
                        }),
                    );
                }
                _ => {
                    answers.insert(qid.clone(), json!({"type": "noul", "noul": 0.75}));
                }
            }
        }
        answers
    }

    fn build_mock_v2_router(state: MockV2State) -> Router {
        async fn health() -> Json<Value> {
            Json(json!({"status": "ok", "model": GEMMA}))
        }

        async fn models(State(st): State<MockV2State>) -> Json<Value> {
            st.models_calls.fetch_add(1, Ordering::SeqCst);
            Json(json!({
                "models": [{
                    "id": GEMMA,
                    "profile": st.profile,
                    "prompt_version": "unridden-gemma-context-v1",
                    "limits": {
                        "context_tokens": 2048,
                        "checkpoints": [st.readout_block],
                        "questions": 32,
                        "vector_rows": 64,
                        "host_bytes": 1_073_741_824u64
                    },
                    "capabilities": {
                        "operations": ["continue", "inspect"],
                        "generation": false,
                        "h18_steering": false,
                        "early_head": "none",
                        "readout_blocks": [st.readout_block],
                        "vectors": ["final", "last_normalized"]
                    }
                }]
            }))
        }

        async fn create_snap(
            State(st): State<MockV2State>,
            Json(body): Json<Value>,
        ) -> (StatusCode, Json<Value>) {
            let n = st.next_snap.fetch_add(1, Ordering::SeqCst) + 1;
            let id = format!("snap_{n:032x}");
            st.live_snaps.lock().unwrap().insert(id.clone());
            let cp = body["checkpoints"][0].as_u64().unwrap_or(st.readout_block);
            (
                StatusCode::OK,
                Json(json!({
                    "snapshots": [{
                        "id": id,
                        "completed_blocks": cp,
                        "boundary": "context",
                        "parent": null,
                        "context_parent": null,
                        "capabilities": ["continue", "inspect"],
                    }],
                    "usage": {"generated_tokens": 0}
                })),
            )
        }

        async fn delete_snap(
            State(st): State<MockV2State>,
            AxumPath(id): AxumPath<String>,
        ) -> Json<Value> {
            st.live_snaps.lock().unwrap().remove(&id);
            Json(json!({"deleted": id, "freed_bytes": 1024}))
        }

        async fn v2_decide(State(st): State<MockV2State>, Json(body): Json<Value>) -> Json<Value> {
            assert_eq!(
                body["readout"]["completed_blocks"].as_u64(),
                Some(st.readout_block)
            );
            let questions = body["questions"].as_object().unwrap();
            st.decision_batches.lock().unwrap().push(questions.len());
            let answers = answer_questions(questions);
            let parent = body["snapshot"]["id"].as_str().unwrap().to_owned();
            let mut suffix = Map::new();
            for qid in questions.keys() {
                suffix.insert(qid.clone(), json!(12));
            }
            Json(json!({
                "model": GEMMA,
                "answers": Value::Object(answers),
                "usage": {"input_tokens": questions.len() * 12, "output_tokens": 0},
                "snapshot_usage": {
                    "requested_parent": parent,
                    "effective_parent": body["snapshot"]["id"],
                    "promotion": "none",
                    "profile": st.profile,
                    "suffix_tokens": Value::Object(suffix),
                    "block_tokens": {"lower": questions.len() * 12, "upper": 0},
                    "reused_prefix_tokens": 48,
                    "restored_bytes": 0,
                    "timing": {"restore_ms": 0.1, "promotion_ms": 0.0, "inference_ms": 0.5}
                }
            }))
        }

        Router::new()
            .route("/health", get(health))
            .route("/v2/models", get(models))
            .route("/v2/snapshots", post(create_snap))
            .route("/v2/snapshots/{id}", delete(delete_snap))
            .route("/v2/decisions", post(v2_decide))
            .with_state(state)
    }

    #[tokio::test]
    async fn bench_harness_runs_automatic_and_manual_against_real_harness_router() {
        // Start mock /v2 backend on an ephemeral loopback TCP port so HarnessService
        // talks to it over real loopback HTTP, and drive HarnessService in-process.
        let v2_state = MockV2State::new(42, FULL_PROFILE);
        let v2_app = build_mock_v2_router(v2_state.clone());
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let backend_task = tokio::spawn(async move {
            let _ = axum::serve(listener, v2_app).await;
        });
        let backend_url = format!("http://{addr}");

        let cfg = HarnessConfig {
            backend_url: backend_url.clone(),
            automatic_enabled: true,
            ..HarnessConfig::default()
        };
        let service = Arc::new(HarnessService::new(cfg).unwrap());
        let front_app = harness_router(service);
        let front_server = InProcessServer::start(front_app);

        let front_client = HttpClient::in_process(front_server, "127.0.0.1");
        let backend_client =
            HttpClient::from_origin(&backend_url, None, std::time::Duration::from_secs(30))
                .unwrap();

        let tmp = tempdir().unwrap();

        // Pairs < 10 must be rejected with exit code 2
        let invalid_opts = BenchHarnessOptions {
            pairs: 5,
            capture_pairs: 1,
            output: tmp.path().join("invalid.json"),
            hello: repo_root().join("unridden/examples/hello.json"),
            guardrail_suite: repo_root()
                .join("unridden/examples/usecases/guardrail-policy-gates.json"),
            ..BenchHarnessOptions::default()
        };
        let err = run_bench_harness_clients(&front_client, &backend_client, "tcp", &invalid_opts)
            .await
            .unwrap_err();
        assert_eq!(err.exit_code(), 2);

        // Run both automatic and manual modes end-to-end
        for mode in [BenchHarnessMode::Automatic, BenchHarnessMode::Manual] {
            let out_path = tmp.path().join(format!("{}.json", mode.as_str()));
            let opts = BenchHarnessOptions {
                front: "http://127.0.0.1".to_owned(),
                backend: backend_url.clone(),
                backend_uds: None,
                pairs: 10,
                capture_pairs: 2,
                mode,
                output: out_path.clone(),
                hello: repo_root().join("unridden/examples/hello.json"),
                guardrail_suite: repo_root()
                    .join("unridden/examples/usecases/guardrail-policy-gates.json"),
                timeout_secs: 30.0,
            };
            let report = run_bench_harness_clients(&front_client, &backend_client, "tcp", &opts)
                .await
                .unwrap();
            assert_eq!(report["transport"], "tcp");
            assert_eq!(report["mode"], mode.as_str());
            for case_name in ["simple", "complex"] {
                let case = &report["cases"][case_name];
                assert_eq!(case["profile"], FULL_PROFILE);
                assert_eq!(case["checkpoint"], 42);
                assert_eq!(case["answer_parity"], true);
                assert_eq!(case["warm_pairs"], 10);
                assert_eq!(case["capture_pairs"], 2);
                assert_eq!(case["request_sha256"].as_str().unwrap().len(), 64);
                assert!(case["warm"]["front_local"].is_object());
                assert!(case["capture"]["front_local"].is_null());
                assert_eq!(
                    case["warm"]["paired_median_bootstrap_95_interval_ms"]
                        .as_array()
                        .unwrap()
                        .len(),
                    2
                );
            }
            assert!(out_path.is_file());
        }

        backend_task.abort();
    }

    #[tokio::test]
    async fn bench_harness_rejects_contract_violations_and_cleans_up() {
        #[derive(Clone)]
        struct FaultState {
            fault: String,
            next_id: Arc<AtomicUsize>,
            live_contexts: Arc<Mutex<HashSet<String>>>,
            live_snaps: Arc<Mutex<HashSet<String>>>,
            session_parent: Arc<Mutex<HashMap<String, String>>>,
        }

        impl FaultState {
            fn new(fault: &str, preseeded_unrelated: Option<&str>) -> Self {
                let mut live = HashSet::new();
                if let Some(id) = preseeded_unrelated {
                    live.insert(id.to_owned());
                }
                Self {
                    fault: fault.to_owned(),
                    next_id: Arc::new(AtomicUsize::new(0)),
                    live_contexts: Arc::new(Mutex::new(live)),
                    live_snaps: Arc::new(Mutex::new(HashSet::new())),
                    session_parent: Arc::new(Mutex::new(HashMap::new())),
                }
            }

            fn next_seq(&self) -> usize {
                self.next_id.fetch_add(1, Ordering::SeqCst) + 1
            }
        }

        fn extract_cookie(headers: &HeaderMap) -> Option<String> {
            headers
                .get(header::COOKIE)
                .and_then(|v| v.to_str().ok())
                .and_then(|s| {
                    s.split(';')
                        .find_map(|p| p.trim().strip_prefix("unridden_context="))
                })
                .map(str::to_owned)
        }

        fn apply_answer_fault(fault: &str, body: &Value, resp: &mut Value) {
            let q_len = body["questions"].as_object().map_or(0, Map::len);
            if q_len == 1 {
                match fault {
                    "no-content" => {
                        resp["answers"]["route"] = json!({});
                    }
                    "wrong-answer-type" => {
                        resp["answers"]["route"] = json!({"type": "noul", "noul": 0.7});
                    }
                    "missing-choice" => {
                        resp["answers"]["route"]
                            .as_object_mut()
                            .unwrap()
                            .remove("choice");
                    }
                    "missing-probs" => {
                        resp["answers"]["route"]
                            .as_object_mut()
                            .unwrap()
                            .remove("probabilities");
                    }
                    "invalid-confidence" => {
                        resp["answers"]["route"]["confidence"] = json!(2.0);
                    }
                    "invalid-probability" => {
                        resp["answers"]["route"]["probabilities"]["billing"] = json!(-0.2);
                    }
                    "probability-above-one" => {
                        resp["answers"]["route"]["probabilities"]["billing"] = json!(1.5);
                    }
                    "extra-probability" => {
                        resp["answers"]["route"]["probabilities"]["extra"] = json!(0.1);
                    }
                    "not-an-answer" => {
                        resp["answers"]["route"] = Value::Null;
                    }
                    "extra-answer" => {
                        let copy = resp["answers"]["route"].clone();
                        resp["answers"]["new"] = copy;
                    }
                    "invalid-option" => {
                        resp["answers"]["route"]["choice"] = json!("unknown");
                    }
                    _ => {}
                }
            } else {
                match fault {
                    "score-bad-legend" => {
                        resp["answers"]["severity"]["legend"]["0"] = json!("wrong legend");
                    }
                    "score-out-of-range" => {
                        resp["answers"]["severity"]["score"] = json!(9.0);
                    }
                    "score-invalid-probability" => {
                        resp["answers"]["severity"]["probabilities"]["0"] = json!(-0.1);
                    }
                    "noul-out-of-range" => {
                        resp["answers"]["hz_self_harm"]["noul"] = json!(1.2);
                    }
                    _ => {}
                }
            }
            match fault {
                "absent" => {
                    resp.as_object_mut().unwrap().remove("answers");
                }
                "empty" => {
                    resp["answers"] = json!({});
                }
                "partial" if q_len > 1 => {
                    let map = resp["answers"].as_object_mut().unwrap();
                    let first_key = map.keys().next().unwrap().clone();
                    map.remove(&first_key);
                }
                "rename" if q_len == 1 => {
                    let map = resp["answers"].as_object_mut().unwrap();
                    let val = map.remove("route").unwrap();
                    map.insert("renamed".to_owned(), val);
                }
                _ => {}
            }
        }

        async fn health() -> Json<Value> {
            Json(json!({"status": "ok", "backend": "ok"}))
        }

        async fn models() -> Json<Value> {
            Json(json!({
                "models": [{
                    "id": GEMMA,
                    "profile": FULL_PROFILE,
                    "prompt_version": "unridden-gemma-context-v1",
                    "limits": {
                        "context_tokens": 2048,
                        "checkpoints": [42],
                        "questions": 32,
                        "vector_rows": 64,
                        "host_bytes": 1_073_741_824u64
                    },
                    "capabilities": {
                        "operations": ["continue", "inspect"],
                        "generation": false,
                        "h18_steering": false,
                        "early_head": "none",
                        "readout_blocks": [42],
                        "vectors": ["final", "last_normalized"]
                    }
                }]
            }))
        }

        async fn create_ctx(State(st): State<FaultState>) -> (StatusCode, Json<Value>) {
            let n = st.next_seq();
            let cid = format!("ctx_{n:048x}");
            let sid = format!("snap_{n:032x}");
            st.live_contexts.lock().unwrap().insert(cid.clone());
            st.session_parent.lock().unwrap().insert(cid.clone(), sid);
            (
                StatusCode::CREATED,
                Json(json!({
                    "context_id": cid,
                    "input_sha256": "a".repeat(64),
                    "model": GEMMA,
                    "profile": FULL_PROFILE,
                    "prompt_version": "unridden-gemma-context-v1",
                    "completed_blocks": 42,
                    "expires_at": 1_800_000_000.0,
                    "capture_ms": 0.5,
                    "successful_decisions": 0,
                    "timing": {
                        "orchestration_ms": 1.0,
                        "backend_http_ms": 0.8,
                        "local_ms": 0.2,
                        "queue_ms": 0.0,
                        "backoff_ms": 0.0
                    }
                })),
            )
        }

        async fn delete_ctx(
            State(st): State<FaultState>,
            AxumPath(id): AxumPath<String>,
        ) -> Json<Value> {
            st.live_contexts.lock().unwrap().remove(&id);
            st.session_parent.lock().unwrap().remove(&id);
            Json(json!({"deleted": id}))
        }

        async fn create_snap(State(st): State<FaultState>) -> Json<Value> {
            let n = st.next_seq();
            let sid = format!("snap_{n:032x}");
            st.live_snaps.lock().unwrap().insert(sid.clone());
            let mut resp = json!({
                "snapshots": [{
                    "id": sid,
                    "completed_blocks": 42,
                    "boundary": "context",
                    "capabilities": ["continue", "inspect"]
                }],
                "usage": {"generated_tokens": 0}
            });
            if st.fault == "capture-tokens" {
                resp["usage"]["generated_tokens"] = json!(1);
            } else if st.fault == "capture-block" {
                resp["snapshots"][0]["completed_blocks"] = json!(18);
            }
            Json(resp)
        }

        async fn delete_snap(
            State(st): State<FaultState>,
            AxumPath(id): AxumPath<String>,
        ) -> Json<Value> {
            st.live_snaps.lock().unwrap().remove(&id);
            Json(json!({"deleted": id, "freed_bytes": 10}))
        }

        async fn front_decide(
            State(st): State<FaultState>,
            headers: HeaderMap,
            Json(body): Json<Value>,
        ) -> axum::response::Response {
            let questions = body["questions"].as_object().unwrap();
            let answers = answer_questions(questions);
            let manual_cid = body
                .get("context_id")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let cookie_cid = extract_cookie(&headers);
            let is_first = manual_cid.is_none() && cookie_cid.is_none();

            let (cid, parent_id, send_cookie) = if let Some(cid) = manual_cid {
                let parent = st
                    .session_parent
                    .lock()
                    .unwrap()
                    .get(&cid)
                    .cloned()
                    .unwrap();
                (cid, parent, false)
            } else if let Some(cid) = cookie_cid {
                let parent = st
                    .session_parent
                    .lock()
                    .unwrap()
                    .get(&cid)
                    .cloned()
                    .unwrap();
                (cid, parent, false)
            } else {
                let n = st.next_seq();
                let cid = format!("ctx_{n:048x}");
                let parent = format!("snap_{n:032x}");
                let assign = st.fault != "initial-cache-no-cookie";
                if assign {
                    st.live_contexts.lock().unwrap().insert(cid.clone());
                    st.session_parent
                        .lock()
                        .unwrap()
                        .insert(cid.clone(), parent.clone());
                }
                (cid, parent, assign)
            };

            let mut suffix = Map::new();
            for qid in questions.keys() {
                suffix.insert(qid.clone(), json!(12));
            }
            let mut resp = json!({
                "model": GEMMA,
                "answers": Value::Object(answers),
                "usage": {"input_tokens": questions.len() * 12, "output_tokens": 0},
                "snapshot_usage": {
                    "requested_parent": parent_id,
                    "effective_parent": parent_id,
                    "promotion": "none",
                    "profile": FULL_PROFILE,
                    "suffix_tokens": Value::Object(suffix),
                    "block_tokens": {"lower": questions.len() * 12, "upper": 0},
                    "reused_prefix_tokens": 48,
                    "restored_bytes": 0,
                    "timing": {"restore_ms": 0.0, "promotion_ms": 0.0, "inference_ms": 0.5}
                },
                "context_usage": {
                    "capture_ms_this_request": if is_first { 0.5 } else { 0.0 },
                    "successful_decisions": if is_first { 1 } else { 2 },
                    "capture_ms": 0.5,
                    "amortized_capture_ms": 0.5,
                    "mode": "automatic_context",
                    "cache": if is_first { "miss" } else { "hit" },
                    "expires_at": 1_800_000_000.0,
                    "session_transport": "cookie"
                },
                "timing": {
                    "orchestration_ms": 1.0,
                    "backend_http_ms": 0.8,
                    "local_ms": 0.2,
                    "queue_ms": 0.0,
                    "backoff_ms": 0.0
                }
            });

            apply_answer_fault(&st.fault, &body, &mut resp);
            if is_first || body.get("context_id").is_some() {
                match st.fault.as_str() {
                    "initial-tokens" => resp["usage"]["output_tokens"] = json!(1),
                    "initial-usage" => {
                        resp.as_object_mut().unwrap().remove("usage");
                    }
                    "initial-cache" | "initial-cache-no-cookie" => {
                        resp["context_usage"]["cache"] = json!("hit");
                    }
                    "initial-model" => resp["model"] = json!("other-model"),
                    "initial-profile" => {
                        resp["snapshot_usage"]["profile"] = json!(SPLIT_PROFILE);
                    }
                    "initial-effective" => {
                        resp["snapshot_usage"]["effective_parent"] = json!("snap_other");
                    }
                    "initial-promotion" => {
                        resp["snapshot_usage"]["promotion"] = json!("performed");
                    }
                    _ => {}
                }
            }
            if !is_first && body.get("context_id").is_none() {
                let q_len = body["questions"].as_object().map_or(0, Map::len);
                match st.fault.as_str() {
                    "warm-tokens" => resp["usage"]["output_tokens"] = json!(1),
                    "warm-hit" => resp["context_usage"]["cache"] = json!("miss"),
                    "warm-parent" => {
                        resp["snapshot_usage"]["requested_parent"] =
                            json!(format!("snap_{}", "c".repeat(32)));
                    }
                    "warm-invalid-probability" if q_len == 1 => {
                        resp["answers"]["route"]["probabilities"]["billing"] = json!(-0.2);
                    }
                    _ => {}
                }
            }

            if send_cookie {
                let cookie_hdr =
                    format!("unridden_context={cid}; HttpOnly; Path=/; SameSite=Strict");
                (
                    StatusCode::OK,
                    [(header::SET_COOKIE, cookie_hdr)],
                    Json(resp),
                )
                    .into_response()
            } else {
                (StatusCode::OK, Json(resp)).into_response()
            }
        }

        async fn direct_decide(
            State(st): State<FaultState>,
            Json(body): Json<Value>,
        ) -> Json<Value> {
            let questions = body["questions"].as_object().unwrap();
            let answers = answer_questions(questions);
            let parent = body["snapshot"]["id"].as_str().unwrap().to_owned();
            let mut suffix = Map::new();
            for qid in questions.keys() {
                suffix.insert(qid.clone(), json!(12));
            }
            let mut resp = json!({
                "model": GEMMA,
                "answers": Value::Object(answers),
                "usage": {"input_tokens": questions.len() * 12, "output_tokens": 0},
                "snapshot_usage": {
                    "requested_parent": parent,
                    "effective_parent": parent,
                    "promotion": "none",
                    "profile": FULL_PROFILE,
                    "suffix_tokens": Value::Object(suffix),
                    "block_tokens": {"lower": questions.len() * 12, "upper": 0},
                    "reused_prefix_tokens": 48,
                    "restored_bytes": 0,
                    "timing": {"restore_ms": 0.0, "promotion_ms": 0.0, "inference_ms": 0.5}
                }
            });
            apply_answer_fault(&st.fault, &body, &mut resp);
            match st.fault.as_str() {
                "different" => resp["answers"] = json!({}),
                "direct-tokens" => resp["usage"]["output_tokens"] = json!(1),
                "direct-parent" => {
                    resp["snapshot_usage"]["requested_parent"] =
                        json!(format!("snap_{}", "d".repeat(32)));
                }
                "direct-effective" => {
                    resp["snapshot_usage"]["effective_parent"] =
                        json!(format!("snap_{}", "e".repeat(32)));
                }
                "direct-profile" => {
                    resp["snapshot_usage"]["profile"] = json!(SPLIT_PROFILE);
                }
                "direct-model" => resp["model"] = json!("other-model"),
                "direct-promotion" => {
                    resp["snapshot_usage"]["promotion"] = json!("performed");
                }
                "direct-invalid-option"
                    if body["questions"].as_object().map_or(0, Map::len) == 1 =>
                {
                    resp["answers"]["route"]["choice"] = json!("unknown");
                }
                _ => {}
            }
            Json(resp)
        }

        fn fault_router(state: FaultState) -> Router {
            Router::new()
                .route("/health", get(health))
                .route("/v2/models", get(models))
                .route("/v1/contexts", post(create_ctx))
                .route("/v1/contexts/{id}", delete(delete_ctx))
                .route("/v2/snapshots", post(create_snap))
                .route("/v2/snapshots/{id}", delete(delete_snap))
                .route("/v1/decisions", post(front_decide))
                .route("/v2/decisions", post(direct_decide))
                .with_state(state)
        }

        let tmp = tempdir().unwrap();
        let auto_faults = [
            "absent",
            "empty",
            "partial",
            "rename",
            "different",
            "no-content",
            "wrong-answer-type",
            "missing-choice",
            "missing-probs",
            "invalid-confidence",
            "invalid-probability",
            "probability-above-one",
            "extra-probability",
            "not-an-answer",
            "extra-answer",
            "invalid-option",
            "score-bad-legend",
            "score-out-of-range",
            "score-invalid-probability",
            "noul-out-of-range",
            "initial-tokens",
            "initial-usage",
            "initial-cache",
            "initial-cache-no-cookie",
            "initial-model",
            "initial-profile",
            "initial-effective",
            "initial-promotion",
            "warm-tokens",
            "warm-hit",
            "warm-parent",
            "warm-invalid-probability",
            "direct-tokens",
            "direct-parent",
            "direct-effective",
            "direct-profile",
            "direct-model",
            "direct-promotion",
            "direct-invalid-option",
            "capture-tokens",
            "capture-block",
        ];

        for fault in auto_faults {
            let unrelated = "ctx_unrelated_session_must_not_be_deleted_00000000";
            let state = FaultState::new(fault, Some(unrelated));
            let server = InProcessServer::start(fault_router(state.clone()));
            let front = HttpClient::in_process(server.clone(), "127.0.0.1");
            let backend = HttpClient::in_process(server, "127.0.0.1");
            let out_path = tmp.path().join(format!("auto-{fault}.json"));
            let opts = BenchHarnessOptions {
                front: "http://127.0.0.1".to_owned(),
                backend: "http://127.0.0.1".to_owned(),
                backend_uds: None,
                pairs: 10,
                capture_pairs: 1,
                mode: BenchHarnessMode::Automatic,
                output: out_path.clone(),
                hello: repo_root().join("unridden/examples/hello.json"),
                guardrail_suite: repo_root()
                    .join("unridden/examples/usecases/guardrail-policy-gates.json"),
                timeout_secs: 30.0,
            };
            let err = run_bench_harness_clients(&front, &backend, "tcp", &opts)
                .await
                .expect_err(&format!("expected fault {fault} to fail"));
            assert_eq!(err.exit_code(), 1, "fault {fault} exit code: {err}");
            if fault == "warm-invalid-probability" {
                assert!(
                    err.to_string().contains("out-of-range probability"),
                    "unexpected error for {fault}: {err}"
                );
            } else if fault == "direct-invalid-option" {
                assert!(
                    err.to_string().contains("unknown option"),
                    "unexpected error for {fault}: {err}"
                );
            }
            assert!(
                !out_path.exists(),
                "fault {fault} must not write --output file"
            );
            let remaining_ctx: Vec<String> = state
                .live_contexts
                .lock()
                .unwrap()
                .iter()
                .cloned()
                .collect();
            assert_eq!(
                remaining_ctx,
                vec![unrelated.to_owned()],
                "fault {fault} leaked or deleted unowned context: {remaining_ctx:?}"
            );
            assert!(
                state.live_snaps.lock().unwrap().is_empty(),
                "fault {fault} leaked snapshot: {:?}",
                *state.live_snaps.lock().unwrap()
            );
        }

        // Manual mode must also clean up its created context when initial decision fails validation.
        let manual_state = FaultState::new("initial-tokens", None);
        let manual_server = InProcessServer::start(fault_router(manual_state.clone()));
        let manual_front = HttpClient::in_process(manual_server.clone(), "127.0.0.1");
        let manual_backend = HttpClient::in_process(manual_server, "127.0.0.1");
        let manual_out = tmp.path().join("manual-initial-tokens.json");
        let manual_opts = BenchHarnessOptions {
            front: "http://127.0.0.1".to_owned(),
            backend: "http://127.0.0.1".to_owned(),
            backend_uds: None,
            pairs: 10,
            capture_pairs: 1,
            mode: BenchHarnessMode::Manual,
            output: manual_out.clone(),
            hello: repo_root().join("unridden/examples/hello.json"),
            guardrail_suite: repo_root()
                .join("unridden/examples/usecases/guardrail-policy-gates.json"),
            timeout_secs: 30.0,
        };
        let manual_err =
            run_bench_harness_clients(&manual_front, &manual_backend, "tcp", &manual_opts)
                .await
                .unwrap_err();
        assert_eq!(manual_err.exit_code(), 1);
        assert!(!manual_out.exists());
        assert!(manual_state.live_contexts.lock().unwrap().is_empty());
        assert!(manual_state.live_snaps.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn tetris_gateway_client_cookie_single_call_and_429_no_retry() {
        let seen_cookies: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(Vec::new()));
        let seen_counts: Arc<Mutex<Vec<usize>>> = Arc::new(Mutex::new(Vec::new()));
        let seen_cookies_c = seen_cookies.clone();
        let seen_counts_c = seen_counts.clone();

        let gateway_app = Router::new().route(
            "/v1/decisions",
            post(move |headers: HeaderMap, Json(body): Json<Value>| {
                let cookies = seen_cookies_c.clone();
                let counts = seen_counts_c.clone();
                async move {
                    let cookie = headers
                        .get(header::COOKIE)
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_owned);
                    cookies.lock().unwrap().push(cookie);
                    let qs = body["questions"].as_object().unwrap();
                    counts.lock().unwrap().push(qs.len());
                    let answers = answer_questions(qs);
                    (
                        StatusCode::OK,
                        [(
                            header::SET_COOKIE,
                            "unridden_context=test_cookie; Path=/v1; HttpOnly",
                        )],
                        Json(json!({
                            "answers": Value::Object(answers),
                            "usage": {"input_tokens": 5, "output_tokens": 0},
                        })),
                    )
                }
            }),
        );

        let server = InProcessServer::start(gateway_app);
        let http = HttpClient::in_process(server, "127.0.0.1");
        let mut client = SidepullTetrisClient::from_http_client(http, TetrisApi::Gateway);

        let mut qs = Map::new();
        for i in 0..33 {
            qs.insert(
                format!("q{i}"),
                json!({"type": "noul", "instructions": format!("Q {i}")}),
            );
        }
        let ans1 = client
            .decide("exact stable state", &qs, true)
            .await
            .unwrap();
        assert_eq!(ans1.len(), 33);
        assert_eq!(client.pending_count(), 0);
        assert_eq!(client.kept_count(), 0);
        assert_eq!(
            client.cookie("unridden_context").as_deref(),
            Some("test_cookie")
        );

        let _ = client
            .decide("exact stable state", &qs, true)
            .await
            .unwrap();
        client.flush().await;
        client.close().await;
        assert!(client.cookie("unridden_context").is_none());
        assert_eq!(*seen_counts.lock().unwrap(), vec![33, 33]);
        assert_eq!(
            *seen_cookies.lock().unwrap(),
            vec![None, Some("unridden_context=test_cookie".to_owned())]
        );

        // Gateway leaves 429 busy retries to the gateway (attempts == 1)
        let busy_attempts = Arc::new(AtomicUsize::new(0));
        let busy_attempts_c = busy_attempts.clone();
        let busy_app = Router::new().route(
            "/v1/decisions",
            post(move || {
                let attempts = busy_attempts_c.clone();
                async move {
                    attempts.fetch_add(1, Ordering::SeqCst);
                    (
                        StatusCode::TOO_MANY_REQUESTS,
                        Json(json!({"error": {"code": "busy"}})),
                    )
                        .into_response()
                }
            }),
        );
        let busy_server = InProcessServer::start(busy_app);
        let mut busy_client = SidepullTetrisClient::from_http_client(
            HttpClient::in_process(busy_server, "127.0.0.1"),
            TetrisApi::Gateway,
        );
        let mut one_q = Map::new();
        one_q.insert(
            "q".to_owned(),
            json!({"type": "noul", "instructions": "Q?"}),
        );
        assert!(busy_client.decide("state", &one_q, false).await.is_err());
        assert_eq!(busy_attempts.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn tetris_v1_v2_dynamic_readout_static_state_and_replay_trace_schema() {
        // 1. V2 dynamic readout blocks (30, 35, 42) + static_state single kept snapshot + replay schema
        for block in [30u64, 35, 42] {
            let state = MockV2State::new(block, FULL_PROFILE);
            let app = build_mock_v2_router(state.clone());
            let server = InProcessServer::start(app);
            let mut client = SidepullTetrisClient::from_http_client(
                HttpClient::in_process(server, "127.0.0.1"),
                TetrisApi::V2,
            );
            let tmp = tempdir().unwrap();
            let trace = tmp.path().join(format!("v2-{block}.jsonl"));
            let opts = PlayTetrisOptions {
                agent: TetrisAgent::Choice,
                url: Some("http://127.0.0.1:8091".to_owned()),
                api: TetrisApi::V2,
                seed: 3,
                max_pieces: 5,
                static_state: block == 42,
                trace: Some(trace.clone()),
                ..PlayTetrisOptions::default()
            };
            let result = run_game(&opts, Some(&mut client)).await.unwrap();
            assert_eq!(result["pieces"], 5);
            assert_eq!(result["api"], "v2");
            assert_eq!(state.models_calls.load(Ordering::SeqCst), 1);
            // All snapshots deleted by flush/close
            assert!(state.live_snaps.lock().unwrap().is_empty());
            if block == 42 {
                // static_state created exactly one snapshot for the entire 5-piece game
                assert_eq!(state.next_snap.load(Ordering::SeqCst), 1);
            }

            // Validate exact JSONL schema consumed by scripts/unridden/tetris_replay.html
            let rows: Vec<Value> = fs::read_to_string(&trace)
                .unwrap()
                .lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect();
            assert_eq!(rows.len(), 7);
            assert_eq!(rows[0]["type"], "game");
            assert_eq!(rows[0]["width"], WIDTH);
            assert_eq!(rows[0]["height"], HEIGHT);
            assert_eq!(rows[0]["information_rules"], INFORMATION_RULES);
            assert_eq!(rows[0]["preview_pieces"], 1);
            assert_eq!(rows[0]["api"], "v2");

            for (idx, mv) in rows[1..6].iter().enumerate() {
                assert_eq!(mv["type"], "move");
                assert_eq!(mv["move"], idx + 1);
                assert_eq!(mv["board_before"].as_array().unwrap().len(), HEIGHT);
                assert_eq!(mv["board_after"].as_array().unwrap().len(), HEIGHT);
                assert_eq!(mv["landed_cells"].as_array().unwrap().len(), 4);
                assert!(mv["landed_features"]["max_height"].is_u64());
                assert!(mv["landed_features"]["holes"].is_u64());
                let cands = mv["candidates"].as_array().unwrap();
                assert!(!cands.is_empty());
                assert!(cands[0]["description"].is_string());
                assert!(cands[0]["heuristic"].is_f64());
                assert!(
                    cands
                        .iter()
                        .any(|c| c["key"].as_str() == mv["pick"].as_str())
                );
                assert!(mv["detail"]["rounds"].is_array());
                let exs = mv["exchanges"].as_array().unwrap();
                assert!(!exs.is_empty());
                for ex in exs {
                    assert!(ex["method"].is_string());
                    assert!(ex["path"].is_string());
                    assert!(ex["status"].is_u64());
                    assert!(ex["ms"].is_f64());
                }
            }

            let res_row = rows.last().unwrap();
            assert_eq!(res_row["type"], "result");
            assert_eq!(res_row["pieces"], 5);
            assert!(res_row["topped_out"].is_boolean());
            assert!(res_row["input_tokens"].as_u64().unwrap() > 0);
        }

        // 2. V1 mode chunks 34 score questions into [32, 2]
        let v1_batches: Arc<Mutex<Vec<usize>>> = Arc::new(Mutex::new(Vec::new()));
        let v1_batches_c = v1_batches.clone();
        let v1_app = Router::new().route(
            "/v1/decisions",
            post(move |Json(body): Json<Value>| {
                let batches = v1_batches_c.clone();
                async move {
                    let qs = body["questions"].as_object().unwrap();
                    batches.lock().unwrap().push(qs.len());
                    let answers = answer_questions(qs);
                    Json(json!({
                        "answers": Value::Object(answers),
                        "usage": {"input_tokens": qs.len() * 4, "output_tokens": 0},
                    }))
                }
            }),
        );
        let v1_server = InProcessServer::start(v1_app);
        let mut v1_client = SidepullTetrisClient::from_http_client(
            HttpClient::in_process(v1_server, "127.0.0.1"),
            TetrisApi::V1,
        );
        let l_cands = placements(&empty_board(), Piece::L);
        let (pick, _, _) = choose_score(&mut v1_client, &empty_board(), Piece::L, &l_cands, false)
            .await
            .unwrap();
        assert_eq!(*v1_batches.lock().unwrap(), vec![32, 2]);
        assert_eq!(pick.key, l_cands[31].key);
    }
}

// ---------------------------------------------------------------------------
// 6. CLI `--help` and offline execution smoke tests
// ---------------------------------------------------------------------------

#[cfg(feature = "cli")]
mod cli_tests {
    use super::*;
    use sidepull::research::load_suites;
    use std::process::Command;

    fn sidepull_bin() -> &'static str {
        env!("CARGO_BIN_EXE_sidepull")
    }

    #[test]
    fn cli_bench_help_and_offline_dry_run_smoke() {
        for args in [
            vec!["bench", "--help"],
            vec!["bench", "snapshots", "--help"],
            vec!["bench", "micro-deliberation", "--help"],
        ] {
            let output = Command::new(sidepull_bin()).args(&args).output().unwrap();
            assert!(
                output.status.success(),
                "sidepull {:?} failed: {}",
                args,
                String::from_utf8_lossy(&output.stderr)
            );
        }

        let suite =
            repo_root().join("unridden/examples/usecases/candidate-span-and-date-extraction.json");
        let dry = Command::new(sidepull_bin())
            .args([
                "bench",
                "micro-deliberation",
                "--dry-run",
                "--suites",
                suite.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            dry.status.success(),
            "micro-deliberation --dry-run failed: {}",
            String::from_utf8_lossy(&dry.stderr)
        );
        assert!(
            String::from_utf8_lossy(&dry.stdout)
                .contains("dry-run candidate-span-and-date-extraction")
        );

        // Missing --allow-gpu fails with exit code 2
        let guarded = Command::new(sidepull_bin())
            .args([
                "bench",
                "micro-deliberation",
                "--suites",
                suite.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert_eq!(guarded.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&guarded.stderr).contains("--allow-gpu"));

        // Verify suites load cleanly with research::load_suites
        let loaded = load_suites(&[suite]).unwrap();
        assert_eq!(loaded.len(), 1);
    }

    #[cfg(feature = "server")]
    #[test]
    fn cli_server_bench_harness_and_play_tetris_smoke() {
        for args in [
            vec!["bench", "harness", "--help"],
            vec!["play-tetris", "--help"],
        ] {
            let output = Command::new(sidepull_bin()).args(&args).output().unwrap();
            assert!(
                output.status.success(),
                "sidepull {:?} failed: {}",
                args,
                String::from_utf8_lossy(&output.stderr)
            );
        }

        // Run offline heuristic baseline game via CLI and verify JSONL trace output
        let tmp = tempdir().unwrap();
        let trace = tmp.path().join("cli-tetris.jsonl");
        let out = Command::new(sidepull_bin())
            .args([
                "play-tetris",
                "--agent",
                "heuristic",
                "--seed",
                "0",
                "--max-pieces",
                "5",
                "--trace",
                trace.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "sidepull play-tetris failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let result: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(result["agent"], "heuristic");
        assert_eq!(result["pieces"], 5);
        assert_eq!(result["information_rules"], INFORMATION_RULES);

        let lines: Vec<Value> = fs::read_to_string(&trace)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 7);
        assert_eq!(lines[0]["type"], "game");
        assert_eq!(lines[6]["type"], "result");
    }
}
