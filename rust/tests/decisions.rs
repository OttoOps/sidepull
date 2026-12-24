#![cfg(unix)]
mod choice_replay;
mod evidence;
mod support;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use sidepull::{CAPABILITY, Engine, GLIMMER, NativeConfig, Options};
use std::{fs, sync::Arc, time::Duration};
use tempfile::{TempDir, tempdir};

fn hash(v: impl AsRef<[u8]>) -> String {
    format!("{:x}", Sha256::digest(v))
}

fn fixture(prepared: bool) -> (TempDir, NativeConfig) {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let worker = root.join("worker");
    support::install_fixture_worker(&worker);
    let model = root.join("model");
    fs::write(&model, GLIMMER).unwrap();
    let inventory = json!({"lib": hash(b"fixture")});
    fs::create_dir(root.join("runtime")).unwrap();
    fs::write(root.join("runtime/lib"), b"fixture").unwrap();
    let mut m = json!({
        "schema_version": 2,
        "executable": "worker",
        "executable_sha256": support::fixture_worker_sha256(),
        "runtime_dir": "runtime",
        "runtime_sha256": inventory,
        "runtime_bundle_sha256": hash(inventory.to_string()),
        "execution_mode": "full",
        "generated_tokens": 0,
        "callbacks_enabled": false,
        "llama_revision": "fixture"
    });
    if prepared {
        m["prepared_capability"] = json!(CAPABILITY)
    }
    let manifest = root.join("build.json");
    fs::write(&manifest, m.to_string()).unwrap();
    let config = NativeConfig {
        manifest,
        model,
        log: root.join("fixture.log"),
        model_sha256: Some(hash(GLIMMER)),
        ..Default::default()
    };
    (dir, config)
}
const DIAG: Options = Options {
    diagnostics: true,
    probe: false,
};

fn question() -> Value {
    json!({"type": "choice", "criteria": {"z": "One", "a": "Two"}})
}

fn request(id: &str) -> Value {
    json!({"state": "note", "questions": {(id):question()}})
}

fn configure_worker(config: &mut NativeConfig, model: Value) {
    let data = model.to_string();
    fs::write(&config.model, &data).unwrap();
    config.model_sha256 = Some(hash(data));
}

async fn adapter_fixture(fault: &str) -> (TempDir, NativeConfig, sidepull::PreparedAdapter) {
    let (dir, mut c) = fixture(true);
    configure_worker(
        &mut c,
        json!({
            "model_id": GLIMMER, "prompt_version": sidepull::GLIMMER_PROMPT_VERSION,
            "fail_mode": fault
        }),
    );
    let base = Engine::start(c.clone()).await.unwrap();
    let handle = base.prepare("fixture", question()).unwrap();
    assert!(base.prepare_adapted("fixture", question()).is_err());
    let path = dir.path().join("local adapter");
    fs::write(&path, b"test delta").unwrap();
    let adapter = sidepull::PreparedAdapter {
        path,
        sha256: hash(b"test delta"),
        model_sha256: c.model_sha256.clone().unwrap(),
        runtime_sha256: base.profile()["runtime_sha256"].as_str().unwrap().into(),
        rubric_sha256: handle.rubric_sha256(),
        label_count: 2,
    };
    base.close().await;
    (dir, c, adapter)
}

#[tokio::test]
async fn prepared_adapter_is_explicit_and_does_not_leak() {
    let (_dir, c, pins) = adapter_fixture("").await;
    let e = Engine::start_with_adapter(c, pins.clone()).await.unwrap();
    let ordinary = e.decide(request("ordinary"), DIAG).await.unwrap();
    let bare = e.prepare("same", question()).unwrap();
    let tuned = e.prepare_adapted("same", question()).unwrap();
    assert_eq!(tuned.adapter_sha256(), Some(pins.sha256.as_str()));
    assert_eq!(bare.adapter_sha256(), None);
    assert_eq!(tuned.rubric_sha256(), bare.rubric_sha256());
    assert_ne!(tuned.identity(), bare.identity());
    let reversed = json!({"type":"choice", "criteria":{"a":"Two","z":"One"}});
    let mut changed = question();
    changed["instructions"] = json!("change");
    for q in [reversed, changed] {
        assert!(e.prepare("same", q.clone()).is_ok());
        assert_eq!(
            e.prepare_adapted("same", q).err().unwrap().code,
            "capability_unavailable"
        );
    }
    let mut rows = vec![];
    for (handle, id, warm) in [
        (&tuned, "a", false),
        (&tuned, "b", true),
        (&bare, "b", false),
        (&tuned, "c", false),
    ] {
        let response = e
            .decide_prepared(handle, id, json!("α"), DIAG)
            .await
            .unwrap();
        let d = &response["diagnostics"][id];
        assert_eq!(response["usage"]["output_tokens"], 0);
        assert_eq!(d["generated_tokens"], 0);
        assert_eq!(d["callbacks_enabled"], false);
        assert_eq!(d["adapter_sha256"].as_str(), handle.adapter_sha256());
        assert_eq!(d["reused_tokens"].as_u64().unwrap() > 0, warm);
        rows.push((d["prompt_sha256"].clone(), d["raw_label_logits"].clone()));
    }
    assert_eq!(rows[0], rows[1]);
    assert_eq!(rows[0].0, rows[2].0);
    assert_ne!(rows[0].1, rows[2].1);
    assert_eq!(rows[0], rows[3]);
    let again = e.decide(request("renamed"), DIAG).await.unwrap();
    assert_eq!(ordinary["answers"]["ordinary"], again["answers"]["renamed"]);
    assert!(
        again["diagnostics"]["renamed"]
            .get("adapter_sha256")
            .is_none()
    );
    e.invalidate(&tuned).await.unwrap();
    assert_eq!(
        e.decide_prepared(&tuned, "q", json!("note"), DIAG)
            .await
            .unwrap_err()
            .code,
        "stale_prepared"
    );
    e.close().await;
}

#[tokio::test]
async fn prepared_adapter_rejects_bad_bindings() {
    let (_dir, c, pins) = adapter_fixture("").await;
    for field in [
        "sha256", "model", "runtime", "rubric", "labels", "batched", "prefix",
    ] {
        let mut a = pins.clone();
        let mut config = c.clone();
        match field {
            "sha256" => a.sha256 = hash("another delta"),
            "model" => a.model_sha256 = hash("another model"),
            "runtime" => a.runtime_sha256 = hash("another runtime"),
            "rubric" => a.rubric_sha256 = "invalid".into(),
            "labels" => a.label_count = 1,
            "batched" => config.batched = true,
            "prefix" => config.share_prefix = false,
            _ => unreachable!(),
        }
        assert!(
            Engine::start_with_adapter(config, a).await.is_err(),
            "{field}"
        );
    }
    for field in ["count", "question"] {
        let mut a = pins.clone();
        if field == "count" {
            a.label_count = 3;
        } else {
            a.rubric_sha256 = hash("another question");
        }
        let e = Engine::start_with_adapter(c.clone(), a).await.unwrap();
        assert!(e.prepare_adapted("other", question()).is_err());
        e.close().await;
    }
    fs::write(&pins.path, b"changed").unwrap();
    assert!(Engine::start_with_adapter(c, pins).await.is_err());
}

#[tokio::test]
async fn prepared_adapter_requires_worker_confirmation() {
    let (_dir, c, pins) = adapter_fixture("ignore-adapter").await;
    assert!(Engine::start_with_adapter(c, pins).await.is_err());
    for mode in ["omit-adapter", "wrong-adapter", "unexpected"] {
        let fault = if mode == "unexpected" {
            "wrong-adapter"
        } else {
            mode
        };
        let (_dir, c, pins) = adapter_fixture(fault).await;
        let e = Engine::start_with_adapter(c, pins).await.unwrap();
        let h = if mode == "unexpected" {
            e.prepare("fixture", question())
        } else {
            e.prepare_adapted("fixture", question())
        }
        .unwrap();
        let error = e
            .decide_prepared(&h, "id", json!("note"), DIAG)
            .await
            .unwrap_err();
        assert_eq!(error.code, "internal_error");
        assert!(e.health().is_err());
    }
}

#[tokio::test]
async fn native_workers_report_the_selected_inference_threads() {
    let (_dir, mut config) = fixture(false);
    assert_eq!(config.threads, 2);
    assert_eq!(
        sidepull::snapshots::SnapshotConfig::default()
            .native
            .threads,
        config.threads
    );
    for threads in [config.threads, 1, 6] {
        config.threads = threads;
        let engine = Engine::start(config.clone()).await.unwrap();
        assert_eq!(engine.profile()["threads"], threads);
        assert_eq!(engine.models()["models"][0]["runtime"]["threads"], threads);
        engine.close().await;
    }
}

#[tokio::test]
async fn pinned_glimmer_binds_calibration_and_preserves_prepared_rubrics() {
    let (dir, mut config) = fixture(true);
    let version = sidepull::GLIMMER_PROMPT_VERSION;
    configure_worker(
        &mut config,
        json!({"model_id": GLIMMER, "prompt_version": version}),
    );
    config.batch_size = 192;
    let engine = Engine::start(config.clone()).await.unwrap();
    let body = json!({"state":"x".repeat(530),"questions":{"x":question(),"y":question()}});
    let warm = engine.decide(body.clone(), DIAG).await.unwrap();
    let diag = &warm["diagnostics"]["y"];
    assert_eq!(diag["prompt_version"], version);
    assert_eq!(diag["reused_tokens"], 576);
    let handle = engine.prepare("owner", question()).unwrap();
    for i in 0..2 {
        let r = engine
            .decide_prepared(&handle, "q", json!("state"), DIAG)
            .await
            .unwrap();
        assert_eq!(
            r["diagnostics"]["q"]["prompt_version"],
            sidepull::PREPARED_VERSION
        );
        assert_eq!(
            r["diagnostics"]["q"]["reused_tokens"].as_u64().unwrap() > 0,
            i == 1
        );
    }
    engine.close().await;
    config.share_prefix = false;
    let engine = Engine::start(config.clone()).await.unwrap();
    let cold = engine.decide(body, DIAG).await.unwrap();
    assert_eq!(cold["answers"], warm["answers"]);
    assert_eq!(cold["diagnostics"]["y"]["reused_tokens"], 0);
    for key in ["raw_label_logits", "prompt_sha256"] {
        assert_eq!(cold["diagnostics"]["y"][key], diag[key]);
    }
    engine.close().await;

    let table = dir.path().join("table.json");
    config.calibration_table = Some(table.clone());
    for expected in [sidepull::PROMPT_VERSION, version] {
        fs::write(
            &table,
            json!({
                "model_sha256": diag["model_sha256"], "runtime_sha256": diag["runtime_sha256"],
                "prompt_version": expected
            })
            .to_string(),
        )
        .unwrap();
        let result = Engine::start(config.clone()).await;
        if expected == version {
            result.unwrap().close().await;
        } else {
            assert!(
                result
                    .err()
                    .unwrap()
                    .message
                    .contains("provenance mismatch")
            );
        }
    }
}

#[tokio::test]
async fn reject_unknown_prompt_profiles_and_unaligned_reuse() {
    let (_dir, mut config) = fixture(false);
    for (model, version) in [
        (GLIMMER, "unknown"),
        (sidepull::QWEN4, sidepull::GLIMMER_PROMPT_VERSION),
    ] {
        configure_worker(
            &mut config,
            json!({"model_id":model,"prompt_version":version}),
        );
        assert!(Engine::start(config.clone()).await.is_err());
    }
    configure_worker(
        &mut config,
        json!({
            "model_id": GLIMMER, "prompt_version":sidepull::GLIMMER_PROMPT_VERSION,
            "question_overrides": {"y":{"prompt_tokens":350,"reused_tokens":255,
                "processed_tokens":95,"cache_cleared":false}}
        }),
    );
    let engine = Engine::start(config).await.unwrap();
    let body = json!({"state":"test","questions":{"x":question(),"y":question()}});
    assert_eq!(engine.decide(body, DIAG).await.unwrap_err().status, 500);
    assert!(engine.health().is_err());
}

#[tokio::test]
async fn prepared_cold_warm_reverse_and_eviction() {
    let (_dir, c) = fixture(true);
    let e = Engine::start(c.clone()).await.unwrap();
    assert_eq!(e.prepared_capability(), Some(CAPABILITY));
    let h = e.prepare("a", question()).unwrap();
    let other = e.prepare("b", question()).unwrap();
    let reversed = e
        .prepare(
            "a",
            json!({"type": "choice", "criteria": {"a": "Two", "z": "One"}}),
        )
        .unwrap();
    let mut changed = question();
    changed["criteria"]["z"] = json!("Changed");
    let edited = e.prepare("a", changed).unwrap();
    assert_ne!(h.identity(), edited.identity());
    assert_ne!(h.identity(), other.identity());
    assert_ne!(h.identity(), reversed.identity());
    let mut cold = vec![];
    for state in ["α", "β", "α"] {
        let result = e
            .decide_prepared(&h, "q", json!(state), DIAG)
            .await
            .unwrap();
        let d = &result["diagnostics"]["q"];
        assert_eq!(d["cache_cleared"], cold.is_empty());
        assert_eq!(d["prompt_version"], sidepull::PREPARED_VERSION);
        assert_eq!(result["usage"]["output_tokens"], 0);
        cold.push((d["prompt_sha256"].clone(), d["raw_label_logits"].clone()));
    }
    assert_eq!(cold[0], cold[2]);
    assert_ne!(cold[0].0, cold[1].0);
    for handle in [&other, &reversed, &edited, &h] {
        let out = e
            .decide_prepared(handle, "q", json!("β"), DIAG)
            .await
            .unwrap();
        let d = &out["diagnostics"]["q"];
        assert_eq!(d["reused_tokens"], 0);
        assert_eq!(
            cold[1].0 == d["prompt_sha256"],
            handle.identity() != reversed.identity() && handle.identity() != edited.identity()
        );
    }
    for (i, state) in ["β", "α"].iter().enumerate() {
        let result = e
            .decide_prepared(&h, "changed-id", json!(state), DIAG)
            .await
            .unwrap();
        let d = &result["diagnostics"]["changed-id"];
        assert_eq!(d["raw_label_logits"], cold[1 - i].1);
        assert_eq!(d["prompt_sha256"], cold[1 - i].0);
    }
    let normal = e.decide(request("q"), DIAG).await.unwrap();
    assert_eq!(normal["diagnostics"]["q"]["reused_tokens"], 0);
    let out = e.decide_prepared(&h, "q", json!("α"), DIAG).await.unwrap();
    assert_eq!(out["diagnostics"]["q"]["reused_tokens"], 0);
    e.invalidate(&h).await.unwrap();
    assert_eq!(
        e.decide_prepared(&h, "q", json!("α"), DIAG)
            .await
            .unwrap_err()
            .status,
        409
    );
    e.close().await;
    let e = Engine::start(c).await.unwrap();
    assert_eq!(
        e.decide_prepared(&other, "q", json!("α"), DIAG)
            .await
            .unwrap_err()
            .status,
        409
    );
}
#[tokio::test]
async fn fails_closed_on_ambiguous_stream_and_generation() {
    for fault in [
        "corrupt", "mixed", "wrong", "leak", "overflow", "junk", "crash", "hang",
    ] {
        let (_dir, mut c) = fixture(true);
        c.max_response_bytes = 3000;
        c.request_timeout = Duration::from_millis(300);
        let e = Engine::start(c).await.unwrap();
        let err = e.decide(request(fault), DIAG).await.unwrap_err();
        assert_eq!(
            err.status,
            if fault == "hang" { 408 } else { 500 },
            "{fault}"
        );
        assert_eq!(e.health().unwrap_err().status, 529);
        assert_eq!(e.prepared_capability(), None);
    }
}
#[tokio::test]
async fn cancellation_and_admission() {
    let (_dir, c) = fixture(false);
    let e = Arc::new(Engine::start(c).await.unwrap());
    let mut future = Box::pin(e.decide(request("hang"), DIAG));
    tokio::select! {_= &mut future=>panic!(),_=tokio::time::sleep(Duration::from_millis(20))=>{}}
    assert_eq!(e.decide(request("q"), DIAG).await.unwrap_err().status, 429);
    drop(future);
    assert_eq!(e.health().unwrap_err().status, 529);
}
#[tokio::test]
async fn pins_fallback_and_recoverable_errors() {
    let (dir, c) = fixture(false);
    let e = Engine::start(c.clone()).await.unwrap();
    assert_eq!(e.prepared_capability(), None);
    assert!(e.prepare("a", question()).is_err());
    assert_eq!(
        e.decide(request("budget"), DIAG).await.unwrap_err().code,
        "budget_error"
    );
    let result = e.decide(request("q"), Options::default()).await.unwrap();
    assert!(result.get("diagnostics").is_none());
    assert_eq!(
        result["answers"]["q"]["probabilities"]
            .as_object()
            .unwrap()
            .keys()
            .collect::<Vec<_>>(),
        vec!["z", "a"]
    );
    e.close().await;
    let table = dir.path().join("table");
    fs::write(&table, "{}").unwrap();
    assert!(
        Engine::start(NativeConfig {
            calibration_table: Some(table.clone()),
            ..c.clone()
        })
        .await
        .is_err()
    );
    fs::write(
        &table,
        json!({
            "model_sha256": hash(GLIMMER),
            "runtime_sha256": e.profile()["runtime_sha256"],
            "prompt_version": sidepull::PREPARED_VERSION
        })
        .to_string(),
    )
    .unwrap();
    assert!(
        Engine::start(NativeConfig {
            calibration_table: Some(table),
            ..c.clone()
        })
        .await
        .is_err()
    );
    fs::write(dir.path().join("runtime/lib"), "different").unwrap();
    assert!(Engine::start(c).await.is_err());
}

#[tokio::test]
async fn reject_wrong_provenance_and_cross_rubric_replies() {
    let (dir, mut cfg) = fixture(true);
    let e = Engine::start(cfg.clone()).await.unwrap();
    let h = e.prepare("owner", question()).unwrap();
    for mark in [
        "<|turn>",
        "<turn|>",
        "<|channel>",
        "<channel|>",
        "<|thought>",
        "<thought|>",
    ] {
        let mut q = question();
        q["criteria"]["z"] = json!({"nested": [mark]});
        assert!(e.prepare("owner", q).is_err());
        assert_eq!(
            e.decide_prepared(&h, "id", json!([mark]), DIAG)
                .await
                .unwrap_err()
                .code,
            "unsupported_content"
        );
    }
    assert_eq!(
        e.decide_prepared(&h, "wrong-rubric", json!("state"), DIAG)
            .await
            .unwrap_err()
            .status,
        500
    );
    assert_eq!(e.prepared_capability(), None);
    let path = dir.path().join("calibration.json");
    let binding = json!({
        "model_sha256": hash(GLIMMER),
        "runtime_sha256": e.profile()["runtime_sha256"],
        "prompt_version": sidepull::PROMPT_VERSION
    });
    cfg.calibration_table = Some(path.clone());
    for dimension in ["model_sha256", "runtime_sha256", "prompt_version"] {
        let mut bad = binding.clone();
        bad[dimension] = json!(hash("different"));
        fs::write(&path, bad.to_string()).unwrap();
        assert!(Engine::start(cfg.clone()).await.is_err());
    }
    fs::write(&path, binding.to_string()).unwrap();
    let calibrated = Engine::start(cfg.clone()).await.unwrap();
    assert_eq!(calibrated.prepared_capability(), None);
    assert!(calibrated.prepare("owner", question()).is_err());
    let fallback = calibrated.decide(request("q"), DIAG).await.unwrap();
    assert_eq!(
        fallback["diagnostics"]["q"]["prompt_version"],
        sidepull::PROMPT_VERSION
    );
    assert!(fallback["diagnostics"]["q"]["calibration"].is_object());
    calibrated.close().await;
    cfg.model_sha256 = Some(hash("wrong pin"));
    assert!(Engine::start(cfg).await.is_err());
}

#[tokio::test]
async fn unprepared_fallback_requires_no_model_side_reuse() {
    let (dir, c) = fixture(true);
    for config in [
        NativeConfig {
            share_prefix: false,
            ..c.clone()
        },
        NativeConfig {
            batched: true,
            ..c.clone()
        },
        {
            let model = dir.path().join("other");
            fs::write(&model, sidepull::GEMMA).unwrap();
            NativeConfig {
                model,
                model_sha256: Some(hash(sidepull::GEMMA)),
                ..c
            }
        },
    ] {
        let e = Engine::start(config).await.unwrap();
        assert_eq!(e.prepared_capability(), None);
        assert!(e.prepare("owner", question()).is_err());
        for _ in 0..2 {
            let v = e.decide(request("id"), DIAG).await.unwrap();
            let d = &v["diagnostics"]["id"];
            assert_eq!(d["prompt_version"], sidepull::PROMPT_VERSION);
            assert_eq!(d["reused_tokens"], 0);
            assert_eq!(v["usage"]["output_tokens"], 0);
        }
        e.close().await;
    }
}
