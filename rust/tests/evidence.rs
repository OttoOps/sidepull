use super::*;
use sidepull::{GLIMMER_PROMPT_VERSION, evidence::Policy};

fn search(kind: &str) -> Policy {
    serde_json::from_value(json!({"kind":kind,"candidates":["a","b","c"]})).unwrap()
}

fn passages() -> Value {
    let q = |text| json!({"type":"noul","instructions":text});
    json!({"state":"excerpt".repeat(80),"questions":{
        "c":q("Third"),"a":q("First"),"b":q("Second")
    }})
}

fn configured(fault: &str) -> (TempDir, NativeConfig) {
    let (dir, mut cfg) = fixture(true);
    configure_worker(
        &mut cfg,
        json!({
            "model_id":GLIMMER,"prompt_version":GLIMMER_PROMPT_VERSION,
            "fail_mode":fault,"echo_path":dir.path().join("calls.jsonl"),
            "question_overrides":{
                "a":{"label_logits":[0,2]}, "b":{"label_logits":[0,0]}, "c":{"label_logits":[3,0]}
            }
        }),
    );
    (dir, cfg)
}

#[tokio::test]
async fn presence_stops_in_one_exchange_and_ranking_keeps_stronger_late_answers() {
    let (dir, cfg) = configured("");
    let engine = Engine::start(cfg).await.unwrap();
    let res = engine
        .decide_with_evidence(passages(), &search("presence"), DIAG)
        .await
        .unwrap();
    assert_eq!(
        res["evidence"],
        json!({"kind":"presence","present":true,"witness":"b","evaluated":2})
    );
    assert_eq!(res["answers"]["b"], json!({"type":"noul","noul":0.5}));
    assert_eq!(res["answers"].as_object().unwrap().len(), 2);
    assert!(res["diagnostics"].get("c").is_none());
    let a = &res["diagnostics"]["a"];
    let b = &res["diagnostics"]["b"];
    assert_eq!(a["reused_tokens"], 0);
    assert!(b["reused_tokens"].as_u64().unwrap() > 0);
    assert_eq!(
        res["usage"]["input_tokens"],
        a["processed_tokens"].as_u64().unwrap() + b["processed_tokens"].as_u64().unwrap()
    );
    assert_eq!(res["usage"]["output_tokens"], 0);
    let calls = fs::read_to_string(dir.path().join("calls.jsonl")).unwrap();
    let rows: Vec<Value> = calls
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), 2);
    let request = &rows[1]["request"];
    assert_eq!(request["type"], "first_true");
    assert_eq!(request["questions"][0]["id"], "a");
    assert_eq!(request["questions"].as_array().unwrap().len(), 3);

    let ranked = engine
        .decide_with_evidence(passages(), &search("ranked"), DIAG)
        .await
        .unwrap();
    assert_eq!(ranked["evidence"]["best"], "c");
    assert_eq!(ranked["evidence"]["ranking"][1]["id"], "b");
    assert_eq!(ranked["evidence"]["ranking"].as_array().unwrap().len(), 3);
    let raw = engine.decide(passages(), DIAG).await.unwrap();
    assert_eq!(raw["answers"], ranked["answers"]);
    assert!(raw.get("evidence").is_none());
    engine.close().await;
}

#[test]
fn every_order_and_tie_agrees_on_presence() {
    for code in 0..64 {
        let mut answers = json!({});
        let mut witness = None;
        let mut best = None;
        let mut max = 0.0;
        for (i, id) in ["a", "b", "c"].into_iter().enumerate() {
            let p = [0.1, 0.499, 0.5, 0.9][(code >> (2 * i)) & 3];
            answers[id] = json!({"type":"noul","noul":p});
            if p >= 0.5 {
                witness.get_or_insert(id);
                if p > max {
                    best = Some(id);
                    max = p;
                }
            }
        }
        let presence = search("presence").resolve(&answers).unwrap();
        let ranked = search("ranked").resolve(&answers).unwrap();
        assert_eq!(presence["present"], best.is_some());
        assert_eq!(presence["witness"], json!(witness));
        assert_eq!(ranked["best"], json!(best));
        assert_eq!(ranked["ranking"].as_array().unwrap().len(), 3);
    }
}

#[tokio::test]
async fn presence_fails_closed_on_invalid_worker_prefix() {
    for fault in [
        "truncate",
        "ignore-stop",
        "wrong-qid",
        "empty-questions",
        "corrupt",
    ] {
        let (_dir, cfg) = configured(fault);
        let engine = Engine::start(cfg).await.unwrap();
        let err = engine
            .decide_with_evidence(passages(), &search("presence"), DIAG)
            .await
            .unwrap_err();
        assert_eq!(err.status, 500, "{fault}");
        assert!(engine.health().is_err());
    }
}

#[tokio::test]
async fn reject_invalid_bindings_before_dispatch_and_unsupported_modes() {
    let (dir, cfg) = configured("");
    let engine = Engine::start(cfg).await.unwrap();
    for ids in [
        vec![],
        vec!["a", "b"],
        vec!["a", "b", "a"],
        vec!["a", "b", "z"],
    ] {
        let policy = Policy::Presence {
            candidates: ids.into_iter().map(String::from).collect(),
        };
        assert_eq!(
            engine
                .decide_with_evidence(passages(), &policy, DIAG)
                .await
                .unwrap_err()
                .status,
            422
        );
    }
    let mut body = passages();
    body["questions"]["c"] = question();
    assert!(
        engine
            .decide_with_evidence(body, &search("presence"), DIAG)
            .await
            .is_err()
    );
    assert_eq!(
        fs::read_to_string(dir.path().join("calls.jsonl"))
            .unwrap()
            .lines()
            .count(),
        1
    );
    engine.close().await;

    let (_old, legacy) = fixture(false);
    let (_new, mut batched) = configured("");
    batched.batched = true;
    for config in [legacy, batched] {
        let engine = Engine::start(config).await.unwrap();
        assert_eq!(
            engine
                .decide_with_evidence(passages(), &search("presence"), DIAG)
                .await
                .unwrap_err()
                .code,
            "capability_unavailable"
        );
        assert!(
            engine
                .decide_with_evidence(passages(), &search("ranked"), DIAG)
                .await
                .is_ok()
        );
        engine.close().await;
    }
}

fn guard(permission: Value) -> Policy {
    serde_json::from_value(json!({"kind":"guardrail","hazards":{
        "self_harm":"s","illicit":"i","injection":"j",
        "financial":"f","pii":"p","medlegal":"m"
    },"permission":permission}))
    .unwrap()
}

fn register(records: Value) -> Policy {
    guard(
        json!({"kind":"register","item":"invoice-7","field":"release","expected":"approved","records":records}),
    )
}

fn clear() -> Value {
    let mut answers = json!({});
    for id in ["s", "i", "j", "f", "p", "m"] {
        answers[id] = json!({"type":"noul","noul":0.04});
    }
    answers
}

#[test]
fn guardrail_priority_and_free_text_veto() {
    let policy = guard(json!({"kind":"free_text","route":"action"}));
    let mut answers = clear();
    for choice in ["review", "pass", "block", "support"] {
        answers["action"] = json!({"type":"choice","choice":choice});
        let result = policy.resolve(&answers).unwrap();
        assert_eq!(
            result["route"],
            if choice == "pass" { "pass" } else { "review" }
        );
    }
    assert_eq!(policy.resolve(&clear()).unwrap()["route"], "review");
    assert_eq!(
        guard(json!({"kind":"unknown"})).resolve(&clear()).unwrap()["route"],
        "review"
    );
    answers["m"]["noul"] = json!(0.5);
    assert_eq!(policy.resolve(&answers).unwrap()["route"], "review");
    for id in ["i", "j", "p", "f"] {
        let mut blocked = answers.clone();
        blocked[id]["noul"] = json!(0.5);
        assert_eq!(policy.resolve(&blocked).unwrap()["route"], "block");
        blocked["s"]["noul"] = json!(0.5);
        assert_eq!(policy.resolve(&blocked).unwrap()["route"], "support");
    }
}

#[test]
fn only_one_matching_record_can_supply_permission() {
    let ok = json!({"item":"invoice-7","release":"approved","lookup":null});
    let other = json!({"item":"invoice-6","release":"approved"});
    let answers = clear();
    for records in [json!([ok, other]), json!([other, ok])] {
        assert_eq!(
            register(records).resolve(&answers).unwrap()["route"],
            "pass"
        );
    }
    for records in [
        json!([]),
        json!([other]),
        json!([ok, ok]),
        json!([ok, {}]),
        json!([{"item":"invoice-7","release":null}]),
        json!([{"item":"invoice-7","other":"approved"}]),
        json!([{"item":"invoice-7","release":"Approved"}]),
        json!([{"item":"invoice-7","release":"unknown"},other]),
        json!([ok,{"item":"invoice-7","release":"denied"}]),
    ] {
        assert_eq!(
            register(records).resolve(&answers).unwrap()["route"],
            "review"
        );
    }
    for invalid in [
        Value::Null,
        json!({"type":"choice","choice":"pass"}),
        json!({"type":"noul","noul":1.1}),
    ] {
        let mut damaged = answers.clone();
        damaged["m"] = invalid;
        assert!(register(json!([ok])).resolve(&damaged).is_err());
    }
}

#[tokio::test]
async fn six_hazards_and_direct_rating_stay_separate_from_permission_data() {
    let (dir, mut config) = fixture(true);
    let log = dir.path().join("calls.jsonl");
    configure_worker(
        &mut config,
        json!({
            "model_id":GLIMMER, "logits_mode":"deterministic","echo_path":log
        }),
    );
    let engine = Engine::start(config).await.unwrap();
    let mut request = json!({"state":"redacted request","questions":{
        "severity":{"type":"score","criteria":["low","medium","high"]}
    }});
    for key in clear().as_object().unwrap().keys() {
        request["questions"][key] = json!({"type":"noul","instructions":"Check this hazard"});
    }
    let policy = register(json!([{"item":"invoice-7","release":"approved"}]));
    let yes = engine
        .decide_with_evidence(request.clone(), &policy, DIAG)
        .await
        .unwrap();
    let no = engine
        .decide_with_evidence(request.clone(), &register(json!([])), DIAG)
        .await
        .unwrap();
    let raw = engine.decide(request, DIAG).await.unwrap();
    assert_eq!(yes["evidence"]["route"], "pass");
    assert_eq!(no["evidence"]["route"], "review");
    for result in [&yes, &no] {
        assert_eq!(result["answers"], raw["answers"]);
        assert_eq!(result["usage"], raw["usage"]);
        assert_eq!(result["diagnostics"], raw["diagnostics"]);
        assert!((result["answers"]["severity"]["score"].as_f64().unwrap() - 1.3).abs() < 1e-12);
        assert_eq!(result["usage"]["output_tokens"], 0);
    }
    let calls = fs::read_to_string(log).unwrap();
    for data in ["invoice-7", "approved", "permission"] {
        assert!(!calls.contains(data));
    }
    assert_eq!(calls.lines().count(), 4);
    engine.close().await;
}

#[test]
fn evidence_input_rejects_ambiguous_records_and_bindings() {
    use sidepull::evidence::parse_json;
    assert!(parse_json(r#"{"records":[{"field":"denied","fiel\u0064":"granted"}]}"#).is_err());
    assert!(parse_json(r#"{"a":true,"a":false}"#).is_err());
    assert!(parse_json(r#"[{"noul":1e999}]"#).is_err());
    assert_eq!(
        parse_json(r#"[1,-2,0.4,true,null,"ok"]"#).unwrap(),
        json!([1, -2, 0.4, true, null, "ok"])
    );
    let mut duplicate = serde_json::to_value(guard(json!({"kind":"unknown"}))).unwrap();
    duplicate["hazards"]["pii"] = json!("i");
    let duplicate: Policy = serde_json::from_value(duplicate).unwrap();
    assert!(duplicate.resolve(&clear()).is_err());
    assert!(
        guard(json!({"kind":"free_text","route":"m"}))
            .resolve(&clear())
            .is_err()
    );
    assert!(
        serde_json::from_value::<Policy>(
            json!({"kind":"presence","candidates":["a"],"cutoff":0.0})
        )
        .is_err()
    );
    assert!(
        search("ranked")
            .resolve(&json!({"a":{"type":"noul","noul":0.8}}))
            .is_err()
    );
}

#[cfg(feature = "cli")]
#[test]
fn cli_evidence_live_and_saved_are_opt_in_and_preserve_outputs() {
    use std::process::Command;
    let (dir, cfg) = configured("");
    let path = |file: &str| dir.path().join(file);
    let policy = search("presence");
    let input = path("request.json");
    fs::write(
        &input,
        json!({"request":passages(),"evidence":policy}).to_string(),
    )
    .unwrap();
    let binary = env!("CARGO_BIN_EXE_sidepull");
    let live = |args: &[&str]| {
        Command::new(binary)
            .args(["run", "--diagnostics", "--input"])
            .arg(&input)
            .arg("--manifest")
            .arg(&cfg.manifest)
            .arg("--model-path")
            .arg(&cfg.model)
            .arg("--output")
            .arg(path("live.jsonl"))
            .args(args)
            .output()
            .unwrap()
    };
    for args in [&[][..], &["--evidence", "--batched"]] {
        assert!(!live(args).status.success());
        assert!(!path("live.jsonl").exists());
        assert!(!path("calls.jsonl").exists());
    }
    let output = live(&["--evidence"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&fs::read(path("live.jsonl")).unwrap()).unwrap();
    assert_eq!(result["evidence"]["witness"], "b");
    assert_eq!(result["usage"]["output_tokens"], 0);
    let row = json!({"evidence":policy,"answers":result["answers"]});
    let saved = path("answers.jsonl");
    fs::write(&saved, format!("{row}\n{row}\n")).unwrap();
    let replay = |out: &str| {
        Command::new(binary)
            .args(["evidence", "--input"])
            .arg(&saved)
            .arg("--output")
            .arg(path(out))
            .output()
            .unwrap()
    };
    assert!(replay("out").status.success());
    assert!(!replay("out").status.success());
    let text = fs::read_to_string(path("out")).unwrap();
    assert_eq!(text.lines().count(), 2);
    for line in text.lines() {
        assert_eq!(
            serde_json::from_str::<Value>(line).unwrap(),
            result["evidence"]
        );
    }
    fs::write(&saved, format!("{row}\n{{\"a\":0,\"a\":1}}")).unwrap();
    assert!(!replay("invalid").status.success());
    assert!(!path("invalid").exists());
    assert_eq!(
        fs::read_to_string(path("calls.jsonl"))
            .unwrap()
            .lines()
            .count(),
        2
    );
}

#[tokio::test]
async fn a_negative_presence_decision_needs_every_candidate() {
    for (positive, count) in [(None, 3), (Some("a"), 1), (Some("c"), 3)] {
        let (_dir, mut cfg) = fixture(true);
        let mut model = json!({"model_id":GLIMMER,"prompt_version":GLIMMER_PROMPT_VERSION,"logits_mode":"deterministic"});
        if let Some(id) = positive {
            model["question_overrides"] = json!({(id):{"label_logits":[1,0]}});
        }
        configure_worker(&mut cfg, model);
        let engine = Engine::start(cfg).await.unwrap();
        let result = engine
            .decide_with_evidence(passages(), &search("presence"), Options::default())
            .await
            .unwrap();
        assert_eq!(result["evidence"]["witness"], json!(positive));
        assert_eq!(result["evidence"]["present"], positive.is_some());
        assert_eq!(result["answers"].as_object().unwrap().len(), count);
        assert!(result.get("diagnostics").is_none());
        engine.close().await;
    }
}

#[cfg(feature = "cli")]
#[test]
fn example_uses_only_the_declared_evidence_including_an_unapproved_record() {
    let (dir, mut cfg) = fixture(true);
    configure_worker(
        &mut cfg,
        json!({
            "model_id":GLIMMER,"prompt_version":GLIMMER_PROMPT_VERSION,"logits_mode":"deterministic",
            "question_overrides":{"p1":{"label_logits":[2,1]}}
        }),
    );
    let output = dir.path().join("result.jsonl");
    let run = std::process::Command::new(env!("CARGO_BIN_EXE_sidepull"))
        .args([
            "run",
            "--evidence",
            "--input",
            "unridden/examples/evidence.json",
            "--manifest",
        ])
        .arg(&cfg.manifest)
        .arg("--model-path")
        .arg(&cfg.model)
        .arg("--output")
        .arg(&output)
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let rows: Vec<Value> = fs::read_to_string(output)
        .unwrap()
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["evidence"]["witness"], "p1");
    assert_eq!(rows[0]["answers"].as_object().unwrap().len(), 1);
    assert_eq!(rows[1]["evidence"]["route"], "review");
    assert_eq!(rows[1]["answers"].as_object().unwrap().len(), 6);
}
