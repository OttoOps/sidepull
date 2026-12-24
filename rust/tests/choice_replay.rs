use super::*;
use sidepull::research::choice_replay::{ChoiceReadout, ChoiceSource, ChoiceTrial};

fn fixture_scores() -> (ChoiceReadout, ChoiceTrial) {
    let source = ChoiceSource {
        model_sha256: hash("model"),
        runtime_sha256: hash("runtime"),
        adapter_sha256: hash("adapter"),
        rubric_sha256: hash("rubric"),
        prompt_version: sidepull::PREPARED_VERSION.into(),
        keys: ["I", "T", "R", "W", "F", "U"].map(str::to_owned).to_vec(),
    };
    let readout = ChoiceReadout {
        source: source.clone(),
        logits: vec![1.4, -0.2, 2., -0.4, -0.8, 1.05],
    };
    let trial = ChoiceTrial {
        source,
        logit_scale: 1.3,
        offsets: vec![0.6, 0.1, -0.3, 0.1, 0.2, 0.6],
        abstain_key: "U".into(),
        minimum_probability: 0.60,
        minimum_margin: 0.15,
    };
    (readout, trial)
}

#[tokio::test]
async fn capture_retains_only_provenance_and_logits() {
    let (_dir, config, pins) = adapter_fixture("").await;
    let engine = Engine::start_with_adapter(config, pins.clone())
        .await
        .unwrap();
    let handle = engine.prepare_adapted("fixture-owner", question()).unwrap();
    let bare = engine.prepare("fixture-owner", question()).unwrap();
    let response = engine
        .decide_prepared(&handle, "request-one", json!("private example"), DIAG)
        .await
        .unwrap();
    let d = &response["diagnostics"]["request-one"];
    let original = response.clone();
    assert!(ChoiceReadout::capture(&bare, d).is_err());
    let capture = ChoiceReadout::capture(&handle, d).unwrap();
    assert_eq!(capture.source.keys, ["z", "a"]);
    assert_eq!(capture.source.adapter_sha256, pins.sha256);
    assert_eq!(capture.source.rubric_sha256, pins.rubric_sha256);
    let row = serde_json::to_string(&capture).unwrap();
    for field in [
        "private example",
        "request-one",
        "fixture-owner",
        "prompt_sha256",
        "timing_ms",
        "token_mapping",
    ] {
        assert!(!row.contains(field));
    }
    for (key, bad) in [
        ("generated_tokens", json!(1)),
        ("execution_mode", json!("partial")),
        ("token_mapping", json!({"A": 4, "B": 4})),
        ("token_mapping", json!({"A": 4, "C": 5})),
        ("token_mapping", Value::Null),
        ("confidence_formula", json!("other")),
        ("callbacks_enabled", json!(true)),
        ("prompt_version", json!(sidepull::GLIMMER_PROMPT_VERSION)),
        ("adapter_sha256", json!(hash("mismatch"))),
        ("raw_label_logits", json!([1.0])),
        ("model_sha256", Value::Null),
        ("conditional_score_semantics", Value::Null),
    ] {
        let mut wrong = d.clone();
        wrong[key] = bad;
        assert!(ChoiceReadout::capture(&handle, &wrong).is_err(), "{key}");
    }
    engine.close().await;
    let saved: ChoiceReadout = serde_json::from_str(&row).unwrap();
    let trial = ChoiceTrial {
        source: capture.source,
        logit_scale: 1.,
        offsets: vec![0.; 2],
        abstain_key: "a".into(),
        minimum_probability: 0.,
        minimum_margin: 0.,
    };
    let pair = trial.compare(&saved).unwrap();
    assert_eq!(pair.original, pair.alternative);
    assert_eq!(response, original);
    assert_eq!(
        response["answers"]["request-one"]["confidence"],
        pair.original.probability
    );
    assert_eq!(d["probability_margin"], pair.original.margin);
    assert_eq!(
        response["answers"]["request-one"]["choice"],
        pair.original.winner
    );
}

#[test]
fn fixed_vectors_match_independent_python_decoding() {
    let (mut row, mut policy) = fixture_scores();
    let result = policy.compare(&row).unwrap();
    assert_eq!(result.original.winner, "R");
    assert_eq!(result.alternative.winner, "I");
    assert!(result.original.displayed.is_none() && result.alternative.displayed.is_none());
    assert!((result.original.probability - 0.45498309993002034).abs() < 1e-14);
    assert!((result.alternative.probability - 0.3712012462505703).abs() < 1e-14);
    assert!((result.alternative.margin - 0.04197527481606128).abs() < 1e-14);
    row.logits = vec![0.1, -1., 5.2, 0., 0.5, 0.7];
    let raw = policy.compare(&row).unwrap().original;
    assert_eq!(raw.displayed.as_deref(), Some("R"));
    policy.minimum_probability = raw.probability;
    policy.minimum_margin = raw.margin;
    assert_eq!(policy.compare(&row).unwrap().original, raw);
    policy.minimum_margin = raw.margin.next_up();
    assert!(policy.compare(&row).unwrap().original.displayed.is_none());
    row.logits = vec![0., 0., 0., 0., 0., 10.];
    let blank = policy.compare(&row).unwrap();
    assert_eq!(blank.original.winner, "U");
    assert!(blank.original.displayed.is_none());
    policy.offsets[2] = 20.;
    assert_eq!(
        policy
            .compare(&row)
            .unwrap()
            .alternative
            .displayed
            .as_deref(),
        Some("R")
    );
}

#[test]
fn reject_mismatched_bindings_and_malformed_trials() {
    let (mut row, trial) = fixture_scores();
    for key in [
        "adapter_sha256",
        "model_sha256",
        "runtime_sha256",
        "rubric_sha256",
        "prompt_version",
    ] {
        let mut value = json!(&trial);
        value["source"][key] = json!(hash("wrong"));
        let wrong: ChoiceTrial = serde_json::from_value(value).unwrap();
        assert!(wrong.compare(&row).is_err(), "{key}");
    }
    let mut wrong = trial.clone();
    wrong.source.keys.swap(1, 2);
    assert!(wrong.compare(&row).is_err());
    for key in [
        "offsets",
        "logit_scale",
        "minimum_margin",
        "minimum_probability",
        "abstain_key",
    ] {
        let mut value = json!(&trial);
        value[key] = match key {
            "offsets" => json!([0.]),
            "abstain_key" => json!("none"),
            _ => json!(-1.),
        };
        let bad: ChoiceTrial = serde_json::from_value(value).unwrap();
        assert!(bad.compare(&row).is_err(), "{key}");
    }
    let mut extra = json!(&row);
    extra["state"] = json!("not part of a readout");
    assert!(serde_json::from_value::<ChoiceReadout>(extra).is_err());
    let mut overflow = trial.clone();
    overflow.logit_scale = f64::MAX;
    assert!(overflow.compare(&row).is_err());
    row.logits[1] = f64::NAN;
    assert!(trial.compare(&row).is_err());
    row.logits[1] = 0.;
    row.source.keys[1] = "U".into();
    let mut duplicate = trial;
    duplicate.source = row.source.clone();
    assert!(duplicate.compare(&row).is_err());
}
