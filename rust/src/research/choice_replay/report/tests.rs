use super::*;
use serde_json::{Value, json};

fn sample() -> (Value, Value) {
    let source = json!({
        "model_sha256":"a".repeat(64),
        "runtime_bundle_sha256":"b".repeat(64),
        "capture_sha256":"c".repeat(64),
        "rubric_sha256":"d".repeat(64),
        "keys":KEYS,
        "label_token_ids":[45,46,47,48]
    });
    let mut weights = vec![[0.; 4]; WIDTH + 1];
    weights[0] = [0.35, -0.15, 0., 0.1];
    weights[1] = [1., 0., 0., 0.];
    weights[WIDTH] = [0., 1., 0., 0.];
    let mut center = vec![0.; WIDTH];
    center[0] = 1.;
    center[WIDTH - 1] = 2.;
    let mut last = vec![0.; WIDTH];
    last[0] = 4.;
    last[WIDTH - 1] = 6.;
    (
        json!({"source":source,"fit_sha256":"e".repeat(64),
            "format":"glimmer-report-reader-v1","coefficients":weights,"center":center,"gamma":0.5}),
        json!({"source":source,"prompt_sha256":"f".repeat(64),
            "prompt_tokens":22,"generated_tokens":0,"reused_tokens":0,
            "last":last,"logits":[4.,2.,1.,1.]}),
    )
}

fn open(value: &Value) -> Result<ReportHead, GateError> {
    let bytes = serde_json::to_vec(value).unwrap();
    ReportHead::open(&bytes, &hash(&bytes))
}

fn binding(bytes: &[u8]) -> ReportBinding {
    ReportBinding {
        prompt_sha256: "f".repeat(64),
        prompt_tokens: 22,
        record_sha256: hash(bytes),
    }
}

fn run(head: &ReportHead, row: &Value) -> Result<ReportScore, GateError> {
    let bytes = serde_json::to_vec(row).unwrap();
    head.replay(&bytes, &binding(&bytes))
}

#[test]
fn normalize_the_residual_and_preserve_the_winner() {
    let (head, mut row) = sample();
    let model = open(&head).unwrap();
    let actual = run(&model, &row).unwrap();
    let expected = stable_softmax(&[1.95, 0.65, -0.5, -0.4]).unwrap();
    for (a, b) in actual.probabilities.iter().zip(expected.iter()) {
        assert!((a - b).abs() < 1e-14);
    }
    assert_eq!(actual.winner, "broken");
    assert_eq!(actual.active, "broken");
    assert_eq!(actual.display, Some("broken"));
    assert_eq!(actual.confidence, actual.probabilities[0]);
    row["logits"] = json!([0., 0., 0., 12.]);
    let unclear = run(&model, &row).unwrap();
    assert_eq!(unclear.winner, "unclear");
    assert_eq!(unclear.active, "broken");
    assert_eq!(unclear.display, None);
}

#[test]
fn a_tie_and_zero_expected_savings_stay_hidden() {
    let tie = ReportHead::decision(&[0.; 4]).unwrap();
    assert_eq!(tie.active, "broken");
    assert_eq!(tie.display, None);
    let zero = ReportHead::decision(&[0., 0., -1000., -1000.]).unwrap();
    assert_eq!(zero.value, 1.);
    assert_eq!(zero.display, None);
}

#[test]
fn reject_changed_inputs_before_scoring() {
    let (mut head, mut row) = sample();
    let model = open(&head).unwrap();
    let a = serde_json::to_vec(&head).unwrap();
    assert!(ReportHead::open(&a, &"0".repeat(64)).is_err());
    let b = serde_json::to_vec(&row).unwrap();
    let mut expected = binding(&b);
    expected.prompt_tokens += 1;
    assert!(model.replay(&b, &expected).is_err());
    let original = binding(&b);
    row["logits"][2] = json!(5.);
    assert!(
        model
            .replay(&serde_json::to_vec(&row).unwrap(), &original)
            .is_err()
    );
    for (k, v) in [
        ("generated_tokens", json!(1)),
        ("reused_tokens", json!(1)),
        ("prompt_sha256", json!("0".repeat(64))),
        ("last", json!([1.])),
        ("last", head["center"].clone()),
        ("last", json!(vec![0.; WIDTH])),
        ("last", json!(vec![1e100; WIDTH])),
        ("logits", json!([1., 2.])),
        ("extra", json!(0)),
    ] {
        let mut altered = row.clone();
        altered[k] = v;
        assert!(run(&model, &altered).is_err(), "{k}");
    }
    for k in [
        "model_sha256",
        "capture_sha256",
        "runtime_bundle_sha256",
        "rubric_sha256",
    ] {
        let mut altered = row.clone();
        altered["source"][k] = json!("0".repeat(64));
        assert!(run(&model, &altered).is_err(), "{k}");
    }
    for (k, v) in [
        ("format", json!("unknown")),
        ("fit_sha256", json!("x".repeat(64))),
        ("coefficients", json!([])),
        ("center", json!([])),
        ("extra", json!(1)),
    ] {
        let mut altered = head.clone();
        altered[k] = v;
        assert!(open(&altered).is_err(), "{k}");
    }
    head["source"]["keys"][0] = json!("upkeep");
    assert!(open(&head).is_err());
}

#[test]
fn reproduce_numpy_for_dense_vectors_and_all_four_actions() {
    let (mut head, mut row) = sample();
    let center: Vec<f64> = (0..WIDTH).map(|i| ((i % 17) as f64 - 8.) / 32.).collect();
    let mut coefficients = vec![[-0.25, 0.5, 0., -0.75]];
    coefficients.extend(
        (0..WIDTH).map(|i| [1, 2, 3, 4].map(|m| (((i * m + m * 7) % 29) as f64 - 14.) / 8.)),
    );
    head["center"] = json!(center);
    head["coefficients"] = json!(coefficients);
    head["gamma"] = json!(0.75);
    let model = open(&head).unwrap();
    let mut output = Vec::new();
    let mut actions = Vec::new();
    for n in 0..48 {
        let last: Vec<f32> = (0..WIDTH)
            .map(|i| (((i * (n + 2) + n * 3) % 37) as f32 - 18.) / 16.)
            .collect();
        let z = [1, 2, 3, 4].map(|m| (((m * n * 3 + m * 5) % 17) as f64 - 8.) / 2.);
        row["last"] = json!(last);
        row["logits"] = json!(z);
        let score = run(&model, &row).unwrap();
        for p in score.probabilities {
            output.extend_from_slice(&((p * 1e9).round() as i64).to_le_bytes());
        }
        let key = score.display.unwrap_or("unclear");
        actions.push(KEYS.iter().position(|k| *k == key).unwrap() as u8);
    }
    output.extend(actions);
    assert_eq!(
        hash(&output),
        "eca41773dd8c7f0679b408e690c9e2acb7617ee28802c717a36f0ae27ee230ce"
    );
}
