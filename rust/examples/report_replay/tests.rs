use super::*;
use serde_json::Value;
use std::io::BufReader;

fn sample() -> Vec<String> {
    let source = json!({
        "model_sha256":"a".repeat(64), "runtime_bundle_sha256":"b".repeat(64),
        "capture_sha256":"c".repeat(64), "rubric_sha256":"d".repeat(64),
        "keys":["broken","experience","upkeep","unclear"], "label_token_ids":[45,46,47,48]
    });
    let head = json!({
        "source":source,"format":"glimmer-report-reader-v1","fit_sha256":"e".repeat(64),
        "center":vec![0.;6656],"coefficients":vec![[0.;4];6657],"gamma":1.
    })
    .to_string();
    let mut rows = Vec::new();
    let mut bindings = Vec::new();
    for (i, class) in [0, 3, 2, 1].into_iter().enumerate() {
        let mut logits = [0.; 4];
        logits[class] = 5.;
        let prompt = hash(&[i as u8]);
        let record = json!({
            "source":source,"prompt_sha256":prompt,"prompt_tokens":22,
            "generated_tokens":0,"reused_tokens":0,"logits":logits,"last":vec![1.;6656]
        })
        .to_string();
        bindings.push(json!({"prompt_sha256":prompt,"prompt_tokens":22,"record_sha256":hash(record.as_bytes())}));
        rows.push(record);
    }
    let manifest = json!({"format":"glimmer-report-batch-v1","head_sha256":hash(head.as_bytes()),"rows":bindings});
    rows.splice(0..0, [manifest.to_string(), head]);
    rows
}

fn stream(lines: &[String]) -> String {
    lines.join("\n") + "\n"
}

fn rejected(pin: &str, data: &str) {
    let mut output = Vec::new();
    assert!(run(pin, data.as_bytes(), &mut output).is_none());
    assert!(output.is_empty());
}

#[test]
fn replay_in_manifest_order_without_echoing_activations() {
    let lines = sample();
    let pin = hash(lines[0].as_bytes());
    let data = stream(&lines);
    assert_eq!(
        pin,
        "d82bc574a46a3545f627772575156c09baaed75cef8fb16b1b84f816b12def12"
    );
    assert_eq!(
        hash(data.as_bytes()),
        "e2ce407a28d2ee74f687de17075bc81587f030d9e243b76fb5854c8b58b63ece"
    );
    let mut output = Vec::new();
    run(
        &pin,
        BufReader::with_capacity(11, data.as_bytes()),
        &mut output,
    )
    .unwrap();
    let doc: Value = serde_json::from_slice(&output).unwrap();
    assert_eq!(doc["manifest_sha256"], pin);
    assert_eq!(doc["format"], "glimmer-report-scores-v1");
    let scores = doc["scores"].as_array().unwrap();
    assert_eq!(scores.len(), 4);
    for (s, action) in scores
        .iter()
        .zip(["broken", "unclear", "upkeep", "experience"])
    {
        assert_eq!(s["winner"], action);
        assert_eq!(s["display"], json!((action != "unclear").then_some(action)));
        assert!(s.get("last").is_none() && s.get("source").is_none());
    }
}

#[test]
fn reject_partial_reordered_or_appended_records_before_writing() {
    let mut lines = sample();
    let pin = hash(lines[0].as_bytes());
    let text = stream(&lines);
    rejected(&hash(b"wrong"), &text);
    rejected(&pin, text.trim_end());
    rejected(&pin, &stream(&lines[..5]));
    rejected(&pin, &(text + "\n"));
    lines.swap(4, 5);
    rejected(&pin, &stream(&lines));
    lines.swap(4, 5);
    lines[1].push(' ');
    rejected(&pin, &stream(&lines));
}

#[test]
fn reject_duplicate_prompts_even_if_trusted_manifest_repeats_one() {
    let mut lines = sample();
    let mut index: Value = serde_json::from_str(&lines[0]).unwrap();
    index["rows"][3] = index["rows"][0].clone();
    lines[5] = lines[2].clone();
    lines[0] = index.to_string();
    rejected(&hash(lines[0].as_bytes()), &stream(&lines));
}

#[test]
fn bound_each_line_including_an_unterminated_record() {
    assert_eq!(line(&mut &b"123\n"[..], 3), Some(b"123".to_vec()));
    for text in ["1234\n", "1234", "12\r\n", "\n", ""] {
        assert!(line(&mut text.as_bytes(), 3).is_none());
    }
}
