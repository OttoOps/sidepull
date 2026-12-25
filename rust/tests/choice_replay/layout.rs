mod excerpt;
mod sentences;
use super::*;
use sidepull::research::choice_replay::{ChoiceLayout, FrozenPrompt};

const HEADER: &str = "Use the supplied state to answer one finite decision question. Select exactly one listed label. Do not explain or produce other text.\n\nQUESTION:\nChoose the single best option for the state.\n\nOPTIONS:\nA: z - One\nB: a - Two\n\nSTATE:";
const CUE: &str = "\n\nReply with one option label only.";
const REMINDER: &str = "\n\nTie? Choose ø.";

fn layout(pins: &sidepull::PreparedAdapter, suffix: &str) -> ChoiceLayout {
    assert_eq!(pins.rubric_sha256, hash(HEADER));
    ChoiceLayout {
        source: ChoiceSource {
            model_sha256: pins.model_sha256.clone(),
            runtime_sha256: pins.runtime_sha256.clone(),
            adapter_sha256: pins.sha256.clone(),
            rubric_sha256: pins.rubric_sha256.clone(),
            prompt_version: sidepull::PREPARED_VERSION.into(),
            renderer_version: sidepull::GLIMMER_PROMPT_VERSION.into(),
            keys: vec!["z".into(), "a".into()],
        },
        label_token_ids: vec![10, 11],
        state_suffix: suffix.into(),
    }
}

fn expected(layout: &ChoiceLayout, note: &str) -> FrozenPrompt {
    let rendered = format!("{HEADER}\n{note}{}{CUE}", layout.state_suffix);
    FrozenPrompt {
        layout_sha256: layout.sha256().unwrap(),
        state_sha256: hash(note),
        prompt_sha256: hash(&rendered),
        prompt_tokens: rendered.len() as u64,
    }
}

#[test]
fn layout_pin_agrees_with_an_independent_utf8_encoder() {
    let mut spec = ChoiceLayout {
        source: fixture_scores().0.source,
        label_token_ids: (10..16).collect(),
        state_suffix: REMINDER.into(),
    };
    let original = spec.sha256().unwrap();
    assert_eq!(
        original,
        "c97ddbf64b58549ea7385467868b06014eaed5e9a1a8f5c0c6321423a0aacf1a"
    );
    spec.state_suffix.push(' ');
    assert_ne!(original, spec.sha256().unwrap());
    spec.state_suffix = REMINDER.into();
    spec.label_token_ids.swap(0, 2);
    assert_ne!(original, spec.sha256().unwrap());
    spec.label_token_ids[2] = 12;
    assert!(spec.sha256().is_err());
    spec.label_token_ids.pop();
    assert!(spec.sha256().is_err());
    spec.label_token_ids = (10..16).collect();
    for bad in ["no boundary", "\n\n ", "\n\n<|turn>", CUE, "\n\n\0"] {
        spec.state_suffix = bad.into();
        assert!(spec.sha256().is_err());
    }
    let mut wire = serde_json::to_value(&spec).unwrap();
    wire["unexpected"] = json!(true);
    assert!(serde_json::from_value::<ChoiceLayout>(wire).is_err());
}

#[tokio::test]
async fn frozen_layout_checks_exact_state_and_worker_rendering() {
    let (_dir, config, pins) = adapter_fixture("").await;
    let engine = Engine::start_with_adapter(config, pins.clone())
        .await
        .unwrap();
    let plain = layout(&pins, "");
    let reminder = layout(&pins, REMINDER);
    for spec in [&plain, &reminder] {
        let reader = spec
            .clone()
            .prepare(&engine, "fixture", question())
            .unwrap();
        for note in ["state only", " α🪶  \r\n", "résumé\n\n", &"ü".repeat(400)] {
            let manifest = expected(spec, note);
            let row = reader.capture(note, &manifest).await.unwrap();
            let again = reader.capture(note, &manifest).await.unwrap();
            assert_eq!(row.readout.source, spec.source);
            assert_eq!(row.layout_sha256, manifest.layout_sha256);
            assert_eq!(row.readout.logits, again.readout.logits);
            let serialized = serde_json::to_string(&row).unwrap();
            for sensitive in [
                note,
                &manifest.state_sha256,
                &manifest.prompt_sha256,
                "Tie?",
                "fixture",
            ] {
                assert!(!serialized.contains(sensitive));
            }
            let changed = format!("{note} ");
            assert!(reader.capture(&changed, &manifest).await.is_err());
            let other = if spec.state_suffix.is_empty() {
                &reminder
            } else {
                &plain
            };
            assert!(reader.capture(note, &expected(other, note)).await.is_err());
            let mut wrong = manifest.clone();
            wrong.layout_sha256 = hash("changed layout");
            assert!(reader.capture(note, &wrong).await.is_err());
            wrong = manifest.clone();
            wrong.prompt_tokens += 1;
            assert!(reader.capture(note, &wrong).await.is_err());
            wrong = manifest.clone();
            wrong.prompt_sha256 = hash("unrelated rendering");
            assert!(reader.capture(note, &wrong).await.is_err());
        }
        reader.invalidate().await.unwrap();
        let stale = reader
            .capture("ok", &expected(spec, "ok"))
            .await
            .unwrap_err();
        assert_eq!(stale.code, "stale_prepared");
    }
    engine.close().await;
}

#[tokio::test]
async fn do_not_accept_a_reordered_source_or_ambiguous_state() {
    let (_dir, config, pins) = adapter_fixture("").await;
    let engine = Engine::start_with_adapter(config, pins.clone())
        .await
        .unwrap();
    let spec = layout(&pins, REMINDER);
    let mut bad = spec.clone();
    bad.source.keys.reverse();
    assert!(bad.prepare(&engine, "fixture", question()).is_err());
    let mut bad = spec.clone();
    bad.label_token_ids.reverse();
    assert!(bad.prepare(&engine, "fixture", question()).is_err());
    for field in [
        "model_sha256",
        "runtime_sha256",
        "rubric_sha256",
        "adapter_sha256",
        "renderer_version",
        "prompt_version",
    ] {
        let mut data = serde_json::to_value(&spec).unwrap();
        data["source"][field] = json!(hash("different"));
        let bad: ChoiceLayout = serde_json::from_value(data).unwrap();
        assert!(bad.prepare(&engine, "fixture", question()).is_err());
    }
    let reader = spec
        .clone()
        .prepare(&engine, "fixture", question())
        .unwrap();
    for bad in [
        "",
        "\t\r\n",
        "<|turn>",
        "a\0b",
        "<video>",
        "quoted <image>",
        "text|>",
        REMINDER,
        "a\n\nTie? Choose ø. ",
        CUE,
    ] {
        let err = reader
            .capture(bad, &expected(&spec, bad))
            .await
            .unwrap_err();
        assert_eq!(err.code, "choice_replay_mismatch");
    }
    let mut record = serde_json::to_value(expected(&spec, "fresh state")).unwrap();
    record["state"] = json!("unexpected");
    assert!(serde_json::from_value::<FrozenPrompt>(record).is_err());
    let note = "fresh state";
    reader.capture(note, &expected(&spec, note)).await.unwrap();
    reader.invalidate().await.unwrap();
    engine.close().await;
}
