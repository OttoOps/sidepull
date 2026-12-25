use super::*;
use sha2::{Digest, Sha256};

const LABELS: [&str; 8] = [
    "update",
    "café queue",
    "load 🦊 from cache",
    "90%",
    "écrire",
    "試行",
    "2",
    "c1",
];

fn fixture(i: usize) -> (PhraseLayout, PhraseBinding, Value) {
    let n = 2 + i % 7;
    let phrases: Vec<_> = (0..n)
        .map(|j| LABELS[(i + 3 * j) % 8].to_string())
        .collect();
    let layout = PhraseLayout {
        state: format!("A sample ticket for this replay: {}", phrases.join(", ")),
        instructions: "Choose the best name.".into(),
        phrases,
        unclear: "No standalone phrase.".into(),
    };
    let tokens: Vec<_> = (45..=45 + n as u32).collect();
    let mapping: serde_json::Map<String, Value> = tokens
        .iter()
        .enumerate()
        .map(|(j, id)| (char::from(b'A' + j as u8).to_string(), json!(id)))
        .collect();
    let logits: Vec<_> = (0..=n)
        .map(|j| (((17 * i + 31 * j + 7 * i * j) % 83) as f64 - 41.) / 8.)
        .collect();
    let binding = PhraseBinding {
        model_sha256: "1".repeat(64),
        runtime_sha256: "2".repeat(64),
        prompt_sha256: format!("{:x}", Sha256::digest(format!("frozen {i}"))),
        prompt_tokens: 320,
        content_sha256: layout.compile().unwrap().content_sha256().to_owned(),
        label_token_ids: tokens,
    };
    let diagnostic = json!({
        "model_sha256": binding.model_sha256,
        "runtime_sha256": binding.runtime_sha256,
        "prompt_sha256": binding.prompt_sha256,
        "prompt_tokens": binding.prompt_tokens,
        "prompt_version": sidepull::GLIMMER_PROMPT_VERSION,
        "token_mapping": mapping,
        "raw_label_logits": logits,
        "execution_mode": "full", "callbacks_enabled": false, "generated_tokens": 0,
        "conditional_score_semantics": "softmax_over_allowed_single_token_labels_v1",
        "confidence_formula": "max_probability_v1"
    });
    (layout, binding, diagnostic)
}

#[test]
fn agrees_with_the_python_renderer_and_both_scoring_rules() {
    let mut h = Sha256::new();
    for i in 0..448 {
        let (layout, expected, diagnostic) = fixture(i);
        let rendered = layout.compile().unwrap().request();
        let criteria = &rendered["questions"]["name"]["criteria"];
        let entries = criteria.as_object().unwrap();
        assert_eq!(entries.len(), layout.phrases.len() + 1);
        for (phrase, (name, text)) in layout.phrases.iter().zip(entries.iter()) {
            assert_eq!(name, phrase);
            assert_eq!(text, "");
        }
        assert_eq!(criteria["unclear"], layout.unclear);
        let row = process(Trial::Replay {
            layout,
            expected,
            diagnostic,
        })
        .unwrap();
        h.update(row["content_sha256"].as_str().unwrap());
        for key in ["stripped", "stripped_shape"] {
            let score = &row[key]["score"];
            let order = row[key]["probabilities"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| format!("{:.0}", 1e8 * x.as_f64().unwrap()))
                .collect::<Vec<_>>()
                .join(",");
            h.update(format!(
                "{}|{}|{}|{order}\n",
                score["winner"].as_str().unwrap(),
                row[key]["active"].as_str().unwrap(),
                score["displayed"].as_str().unwrap_or("-")
            ));
        }
    }
    assert_eq!(
        format!("{:x}", h.finalize()),
        "dd396b65d5f2d834f81567920f1c1c538f5d690afdb04b295e7982b40236ecfc"
    );
}

#[test]
fn rejects_nonliteral_ambiguous_and_unsafe_choices() {
    let (original, _, _) = fixture(0);
    for bad in [
        "",
        "Unclear",
        "omitted",
        "UPDATE",
        "a\nb",
        "a\u{2028}b",
        "a\0b",
        "<|start|>",
        "x adds too many words to sample",
        "123456789012345678901234567890123",
    ] {
        let mut changed = original.clone();
        changed.phrases[1] = bad.into();
        if bad != "omitted" {
            changed.state.push_str(bad);
        }
        assert!(changed.compile().is_err(), "{bad:?}");
    }
    let mut few = original;
    few.phrases.pop();
    assert!(few.compile().is_err());
    let (mut many, _, _) = fixture(6);
    many.phrases.push("replay".into());
    assert!(many.compile().is_err());
}

#[test]
fn rejects_mixed_evidence_and_adapters() {
    let (mut layout, pin, row) = fixture(1);
    let prompt = layout.compile().unwrap();
    for (key, value) in [
        ("model_sha256", json!("9".repeat(64))),
        ("runtime_sha256", json!("9".repeat(64))),
        ("prompt_sha256", json!("9".repeat(64))),
        ("prompt_version", json!(sidepull::PREPARED_VERSION)),
        ("prompt_tokens", json!(321)),
        ("token_mapping", json!({"A":46,"B":45,"C":47,"D":48})),
        ("generated_tokens", json!(1)),
        ("callbacks_enabled", json!(true)),
        ("adapter_sha256", json!("9".repeat(64))),
        ("confidence_formula", json!("other")),
        ("raw_label_logits", json!([0, 1, 2])),
        ("raw_label_logits", json!([0, 1, 2, null])),
    ] {
        let mut other = row.clone();
        other[key] = value;
        assert!(prompt.verify(&pin, &other).is_err(), "{key}");
    }
    let mut repeated = pin.clone();
    let mut other = row.clone();
    repeated.label_token_ids[1] = 45;
    other["token_mapping"]["B"] = json!(45);
    assert!(prompt.verify(&repeated, &other).is_err());
    layout.phrases.swap(0, 1);
    assert!(layout.compile().unwrap().verify(&pin, &row).is_err());
}

#[test]
fn tie_breaks_to_first_and_never_displays_unclear() {
    let (layout, pin, mut d) = fixture(0);
    let prompt = layout.compile().unwrap();
    for (logits, winner, display) in [
        ([0., 0., 0.], "c1", None),
        ([0., 0., 4.], "unclear", None),
        ([0., 3., -1.], "c2", Some("c2")),
    ] {
        d["raw_label_logits"] = json!(logits);
        let r = prompt.verify(&pin, &d).unwrap();
        let s = r.evaluate([1., 0., 0., 0.]).unwrap();
        assert_eq!(s.score.winner, winner);
        assert_eq!(s.score.displayed.as_deref(), display);
        assert_eq!(
            s.score.probability,
            s.probabilities.into_iter().reduce(f64::max).unwrap()
        );
        assert!(r.evaluate([f64::NAN, 0., 0., 0.]).is_err());
        assert!(r.evaluate([0., 0., 0., 0.]).is_err());
    }
}

#[test]
fn inspect_excludes_state_and_rejects_extra_data() {
    let x = json!({"action":"inspect","layout":{
        "state":"Do not echo contents of this special entry",
        "instructions":"Choose one.", "phrases":["contents","special entry"], "unclear":"Neither"
    }});
    let mut bytes = Vec::new();
    run(x.to_string().as_bytes(), &mut bytes).unwrap();
    let result: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(result.as_object().unwrap().len(), 2);
    assert_eq!(result["option_count"], 3);
    assert_eq!(result["content_sha256"].as_str().unwrap().len(), 64);
    for invalid in [
        format!("{x}\n{x}"),
        " ".repeat(LIMIT as usize) + &x.to_string(),
        x.to_string().replacen('{', "{\"extra\":1,", 1),
    ] {
        let mut bytes = Vec::new();
        assert!(run(invalid.as_bytes(), &mut bytes).is_none());
        assert!(bytes.is_empty());
    }
}
