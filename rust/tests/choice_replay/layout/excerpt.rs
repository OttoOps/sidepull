use super::*;
use sidepull::research::choice_replay::{FrozenExcerpt, RankedExcerpt};

const FLAT: &str = "ready. earlier text. now 戸. all done.";
const RENDERED: &str = "... now 戸. all done.";

fn projected() -> RankedExcerpt {
    RankedExcerpt {
        selector_sha256: hash("study rule"),
        limit_chars: 20,
        ends: vec![6, 20, 29, 39],
        priority: vec![2, 0, 3, 1],
    }
}

#[test]
fn ranked_selection_agrees_with_independent_utf8_manifest() {
    let mut plan = projected();
    assert_eq!(
        plan.sha256(FLAT).unwrap(),
        "a7d19d50ec9c8c115ba7da890ad38d74cdf25506dc4c49f699f016071b2af334"
    );
    assert_eq!(plan.render(FLAT).unwrap(), RENDERED);
    assert!(RENDERED.len() > plan.limit_chars);
    plan.limit_chars = 21;
    assert_eq!(plan.render(FLAT).unwrap(), "ready. ... now 戸. ...");
    plan.limit_chars = 14;
    assert_eq!(plan.render(FLAT).unwrap(), "... now 戸. ...");
    plan.limit_chars = 9;
    assert!(plan.render(FLAT).is_err());
    plan.limit_chars = FLAT.chars().count();
    assert_eq!(plan.render(FLAT).unwrap(), FLAT);
}

#[test]
fn reject_ambiguous_segments_and_unsafe_omissions() {
    for priority in [vec![1, 1, 3, 0], vec![2, 1, 3, 4], vec![2, 0, 3], vec![]] {
        let mut plan = projected();
        plan.priority = priority;
        assert!(plan.render(FLAT).is_err());
    }
    for ends in [
        vec![6, 20, 27, 39],
        vec![6, 20, 39, 39],
        vec![6, 29, 20, 39],
        vec![6, 19, 29, 39],
        vec![6, 20, 29, 38],
        vec![usize::MAX, 20, 29, 39],
    ] {
        let mut plan = projected();
        plan.ends = ends;
        assert!(plan.render(FLAT).is_err());
    }
    for bad in [
        "earlier  ok..",
        "h<|turn>ack!!",
        "prior\nstate!!",
        "prior\tstate!!",
        "<image> done.",
        "log\u{0} retained",
        "html <video>!",
    ] {
        let flat = FLAT.replace("earlier text.", bad);
        assert_eq!(flat.len(), FLAT.len());
        assert!(projected().render(&flat).is_err());
    }
    let mut plan = projected();
    plan.limit_chars = 0;
    assert!(plan.render(FLAT).is_err());
    plan.limit_chars = 20;
    plan.selector_sha256.clear();
    assert!(plan.render(FLAT).is_err());
    let long = vec!["a"; 129].join(" ");
    let plan = RankedExcerpt {
        ends: (1..=long.len()).step_by(2).collect(),
        priority: (0..129).collect(),
        ..projected()
    };
    assert!(plan.render(&long).is_err());
    let mut request = serde_json::to_value(projected()).unwrap();
    request["unchecked"] = serde_json::Value::Bool(true);
    assert!(serde_json::from_value::<RankedExcerpt>(request).is_err());
}

#[tokio::test]
async fn lock_the_whole_input_even_when_the_selected_prompt_is_identical() {
    let (_dir, config, pins) = adapter_fixture("").await;
    let engine = Engine::start_with_adapter(config, pins.clone())
        .await
        .unwrap();
    let spec = layout(&pins, REMINDER);
    let reader = spec
        .clone()
        .prepare(&engine, "fixture", question())
        .unwrap();
    let mut plan = projected();
    let manifest = FrozenExcerpt {
        projection_sha256: plan.sha256(FLAT).unwrap(),
        prompt: expected(&spec, RENDERED),
    };
    let a = reader
        .capture_excerpt(FLAT, &plan, &manifest)
        .await
        .unwrap();
    let b = reader.capture(RENDERED, &manifest.prompt).await.unwrap();
    assert_eq!(a.readout.logits, b.readout.logits);
    let text = serde_json::to_string(&a).unwrap();
    for s in [
        FLAT,
        RENDERED,
        &manifest.projection_sha256,
        &plan.selector_sha256,
    ] {
        assert!(!text.contains(s));
    }
    let other = FLAT.replace("earlier text.", "earlier test.");
    assert_eq!(plan.render(&other).unwrap(), RENDERED);
    assert!(
        reader
            .capture_excerpt(&other, &plan, &manifest)
            .await
            .is_err()
    );
    let bad = FrozenExcerpt {
        projection_sha256: manifest.projection_sha256.clone(),
        prompt: expected(&spec, "different"),
    };
    assert!(reader.capture_excerpt(FLAT, &plan, &bad).await.is_err());
    plan.priority.swap(1, 3);
    assert_eq!(plan.render(FLAT).unwrap(), RENDERED);
    assert!(
        reader
            .capture_excerpt(FLAT, &plan, &manifest)
            .await
            .is_err()
    );
    plan = projected();
    plan.selector_sha256 = hash("other selector");
    assert!(
        reader
            .capture_excerpt(FLAT, &plan, &manifest)
            .await
            .is_err()
    );
    reader.invalidate().await.unwrap();
    engine.close().await;
}
