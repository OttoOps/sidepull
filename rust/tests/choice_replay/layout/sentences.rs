use sidepull::research::choice_replay::RankedExcerpt;

const POLICY: &str = "5a7fcfc5acf056a0fa7243cbbc91c0be2fffbe8330b278303080d10e01eac1c8";

#[test]
fn sentence_order_and_gaps_match_the_offline_reference() {
    let source = format!(
        "Earlier: \"Draft ready.\" {}verified. I am testing locally now. {}Next weekend we might edit the docs.",
        "Cache metadata ".repeat(31),
        "The old build passed. ".repeat(6)
    );
    let mut scores = [
        -0.7, 0.0, 0.0, 2.0, -0.7, -0.7, -0.7, -0.7, -0.7, -0.7, -0.7,
    ]
    .into_iter();
    let plan =
        RankedExcerpt::by_sentence(&source, POLICY, 400, |_| scores.next().unwrap()).unwrap();
    assert_eq!(scores.next(), None);
    assert_eq!(
        plan.ends,
        [23, 263, 498, 524, 546, 568, 590, 612, 634, 656, 693]
    );
    assert_eq!(plan.priority, [3, 2, 1, 10, 0, 9, 8, 7, 6, 5, 4]);
    assert_eq!(
        plan.sha256(&source).unwrap(),
        "877f8ef288534a981b31e19674a45e515d39ffc3d2b524e04d291e48b127c3f4"
    );
    let result = format!(
        "Earlier: \"Draft ready.\" ... {}verified. I am testing locally now. ... {}Next weekend we might edit the docs.",
        "Cache metadata ".repeat(15),
        "The old build passed. ".repeat(3)
    );
    assert_eq!(plan.render(&source).unwrap(), result);
}

#[test]
fn cut_long_runs_by_scalar_and_store_utf8_offsets() {
    let source = format!("{}end. A colleague is reviewing now.", "戸é ".repeat(136));
    let plan = RankedExcerpt::by_sentence(&source, POLICY, 400, |text| {
        if text.contains("now") { 2.0 } else { 0.0 }
    })
    .unwrap();
    assert_eq!(plan.ends, [479, 820, 850]);
    assert_eq!(plan.priority, [2, 0, 1]);
    assert_eq!(
        plan.sha256(&source).unwrap(),
        "8fa8581ab0a4942326f17656508ff5cc22b35d2ddb66604f8e6872ef1008d3a0"
    );
    assert_eq!(
        plan.render(&source).unwrap(),
        format!("{}... A colleague is reviewing now.", "戸é ".repeat(80))
    );
}

#[test]
fn punctuation_and_only_one_closing_delimiter_end_a_sentence() {
    let parts = [
        "First.",
        "Now?'",
        "Again!\u{22}",
        "More;)",
        "Done.]",
        "build.v2 on 1.2.3.",
        "No",
    ];
    let source = parts.join(" ");
    let mut actual = vec![];
    let plan = RankedExcerpt::by_sentence(&source, POLICY, 48, |t| {
        actual.push(t.to_owned());
        if t.starts_with("First") { 0.0 } else { -0.0 }
    })
    .unwrap();
    assert_eq!(actual, parts);
    assert_eq!(plan.priority, [6, 0, 5, 4, 3, 2, 1]);
}

#[test]
fn do_not_score_short_or_rejected_text() {
    let keep = "Older. Now 戸.";
    let plan =
        RankedExcerpt::by_sentence(keep, POLICY, keep.chars().count(), |_| panic!()).unwrap();
    assert_eq!(plan.ends, [keep.len()]);
    assert_eq!(plan.render(keep).unwrap(), keep);
    for bad in [
        String::new(),
        "No.  Extra.".to_owned(),
        "No. <image> older.".repeat(4),
        "z".repeat(500),
        "ok. ".repeat(128) + "done.",
        format!("{} {}", "ab".repeat(123), "abc".repeat(120)),
    ] {
        assert!(RankedExcerpt::by_sentence(&bad, POLICY, 40, |_| panic!()).is_err());
    }
    let source = "Old. ".repeat(5) + "Last. Still working.";
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(RankedExcerpt::by_sentence(&source, POLICY, 40, |_| bad).is_err());
    }
    assert!(RankedExcerpt::by_sentence(&source, "test", 40, |_| panic!()).is_err());
    assert!(RankedExcerpt::by_sentence(&source, POLICY, 0, |_| panic!()).is_err());
}

#[test]
fn immediate_punctuation_is_distinct_from_closing_delimiters() {
    let source = "Old. \"Old.\" After. See?] Now! End.";
    let mut kept = vec![];
    let plan = RankedExcerpt::by_punctuation(source, POLICY, 32, |t| {
        kept.push(t.to_owned());
        f64::from(u8::from(t.contains("Now")))
    })
    .unwrap();
    assert_eq!(kept, ["Old.", "\"Old.\" After.", "See?] Now!", "End."]);
    assert_eq!(plan.priority, [2, 3, 0, 1]);
    let split = RankedExcerpt::by_sentence(source, POLICY, 32, |_| 0.0).unwrap();
    assert_eq!(split.ends.len(), 6);
    assert_ne!(plan.sha256(source).unwrap(), split.sha256(source).unwrap());
    let bad = format!("{source} <|turn>");
    assert!(RankedExcerpt::by_punctuation(&bad, POLICY, 32, |_| panic!()).is_err());
}
