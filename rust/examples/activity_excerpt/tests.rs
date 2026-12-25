use super::*;
use sha2::{Digest, Sha256};

#[test]
fn recipe_and_text_match_the_offline_panel() {
    let cues = [
        "Now testing the parser.",
        "Earlier: the update passed.",
        "History: \"I am currently editing.\"",
        "A branch is still waiting in the merge queue.",
        "Yesterday - would the first example be enough?",
        "I’m writing it now.",
        "We are still reviewing it;",
        "I'm checking those changes.",
        "I was reviewing before, but I'll start later.",
        "NEXT: testing the header with R.",
        "The demo is an ongoing example.",
        "A check is in flight.",
        "Running pending checks.",
        "Already done.",
        "I intend to fix the issue.",
        "The label is pretesting_ and _now.",
        "Workflow::::working.",
        "I am testing/foo.",
        "We're now building the integration.",
        "The job had been failing this moment.",
        "Quoted: local was green.",
        "Log - PASSED; NEXT packaged.",
        "Mañana: 戸. Δ now.",
        "Reviewing according to plan.",
    ];
    let mut panel = Sha256::new();
    for i in 0..512 {
        let n = 6 + i % 19;
        let mut pool: Vec<_> = (0..n)
            .map(|j| cues[(i * 17 + j * (1 + i % 13) + j * j) % cues.len()])
            .collect();
        let filler = "Build café ".repeat(14 + (i * 37) % 60) + "ready.";
        pool.insert(i % (n + 1), &filler);
        let text = pool.join(" ");
        let row = prepare(&text).unwrap();
        let plan: RankedExcerpt = serde_json::from_value(row["plan"].clone()).unwrap();
        let result = plan.render(&text).unwrap();
        assert_eq!(row["selected_chars"], result.chars().count());
        let sha = format!("{:x}", Sha256::digest(result.as_bytes()));
        panel.update(json!([row["projection_sha256"], sha, row["selected_chars"]]).to_string());
    }
    assert_eq!(
        format!("{:x}", panel.finalize()),
        "39bb4e76011fce3203a5e1d790ec2e626f320d2951edb1eb10e81217526c9cc2"
    );
}

#[test]
fn time_phrases_respect_boundaries_and_polarity() {
    for word in CURRENT.split('|') {
        assert!(score(word) >= 1.0);
        assert_eq!(score(&format!("_{word}_")), 0.0);
    }
    for pattern in [PAST, FUTURE] {
        for word in pattern.split('|') {
            assert_eq!(score(word), -0.7);
            assert_eq!(score(&format!("_{word}_")), 0.0);
        }
    }
    for key in QUOTES.split('|') {
        assert!(score(&format!("{key} - checking")) <= -1.5);
    }
    assert_eq!(score("We are STILL checking the last item."), 2.0);
    assert_eq!(score("IS_already_in_flight; nowish; Xtesting2."), 0.0);
    assert_eq!(score("Earlier work was done. We might start later."), -1.4);
    assert_eq!(score("Earlier quote: I'm currently testing."), 1.3);
    assert_eq!(score("Reviewing the notes."), 0.5);
    assert_eq!(score("Workflow: testing now."), 1.5);
    assert_eq!(score("The team is not quite testing."), 0.0);
    assert_eq!(score("The team is not testing."), 1.0);
}

#[test]
fn input_is_a_single_private_string_and_output_has_no_excerpt() {
    let text = "The private placeholder is under review.";
    let mut buffer = Vec::new();
    run(serde_json::to_vec(text).unwrap().as_slice(), &mut buffer).unwrap();
    let row: Value = serde_json::from_slice(&buffer).unwrap();
    assert_eq!(row["plan"]["ends"], json!([text.len()]));
    assert_eq!(row["plan"]["priority"], json!([0]));
    assert!(!String::from_utf8(buffer).unwrap().contains("placeholder"));
    for value in [
        r#"{"source":"unsafe"}"#,
        r#""extra" "rows""#,
        r#""two  spaces""#,
        r#""text\nwith newline""#,
        r#""<|turn>""#,
        r#""<image>""#,
    ] {
        let mut empty = Vec::new();
        assert!(run(value.as_bytes(), &mut empty).is_err());
        assert!(empty.is_empty());
    }
    let invalid = "x".repeat(65537);
    assert!(run(invalid.as_bytes(), Vec::new()).is_err());
    assert!(prepare(&("f. ".repeat(135) + "Secret <|turn>")).is_err());
    assert!(prepare(&("word ".repeat(90) + "<|turn>")).is_err());
    assert!(prepare(&"a".repeat(401)).is_err());
}

#[test]
fn keep_short_input_unmodified_and_omit_stale_sentences() {
    let raw = "戸".repeat(400);
    let row = prepare(&raw).unwrap();
    assert_eq!(row["selected_chars"], 400);
    let plan: RankedExcerpt = serde_json::from_value(row["plan"].clone()).unwrap();
    assert_eq!(plan.render(&raw).unwrap(), raw);
    let now = "I am still reviewing the patch.";
    let long = format!(
        "{}{} {}",
        "The setup worked yesterday. ".repeat(24),
        now,
        "Earlier we had finished."
    );
    let row = prepare(&long).unwrap();
    let plan: RankedExcerpt = serde_json::from_value(row["plan"].clone()).unwrap();
    let kept = plan.render(&long).unwrap();
    assert!(kept.contains(now) && kept.contains("..."));
    assert!(kept.chars().count() <= 400);
}
