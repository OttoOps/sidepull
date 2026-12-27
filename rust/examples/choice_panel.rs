use serde::Deserialize;
use serde_json::{Value, json};
use sidepull::research::choice_replay::{
    ChoiceOutcome, ChoicePanel, ChoiceRanks, ChoiceReadout, ChoiceRun, ChoiceTrial,
};
use std::io::{self, Read};
use std::process::ExitCode;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Inputs {
    manifest: Vec<String>,
    original: Vec<(String, ChoiceReadout)>,
    alternative: Vec<(String, ChoiceReadout)>,
    #[serde(default)]
    references: Vec<(String, String)>,
    #[serde(default)]
    max_revisions: usize,
}

type Result<T> = std::result::Result<T, &'static str>;

fn cost(outcome: ChoiceOutcome) -> i32 {
    use ChoiceOutcome::*;
    match outcome {
        Hit | CorrectBlank => 0,
        Missed => 1,
        Spurious | Swap => 2,
    }
}

fn compare(mode: &str, trials: [&ChoiceTrial; 2], input: Inputs) -> Result<Value> {
    let original = ChoiceRun {
        trial: trials[0],
        rows: &input.original,
    };
    let alternative = ChoiceRun {
        trial: trials[1],
        rows: &input.alternative,
    };
    if matches!(mode, "changes" | "rank-changes")
        && (!input.references.is_empty() || input.max_revisions != 0)
    {
        return Err("remove all references and revision budgets before selection");
    }
    let selection =
        |indices: Vec<usize>| Ok(json!({"cases":input.manifest.len(),"changed_rows":indices}));
    match mode {
        "changes" | "score" => {
            let panel = ChoicePanel::compare(&input.manifest, original, alternative)
                .map_err(|_| "incompatible trials, manifest or readouts")?;
            if mode == "changes" {
                return selection(panel.changed_rows().collect());
            }
            score(&panel, &input)
        }
        "rank-changes" | "rank-score" => {
            let ranks = ChoiceRanks::compare(&input.manifest, original, alternative)
                .map_err(|_| "incompatible inputs or ambiguous display ranking")?;
            if mode == "rank-changes" {
                return selection(ranks.changed_rows().into_iter().collect());
            }
            Ok(json!({
                "observed": score(&ranks.observed, &input)?,
                "at_original_count": score(&ranks.at_original_count, &input)?,
                "at_alternative_count": score(&ranks.at_alternative_count, &input)?,
            }))
        }
        _ => Err("unknown comparison mode"),
    }
}

fn score(panel: &ChoicePanel, input: &Inputs) -> Result<Value> {
    let invalid = |_| "invalid panel references";
    let refs = &input.references;
    let budget = input.max_revisions;
    let costs = panel.revision_bounds(refs, budget, cost).map_err(invalid)?;
    let hits = panel
        .revision_bounds(refs, budget, |o| i32::from(o == ChoiceOutcome::Hit))
        .map_err(invalid)?;
    let point = (costs.unresolved == 0)
        .then(|| panel.score(refs))
        .transpose()
        .map_err(invalid)?;
    Ok(json!({
        "cases": input.manifest.len(),
        "max_revisions": budget,
        "observed_delta": point,
        "cost_delta": costs,
        "hit_delta": hits,
    }))
}

fn run(args: &[std::ffi::OsString], source: impl Read) -> Result<Value> {
    let usage = "usage: choice-panel changes|score|rank-changes|rank-score ORIGINAL_TRIAL ALTERNATIVE_TRIAL < panel.json";
    let [mode, original, alternative] = args else {
        return Err(usage);
    };
    let mode = mode.to_str().ok_or(usage)?;
    if !matches!(mode, "changes" | "score" | "rank-changes" | "rank-score") {
        return Err(usage);
    }
    let trial = |path: &std::ffi::OsStr| -> Result<ChoiceTrial> {
        let bytes = std::fs::read(path).map_err(|_| "cannot read trial")?;
        serde_json::from_slice(&bytes).map_err(|_| "invalid trial JSON")
    };
    let a = trial(original)?;
    let b = trial(alternative)?;
    process(mode, [&a, &b], source)
}

fn process(mode: &str, trials: [&ChoiceTrial; 2], source: impl Read) -> Result<Value> {
    let input = serde_json::from_reader(source).map_err(|_| "invalid panel JSON")?;
    compare(mode, trials, input)
}

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    match run(&args, io::stdin().lock()) {
        Ok(value) => {
            println!("{value}");
            ExitCode::SUCCESS
        }
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sidepull::research::choice_replay::ChoiceSource;
    use sidepull::{GLIMMER_PROMPT_VERSION, PREPARED_VERSION};

    fn example() -> ([ChoiceTrial; 2], Value) {
        let make = |adapter: &str, offset| ChoiceTrial {
            source: ChoiceSource {
                adapter_sha256: adapter.repeat(64),
                model_sha256: "a".repeat(64),
                runtime_sha256: "b".repeat(64),
                rubric_sha256: "c".repeat(64),
                prompt_version: PREPARED_VERSION.into(),
                renderer_version: GLIMMER_PROMPT_VERSION.into(),
                keys: vec!["active".into(), "unclear".into()],
            },
            offsets: vec![0., offset],
            logit_scale: 1.,
            abstain_key: "unclear".into(),
            minimum_probability: 0.60,
            minimum_margin: 0.15,
        };
        let a = make("d", 0.);
        let b = make("e", -0.7);
        let ids = ["0".repeat(64), "1".repeat(64), "2".repeat(64)];
        let row = |t: &ChoiceTrial, i: usize, x: f64| json!([ids[i], {"source": t.source, "logits": [x, 0.]}]);
        let input = json!({
            "manifest": ids,
            "original": [row(&a, 0, 0.1), row(&a, 1, 2.), row(&a, 2, 3.)],
            "alternative": [row(&b, 2, 2.), row(&b, 1, -3.), row(&b, 0, 0.1)],
        });
        ([a, b], input)
    }

    #[test]
    fn blind_selection_then_uncertainty_then_both_votes() {
        let ([a, b], mut input) = example();
        let read = |mode, data: &Value| process(mode, [&a, &b], data.to_string().as_bytes());
        assert_eq!(
            read("changes", &input).unwrap(),
            json!({"cases": 3, "changed_rows": [0, 1]})
        );
        let first = json!([input["manifest"][0], "active"]);
        let second = json!([input["manifest"][1], "unclear"]);
        input["references"] = json!([first]);
        assert!(read("changes", &input).is_err());
        let partial = read("score", &input).unwrap();
        assert!(partial["observed_delta"].is_null());
        assert_eq!(partial["cost_delta"]["unresolved"], 1);
        assert_eq!(partial["cost_delta"]["lower"], -3);
        assert_eq!(partial["cost_delta"]["upper"], 0);
        input["references"] = json!([second, first]);
        let full = read("score", &input).unwrap();
        assert_eq!(full["observed_delta"]["hits"], 1);
        assert_eq!(full["observed_delta"]["wrong"], -1);
        assert_eq!(full["cost_delta"]["upper"], -3);
        input["max_revisions"] = json!(1);
        let robust = read("score", &input).unwrap();
        assert_eq!(robust["observed_delta"], full["observed_delta"]);
        assert_eq!(robust["cost_delta"]["upper"], 0);
        assert_eq!(robust["hit_delta"]["lower"], 0);
        let output = robust.to_string();
        assert!(!output.contains("active") && !output.contains(&"0".repeat(64)));
    }

    #[test]
    fn blind_rank_selection_covers_votes_needed_at_either_count() {
        let ([a, b], mut input) = example();
        let read = |mode, data: &Value| process(mode, [&a, &b], data.to_string().as_bytes());
        input["alternative"][1][1]["logits"][0] = json!(0.);
        input["alternative"][2][1]["logits"][0] = json!(1.);
        let observed = read("changes", &input).unwrap();
        assert_eq!(observed["changed_rows"], json!([0]));
        let matched = read("rank-changes", &input).unwrap();
        assert_eq!(matched, json!({"cases":3,"changed_rows":[0,1]}));
        input["references"] = json!([[input["manifest"][0], "active"]]);
        assert!(read("rank-changes", &input).is_err());
        let partial = read("rank-score", &input).unwrap();
        assert_eq!(partial["observed"], read("score", &input).unwrap());
        assert_eq!(partial["at_original_count"]["cost_delta"]["unresolved"], 1);
        assert!(partial["at_original_count"]["observed_delta"].is_null());
        assert_eq!(
            partial["at_alternative_count"]["cost_delta"]["unresolved"],
            0
        );
        let extra = json!([input["manifest"][1], "unclear"]);
        input["references"].as_array_mut().unwrap().push(extra);
        let full = read("rank-score", &input).unwrap();
        assert_eq!(full["at_original_count"]["cost_delta"]["upper"], -3);
        assert_eq!(full["at_alternative_count"]["cost_delta"]["upper"], 0);
        assert!(!full.to_string().contains(&"1".repeat(64)));
        input["alternative"][2][1]["logits"][0] = json!(0.);
        assert!(read("score", &input).is_ok());
        assert!(read("rank-score", &input).is_err());
    }

    #[test]
    fn malformed_panels_never_echo_their_contents() {
        let ([a, b], mut input) = example();
        let read = |value: &Value| process("score", [&a, &b], value.to_string().as_bytes());
        input["private"] = json!("must never print");
        assert_eq!(read(&input).unwrap_err(), "invalid panel JSON");
        input.as_object_mut().unwrap().remove("private");
        input["references"] = json!([[input["manifest"][1], "must never print"]]);
        assert_eq!(read(&input).unwrap_err(), "invalid panel references");
        input["original"][1][1]["source"]["renderer_version"] = json!("other");
        assert_eq!(
            read(&input).unwrap_err(),
            "incompatible trials, manifest or readouts"
        );
    }

    #[test]
    fn run_keeps_trials_independent_of_untrusted_input() {
        let ([a, b], panel) = example();
        let root = tempfile::tempdir().unwrap();
        let first = root.path().join("first.json");
        let second = root.path().join("second.json");
        std::fs::write(&first, serde_json::to_vec(&a).unwrap()).unwrap();
        std::fs::write(&second, serde_json::to_vec(&b).unwrap()).unwrap();
        let mut args = [
            "changes".into(),
            first.into_os_string(),
            second.clone().into_os_string(),
        ];
        let input = panel.to_string();
        assert_eq!(
            run(&args, input.as_bytes()).unwrap()["changed_rows"],
            json!([0, 1])
        );
        args[0] = "score".into();
        assert_eq!(
            run(&args, input.as_bytes()).unwrap()["cost_delta"]["unresolved"],
            2
        );
        args.swap(1, 2);
        assert_eq!(
            run(&args, input.as_bytes()).unwrap_err(),
            "incompatible trials, manifest or readouts"
        );
        std::fs::write(second, "private").unwrap();
        assert_eq!(
            run(&args, input.as_bytes()).unwrap_err(),
            "invalid trial JSON"
        );
        assert!(run(&args[1..], input.as_bytes()).is_err());
    }
}
