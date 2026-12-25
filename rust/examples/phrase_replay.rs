#[cfg(test)]
#[path = "phrase_replay/tests.rs"]
mod tests;

use serde::Deserialize;
use serde_json::{Value, json};
use sidepull::research::choice_replay::{PhraseBinding, PhraseLayout};
use std::io::{self, Read, Write};
use std::process::ExitCode;

const SHAPE: [f64; 4] = [
    0.661007042972439,
    1.6091635422594113,
    0.9029920091015549,
    0.8999959324865859,
];
const LIMIT: u64 = 65536;

#[derive(Deserialize)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
enum Trial {
    Inspect {
        layout: PhraseLayout,
    },
    Replay {
        layout: PhraseLayout,
        expected: PhraseBinding,
        diagnostic: Value,
    },
}

fn process(trial: Trial) -> Option<Value> {
    match trial {
        Trial::Inspect { layout } => {
            let prepared = layout.compile().ok()?;
            Some(json!({
                "content_sha256": prepared.content_sha256(),
                "option_count": layout.phrases.len() + 1
            }))
        }
        Trial::Replay {
            layout,
            expected,
            diagnostic,
        } => {
            let verified = layout.compile().ok()?.verify(&expected, &diagnostic).ok()?;
            Some(json!({
                "content_sha256": expected.content_sha256,
                "prompt_sha256": expected.prompt_sha256,
                "stripped": verified.evaluate([1., 0., 0., 0.]).ok()?,
                "stripped_shape": verified.evaluate(SHAPE).ok()?,
            }))
        }
    }
}

fn run(reader: impl Read, mut writer: impl Write) -> Option<()> {
    let mut bytes = Vec::new();
    reader.take(LIMIT + 1).read_to_end(&mut bytes).ok()?;
    if bytes.len() > LIMIT as usize {
        return None;
    }
    let output = process(serde_json::from_slice(&bytes).ok()?)?;
    writeln!(writer, "{output}").ok()
}

fn main() -> ExitCode {
    if run(io::stdin().lock(), io::stdout().lock()).is_some() {
        ExitCode::SUCCESS
    } else {
        eprintln!("Cannot replay the frozen phrase decision");
        ExitCode::FAILURE
    }
}
