use serde_json::{Value, json};
use sidepull::research::choice_replay::RankedExcerpt;
use std::io::{self, Read, Write};
use std::process::ExitCode;

const SELECTOR: &str = "0db3e7a711cf67f00ffd9d136409d92b8a02b2a424b1b3f0b47d5c58f1821a5f";
const MAX_INPUT_BYTES: u64 = 65536;
const CURRENT: &str = "now|currently|still|underway|ongoing|pending|starting|in progress|in flight|this moment|at present|as we speak";
const PAST: &str = "earlier|previously|yesterday|last night|used to|had been|at the time|prior|finished|completed|already|done|closed|was|were|had|passed";
const FUTURE: &str = "will|would|could|might|next|later|intend|plan|once|afterwards|when that";
const QUOTES: &str =
    "log|quote|example|previous|history|old|prior|before|yesterday|reported|background";

fn word(c: char) -> bool {
    c == '_' || c.is_alphanumeric()
}

fn has(text: &str, phrases: &str) -> bool {
    phrases.split('|').any(|s| {
        text.match_indices(s)
            .any(|(i, _)| !text[..i].ends_with(word) && !text[i + s.len()..].starts_with(word))
    })
}

fn ongoing(text: &str) -> bool {
    let first = text.split(|c| !word(c)).next().unwrap_or("");
    first.len() >= 7 && first.ends_with("ing") && first.bytes().all(|c| c.is_ascii_alphabetic())
}

fn continuous(text: &str) -> bool {
    ["i'm ", "we're ", "i am ", "we are ", "is ", "are ", "been "]
        .iter()
        .any(|&prefix| {
            text.match_indices(prefix).any(|(i, _)| {
                let next = &text[i + prefix.len()..];
                !text[..i].ends_with(word)
                    && (ongoing(next)
                        || next.split_once(' ').is_some_and(|(adverb, verb)| {
                            !adverb.is_empty() && adverb.chars().all(word) && ongoing(verb)
                        }))
            })
        })
}

fn leading(text: &str) -> bool {
    let tail = text.trim_start_matches(|c: char| c.is_ascii_alphabetic());
    ongoing(text)
        || (tail.len() < text.len()
            && tail.starts_with([' ', ':'])
            && ongoing(tail.trim_start_matches([' ', ':'])))
}

fn quoted(text: &str) -> bool {
    text.starts_with(['>', '\'', '"'])
        || QUOTES.split('|').any(|key| {
            text.strip_prefix(key)
                .is_some_and(|s| s.trim_start().starts_with([':', '-']))
        })
}

fn score(sentence: &str) -> f64 {
    let lower = sentence.to_ascii_lowercase();
    let text = lower.as_str();
    let mut value = f64::from(u8::from(has(text, CURRENT)) + u8::from(continuous(text)));
    value += if leading(text) { 0.5 } else { 0.0 };
    value -= 0.7 * f64::from(u8::from(has(text, PAST)) + u8::from(has(text, FUTURE)));
    value - if quoted(text) { 1.5 } else { 0.0 }
}

fn prepare(source: &str) -> Result<Value, &'static str> {
    let invalid = |_| "invalid redacted activity text";
    let plan = RankedExcerpt::by_punctuation(source, SELECTOR, 400, score).map_err(invalid)?;
    let selected = plan.render(source).map_err(invalid)?;
    let projection = plan.sha256(source).map_err(invalid)?;
    Ok(json!({
        "plan": plan,
        "projection_sha256": projection,
        "selected_chars": selected.chars().count(),
    }))
}

fn run(reader: impl Read, mut writer: impl Write) -> Result<(), &'static str> {
    let mut bytes = Vec::new();
    reader
        .take(MAX_INPUT_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| "cannot read private input")?;
    if bytes.len() as u64 > MAX_INPUT_BYTES {
        return Err("input exceeds 64 KiB");
    }
    let source: String = serde_json::from_slice(&bytes).map_err(|_| "expected one JSON string")?;
    let row = prepare(&source)?;
    writeln!(writer, "{row}").map_err(|_| "cannot write recipe")
}

fn main() -> ExitCode {
    if std::env::args_os().len() != 1 {
        eprintln!("read one already-redacted JSON string on stdin");
        return ExitCode::FAILURE;
    }
    match run(io::stdin().lock(), io::stdout().lock()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
#[path = "activity_excerpt/tests.rs"]
mod tests;
