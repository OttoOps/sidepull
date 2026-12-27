#[cfg(test)]
#[path = "report_replay/tests.rs"]
mod tests;

use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use sidepull::research::choice_replay::{ReportBinding, ReportHead};
use std::collections::HashSet;
use std::io::{self, BufRead, Read, Write};
use std::process::ExitCode;

const MAX_ROWS: usize = 2048;
const HEADER: usize = 1 << 20;
const ROW: usize = 1 << 18;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    format: String,
    head_sha256: String,
    rows: Vec<ReportBinding>,
}

fn hash(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}

fn line(reader: &mut impl BufRead, max: usize) -> Option<Vec<u8>> {
    let mut bytes = Vec::new();
    reader
        .take(max as u64 + 1)
        .read_until(b'\n', &mut bytes)
        .ok()?;
    (bytes.pop()? == b'\n' && !bytes.is_empty() && !bytes.contains(&b'\r')).then_some(bytes)
}

fn run(digest: &str, mut input: impl BufRead, mut out: impl Write) -> Option<()> {
    let header = line(&mut input, HEADER)?;
    if hash(&header) != digest {
        return None;
    }
    let manifest: Manifest = serde_json::from_slice(&header).ok()?;
    if manifest.format != "glimmer-report-batch-v1"
        || !(1..=MAX_ROWS).contains(&manifest.rows.len())
    {
        return None;
    }
    let head = ReportHead::open(&line(&mut input, HEADER)?, &manifest.head_sha256).ok()?;
    let mut seen = HashSet::new();
    let mut scores = Vec::with_capacity(manifest.rows.len());
    for binding in &manifest.rows {
        if !seen.insert(&binding.prompt_sha256) {
            return None;
        }
        let row = line(&mut input, ROW)?;
        scores.push(head.replay(&row, binding).ok()?);
    }
    if !input.fill_buf().ok()?.is_empty() {
        return None;
    }
    let data =
        json!({"format":"glimmer-report-scores-v1", "manifest_sha256":digest, "scores":scores});
    writeln!(out, "{data}").ok()
}

fn main() -> ExitCode {
    let mut args = std::env::args_os().skip(1);
    if let Some(digest) = args.next()
        && args.next().is_none()
        && let Some(value) = digest.to_str()
        && run(value, io::stdin().lock(), io::stdout().lock()).is_some()
    {
        return ExitCode::SUCCESS;
    }
    eprintln!("Cannot verify the offline Report batch");
    ExitCode::FAILURE
}
