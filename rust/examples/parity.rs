use serde::Deserialize;
use serde_json::{Value, json};
use sidepull::{Engine, NativeConfig, Options};
use std::{io, path::PathBuf};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    manifest: PathBuf,
    model: PathBuf,
    model_sha256: String,
    requests: Vec<Value>,
    question: Value,
    states: Vec<Value>,
}
#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mut device = None;
    let mut threads = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--supports-threads" if device.is_none() && threads.is_none() && args.len() == 0 => {
                println!("--threads");
                return Ok(());
            }
            "--allow-cpu" | "--allow-gpu" if device.is_none() => {
                device = Some(arg == "--allow-gpu");
            }
            "--threads" if threads.is_none() => {
                let n = args
                    .next()
                    .ok_or("missing --threads value")?
                    .parse::<i32>()?;
                if n <= 0 {
                    return Err("--threads must be positive".into());
                }
                threads = Some(n as usize);
            }
            _ => return Err(format!("unexpected or conflicting argument {arg}").into()),
        }
    }
    let gpu = device.ok_or("parity requires --allow-cpu or --allow-gpu")?;
    let threads = threads.unwrap_or(NativeConfig::DEFAULT_THREADS);
    let input: Input = serde_json::from_reader(io::stdin().lock())?;
    let unit = if threads == 1 { "thread" } else { "threads" };
    eprintln!(
        "parity benchmark | {} | {threads} CPU inference {unit} | model {}\nOrdinary requests = {}, prepared states = {} (cold, warm and reversed). Press Ctrl+C to stop.",
        if gpu { "GPU" } else { "CPU" },
        input.model.display(),
        input.requests.len(),
        input.states.len()
    );
    let engine = Engine::start(NativeConfig {
        manifest: input.manifest,
        model: input.model,
        model_sha256: Some(input.model_sha256),
        gpu,
        threads,
        ..Default::default()
    })
    .await?;
    let options = Options {
        diagnostics: true,
        probe: false,
    };
    let mut ordinary = vec![];
    for request in input.requests {
        ordinary.push(engine.decide(request, options).await?);
    }
    let mut cold = vec![];
    let mut warm = vec![];
    for state in &input.states {
        let h = engine.prepare("parity", input.question.clone())?;
        cold.push(
            engine
                .decide_prepared(&h, "topic", state.clone(), options)
                .await?,
        );
        engine.invalidate(&h).await?;
    }
    let h = engine.prepare("parity", input.question)?;
    for state in input.states.iter().chain(input.states.iter().rev()) {
        warm.push(
            engine
                .decide_prepared(&h, "topic", state.clone(), options)
                .await?,
        );
    }
    engine.invalidate(&h).await?;
    engine.close().await;
    println!(
        "{}",
        json!({"ordinary": ordinary, "cold": cold, "warm": warm})
    );
    Ok(())
}
