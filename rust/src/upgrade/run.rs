//! Records one release's Glimmer answers through its own HTTP host.
//!
//! Every host flag and response field used here exists in 0.6.1.

use super::{
    Case, Host, Model, PreparedCase, PreparedStatus, RECORD_SCHEMA, Record, Row, Sample, Settings,
    Worker, cases, cases_sha256, noise,
};
use crate::{
    CAPABILITY, GLIMMER, NativeConfig, PREPARED_VERSION,
    mapping::best,
    research::{benchmark_preflight, utc_timestamp_compact},
    validate::{
        HttpClient, TempDirGuard, ValidateError, check_parity_binary, digest, parity_args,
        parity_payload,
    },
};
use clap::Args;
use serde_json::{Map, Value, json};
use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    process::Stdio,
    time::{Duration, Instant},
};
use tokio::{
    io::AsyncWriteExt,
    process::{Child, Command},
};

type Result<T> = std::result::Result<T, ValidateError>;

const LEAD: &str = "__lead";
const FALLBACK_QUESTIONS: usize = 32;
const STOP_TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Args, Clone, Debug)]
pub struct UpgradeArgs {
    /// The release's server binary, `unridden-server` or `sidepull-server`.
    #[arg(long)]
    pub host_binary: PathBuf,
    /// The build.json of the same release's worker bundle.
    #[arg(long)]
    pub manifest: PathBuf,
    /// Muse Glimmer GGUF file path.
    #[arg(long)]
    pub model: PathBuf,
    /// Expected SHA-256 of the model file.
    #[arg(long)]
    pub model_sha256: Option<String>,
    /// Record to write; must not already exist.
    #[arg(long)]
    pub out: PathBuf,
    /// Times to send each request. Two is the least that shows repeat noise.
    #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u8).range(2..=20))]
    pub repeats: u8,
    /// CPU inference threads per worker. Legacy parity examples require an explicit 8.
    #[arg(long, default_value_t = NativeConfig::DEFAULT_THREADS)]
    pub threads: usize,
    #[arg(long, default_value_t = 2048)]
    pub context: usize,
    #[arg(long, default_value_t = 256)]
    pub batch: usize,
    #[arg(long, default_value_t = 256)]
    pub ubatch: usize,
    /// The `parity` example built from the same release, to cover prepared questions.
    #[arg(long)]
    pub prepared_binary: Option<PathBuf>,
    /// Public description of the CPU or GPU, stored in the record.
    #[arg(long)]
    pub hardware: Option<String>,
    /// Authorize a long CPU benchmark, including repeated model loads.
    #[arg(long, conflicts_with = "allow_gpu")]
    pub allow_cpu: bool,
    /// Authorize GPU offload for this benchmark.
    #[arg(long)]
    pub allow_gpu: bool,
    #[arg(long, default_value_t = 1800)]
    pub startup_timeout: u64,
    #[arg(long, default_value_t = 1800)]
    pub request_timeout: u64,
}

fn today() -> String {
    let now = utc_timestamp_compact();
    format!("{}-{}-{}", &now[..4], &now[4..6], &now[6..8])
}

/// A legacy template reads the date, so one record must cover one date.
fn same_date(date: &str) -> Result<()> {
    if today() == date {
        Ok(())
    } else {
        Err(ValidateError::failed(
            "the run crossed midnight UTC; run it again",
        ))
    }
}

/// Legacy templates read the local date, so UTC makes it the recorded date.
/// An old host passes its environment on without setting the extension flag.
fn command(binary: &Path, gpu: bool) -> Command {
    let mut cmd = Command::new(binary);
    if !gpu {
        cmd.env("CUDA_VISIBLE_DEVICES", "");
    }
    cmd.env("TZ", "UTC")
        .env_remove("SIDEPULL_WORKER_EXTENSIONS")
        .stdin(Stdio::null())
        .kill_on_drop(true);
    cmd
}

async fn host_version(binary: &Path) -> Result<(Option<String>, Option<String>)> {
    let out = command(binary, false)
        .arg("--version")
        .output()
        .await
        .map_err(|err| ValidateError::config(format!("cannot run the host binary: {err}")))?;
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    let mut words = text.split_whitespace().map(str::to_owned);
    Ok(if out.status.success() {
        (words.next(), words.next())
    } else {
        (None, None)
    })
}

struct Server {
    child: Child,
    client: HttpClient,
    _dir: TempDirGuard,
}

impl Server {
    async fn start(args: &UpgradeArgs, batched: bool) -> Result<Self> {
        let dir = TempDirGuard::new("sidepull-up")?;
        let socket = dir.path().join("s");
        let mut cmd = command(&args.host_binary, args.allow_gpu);
        cmd.arg("--manifest").arg(&args.manifest);
        cmd.arg("--model-path").arg(&args.model);
        cmd.arg("--uds").arg(&socket);
        for (flag, value) in [
            ("--context", args.context as u64),
            ("--batch", args.batch as u64),
            ("--ubatch", args.ubatch as u64),
            ("--threads", args.threads as u64),
            ("--startup-timeout", args.startup_timeout),
            ("--request-timeout", args.request_timeout),
        ] {
            cmd.arg(flag).arg(value.to_string());
        }
        if let Some(pin) = &args.model_sha256 {
            cmd.arg("--model-sha256").arg(pin);
        }
        if batched {
            cmd.arg("--batched");
            cmd.arg("--batched-context").arg(args.context.to_string());
        }
        if args.allow_gpu {
            cmd.arg("--gpu");
        }
        let child = cmd
            .stdout(Stdio::null())
            .spawn()
            .map_err(|err| ValidateError::config(format!("cannot start the host: {err}")))?;
        let client = HttpClient::from_origin(
            "http://localhost",
            Some(&socket),
            Duration::from_secs(args.request_timeout),
        )?;
        let mut server = Self {
            child,
            client,
            _dir: dir,
        };
        match server.ready(&socket, args.startup_timeout).await {
            Ok(()) => Ok(server),
            Err(err) => server.finish(Err(err)).await,
        }
    }

    async fn ready(&mut self, socket: &Path, timeout: u64) -> Result<()> {
        let deadline = Instant::now() + Duration::from_secs(timeout);
        loop {
            if let Ok(Some(status)) = self.child.try_wait() {
                return Err(ValidateError::failed(format!(
                    "the host stopped before it was ready ({status})"
                )));
            }
            if socket.exists()
                && self
                    .client
                    .get("/health")
                    .await
                    .is_ok_and(|r| r.is_success())
            {
                return Ok(());
            }
            if Instant::now() > deadline {
                return Err(ValidateError::failed("the host wasn't ready in time"));
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    async fn profile(&self) -> Result<Value> {
        let models = self.client.get("/v1/models").await?.json()?;
        Ok(models["models"][0].clone())
    }

    async fn decide(&self, state: &str, questions: &Map<String, Value>) -> Result<Value> {
        let body = json!({"model": GLIMMER, "state": state, "questions": questions});
        let reply = self
            .client
            .post_json("/v1/decisions?diagnostics=true", &body)
            .await?;
        if !reply.is_success() {
            return Err(ValidateError::failed(format!(
                "a decision failed with status {}: {}",
                reply.status,
                reply.text()
            )));
        }
        let body = reply.json()?;
        if body["usage"]["output_tokens"] != 0 {
            return Err(ValidateError::failed("the host generated tokens"));
        }
        Ok(body)
    }

    /// Stops the host after a failed run too. A killed host can't stop its worker.
    async fn finish<T>(self, result: Result<T>) -> Result<T> {
        let stopped = self.stop().await;
        let value = result?;
        stopped.map(|()| value)
    }

    /// Lets the host stop its worker, so the next one never shares memory with it.
    async fn stop(self) -> Result<()> {
        let Self {
            mut child,
            client,
            _dir,
        } = self;
        drop(client);
        if let Some(pid) = child.id() {
            let _ = std::process::Command::new("kill")
                .args(["-TERM", &pid.to_string()])
                .status();
        }
        if tokio::time::timeout(STOP_TIMEOUT, child.wait())
            .await
            .is_err()
        {
            let _ = child.kill().await;
            return Err(ValidateError::failed("the host didn't stop in time"));
        }
        Ok(())
    }
}

/// Digests every answer must report.
struct Provenance {
    model: String,
    runtime: String,
}

fn text(value: &Value) -> Option<String> {
    value.as_str().map(str::to_owned)
}

fn options(question: &Value) -> Vec<String> {
    let criteria = &question["criteria"];
    match question["type"].as_str() {
        Some("choice") => criteria
            .as_object()
            .map(|m| m.keys().cloned().collect())
            .unwrap_or_default(),
        Some("score") => (0..criteria.as_array().map_or(0, Vec::len))
            .map(|i| i.to_string())
            .collect(),
        _ => vec!["true".into(), "false".into()],
    }
}

struct Target<'a> {
    case: &'a str,
    group: &'a str,
    question: &'a str,
    options: Vec<String>,
}

impl Provenance {
    fn add(
        &self,
        rows: &mut Vec<Row>,
        target: Target<'_>,
        body: &Value,
        id: &str,
        reuse: bool,
    ) -> Result<()> {
        let bad = |what: &str| {
            ValidateError::failed(format!("{}/{}: {what}", target.case, target.question))
        };
        let d = &body["diagnostics"][id];
        if d["model_sha256"] != self.model || d["runtime_sha256"] != self.runtime {
            return Err(bad("the answer came from another model or runtime"));
        }
        if d["generated_tokens"] != 0 || d["callbacks_enabled"] != false {
            return Err(bad("the worker generated tokens or enabled callbacks"));
        }
        let logits = d["raw_label_logits"]
            .as_array()
            .and_then(|a| a.iter().map(Value::as_f64).collect::<Option<Vec<_>>>())
            .filter(|l| l.len() == target.options.len())
            .ok_or_else(|| bad("invalid raw label logits"))?;
        let selected = target.options[best(&logits)].clone();
        let answer = &body["answers"][id];
        if answer["type"] == "choice" && answer["choice"] != selected {
            return Err(bad("the choice doesn't match its logits"));
        }
        let (Some(prompt_sha256), Some(prompt_tokens), Some(reused_tokens)) = (
            text(&d["prompt_sha256"]),
            d["prompt_tokens"].as_u64(),
            d["reused_tokens"].as_u64(),
        ) else {
            return Err(bad("missing prompt diagnostics"));
        };
        if (reused_tokens > 0) != reuse {
            return Err(bad(if reuse {
                "the answer reused no prefix"
            } else {
                "the answer reused a prefix"
            }));
        }
        let prompt_version = text(&d["prompt_version"]);
        let sample = Sample {
            raw_label_logits: logits,
            selected,
            reused_tokens,
        };
        let known = rows
            .iter_mut()
            .find(|r| r.case == target.case && r.question == target.question);
        if let Some(row) = known {
            if row.prompt_sha256 != prompt_sha256
                || row.prompt_tokens != prompt_tokens
                || row.prompt_version != prompt_version
            {
                return Err(bad("the prompt changed between repeats"));
            }
            row.samples.push(sample);
            row.repeat_noise = noise(&row.samples);
        } else {
            rows.push(Row {
                case: target.case.to_owned(),
                group: target.group.to_owned(),
                question: target.question.to_owned(),
                options: target.options,
                prompt_version,
                prompt_sha256,
                prompt_tokens,
                repeat_noise: 0.,
                samples: vec![sample],
            });
        }
        Ok(())
    }
}

fn target<'a>(case: &'a Case, question: &'a str) -> Target<'a> {
    Target {
        case: &case.id,
        group: &case.group,
        question,
        options: options(&case.questions[question]),
    }
}

fn prepared_as_cases(prepared: &PreparedCase) -> Vec<Case> {
    prepared
        .states
        .iter()
        .enumerate()
        .map(|(i, state)| Case {
            id: format!("{}-{}", prepared.id, i + 1),
            group: "prepared".into(),
            reuse: false,
            state: state.clone(),
            questions: Map::from_iter([("topic".to_owned(), prepared.question.clone())]),
        })
        .collect()
}

fn check_profile(profile: &Value, args: &UpgradeArgs) -> Result<()> {
    if profile["id"] != GLIMMER {
        return Err(ValidateError::config(
            "this comparison needs a Muse Glimmer model",
        ));
    }
    let runtime = &profile["runtime"];
    for (name, value) in [
        ("context", args.context),
        ("batch", args.batch),
        ("ubatch", args.ubatch),
        ("threads", args.threads),
    ] {
        if runtime.get(name).is_some_and(|v| v != value) {
            return Err(ValidateError::failed(format!(
                "the host reports a different {name}"
            )));
        }
    }
    Ok(())
}

async fn cold_and_warm(
    server: &Server,
    cases: &[Case],
    source: &Provenance,
    repeats: u8,
    date: &str,
) -> Result<(Vec<Row>, Vec<Row>)> {
    let (mut cold, mut warm) = (vec![], vec![]);
    for _ in 0..repeats {
        for case in cases {
            for (id, question) in &case.questions {
                same_date(date)?;
                let alone = Map::from_iter([(id.clone(), question.clone())]);
                let body = server.decide(&case.state, &alone).await?;
                source.add(&mut cold, target(case, id), &body, id, false)?;
            }
            if !case.reuse {
                continue;
            }
            same_date(date)?;
            let lead = case.questions.values().next().cloned();
            let mut together = Map::from_iter(lead.map(|q| (LEAD.to_owned(), q)));
            together.extend(case.questions.clone());
            let body = server.decide(&case.state, &together).await?;
            for id in case.questions.keys() {
                source.add(&mut warm, target(case, id), &body, id, true)?;
            }
        }
    }
    Ok((cold, warm))
}

async fn fallback(
    server: &Server,
    cases: &[Case],
    source: &Provenance,
    repeats: u8,
    date: &str,
) -> Result<Vec<Row>> {
    let mut rows = vec![];
    for _ in 0..repeats {
        for case in cases.iter().filter(|c| c.reuse) {
            same_date(date)?;
            let copies: Vec<_> = case
                .questions
                .iter()
                .cycle()
                .take(FALLBACK_QUESTIONS)
                .enumerate()
                .map(|(i, (id, q))| (format!("{id}-{i}"), id, q))
                .collect();
            let request = copies
                .iter()
                .map(|(copy, _, q)| (copy.clone(), (*q).clone()))
                .collect();
            let body = server.decide(&case.state, &request).await?;
            if body["evaluation"] != json!({"mode": "sequential", "fallback": "context"}) {
                return Err(ValidateError::config(
                    "the fallback request fit in the batched context; use a smaller --context",
                ));
            }
            for (copy, id, _) in &copies[1..] {
                source.add(&mut rows, target(case, id), &body, copy, true)?;
            }
        }
    }
    Ok(rows)
}

async fn prepared(
    args: &UpgradeArgs,
    binary: &Path,
    source: &Provenance,
    set: &PreparedCase,
) -> Result<(Vec<Row>, Vec<Row>)> {
    let cases = prepared_as_cases(set);
    let order: Vec<&Case> = (0..args.repeats).flat_map(|_| &cases).collect();
    let states: Vec<Value> = order.iter().map(|c| json!(c.state)).collect();
    let resolve = |path: &Path| {
        fs::canonicalize(path)
            .map_err(|err| ValidateError::config(format!("cannot resolve a worker path: {err}")))
    };
    let payload = parity_payload(
        &resolve(&args.manifest)?,
        &resolve(&args.model)?,
        &source.model,
        &set.question,
        &states,
        &[],
    );
    let mut cmd = command(binary, args.allow_gpu);
    parity_args(&mut cmd, args.allow_gpu, args.threads);
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|err| ValidateError::config(format!("cannot run the prepared binary: {err}")))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(payload.to_string().as_bytes())
            .await
            .map_err(|err| ValidateError::failed(format!("the prepared binary stopped: {err}")))?;
    }
    let limit = Duration::from_secs(args.startup_timeout + args.request_timeout);
    let out = tokio::time::timeout(limit, child.wait_with_output())
        .await
        .map_err(|_| ValidateError::failed("the prepared binary timed out"))?
        .map_err(|err| ValidateError::failed(format!("the prepared binary failed: {err}")))?;
    if !out.status.success() {
        return Err(ValidateError::failed(format!(
            "the prepared binary failed ({})",
            out.status
        )));
    }
    let results: Value = serde_json::from_slice(&out.stdout)
        .map_err(|err| ValidateError::failed(format!("invalid prepared output: {err}")))?;
    let mirrored: Vec<&Case> = order.iter().chain(order.iter().rev()).copied().collect();
    let mut rows = [vec![], vec![]];
    for ((name, expected), rows) in [("cold", &order), ("warm", &mirrored)]
        .into_iter()
        .zip(&mut rows)
    {
        let bodies = results[name]
            .as_array()
            .filter(|b| b.len() == expected.len())
            .ok_or_else(|| ValidateError::failed(format!("incomplete prepared {name} output")))?;
        for (i, (case, body)) in expected.iter().zip(bodies).enumerate() {
            let d = &body["diagnostics"]["topic"];
            let warm = name == "warm" && i > 0;
            if d["prompt_version"] != PREPARED_VERSION {
                return Err(ValidateError::failed("unexpected prepared diagnostics"));
            }
            if name == "warm" && !warm {
                continue;
            }
            source.add(rows, target(case, "topic"), body, "topic", warm)?;
        }
    }
    let [cold, warm] = rows;
    Ok((cold, warm))
}

fn check_args(args: &UpgradeArgs) -> Result<()> {
    if fs::symlink_metadata(&args.out).is_ok() {
        return Err(ValidateError::config("output exists; choose a new file"));
    }
    let d = NativeConfig::default();
    if args.prepared_binary.is_some()
        && (args.context, args.batch, args.ubatch) != (d.context_size, d.batch_size, d.ubatch_size)
    {
        return Err(ValidateError::config(
            "--prepared-binary needs the default context, batch and ubatch",
        ));
    }
    Ok(())
}

pub async fn record(args: &UpgradeArgs) -> Result<Record> {
    let prepared_phase = if args.prepared_binary.is_some() {
        ", then prepared cold/warm in a third worker if supported"
    } else {
        ""
    };
    benchmark_preflight(
        "validate upgrade",
        &args.model,
        args.threads,
        args.allow_cpu,
        args.allow_gpu,
        format_args!(
            "{} repeats of cold/warm and fallback (two sequential model loads){prepared_phase}",
            args.repeats
        ),
    )
    .map_err(|err| ValidateError::config(err.to_string()))?;
    check_args(args)?;
    let manifest: Value = fs::read(&args.manifest)
        .map_err(|err| ValidateError::config(format!("cannot read the manifest: {err}")))
        .and_then(|bytes| {
            serde_json::from_slice(&bytes)
                .map_err(|err| ValidateError::config(format!("invalid manifest: {err}")))
        })?;
    let (Some(worker_sha256), Some(runtime_sha256)) = (
        text(&manifest["executable_sha256"]),
        text(&manifest["runtime_bundle_sha256"]),
    ) else {
        return Err(ValidateError::config("the manifest has no worker digests"));
    };
    let worker = manifest["executable"].as_str().unwrap_or("unspecified");
    eprintln!(
        "Host {:?} | worker {worker:?} from {:?}",
        args.host_binary, args.manifest
    );
    if crate::worker_names::LEGACY_KINDS
        .iter()
        .any(|&(_, path)| path == worker)
    {
        eprintln!("This release runs the worker under its historical name.");
    }
    let offers_prepared = manifest["prepared_capability"] == CAPABILITY;
    if let Some(binary) = &args.prepared_binary {
        if offers_prepared {
            eprintln!("Prepared questions use {binary:?}.");
            check_parity_binary(binary, "--prepared-binary", args.threads).await?;
        } else {
            eprintln!("warning: this worker has no prepared questions; ignoring --prepared-binary");
        }
    }
    let (name, version) = host_version(&args.host_binary).await?;
    let host = Host {
        name,
        version,
        sha256: digest(&args.host_binary)?,
    };
    let source = Provenance {
        model: digest(&args.model)?,
        runtime: runtime_sha256.clone(),
    };
    let utc_date = today();
    let set = cases();
    let mut ordinary = set.cases.clone();
    ordinary.extend(prepared_as_cases(&set.prepared));

    let server = Server::start(args, false).await?;
    let result = async {
        let profile = server.profile().await?;
        check_profile(&profile, args)?;
        let rows = cold_and_warm(&server, &ordinary, &source, args.repeats, &utc_date).await?;
        Ok((profile, rows))
    }
    .await;
    let (profile, (cold, warm)) = server.finish(result).await?;

    let server = Server::start(args, true).await?;
    let result = async {
        check_profile(&server.profile().await?, args)?;
        fallback(&server, &ordinary, &source, args.repeats, &utc_date).await
    }
    .await;
    let fallback = server.finish(result).await?;

    let prompt_version = cold[0].prompt_version.clone();
    let mut rows = cold.iter().chain(&warm).chain(&fallback);
    if rows.any(|r| r.prompt_version != prompt_version) {
        return Err(ValidateError::failed(
            "the prompt identity changed during the run",
        ));
    }

    let mut result = super::Prepared {
        status: PreparedStatus::NotMeasured,
        binary_sha256: None,
        cold: vec![],
        warm: vec![],
    };
    if !offers_prepared {
        result.status = PreparedStatus::Unsupported;
    } else if let Some(binary) = &args.prepared_binary {
        (result.cold, result.warm) = prepared(args, binary, &source, &set.prepared).await?;
        result.binary_sha256 = Some(digest(binary)?);
        result.status = PreparedStatus::Measured;
    }
    same_date(&utc_date)?;

    Ok(Record {
        schema: RECORD_SCHEMA.into(),
        utc_date,
        host,
        worker: Worker {
            sha256: worker_sha256,
            runtime_sha256,
            llama_revision: text(&profile["runtime"]["llama_revision"]),
            platform: text(&manifest["platform"]),
            backend: text(&manifest["backend"]),
        },
        model: Model {
            id: GLIMMER.into(),
            sha256: source.model,
        },
        prompt_version,
        settings: Settings {
            device: if args.allow_gpu { "gpu" } else { "cpu" }.into(),
            hardware: args.hardware.clone(),
            threads: args.threads,
            context: args.context,
            batch: args.batch,
            ubatch: args.ubatch,
            fallback_batched_context: args.context,
            repeats: args.repeats.into(),
        },
        cases_sha256: cases_sha256(),
        cold,
        warm,
        fallback,
        prepared: result,
    })
}

pub async fn run_upgrade(args: &UpgradeArgs) -> Result<Record> {
    let record = record(args).await?;
    let text = serde_json::to_string_pretty(&record)
        .map_err(|err| ValidateError::failed(format!("cannot serialize the record: {err}")))?;
    let write = || {
        if let Some(parent) = args.out.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&args.out)?;
        writeln!(file, "{text}")
    };
    write().map_err(|err| ValidateError::config(format!("cannot write the record: {err}")))?;
    println!(
        "recorded {} {} on {}: cold={} warm={} fallback={} prepared={}",
        record.host.name.as_deref().unwrap_or("host"),
        record.host.version.as_deref().unwrap_or("unknown"),
        record.utc_date,
        record.cold.len(),
        record.warm.len(),
        record.fallback.len(),
        record.prepared.cold.len(),
    );
    Ok(record)
}
