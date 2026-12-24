//! Pure-Rust CPU-only JSONL v1 fixture worker for deterministic tests and
//! `sidepull validate parity --fixture` without any Python runtime dependency.

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::{
    ffi::OsStr,
    fs::{self, OpenOptions},
    io::{self, BufRead, BufReader, Write},
    path::Path,
    thread,
    time::{Duration, Instant},
};

/// Executable stem used when the standalone `sidepull` CLI self-dispatches as
/// the v1 parity fixture worker (for isolated copies without a sibling
/// `sidepull-fixture-worker` binary).
pub const PARITY_FIXTURE_EXE_NAME: &str = "sidepull-parity-fixture-worker";

const CONTROL_TOKENS: [&str; 6] = [
    "<|turn>",
    "<turn|>",
    "<|channel>",
    "<channel|>",
    "<|thought>",
    "<thought|>",
];

/// Returns true when the current process was invoked under the self-dispatch
/// parity fixture worker name with `--model` on the command line.
pub fn is_self_parity_worker_invocation() -> bool {
    let Some(arg0) = std::env::args_os().next() else {
        return false;
    };
    Path::new(&arg0).file_stem() == Some(OsStr::new(PARITY_FIXTURE_EXE_NAME))
        && std::env::args().skip(1).any(|arg| arg == "--model")
}

fn arg_opt<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    let idx = args.iter().position(|a| a == name)?;
    args.get(idx + 1).map(String::as_str)
}

fn required_arg<'a>(args: &'a [String], name: &str) -> Result<&'a str, String> {
    arg_opt(args, name).ok_or_else(|| format!("missing argument {name}"))
}

fn append_json_line(path: &str, value: &Value) -> Result<(), String> {
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|err| format!("cannot open echo file {path}: {err}"))?;
    serde_json::to_writer(&mut file, value)
        .map_err(|err| format!("serialize echo error: {err}"))?;
    file.write_all(b"\n").map_err(|err| err.to_string())?;
    file.flush().map_err(|err| err.to_string())
}

struct V1Config {
    model_id: Option<String>,
    prompt_version: Option<String>,
    labels: Option<Vec<String>>,
    label_token_ids: Option<Vec<u64>>,
    stderr_hello: Option<String>,
    batched_mode_override: Option<bool>,
    batched_context_override: Option<usize>,
    logits_mode: String,
    force_fallback: bool,
    echo_path: Option<String>,
    gate_entered_file: Option<String>,
    gate_release_file: Option<String>,
    fail_mode: Option<String>,
    question_overrides: Map<String, Value>,
    prompt_salt: String,
    logit_shift: f64,
}

impl Default for V1Config {
    fn default() -> Self {
        Self {
            model_id: None,
            prompt_version: None,
            labels: None,
            label_token_ids: None,
            stderr_hello: None,
            batched_mode_override: None,
            batched_context_override: None,
            logits_mode: "hash".to_owned(),
            force_fallback: false,
            echo_path: None,
            gate_entered_file: None,
            gate_release_file: None,
            fail_mode: None,
            question_overrides: Map::new(),
            prompt_salt: String::new(),
            logit_shift: 0.,
        }
    }
}

fn parse_v1_config(raw: &str, has_shard: bool) -> Result<(String, V1Config), String> {
    let trimmed = raw.trim();
    if !trimmed.starts_with('{') {
        return Ok((trimmed.to_owned(), V1Config::default()));
    }
    let obj: Value =
        serde_json::from_str(trimmed).map_err(|err| format!("invalid model config JSON: {err}"))?;
    let mut cfg = V1Config {
        prompt_version: obj
            .get("prompt_version")
            .and_then(Value::as_str)
            .map(str::to_owned),
        model_id: obj
            .get("model_id")
            .and_then(Value::as_str)
            .map(str::to_owned),
        labels: obj.get("labels").and_then(Value::as_array).map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        }),
        label_token_ids: obj
            .get("label_token_ids")
            .and_then(Value::as_array)
            .map(|arr| arr.iter().filter_map(Value::as_u64).collect()),
        stderr_hello: obj
            .get("stderr_hello")
            .and_then(Value::as_str)
            .map(str::to_owned),
        batched_mode_override: obj.get("batched_mode_override").and_then(Value::as_bool),
        batched_context_override: obj
            .get("batched_context_override")
            .and_then(Value::as_u64)
            .map(|n| n as usize),
        logits_mode: obj
            .get("logits_mode")
            .and_then(Value::as_str)
            .unwrap_or("hash")
            .to_owned(),
        force_fallback: obj
            .get("force_fallback")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        echo_path: obj
            .get("echo_path")
            .and_then(Value::as_str)
            .map(str::to_owned),
        gate_entered_file: obj
            .get("gate_entered_file")
            .and_then(Value::as_str)
            .map(str::to_owned),
        gate_release_file: obj
            .get("gate_release_file")
            .and_then(Value::as_str)
            .map(str::to_owned),
        fail_mode: obj
            .get("fail_mode")
            .and_then(Value::as_str)
            .map(str::to_owned),
        question_overrides: obj
            .get("question_overrides")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default(),
        prompt_salt: obj
            .get("prompt_salt")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned(),
        logit_shift: obj
            .get("logit_shift")
            .and_then(Value::as_f64)
            .unwrap_or_default(),
    };
    let model = cfg.model_id.take().unwrap_or_else(|| {
        if has_shard {
            crate::QWEN4.to_owned()
        } else {
            crate::GEMMA.to_owned()
        }
    });
    Ok((model, cfg))
}

/// Settings in the runtime directory override the ones in the model file, so
/// two fixture releases can share one model.
fn with_runtime_settings(raw: String, runtime_dir: Option<&str>) -> Result<String, String> {
    let Some(path) = runtime_dir.map(|dir| Path::new(dir).join("fixture.json")) else {
        return Ok(raw);
    };
    if !path.is_file() {
        return Ok(raw);
    }
    let parse = |text: &str| -> Result<Map<String, Value>, String> {
        serde_json::from_str(text).map_err(|err| format!("invalid fixture settings: {err}"))
    };
    let mut settings = if raw.trim().starts_with('{') {
        parse(&raw)?
    } else {
        Map::from_iter([("model_id".to_owned(), json!(raw.trim()))])
    };
    let text = fs::read_to_string(&path).map_err(|err| err.to_string())?;
    settings.extend(parse(&text)?);
    Ok(Value::Object(settings).to_string())
}

fn required_usize(args: &[String], name: &str) -> Result<usize, String> {
    required_arg(args, name)?
        .parse::<usize>()
        .map_err(|err| format!("invalid integer for {name}: {err}"))
}

fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn sha256_hex(buf: &[u8]) -> String {
    format!("{:x}", Sha256::digest(buf))
}

fn hex_nibble(byte: u8) -> u8 {
    match byte {
        b'0'..=b'9' => byte - b'0',
        b'a'..=b'f' => byte - b'a' + 10,
        b'A'..=b'F' => byte - b'A' + 10,
        _ => unreachable!("sha256 hex digest contains only hex digits"),
    }
}

fn write_json_line(out: &mut impl Write, value: &Value) -> io::Result<()> {
    serde_json::to_writer(&mut *out, value)
        .map_err(|err| io::Error::other(format!("serialize error: {err}")))?;
    out.write_all(b"\n")?;
    out.flush()
}

/// Run the v1 fake worker using `std::env::args()`.
pub fn run_v1_from_env() -> i32 {
    let args: Vec<String> = std::env::args().collect();
    run_v1_from_args(&args)
}

/// Run the v1 fake worker protocol (ordinary, prepared Muse Glimmer, batched,
/// and deterministic fault injection) over stdin/stdout JSONL.
pub fn run_v1_from_args(args: &[String]) -> i32 {
    match run_v1_inner(args) {
        Ok(code) => code,
        Err(err) => {
            let _ = writeln!(io::stderr(), "fixture worker error: {err}");
            1
        }
    }
}

fn run_v1_inner(args: &[String]) -> Result<i32, String> {
    if let Some(rd) = arg_opt(args, "--runtime-dir")
        && !Path::new(rd).is_dir()
    {
        return Err(format!("runtime-dir is not a directory: {rd}"));
    }
    let shard = arg_opt(args, "--shard").map(str::to_owned);
    if let Some(ref s) = shard
        && !Path::new(s).is_file()
    {
        return Err(format!("shard is not a file: {s}"));
    }

    let model_path = required_arg(args, "--model")?;
    let raw_model = fs::read_to_string(model_path)
        .map_err(|err| format!("cannot read model {model_path}: {err}"))?;
    let raw_model = with_runtime_settings(raw_model, arg_opt(args, "--runtime-dir"))?;
    let (model, cfg) = parse_v1_config(&raw_model, shard.is_some())?;
    let batched = has_flag(args, "--batched");
    let model_sha256 = required_arg(args, "--model-sha256")?.to_owned();
    let runtime_sha256 = required_arg(args, "--runtime-sha256")?.to_owned();
    let context_size = required_usize(args, "--context")?;
    let batch_size = required_usize(args, "--batch")?;
    let ubatch_size = required_usize(args, "--ubatch")?;
    let threads = required_usize(args, "--threads")?;
    let max_questions = required_usize(args, "--max-questions")?;
    let batched_context = if batched {
        required_usize(args, "--batched-context")?
    } else {
        0
    };

    let labels: Vec<String> = cfg
        .labels
        .clone()
        .unwrap_or_else(|| (b'A'..=b'Z').map(|b| (b as char).to_string()).collect());
    let ids: Vec<u64> = cfg
        .label_token_ids
        .clone()
        .unwrap_or_else(|| (10u64..10 + labels.len() as u64).collect());

    let hello_batched = cfg.batched_mode_override.unwrap_or(batched);
    let hello_batched_context = cfg.batched_context_override.unwrap_or(batched_context);

    let mut hello = Map::new();
    hello.insert("type".into(), json!("hello"));
    hello.insert("protocol_version".into(), json!(3));
    hello.insert("model_id".into(), json!(model));
    hello.insert("model_name".into(), json!("fixture"));
    hello.insert("labels".into(), json!(labels));
    hello.insert("label_token_ids".into(), json!(ids));
    hello.insert("context_size".into(), json!(context_size));
    hello.insert("batch_size".into(), json!(batch_size));
    hello.insert("ubatch_size".into(), json!(ubatch_size));
    hello.insert("threads".into(), json!(threads));
    hello.insert("max_questions".into(), json!(max_questions));
    hello.insert("batched_mode".into(), json!(hello_batched));
    hello.insert("batched_context".into(), json!(hello_batched_context));
    hello.insert("model_sha256".into(), json!(model_sha256));
    hello.insert("runtime_sha256".into(), json!(runtime_sha256));
    hello.insert("generated_tokens".into(), json!(0));
    hello.insert("callbacks_enabled".into(), json!(false));
    hello.insert("execution_mode".into(), json!("full"));
    if let Some(version) = &cfg.prompt_version {
        if std::env::var("SIDEPULL_WORKER_EXTENSIONS").as_deref() != Ok("1") {
            return Err("missing extension negotiation".into());
        }
        hello.insert("prompt_version".into(), json!(version));
        if !batched {
            hello.insert("first_true".into(), json!(true));
        }
    }
    if has_flag(args, "--prepared-rubric") && model == crate::GLIMMER {
        hello.insert("prepared_capability".into(), json!(crate::CAPABILITY));
    }

    let adapter = arg_opt(args, "--adapter-sha256");
    if let Some(pin) = adapter {
        let path = required_arg(args, "--prepared-adapter")?;
        if sha256_hex(&fs::read(path).map_err(|e| e.to_string())?) != pin {
            return Err("wrong fixture adapter digest".into());
        }
        if cfg.fail_mode.as_deref() != Some("ignore-adapter") {
            hello.insert(
                "prepared_adapter".into(),
                json!({
                    "sha256": pin,
                    "rubric_sha256": required_arg(args, "--adapter-rubric-sha256")?,
                    "label_count": required_usize(args, "--adapter-labels")?
                }),
            );
        }
    }

    let stdin = io::stdin();
    let mut reader = BufReader::new(stdin.lock());
    let stdout = io::stdout();
    let mut out = stdout.lock();

    if let Some(ref msg) = cfg.stderr_hello {
        let _ = writeln!(io::stderr(), "{msg}");
        let _ = io::stderr().flush();
    }
    if let Some(ref echo) = cfg.echo_path {
        append_json_line(
            echo,
            &json!({
                "event": "hello",
                "model_id": model,
                "shard": shard,
                "runtime_dir": arg_opt(args, "--runtime-dir"),
                "threads": threads,
                "batched": batched,
                "batched_context": batched_context,
            }),
        )?;
    }
    write_json_line(&mut out, &Value::Object(hello)).map_err(|err| err.to_string())?;

    let mut resident: Option<(Option<String>, Vec<u8>)> = None;
    let mut line = String::new();
    loop {
        line.clear();
        let read = reader
            .read_line(&mut line)
            .map_err(|err| format!("stdin read failed: {err}"))?;
        if read == 0 {
            break;
        }
        let req: Value =
            serde_json::from_str(&line).map_err(|err| format!("invalid request JSON: {err}"))?;
        if let Some(ref echo) = cfg.echo_path {
            append_json_line(echo, &json!({"event": "request", "request": req}))?;
        }
        let pid = req
            .get("prepared_id")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let req_type = req
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| "request missing type".to_owned())?;
        let req_id = req.get("id").cloned().unwrap_or(Value::Null);

        if req_type == "invalidate" {
            let matches_resident = resident
                .as_ref()
                .is_some_and(|(rpid, _)| rpid.is_some() && *rpid == pid);
            if !matches_resident {
                return Err("invalidate received for non-resident prepared_id".to_owned());
            }
            resident = None;
            write_json_line(
                &mut out,
                &json!({
                    "type": "invalidated",
                    "id": req_id,
                    "prepared_id": pid,
                }),
            )
            .map_err(|err| err.to_string())?;
            continue;
        }

        let qs = req
            .get("questions")
            .and_then(Value::as_array)
            .ok_or_else(|| "evaluate request missing questions".to_owned())?;
        let first = qs
            .first()
            .and_then(|q| q.get("id"))
            .and_then(Value::as_str)
            .ok_or_else(|| "first question missing id".to_owned())?;
        let fault = cfg.fail_mode.as_deref().unwrap_or(first);

        if let Some(ref entered) = cfg.gate_entered_file {
            fs::write(entered, b"entered\n")
                .map_err(|err| format!("cannot write gate file {entered}: {err}"))?;
            if let Some(ref release) = cfg.gate_release_file {
                let deadline = Instant::now() + Duration::from_secs(10);
                while !Path::new(release).exists() && Instant::now() < deadline {
                    thread::sleep(Duration::from_millis(5));
                }
            }
        }

        match fault {
            "hang" => {
                thread::sleep(Duration::from_secs(30));
            }
            "flood" => {
                let mut buf = vec![b'e'; 5000];
                buf.push(b'\n');
                let _ = io::stderr().write_all(&buf);
                let _ = io::stderr().flush();
                thread::sleep(Duration::from_secs(30));
            }
            "crash" => return Ok(1),
            "junk" => {
                out.write_all(b"{\n").map_err(|err| err.to_string())?;
                out.flush().map_err(|err| err.to_string())?;
                continue;
            }
            "overflow" | "oversize" => {
                let mut junk = vec![b'x'; 10_000];
                junk.push(b'\n');
                out.write_all(&junk).map_err(|err| err.to_string())?;
                out.flush().map_err(|err| err.to_string())?;
                continue;
            }
            "internal" => {
                write_json_line(
                    &mut out,
                    &json!({
                        "type": "error",
                        "id": req_id,
                        "code": "invalid_request",
                        "reason": "internal",
                    }),
                )
                .map_err(|err| err.to_string())?;
                continue;
            }
            "stderr-fail" => {
                let _ = writeln!(
                    io::stderr(),
                    "REQUEST_FAILED invalid_request private fixture detail"
                );
                let _ = io::stderr().flush();
                write_json_line(
                    &mut out,
                    &json!({
                        "type": "error",
                        "id": req_id,
                        "code": "invalid_request",
                        "reason": "internal",
                    }),
                )
                .map_err(|err| err.to_string())?;
                continue;
            }
            "control" => {
                write_json_line(
                    &mut out,
                    &json!({
                        "type": "error",
                        "id": req_id,
                        "code": "invalid_request",
                        "reason": "control_tokens",
                    }),
                )
                .map_err(|err| err.to_string())?;
                continue;
            }
            _ => {}
        }

        let has_control = qs.iter().any(|q| {
            q.get("messages")
                .and_then(Value::as_array)
                .and_then(|msgs| msgs.first())
                .and_then(|m| m.get("content"))
                .and_then(Value::as_str)
                .is_some_and(|content| CONTROL_TOKENS.iter().any(|tok| content.contains(tok)))
        });
        if fault == "budget" || has_control {
            write_json_line(
                &mut out,
                &json!({
                    "type": "error",
                    "id": req_id,
                    "code": "invalid_request",
                    "reason": if fault == "budget" { "budget" } else { "control_tokens" },
                }),
            )
            .map_err(|err| err.to_string())?;
            continue;
        }

        let fallback = if batched && (cfg.force_fallback || fault == "fallback") {
            Value::String("context".to_owned())
        } else {
            Value::Null
        };
        let batch = batched && fallback.is_null();

        let mut result = Map::new();
        result.insert("type".into(), json!("result"));
        result.insert("id".into(), req_id);
        result.insert("batched_fallback".into(), fallback);
        result.insert("model_sha256".into(), json!(model_sha256));
        result.insert("runtime_sha256".into(), json!(runtime_sha256));
        result.insert("generated_tokens".into(), json!(0));
        result.insert("callbacks_enabled".into(), json!(false));
        result.insert("execution_mode".into(), json!("full"));

        if pid.is_none() {
            resident = None;
        }

        let deterministic = cfg.logits_mode == "deterministic";
        let mut q_rows: Vec<Value> = Vec::with_capacity(qs.len());
        for (idx, q) in qs.iter().enumerate() {
            let content = q
                .get("messages")
                .and_then(Value::as_array)
                .and_then(|msgs| msgs.first())
                .and_then(|m| m.get("content"))
                .and_then(Value::as_str)
                .ok_or_else(|| "question missing message content".to_owned())?;
            let text = content.as_bytes();
            let shared_prefix_bytes = q
                .get("shared_prefix_bytes")
                .and_then(Value::as_u64)
                .ok_or_else(|| "question missing shared_prefix_bytes".to_owned())?
                as usize;
            if shared_prefix_bytes > text.len() {
                return Err("shared_prefix_bytes exceeds content length".to_owned());
            }
            let prefix = if pid.is_none() && cfg.prompt_version.is_some() {
                let whole = shared_prefix_bytes / batch_size * batch_size;
                &text[..if whole >= 128 { whole } else { 0 }]
            } else {
                &text[..shared_prefix_bytes]
            };
            let prompt_version = q
                .get("prompt_version")
                .and_then(Value::as_str)
                .ok_or_else(|| "question missing prompt_version".to_owned())?;

            if let Some(pid_str) = &pid {
                if qs.len() != 1 || prompt_version != crate::PREPARED_VERSION {
                    return Err("invalid prepared question contract".to_owned());
                }
                if !prefix.ends_with(b"\n\nSTATE:") {
                    return Err("prepared prefix must end with \\n\\nSTATE:".to_owned());
                }
                result.insert("prepared_id".into(), json!(pid_str));
                result.insert("prefix_tokens".into(), json!(prefix.len()));
            } else if prompt_version
                != cfg
                    .prompt_version
                    .as_deref()
                    .unwrap_or(crate::PROMPT_VERSION)
            {
                return Err(format!("unexpected prompt_version {prompt_version:?}"));
            }

            let q_labels = q
                .get("labels")
                .and_then(Value::as_array)
                .ok_or_else(|| "question missing labels".to_owned())?;
            let n = q_labels.len();
            if n > labels.len()
                || q_labels
                    .iter()
                    .zip(&labels[..n])
                    .any(|(got, exp)| got.as_str() != Some(exp.as_str()))
                || q.get("answer_prefix").and_then(Value::as_str) != Some("Answer:\n")
            {
                return Err("question labels or answer_prefix mismatch".to_owned());
            }

            let adapted = req.get("adapter_sha256").is_some();
            if adapted {
                if pid.is_none()
                    || adapter.is_none()
                    || req["adapter_sha256"].as_str() != adapter
                    || required_arg(args, "--adapter-rubric-sha256")? != sha256_hex(prefix)
                    || required_usize(args, "--adapter-labels")? != n
                {
                    return Err("unbound prepared adapter".into());
                }
                if fault != "omit-adapter" {
                    result.insert("adapter_sha256".into(), req["adapter_sha256"].clone());
                }
            }
            let digest = sha256_hex(text);
            let (logits, prompt_tokens, reused, processed, cache_cleared, argmax_tok) =
                if deterministic {
                    let is_score =
                        content.contains("Choose one ordered level, from lowest to highest.");
                    let logits: Vec<f64> = if is_score && n == 3 {
                        vec![0.2_f64.ln(), 0.3_f64.ln(), 0.5_f64.ln()]
                    } else {
                        (0..n).map(|item| item as f64).collect()
                    };
                    let pt = 10 + idx;
                    let tok = ids[1.min(ids.len() - 1)];
                    (logits, pt, 0usize, pt, true, tok)
                } else {
                    let key = (pid.clone(), prefix.to_vec());
                    let reused = if resident.as_ref() == Some(&key) {
                        prefix.len()
                    } else {
                        0
                    };
                    resident = Some(key);
                    let mut logits: Vec<f64> = (0..n)
                        .map(|j| f64::from(hex_nibble(digest.as_bytes()[j]) % 4))
                        .collect();
                    logits[0] += cfg.logit_shift + if adapted { 1.0 } else { 0.0 };
                    (
                        logits,
                        text.len(),
                        reused,
                        text.len() - reused,
                        reused == 0,
                        3,
                    )
                };

            let mut row = json!({
                "id": q.get("id").cloned().unwrap_or(Value::Null),
                "label_logits": logits,
                "label_token_ids": &ids[..n],
                "allowed_label_mass": 0.75,
                "full_vocabulary_argmax": {"token_id": argmax_tok, "logit": 4.0},
                "prompt_sha256": if cfg.prompt_salt.is_empty() {
                    digest
                } else {
                    sha256_hex(format!("{}{content}", cfg.prompt_salt).as_bytes())
                },
                "prompt_tokens": prompt_tokens,
                "processed_tokens": processed,
                "reused_tokens": reused,
                "cache_cleared": cache_cleared,
                "evaluation_mode": if batch { "batched" } else { "sequential" },
                "batch_sequences": if batch { qs.len() } else { 1 },
                "timing_ms": if deterministic { 1.0 } else { 0.5 },
            });
            if let Some(q_id) = q.get("id").and_then(Value::as_str)
                && let Some(ov) = cfg.question_overrides.get(q_id).and_then(Value::as_object)
                && let Some(row_obj) = row.as_object_mut()
            {
                for (k, v) in ov {
                    row_obj.insert(k.clone(), v.clone());
                }
            }
            let hit = row["label_logits"][0].as_f64() >= row["label_logits"][1].as_f64();
            q_rows.push(row);
            if req_type == "first_true" && ((hit && fault != "ignore-stop") || fault == "truncate")
            {
                break;
            }
        }

        match fault {
            "wrong-adapter" => {
                result.insert("adapter_sha256".into(), json!("0".repeat(64)));
            }
            "wrong-rubric" => {
                result.insert("prepared_id".into(), json!("f".repeat(64)));
            }
            "corrupt" => {
                result.insert("generated_tokens".into(), json!(1));
            }
            "wrong" => {
                result.insert("id".into(), json!("wrong"));
            }
            "wrong-qid" => {
                q_rows[0]["id"] = json!("wrong");
            }
            "array-question-row" => {
                let row = q_rows[0].clone();
                q_rows[0] = json!([
                    row["id"],
                    row["label_logits"],
                    row["label_token_ids"],
                    row["allowed_label_mass"],
                    row["full_vocabulary_argmax"],
                    row["prompt_sha256"],
                    row["prompt_tokens"],
                    row["processed_tokens"],
                    row["reused_tokens"],
                    row["cache_cleared"],
                    row["evaluation_mode"],
                    row["batch_sequences"],
                    row["timing_ms"],
                ]);
            }
            "empty-questions" => {
                q_rows.clear();
            }
            "mixed" => {
                q_rows[0]["label_token_ids"][0] = json!(100);
            }
            "leak" => {
                let proc = q_rows[0]["processed_tokens"].as_u64().unwrap_or(1);
                q_rows[0]["reused_tokens"] = json!(1);
                q_rows[0]["cache_cleared"] = json!(false);
                q_rows[0]["processed_tokens"] = json!(proc.saturating_sub(1));
            }
            "bad-tokens-sum" => {
                q_rows[0]["reused_tokens"] = json!(1);
                q_rows[0]["cache_cleared"] = json!(false);
            }
            "bad-cache-cleared" => {
                let proc = q_rows[0]["processed_tokens"].as_u64().unwrap_or(1);
                q_rows[0]["reused_tokens"] = json!(1);
                q_rows[0]["processed_tokens"] = json!(proc.saturating_sub(1));
                q_rows[0]["cache_cleared"] = json!(true);
            }
            "bad-batch-seq" => {
                q_rows[0]["batch_sequences"] = json!(3);
            }
            "silent-fallback" => {
                result.insert("batched_fallback".into(), Value::Null);
                for row in &mut q_rows {
                    row["evaluation_mode"] = json!("sequential");
                    row["batch_sequences"] = json!(1);
                }
            }
            "seq-claims-batched" => {
                for row in &mut q_rows {
                    row["evaluation_mode"] = json!("batched");
                    row["batch_sequences"] = json!(qs.len());
                }
            }
            "seq-claims-fallback" => {
                result.insert("batched_fallback".into(), json!("context"));
            }
            "mixed-eval-modes" if q_rows.len() >= 2 => {
                q_rows[0]["evaluation_mode"] = json!("batched");
                q_rows[0]["batch_sequences"] = json!(qs.len());
                q_rows[1]["evaluation_mode"] = json!("sequential");
                q_rows[1]["batch_sequences"] = json!(1);
            }
            "fallback-not-taken" => {
                result.insert("batched_fallback".into(), json!("context"));
                for row in &mut q_rows {
                    row["evaluation_mode"] = json!("batched");
                    row["batch_sequences"] = json!(qs.len());
                }
            }
            "bad-sibling-count" => {
                let bad_n = if qs.len() > 1 { qs.len() - 1 } else { 2 };
                for row in &mut q_rows {
                    row["batch_sequences"] = json!(bad_n);
                }
            }
            _ => {}
        }

        result.insert("questions".into(), Value::Array(q_rows));
        write_json_line(&mut out, &Value::Object(result)).map_err(|err| err.to_string())?;
    }

    Ok(0)
}
