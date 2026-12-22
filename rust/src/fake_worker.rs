//! Pure-Rust CPU-only JSONL v1 fixture worker for deterministic tests and
//! `sidepull validate parity --fixture` without any Python runtime dependency.

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::{
    ffi::OsStr,
    fs,
    io::{self, BufRead, BufReader, Write},
    path::Path,
    thread,
    time::Duration,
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

fn required_arg<'a>(args: &'a [String], name: &str) -> Result<&'a str, String> {
    let idx = args
        .iter()
        .position(|a| a == name)
        .ok_or_else(|| format!("missing argument {name}"))?;
    args.get(idx + 1)
        .map(String::as_str)
        .ok_or_else(|| format!("missing value for {name}"))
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
    let model_path = required_arg(args, "--model")?;
    let model = fs::read_to_string(model_path)
        .map_err(|err| format!("cannot read model {model_path}: {err}"))?
        .trim()
        .to_owned();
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

    let labels: Vec<String> = (b'A'..=b'Z').map(|b| (b as char).to_string()).collect();
    let ids: Vec<u64> = (10..36).collect();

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
    hello.insert("batched_mode".into(), json!(batched));
    hello.insert("batched_context".into(), json!(batched_context));
    hello.insert("model_sha256".into(), json!(model_sha256));
    hello.insert("runtime_sha256".into(), json!(runtime_sha256));
    hello.insert("generated_tokens".into(), json!(0));
    hello.insert("callbacks_enabled".into(), json!(false));
    hello.insert("execution_mode".into(), json!("full"));
    if has_flag(args, "--prepared-rubric") && model == crate::GLIMMER {
        hello.insert("prepared_capability".into(), json!(crate::CAPABILITY));
    }

    let stdin = io::stdin();
    let mut reader = BufReader::new(stdin.lock());
    let stdout = io::stdout();
    let mut out = stdout.lock();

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

        match first {
            "hang" => {
                thread::sleep(Duration::from_secs(30));
            }
            "crash" => return Ok(1),
            "junk" => {
                out.write_all(b"{\n").map_err(|err| err.to_string())?;
                out.flush().map_err(|err| err.to_string())?;
                continue;
            }
            "overflow" => {
                let mut junk = vec![b'x'; 10_000];
                junk.push(b'\n');
                out.write_all(&junk).map_err(|err| err.to_string())?;
                out.flush().map_err(|err| err.to_string())?;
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
        if first == "budget" || has_control {
            write_json_line(
                &mut out,
                &json!({
                    "type": "error",
                    "id": req_id,
                    "code": "invalid_request",
                    "reason": if first == "budget" { "budget" } else { "control_tokens" },
                }),
            )
            .map_err(|err| err.to_string())?;
            continue;
        }

        let fallback = if first == "fallback" && batched {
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

        let mut q_rows: Vec<Value> = Vec::with_capacity(qs.len());
        for q in qs {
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
            let prefix = &text[..shared_prefix_bytes];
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
            } else if prompt_version != crate::PROMPT_VERSION {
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

            let key = (pid.clone(), prefix.to_vec());
            let reused = if resident.as_ref() == Some(&key) {
                prefix.len()
            } else {
                0
            };
            resident = Some(key);

            let digest = sha256_hex(text);
            let logits: Vec<f64> = (0..n)
                .map(|j| f64::from(hex_nibble(digest.as_bytes()[j]) % 4))
                .collect();

            q_rows.push(json!({
                "id": q.get("id").cloned().unwrap_or(Value::Null),
                "label_logits": logits,
                "label_token_ids": &ids[..n],
                "allowed_label_mass": 0.75,
                "full_vocabulary_argmax": {"token_id": 3, "logit": 4.0},
                "prompt_sha256": digest,
                "prompt_tokens": text.len(),
                "processed_tokens": text.len() - reused,
                "reused_tokens": reused,
                "cache_cleared": reused == 0,
                "evaluation_mode": if batch { "batched" } else { "sequential" },
                "batch_sequences": if batch { qs.len() } else { 1 },
                "timing_ms": 0.5,
            }));
        }

        match first {
            "wrong-rubric" => {
                result.insert("prepared_id".into(), json!("f".repeat(64)));
            }
            "corrupt" => {
                result.insert("generated_tokens".into(), json!(1));
            }
            "wrong" => {
                result.insert("id".into(), json!("wrong"));
            }
            "mixed" => {
                q_rows[0]["label_token_ids"][0] = json!(100);
            }
            "leak" => {
                let proc = q_rows[0]["processed_tokens"].as_u64().unwrap_or(1);
                q_rows[0]["reused_tokens"] = json!(1);
                q_rows[0]["cache_cleared"] = json!(false);
                q_rows[0]["processed_tokens"] = json!(proc - 1);
            }
            _ => {}
        }

        result.insert("questions".into(), Value::Array(q_rows));
        write_json_line(&mut out, &Value::Object(result)).map_err(|err| err.to_string())?;
    }

    Ok(0)
}
