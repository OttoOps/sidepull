#![forbid(unsafe_code)]

//! Pure-Rust CPU-only fake worker binary for integration tests and
//! `sidepull validate parity --fixture`.
//!
//! Dispatches automatically between:
//! - v1 decision worker (`--max-questions` present, delegating to `sidepull::fake_worker`)
//! - snapshot benchmark fixture (`{"mode": "bench", ...}` in `--model`)
//! - snapshot qualification fixture (`{"mode": "qualify", ...}` in `--model`)
//! - snapshot tuned-lens handshake refusal fixture (`{"mode": "tuned-hello"}` in `--model`)
//! - snapshot deliberation fixture (`{"mode": "deliberation"}` in `--model`)
//! - disk-backed stateful snapshot parity fixture (`{"mode": "parity", ...}` or plain model id)

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    fs::{self, OpenOptions},
    io::{self, BufRead, BufReader, Write},
    path::Path,
    process::ExitCode,
};

fn arg_opt<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    let idx = args.iter().position(|a| a == name)?;
    args.get(idx + 1).map(String::as_str)
}

fn required_arg<'a>(args: &'a [String], name: &str) -> Result<&'a str, String> {
    arg_opt(args, name).ok_or_else(|| format!("missing argument {name}"))
}

fn required_u64(args: &[String], name: &str) -> Result<u64, String> {
    required_arg(args, name)?
        .parse::<u64>()
        .map_err(|err| format!("invalid integer for {name}: {err}"))
}

fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn sha256_hex(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

fn hex_nibble(byte: u8) -> u8 {
    match byte {
        b'0'..=b'9' => byte - b'0',
        b'a'..=b'f' => byte - b'a' + 10,
        b'A'..=b'F' => byte - b'A' + 10,
        _ => unreachable!("sha256 hex digest contains only hex digits"),
    }
}

fn encode_f32_b64(values: &[f32]) -> String {
    let mut raw = Vec::with_capacity(values.len() * 4);
    for &v in values {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    BASE64_STANDARD.encode(&raw)
}

fn write_json_line(out: &mut impl Write, value: &Value) -> Result<(), String> {
    serde_json::to_writer(&mut *out, value).map_err(|err| format!("serialize error: {err}"))?;
    out.write_all(b"\n").map_err(|err| err.to_string())?;
    out.flush().map_err(|err| err.to_string())
}

// ---------------------------------------------------------------------------
// Mode 1: Snapshot benchmark worker (rust/tests/benchmarks.rs)
// ---------------------------------------------------------------------------

fn run_bench_snapshot(args: &[String], cfg: &Value) -> Result<(), String> {
    let profile = cfg
        .get("profile")
        .and_then(Value::as_str)
        .unwrap_or("split18-30-v1")
        .to_owned();
    let n_layer = cfg.get("n_layer").and_then(Value::as_u64).unwrap_or(30);
    let split_block = cfg.get("split_block").and_then(Value::as_u64);
    let fault = cfg
        .get("fault")
        .and_then(Value::as_str)
        .unwrap_or("valid")
        .to_owned();

    let model_sha = required_arg(args, "--model-sha256")?.to_owned();
    let runtime_sha = required_arg(args, "--runtime-sha256")?.to_owned();
    let context_size = arg_opt(args, "--context")
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(2048);
    let batch_size = arg_opt(args, "--batch")
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(256);
    let ubatch_size = arg_opt(args, "--ubatch")
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(256);
    let threads = required_u64(args, "--threads")?;
    let reference = has_flag(args, "--reference");
    append_trace(
        cfg["startup_trace"].as_str(),
        &json!({
            "threads": threads,
            "gpu": has_flag(args, "--gpu"),
            "cuda": std::env::var("CUDA_VISIBLE_DEVICES").ok()
        }),
    )?;

    let hello = json!({
        "type": "hello",
        "protocol": "unridden-snapshot-v1",
        "profile": profile,
        "model_id": "local-gemma-unridden-v1",
        "model_name": "fake-gemma",
        "model_sha256": model_sha,
        "runtime_sha256": runtime_sha,
        "labels": ["A", "B", "C", "D"],
        "label_token_ids": [1, 2, 3, 4],
        "context_size": context_size,
        "batch_size": batch_size,
        "ubatch_size": ubatch_size,
        "threads": threads,
        "n_layer": n_layer,
        "n_embd": 8,
        "split_block": split_block,
        "reference_context": reference,
        "context_prompt_version": "unridden-gemma-context-v1",
        "generated_tokens": 0,
        "rider_mode": false,
        "early_head": "none",
        "steering_mode": false,
        "callbacks_enabled": false,
    });

    let stdin = io::stdin();
    let mut reader = BufReader::new(stdin.lock());
    let stdout = io::stdout();
    let mut out = stdout.lock();
    write_json_line(&mut out, &hello)?;

    let mut resident: Option<String> = None;
    let mut snaps: HashMap<String, u64> = HashMap::new();
    let n_layer_key = n_layer.to_string();
    let a64 = "a".repeat(64);
    let mut raw = String::new();

    loop {
        raw.clear();
        let read = reader
            .read_line(&mut raw)
            .map_err(|err| format!("stdin read failed: {err}"))?;
        if read == 0 {
            break;
        }
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value =
            serde_json::from_str(trimmed).map_err(|err| format!("invalid JSON: {err}"))?;
        let rid = req
            .get("id")
            .cloned()
            .unwrap_or_else(|| Value::String("0".to_owned()));
        let op = req
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| "missing type".to_owned())?;

        let reply = match op {
            "create" => {
                let cps = req
                    .get("checkpoints")
                    .and_then(Value::as_object)
                    .ok_or_else(|| "create missing checkpoints".to_owned())?;
                let has_labels = req.get("labels").is_some_and(|v| !v.is_null());
                let toks: u64 = if has_labels { 80 } else { 64 };
                let mut rows = Vec::with_capacity(cps.len());
                for (k, sid_val) in cps {
                    let blk = k
                        .parse::<u64>()
                        .map_err(|err| format!("invalid checkpoint key {k:?}: {err}"))?;
                    let sid = sid_val
                        .as_str()
                        .ok_or_else(|| "checkpoint id must be string".to_owned())?
                        .to_owned();
                    snaps.insert(sid.clone(), blk);
                    rows.push(json!({
                        "snapshot_id": sid,
                        "completed_blocks": blk,
                        "tokens": toks,
                        "prompt_sha256": a64,
                        "parent": Value::Null,
                        "bytes": {
                            "lower_kv": 1024,
                            "upper_kv": if blk == n_layer && split_block.is_some() { 512 } else { 0 },
                            "h18": 0,
                            "h30": 256,
                        },
                    }));
                    if blk == n_layer {
                        resident = Some(sid);
                    }
                }
                if split_block.is_some() && !cps.contains_key(&n_layer_key) {
                    resident = None;
                }
                let mut r = json!({
                    "type": "created",
                    "id": rid,
                    "prompt_sha256": a64,
                    "tokens": toks,
                    "snapshots": rows,
                    "readout": if has_labels { json!({"label_logits": [1.5, 0.2]}) } else { Value::Null },
                    "block_tokens": {
                        "lower": toks,
                        "upper": if split_block.is_some() && cps.contains_key(&n_layer_key) { toks } else { 0 },
                    },
                    "timing_ms": {"lower": 1.2, "upper": 0.8, "total": 2.0},
                    "generated_tokens": 0,
                });
                match fault.as_str() {
                    "bad-id" => {
                        r["snapshots"][0]["snapshot_id"] = json!("other_888");
                    }
                    "bad-block" => {
                        r["snapshots"][0]["completed_blocks"] = json!(99);
                    }
                    "empty-meta" if !has_labels => {
                        r["snapshots"] = json!([]);
                    }
                    "missing-bytes" => {
                        if let Some(obj) = r["snapshots"][0].as_object_mut() {
                            obj.remove("bytes");
                        }
                    }
                    "generation" => {
                        r["generated_tokens"] = json!(1);
                    }
                    "fresh-bad-logits" if has_labels => {
                        r["readout"]["label_logits"] = json!([1.5]);
                    }
                    _ => {}
                }
                r
            }
            "promote" => {
                let new_id = req
                    .get("new_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "promote missing new_id".to_owned())?
                    .to_owned();
                snaps.insert(new_id.clone(), n_layer);
                resident = Some(new_id.clone());
                let mut r = json!({
                    "type": "promoted",
                    "id": rid,
                    "snapshot": {
                        "snapshot_id": new_id,
                        "completed_blocks": n_layer,
                        "tokens": 64,
                        "prompt_sha256": a64,
                        "bytes": {"lower_kv": 1024, "upper_kv": 512, "h18": 0, "h30": 256},
                    },
                    "block_tokens": {"lower": 0, "upper": 64},
                    "timing_ms": {"upper": 1.5, "total": 1.5},
                    "generated_tokens": 0,
                });
                if fault == "bad-promote" {
                    r["generated_tokens"] = json!(2);
                }
                r
            }
            "evaluate" => {
                let sid = req
                    .get("snapshot_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "evaluate missing snapshot_id".to_owned())?;
                let rb = req
                    .get("readout_blocks")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| "evaluate missing readout_blocks".to_owned())?;
                if rb != n_layer {
                    return Err(format!(
                        "expected dynamic readout_blocks={n_layer}, got {rb}"
                    ));
                }
                let restore = if resident.as_deref() == Some(sid) {
                    "resident"
                } else {
                    "host"
                };
                resident = Some(sid.to_owned());
                let questions = req
                    .get("questions")
                    .and_then(Value::as_array)
                    .ok_or_else(|| "evaluate missing questions".to_owned())?;
                let mut q_rows = Vec::with_capacity(questions.len());
                for q in questions {
                    q_rows.push(json!({
                        "id": q.get("id").cloned().unwrap_or(Value::Null),
                        "prompt_tokens": 80,
                        "reused_tokens": 64,
                        "processed_tokens": 16,
                        "label_logits": [1.5, 0.2],
                        "timing_ms": if restore == "resident" { 0.7 } else { 1.4 },
                        "snapshot": {
                            "parent": sid,
                            "suffix_tokens": 16,
                            "restore": restore,
                            "restored_bytes": if restore == "resident" { 0 } else { 1024 },
                            "restore_ms": if restore == "resident" { 0.0 } else { 0.5 },
                            "inference_ms": 0.7,
                            "block_tokens": {
                                "lower": 16,
                                "upper": if split_block.is_some() { 16 } else { 0 },
                            },
                        },
                    }));
                }
                let mut r = json!({
                    "type": "result",
                    "id": rid,
                    "model_sha256": model_sha,
                    "runtime_sha256": runtime_sha,
                    "generated_tokens": 0,
                    "callbacks_enabled": false,
                    "execution_mode": if split_block.is_some() { "split18-30" } else { "full" },
                    "questions": q_rows,
                });
                match fault.as_str() {
                    "wrong-qid" => r["questions"][0]["id"] = json!("other"),
                    "missing-row" => r["questions"] = json!([]),
                    "extra-row" => {
                        let clone = r["questions"][0].clone();
                        r["questions"].as_array_mut().unwrap().push(clone);
                    }
                    "wrong-parent" => r["questions"][0]["snapshot"]["parent"] = json!("unrelated"),
                    "missing-logits" => {
                        r["questions"][0]
                            .as_object_mut()
                            .unwrap()
                            .remove("label_logits");
                    }
                    "short-logits" => r["questions"][0]["label_logits"] = json!([1.5]),
                    "long-logits" => r["questions"][0]["label_logits"] = json!([1.5, 0.2, 0.1]),
                    "nonfinite-logits" => r["questions"][0]["label_logits"] = json!([1.5, "nan"]),
                    "nonzero-tokens" => r["generated_tokens"] = json!(1),
                    "eval-callbacks" => r["callbacks_enabled"] = json!(true),
                    "eval-mode" => r["execution_mode"] = json!("other"),
                    "eval-model" => r["model_sha256"] = json!("1".repeat(64)),
                    "eval-runtime" => r["runtime_sha256"] = json!("2".repeat(64)),
                    "wrong-disk-restore" if sid.ends_with("_disk") => {
                        r["questions"][0]["snapshot"]["restore"] = json!("resident");
                    }
                    "wrong-host-restore" => {
                        r["questions"][0]["snapshot"]["restore"] = json!("resident");
                    }
                    "wrong-processed-tokens" => r["questions"][0]["processed_tokens"] = json!(999),
                    "wrong-prompt-tokens" => r["questions"][0]["prompt_tokens"] = json!(999),
                    "wrong-reused-tokens" => r["questions"][0]["reused_tokens"] = json!(12),
                    _ => {}
                }
                r
            }
            "save" => {
                let dir = Path::new(
                    req.get("directory")
                        .and_then(Value::as_str)
                        .ok_or_else(|| "save missing directory".to_owned())?,
                );
                let blob = b"snapshot-blob";
                fs::write(dir.join("kv.bin"), blob).map_err(|err| err.to_string())?;
                let h = sha256_hex(blob);
                json!({
                    "type": "saved",
                    "id": rid,
                    "files": {"kv.bin": {"sha256": h, "bytes": blob.len()}},
                })
            }
            "load" => {
                let sid = req
                    .get("snapshot_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "load missing snapshot_id".to_owned())?
                    .to_owned();
                snaps.insert(sid.clone(), n_layer);
                resident = None;
                json!({"type": "loaded", "id": rid, "snapshot_id": sid})
            }
            "reference" => {
                let mut r = json!({
                    "type": "reference",
                    "id": rid,
                    "tokens": 80,
                    "label_logits": [1.5, 0.2],
                    "timing_ms": 3.2,
                    "generated_tokens": 0,
                });
                match fault.as_str() {
                    "reference-omitted-gen" => {
                        r.as_object_mut().unwrap().remove("generated_tokens");
                    }
                    "reference-nonzero-gen" => r["generated_tokens"] = json!(2),
                    "reference-nonint-gen" => r["generated_tokens"] = json!("0"),
                    "reference-short-logits" => r["label_logits"] = json!([1.5]),
                    "reference-wrong-tokens" => r["tokens"] = json!(999),
                    _ => {}
                }
                r
            }
            "drop" => {
                let sid = req
                    .get("snapshot_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "drop missing snapshot_id".to_owned())?;
                snaps.remove(sid);
                if resident.as_deref() == Some(sid) {
                    resident = None;
                }
                json!({"type": "dropped", "id": rid, "snapshot_id": sid})
            }
            other => {
                json!({"type": "error", "id": rid, "code": "invalid_request", "message": other})
            }
        };

        write_json_line(&mut out, &reply)?;
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Mode 2: Snapshot qualification worker (rust/tests/research_tools.rs)
// ---------------------------------------------------------------------------

#[derive(Clone, Serialize, Deserialize)]
struct QualifySnap {
    id: String,
    blocks: u64,
    tokens: usize,
    content: String,
    parent: Option<String>,
}

fn qualify_logits(fault: &str, text: &str, count: usize) -> Vec<f64> {
    if fault == "disk-near-tie" {
        return vec![0.0; count];
    }
    let digest = sha256_hex(text.as_bytes());
    (0..count)
        .map(|i| f64::from(hex_nibble(digest.as_bytes()[i]) % 5) * 0.5)
        .collect()
}

fn run_qualify_snapshot(args: &[String], cfg: &Value) -> Result<(), String> {
    let fault = cfg
        .get("fault")
        .and_then(Value::as_str)
        .unwrap_or("normal")
        .to_owned();
    let has_ref = has_flag(args, "--reference");

    if let Some(trace_path) = cfg.get("trace").and_then(Value::as_str) {
        let mut fh = OpenOptions::new()
            .create(true)
            .append(true)
            .open(trace_path)
            .map_err(|err| format!("cannot open trace {trace_path}: {err}"))?;
        fh.write_all(if has_ref { b"ref\n" } else { b"noref\n" })
            .map_err(|err| err.to_string())?;
    }

    let profile = arg_opt(args, "--profile").unwrap_or("split18-30-v1");
    let full = profile == "full-v1";
    let final_block = cfg
        .get("n_layer")
        .and_then(Value::as_u64)
        .unwrap_or(if full { 42 } else { 30 });
    let mut split_block = if full { None } else { Some(18u64) };
    if fault == "split-block-17" {
        split_block = Some(17);
    } else if fault == "full-nonzero-split" {
        split_block = Some(18);
    }

    let n_embd: usize = 4;
    let labels: Vec<String> = (b'A'..=b'Z').map(|b| (b as char).to_string()).collect();
    let label_ids: Vec<u64> = (10..36).collect();
    let context_size = required_u64(args, "--context")? as usize;

    let mut hello = Map::new();
    hello.insert("type".into(), json!("hello"));
    hello.insert("protocol".into(), json!("unridden-snapshot-v1"));
    hello.insert("profile".into(), json!(profile));
    hello.insert("model_id".into(), json!("local-gemma-unridden-v1"));
    hello.insert("model_name".into(), json!("mock-snapshot"));
    hello.insert(
        "model_sha256".into(),
        json!(required_arg(args, "--model-sha256")?),
    );
    hello.insert(
        "runtime_sha256".into(),
        json!(required_arg(args, "--runtime-sha256")?),
    );
    hello.insert("labels".into(), json!(labels));
    hello.insert("label_token_ids".into(), json!(label_ids));
    hello.insert("context_size".into(), json!(context_size));
    hello.insert("batch_size".into(), json!(required_u64(args, "--batch")?));
    hello.insert("ubatch_size".into(), json!(required_u64(args, "--ubatch")?));
    hello.insert("threads".into(), json!(required_u64(args, "--threads")?));
    hello.insert("n_layer".into(), json!(final_block));
    hello.insert("n_embd".into(), json!(n_embd));
    hello.insert("split_block".into(), json!(split_block));
    hello.insert("reference_context".into(), json!(has_ref));
    hello.insert(
        "context_prompt_version".into(),
        json!("unridden-gemma-context-v1"),
    );
    hello.insert("generated_tokens".into(), json!(0));
    hello.insert("rider_mode".into(), json!(false));
    hello.insert("early_head".into(), json!("none"));
    hello.insert("steering_mode".into(), json!(!full));
    hello.insert("callbacks_enabled".into(), json!(false));

    match fault.as_str() {
        "callbacks" => {
            hello.insert("callbacks_enabled".into(), json!(true));
        }
        "hello-generated-1" => {
            hello.insert("generated_tokens".into(), json!(1));
        }
        "early-head" => {
            hello.insert("early_head".into(), json!("tuned-lens-v1"));
        }
        "wrong-ref" => {
            hello.insert("reference_context".into(), json!(!has_ref));
        }
        "wrong-ref-pass2" if !has_ref => {
            hello.insert("reference_context".into(), json!(true));
        }
        "full-steering-true" => {
            hello.insert("steering_mode".into(), json!(true));
        }
        "wrong-model-id" => {
            hello.insert("model_id".into(), json!("other-model-v1"));
        }
        "extra-hello-key" => {
            hello.insert("unexpected_field".into(), json!(1));
        }
        _ => {}
    }

    let stdin = io::stdin();
    let mut reader = BufReader::new(stdin.lock());
    let stdout = io::stdout();
    let mut out = stdout.lock();
    write_json_line(&mut out, &Value::Object(hello))?;

    let mut snaps: HashMap<String, QualifySnap> = HashMap::new();
    let mut resident: Option<String> = None;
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
            serde_json::from_str(&line).map_err(|err| format!("invalid JSON: {err}"))?;
        let op = req
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| "missing type".to_owned())?;
        let cid = req.get("id").cloned().unwrap_or(Value::Null);

        match op {
            "create" => {
                let content = req["messages"][0]["content"]
                    .as_str()
                    .ok_or_else(|| "create missing content".to_owned())?;
                let tokens = content.split_whitespace().count().max(2);
                if tokens > context_size {
                    write_json_line(
                        &mut out,
                        &json!({
                            "type": "error",
                            "id": cid,
                            "code": "invalid_request",
                            "reason": "budget",
                            "message": "too long",
                        }),
                    )?;
                    continue;
                }
                let cps = req["checkpoints"]
                    .as_object()
                    .ok_or_else(|| "create missing checkpoints".to_owned())?;
                let parent_split = if !full {
                    split_block.and_then(|sb| {
                        cps.get(&sb.to_string())
                            .and_then(Value::as_str)
                            .map(str::to_owned)
                    })
                } else {
                    None
                };
                let mut entries: Vec<(u64, String)> = cps
                    .iter()
                    .map(|(k, v)| {
                        Ok((
                            k.parse::<u64>()
                                .map_err(|err| format!("bad checkpoint {k:?}: {err}"))?,
                            v.as_str()
                                .ok_or_else(|| "checkpoint id must be string".to_owned())?
                                .to_owned(),
                        ))
                    })
                    .collect::<Result<_, String>>()?;
                entries.sort_by_key(|(b, _)| *b);

                let digest = sha256_hex(content.as_bytes());
                let res_bytes = (tokens * n_embd * 4) as u64;
                let mut rows = Vec::with_capacity(entries.len());
                for (b, sid) in &entries {
                    let is_final = *b == final_block;
                    let binfo = json!({
                        "lower_kv": 128,
                        "h18": if full || is_final { 0 } else { res_bytes },
                        "upper_kv": if full || !is_final { 0 } else { 128 },
                        "h30": if is_final { res_bytes } else { 0 },
                    });
                    let parent = if is_final && !full {
                        parent_split.clone()
                    } else {
                        None
                    };
                    snaps.insert(
                        sid.clone(),
                        QualifySnap {
                            id: sid.clone(),
                            blocks: *b,
                            tokens,
                            content: content.to_owned(),
                            parent: parent.clone(),
                        },
                    );
                    resident = Some(sid.clone());
                    rows.push(json!({
                        "snapshot_id": sid,
                        "completed_blocks": b,
                        "tokens": tokens,
                        "parent": parent,
                        "prompt_sha256": digest,
                        "bytes": binfo,
                    }));
                }
                let has_upper = !full && entries.iter().any(|(b, _)| *b == final_block);
                let mut resp = json!({
                    "type": "created",
                    "id": cid,
                    "tokens": tokens,
                    "prompt_sha256": digest,
                    "snapshots": rows,
                    "block_tokens": {"lower": tokens, "upper": if has_upper { tokens } else { 0 }},
                    "generated_tokens": 0,
                });
                if let Some(req_labels) = req
                    .get("labels")
                    .and_then(Value::as_array)
                    .filter(|a| !a.is_empty())
                {
                    resp["readout"] = json!({
                        "label_logits": qualify_logits(&fault, content, req_labels.len()),
                    });
                }
                write_json_line(&mut out, &resp)?;
            }
            "inspect" => {
                let sid = req["snapshot_id"]
                    .as_str()
                    .ok_or_else(|| "inspect missing snapshot_id".to_owned())?;
                let s = snaps
                    .get(sid)
                    .ok_or_else(|| format!("unknown snapshot {sid}"))?;
                let token_ids: Vec<usize> = (0..s.tokens).collect();
                write_json_line(
                    &mut out,
                    &json!({"type": "inspected", "id": cid, "token_ids": token_ids}),
                )?;
            }
            "vectors" => {
                let sid = req["snapshot_id"]
                    .as_str()
                    .ok_or_else(|| "vectors missing snapshot_id".to_owned())?;
                let _ = snaps
                    .get(sid)
                    .ok_or_else(|| format!("unknown snapshot {sid}"))?;
                let row_begin = req["row_begin"].as_u64().unwrap_or(0) as usize;
                let row_end = req["row_end"].as_u64().unwrap_or(0) as usize;
                let n_rows = row_end.saturating_sub(row_begin);
                let which = req["which"].as_str().unwrap_or("");
                let rep = if full && which == "h30" {
                    "raw_residual_after_final_block"
                } else if which == "h18" {
                    "raw_residual_after_block_18"
                } else {
                    "raw_residual_after_block_30"
                };
                let mut vals = Vec::with_capacity(n_rows * 4);
                for _ in 0..n_rows {
                    vals.extend_from_slice(&[1.0_f32, 2.0, 3.0, 4.0]);
                }
                let shape = if n_rows > 1 {
                    json!([n_rows, n_embd])
                } else {
                    json!([n_embd])
                };
                write_json_line(
                    &mut out,
                    &json!({
                        "type": "vectors",
                        "id": cid,
                        "tensor": {
                            "dtype": "f32",
                            "byte_order": "little",
                            "shape": shape,
                            "representation": rep,
                            "base64": encode_f32_b64(&vals),
                        },
                    }),
                )?;
            }
            "promote" => {
                let sid = req["snapshot_id"]
                    .as_str()
                    .ok_or_else(|| "promote missing snapshot_id".to_owned())?;
                let src = snaps
                    .get(sid)
                    .ok_or_else(|| format!("unknown snapshot {sid}"))?
                    .clone();
                let nid = req["new_id"]
                    .as_str()
                    .ok_or_else(|| "promote missing new_id".to_owned())?
                    .to_owned();
                snaps.insert(
                    nid.clone(),
                    QualifySnap {
                        id: nid.clone(),
                        blocks: final_block,
                        tokens: src.tokens,
                        content: src.content.clone(),
                        parent: Some(src.id.clone()),
                    },
                );
                resident = Some(nid);
                let mut resp = json!({
                    "type": "promoted",
                    "id": cid,
                    "block_tokens": {"lower": 0, "upper": src.tokens},
                    "generated_tokens": 0,
                });
                match fault.as_str() {
                    "promote-generated-1" => resp["generated_tokens"] = json!(1),
                    "promote-generated-missing" => {
                        resp.as_object_mut().unwrap().remove("generated_tokens");
                    }
                    "promote-generated-nonint" => resp["generated_tokens"] = json!("0"),
                    _ => {}
                }
                write_json_line(&mut out, &resp)?;
            }
            "reference" => {
                let content = req["messages"][0]["content"]
                    .as_str()
                    .ok_or_else(|| "reference missing content".to_owned())?;
                let tokens = content.split_whitespace().count().max(2);
                let n_labels = req["labels"]
                    .as_array()
                    .map(Vec::len)
                    .ok_or_else(|| "reference missing labels".to_owned())?;
                let vec_b64 = encode_f32_b64(&[1.0_f32, 2.0, 3.0, 4.0]);
                write_json_line(
                    &mut out,
                    &json!({
                        "type": "reference",
                        "id": cid,
                        "tokens": tokens,
                        "label_logits": qualify_logits(&fault, content, n_labels),
                        "vectors": {
                            "h18_last": {"dtype": "f32", "byte_order": "little", "shape": [n_embd], "base64": vec_b64},
                            "h30_last": {"dtype": "f32", "byte_order": "little", "shape": [n_embd], "base64": vec_b64},
                        },
                    }),
                )?;
            }
            "evaluate" => {
                let sid = req["snapshot_id"]
                    .as_str()
                    .ok_or_else(|| "evaluate missing snapshot_id".to_owned())?;
                let s = snaps
                    .get(sid)
                    .ok_or_else(|| format!("unknown snapshot {sid}"))?
                    .clone();
                if req["readout_blocks"].as_u64() != Some(final_block) {
                    write_json_line(
                        &mut out,
                        &json!({
                            "type": "error",
                            "id": cid,
                            "code": "capability_unavailable",
                            "reason": Value::Null,
                            "message": "early readout refused",
                        }),
                    )?;
                    continue;
                }
                let mut bad = false;
                let mut q_rows = Vec::new();
                let restore = if resident.as_deref() == Some(sid) {
                    "resident"
                } else {
                    "host"
                };
                let questions = req["questions"]
                    .as_array()
                    .ok_or_else(|| "evaluate missing questions".to_owned())?;
                for q in questions {
                    let q_content = q["messages"][0]["content"]
                        .as_str()
                        .ok_or_else(|| "question missing content".to_owned())?;
                    if !q_content.starts_with(&s.content) {
                        write_json_line(
                            &mut out,
                            &json!({
                                "type": "error",
                                "id": cid,
                                "code": "snapshot_prefix_mismatch",
                                "reason": Value::Null,
                                "message": "prefix mismatch",
                            }),
                        )?;
                        bad = true;
                        break;
                    }
                    let suffix = q_content
                        .split_whitespace()
                        .count()
                        .saturating_sub(s.tokens)
                        .max(1);
                    let n_labels = q["labels"]
                        .as_array()
                        .map(Vec::len)
                        .ok_or_else(|| "question missing labels".to_owned())?;
                    let mut logits = qualify_logits(&fault, q_content, n_labels);
                    if fault == "disk-near-tie" && sid.starts_with("disk_") && logits.len() > 1 {
                        logits[1] = 1e-6;
                    } else if fault == "wrong-logits-short" {
                        logits.pop();
                    } else if fault == "wrong-logits-long" {
                        logits.push(0.1);
                    }
                    let q_id = if fault == "wrong-id" {
                        json!("unrelated")
                    } else {
                        q["id"].clone()
                    };
                    q_rows.push(json!({
                        "id": q_id,
                        "label_logits": logits,
                        "processed_tokens": suffix,
                        "reused_tokens": s.tokens,
                        "snapshot": {
                            "parent": sid,
                            "suffix_tokens": suffix,
                            "block_tokens": {"lower": suffix, "upper": if full { 0 } else { suffix }},
                            "restore": restore,
                            "restored_bytes": if restore == "resident" { 0 } else { 64 },
                        },
                    }));
                }
                if !bad {
                    match fault.as_str() {
                        "drop-row" => {
                            q_rows.pop();
                        }
                        "drop-single-row" if q_rows.len() == 1 => {
                            q_rows.clear();
                        }
                        "extra-row" if !q_rows.is_empty() => {
                            let clone = q_rows[0].clone();
                            q_rows.push(clone);
                        }
                        "swap-ids" if q_rows.len() >= 2 => {
                            q_rows.reverse();
                        }
                        _ => {}
                    }
                    resident = Some(sid.to_owned());
                    let mut resp = json!({
                        "type": "result",
                        "id": cid,
                        "generated_tokens": 0,
                        "questions": q_rows,
                    });
                    if fault == "eval-wrong-mode" {
                        resp["execution_mode"] = json!(if !full { "full" } else { "split18-30" });
                    } else if fault == "eval-callbacks-true" {
                        resp["callbacks_enabled"] = json!(true);
                    }
                    write_json_line(&mut out, &resp)?;
                }
            }
            "save" => {
                let sid = req["snapshot_id"]
                    .as_str()
                    .ok_or_else(|| "save missing snapshot_id".to_owned())?;
                let snap = snaps
                    .get(sid)
                    .ok_or_else(|| format!("unknown snapshot {sid}"))?;
                let dir = Path::new(
                    req["directory"]
                        .as_str()
                        .ok_or_else(|| "save missing directory".to_owned())?,
                );
                let payload = serde_json::to_vec(snap).map_err(|err| err.to_string())?;
                fs::write(dir.join("h30.f32"), &payload).map_err(|err| err.to_string())?;
                write_json_line(
                    &mut out,
                    &json!({
                        "type": "saved",
                        "id": cid,
                        "files": {"h30.f32": {"sha256": sha256_hex(&payload)}},
                    }),
                )?;
            }
            "load" => {
                let dir = Path::new(
                    req["directory"]
                        .as_str()
                        .ok_or_else(|| "load missing directory".to_owned())?,
                );
                let raw = fs::read(dir.join("h30.f32")).map_err(|err| err.to_string())?;
                let expected = req["files"]["h30.f32"].as_str().unwrap_or("");
                if sha256_hex(&raw) != expected {
                    write_json_line(
                        &mut out,
                        &json!({
                            "type": "error",
                            "id": cid,
                            "code": "integrity_error",
                            "reason": Value::Null,
                            "message": "tampered",
                        }),
                    )?;
                    continue;
                }
                let snap: QualifySnap =
                    serde_json::from_slice(&raw).map_err(|err| err.to_string())?;
                let sid = req["snapshot_id"]
                    .as_str()
                    .ok_or_else(|| "load missing snapshot_id".to_owned())?
                    .to_owned();
                snaps.insert(sid, snap);
                resident = None;
                write_json_line(&mut out, &json!({"type": "loaded", "id": cid}))?;
            }
            "drop" => {
                let sid = req["snapshot_id"]
                    .as_str()
                    .ok_or_else(|| "drop missing snapshot_id".to_owned())?;
                snaps.remove(sid);
                if resident.as_deref() == Some(sid) {
                    resident = None;
                }
                write_json_line(&mut out, &json!({"type": "dropped", "id": cid}))?;
            }
            other => {
                write_json_line(
                    &mut out,
                    &json!({
                        "type": "error",
                        "id": cid,
                        "code": "invalid_request",
                        "message": other,
                    }),
                )?;
            }
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Mode 3 & 4: Tuned-hello refusal and deliberation snapshot workers
// (rust/tests/snapshots_research.rs)
// ---------------------------------------------------------------------------

fn snapshot_deliberation_hello(args: &[String], early_head: &str) -> Result<Value, String> {
    let labels: Vec<String> = (b'A'..=b'Z').map(|b| (b as char).to_string()).collect();
    let ids: Vec<u64> = (10..36).collect();
    Ok(json!({
        "type": "hello",
        "protocol": "unridden-snapshot-v1",
        "profile": "split18-30-v1",
        "model_id": "local-gemma-unridden-v1",
        "model_name": "fixture",
        "model_sha256": required_arg(args, "--model-sha256")?,
        "runtime_sha256": required_arg(args, "--runtime-sha256")?,
        "labels": labels,
        "label_token_ids": ids,
        "context_size": required_u64(args, "--context")?,
        "batch_size": required_u64(args, "--batch")?,
        "ubatch_size": required_u64(args, "--ubatch")?,
        "threads": required_u64(args, "--threads")?,
        "n_layer": 30,
        "n_embd": 2816,
        "split_block": 18,
        "reference_context": false,
        "context_prompt_version": "unridden-gemma-context-v1",
        "generated_tokens": 0,
        "rider_mode": true,
        "early_head": early_head,
        "steering_mode": true,
        "callbacks_enabled": false,
    }))
}

fn run_tuned_hello(args: &[String]) -> Result<(), String> {
    let stdout = io::stdout();
    let mut out = stdout.lock();
    let hello = snapshot_deliberation_hello(args, "tuned-lens-v1")?;
    write_json_line(&mut out, &hello)
}

fn concat_messages(messages: &Value) -> String {
    messages
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|m| m.get("content").and_then(Value::as_str))
                .collect::<String>()
        })
        .unwrap_or_default()
}

fn last_message_words(messages: &Value) -> usize {
    messages
        .as_array()
        .and_then(|arr| arr.last())
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
        .map(|s| s.split_whitespace().count().max(1))
        .unwrap_or(1)
}

fn run_deliberation_snapshot(args: &[String]) -> Result<(), String> {
    let model_sha = required_arg(args, "--model-sha256")?.to_owned();
    let runtime_sha = required_arg(args, "--runtime-sha256")?.to_owned();
    let ids: Vec<u64> = (10..36).collect();

    let stdin = io::stdin();
    let mut reader = BufReader::new(stdin.lock());
    let stdout = io::stdout();
    let mut out = stdout.lock();

    let hello = snapshot_deliberation_hello(args, "none")?;
    write_json_line(&mut out, &hello)?;

    let mut snaps: HashMap<String, usize> = HashMap::new();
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
            serde_json::from_str(&line).map_err(|err| format!("invalid JSON: {err}"))?;
        let op = req
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| "missing type".to_owned())?;
        let cid = req.get("id").cloned().unwrap_or(Value::Null);

        match op {
            "create" => {
                let mut content = concat_messages(&req["messages"]);
                if let Some(ap) = req.get("answer_prefix").and_then(Value::as_str) {
                    content.push_str(ap);
                }
                let toks = content.split_whitespace().count().max(1);
                let digest = sha256_hex(content.as_bytes());
                let kind = req["freeze"]["kind"].as_str().unwrap_or("context");
                let cps = req["checkpoints"]
                    .as_object()
                    .ok_or_else(|| "create missing checkpoints".to_owned())?;
                let mut entries: Vec<(u64, String)> = cps
                    .iter()
                    .map(|(k, v)| {
                        Ok((
                            k.parse::<u64>()
                                .map_err(|err| format!("bad checkpoint {k:?}: {err}"))?,
                            v.as_str()
                                .ok_or_else(|| "checkpoint id must be string".to_owned())?
                                .to_owned(),
                        ))
                    })
                    .collect::<Result<_, String>>()?;
                entries.sort_by_key(|(b, _)| *b);
                let snap18 = cps.get("18").and_then(Value::as_str).map(str::to_owned);
                let mut rows = Vec::with_capacity(entries.len());
                for (b, sid) in entries {
                    let parent = if b == 30 { snap18.clone() } else { None };
                    snaps.insert(sid.clone(), toks);
                    rows.push(json!({
                        "snapshot_id": sid,
                        "completed_blocks": b,
                        "parent": parent,
                        "tokens": toks,
                        "bytes": {
                            "lower_kv": 16,
                            "upper_kv": if b == 18 { 0 } else { 16 },
                            "h18": if parent.is_some() { 0 } else { 16 },
                            "h30": if b == 18 { 0 } else { 16 },
                        },
                        "kind": kind,
                        "prompt_sha256": digest,
                    }));
                }
                write_json_line(
                    &mut out,
                    &json!({
                        "type": "created",
                        "id": cid,
                        "prompt_sha256": digest,
                        "tokens": toks,
                        "snapshots": rows,
                        "readout": Value::Null,
                        "block_tokens": {"lower": toks, "upper": toks},
                        "timing_ms": {"lower": 0.5, "upper": 0.5, "total": 1.0},
                        "generated_tokens": 0,
                    }),
                )?;
            }
            "evaluate" => {
                let pid = req["snapshot_id"]
                    .as_str()
                    .ok_or_else(|| "evaluate missing snapshot_id".to_owned())?;
                let reused = *snaps
                    .get(pid)
                    .ok_or_else(|| format!("unknown snapshot {pid}"))?;
                let questions = req["questions"]
                    .as_array()
                    .ok_or_else(|| "evaluate missing questions".to_owned())?;
                let mut rows = Vec::with_capacity(questions.len());
                for q in questions {
                    let mut content = concat_messages(&q["messages"]);
                    if let Some(ap) = q.get("answer_prefix").and_then(Value::as_str) {
                        content.push_str(ap);
                    }
                    let suffix = last_message_words(&q["messages"]);
                    let n = q["labels"]
                        .as_array()
                        .map(Vec::len)
                        .ok_or_else(|| "question missing labels".to_owned())?;
                    let digest = sha256_hex(content.as_bytes());
                    let logits: Vec<f64> = (0..n)
                        .map(|i| f64::from(hex_nibble(digest.as_bytes()[i]) % 5))
                        .collect();
                    let max_logit = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    rows.push(json!({
                        "id": q["id"],
                        "label_logits": logits,
                        "label_token_ids": &ids[..n],
                        "allowed_label_mass": 0.9,
                        "full_vocabulary_argmax": {"token_id": ids[0], "logit": max_logit},
                        "prompt_sha256": digest,
                        "prompt_tokens": reused + suffix,
                        "processed_tokens": suffix,
                        "reused_tokens": reused,
                        "cache_cleared": false,
                        "evaluation_mode": "sequential",
                        "batch_sequences": 1,
                        "timing_ms": 0.5,
                        "snapshot": {
                            "parent": pid,
                            "suffix_tokens": suffix,
                            "block_tokens": {"lower": suffix, "upper": suffix},
                            "restore": "resident",
                            "restored_bytes": 0,
                            "restore_ms": 0.0,
                            "inference_ms": 0.5,
                            "readout_source": "final_30",
                            "child": Value::Null,
                        },
                    }));
                }
                write_json_line(
                    &mut out,
                    &json!({
                        "type": "result",
                        "id": cid,
                        "model_sha256": model_sha,
                        "runtime_sha256": runtime_sha,
                        "generated_tokens": 0,
                        "callbacks_enabled": false,
                        "execution_mode": "split18-30",
                        "questions": rows,
                    }),
                )?;
            }
            "state_eval" => {
                let pid = req["snapshot_id"]
                    .as_str()
                    .ok_or_else(|| "state_eval missing snapshot_id".to_owned())?;
                let reused = *snaps
                    .get(pid)
                    .ok_or_else(|| format!("unknown snapshot {pid}"))?;
                let content = concat_messages(&req["messages"]);
                let suffix = last_message_words(&req["messages"]);
                let digest = sha256_hex(content.as_bytes());
                let child_row = if let Some(child_id) = req.get("save_as").and_then(Value::as_str) {
                    snaps.insert(child_id.to_owned(), reused + suffix);
                    json!({
                        "snapshot_id": child_id,
                        "completed_blocks": 30,
                        "parent": pid,
                        "tokens": reused + suffix,
                        "bytes": {"lower_kv": 16, "upper_kv": 16, "h18": 16, "h30": 16},
                        "kind": "readout",
                        "prompt_sha256": digest,
                    })
                } else {
                    Value::Null
                };
                write_json_line(
                    &mut out,
                    &json!({
                        "type": "state",
                        "id": cid,
                        "parent": pid,
                        "suffix_tokens": suffix,
                        "prompt_sha256": digest,
                        "prompt_tokens": reused + suffix,
                        "block_tokens": {"lower": suffix, "upper": suffix},
                        "restore": "resident",
                        "restored_bytes": 0,
                        "restore_ms": 0.0,
                        "inference_ms": 0.4,
                        "timing_ms": 0.4,
                        "vectors": {},
                        "top_logits": [],
                        "child": child_row,
                        "generated_tokens": 0,
                    }),
                )?;
            }
            "ride" => {
                let pid = req["snapshot_id"]
                    .as_str()
                    .ok_or_else(|| "ride missing snapshot_id".to_owned())?;
                let reused = *snaps
                    .get(pid)
                    .ok_or_else(|| format!("unknown snapshot {pid}"))?;
                let content = concat_messages(&req["messages"]);
                let suffix = last_message_words(&req["messages"]);
                let max_tokens = req["max_tokens"].as_u64().unwrap_or(0) as usize;
                let n_gen = 3usize.min(max_tokens);
                let token_ids: Vec<usize> = (100..100 + n_gen).collect();
                write_json_line(
                    &mut out,
                    &json!({
                        "type": "ride_result",
                        "id": cid,
                        "mode": "snapshot",
                        "execution_mode": "split18-30",
                        "text": "p2 states cutoff",
                        "token_ids": token_ids,
                        "stop_reason": "eog",
                        "prompt_sha256": sha256_hex(content.as_bytes()),
                        "prompt_tokens": reused + suffix,
                        "reused_tokens": reused,
                        "prefilled_tokens": suffix,
                        "generated_tokens": n_gen,
                        "block_tokens": {"lower": suffix + n_gen, "upper": suffix + n_gen},
                        "restore": "resident",
                        "restored_bytes": 0,
                        "timing_ms": {
                            "restore": 0.0,
                            "time_to_first_token": 0.2,
                            "decode": 0.3,
                            "total": 0.5,
                        },
                        "decode_tokens_per_second": 100.0,
                        "steps": [],
                    }),
                )?;
            }
            "drop" => {
                let sid = req["snapshot_id"]
                    .as_str()
                    .ok_or_else(|| "drop missing snapshot_id".to_owned())?;
                snaps.remove(sid);
                write_json_line(
                    &mut out,
                    &json!({
                        "type": "dropped",
                        "id": cid,
                        "snapshot_id": sid,
                        "freed_bytes": 64,
                    }),
                )?;
            }
            other => {
                write_json_line(
                    &mut out,
                    &json!({
                        "type": "error",
                        "id": cid,
                        "code": "invalid_request",
                        "message": other,
                    }),
                )?;
            }
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Mode 5: Disk-backed stateful snapshot parity worker
// (mirrors DiskBackedFakeSnapshotBackend in rust/tests/test_parity.py)
// ---------------------------------------------------------------------------

#[derive(Clone, Serialize, Deserialize)]
struct ParitySnap {
    content: String,
    kind: String,
    tokens: u64,
}

fn parity_tokens(content: &str) -> u64 {
    content.split_whitespace().count().max(1) as u64
}

fn parity_logits(content: &str, count: usize) -> Vec<f64> {
    let digest = Sha256::digest(content.as_bytes());
    let seed = u32::from_be_bytes([digest[0], digest[1], digest[2], digest[3]]);
    (0..count)
        .map(|i| f64::from((seed >> (i * 3)) & 0x7) * 0.5)
        .collect()
}

fn parity_last_user_content(messages: &Value) -> &str {
    messages
        .as_array()
        .and_then(|arr| {
            arr.iter()
                .rev()
                .find(|m| m.get("role").and_then(Value::as_str) == Some("user"))
        })
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
        .unwrap_or("")
}

fn append_trace(path: Option<&str>, entry: &Value) -> Result<(), String> {
    let Some(path) = path else {
        return Ok(());
    };
    let mut fh = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|err| format!("cannot open trace {path}: {err}"))?;
    serde_json::to_writer(&mut fh, entry).map_err(|err| format!("trace serialize error: {err}"))?;
    fh.write_all(b"\n").map_err(|err| err.to_string())?;
    fh.flush().map_err(|err| err.to_string())
}

fn run_parity_snapshot(args: &[String], cfg: &Value) -> Result<i32, String> {
    if let Some(rd) = arg_opt(args, "--runtime-dir")
        && !Path::new(rd).is_dir()
    {
        return Err(format!("runtime-dir is not a directory: {rd}"));
    }

    let profile = arg_opt(args, "--profile")
        .or_else(|| cfg.get("profile").and_then(Value::as_str))
        .unwrap_or("split18-30-v1")
        .to_owned();
    let full = profile == "full-v1";
    let final_block = cfg
        .get("n_layer")
        .and_then(Value::as_u64)
        .unwrap_or(if full { 42 } else { 30 });
    let n_embd = cfg
        .get("n_embd")
        .and_then(Value::as_u64)
        .unwrap_or(if full { 2560 } else { 2816 });
    let split_block = if full { None } else { Some(18u64) };
    let rider_mode = cfg
        .get("rider_mode")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let steering_mode = cfg
        .get("steering_mode")
        .and_then(Value::as_bool)
        .unwrap_or(!full);
    let perturb_steering = cfg
        .get("perturb_steering")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let fail_create = cfg
        .get("fail_create")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let trace_file = cfg
        .get("trace_file")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let stderr_hello = cfg
        .get("stderr_hello")
        .and_then(Value::as_str)
        .map(str::to_owned);

    let model_sha = required_arg(args, "--model-sha256")?.to_owned();
    let runtime_sha = required_arg(args, "--runtime-sha256")?.to_owned();
    let context_size = required_u64(args, "--context")?;
    let batch_size = required_u64(args, "--batch")?;
    let ubatch_size = required_u64(args, "--ubatch")?;
    let threads = required_u64(args, "--threads")?;
    let reference = has_flag(args, "--reference");

    let labels = ["A", "B", "C", "D"];
    let label_token_ids: [u64; 4] = [11, 12, 13, 14];
    let execution_mode = if full { "full" } else { "split18-30" };
    let final_rep = if full {
        "raw_residual_after_final_block"
    } else {
        "raw_residual_after_block_30"
    };
    let readout_source = if full { "full" } else { "final_30" };

    let hello = json!({
        "type": "hello",
        "protocol": "unridden-snapshot-v1",
        "profile": profile,
        "model_id": "local-gemma-unridden-v1",
        "model_name": "fixture",
        "model_sha256": model_sha,
        "runtime_sha256": runtime_sha,
        "labels": labels,
        "label_token_ids": label_token_ids,
        "context_size": context_size,
        "batch_size": batch_size,
        "ubatch_size": ubatch_size,
        "threads": threads,
        "n_layer": final_block,
        "n_embd": n_embd,
        "split_block": split_block,
        "reference_context": reference,
        "context_prompt_version": "unridden-gemma-context-v1",
        "generated_tokens": 0,
        "rider_mode": rider_mode,
        "early_head": "none",
        "steering_mode": steering_mode,
        "callbacks_enabled": false,
    });

    let stdin = io::stdin();
    let mut reader = BufReader::new(stdin.lock());
    let stdout = io::stdout();
    let mut out = stdout.lock();
    let start_counter_file = cfg
        .get("start_counter_file")
        .and_then(Value::as_str)
        .map(str::to_owned);
    if let Some(ref path) = start_counter_file {
        let mut fh = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(|err| format!("cannot open start_counter_file {path}: {err}"))?;
        let _ = writeln!(fh, "{}", std::process::id());
        let _ = fh.flush();
    }
    let control: Value = cfg
        .get("control_file")
        .and_then(Value::as_str)
        .and_then(|p| fs::read_to_string(p).ok())
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_else(|| json!({}));
    let fail_start = control
        .get("fail_start")
        .or_else(|| cfg.get("fail_start"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if fail_start {
        let _ = writeln!(io::stderr(), "WORKER_START_FAILED simulated startup error");
        let _ = io::stderr().flush();
        return Ok(1);
    }
    let fault = control
        .get("fault")
        .or_else(|| cfg.get("fault"))
        .and_then(Value::as_str)
        .map(str::to_owned);
    let fail_create = control
        .get("fail_create")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or(fail_create);
    let echo_file = cfg
        .get("echo_file")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let resident_file = cfg
        .get("resident_file")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let gate_entered_file = cfg
        .get("gate_entered_file")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let gate_release_file = cfg
        .get("gate_release_file")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let fixed_bytes = cfg.get("fixed_bytes").and_then(Value::as_u64);
    let save_pad_bytes = cfg
        .get("save_pad_bytes")
        .and_then(Value::as_u64)
        .map(|n| n as usize);

    let mut hello = hello;
    for src in [cfg.get("hello_override"), control.get("hello_override")] {
        if let Some(overrides) = src.and_then(Value::as_object)
            && let Some(hobj) = hello.as_object_mut()
        {
            for (k, v) in overrides {
                hobj.insert(k.clone(), v.clone());
            }
        }
    }

    if let Some(msg) = stderr_hello {
        let _ = writeln!(io::stderr(), "{msg}");
        let _ = io::stderr().flush();
    }
    write_json_line(&mut out, &hello)?;
    if fault.as_deref() == Some("block_stdin") {
        std::thread::sleep(std::time::Duration::from_secs(60));
        return Ok(0);
    }

    let mut snaps: HashMap<String, ParitySnap> = HashMap::new();
    let mut resident: HashSet<String> = HashSet::new();
    let write_resident = |resident: &HashSet<String>| {
        if let Some(ref path) = resident_file {
            let mut ids: Vec<&String> = resident.iter().collect();
            ids.sort();
            let _ = fs::write(path, json!(ids).to_string());
        }
    };
    let mut line = String::new();

    loop {
        line.clear();
        let read = reader
            .read_line(&mut line)
            .map_err(|err| format!("stdin read failed: {err}"))?;
        if read == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value =
            serde_json::from_str(trimmed).map_err(|err| format!("invalid JSON: {err}"))?;
        let op = req
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| "missing type".to_owned())?;
        let cid = req.get("id").cloned().unwrap_or(Value::Null);

        append_trace(
            trace_file.as_deref(),
            &json!({"op": op, "snapshot_id": req.get("snapshot_id").cloned().unwrap_or(Value::Null)}),
        )?;
        append_trace(echo_file.as_deref(), &req)?;

        match fault.as_deref() {
            Some("hang") => {
                std::thread::sleep(std::time::Duration::from_secs(60));
                continue;
            }
            Some("corrupt") => {
                out.write_all(b"{\n").map_err(|err| err.to_string())?;
                out.flush().map_err(|err| err.to_string())?;
                continue;
            }
            Some("bad_id") => {
                write_json_line(
                    &mut out,
                    &json!({
                        "type": "created",
                        "id": "nope",
                        "prompt_sha256": "a".repeat(64),
                        "tokens": 10,
                        "snapshots": [],
                        "readout": Value::Null,
                        "block_tokens": {"lower": 0, "upper": 0},
                        "timing_ms": {"lower": 0.0, "upper": 0.0, "total": 0.0},
                        "generated_tokens": 0,
                    }),
                )?;
                continue;
            }
            _ => {}
        }

        match op {
            "create" => {
                if let Some(ref mode) = fail_create {
                    match mode.as_str() {
                        "budget" => {
                            let _ =
                                writeln!(io::stderr(), "PREFLIGHT_FAILED prompt exceeds context");
                            let _ = io::stderr().flush();
                            write_json_line(
                                &mut out,
                                &json!({
                                    "type": "error",
                                    "id": cid,
                                    "code": "invalid_request",
                                    "reason": "budget",
                                    "message": "prompt exceeds context",
                                }),
                            )?;
                            continue;
                        }
                        "control_tokens" => {
                            write_json_line(
                                &mut out,
                                &json!({
                                    "type": "error",
                                    "id": cid,
                                    "code": "invalid_request",
                                    "reason": "control_tokens",
                                    "message": "control tokens in prompt",
                                }),
                            )?;
                            continue;
                        }
                        "execution" => {
                            let _ = writeln!(
                                io::stderr(),
                                "REQUEST_FAILED execution_error worker preflight rejected a request"
                            );
                            let _ = io::stderr().flush();
                            write_json_line(
                                &mut out,
                                &json!({
                                    "type": "error",
                                    "id": cid,
                                    "code": "execution_error",
                                    "reason": Value::Null,
                                    "message": "worker preflight rejected a request",
                                }),
                            )?;
                            continue;
                        }
                        _ => {}
                    }
                }
                let mut content = concat_messages(&req["messages"]);
                if let Some(ap) = req.get("answer_prefix").and_then(Value::as_str) {
                    content.push_str(ap);
                }
                let tokens = parity_tokens(&content);
                let kind = if req["freeze"]["kind"].as_str() == Some("context") {
                    "context"
                } else {
                    "readout"
                };
                let sha = sha256_hex(content.as_bytes());
                let cps = req["checkpoints"]
                    .as_object()
                    .ok_or_else(|| "create missing checkpoints".to_owned())?;
                let id18 = split_block
                    .and_then(|sb| cps.get(&sb.to_string()))
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                let id_final = cps
                    .get(&final_block.to_string())
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                let paired = id18.is_some() && id_final.is_some();
                let whole = split_block.is_none();

                let unit = fixed_bytes.unwrap_or(tokens);
                let mut rows = Vec::new();
                if let Some(ref s18) = id18 {
                    snaps.insert(
                        s18.clone(),
                        ParitySnap {
                            content: content.clone(),
                            kind: kind.to_owned(),
                            tokens,
                        },
                    );
                    resident.insert(s18.clone());
                    let bad_upper = if fault.as_deref() == Some("bad_created_18_upper") {
                        5
                    } else {
                        0
                    };
                    rows.push(json!({
                        "snapshot_id": s18,
                        "completed_blocks": 18,
                        "parent": Value::Null,
                        "tokens": tokens,
                        "bytes": {"lower_kv": unit, "upper_kv": bad_upper, "h18": unit, "h30": 0},
                        "kind": kind,
                        "prompt_sha256": sha,
                    }));
                }
                if let Some(ref sf) = id_final {
                    let parent = if paired { id18.clone() } else { None };
                    snaps.insert(
                        sf.clone(),
                        ParitySnap {
                            content: content.clone(),
                            kind: kind.to_owned(),
                            tokens,
                        },
                    );
                    resident.insert(sf.clone());
                    let h18_val = if fault.as_deref() == Some("bad_created_h18") {
                        unit
                    } else if paired || whole {
                        0
                    } else {
                        unit
                    };
                    rows.push(json!({
                        "snapshot_id": sf,
                        "completed_blocks": final_block,
                        "parent": parent,
                        "tokens": tokens,
                        "bytes": {
                            "lower_kv": if paired { 0 } else { unit },
                            "upper_kv": if whole { 0 } else { unit },
                            "h18": h18_val,
                            "h30": unit,
                        },
                        "kind": kind,
                        "prompt_sha256": sha,
                    }));
                }
                write_resident(&resident);
                let readout = if fault.as_deref() == Some("bad_created_readout_on_18")
                    && id_final.is_none()
                {
                    json!({
                        "label_logits": [0.0, 1.0],
                        "label_token_ids": [11, 12],
                        "allowed_label_mass": 0.5,
                        "full_vocabulary_argmax": {"token_id": 11, "logit": 2.0},
                    })
                } else if let Some(req_labels) = req
                    .get("labels")
                    .and_then(Value::as_array)
                    .filter(|a| !a.is_empty())
                    && id_final.is_some()
                {
                    let n = req_labels.len();
                    let logits = parity_logits(&content, n);
                    let max_logit = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let mut token_ids: Vec<u64> = label_token_ids[..n].to_vec();
                    if fault.as_deref() == Some("bad_created_readout_misaligned") {
                        token_ids.push(99);
                    }
                    json!({
                        "label_logits": logits,
                        "label_token_ids": token_ids,
                        "allowed_label_mass": 0.5,
                        "full_vocabulary_argmax": {
                            "token_id": label_token_ids[0],
                            "logit": max_logit + 1.0,
                        },
                    })
                } else {
                    Value::Null
                };
                write_json_line(
                    &mut out,
                    &json!({
                        "type": "created",
                        "id": cid,
                        "prompt_sha256": sha,
                        "tokens": tokens,
                        "snapshots": rows,
                        "readout": readout,
                        "block_tokens": {
                            "lower": tokens,
                            "upper": if id_final.is_some() && !whole { tokens } else { 0 },
                        },
                        "timing_ms": {"lower": 1.0, "upper": 1.0, "total": 3.0},
                        "generated_tokens": 0,
                    }),
                )?;
            }
            "promote" => {
                if !req.get("steering").is_none_or(Value::is_null) {
                    return Err("service promotion must always be unsteered".to_owned());
                }
                let sid = req["snapshot_id"]
                    .as_str()
                    .ok_or_else(|| "promote missing snapshot_id".to_owned())?;
                let new_id = req["new_id"]
                    .as_str()
                    .ok_or_else(|| "promote missing new_id".to_owned())?
                    .to_owned();
                let parent = snaps
                    .get(sid)
                    .ok_or_else(|| format!("unknown snapshot {sid}"))?
                    .clone();
                let sha = sha256_hex(parent.content.as_bytes());
                snaps.insert(new_id.clone(), parent.clone());
                resident.insert(new_id.clone());
                write_resident(&resident);
                let unit = fixed_bytes.unwrap_or(parent.tokens);
                let lower_blocks = if fault.as_deref() == Some("bad_promote_lower") {
                    5
                } else {
                    0
                };
                write_json_line(
                    &mut out,
                    &json!({
                        "type": "promoted",
                        "id": cid,
                        "snapshot": {
                            "snapshot_id": new_id,
                            "completed_blocks": final_block,
                            "parent": sid,
                            "tokens": parent.tokens,
                            "bytes": {"lower_kv": 0, "upper_kv": unit, "h18": 0, "h30": unit},
                            "kind": parent.kind,
                            "prompt_sha256": sha,
                        },
                        "block_tokens": {"lower": lower_blocks, "upper": parent.tokens},
                        "timing_ms": {"upper": 1.0, "total": 2.0},
                        "generated_tokens": 0,
                    }),
                )?;
            }
            "evaluate" => {
                let sid = req["snapshot_id"]
                    .as_str()
                    .ok_or_else(|| "evaluate missing snapshot_id".to_owned())?;
                let questions = req["questions"]
                    .as_array()
                    .ok_or_else(|| "evaluate missing questions".to_owned())?;
                if questions
                    .first()
                    .and_then(|q| q.get("id"))
                    .and_then(Value::as_str)
                    == Some("crash")
                {
                    let _ = writeln!(io::stderr(), "WORKER_FAILED simulated snapshot crash");
                    let _ = io::stderr().flush();
                    return Ok(1);
                }
                if fault.as_deref() == Some("eval_execution_error") {
                    write_json_line(
                        &mut out,
                        &json!({
                            "type": "error",
                            "id": cid,
                            "code": "execution_error",
                            "reason": Value::Null,
                            "message": "simulated execution error",
                        }),
                    )?;
                    continue;
                }
                let parent = snaps
                    .get(sid)
                    .ok_or_else(|| format!("unknown snapshot {sid}"))?
                    .clone();
                if fault.as_deref() == Some("eval_followup_unsupported") && parent.kind == "readout"
                {
                    write_json_line(
                        &mut out,
                        &json!({
                            "type": "error",
                            "id": cid,
                            "code": "followup_unsupported",
                            "reason": Value::Null,
                            "message": "cannot continue readout snapshot",
                        }),
                    )?;
                    continue;
                }
                if let (Some(entered), Some(release)) = (&gate_entered_file, &gate_release_file) {
                    let _ = fs::write(entered, b"entered\n");
                    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
                    while !Path::new(release).exists() && std::time::Instant::now() < deadline {
                        std::thread::sleep(std::time::Duration::from_millis(10));
                    }
                }
                let steering_alpha = req
                    .get("steering")
                    .and_then(Value::as_object)
                    .and_then(|s| s.get("alpha"))
                    .and_then(Value::as_f64);
                let mut rows = Vec::with_capacity(questions.len());
                for q in questions {
                    let q_id = q["id"]
                        .as_str()
                        .ok_or_else(|| "question missing id".to_owned())?;
                    let mut content = concat_messages(&q["messages"]);
                    if let Some(ap) = q.get("answer_prefix").and_then(Value::as_str) {
                        content.push_str(ap);
                    }
                    let suffix = parity_tokens(parity_last_user_content(&q["messages"]));
                    let reused = parent.tokens;
                    let n = q["labels"]
                        .as_array()
                        .map(Vec::len)
                        .ok_or_else(|| "question missing labels".to_owned())?;
                    let mut logits = parity_logits(&content, n);
                    if perturb_steering
                        && let Some(alpha) = steering_alpha
                        && !logits.is_empty()
                    {
                        logits[0] += alpha * 0.5;
                    }
                    let max_logit = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let sha = sha256_hex(content.as_bytes());
                    let child = if let Some(child_id) = q.get("save_as").and_then(Value::as_str) {
                        snaps.insert(
                            child_id.to_owned(),
                            ParitySnap {
                                content: content.clone(),
                                kind: "readout".to_owned(),
                                tokens: reused + suffix,
                            },
                        );
                        resident.insert(child_id.to_owned());
                        let (child_upper, child_h30) = match fixed_bytes {
                            Some(unit) => (unit, unit),
                            None => (suffix, reused + suffix),
                        };
                        json!({
                            "snapshot_id": child_id,
                            "completed_blocks": final_block,
                            "parent": sid,
                            "tokens": reused + suffix,
                            "bytes": {"lower_kv": 0, "upper_kv": child_upper, "h18": 0, "h30": child_h30},
                            "kind": "readout",
                            "prompt_sha256": sha,
                        })
                    } else {
                        Value::Null
                    };
                    let reported_parent = if q_id == "wrong-parent" {
                        "different"
                    } else {
                        sid
                    };
                    let reported_suffix = if fault.as_deref() == Some("bad_branch_suffix") {
                        suffix + 1
                    } else {
                        suffix
                    };
                    let reported_restored_bytes =
                        if fault.as_deref() == Some("bad_branch_resident_bytes") {
                            10
                        } else {
                            0
                        };
                    rows.push(json!({
                        "id": q_id,
                        "label_logits": logits,
                        "label_token_ids": &label_token_ids[..n],
                        "allowed_label_mass": 0.5,
                        "full_vocabulary_argmax": {
                            "token_id": label_token_ids[0],
                            "logit": max_logit + 1.0,
                        },
                        "prompt_sha256": sha,
                        "prompt_tokens": reused + suffix,
                        "processed_tokens": suffix,
                        "reused_tokens": reused,
                        "cache_cleared": false,
                        "evaluation_mode": "sequential",
                        "batch_sequences": 1,
                        "timing_ms": 1.0,
                        "snapshot": {
                            "parent": reported_parent,
                            "suffix_tokens": reported_suffix,
                            "block_tokens": {"lower": suffix, "upper": suffix},
                            "restore": "resident",
                            "restored_bytes": reported_restored_bytes,
                            "restore_ms": 0.0,
                            "inference_ms": 1.0,
                            "readout_source": readout_source,
                            "child": child,
                        },
                    }));
                }
                write_resident(&resident);
                write_json_line(
                    &mut out,
                    &json!({
                        "type": "result",
                        "id": cid,
                        "model_sha256": model_sha,
                        "runtime_sha256": runtime_sha,
                        "generated_tokens": 0,
                        "callbacks_enabled": false,
                        "execution_mode": execution_mode,
                        "questions": rows,
                    }),
                )?;
            }
            "state_eval" => {
                let sid = req["snapshot_id"]
                    .as_str()
                    .ok_or_else(|| "state_eval missing snapshot_id".to_owned())?;
                let parent = snaps
                    .get(sid)
                    .ok_or_else(|| format!("unknown snapshot {sid}"))?
                    .clone();
                let mut content = concat_messages(&req["messages"]);
                if let Some(ap) = req.get("answer_prefix").and_then(Value::as_str) {
                    content.push_str(ap);
                }
                let suffix = parity_tokens(parity_last_user_content(&req["messages"]));
                let reused = parent.tokens;
                let sha = sha256_hex(content.as_bytes());
                let exports: Vec<&str> = req["export"]
                    .as_array()
                    .map(|a| a.iter().filter_map(Value::as_str).collect())
                    .unwrap_or_default();
                let top_n = req["top_logits"].as_u64().unwrap_or(0) as usize;
                let mut vectors = Map::new();
                if exports.contains(&"last_residual") {
                    vectors.insert(
                        "last_residual".into(),
                        json!({
                            "dtype": "f32",
                            "byte_order": "little",
                            "shape": [3],
                            "representation": final_rep,
                            "base64": encode_f32_b64(&[1.0_f32, 2.0, 3.0]),
                        }),
                    );
                }
                if exports.contains(&"last_normalized") {
                    vectors.insert(
                        "last_normalized".into(),
                        json!({
                            "dtype": "f32",
                            "byte_order": "little",
                            "shape": [2],
                            "representation": "post_final_norm_head_input",
                            "base64": encode_f32_b64(&[0.5_f32, 0.5]),
                        }),
                    );
                }
                let tops: Vec<Value> = if exports.contains(&"top_logits") {
                    (0..top_n)
                        .map(|i| json!({"token_id": i, "logit": i as f64}))
                        .collect()
                } else {
                    Vec::new()
                };
                let child = if let Some(child_id) = req.get("save_as").and_then(Value::as_str) {
                    snaps.insert(
                        child_id.to_owned(),
                        ParitySnap {
                            content: content.clone(),
                            kind: "readout".to_owned(),
                            tokens: reused + suffix,
                        },
                    );
                    resident.insert(child_id.to_owned());
                    let (child_upper, child_h30) = match fixed_bytes {
                        Some(unit) => (unit, unit),
                        None => (suffix, reused + suffix),
                    };
                    json!({
                        "snapshot_id": child_id,
                        "completed_blocks": final_block,
                        "parent": sid,
                        "tokens": reused + suffix,
                        "bytes": {"lower_kv": 0, "upper_kv": child_upper, "h18": 0, "h30": child_h30},
                        "kind": "readout",
                        "prompt_sha256": sha,
                    })
                } else {
                    Value::Null
                };
                write_resident(&resident);
                write_json_line(
                    &mut out,
                    &json!({
                        "type": "state",
                        "id": cid,
                        "parent": sid,
                        "suffix_tokens": suffix,
                        "prompt_sha256": sha,
                        "prompt_tokens": reused + suffix,
                        "block_tokens": {"lower": suffix, "upper": suffix},
                        "restore": "resident",
                        "restored_bytes": 0,
                        "restore_ms": 0.0,
                        "inference_ms": 1.0,
                        "timing_ms": 1.0,
                        "vectors": Value::Object(vectors),
                        "top_logits": tops,
                        "child": child,
                        "generated_tokens": 0,
                    }),
                )?;
            }
            "ride" => {
                let sid = req["snapshot_id"]
                    .as_str()
                    .ok_or_else(|| "ride missing snapshot_id".to_owned())?;
                let parent = snaps
                    .get(sid)
                    .ok_or_else(|| format!("unknown snapshot {sid}"))?
                    .clone();
                let mut content = concat_messages(&req["messages"]);
                if let Some(ap) = req.get("answer_prefix").and_then(Value::as_str) {
                    content.push_str(ap);
                }
                let suffix = parity_tokens(parity_last_user_content(&req["messages"]));
                let reused = parent.tokens;
                let max_tokens = req["max_tokens"].as_u64().unwrap_or(1);
                let top_n = req["top_logits"].as_u64().unwrap_or(0) as usize;
                let token_ids: Vec<u64> = (100..100 + max_tokens).collect();
                let text = token_ids
                    .iter()
                    .map(u64::to_string)
                    .collect::<Vec<_>>()
                    .join(" ");
                let steps: Vec<Value> = if top_n > 0 {
                    token_ids
                        .iter()
                        .map(|&tok| {
                            json!({
                                "token_id": tok,
                                "top_logits": [{"token_id": tok, "logit": 1.0}],
                            })
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                let btok = suffix + max_tokens.saturating_sub(1);
                write_json_line(
                    &mut out,
                    &json!({
                        "type": "ride_result",
                        "id": cid,
                        "mode": "snapshot",
                        "execution_mode": execution_mode,
                        "text": text,
                        "token_ids": token_ids,
                        "stop_reason": "max_tokens",
                        "prompt_sha256": sha256_hex(content.as_bytes()),
                        "prompt_tokens": reused + suffix,
                        "reused_tokens": reused,
                        "prefilled_tokens": suffix,
                        "generated_tokens": max_tokens,
                        "block_tokens": {"lower": btok, "upper": btok},
                        "restore": "resident",
                        "restored_bytes": 0,
                        "timing_ms": {
                            "restore": 0.0,
                            "time_to_first_token": 1.0,
                            "decode": 2.0,
                            "total": 3.0,
                        },
                        "decode_tokens_per_second": 100.0,
                        "steps": steps,
                    }),
                )?;
            }
            "vectors" => {
                let sid = req["snapshot_id"]
                    .as_str()
                    .ok_or_else(|| "vectors missing snapshot_id".to_owned())?;
                let which = req["which"]
                    .as_str()
                    .ok_or_else(|| "vectors missing which".to_owned())?;
                let row_begin = req["row_begin"].as_u64().unwrap_or(0);
                let row_end = req["row_end"].as_u64().unwrap_or(0);
                let returned = row_end.saturating_sub(row_begin) as usize;
                let rep = if fault.as_deref() == Some("bad_vector_rep") {
                    "post_final_norm_head_input"
                } else {
                    match which {
                        "h18" => "raw_residual_after_block_18",
                        "h30" => final_rep,
                        "last_normalized" => "post_final_norm_head_input",
                        other => return Err(format!("unknown vector slot {other:?}")),
                    }
                };
                let vals: Vec<f32> = (0..returned * 2).map(|i| i as f32).collect();
                let shape = if fault.as_deref() == Some("bad_vector_len") {
                    json!([returned, 3])
                } else {
                    json!([returned, 2])
                };
                write_json_line(
                    &mut out,
                    &json!({
                        "type": "vectors",
                        "id": cid,
                        "snapshot_id": sid,
                        "which": which,
                        "rows": row_end,
                        "row_begin": row_begin,
                        "row_end": row_end,
                        "tensor": {
                            "dtype": "f32",
                            "byte_order": "little",
                            "shape": shape,
                            "representation": rep,
                            "base64": encode_f32_b64(&vals),
                        },
                    }),
                )?;
            }
            "save" => {
                let sid = req["snapshot_id"]
                    .as_str()
                    .ok_or_else(|| "save missing snapshot_id".to_owned())?;
                let dir = Path::new(
                    req["directory"]
                        .as_str()
                        .ok_or_else(|| "save missing directory".to_owned())?,
                );
                if !dir.is_absolute() {
                    return Err("save directory must be absolute".to_owned());
                }
                let snap = snaps
                    .get(sid)
                    .ok_or_else(|| format!("unknown snapshot {sid}"))?;
                let mut payload = serde_json::to_vec(snap).map_err(|err| err.to_string())?;
                if let Some(target_len) = save_pad_bytes
                    && payload.len() < target_len
                {
                    payload.resize(target_len, b' ');
                }
                fs::write(dir.join("state.json"), &payload).map_err(|err| err.to_string())?;
                let reported_name = if fault.as_deref() == Some("bad_save_name") {
                    "../escape"
                } else {
                    "state.json"
                };
                write_json_line(
                    &mut out,
                    &json!({
                        "type": "saved",
                        "id": cid,
                        "snapshot_id": sid,
                        "files": {
                            reported_name: {
                                "bytes": payload.len(),
                                "sha256": sha256_hex(&payload),
                            }
                        },
                    }),
                )?;
            }
            "load" => {
                let sid = req["snapshot_id"]
                    .as_str()
                    .ok_or_else(|| "load missing snapshot_id".to_owned())?
                    .to_owned();
                let dir = Path::new(
                    req["directory"]
                        .as_str()
                        .ok_or_else(|| "load missing directory".to_owned())?,
                );
                if !dir.is_absolute() {
                    return Err("load directory must be absolute".to_owned());
                }
                let payload = fs::read(dir.join("state.json")).map_err(|err| err.to_string())?;
                let expected = req["files"]["state.json"].as_str().unwrap_or("");
                if sha256_hex(&payload) != expected {
                    write_json_line(
                        &mut out,
                        &json!({
                            "type": "error",
                            "id": cid,
                            "code": "integrity_error",
                            "reason": Value::Null,
                            "message": "checksum mismatch",
                        }),
                    )?;
                    continue;
                }
                let snap: ParitySnap =
                    serde_json::from_slice(&payload).map_err(|err| err.to_string())?;
                snaps.insert(sid.clone(), snap);
                resident.insert(sid.clone());
                write_resident(&resident);
                let manifest: Value = serde_json::from_slice(
                    &fs::read(dir.join("manifest.json")).map_err(|err| err.to_string())?,
                )
                .map_err(|err| err.to_string())?;
                write_json_line(
                    &mut out,
                    &json!({
                        "type": "loaded",
                        "id": cid,
                        "snapshot_id": sid,
                        "completed_blocks": manifest["completed_blocks"],
                        "kind": manifest["boundary"],
                        "tokens": manifest["tokens"],
                        "parent": manifest["parent"],
                        "prompt_sha256": manifest["prompt_sha256"],
                        "bytes": {"lower_kv": 0, "h18": 0, "upper_kv": 0, "h30": 0},
                    }),
                )?;
            }
            "drop" => {
                let sid = req["snapshot_id"]
                    .as_str()
                    .ok_or_else(|| "drop missing snapshot_id".to_owned())?;
                resident.remove(sid);
                write_resident(&resident);
                write_json_line(
                    &mut out,
                    &json!({
                        "type": "dropped",
                        "id": cid,
                        "snapshot_id": sid,
                        "freed_bytes": 10,
                    }),
                )?;
            }
            other => {
                write_json_line(
                    &mut out,
                    &json!({
                        "type": "error",
                        "id": cid,
                        "code": "invalid_request",
                        "message": other,
                    }),
                )?;
            }
        }
    }

    Ok(0)
}

fn run_snapshot(args: &[String]) -> Result<i32, String> {
    let model_path = required_arg(args, "--model")?;
    let raw = fs::read_to_string(model_path)
        .map_err(|err| format!("cannot read model config {model_path}: {err}"))?;
    let trimmed = raw.trim();
    if !trimmed.starts_with('{') {
        return run_parity_snapshot(args, &json!({}));
    }
    let cfg: Value =
        serde_json::from_str(trimmed).map_err(|err| format!("invalid snapshot config: {err}"))?;
    match cfg.get("mode").and_then(Value::as_str).unwrap_or("qualify") {
        "bench" => run_bench_snapshot(args, &cfg).map(|()| 0),
        "qualify" => run_qualify_snapshot(args, &cfg).map(|()| 0),
        "tuned-hello" => run_tuned_hello(args).map(|()| 0),
        "deliberation" => run_deliberation_snapshot(args).map(|()| 0),
        "parity" => run_parity_snapshot(args, &cfg),
        other => Err(format!("unknown snapshot fixture mode {other:?}")),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if has_flag(&args, "--max-questions") {
        let code = sidepull::fake_worker::run_v1_from_args(&args);
        return ExitCode::from(u8::try_from(code).unwrap_or(1));
    }
    match run_snapshot(&args) {
        Ok(code) => ExitCode::from(u8::try_from(code).unwrap_or(1)),
        Err(err) => {
            let _ = writeln!(io::stderr(), "fixture worker error: {err}");
            ExitCode::from(1)
        }
    }
}
