#![forbid(unsafe_code)]
#![recursion_limit = "256"]
pub mod bench;
#[cfg(feature = "fetch")]
pub mod build_base;
#[cfg(feature = "fetch")]
pub mod build_worker;
#[cfg(feature = "fetch")]
pub mod bundle;
#[cfg(feature = "fetch")]
pub mod cache;
mod calibration;
pub mod changelog;
pub mod compare;
pub mod competitors;
mod compiler;
mod error;
pub mod evidence;
#[doc(hidden)]
pub mod fake_worker;
#[cfg(feature = "fetch")]
pub mod fetch;
pub mod gate;
#[cfg(feature = "server")]
mod gateway;
#[cfg(feature = "server")]
pub mod harness;
#[cfg(feature = "server")]
mod http;
mod mapping;
mod native;
#[cfg(feature = "server")]
mod request_body;
pub mod research;
pub mod semif;
#[cfg(feature = "server")]
pub mod server;
pub mod snapshots;
pub mod tetris;
pub mod upgrade;
#[cfg(feature = "server")]
pub mod validate;
mod worker_names;

pub use compiler::{GLIMMER_PROMPT_VERSION, PREPARED_VERSION, PROMPT_VERSION};
pub use error::{Error, Result};
#[cfg(feature = "server")]
pub use gateway::gateway_router;
#[cfg(feature = "server")]
pub use harness::{
    ConfigError, GatewayArgs, GatewayHost, HarnessConfig, HarnessError, HarnessService,
    SnapshotPolicy, harness_router, run_gateway, start_cleanup_task,
};
#[cfg(feature = "server")]
pub use http::{router, snapshot_router};
pub use native::{NativeConfig, PreparedAdapter};

use calibration::Calibration;
use compiler::*;
use error::*;
use mapping::*;
use native::{Worker, hash, strict};
use serde_json::{Value, json};
use std::sync::atomic::{AtomicBool, Ordering};
use tokio::sync::{Mutex, MutexGuard};
use uuid::Uuid;

pub const CAPABILITY: &str = "rubric-prefix-v1";
pub const GEMMA: &str = "local-gemma-unridden-v1";
pub const GLIMMER: &str = "local-muse-glimmer-unridden-v1";
pub const QWEN4: &str = "local-qwen4-unridden-v1";

#[derive(Default, Clone, Copy, Debug)]
pub struct Options {
    pub diagnostics: bool,
    pub probe: bool,
}

pub struct PreparedDecision {
    generation: Uuid,
    identity: String,
    question: Question,
    header: String,
    adapter_sha256: Option<String>,
    valid: AtomicBool,
}

impl PreparedDecision {
    pub fn identity(&self) -> &str {
        &self.identity
    }

    pub fn rubric_sha256(&self) -> String {
        hash(&self.header)
    }

    pub fn adapter_sha256(&self) -> Option<&str> {
        self.adapter_sha256.as_deref()
    }
}

struct Session {
    worker: Worker,
    resident: Option<(String, u64)>,
}

#[derive(Clone, Copy)]
enum Evaluation<'a> {
    Ordinary,
    Prepared(&'a PreparedDecision),
    FirstTrue,
}

impl<'a> Evaluation<'a> {
    fn handle(self) -> Option<&'a PreparedDecision> {
        match self {
            Self::Prepared(handle) => Some(handle),
            _ => None,
        }
    }
}

pub struct Engine {
    config: NativeConfig,
    profile: Value,
    session: Mutex<Option<Session>>,
    generation: Uuid,
    calibration: Option<Calibration>,
    fingerprint: String,
}

impl Engine {
    pub async fn start(config: NativeConfig) -> Result<Self> {
        Self::open(config, None).await
    }

    pub async fn start_with_adapter(
        config: NativeConfig,
        adapter: PreparedAdapter,
    ) -> Result<Self> {
        Self::open(config, Some(adapter)).await
    }

    async fn open(config: NativeConfig, adapter: Option<PreparedAdapter>) -> Result<Self> {
        let calibration = Calibration::load(&config)?;
        let (worker, mut p) = tokio::time::timeout(
            config.startup_timeout,
            Worker::launch(&config, None, &[], adapter.as_ref()),
        )
        .await
        .map_err(|_| timeout())??;
        strict(
            &p,
            "type protocol_version model_id model_name model_sha256 runtime_sha256 labels label_token_ids context_size batch_size ubatch_size threads max_questions batched_mode batched_context generated_tokens callbacks_enabled execution_mode prepared_capability prompt_version first_true prepared_adapter",
        )?;
        let labels = alphabet(&p)?;
        check(
            p.get("prepared_adapter") == adapter.as_ref().map(PreparedAdapter::profile).as_ref()
                && adapter.as_ref().is_none_or(|a| {
                    p["prepared_capability"] == CAPABILITY
                        && p["prompt_version"] == GLIMMER_PROMPT_VERSION
                        && labels.len() >= a.label_count
                }),
        )?;
        check(
            p["type"] == "hello"
                && p["protocol_version"] == 3
                && matches!(p["model_id"].as_str(), Some(GEMMA | GLIMMER | QWEN4))
                && p["model_name"].is_string()
                && p["max_questions"] == config.max_questions
                && p["batched_mode"] == config.batched
                && p["batched_context"]
                    == if config.batched {
                        config.batched_context
                    } else {
                        0
                    }
                && p["execution_mode"] == "full"
                && p["generated_tokens"] == 0
                && p["callbacks_enabled"] == false
                && (p.get("first_true").is_none() || (p["first_true"] == true && !config.batched))
                && (p.get("prompt_version").is_none()
                    || (p["model_id"] == GLIMMER && p["prompt_version"] == GLIMMER_PROMPT_VERSION))
                && (p.get("prepared_capability").is_none()
                    || (p["prepared_capability"] == CAPABILITY
                        && p["model_id"] == GLIMMER
                        && !config.batched)),
        )?;
        p["llama_revision"] = json!(worker.revision);
        p["tested_revision"] = json!(worker.tested);
        if let Some(cal) = &calibration {
            cal.bind(&p)?;
        }
        let fingerprint = worker.fingerprint.clone();
        Ok(Self {
            profile: p,
            config,
            generation: Uuid::new_v4(),
            session: Mutex::new(Some(Session {
                worker,
                resident: None,
            })),
            calibration,
            fingerprint,
        })
    }

    pub fn profile(&self) -> &Value {
        &self.profile
    }

    pub fn prompt_version(&self) -> &str {
        self.profile["prompt_version"]
            .as_str()
            .unwrap_or(PROMPT_VERSION)
    }

    pub async fn worker_pid(&self) -> Option<u32> {
        self.session
            .lock()
            .await
            .as_ref()
            .and_then(|s| s.worker.pid())
    }

    pub fn health(&self) -> Result<Value> {
        if let Ok(mut slot) = self.session.try_lock()
            && !slot.as_mut().is_some_and(|s| s.worker.alive())
        {
            return Err(unavailable());
        }
        Ok(json!({"status": "ok", "model": self.profile["model_id"]}))
    }

    pub async fn close(&self) {
        if let Some(s) = self.session.lock().await.take() {
            s.worker.stop().await
        }
    }

    pub fn models(&self) -> Value {
        let p = &self.profile;
        let cal = self.calibration.as_ref();
        json!({
            "models": [{
                "id": p["model_id"],
                "limits": {
                    "protocol_choice_options": 255,
                    "backend_options": p["labels"].as_array().unwrap().len(),
                    "score_levels": 10,
                    "context_tokens": p["context_size"],
                    "questions": p["max_questions"],
                    "request_bytes": self.config.max_request_bytes,
                    "concurrency": 1
                },
                "capabilities": {
                    "primitives": ["choice", "score", "noul"],
                    "execution": "full_only",
                    "generation": false,
                    "confidence": "max_probability_v1",
                    "score": "zero_based_expected_value",
                    "probabilities": "conditional_on_allowed_single_token_labels",
                    "calibrated_confidence": cal.map(|_|calibration::FORMULA),
                    "escalation_gate": cal.is_some(),
                    "permutation_probe": cal.is_some()
                },
                "calibration": cal.map(Calibration::binding),
                "runtime": {
                    "context": p["context_size"],
                    "batch": p["batch_size"],
                    "ubatch": p["ubatch_size"],
                    "threads": p["threads"],
                    "batched": p["batched_mode"],
                    "batched_context": p["batched_context"],
                    "generated_tokens": 0,
                    "callbacks_enabled": false,
                    "llama_revision": p["llama_revision"],
                    "tested_revision": p["tested_revision"]
                }
            }]
        })
    }

    pub fn prepared_capability(&self) -> Option<&'static str> {
        (self.profile["prepared_capability"] == CAPABILITY
            && self.calibration.is_none()
            && self.config.share_prefix
            && self.health().is_ok())
        .then_some(CAPABILITY)
    }

    pub fn prepare(&self, owner: &str, question: Value) -> Result<PreparedDecision> {
        self.prepare_inner(owner, question, false)
    }

    pub fn prepare_adapted(&self, owner: &str, question: Value) -> Result<PreparedDecision> {
        self.prepare_inner(owner, question, true)
    }

    fn prepare_inner(
        &self,
        owner: &str,
        question: Value,
        adapted: bool,
    ) -> Result<PreparedDecision> {
        if owner.is_empty() {
            return Err(invalid("owner"));
        }
        if self.prepared_capability().is_none() {
            return Err(capability("prepared rubric is unavailable"));
        }
        self.bounds(&question)?;
        let q = Question::parse("", &question, alphabet(&self.profile)?, "question")?;
        let header = q.rubric();
        let adapter_sha256 = if adapted {
            let a = &self.profile["prepared_adapter"];
            if a["rubric_sha256"] != hash(&header) || a["label_count"] != q.labels.len() {
                return Err(capability("no adapter for this prepared rubric"));
            }
            Some(a["sha256"].as_str().ok_or_else(internal)?.to_owned())
        } else {
            None
        };
        let identity = hash(
            json!([
                CAPABILITY,
                PREPARED_VERSION,
                owner,
                self.generation.to_string(),
                Uuid::new_v4().to_string(),
                self.profile,
                self.fingerprint,
                question,
                adapter_sha256,
                header
            ])
            .to_string(),
        );
        Ok(PreparedDecision {
            identity,
            generation: self.generation,
            question: q,
            header,
            adapter_sha256,
            valid: AtomicBool::new(true),
        })
    }

    fn slot(&self) -> Result<MutexGuard<'_, Option<Session>>> {
        self.session
            .try_lock()
            .map_err(|_| Error::new(429, "busy", "the model is serving another request"))
    }

    fn validate(&self, h: &PreparedDecision) -> Result<()> {
        if self.generation != h.generation || !h.valid.load(Ordering::Acquire) {
            Err(Error::new(
                409,
                "stale_prepared",
                "prepared handle is invalid",
            ))
        } else {
            Ok(())
        }
    }

    pub async fn invalidate(&self, h: &PreparedDecision) -> Result<()> {
        let mut slot = self.slot()?;
        self.validate(h)?;
        let mut s = slot.take().ok_or_else(unavailable)?;
        h.valid.store(false, Ordering::Release);
        if s.resident.as_ref().is_some_and(|(id, _)| *id == h.identity) {
            let r = s
                .worker
                .call(json!({"type": "invalidate", "prepared_id": h.identity}))
                .await?;
            strict(&r, "type id prepared_id")?;
            check(r["type"] == "invalidated" && r["prepared_id"] == h.identity)?;
            s.resident = None;
        }
        *slot = Some(s);
        Ok(())
    }

    fn bounds(&self, v: &Value) -> Result<()> {
        if v.to_string().len() > self.config.max_request_bytes {
            Err(too_large())
        } else {
            Ok(())
        }
    }

    pub async fn decide_prepared(
        &self,
        h: &PreparedDecision,
        id: &str,
        state: Value,
        options: Options,
    ) -> Result<Value> {
        if id.is_empty() {
            return Err(invalid("body.questions"));
        }
        self.bounds(&state)?;
        if id.len() > self.config.max_request_bytes {
            return Err(too_large());
        }
        let state = render(&state, "body.state", false)?;
        let mut q = h.question.clone();
        q.id = id.to_owned();
        self.run(&[q], &state, options, Evaluation::Prepared(h))
            .await
    }

    pub async fn decide(&self, request: Value, options: Options) -> Result<Value> {
        let (state, qs) = self.compile(&request)?;
        self.run(&qs, &state, options, Evaluation::Ordinary).await
    }

    fn compile(&self, request: &Value) -> Result<(String, Vec<Question>)> {
        self.bounds(request)?;
        let (state, qs) = decision(request, alphabet(&self.profile)?, self.config.max_questions)?;
        if let Some(model) = request.get("model")
            && model != &self.profile["model_id"]
        {
            return Err(unknown());
        }
        Ok((state, qs))
    }

    async fn run(
        &self,
        qs: &[Question],
        state: &str,
        options: Options,
        evaluation: Evaluation<'_>,
    ) -> Result<Value> {
        if options.probe && !options.diagnostics {
            return Err(Error::new(
                422,
                "invalid_request",
                "probe=true requires diagnostics=true",
            )
            .at("probe"));
        }
        if options.probe && self.calibration.is_none() {
            return Err(
                capability("probe=true needs a calibration table loaded on the server").at("probe"),
            );
        }
        let mut slot = self.slot()?;
        if let Some(handle) = evaluation.handle() {
            self.validate(handle)?
        }
        let mut s = slot.take().ok_or_else(unavailable)?;
        let outcome = self.evaluate(&mut s, qs, state, options, evaluation).await;
        if !outcome.as_ref().is_err_and(|e| e.fatal) {
            *slot = Some(s)
        } else {
            s.worker.stop().await
        }
        outcome
    }

    async fn evaluate(
        &self,
        s: &mut Session,
        qs: &[Question],
        state: &str,
        options: Options,
        evaluation: Evaluation<'_>,
    ) -> Result<Value> {
        let (mut body, raw) = self
            .pass(s, qs, state, options.diagnostics, evaluation)
            .await?;
        if options.diagnostics
            && let Some(cal) = &self.calibration
        {
            let mut probes = vec![];
            for (i, (q, row)) in qs.iter().zip(&raw).enumerate() {
                let d = &mut body["diagnostics"][&q.id];
                if cal.annotate(q, row, d)? && options.probe {
                    probes.push((i, q.reversed()?))
                }
            }
            if !probes.is_empty() {
                let (indices, reversed): (Vec<_>, Vec<_>) = probes.into_iter().unzip();
                let (probe, rows) = self
                    .pass(s, &reversed, state, true, Evaluation::Ordinary)
                    .await?;
                body["usage"]["input_tokens"] = json!(
                    body["usage"]["input_tokens"]
                        .as_u64()
                        .unwrap()
                        .checked_add(probe["usage"]["input_tokens"].as_u64().unwrap())
                        .ok_or_else(internal)?
                );
                for ((i, row), rev) in indices.into_iter().zip(&rows).zip(&reversed) {
                    let q = &qs[i];
                    cal.probe(q, &raw[i], rev, row, &mut body["diagnostics"][&q.id])?;
                }
            }
        }
        Ok(body)
    }

    async fn pass(
        &self,
        s: &mut Session,
        qs: &[Question],
        state: &str,
        diagnostics: bool,
        evaluation: Evaluation<'_>,
    ) -> Result<(Value, Vec<Raw>)> {
        let h = evaluation.handle();
        let first_true = matches!(evaluation, Evaluation::FirstTrue);
        let rows: Vec<_> = qs
            .iter()
            .map(|q| {
                q.payload(
                    state,
                    self.config.share_prefix,
                    h.map(|a| a.header.as_str()),
                    self.prompt_version(),
                )
            })
            .collect();
        let mut req =
            json!({"type": if first_true { "first_true" } else { "evaluate" }, "questions": rows});
        if let Some(handle) = h {
            req["prepared_id"] = json!(handle.identity);
            if let Some(pin) = handle.adapter_sha256() {
                req["adapter_sha256"] = json!(pin);
            }
        }
        let req_adapter = req.get("adapter_sha256").cloned();
        let r = s.worker.call(req).await?;
        strict(
            &r,
            "type id model_sha256 runtime_sha256 generated_tokens callbacks_enabled execution_mode batched_fallback questions prepared_id prefix_tokens adapter_sha256",
        )?;
        let p = &self.profile;
        check(
            r["type"] == "result"
                && r.get("adapter_sha256") == req_adapter.as_ref()
                && r["model_sha256"] == p["model_sha256"]
                && r["runtime_sha256"] == p["runtime_sha256"]
                && r["generated_tokens"] == 0
                && r["callbacks_enabled"] == false
                && r["execution_mode"] == "full",
        )?;
        let fallback = r.get("batched_fallback").ok_or_else(internal)?;
        check(fallback.is_null() || self.config.batched && fallback == "context")?;
        let batch = self.config.batched && fallback.is_null();
        let mode = if batch { "batched" } else { "sequential" };
        check(
            r["questions"]
                .as_array()
                .is_some_and(|rows| rows.iter().all(Value::is_object)),
        )?;
        let raw: Vec<Raw> =
            serde_json::from_value(r["questions"].clone()).map_err(|_| internal())?;
        check(!raw.is_empty() && (raw.len() == qs.len() || first_true && raw.len() < qs.len()))?;
        let first = &raw[0];
        if let Some(handle) = h {
            let n = r["prefix_tokens"].as_u64().ok_or_else(internal)?;
            check(
                r["prepared_id"] == handle.identity
                    && n < first.prompt_tokens
                    && (first.reused_tokens == 0
                        || first.reused_tokens == n
                            && s.resident
                                .as_ref()
                                .is_some_and(|(id, len)| *id == handle.identity && *len == n)),
            )?;
            s.resident = (n > 0).then(|| (handle.identity.clone(), n));
        } else {
            check(
                first.reused_tokens == 0
                    && r.get("prepared_id").is_none()
                    && r.get("prefix_tokens").is_none(),
            )?;
            s.resident = None;
        }
        let mut body =
            json!({"model": p["model_id"], "answers": {}, "usage": {"output_tokens": 0}});
        let mut tokens = 0u64;
        for (index, (q, row)) in qs.iter().zip(&raw).enumerate() {
            check(
                row.evaluation_mode == mode
                    && row.batch_sequences == if batch { qs.len() } else { 1 }
                    && (h.is_some()
                        || self.prompt_version() != GLIMMER_PROMPT_VERSION
                        || row.reused_tokens == 0
                        || row.reused_tokens >= 128
                            && row
                                .reused_tokens
                                .is_multiple_of(self.config.batch_size as u64))
                    && (self.config.share_prefix || row.reused_tokens == 0),
            )?;
            let answer = row.answer(q, p)?;
            if first_true {
                let hit = evidence::positive(answer["noul"].as_f64().ok_or_else(internal)?);
                let must_stop = hit || index + 1 == qs.len();
                check(must_stop == (index + 1 == raw.len()))?;
            }
            body["answers"][&q.id] = answer;
            tokens = tokens
                .checked_add(row.processed_tokens)
                .ok_or_else(internal)?;
            if diagnostics {
                body["diagnostics"][&q.id] = row.diagnostics(
                    q,
                    p,
                    if h.is_some() {
                        PREPARED_VERSION
                    } else {
                        self.prompt_version()
                    },
                );
                if let Some(pin) = &req_adapter {
                    body["diagnostics"][&q.id]["adapter_sha256"] = pin.clone();
                }
            }
        }
        body["usage"]["input_tokens"] = json!(tokens);
        if self.config.batched {
            body["evaluation"] = json!({"mode": mode});
            if !fallback.is_null() {
                body["evaluation"]["fallback"] = fallback.clone();
            }
        }
        Ok((body, raw))
    }
}
