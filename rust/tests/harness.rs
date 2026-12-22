//! Offline integration tests for the standalone HTTP/UDS gateway (`sidepull::harness`).

mod support;

use axum::{
    Json, Router,
    body::Bytes,
    extract::{Path, State},
    http::{HeaderMap, HeaderValue, Method, Request as HttpRequest, StatusCode, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use http_body_util::{BodyExt, Full};
use hyper::client::conn::http1;
use hyper_util::rt::TokioIo;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use sidepull::{
    CAPABILITY, Engine, GEMMA, GLIMMER, HarnessConfig, HarnessService, NativeConfig, Options,
    PREPARED_VERSION, PROMPT_VERSION, harness_router,
};
use std::{
    collections::HashMap,
    net::SocketAddr,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};
use support::http::finish_sending_after_answer;
use tokio::sync::Notify;

fn sample_questions() -> Value {
    json!({
        "route": {
            "type": "choice",
            "instructions": "Select the department responsible for this ticket.",
            "criteria": {"billing": "payments", "technical": "device support"}
        },
        "urgent": {
            "type": "noul",
            "instructions": "Does this ticket describe an emergency?"
        },
        "severity": {
            "type": "score",
            "criteria": ["minor", "normal", "severe"]
        }
    })
}

fn many_questions(count: usize) -> Value {
    let mut map = Map::with_capacity(count);
    for i in 0..count {
        map.insert(
            format!("q{i}"),
            json!({
                "type": "noul",
                "instructions": format!("Does state concern ticket {i}?")
            }),
        );
    }
    Value::Object(map)
}

enum MockFault {
    Json(StatusCode, Value),
    Raw(StatusCode, Vec<u8>),
    Gate(Arc<Notify>, Arc<Notify>),
}

type FaultFn = dyn Fn(&str, &str, Option<&Value>) -> Option<MockFault> + Send + Sync;

struct MockBackendState {
    requests: Mutex<Vec<(String, String, Option<Value>)>>,
    snaps: Mutex<HashMap<String, Value>>,
    next_id: AtomicU64,
    profile: Mutex<String>,
    prompt_version: Mutex<String>,
    question_limit: Mutex<usize>,
    fault: Mutex<Option<Box<FaultFn>>>,
}

impl MockBackendState {
    fn new(full: bool) -> Arc<Self> {
        Arc::new(Self {
            requests: Mutex::new(Vec::new()),
            snaps: Mutex::new(HashMap::new()),
            next_id: AtomicU64::new(1),
            profile: Mutex::new(if full { "full-v1" } else { "split18-30-v1" }.to_owned()),
            prompt_version: Mutex::new("unridden-gemma-context-v1".to_owned()),
            question_limit: Mutex::new(32),
            fault: Mutex::new(None),
        })
    }

    fn set_fault(
        &self,
        f: impl Fn(&str, &str, Option<&Value>) -> Option<MockFault> + Send + Sync + 'static,
    ) {
        *self.fault.lock().unwrap() = Some(Box::new(f));
    }

    fn clear_fault(&self) {
        *self.fault.lock().unwrap() = None;
    }

    fn request_count(&self) -> usize {
        self.requests.lock().unwrap().len()
    }

    fn requests(&self) -> Vec<(String, String, Option<Value>)> {
        self.requests.lock().unwrap().clone()
    }

    fn snap_count(&self) -> usize {
        self.snaps.lock().unwrap().len()
    }

    fn drop_all_snaps(&self) {
        self.snaps.lock().unwrap().clear();
    }

    fn depth(&self) -> u64 {
        if *self.profile.lock().unwrap() == "full-v1" {
            42
        } else {
            30
        }
    }

    fn check_fault(&self, method: &str, path: &str, body: Option<&Value>) -> Option<MockFault> {
        let guard = self.fault.lock().unwrap();
        guard.as_ref().and_then(|f| f(method, path, body))
    }

    fn record(&self, method: &str, path: &str, body: Option<Value>) {
        self.requests
            .lock()
            .unwrap()
            .push((method.to_owned(), path.to_owned(), body));
    }
}

async fn apply_fault(fault: MockFault) -> Option<Response> {
    match fault {
        MockFault::Json(status, body) => Some((status, Json(body)).into_response()),
        MockFault::Raw(status, bytes) => Some((status, bytes).into_response()),
        MockFault::Gate(entered, release) => {
            entered.notify_waiters();
            release.notified().await;
            None
        }
    }
}

fn deterministic_answer(state_repr: &str, question: &Value) -> Value {
    let digest = Sha256::digest(format!("{state_repr}:{question}").as_bytes());
    let seed = u64::from_le_bytes(digest[..8].try_into().unwrap());
    match question["type"].as_str().unwrap() {
        "choice" => {
            let criteria = question["criteria"].as_object().unwrap();
            let keys: Vec<&String> = criteria.keys().collect();
            let mut weights = Vec::with_capacity(keys.len());
            for (idx, _) in keys.iter().enumerate() {
                weights.push((((seed.wrapping_add((idx as u64 + 1) * 17)) % 97) + 3) as f64);
            }
            let sum: f64 = weights.iter().sum();
            let mut probs = Map::new();
            let mut best_idx = 0usize;
            let mut best_p = -1.0f64;
            for (idx, key) in keys.iter().enumerate() {
                let p = weights[idx] / sum;
                if p > best_p {
                    best_p = p;
                    best_idx = idx;
                }
                probs.insert((*key).clone(), json!(p));
            }
            json!({
                "type": "choice",
                "choice": keys[best_idx],
                "probabilities": Value::Object(probs),
                "confidence": best_p,
            })
        }
        "score" => {
            let criteria = question["criteria"].as_array().unwrap();
            let n = criteria.len();
            let mut weights = Vec::with_capacity(n);
            for idx in 0..n {
                weights.push((((seed.wrapping_add((idx as u64 + 1) * 31)) % 89) + 5) as f64);
            }
            let sum: f64 = weights.iter().sum();
            let mut legend = Map::new();
            let mut probs = Map::new();
            let mut score = 0.0f64;
            let mut best_p = -1.0f64;
            for (idx, desc) in criteria.iter().enumerate() {
                let p = weights[idx] / sum;
                score += idx as f64 * p;
                if p > best_p {
                    best_p = p;
                }
                legend.insert(idx.to_string(), desc.clone());
                probs.insert(idx.to_string(), json!(p));
            }
            json!({
                "type": "score",
                "score": score,
                "legend": Value::Object(legend),
                "probabilities": Value::Object(probs),
                "confidence": best_p,
            })
        }
        _ => {
            let p = (((seed % 90) + 5) as f64) / 100.0;
            json!({
                "type": "noul",
                "noul": p,
            })
        }
    }
}

fn mock_backend_router(state: Arc<MockBackendState>) -> Router {
    Router::new()
        .route(
            "/health",
            get(|State(s): State<Arc<MockBackendState>>| async move {
                s.record("GET", "/health", None);
                if let Some(f) = s.check_fault("GET", "/health", None)
                    && let Some(resp) = apply_fault(f).await
                {
                    return resp;
                }
                Json(json!({"status": "ok", "model": GEMMA})).into_response()
            }),
        )
        .route(
            "/v2/models",
            get(|State(s): State<Arc<MockBackendState>>| async move {
                s.record("GET", "/v2/models", None);
                if let Some(f) = s.check_fault("GET", "/v2/models", None)
                    && let Some(resp) = apply_fault(f).await
                {
                    return resp;
                }
                let profile = s.profile.lock().unwrap().clone();
                let prompt_version = s.prompt_version.lock().unwrap().clone();
                let limit = *s.question_limit.lock().unwrap();
                let (checkpoints, readout, ops) = if profile == "full-v1" {
                    (json!([42]), json!([42]), json!(["continue", "inspect"]))
                } else {
                    (
                        json!([18, 30]),
                        json!([30]),
                        json!(["continue", "promote", "inspect"]),
                    )
                };
                Json(json!({
                    "models": [{
                        "id": GEMMA,
                        "profile": profile,
                        "prompt_version": prompt_version,
                        "limits": {
                            "checkpoints": checkpoints,
                            "context_tokens": 2048,
                            "questions": limit,
                            "vector_rows": 64,
                            "host_bytes": 2147483648u64,
                        },
                        "capabilities": {
                            "operations": ops,
                            "readout_blocks": readout,
                            "generation": false,
                            "early_head": "none",
                        }
                    }]
                }))
                .into_response()
            }),
        )
        .route(
            "/v2/snapshots",
            post(
                |State(s): State<Arc<MockBackendState>>, Json(body): Json<Value>| async move {
                    s.record("POST", "/v2/snapshots", Some(body.clone()));
                    if let Some(f) = s.check_fault("POST", "/v2/snapshots", Some(&body))
                        && let Some(resp) = apply_fault(f).await
                    {
                        return resp;
                    }
                    let id = format!("snap_{:032x}", s.next_id.fetch_add(1, Ordering::Relaxed));
                    let depth = s.depth();
                    s.snaps
                        .lock()
                        .unwrap()
                        .insert(id.clone(), body["input"]["state"].clone());
                    Json(json!({
                        "snapshots": [{
                            "id": id,
                            "completed_blocks": depth,
                            "boundary": "context",
                            "parent": null,
                            "context_parent": null,
                            "capabilities": ["continue", "inspect"],
                        }],
                        "usage": {"generated_tokens": 0}
                    }))
                    .into_response()
                },
            ),
        )
        .route(
            "/v2/decisions",
            post(
                |State(s): State<Arc<MockBackendState>>, Json(body): Json<Value>| async move {
                    s.record("POST", "/v2/decisions", Some(body.clone()));
                    if let Some(f) = s.check_fault("POST", "/v2/decisions", Some(&body))
                        && let Some(resp) = apply_fault(f).await
                    {
                        return resp;
                    }
                    let sid = body["snapshot"]["id"].as_str().unwrap_or("");
                    let state_val = {
                        let snaps = s.snaps.lock().unwrap();
                        snaps.get(sid).cloned()
                    };
                    let Some(state_val) = state_val else {
                        return (
                            StatusCode::NOT_FOUND,
                            Json(json!({
                                "error": {
                                    "code": "snapshot_not_found",
                                    "message": "snapshot is unknown",
                                    "retryable": false
                                }
                            })),
                        )
                            .into_response();
                    };
                    let qs = body["questions"].as_object().unwrap();
                    for q in qs.values() {
                        if q["type"] == "choice"
                            && q["criteria"].as_object().is_some_and(|c| c.len() > 26)
                        {
                            return (
                                StatusCode::UNPROCESSABLE_ENTITY,
                                Json(json!({
                                    "error": {
                                        "code": "budget_error",
                                        "message": "private option count detail",
                                        "retryable": false
                                    }
                                })),
                            )
                                .into_response();
                        }
                    }
                    let state_repr = state_val.to_string();
                    let profile = s.profile.lock().unwrap().clone();
                    let source = if profile == "full-v1" {
                        "full"
                    } else {
                        "final_30"
                    };
                    let mut answers = Map::new();
                    let mut suffix_tokens = Map::new();
                    let mut readout_source = Map::new();
                    let mut total_input = 0u64;
                    for (key, q) in qs {
                        answers.insert(key.clone(), deterministic_answer(&state_repr, q));
                        let toks = 12u64;
                        suffix_tokens.insert(key.clone(), json!(toks));
                        readout_source.insert(key.clone(), json!(source));
                        total_input += toks;
                    }
                    let lower = if profile == "full-v1" {
                        total_input
                    } else {
                        total_input / 2
                    };
                    let upper = if profile == "full-v1" {
                        0
                    } else {
                        total_input - lower
                    };
                    Json(json!({
                        "model": GEMMA,
                        "answers": Value::Object(answers),
                        "usage": {
                            "input_tokens": total_input,
                            "output_tokens": 0
                        },
                        "snapshot_usage": {
                            "requested_parent": sid,
                            "effective_parent": sid,
                            "promotion": "none",
                            "profile": profile,
                            "suffix_tokens": Value::Object(suffix_tokens),
                            "block_tokens": {"lower": lower, "upper": upper},
                            "reused_prefix_tokens": 20,
                            "restored_bytes": 1024,
                            "timing": {
                                "restore_ms": 0.5,
                                "promotion_ms": 0.0,
                                "inference_ms": 1.25
                            },
                            "readout_source": Value::Object(readout_source),
                            "child": null
                        }
                    }))
                    .into_response()
                },
            ),
        )
        .route(
            "/v2/snapshots/{id}",
            axum::routing::delete(
                |State(s): State<Arc<MockBackendState>>, Path(id): Path<String>| async move {
                    let path = format!("/v2/snapshots/{id}");
                    s.record("DELETE", &path, None);
                    if let Some(f) = s.check_fault("DELETE", &path, None)
                        && let Some(resp) = apply_fault(f).await
                    {
                        return resp;
                    }
                    let removed = s.snaps.lock().unwrap().remove(&id);
                    if removed.is_none() {
                        return (
                            StatusCode::NOT_FOUND,
                            Json(json!({
                                "error": {
                                    "code": "snapshot_not_found",
                                    "message": "snapshot is unknown",
                                    "retryable": false
                                }
                            })),
                        )
                            .into_response();
                    }
                    Json(json!({"deleted": id, "freed_bytes": 1024})).into_response()
                },
            ),
        )
        .with_state(state)
}

struct TestResponse {
    status: StatusCode,
    headers: HeaderMap,
    body: Vec<u8>,
}

impl TestResponse {
    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).expect("response body should be valid JSON")
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name).and_then(|v| v.to_str().ok())
    }
}

async fn send_http(
    addr: SocketAddr,
    method: Method,
    path: &str,
    headers: &[(&str, &str)],
    body: Option<Vec<u8>>,
) -> TestResponse {
    let stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    let (mut sender, conn) = http1::handshake(TokioIo::new(stream)).await.unwrap();
    let conn_task = tokio::spawn(async move {
        let _ = conn.await;
    });

    let mut builder = HttpRequest::builder()
        .method(method)
        .uri(path)
        .header(header::HOST, addr.to_string())
        .header(header::CONNECTION, "close");
    for &(name, value) in headers {
        builder = builder.header(name, value);
    }
    let payload = Full::new(Bytes::from(body.unwrap_or_default()));
    let request = builder.body(payload).unwrap();
    let response = sender.send_request(request).await.unwrap();
    let status = response.status();
    let resp_headers = response.headers().clone();
    let collected = response.into_body().collect().await.unwrap().to_bytes();
    conn_task.abort();
    TestResponse {
        status,
        headers: resp_headers,
        body: collected.to_vec(),
    }
}

async fn send_chunked_post(addr: SocketAddr, path: &str, chunks: &[&[u8]]) -> TestResponse {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    let head = format!(
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(head.as_bytes()).await.unwrap();
    for chunk in chunks {
        let header = format!("{:x}\r\n", chunk.len());
        let _ = stream.write_all(header.as_bytes()).await;
        let _ = stream.write_all(chunk).await;
        let _ = stream.write_all(b"\r\n").await;
    }
    let _ = stream.write_all(b"0\r\n\r\n").await;
    let _ = stream.flush().await;

    let mut raw = Vec::new();
    let _ = stream.read_to_end(&mut raw).await;
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("HTTP response should have header terminator");
    let head_str = String::from_utf8_lossy(&raw[..split]);
    let mut lines = head_str.lines();
    let status_line = lines.next().unwrap();
    let code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let mut headers = HeaderMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(
                axum::http::header::HeaderName::from_bytes(k.trim().as_bytes()).unwrap(),
                HeaderValue::from_str(v.trim()).unwrap(),
            );
        }
    }
    TestResponse {
        status: StatusCode::from_u16(code).unwrap(),
        headers,
        body: raw[split + 4..].to_vec(),
    }
}

struct HarnessFixture {
    gateway_addr: SocketAddr,
    backend: Arc<MockBackendState>,
    service: Arc<HarnessService>,
    clock: Arc<Mutex<f64>>,
    _backend_task: tokio::task::JoinHandle<()>,
    _gateway_task: tokio::task::JoinHandle<()>,
}

impl HarnessFixture {
    async fn start(full: bool, configure: impl FnOnce(&mut HarnessConfig)) -> Self {
        let backend = MockBackendState::new(full);
        let backend_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let backend_addr = backend_listener.local_addr().unwrap();
        let backend_app = mock_backend_router(backend.clone());
        let backend_task = tokio::spawn(async move {
            let _ = axum::serve(backend_listener, backend_app).await;
        });

        let mut config = HarnessConfig {
            backend_url: format!("http://{backend_addr}"),
            cleanup_interval: 3600.0,
            queue_timeout: 0.0,
            backend_busy_timeout: 0.0,
            ..HarnessConfig::default()
        };
        configure(&mut config);

        let clock = Arc::new(Mutex::new(10.0f64));
        let mono_clock = clock.clone();
        let wall_clock = clock.clone();
        let service = Arc::new(
            HarnessService::with_clock(
                config,
                Arc::new(move || *mono_clock.lock().unwrap()),
                Arc::new(move || 1_700_000_000.0 + *wall_clock.lock().unwrap()),
            )
            .unwrap(),
        );
        let gateway_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let gateway_addr = gateway_listener.local_addr().unwrap();
        let gateway_app = harness_router(service.clone());
        let gateway_task = tokio::spawn(async move {
            let _ = axum::serve(gateway_listener, gateway_app).await;
        });

        Self {
            gateway_addr,
            backend,
            service,
            clock,
            _backend_task: backend_task,
            _gateway_task: gateway_task,
        }
    }

    fn advance_clock(&self, seconds: f64) {
        *self.clock.lock().unwrap() += seconds;
    }

    async fn get(&self, path: &str) -> TestResponse {
        send_http(self.gateway_addr, Method::GET, path, &[], None).await
    }

    async fn delete(&self, path: &str) -> TestResponse {
        send_http(self.gateway_addr, Method::DELETE, path, &[], None).await
    }

    async fn post_json(&self, path: &str, body: &Value) -> TestResponse {
        self.post_json_with_cookie(path, body, None).await
    }

    async fn post_json_with_cookie(
        &self,
        path: &str,
        body: &Value,
        cookie: Option<&str>,
    ) -> TestResponse {
        let bytes = serde_json::to_vec(body).unwrap();
        let mut hdrs = vec![("content-type", "application/json")];
        if let Some(c) = cookie {
            hdrs.push(("cookie", c));
        }
        send_http(self.gateway_addr, Method::POST, path, &hdrs, Some(bytes)).await
    }

    async fn create_context(&self, body: Value) -> Value {
        let resp = self.post_json("/v1/contexts", &body).await;
        assert_eq!(resp.status, StatusCode::CREATED, "{}", resp.text());
        resp.json()
    }
}

impl Drop for HarnessFixture {
    fn drop(&mut self) {
        self._gateway_task.abort();
        self._backend_task.abort();
    }
}

fn cookie_pair_from_set_cookie(resp: &TestResponse) -> String {
    let raw = resp
        .header("set-cookie")
        .expect("response should carry set-cookie");
    raw.split(';').next().unwrap().trim().to_owned()
}

#[test]
fn config_validation_rejects_bad_origins_uds_timeouts_and_ttl() {
    for bad_url in [
        "file:///tmp/backend",
        "ftp://127.0.0.1:8091",
        "http://a:secret@localhost",
        "http://localhost/v2",
        "http://localhost?token=secret",
        "http://localhost#fragment",
        "http://localhost:0",
        "http://localhost:70000",
        "localhost:8091",
    ] {
        let cfg = HarnessConfig {
            backend_url: bad_url.to_owned(),
            ..HarnessConfig::default()
        };
        assert!(cfg.validate().is_err(), "bad_url={bad_url}");
    }

    for bad_uds in ["relative/api.sock", "api.sock", ""] {
        let cfg = HarnessConfig {
            backend_uds: Some(PathBuf::from(bad_uds)),
            ..HarnessConfig::default()
        };
        assert!(cfg.validate().is_err(), "bad_uds={bad_uds}");
    }

    let https_with_uds = HarnessConfig {
        backend_url: "https://example.com".to_owned(),
        backend_uds: Some(PathBuf::from("/tmp/backend.sock")),
        ..HarnessConfig::default()
    };
    assert!(https_with_uds.validate().is_err());

    for bad_timeout in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -1.0] {
        assert!(
            HarnessConfig {
                request_timeout: bad_timeout,
                ..HarnessConfig::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            HarnessConfig {
                cleanup_interval: bad_timeout,
                ..HarnessConfig::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            HarnessConfig {
                cleanup_timeout: bad_timeout,
                ..HarnessConfig::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            HarnessConfig {
                shutdown_timeout: bad_timeout,
                ..HarnessConfig::default()
            }
            .validate()
            .is_err()
        );
    }

    for bad_nonneg in [f64::NAN, f64::INFINITY, -0.01] {
        assert!(
            HarnessConfig {
                queue_timeout: bad_nonneg,
                ..HarnessConfig::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            HarnessConfig {
                backend_busy_timeout: bad_nonneg,
                ..HarnessConfig::default()
            }
            .validate()
            .is_err()
        );
    }
    assert!(
        HarnessConfig {
            queue_timeout: 0.0,
            backend_busy_timeout: 0.0,
            max_waiting: 0,
            ..HarnessConfig::default()
        }
        .validate()
        .is_ok()
    );

    assert!(
        HarnessConfig {
            max_contexts: 0,
            ..HarnessConfig::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        HarnessConfig {
            max_request_bytes: 0,
            ..HarnessConfig::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        HarnessConfig {
            max_response_bytes: 0,
            ..HarnessConfig::default()
        }
        .validate()
        .is_err()
    );

    for bad_ttl in [0, 86_401] {
        assert!(
            HarnessConfig {
                automatic_ttl: bad_ttl,
                ..HarnessConfig::default()
            }
            .validate()
            .is_err()
        );
    }
    for good_ttl in [1, 86_400] {
        assert!(
            HarnessConfig {
                automatic_ttl: good_ttl,
                ..HarnessConfig::default()
            }
            .validate()
            .is_ok()
        );
    }
}

#[tokio::test]
async fn health_models_and_no_v2_routes_exposed() {
    let h = HarnessFixture::start(false, |_| {}).await;

    let health = h.get("/health").await;
    assert_eq!(health.status, StatusCode::OK);
    assert_eq!(health.header("cache-control"), Some("no-store"));
    assert_eq!(health.json(), json!({"status": "ok", "backend": "ok"}));

    let models = h.get("/v1/models").await;
    assert_eq!(models.status, StatusCode::OK);
    assert_eq!(models.header("cache-control"), Some("no-store"));
    let m = models.json();
    assert_eq!(m["models"][0]["id"], GEMMA);
    assert_eq!(
        m["models"][0]["capabilities"]["readout_blocks"],
        json!([30])
    );
    assert_eq!(m["models"][0]["capabilities"]["generation"], false);
    assert_eq!(m["harness"]["version"], "decision-gateway-v1");
    assert_eq!(m["harness"]["automatic_recapture"], true);
    assert_eq!(m["harness"]["explicit_context_recapture"], false);
    assert_eq!(m["harness"]["max_questions"], 64);
    assert_eq!(m["harness"]["backend_questions_per_batch"], 32);
    assert_eq!(m["harness"]["snapshot_policy"], "auto");

    let before = h.backend.request_count();
    for forbidden in [
        "/v2/snapshots",
        "/v2/rider",
        "/v2/state-evaluations",
        "/v1/systemone",
    ] {
        let resp = h.post_json(forbidden, &json!({})).await;
        assert_eq!(resp.status, StatusCode::NOT_FOUND, "path={forbidden}");
        assert_eq!(resp.header("cache-control"), Some("no-store"));
    }
    let v2_models = h.get("/v2/models").await;
    assert_eq!(v2_models.status, StatusCode::NOT_FOUND);
    assert_eq!(v2_models.header("cache-control"), Some("no-store"));

    let list_contexts = h.get("/v1/contexts").await;
    assert_eq!(list_contexts.status, StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(list_contexts.header("cache-control"), Some("no-store"));
    assert_eq!(h.backend.request_count(), before);
}

#[tokio::test]
async fn full_profile_discovers_depth_without_hardcoding_30() {
    let h = HarnessFixture::start(true, |_| {}).await;

    let created = h
        .create_context(json!({"state": {"ticket": "full profile test"}}))
        .await;
    assert_eq!(created["completed_blocks"], 42);
    assert_eq!(created["profile"], "full-v1");

    let resp = h
        .post_json(
            "/v1/decisions",
            &json!({
                "context_id": created["context_id"],
                "questions": sample_questions()
            }),
        )
        .await;
    assert_eq!(resp.status, StatusCode::OK, "{}", resp.text());
    let body = resp.json();
    assert_eq!(body["snapshot_usage"]["profile"], "full-v1");
    assert_eq!(body["usage"]["output_tokens"], 0);
}

#[tokio::test]
async fn manual_lifecycle_aba_isolation_canonical_hash_and_delete() {
    let h = HarnessFixture::start(false, |_| {}).await;

    let created = h
        .create_context(json!({
            "state": {"ticket": "I was charged twice"},
            "instructions": "Consider customer billing policy."
        }))
        .await;
    let cid = created["context_id"].as_str().unwrap().to_owned();
    assert!(cid.starts_with("ctx_") && cid.len() == 52);

    let captures: Vec<Value> = h
        .backend
        .requests()
        .into_iter()
        .filter(|(m, p, _)| m == "POST" && p == "/v2/snapshots")
        .filter_map(|(_, _, b)| b)
        .collect();
    assert_eq!(
        captures,
        vec![json!({
            "model": GEMMA,
            "input": {
                "kind": "context",
                "state": {
                    "invariant_instructions": "Consider customer billing policy.",
                    "state": {"ticket": "I was charged twice"}
                }
            },
            "checkpoints": [30],
            "persistence": "memory",
            "ttl_seconds": 600
        })]
    );

    let meta = h.get(&format!("/v1/contexts/{cid}")).await;
    assert_eq!(meta.status, StatusCode::OK);
    assert_eq!(meta.header("cache-control"), Some("no-store"));
    let meta_json = meta.json();
    assert!(meta_json.get("state").is_none());
    assert!(meta_json.get("snapshot_id").is_none());
    assert_eq!(meta_json["completed_blocks"], 30);

    let first = h
        .post_json(
            "/v1/decisions",
            &json!({"context_id": cid, "questions": sample_questions()}),
        )
        .await;
    assert_eq!(first.status, StatusCode::OK);
    let middle = h
        .post_json(
            "/v1/decisions",
            &json!({
                "context_id": cid,
                "questions": {
                    "different": {"type": "noul", "instructions": "Is this about the weather?"}
                }
            }),
        )
        .await;
    assert_eq!(middle.status, StatusCode::OK);
    let again = h
        .post_json(
            "/v1/decisions",
            &json!({"context_id": cid, "questions": sample_questions()}),
        )
        .await;
    assert_eq!(again.status, StatusCode::OK);
    assert_eq!(again.header("cache-control"), Some("no-store"));

    let first_json = first.json();
    let again_json = again.json();
    assert_eq!(again_json["answers"], first_json["answers"]);
    assert_eq!(first_json["usage"]["output_tokens"], 0);
    assert_eq!(again_json["context_usage"]["successful_decisions"], 3);
    assert_eq!(
        again_json["context_usage"]["capture_ms"],
        created["capture_ms"]
    );
    let cap_ms = created["capture_ms"].as_f64().unwrap();
    assert!(
        (again_json["context_usage"]["amortized_capture_ms"]
            .as_f64()
            .unwrap()
            - cap_ms / 3.0)
            .abs()
            < 1e-12
    );
    assert!(
        again_json["timing"]["orchestration_ms"].as_f64().unwrap()
            >= again_json["timing"]["backend_http_ms"].as_f64().unwrap()
    );
    assert!(again_json["timing"]["local_ms"].as_f64().unwrap() >= 0.0);

    let one = h.create_context(json!({"state": {"b": 2, "a": 1}})).await;
    let two = h.create_context(json!({"state": {"a": 1, "b": 2}})).await;
    let other = h.create_context(json!({"state": {"a": 1, "b": 3}})).await;
    assert_ne!(one["context_id"], two["context_id"]);
    assert_eq!(one["input_sha256"], two["input_sha256"]);
    assert_ne!(one["input_sha256"], other["input_sha256"]);

    let deleted = h
        .delete(&format!(
            "/v1/contexts/{}",
            one["context_id"].as_str().unwrap()
        ))
        .await;
    assert_eq!(deleted.status, StatusCode::OK);
    assert_eq!(deleted.json(), json!({"deleted": one["context_id"]}));
    let gone = h
        .post_json(
            "/v1/decisions",
            &json!({"context_id": one["context_id"], "questions": sample_questions()}),
        )
        .await;
    assert_eq!(gone.status, StatusCode::NOT_FOUND);
    assert_eq!(gone.json()["error"]["code"], "context_not_found");

    let still_alive = h
        .post_json(
            "/v1/decisions",
            &json!({"context_id": two["context_id"], "questions": sample_questions()}),
        )
        .await;
    assert_eq!(still_alive.status, StatusCode::OK);
}

#[tokio::test]
async fn strict_body_bounds_media_type_json_schema_and_control_tokens() {
    let h = HarnessFixture::start(false, |cfg| {
        cfg.max_request_bytes = 256;
    })
    .await;

    // 415 Unsupported Media Type
    let wrong_ct = send_http(
        h.gateway_addr,
        Method::POST,
        "/v1/contexts",
        &[("content-type", "text/plain")],
        Some(b"{}".to_vec()),
    )
    .await;
    assert_eq!(wrong_ct.status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
    assert_eq!(wrong_ct.header("cache-control"), Some("no-store"));
    assert_eq!(wrong_ct.json()["error"]["code"], "unsupported_media_type");

    // 413 Request Too Large (Content-Length)
    let too_large = h
        .post_json("/v1/contexts", &json!({"state": "x".repeat(300)}))
        .await;
    assert_eq!(too_large.status, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(too_large.header("cache-control"), Some("no-store"));
    assert_eq!(too_large.json()["error"]["code"], "request_too_large");

    // 413 Request Too Large (chunked streaming without Content-Length)
    let chunked = send_chunked_post(
        h.gateway_addr,
        "/v1/contexts",
        &[br#"{"state":""#, &[b'x'; 300], br#""}"#],
    )
    .await;
    assert_eq!(chunked.status, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(chunked.header("cache-control"), Some("no-store"));

    // 400 Malformed JSON
    for raw in [b"{".as_slice(), b"".as_slice()] {
        let bad_json = send_http(
            h.gateway_addr,
            Method::POST,
            "/v1/contexts",
            &[("content-type", "application/json")],
            Some(raw.to_vec()),
        )
        .await;
        assert_eq!(bad_json.status, StatusCode::BAD_REQUEST);
        assert_eq!(bad_json.json()["error"]["code"], "malformed_json");
    }

    // 422 Nonfinite floats
    for raw in [
        br#"{"state":{"x":NaN}}"#.as_slice(),
        br#"{"state":[Infinity]}"#.as_slice(),
        br#"{"state":[-Infinity]}"#.as_slice(),
        br#"{"state":[1e999]}"#.as_slice(),
    ] {
        let nonfinite = send_http(
            h.gateway_addr,
            Method::POST,
            "/v1/contexts",
            &[("content-type", "application/json")],
            Some(raw.to_vec()),
        )
        .await;
        assert_eq!(nonfinite.status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(nonfinite.json()["error"]["code"], "invalid_request");
    }

    // 422 Invalid schema (extra fields, bad TTL, empty instructions)
    for body in [
        json!({"state": "context", "questions": {"q": {"type": "noul", "instructions": "x"}}}),
        json!({"state": "context", "ttl_seconds": 0}),
        json!({"state": "context", "ttl_seconds": 86401}),
        json!({"state": "context", "ttl_seconds": true}),
        json!({"state": "context", "instructions": ""}),
        json!({"state": 123}),
    ] {
        let resp = h.post_json("/v1/contexts", &body).await;
        assert_eq!(resp.status, StatusCode::UNPROCESSABLE_ENTITY, "body={body}");
        assert_eq!(resp.json()["error"]["code"], "invalid_request");
    }

    // 422 Chat-template control tokens in state, instructions, and questions
    for mark in [
        "<|turn>",
        "<turn|>",
        "<|channel>",
        "<channel|>",
        "<|thought>",
        "<thought|>",
    ] {
        let resp_state = h
            .post_json("/v1/contexts", &json!({"state": format!("bad {mark}")}))
            .await;
        assert_eq!(resp_state.status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(resp_state.json()["error"]["code"], "unsupported_content");

        let resp_instr = h
            .post_json(
                "/v1/contexts",
                &json!({"state": "ok", "instructions": format!("bad {mark}")}),
            )
            .await;
        assert_eq!(resp_instr.status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(resp_instr.json()["error"]["code"], "unsupported_content");

        let resp_q = h
            .post_json(
                "/v1/decisions",
                &json!({
                    "state": "ok",
                    "questions": {
                        "q": {"type": "noul", "instructions": format!("contains {mark}")}
                    }
                }),
            )
            .await;
        assert_eq!(resp_q.status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(resp_q.json()["error"]["code"], "unsupported_content");
    }

    // Invalid handle validation on GET and DELETE
    assert_eq!(
        h.get("/v1/contexts/not-a-handle").await.status,
        StatusCode::UNPROCESSABLE_ENTITY
    );
    assert_eq!(
        h.delete("/v1/contexts/not-a-handle").await.status,
        StatusCode::UNPROCESSABLE_ENTITY
    );

    // Invalid Content-Length directly on router middleware
    let router = harness_router(h.service.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let _task = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
    // Oversize Content-Length header returns 413 immediately
    let oversize_cl = send_http(
        addr,
        Method::POST,
        "/v1/contexts",
        &[
            ("content-type", "application/json"),
            ("content-length", "300"),
        ],
        Some(vec![b' '; 300]),
    )
    .await;
    assert_eq!(oversize_cl.status, StatusCode::PAYLOAD_TOO_LARGE);

    let rest = vec![b' '; 4 << 20];
    let refused = finish_sending_after_answer(
        tokio::net::TcpStream::connect(addr).await.unwrap(),
        format!(
            "POST /v1/contexts HTTP/1.1\r\nHost: local\r\nConnection: close\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\n\r\n ",
            rest.len() + 1
        )
        .as_bytes(),
        &rest,
    )
    .await;
    assert!(refused.starts_with("HTTP/1.1 413"), "{refused}");

    // Verify zero requests reached the upstream backend!
    assert_eq!(h.backend.request_count(), 0);
}

#[tokio::test]
async fn backend_response_bounds_protocol_validation_and_error_sanitization() {
    let h = HarnessFixture::start(false, |cfg| {
        cfg.max_response_bytes = 1024;
    })
    .await;

    // Oversize response from backend -> 502
    h.backend
        .set_fault(|_, _, _| Some(MockFault::Raw(StatusCode::OK, vec![b'x'; 1025])));
    let resp = h.get("/v1/models").await;
    assert_eq!(resp.status, StatusCode::BAD_GATEWAY);
    assert_eq!(resp.json()["error"]["code"], "backend_protocol_error");

    // Empty models catalog -> 502
    h.backend
        .set_fault(|_, _, _| Some(MockFault::Json(StatusCode::OK, json!({"models": []}))));
    let resp = h.get("/v1/models").await;
    assert_eq!(resp.status, StatusCode::BAD_GATEWAY);

    h.backend.clear_fault();

    // Upstream error sanitization & status mapping
    let created = h.create_context(json!({"state": "sanitize"})).await;
    let cid = created["context_id"].as_str().unwrap().to_owned();
    for (up_status, up_code, expected_status, expected_code, expected_retryable) in [
        (
            StatusCode::TOO_MANY_REQUESTS,
            "busy",
            429,
            "backend_busy",
            true,
        ),
        (
            StatusCode::TOO_MANY_REQUESTS,
            "other",
            429,
            "backend_refused",
            false,
        ),
        (
            StatusCode::from_u16(529).unwrap(),
            "unavailable",
            503,
            "backend_unavailable",
            true,
        ),
        (
            StatusCode::REQUEST_TIMEOUT,
            "timeout",
            504,
            "backend_timeout",
            false,
        ),
        (
            StatusCode::UNPROCESSABLE_ENTITY,
            "budget_error",
            422,
            "budget_error",
            false,
        ),
        (
            StatusCode::INSUFFICIENT_STORAGE,
            "snapshot_store_full",
            507,
            "backend_capacity",
            true,
        ),
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            502,
            "backend_error",
            false,
        ),
    ] {
        h.backend.set_fault(move |_, path, _| {
            if path == "/v2/decisions" {
                Some(MockFault::Json(
                    up_status,
                    json!({"error": {"code": up_code, "message": "private secret"}}),
                ))
            } else {
                None
            }
        });
        let before = h.backend.request_count();
        let resp = h
            .post_json(
                "/v1/decisions",
                &json!({"context_id": cid, "questions": sample_questions()}),
            )
            .await;
        assert_eq!(resp.status.as_u16(), expected_status, "up_code={up_code}");
        let body = resp.json();
        assert_eq!(body["error"]["code"], expected_code);
        assert_eq!(body["error"]["retryable"], expected_retryable);
        assert!(!resp.text().contains("private secret"));
        assert_eq!(h.backend.request_count(), before + 1);
    }

    // Wrong parent in backend decision response -> 502, counter unchanged
    h.backend.clear_fault();
    let good = h
        .post_json(
            "/v1/decisions",
            &json!({
                "context_id": cid,
                "questions": {"u": {"type": "noul", "instructions": "Check?"}}
            }),
        )
        .await;
    assert_eq!(good.status, StatusCode::OK, "{}", good.text());
    let mut corrupted = good.json();
    corrupted.as_object_mut().unwrap().remove("context_usage");
    corrupted.as_object_mut().unwrap().remove("timing");
    corrupted.as_object_mut().unwrap().remove("execution");
    corrupted["snapshot_usage"]["requested_parent"] = json!("unrelated");
    h.backend.set_fault(move |_, path, _| {
        if path == "/v2/decisions" {
            Some(MockFault::Json(StatusCode::OK, corrupted.clone()))
        } else {
            None
        }
    });
    let bad = h
        .post_json(
            "/v1/decisions",
            &json!({
                "context_id": cid,
                "questions": {"u": {"type": "noul", "instructions": "Check?"}}
            }),
        )
        .await;
    assert_eq!(bad.status, StatusCode::BAD_GATEWAY);
    assert_eq!(
        h.get(&format!("/v1/contexts/{cid}")).await.json()["successful_decisions"],
        1
    );

    // Wrong deleted id on DELETE -> 502 and retained in cleanup debt
    h.backend.set_fault(|method, _, _| {
        if method == "DELETE" {
            Some(MockFault::Json(
                StatusCode::OK,
                json!({"deleted": "wrong", "freed_bytes": 1}),
            ))
        } else {
            None
        }
    });
    let bad_del = h.delete(&format!("/v1/contexts/{cid}")).await;
    assert_eq!(bad_del.status, StatusCode::BAD_GATEWAY);
    assert!(h.service.has_entry(&cid));
    h.backend.clear_fault();
    h.service.sweep().await;
    assert_eq!(h.service.entry_count(), 0);
    assert_eq!(h.backend.snap_count(), 0);
}

#[tokio::test]
async fn automatic_cookie_mode_replacement_recapture_and_manual_policy() {
    let h = HarnessFixture::start(false, |_| {}).await;
    let body = json!({
        "state": {"ticket": "charged twice"},
        "questions": sample_questions()
    });

    // Miss -> cookie set with HttpOnly; SameSite=Strict; Path=/v1
    let first = h.post_json("/v1/decisions", &body).await;
    assert_eq!(first.status, StatusCode::OK, "{}", first.text());
    assert_eq!(first.header("cache-control"), Some("no-store"));
    let set_cookie = first.header("set-cookie").unwrap();
    assert!(set_cookie.starts_with("unridden_context=ctx_"));
    assert!(set_cookie.contains("HttpOnly"));
    assert!(set_cookie.contains("SameSite=Strict"));
    assert!(set_cookie.contains("Path=/v1"));
    let cookie = cookie_pair_from_set_cookie(&first);
    let one = first.json();
    assert_eq!(one["context_usage"]["mode"], "automatic_context");
    assert_eq!(one["context_usage"]["cache"], "miss");
    assert_eq!(one["context_usage"]["capture_reason"], "new_session");
    assert_eq!(one["context_usage"]["session_transport"], "cookie");
    assert!(one["context_usage"].get("context_id").is_none());

    // Hit with different question, then hit with original questions -> identical answers
    let middle = h
        .post_json_with_cookie(
            "/v1/decisions",
            &json!({
                "state": {"ticket": "charged twice"},
                "questions": {
                    "other": {"type": "noul", "instructions": "About astronomy?"}
                }
            }),
            Some(&cookie),
        )
        .await;
    assert_eq!(middle.status, StatusCode::OK);
    let third = h
        .post_json_with_cookie("/v1/decisions", &body, Some(&cookie))
        .await;
    assert_eq!(third.status, StatusCode::OK);
    let last = third.json();
    assert_eq!(last["answers"], one["answers"]);
    assert_eq!(last["context_usage"]["cache"], "hit");
    assert_eq!(
        last["context_usage"]["capture_reason"],
        "same_stable_context"
    );
    assert_eq!(last["context_usage"]["capture_ms_this_request"], 0.0);
    assert_eq!(last["context_usage"]["successful_decisions"], 3);
    assert_eq!(h.backend.snap_count(), 1);

    // State change replaces context and retires old snapshot
    let changed = h
        .post_json_with_cookie(
            "/v1/decisions",
            &json!({"state": "new ticket", "questions": sample_questions()}),
            Some(&cookie),
        )
        .await;
    assert_eq!(changed.status, StatusCode::OK);
    let changed_json = changed.json();
    assert_eq!(changed_json["context_usage"]["cache"], "miss");
    assert_eq!(
        changed_json["context_usage"]["capture_reason"],
        "state_or_profile_changed"
    );
    assert_ne!(
        changed_json["snapshot_usage"]["requested_parent"],
        one["snapshot_usage"]["requested_parent"]
    );
    assert_eq!(h.backend.snap_count(), 1);
    let cookie2 = cookie_pair_from_set_cookie(&changed);

    // Different session without cookie never shares state
    let separate = h
        .post_json(
            "/v1/decisions",
            &json!({"state": "new ticket", "questions": sample_questions()}),
        )
        .await;
    assert_eq!(separate.status, StatusCode::OK);
    assert_eq!(separate.json()["context_usage"]["cache"], "miss");
    assert_eq!(h.backend.snap_count(), 2);

    // Definite backend snapshot loss recaptures once
    h.backend.drop_all_snaps();
    let recovered = h
        .post_json_with_cookie(
            "/v1/decisions",
            &json!({"state": "new ticket", "questions": sample_questions()}),
            Some(&cookie2),
        )
        .await;
    assert_eq!(recovered.status, StatusCode::OK);
    let rec_json = recovered.json();
    assert_eq!(rec_json["context_usage"]["cache"], "miss");
    assert_eq!(rec_json["context_usage"]["capture_reason"], "backend_lost");
    assert_eq!(rec_json["answers"], changed_json["answers"]);

    // First failed automatic request releases unclaimed capture
    let h_fail = HarnessFixture::start(false, |_| {}).await;
    h_fail.backend.set_fault(|_, path, _| {
        if path == "/v2/decisions" {
            Some(MockFault::Json(
                StatusCode::UNPROCESSABLE_ENTITY,
                json!({"error": {"code": "budget_error"}}),
            ))
        } else {
            None
        }
    });
    let failed = h_fail.post_json("/v1/decisions", &body).await;
    assert_eq!(failed.status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(h_fail.service.entry_count(), 0);
    assert_eq!(h_fail.backend.snap_count(), 0);

    // snapshot_policy=manual rejects automatic requests without context_id
    let h_manual = HarnessFixture::start(false, |cfg| {
        cfg.automatic_enabled = false;
    })
    .await;
    let rejected = h_manual.post_json("/v1/decisions", &body).await;
    assert_eq!(rejected.status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(rejected.json()["error"]["code"], "manual_context_required");
    assert_eq!(h_manual.backend.request_count(), 0);

    let ctx = h_manual
        .create_context(json!({"state": {"ticket": "manual"}}))
        .await;
    let ok = h_manual
        .post_json(
            "/v1/decisions",
            &json!({"context_id": ctx["context_id"], "questions": sample_questions()}),
        )
        .await;
    assert_eq!(ok.status, StatusCode::OK);
    assert_eq!(ok.json()["context_usage"]["mode"], "immutable_context");
    assert!(ok.header("set-cookie").is_none());
}

#[cfg(unix)]
#[tokio::test]
async fn uds_backend_transport_end_to_end() {
    let dir = tempfile::tempdir().unwrap();
    let sock_path = dir.path().join("backend.sock");
    let backend = MockBackendState::new(false);
    let uds_listener = tokio::net::UnixListener::bind(&sock_path).unwrap();
    let backend_app = mock_backend_router(backend.clone());
    let backend_task = tokio::spawn(async move {
        let _ = axum::serve(uds_listener, backend_app).await;
    });

    let config = HarnessConfig {
        backend_uds: Some(sock_path),
        cleanup_interval: 3600.0,
        queue_timeout: 0.0,
        backend_busy_timeout: 0.0,
        ..HarnessConfig::default()
    };
    let service = Arc::new(HarnessService::new(config).unwrap());
    let gateway_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let gateway_addr = gateway_listener.local_addr().unwrap();
    let gateway_task = tokio::spawn(async move {
        let _ = axum::serve(gateway_listener, harness_router(service)).await;
    });

    let health = send_http(gateway_addr, Method::GET, "/health", &[], None).await;
    assert_eq!(health.status, StatusCode::OK);
    assert_eq!(health.json(), json!({"status": "ok", "backend": "ok"}));

    let created = send_http(
        gateway_addr,
        Method::POST,
        "/v1/contexts",
        &[("content-type", "application/json")],
        Some(serde_json::to_vec(&json!({"state": "uds context"})).unwrap()),
    )
    .await;
    assert_eq!(created.status, StatusCode::CREATED, "{}", created.text());
    let cid = created.json()["context_id"].as_str().unwrap().to_owned();

    let decision = send_http(
        gateway_addr,
        Method::POST,
        "/v1/decisions",
        &[("content-type", "application/json")],
        Some(
            serde_json::to_vec(&json!({"context_id": cid, "questions": sample_questions()}))
                .unwrap(),
        ),
    )
    .await;
    assert_eq!(decision.status, StatusCode::OK, "{}", decision.text());
    assert_eq!(decision.json()["usage"]["output_tokens"], 0);

    // Automatic mode over UDS (miss then hit)
    let auto_body = serde_json::to_vec(&json!({
        "state": "uds auto",
        "questions": sample_questions()
    }))
    .unwrap();
    let miss = send_http(
        gateway_addr,
        Method::POST,
        "/v1/decisions",
        &[("content-type", "application/json")],
        Some(auto_body.clone()),
    )
    .await;
    assert_eq!(miss.status, StatusCode::OK);
    assert_eq!(miss.json()["context_usage"]["cache"], "miss");
    let cookie = cookie_pair_from_set_cookie(&miss);

    let hit = send_http(
        gateway_addr,
        Method::POST,
        "/v1/decisions",
        &[("content-type", "application/json"), ("cookie", &cookie)],
        Some(auto_body),
    )
    .await;
    assert_eq!(hit.status, StatusCode::OK);
    assert_eq!(hit.json()["context_usage"]["cache"], "hit");

    let del = send_http(
        gateway_addr,
        Method::DELETE,
        &format!("/v1/contexts/{cid}"),
        &[],
        None,
    )
    .await;
    assert_eq!(del.status, StatusCode::OK);
    assert_eq!(backend.snap_count(), 1);

    gateway_task.abort();
    backend_task.abort();
}

#[tokio::test]
async fn queueing_timeouts_cancellation_and_busy_retry_backoff() {
    // 1. Bounded waiting queue, cancellation safety, and queue_ms timing
    let h = HarnessFixture::start(false, |cfg| {
        cfg.max_waiting = 1;
        cfg.queue_timeout = 2.0;
    })
    .await;
    let created = h.create_context(json!({"state": "queue test"})).await;
    let cid = created["context_id"].as_str().unwrap().to_owned();

    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let gated = Arc::new(std::sync::atomic::AtomicBool::new(true));
    {
        let entered = entered.clone();
        let release = release.clone();
        let gated = gated.clone();
        h.backend.set_fault(move |_, path, _| {
            if path == "/v2/decisions" && gated.swap(false, Ordering::AcqRel) {
                Some(MockFault::Gate(entered.clone(), release.clone()))
            } else {
                None
            }
        });
    }

    let req_body = json!({"context_id": cid, "questions": sample_questions()});
    let active_addr = h.gateway_addr;
    let active_body = req_body.clone();
    let active = tokio::spawn(async move {
        send_http(
            active_addr,
            Method::POST,
            "/v1/decisions",
            &[("content-type", "application/json")],
            Some(serde_json::to_vec(&active_body).unwrap()),
        )
        .await
    });
    entered.notified().await;

    let queued_service = h.service.clone();
    let queued_body = req_body.clone();
    let queued = tokio::spawn(async move { queued_service.decide(queued_body).await });
    tokio::time::timeout(Duration::from_secs(2), async {
        while h.service.waiting() != 1 {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await
    .unwrap();

    // Queue full (max_waiting=1) -> immediate 429 busy retryable
    let rejected = h.post_json("/v1/decisions", &req_body).await;
    assert_eq!(rejected.status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(rejected.json()["error"]["code"], "busy");
    assert_eq!(rejected.json()["error"]["retryable"], true);

    // Cancel queued waiter -> slot freed immediately
    queued.abort();
    let _ = queued.await;
    tokio::time::timeout(Duration::from_secs(2), async {
        while h.service.waiting() != 0 {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await
    .unwrap();

    // Queue replacement waiter, then release active request
    let replacement_addr = h.gateway_addr;
    let replacement_body = req_body.clone();
    let replacement = tokio::spawn(async move {
        send_http(
            replacement_addr,
            Method::POST,
            "/v1/decisions",
            &[("content-type", "application/json")],
            Some(serde_json::to_vec(&replacement_body).unwrap()),
        )
        .await
    });
    tokio::time::timeout(Duration::from_secs(2), async {
        while h.service.waiting() != 1 {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await
    .unwrap();
    release.notify_waiters();

    let active_resp = active.await.unwrap();
    assert_eq!(active_resp.status, StatusCode::OK);
    let rep_resp = replacement.await.unwrap();
    assert_eq!(rep_resp.status, StatusCode::OK);
    assert!(rep_resp.json()["timing"]["queue_ms"].as_f64().unwrap() > 0.0);
    assert!(!h.service.is_busy());
    assert_eq!(h.service.waiting(), 0);

    // 2. Queue timeout rejects with 429 busy without calling backend
    let h_qt = HarnessFixture::start(false, |cfg| {
        cfg.queue_timeout = 0.02;
    })
    .await;
    let c_qt = h_qt.create_context(json!({"state": "qt"})).await;
    let cid_qt = c_qt["context_id"].as_str().unwrap().to_owned();
    let entered2 = Arc::new(Notify::new());
    let release2 = Arc::new(Notify::new());
    {
        let entered2 = entered2.clone();
        let release2 = release2.clone();
        h_qt.backend.set_fault(move |_, path, _| {
            if path == "/v2/decisions" {
                Some(MockFault::Gate(entered2.clone(), release2.clone()))
            } else {
                None
            }
        });
    }
    let qt_body = json!({"context_id": cid_qt, "questions": sample_questions()});
    let qt_addr = h_qt.gateway_addr;
    let qt_body_clone = qt_body.clone();
    let active2 = tokio::spawn(async move {
        send_http(
            qt_addr,
            Method::POST,
            "/v1/decisions",
            &[("content-type", "application/json")],
            Some(serde_json::to_vec(&qt_body_clone).unwrap()),
        )
        .await
    });
    entered2.notified().await;
    let before = h_qt.backend.request_count();
    let timed_out = h_qt.post_json("/v1/decisions", &qt_body).await;
    assert_eq!(timed_out.status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(timed_out.json()["error"]["code"], "busy");
    assert_eq!(timed_out.json()["error"]["retryable"], true);
    assert_eq!(h_qt.backend.request_count(), before);
    release2.notify_waiters();
    assert_eq!(active2.await.unwrap().status, StatusCode::OK);

    // 3. Operation request_timeout returns 504 request_timeout and releases admission
    let h_rt = HarnessFixture::start(false, |cfg| {
        cfg.request_timeout = 0.05;
    })
    .await;
    let c_rt = h_rt.create_context(json!({"state": "rt"})).await;
    let cid_rt = c_rt["context_id"].as_str().unwrap().to_owned();
    let entered3 = Arc::new(Notify::new());
    let release3 = Arc::new(Notify::new());
    {
        let entered3 = entered3.clone();
        let release3 = release3.clone();
        h_rt.backend.set_fault(move |_, path, _| {
            if path == "/v2/decisions" {
                Some(MockFault::Gate(entered3.clone(), release3.clone()))
            } else {
                None
            }
        });
    }
    let rt_resp = h_rt
        .post_json(
            "/v1/decisions",
            &json!({"context_id": cid_rt, "questions": sample_questions()}),
        )
        .await;
    assert_eq!(rt_resp.status, StatusCode::GATEWAY_TIMEOUT);
    assert_eq!(rt_resp.json()["error"]["code"], "request_timeout");
    assert_eq!(rt_resp.json()["error"]["retryable"], false);
    assert!(!h_rt.service.is_busy());
    release3.notify_waiters();

    // 4. Upstream 429 busy retries with backoff within backend_busy_timeout
    let h_busy = HarnessFixture::start(false, |cfg| {
        cfg.backend_busy_timeout = 1.0;
    })
    .await;
    let c_busy = h_busy.create_context(json!({"state": "busy"})).await;
    let cid_busy = c_busy["context_id"].as_str().unwrap().to_owned();
    let attempts = Arc::new(AtomicU64::new(0));
    {
        let attempts = attempts.clone();
        h_busy.backend.set_fault(move |_, path, _| {
            if path == "/v2/decisions" && attempts.fetch_add(1, Ordering::AcqRel) < 2 {
                Some(MockFault::Json(
                    StatusCode::TOO_MANY_REQUESTS,
                    json!({"error": {"code": "busy"}}),
                ))
            } else {
                None
            }
        });
    }
    let ok = h_busy
        .post_json(
            "/v1/decisions",
            &json!({"context_id": cid_busy, "questions": sample_questions()}),
        )
        .await;
    assert_eq!(ok.status, StatusCode::OK, "{}", ok.text());
    let ok_json = ok.json();
    assert_eq!(attempts.load(Ordering::Acquire), 3);
    assert_eq!(
        ok_json["execution"],
        json!({"decision_batches": 1, "busy_retries": 2})
    );
    assert!(ok_json["timing"]["backoff_ms"].as_f64().unwrap() >= 100.0);
    assert!(
        ok_json["timing"]["orchestration_ms"].as_f64().unwrap()
            >= ok_json["timing"]["backoff_ms"].as_f64().unwrap()
    );

    // Non-busy 429 and 503 are NOT retried even with backend_busy_timeout=1.0
    for (status, code) in [
        (StatusCode::TOO_MANY_REQUESTS, "unknown_refusal"),
        (StatusCode::SERVICE_UNAVAILABLE, "unavailable"),
    ] {
        h_busy.backend.set_fault(move |_, path, _| {
            if path == "/v2/decisions" {
                Some(MockFault::Json(status, json!({"error": {"code": code}})))
            } else {
                None
            }
        });
        let before = h_busy.backend.request_count();
        let resp = h_busy
            .post_json(
                "/v1/decisions",
                &json!({"context_id": cid_busy, "questions": sample_questions()}),
            )
            .await;
        assert_eq!(resp.status, status);
        assert_eq!(h_busy.backend.request_count(), before + 1);
    }

    // Finite busy budget expires cleanly
    let h_short = HarnessFixture::start(false, |cfg| {
        cfg.backend_busy_timeout = 0.02;
    })
    .await;
    let c_short = h_short.create_context(json!({"state": "short"})).await;
    let cid_short = c_short["context_id"].as_str().unwrap().to_owned();
    h_short.backend.set_fault(|_, path, _| {
        if path == "/v2/decisions" {
            Some(MockFault::Json(
                StatusCode::TOO_MANY_REQUESTS,
                json!({"error": {"code": "busy"}}),
            ))
        } else {
            None
        }
    });
    let before = h_short.backend.request_count();
    let resp = h_short
        .post_json(
            "/v1/decisions",
            &json!({"context_id": cid_short, "questions": sample_questions()}),
        )
        .await;
    assert_eq!(resp.status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(resp.json()["error"]["code"], "backend_busy");
    assert!(h_short.backend.request_count() - before >= 2);
}

#[tokio::test]
async fn question_batching_64_questions_oversized_choice_and_partial_failure() {
    let h = HarnessFixture::start(false, |_| {}).await;

    // 64 questions split across two 32-question backend batches
    let resp = h
        .post_json(
            "/v1/decisions",
            &json!({"state": "support tickets", "questions": many_questions(64)}),
        )
        .await;
    assert_eq!(resp.status, StatusCode::OK, "{}", resp.text());
    let result = resp.json();
    let batch_sizes: Vec<usize> = h
        .backend
        .requests()
        .into_iter()
        .filter(|(_, p, _)| p == "/v2/decisions")
        .map(|(_, _, b)| b.unwrap()["questions"].as_object().unwrap().len())
        .collect();
    assert_eq!(batch_sizes, vec![32, 32]);
    assert_eq!(
        result["execution"],
        json!({"decision_batches": 2, "busy_retries": 0})
    );
    assert_eq!(result["usage"]["output_tokens"], 0);
    assert_eq!(result["usage"]["input_tokens"], 64 * 12);
    assert_eq!(result["answers"].as_object().unwrap().len(), 64);
    assert_eq!(
        result["snapshot_usage"]["suffix_tokens"]
            .as_object()
            .unwrap()
            .len(),
        64
    );
    let expected_keys: Vec<String> = (0..64).map(|i| format!("q{i}")).collect();
    let actual_keys: Vec<String> = result["answers"]
        .as_object()
        .unwrap()
        .keys()
        .cloned()
        .collect();
    assert_eq!(actual_keys, expected_keys);

    // Discovered backend limit < 32
    let h_small = HarnessFixture::start(false, |_| {}).await;
    *h_small.backend.question_limit.lock().unwrap() = 2;
    let ctx = h_small
        .create_context(json!({"state": "small limit"}))
        .await;
    let small_resp = h_small
        .post_json(
            "/v1/decisions",
            &json!({"context_id": ctx["context_id"], "questions": many_questions(5)}),
        )
        .await;
    assert_eq!(small_resp.status, StatusCode::OK);
    assert_eq!(small_resp.json()["execution"]["decision_batches"], 3);
    let small_batches: Vec<usize> = h_small
        .backend
        .requests()
        .into_iter()
        .filter(|(_, p, _)| p == "/v2/decisions")
        .map(|(_, _, b)| b.unwrap()["questions"].as_object().unwrap().len())
        .collect();
    assert_eq!(small_batches, vec![2, 2, 1]);

    // 65 questions rejected before capture
    let h_cap = HarnessFixture::start(false, |_| {}).await;
    let over = h_cap
        .post_json(
            "/v1/decisions",
            &json!({"state": "state", "questions": many_questions(65)}),
        )
        .await;
    assert_eq!(over.status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(h_cap.backend.request_count(), 0);

    // 27-option choice forwarded intact (no tournament), backend returns budget_error
    let mut criteria = Map::new();
    for i in 0..27 {
        criteria.insert(format!("option{i}"), json!(format!("description {i}")));
    }
    let choice_27 = h_cap
        .post_json(
            "/v1/decisions",
            &json!({
                "state": "state",
                "questions": {"pick": {"type": "choice", "criteria": Value::Object(criteria.clone())}}
            }),
        )
        .await;
    assert_eq!(choice_27.status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(choice_27.json()["error"]["code"], "budget_error");
    let sent_decisions: Vec<Value> = h_cap
        .backend
        .requests()
        .into_iter()
        .filter(|(_, p, _)| p == "/v2/decisions")
        .filter_map(|(_, _, b)| b)
        .collect();
    assert_eq!(sent_decisions.len(), 1);
    assert_eq!(
        sent_decisions[0]["questions"]["pick"]["criteria"],
        Value::Object(criteria)
    );

    // Later batch snapshot loss -> 410 context_lost_after_progress, non-retryable, no partial answers
    let h_lost = HarnessFixture::start(false, |_| {}).await;
    let decision_calls = Arc::new(AtomicU64::new(0));
    {
        let decision_calls = decision_calls.clone();
        h_lost.backend.set_fault(move |_, path, _| {
            if path == "/v2/decisions" && decision_calls.fetch_add(1, Ordering::AcqRel) == 1 {
                Some(MockFault::Json(
                    StatusCode::NOT_FOUND,
                    json!({"error": {"code": "snapshot_not_found"}}),
                ))
            } else {
                None
            }
        });
    }
    let partial = h_lost
        .post_json(
            "/v1/decisions",
            &json!({"state": "state", "questions": many_questions(64)}),
        )
        .await;
    assert_eq!(partial.status, StatusCode::GONE);
    let partial_json = partial.json();
    assert!(partial_json.get("answers").is_none());
    assert_eq!(partial_json["error"]["code"], "context_lost_after_progress");
    assert_eq!(partial_json["error"]["retryable"], false);
    assert_eq!(h_lost.service.entry_count(), 0);
}

#[tokio::test]
async fn ttl_expiry_lru_eviction_cleanup_debt_and_shutdown_close() {
    // 1. Fixed TTL expiry + sweep
    let h = HarnessFixture::start(false, |cfg| {
        cfg.automatic_ttl = 10;
    })
    .await;
    let created = h
        .create_context(json!({"state": "expiring", "ttl_seconds": 10}))
        .await;
    let cid = created["context_id"].as_str().unwrap().to_owned();
    h.advance_clock(9.0);
    assert_eq!(
        h.post_json(
            "/v1/decisions",
            &json!({"context_id": cid, "questions": sample_questions()}),
        )
        .await
        .status,
        StatusCode::OK
    );
    h.advance_clock(1.0);
    let expired = h
        .post_json(
            "/v1/decisions",
            &json!({"context_id": cid, "questions": sample_questions()}),
        )
        .await;
    assert_eq!(expired.status, StatusCode::GONE);
    assert_eq!(expired.json()["error"]["code"], "context_expired");
    assert_eq!(h.backend.snap_count(), 1);
    h.service.sweep().await;
    assert_eq!(h.backend.snap_count(), 0);
    assert_eq!(h.service.entry_count(), 0);

    // Automatic TTL recapture
    let auto_body = json!({"state": "auto ttl", "questions": sample_questions()});
    let first = h.post_json("/v1/decisions", &auto_body).await;
    assert_eq!(first.status, StatusCode::OK);
    let cookie = cookie_pair_from_set_cookie(&first);
    h.advance_clock(9.0);
    let hit = h
        .post_json_with_cookie("/v1/decisions", &auto_body, Some(&cookie))
        .await;
    assert_eq!(hit.json()["context_usage"]["cache"], "hit");
    h.advance_clock(1.0);
    let recaptured = h
        .post_json_with_cookie("/v1/decisions", &auto_body, Some(&cookie))
        .await;
    assert_eq!(recaptured.json()["context_usage"]["cache"], "miss");
    assert_eq!(
        recaptured.json()["context_usage"]["capture_reason"],
        "expired_or_evicted"
    );
    assert_eq!(h.backend.snap_count(), 1);

    // 2. LRU eviction protects manual contexts
    let h_lru = HarnessFixture::start(false, |cfg| {
        cfg.max_contexts = 2;
    })
    .await;
    let manual = h_lru.create_context(json!({"state": "keep me"})).await;
    let manual_id = manual["context_id"].as_str().unwrap().to_owned();
    for i in 0..5 {
        let resp = h_lru
            .post_json(
                "/v1/decisions",
                &json!({"state": format!("auto {i}"), "questions": sample_questions()}),
            )
            .await;
        assert_eq!(resp.status, StatusCode::OK, "iter={i} {}", resp.text());
        assert_eq!(resp.json()["context_usage"]["cache"], "miss");
        assert!(h_lru.service.has_entry(&manual_id));
        assert_eq!(h_lru.service.entry_count(), 2);
        assert_eq!(h_lru.backend.snap_count(), 2);
    }

    // Graceful shutdown cleans up all snapshots
    h_lru.service.close().await;
    assert_eq!(h_lru.service.entry_count(), 0);
    assert_eq!(h_lru.backend.snap_count(), 0);

    // 3. Cleanup failure retains bounded debt and revokes handle
    let h_debt = HarnessFixture::start(false, |cfg| {
        cfg.max_contexts = 1;
    })
    .await;
    let one = h_debt.create_context(json!({"state": "debt"})).await;
    let one_id = one["context_id"].as_str().unwrap().to_owned();
    h_debt.backend.set_fault(|method, _, _| {
        if method == "DELETE" {
            Some(MockFault::Json(
                StatusCode::TOO_MANY_REQUESTS,
                json!({"error": {"code": "busy"}}),
            ))
        } else {
            None
        }
    });
    let del = h_debt.delete(&format!("/v1/contexts/{one_id}")).await;
    assert_eq!(del.status, StatusCode::TOO_MANY_REQUESTS);
    // Handle revoked immediately (410)
    let revoked = h_debt
        .post_json(
            "/v1/decisions",
            &json!({"context_id": one_id, "questions": sample_questions()}),
        )
        .await;
    assert_eq!(revoked.status, StatusCode::GONE);
    // Debt still occupies capacity (507)
    let full = h_debt
        .post_json("/v1/contexts", &json!({"state": "new"}))
        .await;
    assert_eq!(full.status, StatusCode::INSUFFICIENT_STORAGE);
    assert_eq!(full.json()["error"]["code"], "context_capacity");
    assert_eq!(h_debt.service.entry_count(), 1);
    // Once fault clears, sweep drains debt
    h_debt.backend.clear_fault();
    h_debt.service.sweep().await;
    assert_eq!(h_debt.service.entry_count(), 0);
    assert_eq!(h_debt.backend.snap_count(), 0);
}

#[cfg(unix)]
#[tokio::test]
async fn prepared_and_unprepared_startup_transition_contract() {
    let sha256 = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));

    let make_fixture = |model_id: &str, prepared_manifest: bool| {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let worker = root.join("worker");
        support::install_fixture_worker(&worker);
        let model = root.join("model");
        std::fs::write(&model, model_id).unwrap();
        let inventory = json!({"lib": sha256(b"fixture")});
        std::fs::create_dir(root.join("runtime")).unwrap();
        std::fs::write(root.join("runtime/lib"), b"fixture").unwrap();
        let mut manifest = json!({
            "schema_version": 2,
            "executable": "worker",
            "executable_sha256": support::fixture_worker_sha256(),
            "runtime_dir": "runtime",
            "runtime_sha256": inventory,
            "runtime_bundle_sha256": sha256(inventory.to_string().as_bytes()),
            "execution_mode": "full",
            "generated_tokens": 0,
            "callbacks_enabled": false,
            "llama_revision": "fixture"
        });
        if prepared_manifest {
            manifest["prepared_capability"] = json!(CAPABILITY);
        }
        let manifest_path = root.join("build.json");
        std::fs::write(&manifest_path, manifest.to_string()).unwrap();
        let config = NativeConfig {
            manifest: manifest_path,
            model,
            log: root.join("worker.log"),
            model_sha256: Some(sha256(model_id.as_bytes())),
            ..NativeConfig::default()
        };
        (dir, config)
    };

    let q = json!({"type": "choice", "criteria": {"yes": "Approve", "no": "Reject"}});
    let diag = Options {
        diagnostics: true,
        probe: false,
    };

    // 1. Prepared startup (Muse Glimmer + rubric-prefix-v1)
    let (_dir_p, cfg_p) = make_fixture(GLIMMER, true);
    let engine = Engine::start(cfg_p.clone()).await.unwrap();
    assert_eq!(engine.prepared_capability(), Some(CAPABILITY));
    let handle = engine.prepare("inspan", q.clone()).unwrap();
    let cold = engine
        .decide_prepared(&handle, "check", json!("alpha"), diag)
        .await
        .unwrap();
    let warm = engine
        .decide_prepared(&handle, "check", json!("beta"), diag)
        .await
        .unwrap();
    assert_eq!(
        cold["diagnostics"]["check"]["prompt_version"],
        PREPARED_VERSION
    );
    assert_eq!(cold["diagnostics"]["check"]["cache_cleared"], true);
    assert_eq!(warm["diagnostics"]["check"]["cache_cleared"], false);
    assert_eq!(cold["usage"]["output_tokens"], 0);
    assert_eq!(warm["usage"]["output_tokens"], 0);
    let runtime_sha = engine.profile()["runtime_sha256"].clone();
    engine.close().await;

    // 2. All 5 ordinary/unprepared startup fallback paths
    let (_dir_unprep, cfg_unprep) = make_fixture(GLIMMER, false);
    let (_dir_gemma, cfg_gemma) = make_fixture(GEMMA, true);
    let (dir_cal, mut cfg_cal) = make_fixture(GLIMMER, true);
    let cal_path = dir_cal.path().join("calibration.json");
    std::fs::write(
        &cal_path,
        json!({
            "model_sha256": sha256(GLIMMER.as_bytes()),
            "runtime_sha256": runtime_sha,
            "prompt_version": PROMPT_VERSION
        })
        .to_string(),
    )
    .unwrap();
    cfg_cal.calibration_table = Some(cal_path);

    let fallback_configs = [
        ("unprepared_manifest", cfg_unprep),
        ("non_glimmer", cfg_gemma),
        (
            "batched",
            NativeConfig {
                batched: true,
                ..cfg_p.clone()
            },
        ),
        (
            "no_share_prefix",
            NativeConfig {
                share_prefix: false,
                ..cfg_p
            },
        ),
        ("calibrated", cfg_cal),
    ];

    for (label, cfg) in fallback_configs {
        let e = Engine::start(cfg).await.unwrap();
        assert_eq!(e.prepared_capability(), None, "case={label}");
        assert_eq!(
            e.prepare("inspan", q.clone()).err().unwrap().code,
            "capability_unavailable",
            "case={label}"
        );
        let resp = e
            .decide(json!({"state": "note", "questions": {"q": q}}), diag)
            .await
            .unwrap();
        assert_eq!(
            resp["diagnostics"]["q"]["prompt_version"], PROMPT_VERSION,
            "case={label}"
        );
        assert_eq!(resp["diagnostics"]["q"]["reused_tokens"], 0, "case={label}");
        assert_eq!(resp["usage"]["output_tokens"], 0, "case={label}");
        e.close().await;
    }
}

#[cfg(feature = "cli")]
#[test]
fn cli_sidepull_gateway_help_and_invalid_config_exit_codes() {
    use std::process::Command;

    let bin = env!("CARGO_BIN_EXE_sidepull");
    let help = Command::new(bin)
        .args(["gateway", "--help"])
        .output()
        .unwrap();
    assert!(
        help.status.success(),
        "{}",
        String::from_utf8_lossy(&help.stderr)
    );
    let stdout = String::from_utf8_lossy(&help.stdout);
    for flag in [
        "--backend-url",
        "--backend-uds",
        "--host",
        "--port",
        "--max-contexts",
        "--request-timeout",
        "--snapshot-policy",
        "--automatic-ttl",
        "--max-waiting",
        "--queue-timeout",
        "--backend-busy-timeout",
    ] {
        assert!(stdout.contains(flag), "missing {flag} in help:\n{stdout}");
    }

    // Mutually exclusive --backend-url and --backend-uds -> exit code 2
    let conflict = Command::new(bin)
        .args([
            "gateway",
            "--backend-url",
            "http://127.0.0.1:8091",
            "--backend-uds",
            "/tmp/backend.sock",
        ])
        .output()
        .unwrap();
    assert_eq!(conflict.status.code(), Some(2));

    // Invalid backend URL -> exit code 2 with `error: ...` on stderr
    let bad_url = Command::new(bin)
        .args(["gateway", "--backend-url", "http://127.0.0.1:8091/v2"])
        .output()
        .unwrap();
    assert_eq!(bad_url.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&bad_url.stderr).contains("error:"));

    // Invalid host and port -> exit code 2
    for args in [
        vec!["gateway", "--host", "0.0.0.0"],
        vec!["gateway", "--port", "0"],
        vec!["gateway", "--automatic-ttl", "0"],
    ] {
        let out = Command::new(bin).args(&args).output().unwrap();
        assert_eq!(out.status.code(), Some(2), "args={args:?}");
    }
}

#[tokio::test]
async fn automatic_profile_identity_change_rebuilds_scope() {
    let h = HarnessFixture::start(false, |_| {}).await;
    let body = json!({
        "state": {"ticket": "charged twice"},
        "questions": sample_questions()
    });
    let first = h.post_json("/v1/decisions", &body).await;
    assert_eq!(first.status, StatusCode::OK, "{}", first.text());
    let cookie = cookie_pair_from_set_cookie(&first);
    let first_parent = first.json()["snapshot_usage"]["requested_parent"]
        .as_str()
        .unwrap()
        .to_owned();

    // Mutate backend prompt_version so profile identity changes while state stays identical
    *h.backend.prompt_version.lock().unwrap() = "unridden-gemma-context-v1-new".to_owned();

    let second = h
        .post_json_with_cookie("/v1/decisions", &body, Some(&cookie))
        .await;
    assert_eq!(second.status, StatusCode::OK, "{}", second.text());
    let second_json = second.json();
    assert_eq!(second_json["context_usage"]["cache"], "miss");
    assert_eq!(
        second_json["context_usage"]["capture_reason"],
        "state_or_profile_changed"
    );
    assert_ne!(
        second_json["snapshot_usage"]["requested_parent"],
        first_parent
    );
}
