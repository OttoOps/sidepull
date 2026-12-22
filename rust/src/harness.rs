//! Standalone HTTP/UDS context gateway over an existing `/v2` snapshot backend.
//!
//! Mirrors `unridden/harness/{__main__,schema,app,service}.py`: exposes only
//! `/health`, `/v1/models`, `/v1/contexts`, `/v1/contexts/{context_id}`, and
//! `/v1/decisions`, never proxying raw `/v2/*` routes.

use crate::{
    GEMMA,
    compiler::{clean, fields, render},
    native::hash,
    request_body,
};
use axum::{
    Json, Router,
    body::Bytes,
    extract::{Path, Request, State},
    http::{HeaderMap, HeaderValue, Method, Request as HttpRequest, StatusCode, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use clap::{Args, ValueEnum};
use http_body_util::{BodyExt, Full};
use hyper::client::conn::http1;
use hyper_util::rt::TokioIo;
use serde_json::{Map, Value, json};
use std::{
    collections::{HashMap, HashSet},
    fmt,
    io::Read,
    net::Ipv6Addr,
    path::PathBuf,
    sync::{
        Arc, Mutex as StdMutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tokio::sync::{Mutex as AsyncMutex, Semaphore};
use uuid::Uuid;

pub const DEFAULT_BACKEND_URL: &str = "http://127.0.0.1:8091";
pub const MAX_QUESTIONS: usize = 64;
pub const BACKEND_MAX_QUESTIONS: usize = 32;
pub const MAX_TTL_SECONDS: u64 = 86_400;
pub const SESSION_COOKIE: &str = "unridden_context";
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_BUSY_ATTEMPTS: usize = 20;

/// Configuration validation error returned when constructing a [`HarnessService`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigError(String);

impl ConfigError {
    fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }

    pub fn message(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ConfigError {}

/// Gateway error serialized as `{"error": {"code", "message", "retryable"}}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HarnessError {
    pub status: u16,
    pub code: &'static str,
    pub message: &'static str,
    pub retryable: bool,
}

impl HarnessError {
    pub const fn new(
        status: u16,
        code: &'static str,
        message: &'static str,
        retryable: bool,
    ) -> Self {
        Self {
            status,
            code,
            message,
            retryable,
        }
    }

    fn invalid_request() -> Self {
        Self::new(422, "invalid_request", "request schema is invalid", false)
    }

    fn unsupported_content() -> Self {
        Self::new(
            422,
            "unsupported_content",
            "state or question text contains model control tokens",
            false,
        )
    }

    fn protocol_error() -> Self {
        Self::new(
            502,
            "backend_protocol_error",
            "backend response is invalid",
            false,
        )
    }

    fn busy(message: &'static str) -> Self {
        Self::new(429, "busy", message, true)
    }

    pub fn body(&self) -> Value {
        json!({
            "error": {
                "code": self.code,
                "message": self.message,
                "retryable": self.retryable,
            }
        })
    }
}

impl fmt::Display for HarnessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for HarnessError {}

impl IntoResponse for HarnessError {
    fn into_response(self) -> Response {
        let status = StatusCode::from_u16(self.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        let mut response = (status, Json(self.body())).into_response();
        response
            .headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
        response
    }
}

/// Configuration for the standalone HTTP/UDS gateway, mirroring `unridden/harness/service.py`.
#[derive(Clone, Debug, PartialEq)]
pub struct HarnessConfig {
    pub backend_url: String,
    pub backend_uds: Option<PathBuf>,
    pub max_contexts: usize,
    pub max_request_bytes: usize,
    pub max_response_bytes: usize,
    pub request_timeout: f64,
    pub cleanup_interval: f64,
    pub cleanup_timeout: f64,
    pub shutdown_timeout: f64,
    pub automatic_ttl: u64,
    pub automatic_enabled: bool,
    pub max_waiting: usize,
    pub queue_timeout: f64,
    pub backend_busy_timeout: f64,
}

impl Default for HarnessConfig {
    fn default() -> Self {
        Self {
            backend_url: DEFAULT_BACKEND_URL.to_owned(),
            backend_uds: None,
            max_contexts: 64,
            max_request_bytes: 1024 * 1024,
            max_response_bytes: 4 * 1024 * 1024,
            request_timeout: 180.0,
            cleanup_interval: 5.0,
            cleanup_timeout: 2.0,
            shutdown_timeout: 5.0,
            automatic_ttl: 600,
            automatic_enabled: true,
            max_waiting: 16,
            queue_timeout: 5.0,
            backend_busy_timeout: 5.0,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ParsedOrigin {
    pub(crate) https: bool,
    pub(crate) host: String,
    pub(crate) port: u16,
    pub(crate) host_header: String,
    pub(crate) normalized_origin: String,
}

#[derive(Clone, Debug)]
struct ValidatedTimeouts {
    request: Duration,
    cleanup_interval: Duration,
    cleanup: Duration,
    shutdown: Duration,
    queue: Duration,
    backend_busy: Duration,
}

#[derive(Clone, Debug)]
enum UpstreamEndpoint {
    Http {
        host: String,
        port: u16,
        host_header: String,
    },
    Https {
        origin: String,
    },
    #[cfg(unix)]
    Uds {
        path: PathBuf,
        host_header: String,
    },
}

pub(crate) fn parse_origin(raw: &str) -> std::result::Result<ParsedOrigin, ConfigError> {
    let bad = || ConfigError::new("backend_url must be an HTTP(S) origin");
    if raw.is_empty()
        || raw
            .bytes()
            .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
    {
        return Err(bad());
    }
    let Some((raw_scheme, rest)) = raw.split_once("://") else {
        return Err(bad());
    };
    let https = if raw_scheme.eq_ignore_ascii_case("http") {
        false
    } else if raw_scheme.eq_ignore_ascii_case("https") {
        true
    } else {
        return Err(bad());
    };
    if rest.contains('?') || rest.contains('#') {
        return Err(bad());
    }
    let authority = match rest.split_once('/') {
        Some((auth, "")) => auth,
        Some(_) => return Err(bad()),
        None => rest,
    };
    if authority.is_empty() || authority.contains('@') {
        return Err(bad());
    }
    let default_port = if https { 443 } else { 80 };
    let (host, port, explicit_port, is_ipv6) = if let Some(after_open) = authority.strip_prefix('[')
    {
        let Some((addr_str, tail)) = after_open.split_once(']') else {
            return Err(bad());
        };
        if addr_str.parse::<Ipv6Addr>().is_err() {
            return Err(bad());
        }
        if tail.is_empty() {
            (addr_str.to_owned(), default_port, false, true)
        } else if let Some(port_str) = tail.strip_prefix(':') {
            let port = parse_port(port_str).ok_or_else(bad)?;
            (addr_str.to_owned(), port, true, true)
        } else {
            return Err(bad());
        }
    } else {
        let (host_part, port, explicit_port) = match authority.split_once(':') {
            Some((h, port_str)) => {
                if port_str.contains(':') {
                    return Err(bad());
                }
                let port = parse_port(port_str).ok_or_else(bad)?;
                (h, port, true)
            }
            None => (authority, default_port, false),
        };
        if host_part.is_empty()
            || !host_part
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-'))
        {
            return Err(bad());
        }
        (host_part.to_owned(), port, explicit_port, false)
    };
    let host_for_header = if is_ipv6 {
        format!("[{host}]")
    } else {
        host.clone()
    };
    let host_header = if explicit_port {
        format!("{host_for_header}:{port}")
    } else {
        host_for_header.clone()
    };
    let scheme = if https { "https" } else { "http" };
    let normalized_origin = format!("{scheme}://{host_header}");
    Ok(ParsedOrigin {
        https,
        host,
        port,
        host_header,
        normalized_origin,
    })
}

fn parse_port(raw: &str) -> Option<u16> {
    if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let port = raw.parse::<u16>().ok()?;
    (port >= 1).then_some(port)
}

fn positive_duration(value: f64) -> std::result::Result<Duration, ConfigError> {
    if !value.is_finite() {
        return Err(ConfigError::new("harness timeouts must be finite"));
    }
    if value <= 0.0 {
        return Err(ConfigError::new(
            "harness limits and timeouts must be positive",
        ));
    }
    Duration::try_from_secs_f64(value)
        .map_err(|_| ConfigError::new("harness timeouts must be finite"))
}

fn nonnegative_duration(value: f64) -> std::result::Result<Duration, ConfigError> {
    if !value.is_finite() || value < 0.0 {
        return Err(ConfigError::new(
            "queue limits and busy timeouts must be finite/nonnegative",
        ));
    }
    Duration::try_from_secs_f64(value)
        .map_err(|_| ConfigError::new("queue limits and busy timeouts must be finite/nonnegative"))
}

impl HarnessConfig {
    /// Validate all origin, limit, timeout, TTL, and UDS path invariants.
    pub fn validate(&self) -> std::result::Result<(), ConfigError> {
        self.validate_internal().map(|_| ())
    }

    fn validate_internal(
        &self,
    ) -> std::result::Result<(UpstreamEndpoint, ValidatedTimeouts), ConfigError> {
        let origin = parse_origin(&self.backend_url)?;
        if self.max_contexts == 0 || self.max_request_bytes == 0 || self.max_response_bytes == 0 {
            return Err(ConfigError::new(
                "harness limits and timeouts must be positive",
            ));
        }
        let request = positive_duration(self.request_timeout)?;
        let cleanup_interval = positive_duration(self.cleanup_interval)?;
        let cleanup = positive_duration(self.cleanup_timeout)?;
        let shutdown = positive_duration(self.shutdown_timeout)?;
        if let Some(uds) = &self.backend_uds {
            #[cfg(unix)]
            {
                let raw = uds.to_str().ok_or_else(|| {
                    ConfigError::new("backend_uds must be an absolute Unix socket path")
                })?;
                if !raw.starts_with('/') {
                    return Err(ConfigError::new(
                        "backend_uds must be an absolute Unix socket path",
                    ));
                }
                if origin.https {
                    return Err(ConfigError::new(
                        "https backend_url cannot be combined with backend_uds",
                    ));
                }
            }
            #[cfg(not(unix))]
            {
                let _ = uds;
                return Err(ConfigError::new(
                    "backend_uds is only supported on Unix platforms",
                ));
            }
        }
        if !(1..=MAX_TTL_SECONDS).contains(&self.automatic_ttl) {
            return Err(ConfigError::new("automatic_ttl must be within one day"));
        }
        let queue = nonnegative_duration(self.queue_timeout)?;
        let backend_busy = nonnegative_duration(self.backend_busy_timeout)?;

        let endpoint = match &self.backend_uds {
            #[cfg(unix)]
            Some(path) => UpstreamEndpoint::Uds {
                path: path.clone(),
                host_header: origin.host_header,
            },
            #[cfg(not(unix))]
            Some(_) => unreachable!(),
            None if origin.https => UpstreamEndpoint::Https {
                origin: origin.normalized_origin,
            },
            None => UpstreamEndpoint::Http {
                host: origin.host,
                port: origin.port,
                host_header: origin.host_header,
            },
        };

        Ok((
            endpoint,
            ValidatedTimeouts {
                request,
                cleanup_interval,
                cleanup,
                shutdown,
                queue,
                backend_busy,
            },
        ))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum GatewayHost {
    #[default]
    #[value(name = "127.0.0.1")]
    Ipv4Loopback,
    #[value(name = "::1")]
    Ipv6Loopback,
}

impl GatewayHost {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ipv4Loopback => "127.0.0.1",
            Self::Ipv6Loopback => "::1",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum SnapshotPolicy {
    #[default]
    Auto,
    Manual,
}

/// CLI arguments for `sidepull gateway`, matching `unridden/harness/__main__.py`.
#[derive(Args, Clone, Debug)]
pub struct GatewayArgs {
    /// Upstream /v2 snapshot backend HTTP(S) origin [default: http://127.0.0.1:8091].
    #[arg(long, conflicts_with = "backend_uds")]
    pub backend_url: Option<String>,
    /// Absolute path to a local Unix socket serving the /v2 snapshot backend.
    #[arg(long, conflicts_with = "backend_url")]
    pub backend_uds: Option<PathBuf>,
    /// Local loopback address to bind.
    #[arg(long, value_enum, default_value_t = GatewayHost::Ipv4Loopback)]
    pub host: GatewayHost,
    /// Local TCP port to bind (1 to 65535).
    #[arg(long, default_value_t = 8092, value_parser = clap::value_parser!(u16).range(1..=65535))]
    pub port: u16,
    /// Maximum tracked contexts (manual + automatic + cleanup debt).
    #[arg(long, default_value_t = 64)]
    pub max_contexts: usize,
    /// End-to-end request time budget in seconds.
    #[arg(long, default_value_t = 180.0)]
    pub request_timeout: f64,
    /// Whether automatic cookie-scoped contexts are enabled on /v1/decisions.
    #[arg(long, value_enum, default_value_t = SnapshotPolicy::Auto)]
    pub snapshot_policy: SnapshotPolicy,
    /// Fixed TTL in seconds for automatic contexts (1 to 86400).
    #[arg(long, default_value_t = 600)]
    pub automatic_ttl: u64,
    /// Maximum number of requests allowed to wait behind the active operation.
    #[arg(long, default_value_t = 16)]
    pub max_waiting: usize,
    /// Maximum seconds a request waits in the admission queue before 429 busy.
    #[arg(long, default_value_t = 5.0)]
    pub queue_timeout: f64,
    /// Maximum seconds to retry upstream 429 busy refusals with backoff.
    #[arg(long, default_value_t = 5.0)]
    pub backend_busy_timeout: f64,
}

impl GatewayArgs {
    pub fn into_config(&self) -> std::result::Result<HarnessConfig, ConfigError> {
        let config = HarnessConfig {
            backend_url: self
                .backend_url
                .clone()
                .unwrap_or_else(|| DEFAULT_BACKEND_URL.to_owned()),
            backend_uds: self.backend_uds.clone(),
            max_contexts: self.max_contexts,
            request_timeout: self.request_timeout,
            automatic_enabled: self.snapshot_policy == SnapshotPolicy::Auto,
            automatic_ttl: self.automatic_ttl,
            max_waiting: self.max_waiting,
            queue_timeout: self.queue_timeout,
            backend_busy_timeout: self.backend_busy_timeout,
            ..HarnessConfig::default()
        };
        config.validate()?;
        Ok(config)
    }
}

struct AbortOnDrop(tokio::task::JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

struct WaitGuard<'a>(&'a AtomicUsize);

impl<'a> WaitGuard<'a> {
    fn new(counter: &'a AtomicUsize) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(counter)
    }
}

impl Drop for WaitGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

enum TransportError {
    Timeout,
    Unavailable,
    Protocol,
}

impl From<TransportError> for HarnessError {
    fn from(error: TransportError) -> Self {
        match error {
            TransportError::Timeout => HarnessError::new(
                504,
                "backend_timeout",
                "backend request timed out; its outcome is unknown",
                false,
            ),
            TransportError::Unavailable => HarnessError::new(
                503,
                "backend_unavailable",
                "backend connection failed; its outcome may be unknown",
                false,
            ),
            TransportError::Protocol => HarnessError::protocol_error(),
        }
    }
}

async fn exchange_http1<S>(
    stream: S,
    method: Method,
    path: &str,
    host_header: &str,
    body: Option<Vec<u8>>,
    max_response_bytes: usize,
) -> std::result::Result<(StatusCode, Vec<u8>), TransportError>
where
    S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static,
{
    let io = TokioIo::new(stream);
    let (mut sender, conn) = http1::handshake(io)
        .await
        .map_err(|_| TransportError::Unavailable)?;
    let conn_guard = AbortOnDrop(tokio::spawn(async move {
        let _ = conn.await;
    }));

    let mut builder = HttpRequest::builder()
        .method(method)
        .uri(path)
        .header(header::HOST, host_header)
        .header(header::ACCEPT, "application/json")
        .header(header::CONNECTION, "close");

    let payload = match body {
        Some(bytes) => {
            builder = builder
                .header(header::CONTENT_TYPE, "application/json")
                .header(header::CONTENT_LENGTH, bytes.len());
            Full::new(Bytes::from(bytes))
        }
        None => Full::new(Bytes::new()),
    };
    let request = builder
        .body(payload)
        .map_err(|_| TransportError::Protocol)?;
    let response = sender
        .send_request(request)
        .await
        .map_err(|_| TransportError::Unavailable)?;

    let status = response.status();
    if let Some(len) = response
        .headers()
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<usize>().ok())
        && len > max_response_bytes
    {
        return Err(TransportError::Protocol);
    }

    let mut incoming = response.into_body();
    let mut out = Vec::new();
    while let Some(frame_res) = incoming.frame().await {
        let frame = frame_res.map_err(|_| TransportError::Unavailable)?;
        if let Some(data) = frame.data_ref() {
            if out.len().saturating_add(data.len()) > max_response_bytes {
                return Err(TransportError::Protocol);
            }
            out.extend_from_slice(data);
        }
    }
    drop(conn_guard);
    Ok((status, out))
}

async fn exchange_https(
    origin: String,
    method: Method,
    path: String,
    body: Option<Vec<u8>>,
    request_timeout: Duration,
    max_response_bytes: usize,
) -> std::result::Result<(StatusCode, Vec<u8>), TransportError> {
    let url = format!("{origin}{path}");
    let connect_timeout = CONNECT_TIMEOUT.min(request_timeout);
    let handle = tokio::task::spawn_blocking(move || {
        let config = ureq::Agent::config_builder()
            .https_only(true)
            .http_status_as_error(false)
            .proxy(None)
            .max_redirects(0)
            .max_redirects_will_error(false)
            .timeout_connect(Some(connect_timeout))
            .timeout_global(Some(request_timeout))
            .build();
        let agent: ureq::Agent = config.into();
        let response = match method {
            Method::GET => agent.get(&url).header("accept", "application/json").call(),
            Method::DELETE => agent
                .delete(&url)
                .header("accept", "application/json")
                .call(),
            Method::POST => agent
                .post(&url)
                .header("accept", "application/json")
                .header("content-type", "application/json")
                .send(body.unwrap_or_default()),
            _ => return Err(TransportError::Protocol),
        };
        let mut response = match response {
            Ok(res) => res,
            Err(ureq::Error::Timeout(_)) => return Err(TransportError::Timeout),
            Err(ureq::Error::Io(ref err))
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
                ) =>
            {
                return Err(TransportError::Timeout);
            }
            Err(_) => return Err(TransportError::Unavailable),
        };
        let status = StatusCode::from_u16(response.status().as_u16())
            .map_err(|_| TransportError::Protocol)?;
        let mut out = Vec::new();
        let mut reader = response
            .body_mut()
            .as_reader()
            .take((max_response_bytes as u64).saturating_add(1));
        if let Err(err) = reader.read_to_end(&mut out) {
            if matches!(
                err.kind(),
                std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
            ) {
                return Err(TransportError::Timeout);
            }
            return Err(TransportError::Unavailable);
        }
        if out.len() > max_response_bytes {
            return Err(TransportError::Protocol);
        }
        Ok((status, out))
    });
    match tokio::time::timeout(request_timeout, handle).await {
        Ok(Ok(res)) => res,
        Ok(Err(_)) => Err(TransportError::Unavailable),
        Err(_) => Err(TransportError::Timeout),
    }
}

#[derive(Clone, Debug)]
struct BackendModel {
    id: String,
    profile: String,
    prompt_version: String,
    checkpoints: Vec<u64>,
    context_tokens: u64,
    questions: usize,
    operations: Vec<String>,
    readout_blocks: Vec<u64>,
}

impl BackendModel {
    fn checkpoint(&self) -> u64 {
        self.readout_blocks[0]
    }

    fn question_limit(&self) -> usize {
        BACKEND_MAX_QUESTIONS.min(self.questions)
    }

    fn to_advertisement(&self) -> Value {
        json!({
            "id": self.id,
            "profile": self.profile,
            "prompt_version": self.prompt_version,
            "limits": {
                "checkpoints": self.checkpoints,
                "context_tokens": self.context_tokens,
                "questions": self.questions,
            },
            "capabilities": {
                "operations": self.operations,
                "readout_blocks": self.readout_blocks,
                "generation": false,
            }
        })
    }
}

#[derive(Clone, Debug)]
struct ContextInfo {
    context_id: String,
    input_sha256: String,
    model: String,
    profile: String,
    prompt_version: String,
    completed_blocks: u64,
    expires_at: f64,
    capture_ms: f64,
    successful_decisions: u64,
}

impl ContextInfo {
    fn to_json(&self) -> Value {
        json!({
            "context_id": self.context_id,
            "input_sha256": self.input_sha256,
            "model": self.model,
            "profile": self.profile,
            "prompt_version": self.prompt_version,
            "completed_blocks": self.completed_blocks,
            "expires_at": self.expires_at,
            "capture_ms": self.capture_ms,
            "successful_decisions": self.successful_decisions,
        })
    }

    fn to_created_json(&self, timing: Value) -> Value {
        let mut obj = self.to_json();
        obj["timing"] = timing;
        obj
    }
}

#[derive(Clone, Debug)]
struct Entry {
    info: ContextInfo,
    snapshot_id: String,
    deadline: f64,
    retired: bool,
    automatic: bool,
    last_used: u64,
    question_limit: usize,
}

#[derive(Default)]
struct Registry {
    entries: HashMap<String, Entry>,
    use_sequence: u64,
}

struct Measurement {
    started: Instant,
    backend_seconds: f64,
    queue_seconds: f64,
    backoff_seconds: f64,
    busy_retries: u64,
}

impl Measurement {
    fn new(started: Instant) -> Self {
        Self {
            started,
            backend_seconds: 0.0,
            queue_seconds: 0.0,
            backoff_seconds: 0.0,
            busy_retries: 0,
        }
    }

    fn finish(&self) -> Value {
        let elapsed = self.started.elapsed().as_secs_f64();
        let local =
            (elapsed - self.backend_seconds - self.queue_seconds - self.backoff_seconds).max(0.0);
        json!({
            "orchestration_ms": elapsed * 1000.0,
            "backend_http_ms": self.backend_seconds * 1000.0,
            "local_ms": local * 1000.0,
            "queue_ms": self.queue_seconds * 1000.0,
            "backoff_ms": self.backoff_seconds * 1000.0,
        })
    }
}

#[derive(Clone, Debug)]
struct ValidatedContextCreate {
    state: Value,
    instructions: Option<String>,
    ttl_seconds: u64,
}

impl ValidatedContextCreate {
    fn effective_state(&self) -> Value {
        match &self.instructions {
            None => self.state.clone(),
            Some(text) => json!({
                "invariant_instructions": text,
                "state": self.state,
            }),
        }
    }
}

#[derive(Clone, Debug)]
struct ValidatedQuestion {
    kind: &'static str,
    wire: Value,
}

#[derive(Clone, Debug)]
struct ValidatedDecision {
    context_id: String,
    questions: Vec<(String, ValidatedQuestion)>,
}

#[derive(Clone, Debug)]
struct ValidatedAutomaticDecision {
    model: String,
    state: Value,
    instructions: Option<String>,
    questions: Vec<(String, ValidatedQuestion)>,
}

enum DecisionRequestBody {
    Manual(ValidatedDecision),
    Automatic(ValidatedAutomaticDecision),
}

type ClockFn = Arc<dyn Fn() -> f64 + Send + Sync>;

/// Single-process context lifecycle gateway over an upstream `/v2` HTTP/UDS backend.
pub struct HarnessService {
    config: HarnessConfig,
    endpoint: UpstreamEndpoint,
    timeouts: ValidatedTimeouts,
    monotonic: ClockFn,
    wall_time: ClockFn,
    registry: StdMutex<Registry>,
    admission: AsyncMutex<()>,
    wait_slots: Semaphore,
    waiting_count: AtomicUsize,
}

impl HarnessService {
    /// Construct a validated gateway service using system monotonic and wall clocks.
    pub fn new(config: HarnessConfig) -> std::result::Result<Self, ConfigError> {
        let origin_instant = Instant::now();
        let monotonic: ClockFn = Arc::new(move || origin_instant.elapsed().as_secs_f64());
        let wall_time: ClockFn = Arc::new(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs_f64()
        });
        Self::with_clock(config, monotonic, wall_time)
    }

    /// Construct a validated gateway service with injectable monotonic and wall clocks.
    pub fn with_clock(
        config: HarnessConfig,
        monotonic: ClockFn,
        wall_time: ClockFn,
    ) -> std::result::Result<Self, ConfigError> {
        let (endpoint, timeouts) = config.validate_internal()?;
        let max_waiting = config.max_waiting;
        Ok(Self {
            config,
            endpoint,
            timeouts,
            monotonic,
            wall_time,
            registry: StdMutex::new(Registry::default()),
            admission: AsyncMutex::new(()),
            wait_slots: Semaphore::new(max_waiting),
            waiting_count: AtomicUsize::new(0),
        })
    }

    pub fn config(&self) -> &HarnessConfig {
        &self.config
    }

    pub fn is_busy(&self) -> bool {
        self.admission.try_lock().is_err()
    }

    pub fn waiting(&self) -> usize {
        self.waiting_count.load(Ordering::Acquire)
    }

    pub fn entry_count(&self) -> usize {
        self.lock_registry().entries.len()
    }

    pub fn has_entry(&self, context_id: &str) -> bool {
        self.lock_registry().entries.contains_key(context_id)
    }

    fn lock_registry(&self) -> std::sync::MutexGuard<'_, Registry> {
        self.registry
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn now_monotonic(&self) -> f64 {
        (self.monotonic)()
    }

    fn now_wall(&self) -> f64 {
        (self.wall_time)()
    }

    async fn wait_for_admission(
        &self,
        measurement: &mut Measurement,
    ) -> std::result::Result<tokio::sync::MutexGuard<'_, ()>, HarnessError> {
        if self.config.max_waiting == 0 || self.timeouts.queue.is_zero() {
            return Err(HarnessError::busy("harness capacity is busy"));
        }
        let _slot = self
            .wait_slots
            .try_acquire()
            .map_err(|_| HarnessError::busy("harness capacity is busy"))?;
        let _wait_guard = WaitGuard::new(&self.waiting_count);
        let guard = tokio::time::timeout(self.timeouts.queue, self.admission.lock())
            .await
            .map_err(|_| HarnessError::busy("harness wait budget was exhausted"))?;
        measurement.queue_seconds = measurement.started.elapsed().as_secs_f64();
        Ok(guard)
    }

    async fn run_admitted<F, Fut, T>(&self, operation: F) -> std::result::Result<T, HarnessError>
    where
        F: FnOnce(Measurement) -> Fut,
        Fut: std::future::Future<Output = std::result::Result<T, HarnessError>>,
    {
        let mut measurement = Measurement::new(Instant::now());
        let guard = if self.waiting_count.load(Ordering::Acquire) == 0 {
            match self.admission.try_lock() {
                Ok(guard) => guard,
                Err(_) => self.wait_for_admission(&mut measurement).await?,
            }
        } else {
            self.wait_for_admission(&mut measurement).await?
        };
        let outcome = tokio::time::timeout(self.timeouts.request, operation(measurement)).await;
        drop(guard);
        match outcome {
            Ok(result) => result,
            Err(_) => Err(HarnessError::new(
                504,
                "request_timeout",
                "operation exceeded its time budget; its outcome may be incomplete",
                false,
            )),
        }
    }

    async fn call_upstream(
        &self,
        method: Method,
        path: &str,
        measurement: &mut Measurement,
        body: Option<&Value>,
        per_call_timeout: Option<Duration>,
    ) -> std::result::Result<Value, HarnessError> {
        let deadline = Instant::now() + self.timeouts.backend_busy;
        for attempt in 0..MAX_BUSY_ATTEMPTS {
            match self
                .call_upstream_once(method.clone(), path, measurement, body, per_call_timeout)
                .await
            {
                Ok(value) => return Ok(value),
                Err(error) => {
                    let now = Instant::now();
                    let remaining = deadline.saturating_duration_since(now);
                    if error.code != "backend_busy"
                        || remaining.is_zero()
                        || attempt == MAX_BUSY_ATTEMPTS - 1
                    {
                        return Err(error);
                    }
                    measurement.busy_retries += 1;
                    let step_ms = 50u64 << attempt.min(3);
                    let delay = Duration::from_millis(step_ms.min(250)).min(remaining);
                    let sleep_started = Instant::now();
                    tokio::time::sleep(delay).await;
                    measurement.backoff_seconds += sleep_started.elapsed().as_secs_f64();
                }
            }
        }
        Err(HarnessError::protocol_error())
    }

    async fn call_upstream_once(
        &self,
        method: Method,
        path: &str,
        measurement: &mut Measurement,
        body: Option<&Value>,
        per_call_timeout: Option<Duration>,
    ) -> std::result::Result<Value, HarnessError> {
        let started = Instant::now();
        let payload = match body {
            Some(value) => {
                Some(serde_json::to_vec(value).map_err(|_| HarnessError::protocol_error())?)
            }
            None => None,
        };
        let request_timeout = self.timeouts.request;
        let max_response_bytes = self.config.max_response_bytes;
        let raw_result = match &self.endpoint {
            UpstreamEndpoint::Http {
                host,
                port,
                host_header,
            } => {
                let connect_timeout = CONNECT_TIMEOUT.min(request_timeout);
                let fut = async {
                    let stream = tokio::time::timeout(
                        connect_timeout,
                        tokio::net::TcpStream::connect((host.as_str(), *port)),
                    )
                    .await
                    .map_err(|_| TransportError::Timeout)?
                    .map_err(|_| TransportError::Unavailable)?;
                    exchange_http1(
                        stream,
                        method,
                        path,
                        host_header,
                        payload,
                        max_response_bytes,
                    )
                    .await
                };
                match per_call_timeout {
                    Some(limit) => tokio::time::timeout(limit, fut)
                        .await
                        .unwrap_or(Err(TransportError::Timeout)),
                    None => fut.await,
                }
            }
            #[cfg(unix)]
            UpstreamEndpoint::Uds {
                path: uds_path,
                host_header,
            } => {
                let connect_timeout = CONNECT_TIMEOUT.min(request_timeout);
                let fut = async {
                    let stream = tokio::time::timeout(
                        connect_timeout,
                        tokio::net::UnixStream::connect(uds_path),
                    )
                    .await
                    .map_err(|_| TransportError::Timeout)?
                    .map_err(|_| TransportError::Unavailable)?;
                    exchange_http1(
                        stream,
                        method,
                        path,
                        host_header,
                        payload,
                        max_response_bytes,
                    )
                    .await
                };
                match per_call_timeout {
                    Some(limit) => tokio::time::timeout(limit, fut)
                        .await
                        .unwrap_or(Err(TransportError::Timeout)),
                    None => fut.await,
                }
            }
            UpstreamEndpoint::Https { origin } => {
                exchange_https(
                    origin.clone(),
                    method,
                    path.to_owned(),
                    payload,
                    per_call_timeout.unwrap_or(request_timeout),
                    max_response_bytes,
                )
                .await
            }
        };
        measurement.backend_seconds += started.elapsed().as_secs_f64();

        let (status, bytes) = raw_result.map_err(HarnessError::from)?;
        let data: Value =
            serde_json::from_slice(&bytes).map_err(|_| HarnessError::protocol_error())?;
        if status != StatusCode::OK {
            return Err(map_upstream_error(status.as_u16(), &data));
        }
        Ok(data)
    }

    async fn fetch_model(
        &self,
        measurement: &mut Measurement,
        per_call_timeout: Option<Duration>,
    ) -> std::result::Result<BackendModel, HarnessError> {
        let data = self
            .call_upstream(
                Method::GET,
                "/v2/models",
                measurement,
                None,
                per_call_timeout,
            )
            .await?;
        parse_backend_catalog(&data)
    }

    /// Verify upstream `/health` and `/v2/models` catalog readiness.
    pub async fn health(&self) -> std::result::Result<Value, HarnessError> {
        let mut measurement = Measurement::new(Instant::now());
        let timeout = Some(self.timeouts.request);
        let data = self
            .call_upstream(Method::GET, "/health", &mut measurement, None, timeout)
            .await?;
        let ok = data
            .as_object()
            .and_then(|obj| obj.get("status"))
            .and_then(Value::as_str)
            == Some("ok");
        if !ok {
            return Err(HarnessError::protocol_error());
        }
        self.fetch_model(&mut measurement, timeout).await?;
        Ok(json!({"status": "ok", "backend": "ok"}))
    }

    /// Return the filtered `/v1/models` advertisement and gateway capability metadata.
    pub async fn models(&self) -> std::result::Result<Value, HarnessError> {
        let mut measurement = Measurement::new(Instant::now());
        let model = self
            .fetch_model(&mut measurement, Some(self.timeouts.request))
            .await?;
        Ok(json!({
            "models": [model.to_advertisement()],
            "harness": {
                "version": "decision-gateway-v1",
                "concurrency": 1,
                "max_waiting": self.config.max_waiting,
                "request_timeout_seconds": self.config.request_timeout,
                "queue_timeout_seconds": self.config.queue_timeout,
                "backend_busy_timeout_seconds": self.config.backend_busy_timeout,
                "max_questions": MAX_QUESTIONS,
                "backend_questions_per_batch": model.question_limit(),
                "max_contexts": self.config.max_contexts,
                "max_request_bytes": self.config.max_request_bytes,
                "max_ttl_seconds": MAX_TTL_SECONDS,
                "persistent_handles": false,
                "automatic_recapture": self.config.automatic_enabled,
                "explicit_context_recapture": false,
                "snapshot_policy": if self.config.automatic_enabled { "auto" } else { "manual" },
                "automatic_sessions": "cookie_scoped_latest_context",
                "automatic_ttl_seconds": self.config.automatic_ttl,
                "automatic_lost_snapshot_recaptures": 1,
            }
        }))
    }

    fn fingerprint(
        &self,
        body: &ValidatedContextCreate,
        model: &BackendModel,
    ) -> std::result::Result<String, HarnessError> {
        let backend_uds = self
            .config
            .backend_uds
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned());
        let identity = json!({
            "version": "explicit-context-v1",
            "state": body.effective_state(),
            "backend": self.config.backend_url.trim_end_matches('/'),
            "backend_uds": backend_uds,
            "model": model.id,
            "profile": model.profile,
            "prompt_version": model.prompt_version,
            "checkpoint": model.checkpoint(),
        });
        let rendered = render(&identity, "state", false).map_err(|err| {
            if err.code == "unsupported_content" {
                HarnessError::unsupported_content()
            } else {
                HarnessError::invalid_request()
            }
        })?;
        Ok(hash(rendered))
    }

    fn get_active_entry(&self, context_id: &str) -> std::result::Result<Entry, HarnessError> {
        let now = self.now_monotonic();
        let mut reg = self.lock_registry();
        let Some(entry) = reg.entries.get_mut(context_id) else {
            return Err(HarnessError::new(
                404,
                "context_not_found",
                "context is unknown",
                false,
            ));
        };
        if now >= entry.deadline {
            entry.retired = true;
        }
        if entry.retired {
            return Err(HarnessError::new(
                410,
                "context_expired",
                "context is expired or deleted; create a new one",
                false,
            ));
        }
        Ok(entry.clone())
    }

    /// Inspect metadata for an active context handle without acquiring inference admission.
    pub fn inspect(&self, context_id: &str) -> std::result::Result<Value, HarnessError> {
        if !is_valid_context_id(context_id) {
            return Err(HarnessError::invalid_request());
        }
        Ok(self.get_active_entry(context_id)?.info.to_json())
    }

    /// Capture an explicit immutable context (`POST /v1/contexts`).
    pub async fn create(&self, raw: Value) -> std::result::Result<Value, HarnessError> {
        let body = parse_context_create(&raw)?;
        self.run_admitted(|mut measurement| async move {
            let info = self
                .create_inner(&body, &mut measurement, None, false)
                .await?;
            Ok(info.to_created_json(measurement.finish()))
        })
        .await
    }

    async fn create_inner(
        &self,
        body: &ValidatedContextCreate,
        measurement: &mut Measurement,
        model: Option<BackendModel>,
        automatic: bool,
    ) -> std::result::Result<ContextInfo, HarnessError> {
        self.cleanup_inner(measurement, self.timeouts.cleanup).await;
        if automatic {
            let lru_victim = {
                let reg = self.lock_registry();
                if reg.entries.len() >= self.config.max_contexts {
                    reg.entries
                        .iter()
                        .filter(|(_, entry)| entry.automatic && !entry.retired)
                        .min_by_key(|(_, entry)| entry.last_used)
                        .map(|(id, _)| id.clone())
                } else {
                    None
                }
            };
            if let Some(oldest) = lru_victim {
                self.retire_deferred(&oldest, measurement).await;
            }
        }
        if self.lock_registry().entries.len() >= self.config.max_contexts {
            return Err(HarnessError::new(
                507,
                "context_capacity",
                "harness context capacity is exhausted",
                true,
            ));
        }
        let model = match model {
            Some(m) => m,
            None => self.fetch_model(measurement, None).await?,
        };
        let state = body.effective_state();
        let fingerprint = self.fingerprint(body, &model)?;
        let started = self.now_monotonic();
        let expires_at = self.now_wall() + body.ttl_seconds as f64;
        let before_capture = measurement.backend_seconds;
        let snapshot_req = json!({
            "model": GEMMA,
            "input": {"kind": "context", "state": state},
            "checkpoints": [model.checkpoint()],
            "persistence": "memory",
            "ttl_seconds": body.ttl_seconds,
        });
        let data = self
            .call_upstream(
                Method::POST,
                "/v2/snapshots",
                measurement,
                Some(&snapshot_req),
                None,
            )
            .await?;
        let snapshot_id = validate_snapshot_create_response(&data, model.checkpoint())?;
        let context_id = new_context_id();
        let info = ContextInfo {
            context_id: context_id.clone(),
            input_sha256: fingerprint,
            model: model.id.clone(),
            profile: model.profile.clone(),
            prompt_version: model.prompt_version.clone(),
            completed_blocks: model.checkpoint(),
            expires_at,
            capture_ms: (measurement.backend_seconds - before_capture) * 1000.0,
            successful_decisions: 0,
        };
        let entry = Entry {
            info: info.clone(),
            snapshot_id,
            deadline: started + body.ttl_seconds as f64,
            retired: false,
            automatic,
            last_used: 0,
            question_limit: model.question_limit(),
        };
        self.lock_registry()
            .entries
            .insert(context_id.clone(), entry);
        // A capture may itself exceed a very short TTL.
        self.get_active_entry(&context_id)?;
        Ok(info)
    }

    /// Evaluate questions against an explicit context handle.
    pub async fn decide(&self, raw: Value) -> std::result::Result<Value, HarnessError> {
        let body = parse_manual_decision(&raw)?;
        self.run_admitted(|mut measurement| async move {
            self.decide_inner(&body, &mut measurement).await
        })
        .await
    }

    async fn decide_inner(
        &self,
        body: &ValidatedDecision,
        measurement: &mut Measurement,
    ) -> std::result::Result<Value, HarnessError> {
        let entry = self.get_active_entry(&body.context_id)?;
        let limit = entry.question_limit.max(1);
        let mut responses: Vec<Value> = Vec::new();
        for chunk in body.questions.chunks(limit) {
            match self.ask_batch(&entry, chunk, measurement).await {
                Ok(batch_response) => responses.push(batch_response),
                Err(mut error) => {
                    if error.code == "snapshot_not_found" {
                        self.lock_registry().entries.remove(&body.context_id);
                        return Err(HarnessError::new(
                            410,
                            if responses.is_empty() {
                                "context_lost"
                            } else {
                                "context_lost_after_progress"
                            },
                            "backend snapshot was lost; no complete answer bundle returned",
                            false,
                        ));
                    }
                    if !responses.is_empty() {
                        error.retryable = false;
                    }
                    return Err(error);
                }
            }
        }
        let mut iter = responses.into_iter();
        let mut merged = iter.next().ok_or_else(HarnessError::protocol_error)?;
        let batch_count = 1 + iter.len();
        for additional in iter {
            merge_decision_responses(&mut merged, additional)?;
        }
        let (successful_decisions, capture_ms) = {
            let mut reg = self.lock_registry();
            reg.use_sequence += 1;
            let seq = reg.use_sequence;
            let Some(live) = reg.entries.get_mut(&body.context_id) else {
                return Err(HarnessError::new(
                    404,
                    "context_not_found",
                    "context is unknown",
                    false,
                ));
            };
            live.info.successful_decisions += 1;
            live.last_used = seq;
            (live.info.successful_decisions, live.info.capture_ms)
        };
        merged["context_usage"] = json!({
            "context_id": body.context_id,
            "successful_decisions": successful_decisions,
            "capture_ms": capture_ms,
            "amortized_capture_ms": capture_ms / successful_decisions as f64,
            "mode": "immutable_context",
            "capture_ms_this_request": 0.0,
        });
        merged["execution"] = json!({
            "decision_batches": batch_count,
            "busy_retries": measurement.busy_retries,
        });
        merged["timing"] = measurement.finish();
        Ok(merged)
    }

    async fn ask_batch(
        &self,
        entry: &Entry,
        questions: &[(String, ValidatedQuestion)],
        measurement: &mut Measurement,
    ) -> std::result::Result<Value, HarnessError> {
        let mut q_map = Map::with_capacity(questions.len());
        for (id, q) in questions {
            q_map.insert(id.clone(), q.wire.clone());
        }
        let payload = json!({
            "model": entry.info.model,
            "snapshot": {"id": entry.snapshot_id, "relationship": "followup"},
            "questions": Value::Object(q_map),
            "readout": {"completed_blocks": entry.info.completed_blocks},
            "save_result_snapshot": false,
        });
        let mut data = self
            .call_upstream(
                Method::POST,
                "/v2/decisions",
                measurement,
                Some(&payload),
                None,
            )
            .await?;
        validate_decision_response(&mut data, entry, questions)?;
        Ok(data)
    }

    /// Evaluate an inline-state decision request with cookie-scoped automatic caching.
    pub async fn automatic_decide(
        &self,
        raw: Value,
        cookie: Option<&str>,
    ) -> std::result::Result<(Value, String, u64), HarnessError> {
        let body = parse_automatic_decision(&raw)?;
        self.automatic_decide_validated(body, cookie).await
    }

    async fn automatic_decide_validated(
        &self,
        body: ValidatedAutomaticDecision,
        cookie: Option<&str>,
    ) -> std::result::Result<(Value, String, u64), HarnessError> {
        if !self.config.automatic_enabled {
            return Err(HarnessError::new(
                422,
                "manual_context_required",
                "manual policy requires creating a context and sending context_id",
                false,
            ));
        }
        if body.model != GEMMA {
            return Err(HarnessError::new(
                404,
                "unknown_model",
                "requested model is unavailable",
                false,
            ));
        }
        let cookie_owned = cookie.map(str::to_owned);
        self.run_admitted(|mut measurement| async move {
            let model = self.fetch_model(&mut measurement, None).await?;
            let context = ValidatedContextCreate {
                state: body.state,
                instructions: body.instructions,
                ttl_seconds: self.config.automatic_ttl,
            };
            let fingerprint = self.fingerprint(&context, &model)?;
            let mut reason = if cookie_owned.is_none() {
                "new_session"
            } else {
                "expired_or_evicted"
            };
            let now = self.now_monotonic();
            enum CookieAction {
                Miss,
                RetireExpired(String),
                RetireChanged(String),
                Hit(String),
            }
            let action = match cookie_owned.as_deref() {
                None => CookieAction::Miss,
                Some(cookie_id) => {
                    let mut reg = self.lock_registry();
                    match reg.entries.get_mut(cookie_id) {
                        Some(entry) if entry.automatic => {
                            if entry.retired || now >= entry.deadline {
                                CookieAction::RetireExpired(cookie_id.to_owned())
                            } else if entry.info.input_sha256 != fingerprint {
                                CookieAction::RetireChanged(cookie_id.to_owned())
                            } else {
                                entry.question_limit = model.question_limit();
                                CookieAction::Hit(entry.info.context_id.clone())
                            }
                        }
                        _ => CookieAction::Miss,
                    }
                }
            };
            let (mut hit, mut handle, mut captured) = match action {
                CookieAction::Hit(id) => {
                    reason = "same_stable_context";
                    (true, id, 0.0)
                }
                CookieAction::RetireExpired(id) => {
                    self.retire_deferred(&id, &mut measurement).await;
                    let created = self
                        .create_inner(&context, &mut measurement, Some(model), true)
                        .await?;
                    (false, created.context_id, created.capture_ms)
                }
                CookieAction::RetireChanged(id) => {
                    reason = "state_or_profile_changed";
                    self.retire_deferred(&id, &mut measurement).await;
                    let created = self
                        .create_inner(&context, &mut measurement, Some(model), true)
                        .await?;
                    (false, created.context_id, created.capture_ms)
                }
                CookieAction::Miss => {
                    let created = self
                        .create_inner(&context, &mut measurement, Some(model), true)
                        .await?;
                    (false, created.context_id, created.capture_ms)
                }
            };

            let first_attempt = self
                .decide_inner(
                    &ValidatedDecision {
                        context_id: handle.clone(),
                        questions: body.questions.clone(),
                    },
                    &mut measurement,
                )
                .await;

            let outcome = match first_attempt {
                Ok(result) => Ok(result),
                Err(error) if error.code == "context_lost" => {
                    // Definitive pre-inference snapshot loss: recapture once.
                    hit = false;
                    reason = "backend_lost";
                    let recreated = self
                        .create_inner(&context, &mut measurement, None, true)
                        .await?;
                    handle = recreated.context_id;
                    captured += recreated.capture_ms;
                    self.decide_inner(
                        &ValidatedDecision {
                            context_id: handle.clone(),
                            questions: body.questions,
                        },
                        &mut measurement,
                    )
                    .await
                }
                Err(error) => Err(error),
            };

            let mut result = match outcome {
                Ok(res) => res,
                Err(error) => {
                    if !hit && self.has_entry(&handle) {
                        self.retire_deferred(&handle, &mut measurement).await;
                    }
                    return Err(error);
                }
            };

            let (expires_at, deadline) = {
                let reg = self.lock_registry();
                let entry = reg
                    .entries
                    .get(&handle)
                    .ok_or_else(HarnessError::protocol_error)?;
                (entry.info.expires_at, entry.deadline)
            };
            if let Some(usage) = result["context_usage"].as_object_mut() {
                usage.remove("context_id");
                usage.insert("mode".to_owned(), json!("automatic_context"));
                usage.insert("cache".to_owned(), json!(if hit { "hit" } else { "miss" }));
                usage.insert("capture_reason".to_owned(), json!(reason));
                usage.insert("capture_ms_this_request".to_owned(), json!(captured));
                usage.insert("expires_at".to_owned(), json!(expires_at));
                usage.insert("session_transport".to_owned(), json!("cookie"));
            }
            result["timing"] = measurement.finish();
            let remaining = (deadline - self.now_monotonic()).trunc();
            let max_age = if remaining >= 1.0 {
                remaining as u64
            } else {
                1
            };
            Ok((result, handle, max_age))
        })
        .await
    }

    /// Delete a tracked context and its backing `/v2` snapshot.
    pub async fn delete(&self, context_id: &str) -> std::result::Result<Value, HarnessError> {
        if !is_valid_context_id(context_id) {
            return Err(HarnessError::invalid_request());
        }
        let id = context_id.to_owned();
        self.run_admitted(|mut measurement| async move {
            if !self.has_entry(&id) {
                return Err(HarnessError::new(
                    404,
                    "context_not_found",
                    "context is unknown",
                    false,
                ));
            }
            self.drop_entry(&id, &mut measurement).await?;
            Ok(json!({"deleted": id}))
        })
        .await
    }

    async fn retire_deferred(&self, context_id: &str, measurement: &mut Measurement) {
        {
            let mut reg = self.lock_registry();
            let Some(entry) = reg.entries.get_mut(context_id) else {
                return;
            };
            entry.retired = true;
        }
        let _ = tokio::time::timeout(
            self.timeouts.cleanup,
            self.drop_entry(context_id, measurement),
        )
        .await;
    }

    async fn drop_entry(
        &self,
        context_id: &str,
        measurement: &mut Measurement,
    ) -> std::result::Result<(), HarnessError> {
        let snapshot_id = {
            let mut reg = self.lock_registry();
            let Some(entry) = reg.entries.get_mut(context_id) else {
                return Ok(());
            };
            entry.retired = true;
            entry.snapshot_id.clone()
        };
        let path = format!("/v2/snapshots/{}", percent_encode_segment(&snapshot_id));
        match self
            .call_upstream(Method::DELETE, &path, measurement, None, None)
            .await
        {
            Ok(data) => {
                validate_deleted_response(&data, &snapshot_id)?;
            }
            Err(error) if error.code == "snapshot_not_found" => {}
            Err(error) => return Err(error),
        }
        self.lock_registry().entries.remove(context_id);
        Ok(())
    }

    async fn cleanup_inner(&self, measurement: &mut Measurement, budget: Duration) {
        let now = self.now_monotonic();
        let candidates: Vec<String> = {
            let reg = self.lock_registry();
            reg.entries
                .iter()
                .filter(|(_, entry)| entry.retired || now >= entry.deadline)
                .map(|(id, _)| id.clone())
                .collect()
        };
        if candidates.is_empty() {
            return;
        }
        let _ = tokio::time::timeout(budget, async {
            for id in candidates {
                if self.drop_entry(&id, measurement).await.is_err() {
                    break;
                }
            }
        })
        .await;
    }

    /// Best-effort background cleanup of expired and retired entries when idle.
    pub async fn sweep(&self) {
        if self.is_busy() || self.waiting() > 0 {
            return;
        }
        let Ok(_guard) = self.admission.try_lock() else {
            return;
        };
        let mut measurement = Measurement::new(Instant::now());
        self.cleanup_inner(&mut measurement, self.timeouts.cleanup)
            .await;
    }

    /// Retire and clean up all tracked contexts during graceful shutdown.
    pub async fn close(&self) {
        {
            let mut reg = self.lock_registry();
            for entry in reg.entries.values_mut() {
                entry.retired = true;
            }
        }
        let shutdown = self.timeouts.shutdown;
        let _ = tokio::time::timeout(shutdown, async {
            let _guard = self.admission.lock().await;
            let mut measurement = Measurement::new(Instant::now());
            self.cleanup_inner(&mut measurement, shutdown).await;
        })
        .await;
    }

    async fn dispatch_decision(
        &self,
        raw: Value,
        cookie: Option<&str>,
        secure: bool,
    ) -> std::result::Result<Response, HarnessError> {
        match parse_decision_body(&raw)? {
            DecisionRequestBody::Manual(decision) => {
                let value = self
                    .run_admitted(|mut measurement| async move {
                        self.decide_inner(&decision, &mut measurement).await
                    })
                    .await?;
                Ok((StatusCode::OK, Json(value)).into_response())
            }
            DecisionRequestBody::Automatic(auto) => {
                let (value, handle, max_age) =
                    self.automatic_decide_validated(auto, cookie).await?;
                let cookie_header = format_session_cookie(&handle, max_age, secure);
                let mut response = (StatusCode::OK, Json(value)).into_response();
                let header_value = HeaderValue::from_str(&cookie_header)
                    .map_err(|_| HarnessError::protocol_error())?;
                response
                    .headers_mut()
                    .insert(header::SET_COOKIE, header_value);
                Ok(response)
            }
        }
    }
}

/// Spawn a periodic background cleanup task that exits once `service` is dropped or aborted.
pub fn start_cleanup_task(service: &Arc<HarnessService>) -> tokio::task::JoinHandle<()> {
    let interval = service.timeouts.cleanup_interval;
    let weak = Arc::downgrade(service);
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(interval).await;
            let Some(live) = weak.upgrade() else {
                break;
            };
            live.sweep().await;
        }
    })
}

/// Build the Axum router exposing ONLY the front `/v1` gateway surface and `/health`.
pub fn harness_router(service: Arc<HarnessService>) -> Router {
    Router::new()
        .route(
            "/health",
            get(|State(s): State<Arc<HarnessService>>| async move { s.health().await.map(Json) }),
        )
        .route(
            "/v1/models",
            get(|State(s): State<Arc<HarnessService>>| async move { s.models().await.map(Json) }),
        )
        .route(
            "/v1/contexts",
            post(
                |State(s): State<Arc<HarnessService>>, req: Request| async move {
                    let body = read_json_body(req, s.config.max_request_bytes).await?;
                    let created = s.create(body).await?;
                    Ok::<_, HarnessError>((StatusCode::CREATED, Json(created)))
                },
            ),
        )
        .route(
            "/v1/contexts/{context_id}",
            get(
                |State(s): State<Arc<HarnessService>>, Path(id): Path<String>| async move {
                    s.inspect(&id).map(Json)
                },
            )
            .delete(
                |State(s): State<Arc<HarnessService>>, Path(id): Path<String>| async move {
                    s.delete(&id).await.map(Json)
                },
            ),
        )
        .route(
            "/v1/decisions",
            post(
                |State(s): State<Arc<HarnessService>>, req: Request| async move {
                    let secure = req.uri().scheme_str() == Some("https");
                    let cookie = extract_session_cookie(req.headers());
                    let body = read_json_body(req, s.config.max_request_bytes).await?;
                    s.dispatch_decision(body, cookie.as_deref(), secure).await
                },
            ),
        )
        .layer(axum::middleware::map_response(
            |mut res: Response| async move {
                res.headers_mut()
                    .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
                res
            },
        ))
        .with_state(service)
}

/// Run the standalone HTTP/UDS context gateway until SIGTERM/SIGINT, then clean up contexts.
pub async fn run_gateway(args: GatewayArgs) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let config = args.into_config()?;
    let service = Arc::new(HarnessService::new(config)?);
    let cleanup_task = start_cleanup_task(&service);
    let app = harness_router(service.clone());
    let listener = tokio::net::TcpListener::bind((args.host.as_str(), args.port)).await?;
    let serve_result = axum::serve(listener, app)
        .with_graceful_shutdown(crate::server::shutdown())
        .await;
    cleanup_task.abort();
    let _ = cleanup_task.await;
    service.close().await;
    serve_result?;
    Ok(())
}

fn format_session_cookie(handle: &str, max_age: u64, secure: bool) -> String {
    let mut cookie = format!(
        "{SESSION_COOKIE}={handle}; HttpOnly; Max-Age={max_age}; Path=/v1; SameSite=Strict"
    );
    if secure {
        cookie.push_str("; Secure");
    }
    cookie
}

fn extract_session_cookie(headers: &axum::http::HeaderMap) -> Option<String> {
    for raw in headers.get_all(header::COOKIE) {
        let Ok(text) = raw.to_str() else {
            continue;
        };
        for part in text.split(';') {
            if let Some(value) = part.trim().strip_prefix("unridden_context=") {
                let cleaned = value.trim().trim_matches('"');
                if !cleaned.is_empty() {
                    return Some(cleaned.to_owned());
                }
            }
        }
    }
    None
}

fn check_body_headers(headers: &HeaderMap, limit: usize) -> std::result::Result<(), HarnessError> {
    if !headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.split(';').next())
        .is_some_and(|s| s.trim().eq_ignore_ascii_case("application/json"))
    {
        return Err(HarnessError::new(
            415,
            "unsupported_media_type",
            "content-type must be application/json",
            false,
        ));
    }
    let mut seen_length: Option<usize> = None;
    for header_val in headers.get_all(header::CONTENT_LENGTH) {
        let parsed = header_val
            .to_str()
            .ok()
            .map(str::trim)
            .filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
            .and_then(|s| s.parse::<usize>().ok())
            .ok_or_else(|| {
                HarnessError::new(
                    400,
                    "invalid_content_length",
                    "invalid content-length",
                    false,
                )
            })?;
        if let Some(prev) = seen_length
            && prev != parsed
        {
            return Err(HarnessError::new(
                400,
                "invalid_content_length",
                "invalid content-length",
                false,
            ));
        }
        seen_length = Some(parsed);
        if parsed > limit {
            return Err(HarnessError::new(
                413,
                "request_too_large",
                "request body is too large",
                false,
            ));
        }
    }
    Ok(())
}

async fn read_json_body(req: Request, limit: usize) -> std::result::Result<Value, HarnessError> {
    let (head, body) = req.into_parts();
    if let Err(error) = check_body_headers(&head.headers, limit) {
        request_body::refuse(&head.headers, body);
        return Err(error);
    }
    let bytes = request_body::read(body, limit).await.ok_or_else(|| {
        HarnessError::new(413, "request_too_large", "request body is too large", false)
    })?;
    if bytes.is_empty() {
        return Err(HarnessError::new(
            400,
            "malformed_json",
            "request body is not valid JSON",
            false,
        ));
    }
    serde_json::from_slice(&bytes).map_err(|error| {
        let token = bytes
            .split(|b| *b == b'\n')
            .nth(error.line().saturating_sub(1))
            .and_then(|line| line.get(error.column().saturating_sub(1)..))
            .unwrap_or_default()
            .split(|b| b.is_ascii_whitespace() || matches!(*b, b',' | b']' | b'}'))
            .next()
            .unwrap_or_default();
        if matches!(token, b"NaN" | b"Infinity" | b"-Infinity")
            || error.to_string().starts_with("number out of range")
        {
            HarnessError::invalid_request()
        } else {
            HarnessError::new(
                400,
                "malformed_json",
                "request body is not valid JSON",
                false,
            )
        }
    })
}

fn is_valid_context_id(id: &str) -> bool {
    id.len() == 52
        && id.starts_with("ctx_")
        && id[4..]
            .bytes()
            .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'))
}

fn new_context_id() -> String {
    let second = Uuid::new_v4().simple().to_string();
    format!("ctx_{}{}", Uuid::new_v4().simple(), &second[..16])
}

fn percent_encode_segment(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for byte in input.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

fn map_compiler_err(err: crate::Error) -> HarnessError {
    if err.code == "unsupported_content" {
        HarnessError::unsupported_content()
    } else {
        HarnessError::invalid_request()
    }
}

fn validate_state(value: &Value) -> std::result::Result<(), HarnessError> {
    render(value, "body.state", false).map_err(map_compiler_err)?;
    Ok(())
}

fn validate_entry(value: &Value, nullable: bool) -> std::result::Result<(), HarnessError> {
    render(value, "body.entry", nullable).map_err(map_compiler_err)?;
    Ok(())
}

fn validate_optional_instructions(
    obj: &Map<String, Value>,
) -> std::result::Result<Option<String>, HarnessError> {
    match obj.get("instructions") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) if !text.is_empty() => {
            clean(text).map_err(map_compiler_err)?;
            Ok(Some(text.clone()))
        }
        _ => Err(HarnessError::invalid_request()),
    }
}

fn parse_context_create(raw: &Value) -> std::result::Result<ValidatedContextCreate, HarnessError> {
    let obj = fields(raw, "state instructions ttl_seconds", "body")
        .map_err(|_| HarnessError::invalid_request())?;
    let state = obj.get("state").ok_or_else(HarnessError::invalid_request)?;
    validate_state(state)?;
    let instructions = validate_optional_instructions(obj)?;
    let ttl_seconds = match obj.get("ttl_seconds") {
        None => 600,
        Some(value) => value
            .as_u64()
            .filter(|n| (1..=MAX_TTL_SECONDS).contains(n))
            .ok_or_else(HarnessError::invalid_request)?,
    };
    Ok(ValidatedContextCreate {
        state: state.clone(),
        instructions,
        ttl_seconds,
    })
}

fn parse_question(raw: &Value) -> std::result::Result<ValidatedQuestion, HarnessError> {
    let obj = fields(raw, "type instructions criteria", "question")
        .map_err(|_| HarnessError::invalid_request())?;
    let kind = match obj.get("type").and_then(Value::as_str) {
        Some("choice") => "choice",
        Some("score") => "score",
        Some("noul") => "noul",
        _ => return Err(HarnessError::invalid_request()),
    };
    let instructions = match obj.get("instructions") {
        None | Some(Value::Null) => None,
        Some(value) => {
            validate_entry(value, false)?;
            Some(value.clone())
        }
    };
    let mut wire = Map::new();
    wire.insert("type".to_owned(), Value::String(kind.to_owned()));
    if let Some(instr) = &instructions {
        wire.insert("instructions".to_owned(), instr.clone());
    }
    match kind {
        "choice" => {
            let criteria = obj
                .get("criteria")
                .and_then(Value::as_object)
                .filter(|m| (2..=255).contains(&m.len()) && !m.contains_key(""))
                .ok_or_else(HarnessError::invalid_request)?;
            for (key, value) in criteria {
                clean(key).map_err(map_compiler_err)?;
                validate_entry(value, true)?;
            }
            wire.insert("criteria".to_owned(), Value::Object(criteria.clone()));
        }
        "score" => {
            let criteria = obj
                .get("criteria")
                .and_then(Value::as_array)
                .filter(|a| (2..=10).contains(&a.len()))
                .ok_or_else(HarnessError::invalid_request)?;
            for value in criteria {
                validate_entry(value, false)?;
            }
            wire.insert("criteria".to_owned(), Value::Array(criteria.clone()));
        }
        "noul" => {
            let criteria_out = match obj.get("criteria") {
                None | Some(Value::Null) => None,
                Some(raw_criteria) => {
                    let cmap = fields(raw_criteria, "true false", "criteria")
                        .map_err(|_| HarnessError::invalid_request())?;
                    let mut out = Map::new();
                    for branch in ["true", "false"] {
                        if let Some(val) = cmap.get(branch)
                            && !val.is_null()
                        {
                            validate_entry(val, false)?;
                            out.insert(branch.to_owned(), val.clone());
                        }
                    }
                    Some(out)
                }
            };
            let has_rubric = criteria_out
                .as_ref()
                .is_some_and(|m| m.contains_key("true") || m.contains_key("false"));
            if instructions.is_none() && !has_rubric {
                return Err(HarnessError::invalid_request());
            }
            if let Some(out) = criteria_out {
                wire.insert("criteria".to_owned(), Value::Object(out));
            }
        }
        _ => unreachable!(),
    }
    Ok(ValidatedQuestion {
        kind,
        wire: Value::Object(wire),
    })
}

fn parse_questions_map(
    raw: Option<&Value>,
) -> std::result::Result<Vec<(String, ValidatedQuestion)>, HarnessError> {
    let map = raw
        .and_then(Value::as_object)
        .filter(|m| (1..=MAX_QUESTIONS).contains(&m.len()) && !m.contains_key(""))
        .ok_or_else(HarnessError::invalid_request)?;
    let mut out = Vec::with_capacity(map.len());
    for (id, value) in map {
        out.push((id.clone(), parse_question(value)?));
    }
    Ok(out)
}

fn parse_manual_decision(raw: &Value) -> std::result::Result<ValidatedDecision, HarnessError> {
    let obj =
        fields(raw, "context_id questions", "body").map_err(|_| HarnessError::invalid_request())?;
    let context_id = obj
        .get("context_id")
        .and_then(Value::as_str)
        .filter(|id| is_valid_context_id(id))
        .ok_or_else(HarnessError::invalid_request)?
        .to_owned();
    let questions = parse_questions_map(obj.get("questions"))?;
    Ok(ValidatedDecision {
        context_id,
        questions,
    })
}

fn parse_automatic_decision(
    raw: &Value,
) -> std::result::Result<ValidatedAutomaticDecision, HarnessError> {
    let obj = fields(raw, "model state questions instructions", "body")
        .map_err(|_| HarnessError::invalid_request())?;
    let model = match obj.get("model") {
        None => GEMMA.to_owned(),
        Some(Value::String(s)) => s.clone(),
        _ => return Err(HarnessError::invalid_request()),
    };
    let state = obj.get("state").ok_or_else(HarnessError::invalid_request)?;
    validate_state(state)?;
    let instructions = validate_optional_instructions(obj)?;
    let questions = parse_questions_map(obj.get("questions"))?;
    Ok(ValidatedAutomaticDecision {
        model,
        state: state.clone(),
        instructions,
        questions,
    })
}

fn parse_decision_body(raw: &Value) -> std::result::Result<DecisionRequestBody, HarnessError> {
    let obj = raw.as_object().ok_or_else(HarnessError::invalid_request)?;
    if obj.contains_key("context_id") {
        Ok(DecisionRequestBody::Manual(parse_manual_decision(raw)?))
    } else {
        Ok(DecisionRequestBody::Automatic(parse_automatic_decision(
            raw,
        )?))
    }
}

fn map_upstream_error(status: u16, data: &Value) -> HarnessError {
    let code = data
        .as_object()
        .and_then(|obj| obj.get("error"))
        .and_then(Value::as_object)
        .and_then(|err| err.get("code"))
        .and_then(Value::as_str);
    match (status, code) {
        (404, Some("snapshot_not_found")) => HarnessError::new(
            404,
            "snapshot_not_found",
            "backend snapshot was lost",
            false,
        ),
        (429, Some("busy")) => HarnessError::new(429, "backend_busy", "backend is busy", true),
        (429, _) => HarnessError::new(429, "backend_refused", "backend refused the request", false),
        (503 | 529, _) => {
            HarnessError::new(503, "backend_unavailable", "backend is unavailable", true)
        }
        (408, _) => HarnessError::new(504, "backend_timeout", "backend request timed out", false),
        (507, _) => HarnessError::new(
            507,
            "backend_capacity",
            "backend snapshot capacity is exhausted",
            true,
        ),
        (422, Some("budget_error")) => HarnessError::new(
            422,
            "budget_error",
            "request exceeds the backend context budget",
            false,
        ),
        (422, _) => HarnessError::new(
            422,
            "backend_rejected",
            "backend rejected the content or model limits",
            false,
        ),
        _ => HarnessError::new(502, "backend_error", "backend request failed", false),
    }
}

fn parse_backend_catalog(data: &Value) -> std::result::Result<BackendModel, HarnessError> {
    let bad = HarnessError::protocol_error;
    let models = data
        .as_object()
        .and_then(|obj| obj.get("models"))
        .and_then(Value::as_array)
        .filter(|arr| arr.len() == 1)
        .ok_or_else(bad)?;
    let model = models[0].as_object().ok_or_else(bad)?;
    let id = model
        .get("id")
        .and_then(Value::as_str)
        .filter(|s| *s == GEMMA)
        .ok_or_else(bad)?
        .to_owned();
    let profile = model
        .get("profile")
        .and_then(Value::as_str)
        .filter(|s| matches!(*s, "split18-30-v1" | "full-v1"))
        .ok_or_else(bad)?
        .to_owned();
    let prompt_version = model
        .get("prompt_version")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(bad)?
        .to_owned();

    let limits = model
        .get("limits")
        .and_then(Value::as_object)
        .ok_or_else(bad)?;
    let checkpoints: Vec<u64> = limits
        .get("checkpoints")
        .and_then(Value::as_array)
        .filter(|arr| !arr.is_empty())
        .ok_or_else(bad)?
        .iter()
        .map(|v| v.as_u64().ok_or_else(bad))
        .collect::<std::result::Result<_, _>>()?;
    let context_tokens = limits
        .get("context_tokens")
        .and_then(Value::as_u64)
        .filter(|n| *n > 0)
        .ok_or_else(bad)?;
    let questions_u64 = limits
        .get("questions")
        .and_then(Value::as_u64)
        .filter(|n| *n > 0)
        .ok_or_else(bad)?;
    let questions = usize::try_from(questions_u64).map_err(|_| bad())?;

    let capabilities = model
        .get("capabilities")
        .and_then(Value::as_object)
        .ok_or_else(bad)?;
    if capabilities.get("generation") != Some(&Value::Bool(false)) {
        return Err(bad());
    }
    let operations: Vec<String> = capabilities
        .get("operations")
        .and_then(Value::as_array)
        .ok_or_else(bad)?
        .iter()
        .map(|v| v.as_str().map(str::to_owned).ok_or_else(bad))
        .collect::<std::result::Result<_, _>>()?;
    if !operations.iter().any(|op| op == "continue") {
        return Err(bad());
    }
    let readout_blocks: Vec<u64> = capabilities
        .get("readout_blocks")
        .and_then(Value::as_array)
        .filter(|arr| (1..=2).contains(&arr.len()))
        .ok_or_else(bad)?
        .iter()
        .map(|v| v.as_u64().ok_or_else(bad))
        .collect::<std::result::Result<_, _>>()?;

    let checkpoint = readout_blocks[0];
    if !(1..=256).contains(&checkpoint) || !checkpoints.contains(&checkpoint) {
        return Err(bad());
    }

    Ok(BackendModel {
        id,
        profile,
        prompt_version,
        checkpoints,
        context_tokens,
        questions,
        operations,
        readout_blocks,
    })
}

fn strict_keys<'a>(
    value: &'a Value,
    allowed: &[&str],
) -> std::result::Result<&'a Map<String, Value>, HarnessError> {
    let obj = value.as_object().ok_or_else(HarnessError::protocol_error)?;
    if obj.keys().any(|k| !allowed.contains(&k.as_str())) {
        return Err(HarnessError::protocol_error());
    }
    Ok(obj)
}

fn validate_snapshot_create_response(
    data: &Value,
    expected_checkpoint: u64,
) -> std::result::Result<String, HarnessError> {
    let bad = HarnessError::protocol_error;
    let obj = strict_keys(data, &["snapshots", "usage"])?;
    if let Some(usage) = obj.get("usage") {
        let usage_obj = strict_keys(usage, &["generated_tokens"])?;
        if usage_obj.get("generated_tokens").and_then(Value::as_u64) != Some(0) {
            return Err(bad());
        }
    }
    let rows = obj
        .get("snapshots")
        .and_then(Value::as_array)
        .filter(|arr| arr.len() == 1)
        .ok_or_else(bad)?;
    let row = strict_keys(
        &rows[0],
        &[
            "id",
            "completed_blocks",
            "boundary",
            "parent",
            "context_parent",
            "capabilities",
        ],
    )?;
    let id = row
        .get("id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(bad)?
        .to_owned();
    if row.get("completed_blocks").and_then(Value::as_u64) != Some(expected_checkpoint) {
        return Err(bad());
    }
    if row.get("boundary").and_then(Value::as_str) != Some("context") {
        return Err(bad());
    }
    if !matches!(row.get("parent"), None | Some(Value::Null)) {
        return Err(bad());
    }
    if !matches!(row.get("context_parent"), None | Some(Value::Null)) {
        return Err(bad());
    }
    let capabilities = row
        .get("capabilities")
        .and_then(Value::as_array)
        .filter(|arr| (1..=3).contains(&arr.len()))
        .ok_or_else(bad)?;
    let mut seen = HashSet::new();
    for cap in capabilities {
        let name = cap
            .as_str()
            .filter(|s| matches!(*s, "continue" | "promote" | "inspect"))
            .ok_or_else(bad)?;
        if !seen.insert(name) {
            return Err(bad());
        }
    }
    if !seen.contains("continue") {
        return Err(bad());
    }
    Ok(id)
}

fn strict_nonneg_f64(value: Option<&Value>) -> std::result::Result<f64, HarnessError> {
    value
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .ok_or_else(HarnessError::protocol_error)
}

fn strict_unit_f64(value: Option<&Value>) -> std::result::Result<f64, HarnessError> {
    value
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
        .ok_or_else(HarnessError::protocol_error)
}

fn validate_probabilities(value: Option<&Value>) -> std::result::Result<(), HarnessError> {
    let map = value
        .and_then(Value::as_object)
        .ok_or_else(HarnessError::protocol_error)?;
    for prob in map.values() {
        let p = prob
            .as_f64()
            .filter(|v| v.is_finite())
            .ok_or_else(HarnessError::protocol_error)?;
        let _ = p;
    }
    Ok(())
}

pub(crate) fn validate_answer(
    answer: &Value,
    expected_kind: &str,
) -> std::result::Result<(), HarnessError> {
    let bad = HarnessError::protocol_error;
    match expected_kind {
        "choice" => {
            let obj = strict_keys(answer, &["type", "choice", "probabilities", "confidence"])?;
            if obj.get("type").and_then(Value::as_str) != Some("choice") {
                return Err(bad());
            }
            if obj.get("choice").and_then(Value::as_str).is_none() {
                return Err(bad());
            }
            validate_probabilities(obj.get("probabilities"))?;
            strict_unit_f64(obj.get("confidence"))?;
        }
        "score" => {
            let obj = strict_keys(
                answer,
                &["type", "score", "legend", "probabilities", "confidence"],
            )?;
            if obj.get("type").and_then(Value::as_str) != Some("score") {
                return Err(bad());
            }
            if obj
                .get("score")
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite())
                .is_none()
            {
                return Err(bad());
            }
            let legend = obj
                .get("legend")
                .and_then(Value::as_object)
                .ok_or_else(bad)?;
            for entry in legend.values() {
                if !matches!(entry, Value::String(_) | Value::Object(_) | Value::Array(_)) {
                    return Err(bad());
                }
            }
            validate_probabilities(obj.get("probabilities"))?;
            strict_unit_f64(obj.get("confidence"))?;
        }
        "noul" => {
            let obj = strict_keys(answer, &["type", "noul"])?;
            if obj.get("type").and_then(Value::as_str) != Some("noul") {
                return Err(bad());
            }
            strict_unit_f64(obj.get("noul"))?;
        }
        _ => return Err(bad()),
    }
    Ok(())
}

fn validate_decision_response(
    data: &mut Value,
    entry: &Entry,
    questions: &[(String, ValidatedQuestion)],
) -> std::result::Result<(), HarnessError> {
    let bad = HarnessError::protocol_error;
    let obj = strict_keys(data, &["model", "answers", "usage", "snapshot_usage"])?;
    if obj.get("model").and_then(Value::as_str) != Some(GEMMA) {
        return Err(bad());
    }
    let usage = strict_keys(
        obj.get("usage").ok_or_else(bad)?,
        &["input_tokens", "output_tokens"],
    )?;
    usage
        .get("input_tokens")
        .and_then(Value::as_u64)
        .ok_or_else(bad)?;
    if usage.get("output_tokens").and_then(Value::as_u64) != Some(0) {
        return Err(bad());
    }

    let answers = obj
        .get("answers")
        .and_then(Value::as_object)
        .filter(|m| m.len() == questions.len())
        .ok_or_else(bad)?;
    for (key, question) in questions {
        let answer = answers.get(key).ok_or_else(bad)?;
        validate_answer(answer, question.kind)?;
    }

    let snapshot_usage = strict_keys(
        obj.get("snapshot_usage").ok_or_else(bad)?,
        &[
            "requested_parent",
            "effective_parent",
            "promotion",
            "profile",
            "suffix_tokens",
            "block_tokens",
            "reused_prefix_tokens",
            "restored_bytes",
            "timing",
            "readout_source",
            "child",
        ],
    )?;
    if snapshot_usage
        .get("requested_parent")
        .and_then(Value::as_str)
        != Some(entry.snapshot_id.as_str())
        || snapshot_usage
            .get("effective_parent")
            .and_then(Value::as_str)
            != Some(entry.snapshot_id.as_str())
        || snapshot_usage.get("profile").and_then(Value::as_str)
            != Some(entry.info.profile.as_str())
        || snapshot_usage.get("promotion").and_then(Value::as_str) != Some("none")
        || !matches!(snapshot_usage.get("child"), None | Some(Value::Null))
    {
        return Err(bad());
    }

    let suffix_tokens = snapshot_usage
        .get("suffix_tokens")
        .and_then(Value::as_object)
        .filter(|m| m.len() == questions.len())
        .ok_or_else(bad)?;
    for (key, _) in questions {
        let count = suffix_tokens
            .get(key)
            .and_then(Value::as_u64)
            .ok_or_else(bad)?;
        if count < 1 {
            return Err(bad());
        }
    }

    let block_tokens = strict_keys(
        snapshot_usage.get("block_tokens").ok_or_else(bad)?,
        &["lower", "upper"],
    )?;
    block_tokens
        .get("lower")
        .and_then(Value::as_u64)
        .ok_or_else(bad)?;
    block_tokens
        .get("upper")
        .and_then(Value::as_u64)
        .ok_or_else(bad)?;
    snapshot_usage
        .get("reused_prefix_tokens")
        .and_then(Value::as_u64)
        .ok_or_else(bad)?;
    snapshot_usage
        .get("restored_bytes")
        .and_then(Value::as_u64)
        .ok_or_else(bad)?;

    let timing = strict_keys(
        snapshot_usage.get("timing").ok_or_else(bad)?,
        &["restore_ms", "promotion_ms", "inference_ms"],
    )?;
    strict_nonneg_f64(timing.get("restore_ms"))?;
    strict_nonneg_f64(timing.get("promotion_ms"))?;
    strict_nonneg_f64(timing.get("inference_ms"))?;

    if let Some(readout) = snapshot_usage.get("readout_source")
        && !readout.is_null()
    {
        let map = readout.as_object().ok_or_else(bad)?;
        for source in map.values() {
            if !matches!(
                source.as_str(),
                Some("final_30" | "full" | "tuned_lens_18" | "cascade_fallback_30")
            ) {
                return Err(bad());
            }
        }
    }

    // Mirror FastAPI `response_model_exclude_none=True` on optional null fields.
    if let Some(su) = data["snapshot_usage"].as_object_mut() {
        if su.get("child").is_some_and(Value::is_null) {
            su.remove("child");
        }
        if su.get("readout_source").is_some_and(Value::is_null) {
            su.remove("readout_source");
        }
    }
    Ok(())
}

fn merge_decision_responses(
    base: &mut Value,
    extra: Value,
) -> std::result::Result<(), HarnessError> {
    let bad = HarnessError::protocol_error;
    for pointer in ["/answers", "/snapshot_usage/suffix_tokens"] {
        let extra_obj = extra
            .pointer(pointer)
            .and_then(Value::as_object)
            .ok_or_else(bad)?;
        let base_obj = base
            .pointer_mut(pointer)
            .and_then(Value::as_object_mut)
            .ok_or_else(bad)?;
        for (k, v) in extra_obj {
            base_obj.insert(k.clone(), v.clone());
        }
    }
    if let Some(extra_readout) = extra
        .pointer("/snapshot_usage/readout_source")
        .and_then(Value::as_object)
    {
        let su = base["snapshot_usage"].as_object_mut().ok_or_else(bad)?;
        let target = su
            .entry("readout_source".to_owned())
            .or_insert_with(|| Value::Object(Map::new()))
            .as_object_mut()
            .ok_or_else(bad)?;
        for (k, v) in extra_readout {
            target.insert(k.clone(), v.clone());
        }
    }
    for pointer in [
        "/usage/input_tokens",
        "/snapshot_usage/block_tokens/lower",
        "/snapshot_usage/block_tokens/upper",
        "/snapshot_usage/reused_prefix_tokens",
        "/snapshot_usage/restored_bytes",
    ] {
        let add = extra
            .pointer(pointer)
            .and_then(Value::as_u64)
            .ok_or_else(bad)?;
        let slot = base.pointer_mut(pointer).ok_or_else(bad)?;
        let sum = slot
            .as_u64()
            .and_then(|v| v.checked_add(add))
            .ok_or_else(bad)?;
        *slot = json!(sum);
    }
    for key in ["restore_ms", "promotion_ms", "inference_ms"] {
        let add = extra["snapshot_usage"]["timing"][key]
            .as_f64()
            .ok_or_else(bad)?;
        let slot = &mut base["snapshot_usage"]["timing"][key];
        let sum = slot.as_f64().ok_or_else(bad)? + add;
        if !sum.is_finite() {
            return Err(bad());
        }
        *slot = json!(sum);
    }
    Ok(())
}

fn validate_deleted_response(
    data: &Value,
    expected_snapshot_id: &str,
) -> std::result::Result<(), HarnessError> {
    let bad = HarnessError::protocol_error;
    let obj = data.as_object().ok_or_else(bad)?;
    let deleted = obj.get("deleted").and_then(Value::as_str).ok_or_else(bad)?;
    if deleted != expected_snapshot_id {
        return Err(bad());
    }
    obj.get("freed_bytes")
        .and_then(Value::as_u64)
        .ok_or_else(bad)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn origin_parser_accepts_valid_origins() {
        for url in [
            "http://127.0.0.1:8091",
            "http://127.0.0.1:8091/",
            "http://localhost",
            "http://backend",
            "https://example.com",
            "https://example.com:8443/",
            "http://[::1]:8091",
            "http://[::1]",
        ] {
            let cfg = HarnessConfig {
                backend_url: url.to_owned(),
                ..HarnessConfig::default()
            };
            assert!(cfg.validate().is_ok(), "expected valid origin: {url}");
        }
    }

    #[test]
    fn origin_parser_rejects_invalid_urls() {
        for url in [
            "file:///tmp/backend",
            "ftp://localhost:8091",
            "http://a:secret@localhost",
            "http://user@localhost",
            "http://localhost/v2",
            "http://localhost//",
            "http://localhost?token=secret",
            "http://localhost#fragment",
            "http://",
            "http://:8091",
            "http://localhost:0",
            "http://localhost:99999",
            "http://localhost:abc",
            "http://[::1",
            "http://[::1]extra",
            "localhost:8091",
        ] {
            let cfg = HarnessConfig {
                backend_url: url.to_owned(),
                ..HarnessConfig::default()
            };
            assert!(cfg.validate().is_err(), "expected invalid origin: {url}");
        }
    }

    #[test]
    fn session_cookie_attributes() {
        let plain = format_session_cookie("ctx_abc", 600, false);
        assert_eq!(
            plain,
            "unridden_context=ctx_abc; HttpOnly; Max-Age=600; Path=/v1; SameSite=Strict"
        );
        let secure = format_session_cookie("ctx_abc", 120, true);
        assert_eq!(
            secure,
            "unridden_context=ctx_abc; HttpOnly; Max-Age=120; Path=/v1; SameSite=Strict; Secure"
        );
    }

    #[test]
    fn percent_encodes_snapshot_ids() {
        assert_eq!(percent_encode_segment("snap_0123-az._~"), "snap_0123-az._~");
        assert_eq!(percent_encode_segment("a/b c?d#e"), "a%2Fb%20c%3Fd%23e");
    }

    #[tokio::test]
    async fn read_json_body_rejects_bad_content_length() {
        for bad in ["abc", "-1", ""] {
            let req = Request::builder()
                .method(Method::POST)
                .uri("/v1/contexts")
                .header(header::CONTENT_TYPE, "application/json")
                .header(header::CONTENT_LENGTH, bad)
                .body(axum::body::Body::from(r#"{"state":"ok"}"#))
                .unwrap();
            let err = read_json_body(req, 1024).await.unwrap_err();
            assert_eq!(err.status, 400, "bad={bad:?}");
            assert_eq!(err.code, "invalid_content_length", "bad={bad:?}");
        }
    }

    #[tokio::test]
    async fn https_transport_fails_closed_without_retry_on_connection_error() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            if let Ok((stream, _)) = listener.accept().await {
                drop(stream);
            }
        });
        let cfg = HarnessConfig {
            backend_url: format!("https://{addr}"),
            request_timeout: 5.0,
            backend_busy_timeout: 1.0,
            ..HarnessConfig::default()
        };
        let service = HarnessService::new(cfg).unwrap();
        let err = service.health().await.unwrap_err();
        assert_eq!(err.status, 503);
        assert_eq!(err.code, "backend_unavailable");
        assert!(!err.retryable);
        task.abort();
    }
}
