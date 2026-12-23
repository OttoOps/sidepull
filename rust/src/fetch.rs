//! Download, verify, attest, and atomically install a published native worker bundle.
//!
//! The release checksum list selects the asset name (ADR 0028). Historical signing
//! identities (ADR 0019) are independent of worker filenames.

use crate::bundle::{
    self, BundleError, FLAVORS, LINUX_PLATFORM, MACOS_MINIMUM, MACOS_PLATFORM, MANIFEST_NAME,
    PLATFORM_FLAVORS,
};
use crate::worker_names::manifest_kind;
use serde::Serialize;
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    fs::{self, File},
    io::{self, Read},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

pub const RELEASE_REPOSITORY: &str = "OttoOps/sidepull";
pub const CHECKSUM_FILE: &str = "SHA256SUMS";
pub const DEFAULT_OUTPUTS: &[(&str, &str)] = &[
    ("worker", "build/api-worker"),
    ("snapshot-worker", "build/api-snapshot-worker"),
];
pub const DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(120);
pub const CUDA13_MINIMUM_DRIVER: (u32, u32) = (580, 65);
pub const CUDA12_MINIMUM_DRIVER: (u32, u32) = (525, 60);
pub const TESTED_LLAMA_TAG: &str = "v0.4.1";
pub const TESTED_LLAMA_REVISION: &str = crate::native::REVISION;

const HISTORICAL_ATTESTATION_REPOSITORY: &str = "OttoOps/unridden";
const HISTORICAL_ATTESTATION_TAGS: [&str; 3] = ["v0.6.0", "v0.6.1", "v0.7.0"];
const DRIVER_PROBE_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FetchError {
    message: String,
}

impl FetchError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for FetchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for FetchError {}

impl From<BundleError> for FetchError {
    fn from(err: BundleError) -> Self {
        Self::new(err.to_string())
    }
}

impl From<io::Error> for FetchError {
    fn from(err: io::Error) -> Self {
        Self::new(err.to_string())
    }
}

pub type Result<T> = std::result::Result<T, FetchError>;

#[derive(Debug)]
pub enum RenameError {
    AlreadyExists,
    InvalidPath(String),
    Unsupported(String),
    Io(io::Error),
}

impl fmt::Display for RenameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AlreadyExists => f.write_str("output exists; choose a new directory"),
            Self::InvalidPath(message) | Self::Unsupported(message) => f.write_str(message),
            Self::Io(err) => fmt::Display::fmt(err, f),
        }
    }
}

impl std::error::Error for RenameError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct FetchOptions {
    pub output: PathBuf,
    pub kind: String,
    pub flavor: Option<String>,
    pub requested_version: Option<String>,
    pub repository: String,
    pub require_attestation: bool,
}

impl Default for FetchOptions {
    fn default() -> Self {
        Self {
            output: PathBuf::from("build/api-worker"),
            kind: "worker".to_owned(),
            flavor: None,
            requested_version: None,
            repository: RELEASE_REPOSITORY.to_owned(),
            require_attestation: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FetchResult {
    pub output: String,
    pub tag: String,
    pub kind: String,
    pub flavor: String,
    pub asset: String,
    pub sha256: String,
    pub attested: bool,
    pub llama_revision: String,
    pub tested_revision: bool,
}

/// Pluggable system and transport environment for [`fetch_with`].
///
/// The default [`SystemFetchEnv`] uses the local host probe, HTTPS downloader (`ureq`),
/// `gh attestation verify`, and atomic no-replace rename. Tests supply an offline
/// implementation with zero network, `nvidia-smi`, or `gh` calls.
pub trait FetchEnv {
    fn host_platform(&self) -> String {
        bundle::host_platform(None, None)
    }

    fn macos_version(&self) -> Option<Vec<u32>> {
        macos_version()
    }

    fn nvidia_driver_version(&self) -> Option<Vec<u32>> {
        nvidia_driver_version()
    }

    fn download(&self, url: &str, destination: &Path) -> Result<()> {
        download(url, destination).map(|_| ())
    }

    fn verify_attestation(&self, archive: &Path, repository: &str, required: bool) -> Result<bool> {
        verify_attestation(archive, repository, required)
    }

    fn rename_noreplace(
        &self,
        source: &Path,
        target: &Path,
    ) -> std::result::Result<(), RenameError> {
        rename_noreplace(source, target)
    }

    fn on_flavor_detected(&self, flavor: &str, reason: &str) {
        println!("flavor: {flavor} ({reason})");
    }
}

#[derive(Default, Debug, Clone, Copy)]
pub struct SystemFetchEnv;

impl FetchEnv for SystemFetchEnv {}

pub fn default_output(kind: &str) -> Result<PathBuf> {
    for &(name, path) in DEFAULT_OUTPUTS {
        if name == kind {
            return Ok(PathBuf::from(path));
        }
    }
    Err(FetchError::new(format!("unknown bundle kind {kind}")))
}

fn parse_version(text: &str) -> Option<Vec<u32>> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut parts = Vec::new();
    for segment in trimmed.split('.') {
        if segment.is_empty() || !segment.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        parts.push(segment.parse::<u32>().ok()?);
    }
    if parts.is_empty() { None } else { Some(parts) }
}

fn format_version(parts: &[u32]) -> String {
    parts
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(".")
}

fn run_command_with_timeout(
    program: &str,
    args: &[&str],
    timeout: Duration,
) -> Option<(std::process::ExitStatus, String)> {
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait().ok()? {
            Some(status) => {
                let mut stdout = String::new();
                if let Some(mut pipe) = child.stdout.take() {
                    let _ = pipe.read_to_string(&mut stdout);
                }
                return Some((status, stdout));
            }
            None => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                thread::sleep(Duration::from_millis(25));
            }
        }
    }
}

/// The NVIDIA driver version reported by `nvidia-smi`, or `None` when unavailable.
pub fn nvidia_driver_version() -> Option<Vec<u32>> {
    let (status, stdout) = run_command_with_timeout(
        "nvidia-smi",
        &["--query-gpu=driver_version", "--format=csv,noheader"],
        DRIVER_PROBE_TIMEOUT,
    )?;
    if !status.success() {
        return None;
    }
    let first = stdout.trim().lines().next()?;
    parse_version(first)
}

/// The macOS product version reported by `sw_vers -productVersion` on macOS, or `None` elsewhere.
pub fn macos_version() -> Option<Vec<u32>> {
    #[cfg(target_os = "macos")]
    {
        let output = Command::new("sw_vers")
            .arg("-productVersion")
            .stdin(Stdio::null())
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        parse_version(&stdout)
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// Validate that `host` (and macOS version when on Apple Silicon) has a published bundle.
pub fn supported_platform(host: &str, macos_ver: Option<&[u32]>) -> Result<&'static str> {
    if host == MACOS_PLATFORM {
        let minimum = parse_version(MACOS_MINIMUM).expect("valid MACOS_MINIMUM");
        if let Some(running) = macos_ver
            && !running.is_empty()
            && running < minimum.as_slice()
        {
            return Err(FetchError::new(format!(
                "the Metal bundle needs macOS {MACOS_MINIMUM} or newer; this Mac runs {}",
                format_version(running)
            )));
        }
    }
    for &(platform, _) in PLATFORM_FLAVORS {
        if platform == host {
            return Ok(platform);
        }
    }
    if host == "macos-x64" {
        return Err(FetchError::new(format!(
            "Intel macOS is not supported: the macOS bundle is built for Apple Silicon ({MACOS_PLATFORM}) only. Under Rosetta, run an arm64 binary"
        )));
    }
    let published = PLATFORM_FLAVORS
        .iter()
        .map(|&(platform, _)| platform)
        .collect::<Vec<_>>()
        .join(", ");
    Err(FetchError::new(format!(
        "no worker bundle is published for {host}; releases cover {published}. Build the worker from source instead"
    )))
}

/// Pick a bundle flavor for `host`, using `driver_version` on Linux.
pub fn detect_flavor(host: &str, driver_version: Option<&[u32]>) -> (&'static str, String) {
    if host == MACOS_PLATFORM {
        return (
            "metal",
            "Apple Silicon macOS runs the Metal build".to_owned(),
        );
    }
    let Some(driver) = driver_version.filter(|parts| !parts.is_empty()) else {
        return (
            "cpu",
            "no usable nvidia-smi, so no GPU is assumed".to_owned(),
        );
    };
    let printed = format_version(driver);
    let cuda13 = [CUDA13_MINIMUM_DRIVER.0, CUDA13_MINIMUM_DRIVER.1];
    if driver >= cuda13.as_slice() {
        return ("cuda13", format!("driver {printed} supports CUDA 13"));
    }
    let cuda12 = [CUDA12_MINIMUM_DRIVER.0, CUDA12_MINIMUM_DRIVER.1];
    if driver >= cuda12.as_slice() {
        return (
            "cuda12",
            format!("driver {printed} supports CUDA 12 but not CUDA 13"),
        );
    }
    (
        "cpu",
        format!("driver {printed} is older than CUDA 12 requires"),
    )
}

pub fn release_tag(requested: Option<&str>) -> String {
    let raw = requested.unwrap_or(env!("CARGO_PKG_VERSION"));
    if raw.starts_with('v') {
        raw.to_owned()
    } else {
        format!("v{raw}")
    }
}

/// Download `url` over HTTPS into `destination`, enforcing `https://` and [`DOWNLOAD_TIMEOUT`].
pub fn download(url: &str, destination: &Path) -> Result<PathBuf> {
    if !url.starts_with("https://") {
        return Err(FetchError::new(format!(
            "refusing non-HTTPS download URL: {url}"
        )));
    }
    let config = ureq::Agent::config_builder()
        .https_only(true)
        .timeout_connect(Some(DOWNLOAD_TIMEOUT))
        .timeout_send_request(Some(DOWNLOAD_TIMEOUT))
        .timeout_recv_response(Some(DOWNLOAD_TIMEOUT))
        .timeout_per_read(Some(DOWNLOAD_TIMEOUT))
        .user_agent("sidepull-fetch")
        .build();
    let agent: ureq::Agent = config.into();
    let mut response = agent.get(url).call().map_err(|err| match err {
        ureq::Error::StatusCode(code) => FetchError::new(format!("{url} returned HTTP {code}")),
        other => FetchError::new(format!("could not download {url}: {other}")),
    })?;
    let mut reader = response.body_mut().as_reader();
    let mut file = File::create(destination)
        .map_err(|err| FetchError::new(format!("could not download {url}: {err}")))?;
    io::copy(&mut reader, &mut file)
        .map_err(|err| FetchError::new(format!("could not download {url}: {err}")))?;
    Ok(destination.to_path_buf())
}

/// Parse `sha256sum` output (`<64-hex>  [*]<filename>`), lowercasing digests.
pub fn parse_checksums(text: &str) -> Result<BTreeMap<String, String>> {
    parse_release_checksums(text, &[])
}

fn parse_release_checksums(text: &str, candidates: &[&str]) -> Result<BTreeMap<String, String>> {
    let mut checksums = BTreeMap::new();
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let Some(digest_hex) = parts.next() else {
            continue;
        };
        if candidates.contains(&digest_hex.trim_start_matches('*')) {
            return Err(FetchError::new(format!(
                "invalid {CHECKSUM_FILE} entry for {digest_hex}"
            )));
        }
        let Some(raw_name) = parts.next() else {
            continue;
        };
        let name = match raw_name.strip_prefix('*') {
            Some(rest) if !rest.is_empty() => rest,
            _ => raw_name,
        };
        if parts.next().is_some()
            || digest_hex.len() != 64
            || !digest_hex.bytes().all(|b| b.is_ascii_hexdigit())
        {
            if candidates.contains(&name) {
                return Err(FetchError::new(format!(
                    "invalid {CHECKSUM_FILE} entry for {name}"
                )));
            }
            continue;
        }
        if candidates.contains(&name) && checksums.contains_key(name) {
            return Err(FetchError::new(format!(
                "duplicate {CHECKSUM_FILE} entry for {name}"
            )));
        }
        checksums.insert(name.to_owned(), digest_hex.to_ascii_lowercase());
    }
    if checksums.is_empty() {
        return Err(FetchError::new(format!(
            "{CHECKSUM_FILE} lists no checksums"
        )));
    }
    Ok(checksums)
}

/// Historical releases `v0.6.0`, `v0.6.1`, and `v0.7.0` carry the original
/// `OttoOps/unridden` GitHub signing identity (ADR 0019).
pub fn attestation_repository(repository: &str, tag: &str) -> String {
    if repository.eq_ignore_ascii_case(RELEASE_REPOSITORY)
        && HISTORICAL_ATTESTATION_TAGS.contains(&tag)
    {
        HISTORICAL_ATTESTATION_REPOSITORY.to_owned()
    } else {
        repository.to_owned()
    }
}

/// Verify GitHub build provenance via `gh attestation verify`.
///
/// Absent `gh` or nonzero exit fails closed when `required` is true; otherwise logs
/// a warning to stderr and returns `Ok(false)`.
pub fn verify_attestation(archive: &Path, repository: &str, required: bool) -> Result<bool> {
    let archive_name = archive.file_name().map_or_else(
        || archive.display().to_string(),
        |n| n.to_string_lossy().into_owned(),
    );
    let output = match Command::new("gh")
        .args(["attestation", "verify"])
        .arg(archive)
        .args(["--repo", repository])
        .stdin(Stdio::null())
        .output()
    {
        Ok(output) => output,
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            let message = format!(
                "gh is not installed, so the GitHub build attestation for {archive_name} was not checked"
            );
            if required {
                return Err(FetchError::new(message));
            }
            eprintln!("warning: {message}");
            return Ok(false);
        }
        Err(err) => {
            let message = format!("gh attestation verify failed for {archive_name}: {err}");
            if required {
                return Err(FetchError::new(message));
            }
            eprintln!("warning: {message}");
            return Ok(false);
        }
    };
    if output.status.success() {
        return Ok(true);
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let source = if stderr.trim().is_empty() {
        stdout.trim()
    } else {
        stderr.trim()
    };
    let detail = source.lines().last().unwrap_or("no output");
    let message = format!("gh attestation verify failed for {archive_name}: {detail}");
    if required {
        return Err(FetchError::new(message));
    }
    eprintln!("warning: {message}");
    Ok(false)
}

fn format_manifest_value(value: Option<&Value>) -> String {
    match value {
        Some(Value::String(s)) => format!("'{s}'"),
        Some(Value::Null) | None => "None".to_owned(),
        Some(other) => other.to_string(),
    }
}

/// Check that the unpacked manifest matches the asset's promised platform, backend,
/// executable, and (for CUDA) exact `libcudart.so.<major>` version.
///
/// Legacy pre-macOS manifests without `platform` or `backend` default to `linux-x64`
/// and `"cuda"` when `"cuda": true` else `"cpu"`.
pub fn check_bundle(manifest: &Value, name: &str, kind: &str, flavor: &str) -> Result<()> {
    let expected_platform = bundle::flavor_platform(flavor)?;
    let expected_backend = bundle::flavor_backend(flavor)?;
    let expected_executable = bundle::kind_executable(kind)?;
    if !bundle::kind_platforms(kind)?.contains(&expected_platform) {
        return Err(FetchError::new(format!(
            "{kind} bundles are unavailable for {expected_platform}"
        )));
    }

    let found_platform = match manifest.get("platform") {
        Some(val) => Some(val.clone()),
        None => Some(Value::String(LINUX_PLATFORM.to_owned())),
    };
    let found_backend = match manifest.get("backend") {
        Some(val) => Some(val.clone()),
        None => {
            let cuda = manifest
                .get("cuda")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            Some(Value::String(if cuda { "cuda" } else { "cpu" }.to_owned()))
        }
    };
    let checks = [
        ("platform", found_platform, expected_platform),
        ("backend", found_backend, expected_backend),
    ];
    for (field, found, expected) in checks {
        if found.as_ref().and_then(Value::as_str) != Some(expected) {
            return Err(FetchError::new(format!(
                "{name} holds a bundle with {field} {}, not '{expected}'",
                format_manifest_value(found.as_ref())
            )));
        }
    }

    let executable = manifest.get("executable");
    if manifest_kind(manifest) != Some(kind) {
        return Err(FetchError::new(format!(
            "{name} has incompatible executable or metadata for {kind} (found {}, expected '{expected_executable}' or its legacy name)",
            format_manifest_value(executable)
        )));
    }

    if let Some(wanted) = flavor.strip_prefix("cuda") {
        let mut majors = BTreeSet::new();
        if let Some(libraries) = manifest.get("runtime_sha256").and_then(Value::as_object) {
            for library in libraries.keys() {
                if let Some(rest) = library.strip_prefix("libcudart.so.") {
                    let major = rest.split('.').next().unwrap_or("");
                    majors.insert(major.to_owned());
                }
            }
        }
        if majors.len() != 1 || !majors.contains(wanted) {
            let found_majors = if majors.is_empty() {
                "none".to_owned()
            } else {
                majors.into_iter().collect::<Vec<_>>().join(", ")
            };
            return Err(FetchError::new(format!(
                "{name} must carry libcudart.so.{wanted} and no other CUDA runtime; it carries major {found_majors}"
            )));
        }
    }
    Ok(())
}

pub fn unsupported_rename_error(target: &Path) -> RenameError {
    let parent = match target.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    RenameError::Unsupported(format!(
        "{} cannot take a rename that refuses to replace (renameat2 or renamex_np), \
         so the install could not be made safely; fetch with --output on a local disk \
         and move the directory",
        parent.display()
    ))
}

/// Atomically rename `source` to `target` without replacing an existing `target`.
///
/// Uses `renameat2(RENAME_NOREPLACE)` on Linux and `renameatx_np(RENAME_EXCL)` on macOS
/// through `rustix` (zero unsafe code in this crate). Refuses platforms or filesystems
/// without atomic no-replace support rather than racing.
pub fn rename_noreplace(source: &Path, target: &Path) -> std::result::Result<(), RenameError> {
    if source.as_os_str().as_encoded_bytes().contains(&0)
        || target.as_os_str().as_encoded_bytes().contains(&0)
    {
        return Err(RenameError::InvalidPath("embedded null byte".to_owned()));
    }
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        use rustix::{
            fs::{CWD, RenameFlags, renameat_with},
            io::Errno,
        };
        match renameat_with(CWD, source, CWD, target, RenameFlags::NOREPLACE) {
            Ok(()) => Ok(()),
            Err(Errno::EXIST) => Err(RenameError::AlreadyExists),
            Err(err)
                if err == Errno::INVAL
                    || err == Errno::NOSYS
                    || err == Errno::NOTSUP
                    || err == Errno::OPNOTSUPP =>
            {
                Err(unsupported_rename_error(target))
            }
            Err(err) => Err(RenameError::Io(io::Error::from(err))),
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let _ = source;
        Err(unsupported_rename_error(target))
    }
}

pub fn install_with(
    archive: &Path,
    output: &Path,
    name: &str,
    kind: &str,
    flavor: &str,
    env: &dyn FetchEnv,
) -> Result<()> {
    let parent = match output.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    fs::create_dir_all(parent)?;
    let staging = tempfile::Builder::new()
        .prefix(".sidepull-fetch-")
        .tempdir_in(parent)?;
    let staged = bundle::unpack(archive, &staging.path().join("bundle"))?;
    let manifest = bundle::read_manifest(&staged.join(MANIFEST_NAME))?;
    check_bundle(&manifest, name, kind, flavor)?;
    bundle::verify(&staged)?;
    match env.rename_noreplace(&staged, output) {
        Ok(()) => Ok(()),
        Err(RenameError::AlreadyExists) => {
            Err(FetchError::new("output exists; choose a new directory"))
        }
        Err(RenameError::InvalidPath(message)) | Err(RenameError::Unsupported(message)) => {
            Err(FetchError::new(message))
        }
        Err(RenameError::Io(err)) => Err(FetchError::new(format!(
            "could not move the bundle to {}: {err}",
            output.display()
        ))),
    }
}

pub fn install(archive: &Path, output: &Path, name: &str, kind: &str, flavor: &str) -> Result<()> {
    install_with(archive, output, name, kind, flavor, &SystemFetchEnv)
}

pub fn fetch_with(options: &FetchOptions, env: &dyn FetchEnv) -> Result<FetchResult> {
    if fs::symlink_metadata(&options.output).is_ok() {
        return Err(FetchError::new("output exists; choose a new directory"));
    }
    let kind_platforms = bundle::kind_platforms(&options.kind)?;
    let host_raw = env.host_platform();
    let macos_ver = if host_raw == MACOS_PLATFORM {
        env.macos_version()
    } else {
        None
    };
    let host = supported_platform(&host_raw, macos_ver.as_deref())?;
    if !kind_platforms.contains(&host) {
        return Err(FetchError::new(format!(
            "{} bundles are published for {} only; this machine is {host}",
            options.kind,
            kind_platforms.join(", ")
        )));
    }
    let flavor = match options.flavor.as_deref() {
        None => {
            let driver = if host == MACOS_PLATFORM {
                None
            } else {
                env.nvidia_driver_version()
            };
            let (chosen, reason) = detect_flavor(host, driver.as_deref());
            env.on_flavor_detected(chosen, &reason);
            chosen.to_owned()
        }
        Some(requested) => {
            if !FLAVORS.contains(&requested) {
                return Err(FetchError::new(format!("unknown flavor {requested}")));
            }
            let platform = bundle::flavor_platform(requested)?;
            if platform != host {
                return Err(FetchError::new(format!(
                    "flavor {requested} is built for {platform}; this machine is {host}"
                )));
            }
            requested.to_owned()
        }
    };

    let tag = release_tag(options.requested_version.as_deref());
    let version = tag.strip_prefix('v').unwrap_or(&tag);
    let canonical = bundle::asset_name(version, &flavor, &options.kind)?;
    let legacy = bundle::legacy_asset_name(version, &flavor, &options.kind)?;
    let base = format!(
        "https://github.com/{}/releases/download/{tag}",
        options.repository
    );

    let scratch = tempfile::Builder::new()
        .prefix("sidepull-fetch-")
        .tempdir()?;
    let sums_path = scratch.path().join(CHECKSUM_FILE);
    env.download(&format!("{base}/{CHECKSUM_FILE}"), &sums_path)?;
    let sums_text = fs::read_to_string(&sums_path)?;
    let checksums = parse_release_checksums(&sums_text, &[&canonical, &legacy])?;
    let (name, expected) = checksums
        .get_key_value(&canonical)
        .or_else(|| checksums.get_key_value(&legacy))
        .ok_or_else(|| {
            let published = checksums.keys().cloned().collect::<Vec<_>>().join(", ");
            FetchError::new(format!(
                "{CHECKSUM_FILE} for {tag} does not list {canonical} or {legacy}; the release publishes: {published}"
            ))
        })?;
    let archive_path = scratch.path().join(name);
    env.download(&format!("{base}/{name}"), &archive_path)?;
    let actual = bundle::digest(&archive_path)?;
    if actual != *expected {
        return Err(FetchError::new(format!(
            "{name} hashes to {actual}, not the {expected} {CHECKSUM_FILE} records"
        )));
    }
    let attest_repo = attestation_repository(&options.repository, &tag);
    let attested =
        env.verify_attestation(&archive_path, &attest_repo, options.require_attestation)?;
    install_with(
        &archive_path,
        &options.output,
        name,
        &options.kind,
        &flavor,
        env,
    )?;

    let manifest = bundle::read_manifest(&options.output.join(MANIFEST_NAME))?;
    let revision = match manifest.get("llama_revision") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Null) | None => String::new(),
        Some(other) => other.to_string(),
    };
    let tested_revision = revision == TESTED_LLAMA_REVISION;

    Ok(FetchResult {
        output: options.output.display().to_string(),
        tag,
        kind: options.kind.clone(),
        flavor,
        asset: name.clone(),
        sha256: actual,
        attested,
        llama_revision: revision,
        tested_revision,
    })
}

pub fn fetch(options: &FetchOptions) -> Result<FetchResult> {
    fetch_with(options, &SystemFetchEnv)
}
