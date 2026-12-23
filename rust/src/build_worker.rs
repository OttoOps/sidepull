//! Build the native API workers against a `llama.cpp` base runtime.
//!
//! Produces a self-contained schema 2 bundle (`build.json`, `build/<binary>`, and
//! `runtime/`) with no machine-local base path in the manifest, interchangeable with
//! `sidepull worker fetch` and historical Python-built bundles. Records deterministic
//! Rust builder provenance (`source_sha256["build_worker.rs"]`) without reading any
//! `.py` files on disk.

use crate::{
    CAPABILITY,
    bundle::{
        BundleError, LINUX_PLATFORM, MANIFEST_NAME, MANIFEST_SCHEMA_VERSION, RUNTIME_RELATIVE,
        SNAPSHOT_WORKER_RELATIVE, WORKER_RELATIVE, bundle_digest, digest, read_manifest,
        resolve_path,
    },
};
use serde_json::{Map, Value, json};
use std::{
    collections::BTreeMap,
    env, fmt, fs, io,
    path::{Component, Path, PathBuf},
    process::Command,
};

pub const UPSTREAM_LLAMA_TAG: &str = "v1.2.0";
pub const UPSTREAM_LLAMA_REVISION: &str = "7b923e60af99239b876f33c192b736623ab573cf";

pub const TESTED_LLAMA_TAG: &str = "v0.4.1";
pub const TESTED_LLAMA_REVISION: &str = crate::native::REVISION;

pub const SHA256_HELPER_DIRECTORIES: [&str; 2] =
    ["vendor/hash/sha256", "examples/gguf-hash/deps/sha256"];

pub const SNAPSHOT_PATCH_NAME: &str = "gemma4-layer-range.patch";
pub const SNAPSHOT_BINARY_NAME: &str = "unridden-snapshot-worker";
pub const SNAPSHOT_EXECUTABLE_RELATIVE: &str = SNAPSHOT_WORKER_RELATIVE;
pub const SNAPSHOT_PROFILE: &str = "split18-30-v1";
pub const SNAPSHOT_FULL_PROFILE: &str = "full-v1";
pub const SNAPSHOT_PROTOCOL: &str = "unridden-snapshot-v1";
pub const BUILDER_SOURCE_KEY: &str = "build_worker.rs";

const WORKER_SOURCE_FILES: [&str; 5] = [
    "CMakeLists.txt",
    "worker.cpp",
    "worker-tokenizer.h",
    "worker-utils.h",
    "worker-utils-test.cpp",
];

/// Deterministic SHA-256 digest of this Rust worker builder module (`rust/src/build_worker.rs`),
/// embedded at compile time so worker builds require zero `.py` files on disk.
pub fn builder_source_sha256() -> String {
    crate::native::hash(include_bytes!("build_worker.rs"))
}

#[derive(Debug)]
pub enum BuildError {
    Invalid(String),
    Command {
        program: String,
        code: Option<i32>,
        detail: String,
    },
    Io(io::Error),
}

impl BuildError {
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid(message.into())
    }

    pub fn command(
        program: impl Into<String>,
        code: Option<i32>,
        detail: impl Into<String>,
    ) -> Self {
        Self::Command {
            program: program.into(),
            code,
            detail: detail.into(),
        }
    }
}

impl fmt::Display for BuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) => f.write_str(message),
            Self::Command {
                program,
                code,
                detail,
            } => {
                if detail.is_empty() {
                    match code {
                        Some(status) => write!(f, "{program} exited with status {status}"),
                        None => write!(f, "{program} terminated by signal"),
                    }
                } else {
                    match code {
                        Some(status) => {
                            write!(f, "{program} exited with status {status}: {detail}")
                        }
                        None => write!(f, "{program} terminated by signal: {detail}"),
                    }
                }
            }
            Self::Io(err) => fmt::Display::fmt(err, f),
        }
    }
}

impl std::error::Error for BuildError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for BuildError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<BundleError> for BuildError {
    fn from(err: BundleError) -> Self {
        match err {
            BundleError::Invalid(message) => Self::Invalid(message),
            BundleError::Io(io_err) => Self::Io(io_err),
        }
    }
}

pub type Result<T> = std::result::Result<T, BuildError>;

/// Pluggable external command runner so worker builds can be tested offline without `cmake` or `ctest`.
pub trait CommandRunner {
    fn run(&self, program: &str, args: &[String]) -> Result<()>;
}

#[derive(Default, Debug, Clone, Copy)]
pub struct SystemCommandRunner;

impl CommandRunner for SystemCommandRunner {
    fn run(&self, program: &str, args: &[String]) -> Result<()> {
        let status = Command::new(program).args(args).status()?;
        if status.success() {
            Ok(())
        } else {
            Err(BuildError::command(program, status.code(), ""))
        }
    }
}

/// Report whether `revision` matches the historical Gemma benchmark revision.
pub fn is_tested_revision(revision: &str) -> bool {
    if revision == TESTED_LLAMA_REVISION {
        return true;
    }
    if revision == UPSTREAM_LLAMA_REVISION {
        return false;
    }
    eprintln!(
        "warning: llama.cpp revision {revision} differs from the Gemma benchmark revision \
         {TESTED_LLAMA_REVISION} ({TESTED_LLAMA_TAG}). Published measurements may differ."
    );
    false
}

/// Locate the bundled `sha256.c` helper in either the `vendor/` or legacy `examples/` layout.
pub fn sha256_helper(headers: &Path) -> Result<PathBuf> {
    for relative in SHA256_HELPER_DIRECTORIES {
        let candidate = headers.join(relative).join("sha256.c");
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    Err(BuildError::invalid(
        "Base runtime snapshot has no bundled sha256 helper",
    ))
}

fn single_filename(name: &str) -> bool {
    let mut components = Path::new(name).components();
    matches!(
        (components.next(), components.next()),
        (Some(Component::Normal(_)), None)
    )
}

/// Validate a base runtime directory and verify every shared library in `runtime_sha256`.
pub fn validate_base(base: &Path) -> Result<(Value, PathBuf, PathBuf)> {
    let manifest_path = base.join(MANIFEST_NAME);
    let manifest = read_manifest(&manifest_path)?;
    let revision = manifest
        .get("llama_revision")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            BuildError::invalid("Base runtime manifest does not name a llama revision")
        })?;
    let headers = base.join("headers");
    let libraries = base.join("runtime").join("bin");
    if !headers.is_dir() || !libraries.is_dir() {
        return Err(BuildError::invalid("Incomplete base runtime"));
    }
    let checksums = manifest
        .get("runtime_sha256")
        .and_then(Value::as_object)
        .filter(|m| !m.is_empty())
        .ok_or_else(|| BuildError::invalid("Base runtime lacks checksums"))?;
    let resolved_libraries = resolve_path(&libraries)?;
    for (name, value) in checksums {
        let Some(checksum) = value.as_str() else {
            return Err(BuildError::invalid(
                "Invalid base runtime checksum manifest",
            ));
        };
        if !single_filename(name) {
            return Err(BuildError::invalid(format!(
                "Base runtime entry escapes runtime directory: {name}"
            )));
        }
        let library = libraries.join(name);
        if !resolve_path(&library)?.starts_with(&resolved_libraries) {
            return Err(BuildError::invalid(format!(
                "Base runtime entry escapes runtime directory: {name}"
            )));
        }
        if digest(&library)? != checksum {
            return Err(BuildError::invalid(format!("Base runtime changed: {name}")));
        }
    }
    is_tested_revision(revision);
    Ok((manifest, headers, libraries))
}

fn copy_tree_preserve_symlinks(source: &Path, destination: &Path) -> Result<()> {
    fs::create_dir_all(destination)?;
    let mut entries = Vec::new();
    for entry in fs::read_dir(source)? {
        entries.push(entry?.file_name());
    }
    entries.sort();
    for name in entries {
        let src_path = source.join(&name);
        let dst_path = destination.join(&name);
        let meta = fs::symlink_metadata(&src_path)?;
        let file_type = meta.file_type();
        if file_type.is_symlink() {
            let target = fs::read_link(&src_path)?;
            #[cfg(unix)]
            {
                std::os::unix::fs::symlink(&target, &dst_path)?;
            }
            #[cfg(not(unix))]
            {
                let _ = target;
                return Err(BuildError::invalid(
                    "staging runtime symlinks requires a Unix platform",
                ));
            }
        } else if file_type.is_dir() {
            copy_tree_preserve_symlinks(&src_path, &dst_path)?;
        } else if file_type.is_file() {
            fs::copy(&src_path, &dst_path)?;
        } else {
            return Err(BuildError::invalid(format!(
                "runtime contains unsupported file type at {}",
                src_path.display()
            )));
        }
    }
    Ok(())
}

/// Copy `libraries` into `destination` preserving symlinks, then re-hash every file
/// listed in `checksums` on disk.
pub fn stage_runtime(
    libraries: &Path,
    destination: &Path,
    checksums: &BTreeMap<String, String>,
) -> Result<()> {
    if fs::symlink_metadata(destination).is_ok() {
        return Err(BuildError::invalid(format!(
            "runtime destination already exists: {}",
            destination.display()
        )));
    }
    copy_tree_preserve_symlinks(libraries, destination)?;
    for (name, checksum) in checksums {
        let copied = destination.join(name);
        if !copied.is_file() {
            return Err(BuildError::invalid(format!(
                "Runtime copy is missing {name}"
            )));
        }
        if digest(&copied)? != *checksum {
            return Err(BuildError::invalid(format!(
                "Runtime copy differs for {name}"
            )));
        }
    }
    Ok(())
}

/// Locate the native worker C++ source directory (`unridden/api/native`).
pub fn default_source_dir() -> Result<PathBuf> {
    let cwd_candidate = Path::new("unridden").join("api").join("native");
    if cwd_candidate.join("CMakeLists.txt").is_file() {
        return Ok(resolve_path(&cwd_candidate)?);
    }
    if let Ok(exe) = env::current_exe() {
        for ancestor in exe.ancestors() {
            let candidate = ancestor.join("unridden").join("api").join("native");
            if candidate.join("CMakeLists.txt").is_file() {
                return Ok(resolve_path(&candidate)?);
            }
        }
    }
    let manifest_candidate = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("unridden")
        .join("api")
        .join("native");
    if manifest_candidate.join("CMakeLists.txt").is_file() {
        return Ok(resolve_path(&manifest_candidate)?);
    }
    Err(BuildError::invalid(
        "could not locate native worker source directory (unridden/api/native); \
         run from the repository root or pass --source",
    ))
}

fn runtime_checksums_from_manifest(base_manifest: &Value) -> BTreeMap<String, String> {
    let mut runtime_checksums = BTreeMap::new();
    for (name, value) in base_manifest["runtime_sha256"]
        .as_object()
        .expect("validated runtime_sha256 object")
    {
        runtime_checksums.insert(
            name.clone(),
            value
                .as_str()
                .expect("validated runtime_sha256 string")
                .to_owned(),
        );
    }
    runtime_checksums
}

/// Return the path to the Gemma 4 layer-range patch under a native source directory.
pub fn snapshot_patch_path(native_dir: &Path) -> PathBuf {
    native_dir.join("patches").join(SNAPSHOT_PATCH_NAME)
}

/// Verify that `base_manifest` was built with only the exact layer-range patch at `patch_path`.
pub fn require_layer_range_base(base_manifest: &Value, patch_path: &Path) -> Result<String> {
    let expected = digest(patch_path)?;
    let patches = base_manifest.get("patches").and_then(Value::as_object);
    let matches_patch = patches
        .and_then(|map| map.get(SNAPSHOT_PATCH_NAME))
        .and_then(Value::as_str)
        == Some(expected.as_str());
    if !matches_patch {
        return Err(BuildError::invalid(format!(
            "Base runtime was not built with {SNAPSHOT_PATCH_NAME} (sha256 {expected})"
        )));
    }
    if patches.is_none_or(|map| map.len() != 1) {
        return Err(BuildError::invalid(
            "Base runtime carries patches other than the layer range",
        ));
    }
    Ok(expected)
}

/// Build the worker from an explicit C++ `source` directory against `base` into `output`.
pub fn build_from_source(
    source: &Path,
    base: &Path,
    output: &Path,
    check_glimmer: bool,
    runner: &dyn CommandRunner,
) -> Result<Value> {
    let base = resolve_path(base)?;
    let output = resolve_path(output)?;
    if fs::symlink_metadata(&output).is_ok() {
        return Err(BuildError::invalid(
            "Build output exists; choose a new directory",
        ));
    }
    let (base_manifest, headers, libraries) = validate_base(&base)?;
    let source = resolve_path(source)?;

    let deployment_target = base_manifest
        .get("macos_deployment_target")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    let cmake_dir = output.join("cmake");
    let mut configure_args = vec![
        "-S".to_owned(),
        source.display().to_string(),
        "-B".to_owned(),
        cmake_dir.display().to_string(),
        format!("-DLLAMA_SOURCE={}", headers.display()),
        format!("-DLLAMA_BUILD={}", base.join("runtime").display()),
        "-DCMAKE_BUILD_TYPE=Release".to_owned(),
    ];
    if check_glimmer {
        configure_args.push("-DUNRIDDEN_CHECK_GLIMMER=ON".to_owned());
    }
    if let Some(ref target) = deployment_target {
        configure_args.push(format!("-DCMAKE_OSX_DEPLOYMENT_TARGET={target}"));
    }

    runner.run("cmake", &configure_args)?;
    runner.run(
        "cmake",
        &[
            "--build".to_owned(),
            cmake_dir.display().to_string(),
            "-j".to_owned(),
            "4".to_owned(),
        ],
    )?;
    runner.run(
        "ctest",
        &[
            "--test-dir".to_owned(),
            cmake_dir.display().to_string(),
            "--output-on-failure".to_owned(),
        ],
    )?;

    let runtime_checksums = runtime_checksums_from_manifest(&base_manifest);

    stage_runtime(
        &libraries,
        &output.join(RUNTIME_RELATIVE),
        &runtime_checksums,
    )?;

    let executable = output.join(WORKER_RELATIVE);
    if let Some(parent) = executable.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::copy(cmake_dir.join("unridden-worker"), &executable)?;
    fs::remove_dir_all(&cmake_dir)?;

    let mut source_sha256 = Map::new();
    for name in WORKER_SOURCE_FILES {
        let path = source.join(name);
        source_sha256.insert(name.to_owned(), Value::String(digest(&path)?));
    }
    source_sha256.insert(
        BUILDER_SOURCE_KEY.to_owned(),
        Value::String(builder_source_sha256()),
    );
    if check_glimmer {
        let name = "glimmer-vocab-test.cpp";
        let path = source.join(name);
        source_sha256.insert(name.to_owned(), Value::String(digest(&path)?));
    }

    let sha_source = sha256_helper(&headers)?;
    let sha_header = sha_source.with_extension("h");
    let revision = base_manifest["llama_revision"]
        .as_str()
        .expect("validated llama_revision")
        .to_owned();
    let llama_ref = base_manifest
        .get("llama_ref")
        .and_then(Value::as_str)
        .unwrap_or(&revision)
        .to_owned();
    let cuda = base_manifest
        .get("cuda")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let platform = base_manifest
        .get("platform")
        .and_then(Value::as_str)
        .unwrap_or(LINUX_PLATFORM)
        .to_owned();
    let backend = base_manifest
        .get("backend")
        .and_then(Value::as_str)
        .unwrap_or(if cuda { "cuda" } else { "cpu" })
        .to_owned();
    let cuda_architectures = base_manifest
        .get("cuda_architectures")
        .cloned()
        .unwrap_or(Value::Null);
    let cuda_redistributables = base_manifest
        .get("cuda_redistributables")
        .cloned()
        .unwrap_or_else(|| json!([]));

    let manifest = json!({
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "llama_revision": revision,
        "llama_ref": llama_ref,
        "tested_llama_tag": TESTED_LLAMA_TAG,
        "tested_llama_revision": TESTED_LLAMA_REVISION,
        "tested_revision": revision == TESTED_LLAMA_REVISION,
        "base_build_json_sha256": digest(&base.join(MANIFEST_NAME))?,
        "platform": platform,
        "backend": backend,
        "macos_deployment_target": deployment_target,
        "cuda": cuda,
        "cuda_architectures": cuda_architectures,
        "cuda_redistributables": cuda_redistributables,
        "executable": WORKER_RELATIVE,
        "runtime_dir": RUNTIME_RELATIVE,
        "runtime_sha256": runtime_checksums,
        "runtime_bundle_sha256": bundle_digest(&runtime_checksums),
        "source_sha256": Value::Object(source_sha256),
        "helper_sha256": {
            "sha256.c": digest(&sha_source)?,
            "sha256.h": digest(&sha_header)?,
        },
        "executable_sha256": digest(&executable)?,
        "runtime_config": {
            "context": 2048,
            "batch": 256,
            "ubatch": 256,
            "threads": crate::NativeConfig::DEFAULT_THREADS,
            "attention": "causal",
            "swa_full": true,
            "cuda_fusion": true,
            "cuda_graphs": true,
        },
        "callbacks_enabled": false,
        "prepared_capability": CAPABILITY,
        "generated_tokens": 0,
        "execution_mode": "full",
    });

    let rendered = serde_json::to_string_pretty(&manifest)
        .map_err(|err| BuildError::invalid(format!("JSON error: {err}")))?;
    fs::write(output.join(MANIFEST_NAME), format!("{rendered}\n"))?;
    Ok(manifest)
}

/// Build the worker using the default native C++ source directory (`unridden/api/native`).
pub fn build(
    base: &Path,
    output: &Path,
    check_glimmer: bool,
    runner: &dyn CommandRunner,
) -> Result<Value> {
    let source = default_source_dir()?;
    build_from_source(&source, base, output, check_glimmer, runner)
}

/// Build the state-snapshot worker from an explicit native source directory against a
/// layer-range `base` runtime into `output`, mirroring `unridden/api/native/snapshots/build.py`.
pub fn build_snapshot_from_source(
    base: &Path,
    output: &Path,
    native_dir: &Path,
    runner: &dyn CommandRunner,
) -> Result<Value> {
    let base = resolve_path(base)?;
    let output = resolve_path(output)?;
    if fs::symlink_metadata(&output).is_ok() {
        return Err(BuildError::invalid(
            "Build output exists; choose a new directory",
        ));
    }
    let (base_manifest, headers, libraries) = validate_base(&base)?;
    let native_dir = resolve_path(native_dir)?;
    let patch_path = snapshot_patch_path(&native_dir);
    let patch_sha256 = require_layer_range_base(&base_manifest, &patch_path)?;

    let cmake_dir = output.join("cmake");
    let configure_args = vec![
        "-S".to_owned(),
        native_dir.display().to_string(),
        "-B".to_owned(),
        cmake_dir.display().to_string(),
        format!("-DLLAMA_SOURCE={}", headers.display()),
        format!("-DLLAMA_BUILD={}", base.join("runtime").display()),
        "-DCMAKE_BUILD_TYPE=Release".to_owned(),
    ];

    runner.run("cmake", &configure_args)?;
    runner.run(
        "cmake",
        &[
            "--build".to_owned(),
            cmake_dir.display().to_string(),
            "--target".to_owned(),
            SNAPSHOT_BINARY_NAME.to_owned(),
            "-j".to_owned(),
            "4".to_owned(),
        ],
    )?;

    let runtime_checksums = runtime_checksums_from_manifest(&base_manifest);
    stage_runtime(
        &libraries,
        &output.join(RUNTIME_RELATIVE),
        &runtime_checksums,
    )?;

    let executable = output.join(SNAPSHOT_EXECUTABLE_RELATIVE);
    if let Some(parent) = executable.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::copy(cmake_dir.join(SNAPSHOT_BINARY_NAME), &executable)?;
    fs::remove_dir_all(&cmake_dir)?;

    let mut source_sha256 = Map::new();
    for (key, path) in [
        ("CMakeLists.txt", native_dir.join("CMakeLists.txt")),
        ("worker-utils.h", native_dir.join("worker-utils.h")),
        (
            "snapshot-worker.cpp",
            native_dir.join("snapshots").join("snapshot-worker.cpp"),
        ),
    ] {
        source_sha256.insert(key.to_owned(), Value::String(digest(&path)?));
    }
    source_sha256.insert(
        BUILDER_SOURCE_KEY.to_owned(),
        Value::String(builder_source_sha256()),
    );
    source_sha256.insert(
        SNAPSHOT_PATCH_NAME.to_owned(),
        Value::String(digest(&patch_path)?),
    );

    let sha_source = sha256_helper(&headers)?;
    let sha_header = sha_source.with_extension("h");
    let revision = base_manifest["llama_revision"]
        .as_str()
        .expect("validated llama_revision")
        .to_owned();
    let llama_ref = base_manifest
        .get("llama_ref")
        .and_then(Value::as_str)
        .unwrap_or(&revision)
        .to_owned();
    let cuda = base_manifest
        .get("cuda")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let cuda_architectures = base_manifest
        .get("cuda_architectures")
        .cloned()
        .unwrap_or(Value::Null);
    let cuda_redistributables = base_manifest
        .get("cuda_redistributables")
        .cloned()
        .unwrap_or_else(|| json!([]));

    let mut patches = Map::new();
    patches.insert(SNAPSHOT_PATCH_NAME.to_owned(), Value::String(patch_sha256));

    let mut profile_layer_ranges = Map::new();
    profile_layer_ranges.insert(
        SNAPSHOT_PROFILE.to_owned(),
        json!({"lower": [0, 18], "upper": [18, 30]}),
    );
    profile_layer_ranges.insert(SNAPSHOT_FULL_PROFILE.to_owned(), json!({"lower": [0, -1]}));

    let mut profiles = Map::new();
    profiles.insert(
        SNAPSHOT_PROFILE.to_owned(),
        Value::String("split18-30".to_owned()),
    );
    profiles.insert(
        SNAPSHOT_FULL_PROFILE.to_owned(),
        Value::String("full".to_owned()),
    );

    let manifest = json!({
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "llama_revision": revision,
        "llama_ref": llama_ref,
        "tested_llama_tag": TESTED_LLAMA_TAG,
        "tested_llama_revision": TESTED_LLAMA_REVISION,
        "tested_revision": revision == TESTED_LLAMA_REVISION,
        "base_build_json_sha256": digest(&base.join(MANIFEST_NAME))?,
        "patches": Value::Object(patches),
        "cuda": cuda,
        "cuda_architectures": cuda_architectures,
        "cuda_redistributables": cuda_redistributables,
        "executable": SNAPSHOT_EXECUTABLE_RELATIVE,
        "runtime_dir": RUNTIME_RELATIVE,
        "runtime_sha256": runtime_checksums,
        "runtime_bundle_sha256": bundle_digest(&runtime_checksums),
        "source_sha256": Value::Object(source_sha256),
        "helper_sha256": {
            "sha256.c": digest(&sha_source)?,
            "sha256.h": digest(&sha_header)?,
        },
        "executable_sha256": digest(&executable)?,
        "runtime_config": {
            "context": 2048,
            "batch": 256,
            "ubatch": 256,
            "threads": crate::NativeConfig::DEFAULT_THREADS,
            "attention": "causal",
            "swa_full": true,
            "cuda_fusion": true,
            "cuda_graphs": true,
            "layer_ranges": {
                "lower": [0, 18],
                "upper": [18, 30],
            },
            "profile_layer_ranges": Value::Object(profile_layer_ranges),
        },
        "protocol": SNAPSHOT_PROTOCOL,
        "profile": SNAPSHOT_PROFILE,
        "profiles": Value::Object(profiles),
        "callbacks_enabled": false,
        "generated_tokens": 0,
        "execution_mode": "split18-30",
    });

    let rendered = serde_json::to_string_pretty(&manifest)
        .map_err(|err| BuildError::invalid(format!("JSON error: {err}")))?;
    fs::write(output.join(MANIFEST_NAME), format!("{rendered}\n"))?;
    Ok(manifest)
}

/// Build the state-snapshot worker using the default native C++ source directory
/// (`unridden/api/native`).
pub fn build_snapshot(base: &Path, output: &Path) -> Result<Value> {
    let native_dir = default_source_dir()?;
    build_snapshot_from_source(base, output, &native_dir, &SystemCommandRunner)
}
