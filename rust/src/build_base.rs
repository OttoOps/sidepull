//! Produce the `llama.cpp` base runtime that the native API worker links against.
//!
//! Mirrors `scripts/unridden/build_base_runtime.py`: fetches or verifies a pinned
//! `llama.cpp` revision, safely extracts its source tree into `headers/`, applies
//! recorded patches, builds the shared libraries capped at `MAX_JOBS = 4`, stages
//! CUDA redistributables or validates macOS dylib dependencies, and writes `build.json`.

use crate::{
    build_worker::{
        BuildError, Result, TESTED_LLAMA_REVISION, TESTED_LLAMA_TAG, UPSTREAM_LLAMA_REVISION,
        UPSTREAM_LLAMA_TAG, is_tested_revision, sha256_helper,
    },
    bundle::{
        self, MACOS_MINIMUM, MACOS_PLATFORM, MANIFEST_NAME, digest, host_platform, resolve_path,
    },
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    io::{self, Cursor},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};
use tar::Archive;

pub const UPSTREAM_REPOSITORY: &str = "https://github.com/ggml-org/llama.cpp.git";
pub const MAX_JOBS: usize = 4;

pub const CPU_LIBRARIES: [&str; 5] = ["llama", "llama-common", "ggml", "ggml-base", "ggml-cpu"];
pub const CUDA_LIBRARY: &str = "ggml-cuda";
pub const METAL_LIBRARIES: [&str; 2] = ["ggml-metal", "ggml-blas"];
pub const BACKENDS: [&str; 3] = ["cpu", "cuda", "metal"];
pub const MACOS_DEPLOYMENT_TARGET: &str = MACOS_MINIMUM;
pub const MACOS_SYSTEM_PREFIXES: [&str; 2] = ["/usr/lib/", "/System/Library/"];
pub const CUDA_REDISTRIBUTABLE_PREFIXES: [&str; 3] =
    ["libcudart.so.", "libcublas.so.", "libcublasLt.so."];

#[derive(Clone, Debug)]
pub struct CommandOutput {
    pub success: bool,
    pub code: Option<i32>,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
}

/// Pluggable system environment so base-runtime builds can be tested offline without
/// network, `git`, `patch`, `cmake`, `ldd`, `otool`, or a GPU.
pub trait BaseBuildEnv {
    fn host_platform(&self) -> String {
        host_platform(None, None)
    }

    fn run(&self, program: &str, args: &[String]) -> Result<()> {
        let status = Command::new(program).args(args).status()?;
        if status.success() {
            Ok(())
        } else {
            Err(BuildError::command(program, status.code(), ""))
        }
    }

    fn capture(&self, program: &str, args: &[String]) -> Result<CommandOutput> {
        let output = Command::new(program)
            .args(args)
            .stdin(Stdio::null())
            .output()?;
        Ok(CommandOutput {
            success: output.status.success(),
            code: output.status.code(),
            stdout: output.stdout,
            stderr: output.stderr,
        })
    }

    fn linked_libraries(&self, library: &Path) -> Result<BTreeMap<String, PathBuf>> {
        let output = self.capture("ldd", &[library.display().to_string()])?;
        if !output.success {
            let detail = String::from_utf8_lossy(&output.stderr).trim().to_owned();
            return Err(BuildError::command("ldd", output.code, detail));
        }
        Ok(parse_ldd_output(&String::from_utf8_lossy(&output.stdout)))
    }

    fn macos_dependencies(&self, library: &Path) -> Result<Vec<String>> {
        let output = self.capture("otool", &["-L".to_owned(), library.display().to_string()])?;
        if !output.success {
            let detail = String::from_utf8_lossy(&output.stderr).trim().to_owned();
            return Err(BuildError::command("otool", output.code, detail));
        }
        Ok(parse_otool_output(&String::from_utf8_lossy(&output.stdout)))
    }
}

#[derive(Default, Debug, Clone, Copy)]
pub struct SystemBaseBuildEnv;

impl BaseBuildEnv for SystemBaseBuildEnv {}

#[derive(Clone, Debug)]
pub struct BaseBuildOptions {
    pub out: PathBuf,
    pub revision: String,
    pub llama_source: Option<PathBuf>,
    pub repository: String,
    pub cuda: bool,
    pub cuda_architectures: Option<String>,
    pub native: Option<bool>,
    pub cuda_redistributables: bool,
    pub jobs: usize,
    pub keep_checkout: bool,
    pub patches: Vec<PathBuf>,
    pub metal: bool,
    pub host: Option<String>,
}

impl Default for BaseBuildOptions {
    fn default() -> Self {
        Self {
            out: PathBuf::new(),
            revision: UPSTREAM_LLAMA_REVISION.to_owned(),
            llama_source: None,
            repository: UPSTREAM_REPOSITORY.to_owned(),
            cuda: false,
            cuda_architectures: None,
            native: None,
            cuda_redistributables: true,
            jobs: MAX_JOBS,
            keep_checkout: false,
            patches: Vec::new(),
            metal: false,
            host: None,
        }
    }
}

pub fn backend_libraries(backend: &str) -> Vec<&'static str> {
    let mut libs = CPU_LIBRARIES.to_vec();
    if backend == "cuda" {
        libs.push(CUDA_LIBRARY);
    } else if backend == "metal" {
        libs.extend_from_slice(&METAL_LIBRARIES);
    }
    libs
}

/// Refuse a backend this host cannot build before anything is fetched.
pub fn check_backend_host(backend: &str, host: &str) -> Result<()> {
    if backend == "metal" && host != MACOS_PLATFORM {
        return Err(BuildError::invalid(format!(
            "--metal builds on Apple Silicon macOS ({MACOS_PLATFORM}); this machine is {host}"
        )));
    }
    if backend == "cuda" && host.starts_with("macos-") {
        return Err(BuildError::invalid(
            "--cuda does not build on macOS; use --metal",
        ));
    }
    Ok(())
}

fn is_full_hex_sha(value: &str) -> bool {
    value.len() == 40
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'))
}

/// Verify full commit IDs and pinned release tags before exporting.
pub fn check_tested_ref(revision: &str, commit: &str) -> Result<bool> {
    let expected = if revision == UPSTREAM_LLAMA_TAG {
        UPSTREAM_LLAMA_REVISION.to_owned()
    } else if revision == TESTED_LLAMA_TAG {
        TESTED_LLAMA_REVISION.to_owned()
    } else {
        revision.to_ascii_lowercase()
    };
    if is_full_hex_sha(&expected) && commit != expected {
        return Err(BuildError::invalid(format!(
            "{revision} resolves to {commit}, expected {expected}"
        )));
    }
    Ok(is_tested_revision(commit))
}

#[derive(Clone, Debug, Default)]
pub struct ConfigureOptions<'a> {
    pub cuda: bool,
    pub cuda_architectures: Option<&'a str>,
    pub native: bool,
    pub metal: bool,
    pub macos_deployment_target: Option<&'a str>,
}

/// Pure helper returning the CMake configure flags for one base runtime build.
pub fn configure_options(opts: &ConfigureOptions<'_>) -> Vec<String> {
    let mut options = vec![
        "-DCMAKE_BUILD_TYPE=Release".to_owned(),
        "-DBUILD_SHARED_LIBS=ON".to_owned(),
        "-DLLAMA_BUILD_COMMON=ON".to_owned(),
        "-DLLAMA_BUILD_TOOLS=OFF".to_owned(),
        "-DLLAMA_BUILD_TESTS=OFF".to_owned(),
        "-DLLAMA_BUILD_EXAMPLES=OFF".to_owned(),
        "-DLLAMA_BUILD_SERVER=OFF".to_owned(),
        "-DLLAMA_BUILD_APP=OFF".to_owned(),
        "-DLLAMA_BUILD_UI=OFF".to_owned(),
        "-DLLAMA_OPENSSL=OFF".to_owned(),
        format!("-DGGML_CUDA={}", if opts.cuda { "ON" } else { "OFF" }),
        "-DGGML_CUDA_NCCL=OFF".to_owned(),
    ];
    if let Some(target) = opts.macos_deployment_target {
        options.push(format!(
            "-DGGML_METAL={}",
            if opts.metal { "ON" } else { "OFF" }
        ));
        options.push(format!(
            "-DGGML_BLAS={}",
            if opts.metal { "ON" } else { "OFF" }
        ));
        options.push("-DGGML_OPENMP=OFF".to_owned());
        options.push(format!("-DCMAKE_OSX_DEPLOYMENT_TARGET={target}"));
        if opts.metal {
            options.push("-DGGML_METAL_EMBED_LIBRARY=ON".to_owned());
            options.push("-DGGML_BLAS_VENDOR=Apple".to_owned());
            options.push("-DCMAKE_OSX_ARCHITECTURES=arm64".to_owned());
        }
    } else {
        options.push("-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON".to_owned());
        options.push("-DCMAKE_INSTALL_RPATH=$ORIGIN".to_owned());
    }
    if !opts.native {
        options.push("-DGGML_NATIVE=OFF".to_owned());
    }
    if let Some(architectures) = opts.cuda_architectures {
        options.push(format!("-DCMAKE_CUDA_ARCHITECTURES={architectures}"));
    }
    options
}

/// Configure the `llama.cpp` CMake build in `runtime` from `headers`.
pub fn configure(
    headers: &Path,
    runtime: &Path,
    opts: &ConfigureOptions<'_>,
    env: &dyn BaseBuildEnv,
) -> Result<Vec<String>> {
    let options = configure_options(opts);
    let mut args = vec![
        "-S".to_owned(),
        headers.display().to_string(),
        "-B".to_owned(),
        runtime.display().to_string(),
    ];
    args.extend(options.iter().cloned());
    env.run("cmake", &args)?;
    Ok(options)
}

pub fn compile_libraries(
    runtime: &Path,
    backend: &str,
    jobs: usize,
    env: &dyn BaseBuildEnv,
) -> Result<()> {
    let mut args = vec![
        "--build".to_owned(),
        runtime.display().to_string(),
        "--target".to_owned(),
    ];
    for target in backend_libraries(backend) {
        args.push(target.to_owned());
    }
    args.push("-j".to_owned());
    args.push(jobs.to_string());
    env.run("cmake", &args)
}

pub fn fetch_revision(
    destination: &Path,
    repository: &str,
    revision: &str,
    env: &dyn BaseBuildEnv,
) -> Result<String> {
    fs::create_dir_all(destination)?;
    let dest = destination.display().to_string();
    env.run(
        "git",
        &[
            "-C".to_owned(),
            dest.clone(),
            "init".to_owned(),
            "--quiet".to_owned(),
        ],
    )?;
    env.run(
        "git",
        &[
            "-C".to_owned(),
            dest.clone(),
            "remote".to_owned(),
            "add".to_owned(),
            "origin".to_owned(),
            repository.to_owned(),
        ],
    )?;
    env.run(
        "git",
        &[
            "-C".to_owned(),
            dest,
            "fetch".to_owned(),
            "--quiet".to_owned(),
            "--depth".to_owned(),
            "1".to_owned(),
            "origin".to_owned(),
            revision.to_owned(),
        ],
    )?;
    Ok("FETCH_HEAD".to_owned())
}

pub fn verify_revision(source: &Path, revision: &str, env: &dyn BaseBuildEnv) -> Result<String> {
    let output = env.capture(
        "git",
        &[
            "-C".to_owned(),
            source.display().to_string(),
            "cat-file".to_owned(),
            "-t".to_owned(),
            revision.to_owned(),
        ],
    )?;
    let kind = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    if !output.success || !matches!(kind.as_str(), "commit" | "tag") {
        return Err(BuildError::invalid(format!(
            "{} does not contain revision {revision}; fetch it or drop --llama-source",
            source.display()
        )));
    }
    Ok(revision.to_owned())
}

pub fn resolve_commit(source: &Path, name: &str, env: &dyn BaseBuildEnv) -> Result<String> {
    let output = env.capture(
        "git",
        &[
            "-C".to_owned(),
            source.display().to_string(),
            "rev-parse".to_owned(),
            "--verify".to_owned(),
            format!("{name}^{{commit}}"),
        ],
    )?;
    let commit = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    if !output.success || commit.len() != 40 {
        return Err(BuildError::invalid(format!(
            "Could not resolve {name} to a commit in {}",
            source.display()
        )));
    }
    Ok(commit)
}

/// Safely extract a raw `git archive` tar byte stream into `headers`, reusing
/// `bundle::extract_tar` traversal/symlink guards and checking `include/llama.h`
/// and the bundled `sha256.c` helper.
pub fn export_headers_from_tar(archive_bytes: &[u8], headers: &Path) -> Result<()> {
    fs::create_dir_all(headers)?;
    let mut tar_archive = Archive::new(Cursor::new(archive_bytes));
    if let Err(err) = bundle::extract_tar(&mut tar_archive, headers) {
        let _ = fs::remove_dir_all(headers);
        return Err(err.into());
    }
    if !headers.join("include").join("llama.h").is_file() {
        let _ = fs::remove_dir_all(headers);
        return Err(BuildError::invalid(
            "Exported snapshot is missing include/llama.h",
        ));
    }
    if let Err(err) = sha256_helper(headers) {
        let _ = fs::remove_dir_all(headers);
        return Err(err);
    }
    Ok(())
}

/// Export the committed source tree `name` from `source` into `headers` via `git archive`.
pub fn export_headers(
    source: &Path,
    name: &str,
    headers: &Path,
    env: &dyn BaseBuildEnv,
) -> Result<()> {
    let output = env.capture(
        "git",
        &[
            "-C".to_owned(),
            source.display().to_string(),
            "archive".to_owned(),
            name.to_owned(),
        ],
    )?;
    if !output.success {
        let detail = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        return Err(BuildError::command("git", output.code, detail));
    }
    export_headers_from_tar(&output.stdout, headers)
}

pub fn apply_patches(
    headers: &Path,
    patches: &[PathBuf],
    env: &dyn BaseBuildEnv,
) -> Result<BTreeMap<String, String>> {
    let mut applied = BTreeMap::new();
    for patch in patches {
        let resolved = resolve_path(patch)?;
        if !resolved.is_file() {
            return Err(BuildError::invalid(format!(
                "Patch {} does not exist",
                patch.display()
            )));
        }
        let name = resolved
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| {
                BuildError::invalid(format!("Invalid patch filename: {}", patch.display()))
            })?
            .to_owned();
        if applied.contains_key(&name) {
            return Err(BuildError::invalid(format!("Patch {name} is named twice")));
        }
        env.run(
            "patch",
            &[
                "--forward".to_owned(),
                "--fuzz=0".to_owned(),
                "--batch".to_owned(),
                "--no-backup-if-mismatch".to_owned(),
                "-p1".to_owned(),
                "-d".to_owned(),
                headers.display().to_string(),
                "-i".to_owned(),
                resolved.display().to_string(),
            ],
        )?;
        applied.insert(name, digest(&resolved)?);
    }
    Ok(applied)
}

/// Parse `ldd` stdout lines (`soname => /resolved/path (0x...)`) into `soname -> path`.
pub fn parse_ldd_output(stdout: &str) -> BTreeMap<String, PathBuf> {
    let mut resolved = BTreeMap::new();
    for line in stdout.lines() {
        let Some((soname, remainder)) = line.split_once(" => ") else {
            continue;
        };
        let target = remainder.split(" (").next().unwrap_or("").trim();
        if !target.is_empty() {
            resolved.insert(soname.trim().to_owned(), PathBuf::from(target));
        }
    }
    resolved
}

/// Match the required NVIDIA CUDA redistributable sonames (`libcudart`, `libcublas`,
/// `libcublasLt`) from `linked`, requiring exactly one library per prefix.
pub fn match_cuda_redistributables(
    backend_name: &str,
    linked: &BTreeMap<String, PathBuf>,
) -> Result<Vec<(String, PathBuf)>> {
    let mut matched = Vec::with_capacity(CUDA_REDISTRIBUTABLE_PREFIXES.len());
    for prefix in CUDA_REDISTRIBUTABLE_PREFIXES {
        let hits: Vec<&String> = linked
            .keys()
            .filter(|name| name.starts_with(prefix))
            .collect();
        if hits.len() != 1 {
            return Err(BuildError::invalid(format!(
                "{backend_name} links {} libraries matching {prefix}*; expected exactly one",
                hits.len()
            )));
        }
        let soname = hits[0].clone();
        let target = linked[&soname].clone();
        matched.push((soname, target));
    }
    Ok(matched)
}

pub fn stage_cuda_redistributables(
    libraries: &Path,
    env: &dyn BaseBuildEnv,
) -> Result<Vec<String>> {
    let backend = resolve_path(&libraries.join(format!("lib{CUDA_LIBRARY}.so")))?;
    let backend_name = backend.file_name().map_or_else(
        || backend.display().to_string(),
        |s| s.to_string_lossy().into_owned(),
    );
    let linked = env.linked_libraries(&backend)?;
    let matches = match_cuda_redistributables(&backend_name, &linked)?;
    let mut staged = Vec::with_capacity(matches.len());
    for (soname, raw_source) in matches {
        let source = resolve_path(&raw_source)?;
        if !source.is_file() {
            return Err(BuildError::Io(io::Error::new(
                io::ErrorKind::NotFound,
                source.display().to_string(),
            )));
        }
        fs::copy(&source, libraries.join(&soname))?;
        staged.push(soname);
    }
    staged.sort();
    Ok(staged)
}

/// Parse `otool -L` stdout into install-name dependencies.
pub fn parse_otool_output(stdout: &str) -> Vec<String> {
    stdout
        .lines()
        .skip(1)
        .filter(|line| line.starts_with('\t') || line.starts_with(' '))
        .map(|line| line.trim().split(" (").next().unwrap_or("").to_owned())
        .collect()
}

pub fn check_macos_dependencies(
    libraries: &Path,
    names: &[String],
    env: &dyn BaseBuildEnv,
) -> Result<()> {
    let root = resolve_path(libraries)?;
    for name in names {
        for dependency in env.macos_dependencies(&libraries.join(name))? {
            if let Some(relative) = dependency
                .strip_prefix("@rpath/")
                .or_else(|| dependency.strip_prefix("@loader_path/"))
            {
                let target = libraries.join(relative);
                if !target.is_file() || !resolve_path(&target)?.starts_with(&root) {
                    return Err(BuildError::invalid(format!(
                        "{name} depends on {dependency}, which is not in the runtime"
                    )));
                }
                continue;
            }
            if MACOS_SYSTEM_PREFIXES
                .iter()
                .any(|prefix| dependency.starts_with(prefix))
            {
                continue;
            }
            return Err(BuildError::invalid(format!(
                "{name} depends on {dependency}, outside the runtime"
            )));
        }
    }
    Ok(())
}

pub fn inventory(
    libraries: &Path,
    backend: &str,
    redistributables: &[String],
    suffix: &str,
) -> Result<BTreeMap<String, String>> {
    let mut checksums = BTreeMap::new();
    for name in backend_libraries(backend) {
        let link = libraries.join(format!("lib{name}{suffix}"));
        if !link.exists() {
            return Err(BuildError::Io(io::Error::new(
                io::ErrorKind::NotFound,
                link.display().to_string(),
            )));
        }
        let resolved = resolve_path(&link)?;
        let resolved_name = resolved
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| {
                BuildError::invalid(format!("invalid library filename: {}", resolved.display()))
            })?
            .to_owned();
        checksums.insert(resolved_name, digest(&resolved)?);
    }
    for soname in redistributables {
        checksums.insert(soname.clone(), digest(&libraries.join(soname))?);
    }
    Ok(checksums)
}

/// Orchestrate a full base runtime build using `env`.
pub fn build_with(options: &BaseBuildOptions, env: &dyn BaseBuildEnv) -> Result<Value> {
    let out = resolve_path(&options.out)?;
    if fs::symlink_metadata(&out).is_ok() {
        return Err(BuildError::invalid(
            "Output directory exists; choose a new one",
        ));
    }
    if !(1..=MAX_JOBS).contains(&options.jobs) {
        return Err(BuildError::invalid(format!(
            "--jobs must be between 1 and {MAX_JOBS}"
        )));
    }
    if options.cuda && options.metal {
        return Err(BuildError::invalid(
            "--cuda and --metal are separate builds; pick one",
        ));
    }
    let backend = if options.cuda {
        "cuda"
    } else if options.metal {
        "metal"
    } else {
        "cpu"
    };
    let platform = options.host.clone().unwrap_or_else(|| env.host_platform());
    check_backend_host(backend, &platform)?;
    let macos = platform.starts_with("macos-");
    let deployment_target = macos.then_some(MACOS_DEPLOYMENT_TARGET);
    let native = options.native.unwrap_or(!options.metal);

    fs::create_dir_all(&out)?;
    let (checkout, source, name) = match &options.llama_source {
        None => {
            let checkout = out.join("llama.cpp-checkout");
            let name = fetch_revision(&checkout, &options.repository, &options.revision, env)?;
            (Some(checkout.clone()), checkout, name)
        }
        Some(existing) => {
            let resolved = resolve_path(existing)?;
            let name = verify_revision(&resolved, &options.revision, env)?;
            (None, resolved, name)
        }
    };
    let commit = resolve_commit(&source, &name, env)?;
    let tested = check_tested_ref(&options.revision, &commit)?;

    let headers = out.join("headers");
    let runtime = out.join("runtime");
    export_headers(&source, &commit, &headers, env)?;
    let applied_patches = apply_patches(&headers, &options.patches, env)?;
    let cmake_options = configure(
        &headers,
        &runtime,
        &ConfigureOptions {
            cuda: options.cuda,
            cuda_architectures: options.cuda_architectures.as_deref(),
            native,
            metal: options.metal,
            macos_deployment_target: deployment_target,
        },
        env,
    )?;
    compile_libraries(&runtime, backend, options.jobs, env)?;

    let libraries = runtime.join("bin");
    if !libraries.is_dir() {
        return Err(BuildError::invalid(format!(
            "Expected shared libraries in {}",
            libraries.display()
        )));
    }
    let staged = if options.cuda && options.cuda_redistributables {
        stage_cuda_redistributables(&libraries, env)?
    } else {
        Vec::new()
    };
    let checksums = inventory(
        &libraries,
        backend,
        &staged,
        if macos { ".dylib" } else { ".so" },
    )?;
    if macos {
        let names: Vec<String> = checksums.keys().cloned().collect();
        check_macos_dependencies(&libraries, &names, env)?;
    }

    if let Some(ref checkout_dir) = checkout
        && !options.keep_checkout
    {
        fs::remove_dir_all(checkout_dir)?;
    }

    let llama_repository = if options.llama_source.is_none() {
        options.repository.clone()
    } else {
        source.display().to_string()
    };

    let manifest = json!({
        "schema_version": 1,
        "llama_ref": options.revision,
        "llama_revision": commit,
        "tested_llama_tag": TESTED_LLAMA_TAG,
        "tested_llama_revision": TESTED_LLAMA_REVISION,
        "tested_revision": tested,
        "llama_repository": llama_repository,
        "runtime_dir": libraries.display().to_string(),
        "runtime_sha256": checksums,
        "platform": platform,
        "backend": backend,
        "macos_deployment_target": deployment_target,
        "cuda": options.cuda,
        "cuda_architectures": options.cuda_architectures,
        "cuda_redistributables": staged,
        "ggml_native": native,
        "cpu_only": backend == "cpu",
        "cmake_options": cmake_options,
        "patches": applied_patches,
    });

    let rendered = serde_json::to_string_pretty(&manifest)
        .map_err(|err| BuildError::invalid(format!("JSON error: {err}")))?;
    fs::write(out.join(MANIFEST_NAME), format!("{rendered}\n"))?;
    Ok(manifest)
}

pub fn build(options: &BaseBuildOptions) -> Result<Value> {
    build_with(options, &SystemBaseBuildEnv)
}
