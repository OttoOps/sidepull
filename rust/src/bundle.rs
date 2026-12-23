//! On-disk layout, manifest resolution, archiving, and verification for native worker bundles.
//!
//! A worker install is one self-contained directory:
//! - `<dir>/build.json`: the build manifest
//! - `<dir>/build/sidepull-worker` (or `build/sidepull-snapshot-worker`): the executable
//! - `<dir>/runtime/`: shared libraries it links and dlopens (`*.so*` on Linux, `*.dylib` on macOS)
//!
//! Schema 2 manifests record `executable` and `runtime_dir` relative to the manifest so the same
//! bytes verify wherever they are unpacked. Schema 1 manifests record absolute paths and remain
//! readable for pre-0.2.0 installs, but are not relocatable.

pub use crate::worker_names::{KINDS, SNAPSHOT_WORKER_RELATIVE, WORKER_RELATIVE};
use crate::worker_names::{LEGACY_KINDS, manifest_kind};
use crc32fast::Hasher as Crc32Hasher;
use flate2::{Compress, Compression, FlushCompress, Status, read::GzDecoder};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, VecDeque},
    env,
    ffi::OsString,
    fmt,
    fs::{self, File, OpenOptions},
    io::{self, Write},
    path::{Component, Path, PathBuf},
    thread,
};
use tar::{Archive, Builder, EntryType};

pub const MANIFEST_SCHEMA_VERSION: u64 = 2;
pub const SUPPORTED_SCHEMA_VERSIONS: [u64; 2] = [1, 2];

pub const MANIFEST_NAME: &str = "build.json";
pub const RUNTIME_RELATIVE: &str = "runtime";

pub const BUNDLE_MEMBERS: [&str; 3] = [MANIFEST_NAME, "build", RUNTIME_RELATIVE];

pub const LINUX_PLATFORM: &str = "linux-x64";
pub const MACOS_PLATFORM: &str = "macos-arm64";
pub const MACOS_MINIMUM: &str = "14.0";

pub const PLATFORM_FLAVORS: &[(&str, &[&str])] = &[
    (LINUX_PLATFORM, &["cuda13", "cuda12", "cpu"]),
    (MACOS_PLATFORM, &["metal"]),
];

pub const FLAVORS: [&str; 4] = ["cuda13", "cuda12", "cpu", "metal"];

pub const FLAVOR_BACKENDS: &[(&str, &str)] = &[
    ("cuda13", "cuda"),
    ("cuda12", "cuda"),
    ("cpu", "cpu"),
    ("metal", "metal"),
];

pub const KIND_PLATFORMS: &[(&str, &[&str])] = &[
    ("worker", &[LINUX_PLATFORM, MACOS_PLATFORM]),
    ("snapshot-worker", &[LINUX_PLATFORM]),
];

const MAX_SYMLINK_DEPTH: usize = 40;

#[derive(Debug)]
pub enum BundleError {
    Invalid(String),
    Io(io::Error),
}

impl BundleError {
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid(message.into())
    }
}

impl fmt::Display for BundleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) => f.write_str(message),
            Self::Io(err) => fmt::Display::fmt(err, f),
        }
    }
}

impl std::error::Error for BundleError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Invalid(_) => None,
            Self::Io(err) => Some(err),
        }
    }
}

impl From<io::Error> for BundleError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

pub type Result<T> = std::result::Result<T, BundleError>;

pub fn host_platform(system: Option<&str>, machine: Option<&str>) -> String {
    let raw_system = system.unwrap_or(env::consts::OS).to_ascii_lowercase();
    let raw_machine = machine.unwrap_or(env::consts::ARCH).to_ascii_lowercase();
    let os = match raw_system.as_str() {
        "linux" => "linux",
        "darwin" | "macos" => "macos",
        other => other,
    };
    let arch = match raw_machine.as_str() {
        "x86_64" | "amd64" => "x64",
        "arm64" | "aarch64" => "arm64",
        other => other,
    };
    format!("{os}-{arch}")
}

pub fn flavor_platform(flavor: &str) -> Result<&'static str> {
    for &(platform, flavors) in PLATFORM_FLAVORS {
        if flavors.contains(&flavor) {
            return Ok(platform);
        }
    }
    Err(BundleError::invalid(format!("unknown flavor {flavor}")))
}

pub fn flavor_backend(flavor: &str) -> Result<&'static str> {
    for &(name, backend) in FLAVOR_BACKENDS {
        if name == flavor {
            return Ok(backend);
        }
    }
    Err(BundleError::invalid(format!("unknown flavor {flavor}")))
}

pub fn kind_executable(kind: &str) -> Result<&'static str> {
    for &(name, relative) in KINDS {
        if name == kind {
            return Ok(relative);
        }
    }
    Err(BundleError::invalid(format!("unknown bundle kind {kind}")))
}

pub fn kind_platforms(kind: &str) -> Result<&'static [&'static str]> {
    for &(name, platforms) in KIND_PLATFORMS {
        if name == kind {
            return Ok(platforms);
        }
    }
    Err(BundleError::invalid(format!("unknown bundle kind {kind}")))
}

/// The filename used when publishing a new bundle (ADR 0028).
pub fn asset_name(version: &str, flavor: &str, kind: &str) -> Result<String> {
    asset_filename("sidepull", version, flavor, kind)
}

/// The filename in releases published before the worker rename.
pub fn legacy_asset_name(version: &str, flavor: &str, kind: &str) -> Result<String> {
    asset_filename("unridden", version, flavor, kind)
}

fn asset_filename(product: &str, version: &str, flavor: &str, kind: &str) -> Result<String> {
    if version.is_empty()
        || !version
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'+' | b'-'))
    {
        return Err(BundleError::invalid("invalid bundle version"));
    }
    let platform = flavor_platform(flavor)?;
    let platforms = kind_platforms(kind)?;
    if !platforms.contains(&platform) {
        return Err(BundleError::invalid(format!(
            "{kind} bundles are not built for {platform}"
        )));
    }
    Ok(format!(
        "{product}-{kind}-{version}-{platform}-{flavor}.tar.gz"
    ))
}

pub fn library_path_variable(system: Option<&str>) -> &'static str {
    let raw = system.unwrap_or(env::consts::OS).to_ascii_lowercase();
    if matches!(raw.as_str(), "darwin" | "macos") {
        "DYLD_LIBRARY_PATH"
    } else {
        "LD_LIBRARY_PATH"
    }
}

pub fn runtime_environment(
    env: &BTreeMap<String, String>,
    runtime_dir: &Path,
    system: Option<&str>,
) -> BTreeMap<String, String> {
    let variable = library_path_variable(system);
    let mut updated = env.clone();
    let value = match env.get(variable) {
        Some(current) if !current.is_empty() => format!("{}:{current}", runtime_dir.display()),
        _ => runtime_dir.display().to_string(),
    };
    updated.insert(variable.to_owned(), value);
    updated
}

pub fn bundle_executable(directory: &Path, executable: &Path) -> Result<&'static str> {
    for &(_, relative) in KINDS.iter().chain(LEGACY_KINDS) {
        if executable.as_os_str() == directory.join(relative).as_os_str() {
            return Ok(relative);
        }
    }
    let allowed = KINDS
        .iter()
        .map(|&(_, rel)| rel)
        .collect::<Vec<_>>()
        .join(" or ");
    Err(BundleError::invalid(format!(
        "bundle executable is not {allowed}"
    )))
}

fn bundle_layout(directory: &Path, manifest: &Value) -> Result<(&'static str, PathBuf)> {
    let (executable, runtime) = resolve_manifest_paths(manifest, &directory.join(MANIFEST_NAME))?;
    let relative = bundle_executable(directory, &executable)?;
    if manifest["executable"] != relative {
        return Err(BundleError::invalid(
            "bundle executable must name its exact path without redirects",
        ));
    }
    if manifest_kind(manifest).is_none() {
        return Err(BundleError::invalid(
            "bundle executable conflicts with the manifest protocol or execution mode",
        ));
    }
    if manifest["runtime_dir"] != RUNTIME_RELATIVE || runtime != directory.join(RUNTIME_RELATIVE) {
        return Err(BundleError::invalid(format!(
            "bundle runtime_dir is not {RUNTIME_RELATIVE}"
        )));
    }
    Ok((relative, runtime))
}

pub fn manifest_schema_version(manifest: &Value) -> Result<u64> {
    let Some(obj) = manifest.as_object() else {
        return Err(BundleError::invalid("manifest must be an object"));
    };
    let raw = obj.get("schema_version");
    if let Some(version) = raw.and_then(Value::as_u64)
        && SUPPORTED_SCHEMA_VERSIONS.contains(&version)
    {
        return Ok(version);
    }
    let printed = raw.map_or_else(|| "null".to_owned(), Value::to_string);
    let supported = SUPPORTED_SCHEMA_VERSIONS
        .iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    Err(BundleError::invalid(format!(
        "manifest schema_version {printed} is not supported; this build reads {supported}"
    )))
}

enum Step {
    Prefix(OsString),
    Root,
    Parent,
    Normal(OsString),
}

fn push_components_front(queue: &mut VecDeque<Step>, path: &Path) {
    let steps: Vec<Step> = path
        .components()
        .filter_map(|component| match component {
            Component::Prefix(prefix) => Some(Step::Prefix(prefix.as_os_str().to_os_string())),
            Component::RootDir => Some(Step::Root),
            Component::CurDir => None,
            Component::ParentDir => Some(Step::Parent),
            Component::Normal(segment) => Some(Step::Normal(segment.to_os_string())),
        })
        .collect();
    for step in steps.into_iter().rev() {
        queue.push_front(step);
    }
}

/// Resolve symlinks and `.`/`..` components even when trailing path components do not exist,
/// matching Python's `Path.resolve(strict=False)`.
pub(crate) fn resolve_path(path: &Path) -> Result<PathBuf> {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        env::current_dir()?.join(path)
    };
    let mut queue = VecDeque::new();
    push_components_front(&mut queue, &absolute);
    let mut resolved = PathBuf::new();
    let mut symlinks = 0usize;

    while let Some(step) = queue.pop_front() {
        match step {
            Step::Prefix(prefix) => resolved = PathBuf::from(prefix),
            Step::Root => resolved.push(Component::RootDir),
            Step::Parent => {
                resolved.pop();
            }
            Step::Normal(segment) => {
                resolved.push(&segment);
                match fs::symlink_metadata(&resolved) {
                    Ok(meta) if meta.file_type().is_symlink() => {
                        symlinks += 1;
                        if symlinks > MAX_SYMLINK_DEPTH {
                            return Err(BundleError::invalid("too many levels of symbolic links"));
                        }
                        let target = fs::read_link(&resolved)?;
                        resolved.pop();
                        if target.is_absolute() {
                            resolved.clear();
                        }
                        push_components_front(&mut queue, &target);
                    }
                    Ok(_) => {}
                    Err(err) if err.kind() == io::ErrorKind::NotFound => {}
                    Err(err) => return Err(BundleError::Io(err)),
                }
            }
        }
    }
    Ok(resolved)
}

fn resolve_member(root: &Path, raw: Option<&Value>, field: &str, schema: u64) -> Result<PathBuf> {
    let value = raw
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| BundleError::invalid(format!("manifest does not name {field}")))?;
    let path = Path::new(value);
    if schema == 1 {
        if !path.is_absolute() {
            return Err(BundleError::invalid(format!(
                "schema 1 manifest {field} is not an absolute path"
            )));
        }
        return resolve_path(path);
    }
    if path.is_absolute() {
        return Err(BundleError::invalid(format!(
            "manifest {field} must be relative to the manifest directory"
        )));
    }
    let resolved = resolve_path(&root.join(path))?;
    if !resolved.starts_with(root) {
        return Err(BundleError::invalid(format!(
            "manifest {field} escapes the bundle directory"
        )));
    }
    Ok(resolved)
}

pub fn resolve_manifest_paths(
    manifest: &Value,
    manifest_path: &Path,
) -> Result<(PathBuf, PathBuf)> {
    let schema = manifest_schema_version(manifest)?;
    let resolved_manifest = resolve_path(manifest_path)?;
    let root = resolved_manifest
        .parent()
        .ok_or_else(|| BundleError::invalid("manifest path has no parent directory"))?;
    let executable = resolve_member(root, manifest.get("executable"), "executable", schema)?;
    let runtime_dir = resolve_member(root, manifest.get("runtime_dir"), "runtime_dir", schema)?;
    Ok((executable, runtime_dir))
}

pub fn read_manifest(path: &Path) -> Result<Value> {
    let file = File::open(path)?;
    let value: Value = serde_json::from_reader(file)
        .map_err(|err| BundleError::invalid(format!("invalid manifest JSON: {err}")))?;
    if !value.is_object() {
        return Err(BundleError::invalid("manifest must be an object"));
    }
    Ok(value)
}

pub fn digest(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    io::copy(&mut file, &mut hasher)?;
    Ok(format!("{:x}", hasher.finalize()))
}

/// One SHA-256 digest over the sorted compact JSON encoding of `checksums`,
/// matching Python's `json.dumps(checksums, sort_keys=True, separators=(",", ":"))`.
pub fn bundle_digest(checksums: &BTreeMap<String, String>) -> String {
    let encoded = serde_json::to_string(checksums).expect("BTreeMap<String, String> serializes");
    format!("{:x}", Sha256::digest(encoded.as_bytes()))
}

fn single_filename(name: &str) -> bool {
    let mut components = Path::new(name).components();
    matches!(
        (components.next(), components.next()),
        (Some(Component::Normal(_)), None)
    )
}

pub fn verify(directory: &Path) -> Result<Value> {
    let directory = resolve_path(directory)?;
    let manifest_path = directory.join(MANIFEST_NAME);
    let manifest = read_manifest(&manifest_path)?;
    if manifest_schema_version(&manifest)? != MANIFEST_SCHEMA_VERSION {
        return Err(BundleError::invalid(
            "only a relocatable manifest can be verified",
        ));
    }
    let (relative, runtime_dir) = bundle_layout(&directory, &manifest)?;
    let executable = directory.join(relative);
    if !executable.is_file() {
        return Err(BundleError::invalid(format!(
            "bundle is missing {relative}"
        )));
    }
    let expected_exec = manifest.get("executable_sha256").and_then(Value::as_str);
    if expected_exec != Some(digest(&executable)?.as_str()) {
        return Err(BundleError::invalid(
            "executable hash differs from manifest",
        ));
    }
    let checksums = manifest
        .get("runtime_sha256")
        .and_then(Value::as_object)
        .filter(|map| !map.is_empty());
    let Some(checksums) = checksums else {
        return Err(BundleError::invalid(
            "manifest runtime inventory is incomplete",
        ));
    };
    if !runtime_dir.is_dir() {
        return Err(BundleError::invalid(
            "manifest runtime inventory is incomplete",
        ));
    }
    let mut typed = BTreeMap::new();
    for (name, value) in checksums {
        let Some(checksum) = value.as_str() else {
            return Err(BundleError::invalid("manifest runtime checksum is invalid"));
        };
        if !single_filename(name) {
            return Err(BundleError::invalid(format!(
                "manifest runtime entry escapes runtime directory: {name}"
            )));
        }
        let library = runtime_dir.join(name);
        if !resolve_path(&library)?.starts_with(&runtime_dir) {
            return Err(BundleError::invalid(format!(
                "manifest runtime entry escapes runtime directory: {name}"
            )));
        }
        if !library.is_file() {
            return Err(BundleError::invalid(format!("runtime is missing {name}")));
        }
        if digest(&library)? != checksum {
            return Err(BundleError::invalid(format!(
                "runtime hash differs for {name}"
            )));
        }
        typed.insert(name.clone(), checksum.to_owned());
    }
    let expected_bundle = manifest
        .get("runtime_bundle_sha256")
        .and_then(Value::as_str);
    if expected_bundle != Some(bundle_digest(&typed).as_str()) {
        return Err(BundleError::invalid(
            "runtime bundle hash differs from manifest",
        ));
    }
    Ok(manifest)
}

fn parent_dir(path: &Path) -> Option<&Path> {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
}

fn append_tree<W: io::Write>(
    builder: &mut Builder<W>,
    source: &Path,
    arc_path: &Path,
) -> Result<()> {
    let meta = fs::symlink_metadata(source)?;
    let file_type = meta.file_type();
    if file_type.is_symlink() || file_type.is_file() {
        builder.append_path_with_name(source, arc_path)?;
        return Ok(());
    }
    if file_type.is_dir() {
        builder.append_dir(arc_path, source)?;
        let mut children: Vec<OsString> = Vec::new();
        for entry in fs::read_dir(source)? {
            children.push(entry?.file_name());
        }
        children.sort();
        for name in children {
            append_tree(builder, &source.join(&name), &arc_path.join(&name))?;
        }
        return Ok(());
    }
    Err(BundleError::invalid(format!(
        "bundle contains unsupported file type at {}",
        source.display()
    )))
}

const GZIP_HEADER: [u8; 10] = [0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff];
const GZIP_CHUNK_BYTES: usize = 1024 * 1024;
const GZIP_MAX_THREADS: usize = 8;

struct CompressedChunk {
    bytes: Vec<u8>,
    crc: Crc32Hasher,
    uncompressed_len: u32,
}

fn compress_deflate_chunk(
    input: &[u8],
    level: Compression,
    is_final: bool,
) -> io::Result<CompressedChunk> {
    let mut crc = Crc32Hasher::new();
    crc.update(input);
    let mut compressor = Compress::new(level, false);
    let mut out = Vec::with_capacity(input.len().saturating_add(64).max(1024));
    let mut consumed = 0usize;

    while consumed < input.len() {
        if out.capacity() - out.len() < 65_536 {
            out.reserve(65_536);
        }
        let status = compressor
            .compress_vec(&input[consumed..], &mut out, FlushCompress::None)
            .map_err(io::Error::other)?;
        consumed = compressor.total_in() as usize;
        if status == Status::StreamEnd {
            break;
        }
    }

    let flush = if is_final {
        FlushCompress::Finish
    } else {
        FlushCompress::Sync
    };
    loop {
        if out.capacity() - out.len() < 65_536 {
            out.reserve(65_536);
        }
        let cap = out.capacity();
        let status = compressor
            .compress_vec(&[], &mut out, flush)
            .map_err(io::Error::other)?;
        if is_final {
            if status == Status::StreamEnd {
                break;
            }
        } else if out.len() < cap {
            break;
        }
    }

    Ok(CompressedChunk {
        bytes: out,
        crc,
        uncompressed_len: input.len() as u32,
    })
}

/// Single-member RFC 1952 gzip writer that compresses independent 1 MiB chunks
/// in parallel using `Z_SYNC_FLUSH` and `crc32fast::Hasher::combine`, matching
/// `pigz`'s wire format so any standard gzip decoder (`GzDecoder`, `tar -xzf`)
/// reads the output as one stream.
struct ParallelGzipWriter<W: Write> {
    writer: W,
    level: Compression,
    threads: usize,
    header_written: bool,
    pending: Vec<Vec<u8>>,
    current: Vec<u8>,
    crc: Crc32Hasher,
    total_len: u32,
}

impl<W: Write> ParallelGzipWriter<W> {
    fn new(writer: W, level: Compression) -> Self {
        let threads = thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .clamp(1, GZIP_MAX_THREADS);
        Self::with_threads(writer, level, threads)
    }

    fn with_threads(writer: W, level: Compression, threads: usize) -> Self {
        let threads = threads.clamp(1, GZIP_MAX_THREADS);
        Self {
            writer,
            level,
            threads,
            header_written: false,
            pending: Vec::with_capacity(threads + 1),
            current: Vec::with_capacity(GZIP_CHUNK_BYTES),
            crc: Crc32Hasher::new(),
            total_len: 0,
        }
    }

    fn write_header_if_needed(&mut self) -> io::Result<()> {
        if !self.header_written {
            self.writer.write_all(&GZIP_HEADER)?;
            self.header_written = true;
        }
        Ok(())
    }

    fn flush_batch(&mut self, chunks: Vec<Vec<u8>>, final_batch: bool) -> io::Result<()> {
        self.write_header_if_needed()?;
        let count = chunks.len();
        let level = self.level;
        let results: Vec<io::Result<CompressedChunk>> = if count <= 1 || self.threads <= 1 {
            chunks
                .iter()
                .enumerate()
                .map(|(i, chunk)| {
                    compress_deflate_chunk(chunk, level, final_batch && i + 1 == count)
                })
                .collect()
        } else {
            thread::scope(|scope| {
                let handles: Vec<_> = chunks
                    .iter()
                    .enumerate()
                    .map(|(i, chunk)| {
                        let is_final = final_batch && i + 1 == count;
                        scope.spawn(move || compress_deflate_chunk(chunk, level, is_final))
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join()
                            .unwrap_or_else(|_| Err(io::Error::other("gzip worker panicked")))
                    })
                    .collect()
            })
        };

        for res in results {
            let chunk = res?;
            self.writer.write_all(&chunk.bytes)?;
            self.crc.combine(&chunk.crc);
            self.total_len = self.total_len.wrapping_add(chunk.uncompressed_len);
        }
        Ok(())
    }

    fn finish(mut self) -> io::Result<W> {
        let mut chunks = std::mem::take(&mut self.pending);
        if !self.current.is_empty() || chunks.is_empty() {
            chunks.push(std::mem::take(&mut self.current));
        }
        self.flush_batch(chunks, true)?;
        self.writer.write_all(&self.crc.finalize().to_le_bytes())?;
        self.writer.write_all(&self.total_len.to_le_bytes())?;
        self.writer.flush()?;
        Ok(self.writer)
    }
}

impl<W: Write> Write for ParallelGzipWriter<W> {
    fn write(&mut self, mut buf: &[u8]) -> io::Result<usize> {
        let written = buf.len();
        while !buf.is_empty() {
            let space = GZIP_CHUNK_BYTES - self.current.len();
            let take = space.min(buf.len());
            self.current.extend_from_slice(&buf[..take]);
            buf = &buf[take..];
            if self.current.len() == GZIP_CHUNK_BYTES {
                let full =
                    std::mem::replace(&mut self.current, Vec::with_capacity(GZIP_CHUNK_BYTES));
                self.pending.push(full);
                if self.pending.len() > self.threads {
                    let batch: Vec<Vec<u8>> = self.pending.drain(..self.threads).collect();
                    self.flush_batch(batch, false)?;
                }
            }
        }
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

pub fn pack(directory: &Path, archive: &Path) -> Result<PathBuf> {
    let directory = resolve_path(directory)?;
    let manifest_path = directory.join(MANIFEST_NAME);
    let manifest = read_manifest(&manifest_path)?;
    if manifest_schema_version(&manifest)? != MANIFEST_SCHEMA_VERSION {
        return Err(BundleError::invalid(
            "only a relocatable manifest can be packed",
        ));
    }
    let (relative, _) = bundle_layout(&directory, &manifest)?;
    if !directory.join(relative).is_file() {
        return Err(BundleError::invalid(format!(
            "bundle is missing {relative}"
        )));
    }
    if fs::symlink_metadata(archive).is_ok() {
        return Err(BundleError::invalid("archive exists; choose a new file"));
    }
    for member in BUNDLE_MEMBERS {
        let source = directory.join(member);
        if fs::symlink_metadata(&source).is_err() {
            return Err(BundleError::invalid(format!("bundle is missing {member}")));
        }
    }
    if let Some(parent) = parent_dir(archive) {
        fs::create_dir_all(parent)?;
    }
    let file = match OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(archive)
    {
        Ok(file) => file,
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
            return Err(BundleError::invalid("archive exists; choose a new file"));
        }
        Err(err) => return Err(BundleError::Io(err)),
    };
    let result = (|| -> Result<()> {
        let encoder = ParallelGzipWriter::new(file, Compression::default());
        let mut builder = Builder::new(encoder);
        builder.follow_symlinks(false);
        builder.sparse(false);
        for member in BUNDLE_MEMBERS {
            append_tree(&mut builder, &directory.join(member), Path::new(member))?;
        }
        let encoder = builder.into_inner()?;
        encoder.finish()?;
        Ok(())
    })();
    if let Err(err) = result {
        let _ = fs::remove_file(archive);
        return Err(err);
    }
    Ok(archive.to_path_buf())
}

fn sanitize_archive_path(raw: &Path) -> Result<PathBuf> {
    let mut clean = PathBuf::new();
    for component in raw.components() {
        match component {
            Component::RootDir | Component::Prefix(_) => {
                return Err(BundleError::invalid(format!(
                    "archive contains absolute path: {}",
                    raw.display()
                )));
            }
            Component::ParentDir => {
                return Err(BundleError::invalid(format!(
                    "archive member escapes destination: {}",
                    raw.display()
                )));
            }
            Component::CurDir => {}
            Component::Normal(segment) => clean.push(segment),
        }
    }
    Ok(clean)
}

fn validate_symlink_target(rel_path: &Path, target: &Path) -> Result<()> {
    if target.as_os_str().is_empty() {
        return Err(BundleError::invalid(format!(
            "archive symlink has empty target: {}",
            rel_path.display()
        )));
    }
    if target.is_absolute() {
        return Err(BundleError::invalid(format!(
            "archive symlink target must be relative: {}",
            rel_path.display()
        )));
    }
    let mut depth: isize = 0;
    if let Some(parent) = rel_path.parent() {
        for component in parent.components() {
            if matches!(component, Component::Normal(_)) {
                depth += 1;
            }
        }
    }
    for component in target.components() {
        match component {
            Component::RootDir | Component::Prefix(_) => {
                return Err(BundleError::invalid(format!(
                    "archive symlink target must be relative: {}",
                    rel_path.display()
                )));
            }
            Component::CurDir => {}
            Component::ParentDir => {
                depth -= 1;
                if depth < 0 {
                    return Err(BundleError::invalid(format!(
                        "archive symlink escapes destination: {}",
                        rel_path.display()
                    )));
                }
            }
            Component::Normal(_) => depth += 1,
        }
    }
    Ok(())
}

fn ensure_safe_ancestors(root: &Path, rel_path: &Path, raw_path: &Path) -> Result<()> {
    let Some(parent) = rel_path.parent() else {
        return Ok(());
    };
    let mut current = root.to_path_buf();
    for component in parent.components() {
        if let Component::Normal(segment) = component {
            current.push(segment);
            match fs::symlink_metadata(&current) {
                Ok(meta) if meta.file_type().is_symlink() => {
                    return Err(BundleError::invalid(format!(
                        "archive member traverses symlink: {}",
                        raw_path.display()
                    )));
                }
                Ok(meta) if !meta.is_dir() => {
                    return Err(BundleError::invalid(format!(
                        "archive parent is not a directory: {}",
                        raw_path.display()
                    )));
                }
                Ok(_) => {}
                Err(err) if err.kind() == io::ErrorKind::NotFound => {
                    fs::create_dir(&current)?;
                }
                Err(err) => return Err(BundleError::Io(err)),
            }
        }
    }
    Ok(())
}

pub(crate) fn extract_tar<R: io::Read>(
    tar_archive: &mut Archive<R>,
    directory: &Path,
) -> Result<()> {
    let root = resolve_path(directory)?;
    let mut symlinks = Vec::new();

    for entry_result in tar_archive.entries()? {
        let mut entry = entry_result?;
        let entry_type = entry.header().entry_type();
        if matches!(entry_type, EntryType::XGlobalHeader | EntryType::XHeader) {
            continue;
        }
        let raw_path = entry.path()?.into_owned();
        let rel_path = sanitize_archive_path(&raw_path)?;

        if rel_path.as_os_str().is_empty() {
            if entry_type == EntryType::Directory {
                continue;
            }
            return Err(BundleError::invalid(format!(
                "archive contains empty member path: {}",
                raw_path.display()
            )));
        }

        ensure_safe_ancestors(&root, &rel_path, &raw_path)?;
        let dest = root.join(&rel_path);

        match entry_type {
            EntryType::Directory => match fs::symlink_metadata(&dest) {
                Ok(meta) if meta.file_type().is_symlink() => {
                    return Err(BundleError::invalid(format!(
                        "archive directory collides with symlink: {}",
                        raw_path.display()
                    )));
                }
                Ok(meta) if meta.is_dir() => {}
                Ok(_) => {
                    return Err(BundleError::invalid(format!(
                        "archive directory collides with file: {}",
                        raw_path.display()
                    )));
                }
                Err(err) if err.kind() == io::ErrorKind::NotFound => {
                    fs::create_dir(&dest)?;
                }
                Err(err) => return Err(BundleError::Io(err)),
            },
            EntryType::Regular => {
                let mut out = OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&dest)
                    .map_err(|err| {
                        if err.kind() == io::ErrorKind::AlreadyExists {
                            BundleError::invalid(format!(
                                "archive contains duplicate member: {}",
                                raw_path.display()
                            ))
                        } else {
                            BundleError::Io(err)
                        }
                    })?;
                io::copy(&mut entry, &mut out)?;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let mode = entry.header().mode()? & 0o777;
                    let safe_mode = if mode == 0 { 0o644 } else { mode };
                    fs::set_permissions(&dest, fs::Permissions::from_mode(safe_mode))?;
                }
            }
            EntryType::Symlink => {
                let target = entry
                    .link_name()?
                    .ok_or_else(|| {
                        BundleError::invalid(format!(
                            "archive symlink missing target: {}",
                            raw_path.display()
                        ))
                    })?
                    .into_owned();
                validate_symlink_target(&rel_path, &target)?;
                if fs::symlink_metadata(&dest).is_ok() {
                    return Err(BundleError::invalid(format!(
                        "archive contains duplicate member: {}",
                        raw_path.display()
                    )));
                }
                #[cfg(unix)]
                {
                    std::os::unix::fs::symlink(&target, &dest)?;
                }
                #[cfg(not(unix))]
                {
                    return Err(BundleError::invalid(
                        "symlinks in bundle archives require a Unix platform",
                    ));
                }
                symlinks.push(dest);
            }
            EntryType::Link => {
                let raw_target = entry
                    .link_name()?
                    .ok_or_else(|| {
                        BundleError::invalid(format!(
                            "archive hardlink missing target: {}",
                            raw_path.display()
                        ))
                    })?
                    .into_owned();
                let clean_target = sanitize_archive_path(&raw_target)?;
                if clean_target.as_os_str().is_empty() {
                    return Err(BundleError::invalid(format!(
                        "archive hardlink has empty target: {}",
                        raw_path.display()
                    )));
                }
                let target_path = root.join(&clean_target);
                let resolved_target = resolve_path(&target_path)?;
                if !resolved_target.starts_with(&root) {
                    return Err(BundleError::invalid(format!(
                        "archive hardlink escapes destination: {}",
                        raw_path.display()
                    )));
                }
                let target_meta = fs::symlink_metadata(&target_path).map_err(|_| {
                    BundleError::invalid(format!(
                        "archive hardlink target is missing: {}",
                        raw_target.display()
                    ))
                })?;
                if !target_meta.file_type().is_file() {
                    return Err(BundleError::invalid(format!(
                        "archive hardlink must target a regular file: {}",
                        raw_target.display()
                    )));
                }
                if fs::symlink_metadata(&dest).is_ok() {
                    return Err(BundleError::invalid(format!(
                        "archive contains duplicate member: {}",
                        raw_path.display()
                    )));
                }
                fs::hard_link(&target_path, &dest)?;
            }
            other => {
                return Err(BundleError::invalid(format!(
                    "archive contains unsupported entry type {other:?} for {}",
                    raw_path.display()
                )));
            }
        }
    }

    for link in symlinks {
        if !resolve_path(&link)?.starts_with(&root) {
            return Err(BundleError::invalid(format!(
                "archive symlink resolves outside destination: {}",
                link.display()
            )));
        }
    }
    Ok(())
}

fn unpack_into(archive: &Path, directory: &Path) -> Result<()> {
    let root = resolve_path(directory)?;
    let file = File::open(archive)?;
    let decoder = GzDecoder::new(file);
    let mut tar_archive = Archive::new(decoder);
    extract_tar(&mut tar_archive, directory)?;

    // Drain remaining compressed bytes so gzip verifies the CRC32 trailer.
    let mut decoder = tar_archive.into_inner();
    io::copy(&mut decoder, &mut io::sink())?;

    let manifest_path = directory.join(MANIFEST_NAME);
    if !manifest_path.is_file() {
        return Err(BundleError::invalid(format!(
            "archive has no {MANIFEST_NAME} at its root"
        )));
    }
    let manifest = read_manifest(&manifest_path)?;
    if manifest_schema_version(&manifest)? != MANIFEST_SCHEMA_VERSION {
        return Err(BundleError::invalid(
            "only a relocatable manifest can be unpacked",
        ));
    }
    let (relative, _) = bundle_layout(&root, &manifest)?;
    let exec_path = directory.join(relative);
    if !exec_path.is_file() {
        return Err(BundleError::invalid(format!("archive has no {relative}")));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&exec_path, fs::Permissions::from_mode(0o755))?;
    }
    Ok(())
}

pub fn unpack(archive: &Path, directory: &Path) -> Result<PathBuf> {
    if fs::symlink_metadata(directory).is_ok() {
        return Err(BundleError::invalid(
            "output exists; choose a new directory",
        ));
    }
    if let Some(parent) = parent_dir(directory) {
        fs::create_dir_all(parent)?;
    }
    match fs::create_dir(directory) {
        Ok(()) => {}
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
            return Err(BundleError::invalid(
                "output exists; choose a new directory",
            ));
        }
        Err(err) => return Err(BundleError::Io(err)),
    }
    if let Err(err) = unpack_into(archive, directory) {
        let _ = fs::remove_dir_all(directory);
        return Err(err);
    }
    Ok(directory.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    #[test]
    fn parallel_gzip_is_identical_across_thread_counts_including_exact_boundaries() {
        for size in [
            0usize,
            100,
            GZIP_CHUNK_BYTES,
            4 * GZIP_CHUNK_BYTES,
            4 * GZIP_CHUNK_BYTES + 1,
        ] {
            let input: Vec<u8> = (0..size)
                .map(|i| ((i.wrapping_mul(31) ^ (i >> 7)) & 0xff) as u8)
                .collect();
            let mut outputs = Vec::new();
            for threads in [1usize, 2, 4, 8] {
                let mut writer =
                    ParallelGzipWriter::with_threads(Vec::new(), Compression::default(), threads);
                writer.write_all(&input).unwrap();
                let compressed = writer.finish().unwrap();

                let mut decoder = GzDecoder::new(compressed.as_slice());
                let mut roundtrip = Vec::with_capacity(size);
                decoder.read_to_end(&mut roundtrip).unwrap();
                assert_eq!(
                    roundtrip, input,
                    "roundtrip mismatch for size={size} threads={threads}"
                );
                outputs.push(compressed);
            }
            for (idx, out) in outputs.iter().enumerate().skip(1) {
                assert_eq!(
                    out, &outputs[0],
                    "compressed bytes differed for size={size} at thread idx={idx}"
                );
            }
        }
    }
}
