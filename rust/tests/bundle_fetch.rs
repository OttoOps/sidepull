//! Offline integration tests for native bundle tools, worker fetch installer, and the `sidepull` CLI.
//!
//! Zero network calls, zero `nvidia-smi`, zero `gh`, zero GPU.

use flate2::{Compression, read::GzDecoder, write::GzEncoder};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use sidepull::{
    bundle::{
        self, BUNDLE_MEMBERS, MANIFEST_NAME, MANIFEST_SCHEMA_VERSION, RUNTIME_RELATIVE,
        SNAPSHOT_WORKER_RELATIVE, WORKER_RELATIVE, asset_name, bundle_digest, digest,
        flavor_platform, host_platform, library_path_variable, pack, read_manifest,
        resolve_manifest_paths, runtime_environment, unpack, verify,
    },
    fetch::{
        self, CHECKSUM_FILE, DEFAULT_OUTPUTS, FetchEnv, FetchError, FetchOptions,
        RELEASE_REPOSITORY, RenameError, TESTED_LLAMA_REVISION, attestation_repository,
        default_output, detect_flavor, fetch_with, parse_checksums, release_tag, rename_noreplace,
        supported_platform, unsupported_rename_error,
    },
};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    process::Command,
    sync::Mutex,
};
use tar::{Archive, Builder, EntryType, Header};
use tempfile::tempdir;

const VERSION: &str = "0.2.0";
const TAG: &str = "v0.2.0";

fn sha256_bytes(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

fn create_bundle(dir: &Path, binary: &str, overrides: Value) -> PathBuf {
    let worker = dir.join(binary);
    fs::create_dir_all(worker.parent().unwrap()).unwrap();
    fs::write(&worker, b"#!/bin/false\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&worker, fs::Permissions::from_mode(0o755)).unwrap();
    }
    let runtime = dir.join(RUNTIME_RELATIVE);
    fs::create_dir_all(&runtime).unwrap();
    fs::write(runtime.join("libggml-cuda.so.0.24.0"), b"backend").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink("libggml-cuda.so.0.24.0", runtime.join("libggml-cuda.so")).unwrap();

    let mut manifest = json!({
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "llama_revision": "0".repeat(40),
        "executable": binary,
        "runtime_dir": RUNTIME_RELATIVE,
    });
    if let Some(map) = overrides.as_object() {
        for (k, v) in map {
            manifest[k] = v.clone();
        }
    }
    let path = dir.join(MANIFEST_NAME);
    fs::write(&path, serde_json::to_string_pretty(&manifest).unwrap()).unwrap();
    path
}

fn create_verifiable_bundle(dir: &Path) -> PathBuf {
    let worker = dir.join(WORKER_RELATIVE);
    fs::create_dir_all(worker.parent().unwrap()).unwrap();
    fs::write(&worker, b"worker").unwrap();
    let runtime = dir.join(RUNTIME_RELATIVE);
    fs::create_dir_all(&runtime).unwrap();
    let lib = runtime.join("libggml-metal.0.24.0.dylib");
    fs::write(&lib, b"metal").unwrap();
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(
            "libggml-metal.0.24.0.dylib",
            runtime.join("libggml-metal.0.dylib"),
        )
        .unwrap();
        std::os::unix::fs::symlink("libggml-metal.0.dylib", runtime.join("libggml-metal.dylib"))
            .unwrap();
    }
    let mut checksums = BTreeMap::new();
    checksums.insert(
        "libggml-metal.0.24.0.dylib".to_owned(),
        digest(&lib).unwrap(),
    );
    let manifest = json!({
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "llama_revision": "0".repeat(40),
        "platform": "macos-arm64",
        "backend": "metal",
        "executable": WORKER_RELATIVE,
        "executable_sha256": digest(&worker).unwrap(),
        "runtime_dir": RUNTIME_RELATIVE,
        "runtime_sha256": checksums,
        "runtime_bundle_sha256": bundle_digest(&checksums),
    });
    fs::write(
        dir.join(MANIFEST_NAME),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();
    dir.to_path_buf()
}

/// Write a gzip-compressed tar containing a single raw 512-byte USTAR header so
/// tests can construct absolute or `..` paths without `tar::Header::set_path` rejecting them.
fn write_raw_tar_gz(archive: &Path, raw_name: &str, typeflag: u8) {
    let mut block = [0u8; 512];
    let bytes = raw_name.as_bytes();
    assert!(bytes.len() <= 100);
    block[..bytes.len()].copy_from_slice(bytes);
    block[100..108].copy_from_slice(b"0000644\0");
    block[108..116].copy_from_slice(b"0000000\0");
    block[116..124].copy_from_slice(b"0000000\0");
    block[124..136].copy_from_slice(b"00000000000\0");
    block[136..148].copy_from_slice(b"00000000000\0");
    block[148..156].fill(b' ');
    block[156] = typeflag;
    block[257..263].copy_from_slice(b"ustar\0");
    block[263..265].copy_from_slice(b"00");
    let checksum: u32 = block.iter().map(|&b| u32::from(b)).sum();
    let checksum_str = format!("{checksum:06o}\0 ");
    block[148..156].copy_from_slice(checksum_str.as_bytes());

    let file = File::create(archive).unwrap();
    let mut gz = GzEncoder::new(file, Compression::default());
    gz.write_all(&block).unwrap();
    gz.write_all(&[0u8; 1024]).unwrap();
    gz.finish().unwrap();
}

fn release_bundle(source: &Path, executable: &str, revision: &str, flavor: &str) {
    let worker = source.join(executable);
    fs::create_dir_all(worker.parent().unwrap()).unwrap();
    fs::write(&worker, b"worker").unwrap();
    let runtime = source.join(RUNTIME_RELATIVE);
    fs::create_dir_all(&runtime).unwrap();
    let mut manifest = json!({
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "llama_revision": revision,
        "executable": executable,
        "executable_sha256": digest(&worker).unwrap(),
        "runtime_dir": RUNTIME_RELATIVE,
        "execution_mode": "full",
    });
    if executable.ends_with("-snapshot-worker") {
        manifest["protocol"] = json!("unridden-snapshot-v1");
        manifest["execution_mode"] = json!("split18-30");
    }
    let mut libraries = BTreeMap::new();
    let library = match flavor {
        "metal" => {
            manifest["platform"] = json!("macos-arm64");
            manifest["backend"] = json!("metal");
            "libggml-metal.dylib"
        }
        "cuda13" => "libcudart.so.13",
        "cuda12" => "libcudart.so.12",
        "cpu" => "libggml-cpu.so",
        _ => panic!("unknown fixture flavor {flavor}"),
    };
    if flavor.starts_with("cuda") {
        manifest["cuda"] = json!(true);
    }
    fs::write(runtime.join(library), b"runtime").unwrap();
    libraries.insert(library.to_owned(), sha256_bytes(b"runtime"));
    manifest["runtime_bundle_sha256"] = json!(bundle_digest(&libraries));
    manifest["runtime_sha256"] = json!(libraries);
    fs::write(source.join(MANIFEST_NAME), manifest.to_string()).unwrap();
}

fn create_release_assets(root: &Path, corrupt_cuda13: bool, revision: &str) -> PathBuf {
    let assets = root.join("assets");
    fs::create_dir_all(&assets).unwrap();

    let mut lines = Vec::new();
    for flavor in ["cuda13", "cuda12", "cpu", "metal"] {
        let source = root.join(format!("built-{flavor}"));
        release_bundle(&source, WORKER_RELATIVE, revision, flavor);
        let name = asset_name(VERSION, flavor, "worker").unwrap();
        let archive = assets.join(&name);
        pack(&source, &archive).unwrap();
        let mut recorded = digest(&archive).unwrap();
        if corrupt_cuda13 && flavor == "cuda13" {
            recorded = "0".repeat(64);
        }
        lines.push(format!("{recorded}  {name}"));
    }
    fs::write(
        assets.join(CHECKSUM_FILE),
        format!("{}\n", lines.join("\n")),
    )
    .unwrap();
    assets
}

enum AttestBehavior {
    MissingGh,
    Failing(&'static str),
    Passing,
}

type RenameHook = Box<dyn Fn(&Path, &Path) -> Result<(), RenameError> + Send + Sync>;

struct FakeEnv {
    host: String,
    macos_ver: Option<Vec<u32>>,
    driver: Option<Vec<u32>>,
    fail_if_driver_probed: bool,
    fail_if_downloaded: bool,
    assets_dir: Option<PathBuf>,
    attest: AttestBehavior,
    recorded_attest_repos: Mutex<Vec<String>>,
    detected_flavors: Mutex<Vec<(String, String)>>,
    rename_hook: Option<RenameHook>,
}

impl FakeEnv {
    fn linux(assets_dir: PathBuf) -> Self {
        Self {
            host: "linux-x64".to_owned(),
            macos_ver: None,
            driver: None,
            fail_if_driver_probed: false,
            fail_if_downloaded: false,
            assets_dir: Some(assets_dir),
            attest: AttestBehavior::MissingGh,
            recorded_attest_repos: Mutex::new(Vec::new()),
            detected_flavors: Mutex::new(Vec::new()),
            rename_hook: None,
        }
    }
}

impl FetchEnv for FakeEnv {
    fn host_platform(&self) -> String {
        self.host.clone()
    }

    fn macos_version(&self) -> Option<Vec<u32>> {
        self.macos_ver.clone()
    }

    fn nvidia_driver_version(&self) -> Option<Vec<u32>> {
        assert!(
            !self.fail_if_driver_probed,
            "nvidia_driver_version should not be called on macOS"
        );
        self.driver.clone()
    }

    fn download(&self, url: &str, destination: &Path) -> fetch::Result<()> {
        assert!(
            !self.fail_if_downloaded,
            "download should not have been called for {url}"
        );
        let assets = self.assets_dir.as_ref().expect("assets_dir configured");
        let file_name = url.rsplit('/').next().unwrap();
        let source = assets.join(file_name);
        if !source.is_file() {
            return Err(FetchError::new(format!("{url} returned HTTP 404")));
        }
        fs::copy(&source, destination)?;
        Ok(())
    }

    fn verify_attestation(
        &self,
        archive: &Path,
        repository: &str,
        required: bool,
    ) -> fetch::Result<bool> {
        self.recorded_attest_repos
            .lock()
            .unwrap()
            .push(repository.to_owned());
        let name = archive.file_name().unwrap().to_string_lossy();
        match self.attest {
            AttestBehavior::MissingGh => {
                let msg = format!(
                    "gh is not installed, so the GitHub build attestation for {name} was not checked"
                );
                if required {
                    Err(FetchError::new(msg))
                } else {
                    Ok(false)
                }
            }
            AttestBehavior::Failing(detail) => {
                let msg = format!("gh attestation verify failed for {name}: {detail}");
                if required {
                    Err(FetchError::new(msg))
                } else {
                    Ok(false)
                }
            }
            AttestBehavior::Passing => Ok(true),
        }
    }

    fn rename_noreplace(&self, source: &Path, target: &Path) -> Result<(), RenameError> {
        if let Some(hook) = &self.rename_hook {
            hook(source, target)
        } else {
            rename_noreplace(source, target)
        }
    }

    fn on_flavor_detected(&self, flavor: &str, reason: &str) {
        self.detected_flavors
            .lock()
            .unwrap()
            .push((flavor.to_owned(), reason.to_owned()));
    }
}

// =========================================================================
// Bundle tests
// =========================================================================

#[test]
fn relative_members_resolve_against_the_manifest() {
    let dir = tempdir().unwrap();
    let bundle_dir = dir.path().join("api-worker");
    fs::create_dir(&bundle_dir).unwrap();
    let manifest_path = create_bundle(&bundle_dir, WORKER_RELATIVE, json!({}));

    let manifest = read_manifest(&manifest_path).unwrap();
    let (executable, runtime) = resolve_manifest_paths(&manifest, &manifest_path).unwrap();

    let canonical_dir = bundle_dir.canonicalize().unwrap();
    assert_eq!(executable, canonical_dir.join(WORKER_RELATIVE));
    assert_eq!(runtime, canonical_dir.join(RUNTIME_RELATIVE));
}

#[test]
fn relocatable_manifest_may_not_point_outside_itself() {
    let cases = [
        ("/somewhere/sidepull-worker", "relative"),
        ("../outside/sidepull-worker", "escapes"),
        ("", "does not name"),
    ];
    for (value, expected_msg) in cases {
        let dir = tempdir().unwrap();
        let bundle_dir = dir.path().join("api-worker");
        fs::create_dir(&bundle_dir).unwrap();
        let manifest_path =
            create_bundle(&bundle_dir, WORKER_RELATIVE, json!({"executable": value}));
        let manifest = read_manifest(&manifest_path).unwrap();
        let err = resolve_manifest_paths(&manifest, &manifest_path).unwrap_err();
        assert!(
            err.to_string().contains(expected_msg),
            "value={value:?}: got {err}"
        );
    }

    #[cfg(unix)]
    {
        let dir = tempdir().unwrap();
        let outside = dir.path().join("outside");
        fs::write(&outside, b"secret").unwrap();
        let bundle_dir = dir.path().join("api-worker");
        fs::create_dir(&bundle_dir).unwrap();
        let manifest_path = create_bundle(
            &bundle_dir,
            WORKER_RELATIVE,
            json!({"executable": "build/escape-link"}),
        );
        std::os::unix::fs::symlink(&outside, bundle_dir.join("build/escape-link")).unwrap();
        let manifest = read_manifest(&manifest_path).unwrap();
        let err = resolve_manifest_paths(&manifest, &manifest_path).unwrap_err();
        assert!(err.to_string().contains("escapes"), "got {err}");
    }
}

#[test]
fn schema_1_manifest_keeps_absolute_paths_and_refuses_relative() {
    let dir = tempdir().unwrap();
    let bundle_dir = dir.path().join("api-worker");
    fs::create_dir(&bundle_dir).unwrap();
    let canonical = bundle_dir.canonicalize().unwrap();
    let manifest_path = create_bundle(
        &bundle_dir,
        WORKER_RELATIVE,
        json!({
            "schema_version": 1,
            "executable": canonical.join(WORKER_RELATIVE).display().to_string(),
            "runtime_dir": canonical.join(RUNTIME_RELATIVE).display().to_string(),
        }),
    );
    let manifest = read_manifest(&manifest_path).unwrap();
    let (executable, runtime) = resolve_manifest_paths(&manifest, &manifest_path).unwrap();
    assert_eq!(executable, canonical.join(WORKER_RELATIVE));
    assert_eq!(runtime, canonical.join(RUNTIME_RELATIVE));

    let bad = json!({
        "schema_version": 1,
        "executable": WORKER_RELATIVE,
        "runtime_dir": canonical.join(RUNTIME_RELATIVE).display().to_string(),
    });
    let err = resolve_manifest_paths(&bad, &manifest_path).unwrap_err();
    assert!(err.to_string().contains("absolute"), "got {err}");
}

#[test]
fn unknown_schema_version_is_named_in_error() {
    let dir = tempdir().unwrap();
    let bundle_dir = dir.path().join("api-worker");
    fs::create_dir(&bundle_dir).unwrap();
    let manifest_path = create_bundle(&bundle_dir, WORKER_RELATIVE, json!({"schema_version": 99}));
    let manifest = read_manifest(&manifest_path).unwrap();
    let err = resolve_manifest_paths(&manifest, &manifest_path).unwrap_err();
    assert!(err.to_string().contains("schema_version 99"), "got {err}");
}

#[test]
fn packed_bundle_unpacks_to_same_layout_and_omits_stray_files() {
    let dir = tempdir().unwrap();
    let bundle_dir = dir.path().join("api-worker");
    fs::create_dir(&bundle_dir).unwrap();
    create_bundle(&bundle_dir, WORKER_RELATIVE, json!({}));
    fs::write(bundle_dir.join("stray.log"), b"must not be archived").unwrap();

    let archive = pack(&bundle_dir, &dir.path().join("worker.tar.gz")).unwrap();
    let mut names = Vec::new();
    let mut link_target = None;
    {
        let mut tar = Archive::new(GzDecoder::new(File::open(&archive).unwrap()));
        for entry in tar.entries().unwrap() {
            let entry = entry.unwrap();
            let path = entry.path().unwrap().to_string_lossy().into_owned();
            if path == format!("{RUNTIME_RELATIVE}/libggml-cuda.so") {
                assert_eq!(entry.header().entry_type(), EntryType::Symlink);
                link_target = entry
                    .link_name()
                    .unwrap()
                    .map(|p| p.to_string_lossy().into_owned());
            }
            names.push(path);
        }
    }
    assert!(
        !names
            .iter()
            .any(|name| name.starts_with('/') || name.starts_with(".."))
    );
    assert!(names.iter().any(|name| name == WORKER_RELATIVE));
    assert!(names.iter().any(|name| name == MANIFEST_NAME));
    assert!(!names.iter().any(|name| name.contains("stray.log")));
    for member in BUNDLE_MEMBERS {
        assert!(names.iter().any(|name| name == member));
    }
    #[cfg(unix)]
    assert_eq!(link_target.as_deref(), Some("libggml-cuda.so.0.24.0"));

    let restored = unpack(&archive, &dir.path().join("elsewhere")).unwrap();
    assert!(restored.join(WORKER_RELATIVE).is_file());
    #[cfg(unix)]
    assert!(
        fs::symlink_metadata(restored.join(RUNTIME_RELATIVE).join("libggml-cuda.so"))
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert_eq!(
        fs::read_to_string(restored.join(MANIFEST_NAME)).unwrap(),
        fs::read_to_string(bundle_dir.join(MANIFEST_NAME)).unwrap()
    );
}

#[test]
fn packing_refuses_bad_layout_schema1_existing_archive_and_missing_member() {
    let dir = tempdir().unwrap();

    let bad_exec = dir.path().join("bad-exec");
    fs::create_dir(&bad_exec).unwrap();
    create_bundle(
        &bad_exec,
        WORKER_RELATIVE,
        json!({"executable": "somewhere-else/sidepull-worker"}),
    );
    let err = pack(&bad_exec, &dir.path().join("a.tar.gz")).unwrap_err();
    assert!(err.to_string().contains("executable"), "got {err}");

    let schema1 = dir.path().join("schema1");
    fs::create_dir(&schema1).unwrap();
    let canon = schema1.canonicalize().unwrap();
    create_bundle(
        &schema1,
        WORKER_RELATIVE,
        json!({
            "schema_version": 1,
            "executable": canon.join(WORKER_RELATIVE).display().to_string(),
            "runtime_dir": canon.join(RUNTIME_RELATIVE).display().to_string(),
        }),
    );
    let err = pack(&schema1, &dir.path().join("b.tar.gz")).unwrap_err();
    assert!(err.to_string().contains("relocatable"), "got {err}");

    let valid = dir.path().join("valid");
    fs::create_dir(&valid).unwrap();
    create_bundle(&valid, WORKER_RELATIVE, json!({}));
    let existing = dir.path().join("existing.tar.gz");
    fs::write(&existing, b"keep").unwrap();
    let err = pack(&valid, &existing).unwrap_err();
    assert!(err.to_string().contains("exists"), "got {err}");
    assert_eq!(fs::read(&existing).unwrap(), b"keep");

    fs::remove_dir_all(valid.join(RUNTIME_RELATIVE)).unwrap();
    let err = pack(&valid, &dir.path().join("missing-runtime.tar.gz")).unwrap_err();
    assert!(err.to_string().contains("missing runtime"), "got {err}");
}

#[test]
fn unpacking_refuses_existing_install_and_unsafe_entries() {
    let dir = tempdir().unwrap();
    let bundle_dir = dir.path().join("api-worker");
    fs::create_dir(&bundle_dir).unwrap();
    create_bundle(&bundle_dir, WORKER_RELATIVE, json!({}));
    let archive = pack(&bundle_dir, &dir.path().join("worker.tar.gz")).unwrap();

    // Existing destination untouched.
    let taken = dir.path().join("taken");
    fs::create_dir(&taken).unwrap();
    fs::write(taken.join("keep.txt"), b"mine").unwrap();
    let err = unpack(&archive, &taken).unwrap_err();
    assert!(err.to_string().contains("exists"), "got {err}");
    assert_eq!(fs::read(taken.join("keep.txt")).unwrap(), b"mine");

    // Absolute path entry.
    let abs_tar = dir.path().join("abs.tar.gz");
    write_raw_tar_gz(&abs_tar, "/etc/evil", b'0');
    let abs_out = dir.path().join("out-abs");
    let err = unpack(&abs_tar, &abs_out).unwrap_err();
    assert!(err.to_string().contains("absolute"), "got {err}");
    assert!(!abs_out.exists());

    // Parent traversal entry.
    let dotdot_tar = dir.path().join("dotdot.tar.gz");
    write_raw_tar_gz(&dotdot_tar, "../escape", b'0');
    let dotdot_out = dir.path().join("out-dotdot");
    let err = unpack(&dotdot_tar, &dotdot_out).unwrap_err();
    assert!(err.to_string().contains("escapes"), "got {err}");
    assert!(!dotdot_out.exists());

    // FIFO special entry.
    let fifo_tar = dir.path().join("fifo.tar.gz");
    write_raw_tar_gz(&fifo_tar, "runtime/pipe", b'6');
    let fifo_out = dir.path().join("out-fifo");
    let err = unpack(&fifo_tar, &fifo_out).unwrap_err();
    assert!(err.to_string().contains("unsupported"), "got {err}");
    assert!(!fifo_out.exists());

    // Char device entry.
    let char_tar = dir.path().join("char.tar.gz");
    write_raw_tar_gz(&char_tar, "runtime/null", b'3');
    let char_out = dir.path().join("out-char");
    let err = unpack(&char_tar, &char_out).unwrap_err();
    assert!(err.to_string().contains("unsupported"), "got {err}");
    assert!(!char_out.exists());

    // Escaping relative symlink.
    let sym_tar = dir.path().join("sym.tar.gz");
    {
        let mut builder = Builder::new(GzEncoder::new(
            File::create(&sym_tar).unwrap(),
            Compression::default(),
        ));
        let mut header = Header::new_gnu();
        header.set_entry_type(EntryType::Symlink);
        header.set_size(0);
        header.set_mode(0o777);
        builder
            .append_link(&mut header, "runtime/escape", "../../outside")
            .unwrap();
        builder.into_inner().unwrap().finish().unwrap();
    }
    let sym_out = dir.path().join("out-sym");
    let err = unpack(&sym_tar, &sym_out).unwrap_err();
    assert!(err.to_string().contains("escapes"), "got {err}");
    assert!(!sym_out.exists());

    // Absolute symlink target.
    let abs_sym_tar = dir.path().join("abs-sym.tar.gz");
    {
        let mut builder = Builder::new(GzEncoder::new(
            File::create(&abs_sym_tar).unwrap(),
            Compression::default(),
        ));
        let mut header = Header::new_gnu();
        header.set_entry_type(EntryType::Symlink);
        header.set_size(0);
        header.set_mode(0o777);
        builder
            .append_link(&mut header, "runtime/abs", "/etc/passwd")
            .unwrap();
        builder.into_inner().unwrap().finish().unwrap();
    }
    let abs_sym_out = dir.path().join("out-abs-sym");
    let err = unpack(&abs_sym_tar, &abs_sym_out).unwrap_err();
    assert!(err.to_string().contains("relative"), "got {err}");
    assert!(!abs_sym_out.exists());

    // Escaping hardlink target.
    let hl_tar = dir.path().join("hl.tar.gz");
    {
        let mut builder = Builder::new(GzEncoder::new(
            File::create(&hl_tar).unwrap(),
            Compression::default(),
        ));
        let mut header = Header::new_gnu();
        header.set_entry_type(EntryType::Link);
        header.set_size(0);
        header.set_mode(0o644);
        builder
            .append_link(&mut header, "runtime/hl", "../outside")
            .unwrap();
        builder.into_inner().unwrap().finish().unwrap();
    }
    let hl_out = dir.path().join("out-hl");
    let err = unpack(&hl_tar, &hl_out).unwrap_err();
    assert!(err.to_string().contains("escapes"), "got {err}");
    assert!(!hl_out.exists());

    // Missing build.json.
    let no_manifest_tar = dir.path().join("no-manifest.tar.gz");
    write_raw_tar_gz(&no_manifest_tar, "runtime/lib.so", b'0');
    let no_manifest_out = dir.path().join("out-no-manifest");
    let err = unpack(&no_manifest_tar, &no_manifest_out).unwrap_err();
    assert!(err.to_string().contains(MANIFEST_NAME), "got {err}");
    assert!(!no_manifest_out.exists());
}

#[test]
fn snapshot_bundle_packs_unpacks_and_checks_manifest_executable() {
    let dir = tempdir().unwrap();
    let snap = dir.path().join("api-snapshot-worker");
    fs::create_dir(&snap).unwrap();
    create_bundle(&snap, SNAPSHOT_WORKER_RELATIVE, json!({}));

    let archive = pack(&snap, &dir.path().join("snapshot.tar.gz")).unwrap();
    let restored = unpack(&archive, &dir.path().join("elsewhere")).unwrap();
    assert!(restored.join(SNAPSHOT_WORKER_RELATIVE).is_file());
    assert!(!restored.join(WORKER_RELATIVE).exists());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(restored.join(SNAPSHOT_WORKER_RELATIVE))
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o755);
    }

    // Remove the snapshot executable from the archive and verify unpack refuses it.
    let broken = dir.path().join("broken.tar.gz");
    {
        let mut src = Archive::new(GzDecoder::new(File::open(&archive).unwrap()));
        let mut dst = Builder::new(GzEncoder::new(
            File::create(&broken).unwrap(),
            Compression::default(),
        ));
        for entry in src.entries().unwrap() {
            let mut entry = entry.unwrap();
            let path = entry.path().unwrap().into_owned();
            if path == Path::new(SNAPSHOT_WORKER_RELATIVE) {
                continue;
            }
            let header = entry.header().clone();
            if header.entry_type() == EntryType::Symlink {
                let target = entry.link_name().unwrap().unwrap().into_owned();
                let mut h = header;
                dst.append_link(&mut h, &path, &target).unwrap();
            } else {
                dst.append_data(&mut header.clone(), &path, &mut entry)
                    .unwrap();
            }
        }
        dst.into_inner().unwrap().finish().unwrap();
    }
    let err = unpack(&broken, &dir.path().join("broken-out")).unwrap_err();
    assert!(
        err.to_string().contains("sidepull-snapshot-worker"),
        "got {err}"
    );
}

#[test]
fn asset_names_platform_flavor_and_runtime_environment_helpers() {
    for version in ["", "../x", "1/2", "1 2", "1?other", "1#other"] {
        assert!(asset_name(version, "cpu", "worker").is_err());
        assert!(bundle::legacy_asset_name(version, "cpu", "worker").is_err());
    }
    assert_eq!(
        asset_name("0.2.0", "cuda13", "worker").unwrap(),
        "sidepull-worker-0.2.0-linux-x64-cuda13.tar.gz"
    );
    assert!(asset_name("0.2.0", "cuda11", "worker").is_err());

    assert_eq!(
        asset_name("0.4.0", "cuda13", "snapshot-worker").unwrap(),
        "sidepull-snapshot-worker-0.4.0-linux-x64-cuda13.tar.gz"
    );
    assert!(asset_name("0.4.0", "cuda13", "server").is_err());

    assert_eq!(
        asset_name("0.5.0", "metal", "worker").unwrap(),
        "sidepull-worker-0.5.0-macos-arm64-metal.tar.gz"
    );
    assert_eq!(flavor_platform("metal").unwrap(), "macos-arm64");
    assert_eq!(flavor_platform("cpu").unwrap(), "linux-x64");
    let err = asset_name("0.5.0", "metal", "snapshot-worker").unwrap_err();
    assert!(
        err.to_string().contains("not built for macos-arm64"),
        "got {err}"
    );

    for (system, machine, expected) in [
        ("Darwin", "arm64", "macos-arm64"),
        ("Darwin", "x86_64", "macos-x64"),
        ("Linux", "x86_64", "linux-x64"),
        ("Linux", "aarch64", "linux-arm64"),
        ("Windows", "AMD64", "windows-x64"),
    ] {
        assert_eq!(host_platform(Some(system), Some(machine)), expected);
    }

    let runtime = Path::new("/opt/bundle/runtime");
    for (system, var, other) in [
        ("darwin", "DYLD_LIBRARY_PATH", "LD_LIBRARY_PATH"),
        ("linux", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"),
    ] {
        assert_eq!(library_path_variable(Some(system)), var);
        let base = BTreeMap::from([("HOME".to_owned(), "/h".to_owned())]);
        let fresh = runtime_environment(&base, runtime, Some(system));
        assert_eq!(fresh.get("HOME").map(String::as_str), Some("/h"));
        assert_eq!(
            fresh.get(var).map(String::as_str),
            Some("/opt/bundle/runtime")
        );
        assert!(!fresh.contains_key(other));

        let existing = BTreeMap::from([(var.to_owned(), "/opt/lib".to_owned())]);
        let prepended = runtime_environment(&existing, runtime, Some(system));
        assert_eq!(
            prepended.get(var).map(String::as_str),
            Some("/opt/bundle/runtime:/opt/lib")
        );
        assert!(!prepended.contains_key(other));
    }
}

#[test]
fn bundle_layout_rejects_lookalikes_and_path_redirects() {
    for invalid in [
        "build/other-worker",
        "build/sidepull-so1-probe",
        "build/unridden-so1-probe",
        "build/sidepull-worker.bak",
        "build/./sidepull-worker",
        "build//sidepull-worker",
        "build/../build/unridden-worker",
        "./build/sidepull-snapshot-worker",
        "extra/build/unridden-snapshot-worker",
    ] {
        let dir = tempdir().unwrap();
        let source = dir.path().join("source");
        release_bundle(&source, WORKER_RELATIVE, TESTED_LLAMA_REVISION, "cpu");
        let path = source.join(MANIFEST_NAME);
        let mut manifest = read_manifest(&path).unwrap();
        manifest["executable"] = json!(invalid);
        fs::write(&path, manifest.to_string()).unwrap();
        let archive = dir.path().join("bad.tar.gz");
        assert!(pack(&source, &archive).is_err(), "{invalid}");
        assert!(!archive.exists());
        assert!(verify(&source).is_err(), "{invalid}");
        for kind in ["worker", "snapshot-worker"] {
            assert!(
                fetch::check_bundle(&manifest, "test", kind, "cpu").is_err(),
                "{invalid}"
            );
        }
    }
}

#[test]
fn renamed_executables_must_match_the_worker_metadata() {
    for product in ["sidepull", "unridden"] {
        for (kind, other) in [("worker", "snapshot-worker"), ("snapshot-worker", "worker")] {
            let dir = tempdir().unwrap();
            let source = dir.path().join("source");
            let original = format!("build/{product}-{other}");
            let renamed = format!("build/{product}-{kind}");
            release_bundle(&source, &original, TESTED_LLAMA_REVISION, "cpu");
            fs::rename(source.join(original), source.join(&renamed)).unwrap();
            let path = source.join(MANIFEST_NAME);
            let mut manifest = read_manifest(&path).unwrap();
            manifest["executable"] = json!(renamed);
            fs::write(&path, manifest.to_string()).unwrap();
            assert!(fetch::check_bundle(&manifest, "test", kind, "cpu").is_err());
            assert!(verify(&source).is_err());
            assert!(pack(&source, &dir.path().join("mixed.tar.gz")).is_err());
        }
        let mut full = json!({
            "executable": format!("build/{product}-snapshot-worker"),
            "protocol": "unridden-snapshot-v1",
            "execution_mode": "full",
            "profile": "full-v1",
        });
        fetch::check_bundle(&full, "test", "snapshot-worker", "cpu").unwrap();
        full["platform"] = json!("macos-arm64");
        full["backend"] = json!("metal");
        assert!(fetch::check_bundle(&full, "test", "snapshot-worker", "metal").is_err());
    }
}

#[cfg(unix)]
#[test]
fn a_worker_symlink_cannot_redirect_to_a_different_bundle_executable() {
    let dir = tempdir().unwrap();
    let source = dir.path().join("source");
    release_bundle(
        &source,
        "build/unridden-snapshot-worker",
        TESTED_LLAMA_REVISION,
        "cpu",
    );
    std::os::unix::fs::symlink("unridden-snapshot-worker", source.join(WORKER_RELATIVE)).unwrap();
    let path = source.join(MANIFEST_NAME);
    let mut manifest = read_manifest(&path).unwrap();
    manifest["executable"] = json!(WORKER_RELATIVE);
    fs::write(path, manifest.to_string()).unwrap();
    let archive = dir.path().join("redirect.tar.gz");
    assert!(verify(&source).is_err());
    assert!(pack(&source, &archive).is_err());
    let mut tar = Builder::new(GzEncoder::new(
        File::create(&archive).unwrap(),
        Compression::default(),
    ));
    tar.follow_symlinks(false);
    tar.append_dir_all(".", &source).unwrap();
    tar.into_inner().unwrap().finish().unwrap();
    let output = dir.path().join("installed");
    let error = fetch::install(&archive, &output, "test", "worker", "cpu").unwrap_err();
    assert!(error.to_string().contains("executable"), "{error}");
    assert!(!output.exists());
}

#[test]
fn dylib_bundle_verifies_after_move_and_catches_tampering() {
    let dir = tempdir().unwrap();
    let source = create_verifiable_bundle(&dir.path().join("api-worker"));
    let archive = pack(&source, &dir.path().join("worker.tar.gz")).unwrap();

    let restored = unpack(&archive, &dir.path().join("elsewhere/api-worker")).unwrap();
    let manifest = verify(&restored).unwrap();
    assert_eq!(manifest["backend"], "metal");
    #[cfg(unix)]
    {
        let rt = restored.join(RUNTIME_RELATIVE);
        assert_eq!(
            rt.join("libggml-metal.dylib").canonicalize().unwrap(),
            rt.join("libggml-metal.0.24.0.dylib")
                .canonicalize()
                .unwrap()
        );
    }

    // Tamper runtime library.
    let t1 = create_verifiable_bundle(&dir.path().join("tamper-rt"));
    fs::write(
        t1.join(RUNTIME_RELATIVE).join("libggml-metal.0.24.0.dylib"),
        b"x",
    )
    .unwrap();
    assert!(
        verify(&t1)
            .unwrap_err()
            .to_string()
            .contains("runtime hash differs")
    );

    // Tamper executable.
    let t2 = create_verifiable_bundle(&dir.path().join("tamper-exec"));
    fs::write(t2.join(WORKER_RELATIVE), b"x").unwrap();
    assert!(
        verify(&t2)
            .unwrap_err()
            .to_string()
            .contains("executable hash")
    );

    // Delete runtime library.
    let t3 = create_verifiable_bundle(&dir.path().join("tamper-missing"));
    fs::remove_file(t3.join(RUNTIME_RELATIVE).join("libggml-metal.0.24.0.dylib")).unwrap();
    assert!(
        verify(&t3)
            .unwrap_err()
            .to_string()
            .contains("runtime is missing")
    );

    // Tamper runtime_bundle_sha256.
    let t4 = create_verifiable_bundle(&dir.path().join("tamper-digest"));
    let mut m = read_manifest(&t4.join(MANIFEST_NAME)).unwrap();
    m["runtime_bundle_sha256"] = json!("0".repeat(64));
    fs::write(t4.join(MANIFEST_NAME), m.to_string()).unwrap();
    assert!(
        verify(&t4)
            .unwrap_err()
            .to_string()
            .contains("runtime bundle hash")
    );
}

#[test]
fn bundle_digest_matches_python_sorted_compact_json() {
    let mut map = BTreeMap::new();
    map.insert("z.so".to_owned(), "3".repeat(64));
    map.insert("a.so".to_owned(), "1".repeat(64));
    map.insert("m.so".to_owned(), "2".repeat(64));

    let expected_json = format!(
        r#"{{"a.so":"{}","m.so":"{}","z.so":"{}"}}"#,
        "1".repeat(64),
        "2".repeat(64),
        "3".repeat(64)
    );
    assert_eq!(bundle_digest(&map), sha256_bytes(expected_json.as_bytes()));
}

// =========================================================================
// Fetch tests (100% offline)
// =========================================================================

#[test]
fn supported_platform_checks() {
    assert_eq!(supported_platform("linux-x64", None).unwrap(), "linux-x64");
    assert_eq!(
        supported_platform("macos-arm64", None).unwrap(),
        "macos-arm64"
    );
    assert_eq!(
        supported_platform("macos-arm64", Some(&[14, 0])).unwrap(),
        "macos-arm64"
    );
    assert_eq!(
        supported_platform("macos-arm64", Some(&[26, 1])).unwrap(),
        "macos-arm64"
    );

    let old_mac = supported_platform("macos-arm64", Some(&[13, 6, 1])).unwrap_err();
    assert!(
        old_mac
            .to_string()
            .contains("needs macOS 14.0 or newer; this Mac runs 13.6.1"),
        "got {old_mac}"
    );
    let intel = supported_platform("macos-x64", None).unwrap_err();
    assert!(
        intel.to_string().contains("Intel macOS is not supported"),
        "got {intel}"
    );
    for other in ["linux-arm64", "windows-x64"] {
        let err = supported_platform(other, None).unwrap_err();
        assert!(
            err.to_string()
                .contains(&format!("no worker bundle is published for {other}")),
            "got {err}"
        );
    }
}

#[test]
fn detect_flavor_follows_driver_and_platform() {
    let (metal, reason) = detect_flavor("macos-arm64", None);
    assert_eq!(metal, "metal");
    assert!(!reason.is_empty());

    let cases: [(Option<&[u32]>, &str); 7] = [
        (None, "cpu"),
        (Some(&[581, 15]), "cuda13"),
        (Some(&[580, 65, 6]), "cuda13"),
        (Some(&[580, 64, 99]), "cuda12"),
        (Some(&[550, 144, 3]), "cuda12"),
        (Some(&[525, 60, 13]), "cuda12"),
        (Some(&[470, 256, 2]), "cpu"),
    ];
    for (driver, expected) in cases {
        let (flavor, reason) = detect_flavor("linux-x64", driver);
        assert_eq!(flavor, expected, "driver={driver:?}");
        assert!(!reason.is_empty());
    }
}

#[test]
fn release_tag_and_checksum_parsing_and_attestation_repo() {
    assert_eq!(release_tag(Some("0.2.0")), "v0.2.0");
    assert_eq!(release_tag(Some("v0.2.0")), "v0.2.0");
    assert_eq!(release_tag(None), format!("v{}", env!("CARGO_PKG_VERSION")));
    assert_eq!(
        default_output("worker").unwrap(),
        PathBuf::from("build/api-worker")
    );
    assert_eq!(
        default_output("snapshot-worker").unwrap(),
        PathBuf::from("build/api-snapshot-worker")
    );
    assert_eq!(DEFAULT_OUTPUTS.len(), 2);

    let parsed = parse_checksums(&format!(
        "{}  first.tar.gz\n{} *second.tar.gz\njunk\n",
        "a".repeat(64),
        "B".repeat(64)
    ))
    .unwrap();
    assert_eq!(
        parsed,
        BTreeMap::from([
            ("first.tar.gz".to_owned(), "a".repeat(64)),
            ("second.tar.gz".to_owned(), "b".repeat(64)),
        ])
    );
    assert!(
        parse_checksums("nothing here\n")
            .unwrap_err()
            .to_string()
            .contains("no checksums")
    );

    for tag in ["v0.6.0", "v0.6.1", "v0.7.0"] {
        assert_eq!(
            attestation_repository(RELEASE_REPOSITORY, tag),
            "OttoOps/unridden"
        );
        assert_eq!(
            attestation_repository("ottoops/SIDEPULL", tag),
            "OttoOps/unridden"
        );
        assert_eq!(attestation_repository("other/fork", tag), "other/fork");
    }
    for tag in ["v0.5.0", "v0.7.1", "v0.8.0", "v0.7.0-rc1"] {
        assert_eq!(
            attestation_repository(RELEASE_REPOSITORY, tag),
            RELEASE_REPOSITORY
        );
    }
}

#[test]
fn offline_fetch_happy_paths_and_tested_revision() {
    let dir = tempdir().unwrap();
    let assets = create_release_assets(dir.path(), false, TESTED_LLAMA_REVISION);

    // CUDA 13 with legacy pre-macOS manifest.
    let env = FakeEnv::linux(assets.clone());
    let output = dir.path().join("build/api-worker");
    let result = fetch_with(
        &FetchOptions {
            output: output.clone(),
            kind: "worker".to_owned(),
            flavor: Some("cuda13".to_owned()),
            requested_version: Some(VERSION.to_owned()),
            repository: RELEASE_REPOSITORY.to_owned(),
            require_attestation: false,
        },
        &env,
    )
    .unwrap();
    assert!(output.join(WORKER_RELATIVE).is_file());
    assert!(output.join(MANIFEST_NAME).is_file());
    assert_eq!(result.tag, TAG);
    assert_eq!(
        result.asset,
        asset_name(VERSION, "cuda13", "worker").unwrap()
    );
    assert_eq!(result.llama_revision, TESTED_LLAMA_REVISION);
    assert!(result.tested_revision);
    assert!(!result.attested);

    // Verify exact serialized JSON key set matches Python fetch.py.
    let serialized = serde_json::to_value(&result).unwrap();
    let keys: Vec<&str> = serialized
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(
        keys,
        vec![
            "output",
            "tag",
            "kind",
            "flavor",
            "asset",
            "sha256",
            "attested",
            "llama_revision",
            "tested_revision",
        ]
    );

    // CUDA 12 and CPU.
    for flavor in ["cuda12", "cpu"] {
        let out = dir.path().join(format!("out-{flavor}"));
        let res = fetch_with(
            &FetchOptions {
                output: out.clone(),
                flavor: Some(flavor.to_owned()),
                requested_version: Some(VERSION.to_owned()),
                ..FetchOptions::default()
            },
            &env,
        )
        .unwrap();
        assert_eq!(res.flavor, flavor);
        assert!(out.join(WORKER_RELATIVE).is_file());
    }

    // Apple Silicon auto-detects metal without invoking nvidia-smi.
    let mut mac_env = FakeEnv::linux(assets.clone());
    mac_env.host = "macos-arm64".to_owned();
    mac_env.macos_ver = Some(vec![14, 6]);
    mac_env.fail_if_driver_probed = true;
    let mac_out = dir.path().join("mac/api-worker");
    let mac_res = fetch_with(
        &FetchOptions {
            output: mac_out.clone(),
            flavor: None,
            requested_version: Some(VERSION.to_owned()),
            ..FetchOptions::default()
        },
        &mac_env,
    )
    .unwrap();
    assert_eq!(mac_res.flavor, "metal");
    assert_eq!(
        mac_res.asset,
        format!("sidepull-worker-{VERSION}-macos-arm64-metal.tar.gz")
    );
    assert!(mac_out.join(WORKER_RELATIVE).is_file());
    assert_eq!(mac_env.detected_flavors.lock().unwrap()[0].0, "metal");

    // Snapshot worker.
    let snap_src = dir.path().join("snapshot-built");
    release_bundle(
        &snap_src,
        SNAPSHOT_WORKER_RELATIVE,
        TESTED_LLAMA_REVISION,
        "cuda13",
    );
    let snap_name = asset_name(VERSION, "cuda13", "snapshot-worker").unwrap();
    let snap_archive = assets.join(&snap_name);
    pack(&snap_src, &snap_archive).unwrap();
    let snap_digest = digest(&snap_archive).unwrap();
    let mut sums = fs::read_to_string(assets.join(CHECKSUM_FILE)).unwrap();
    sums.push_str(&format!("{snap_digest}  {snap_name}\n"));
    fs::write(assets.join(CHECKSUM_FILE), sums).unwrap();

    let snap_out = dir.path().join("build/api-snapshot-worker");
    let snap_res = fetch_with(
        &FetchOptions {
            output: snap_out.clone(),
            kind: "snapshot-worker".to_owned(),
            flavor: Some("cuda13".to_owned()),
            requested_version: Some(VERSION.to_owned()),
            ..FetchOptions::default()
        },
        &env,
    )
    .unwrap();
    assert!(snap_out.join(SNAPSHOT_WORKER_RELATIVE).is_file());
    assert_eq!(snap_res.kind, "snapshot-worker");
    assert_eq!(snap_res.asset, snap_name);

    // Untested revision flag.
    let alt_dir = tempdir().unwrap();
    let alt_rev = "7b923e60af99239b876f33c192b736623ab573cf";
    let alt_assets = create_release_assets(alt_dir.path(), false, alt_rev);
    let alt_env = FakeEnv::linux(alt_assets);
    let alt_res = fetch_with(
        &FetchOptions {
            output: alt_dir.path().join("out"),
            flavor: Some("cpu".to_owned()),
            requested_version: Some(VERSION.to_owned()),
            ..FetchOptions::default()
        },
        &alt_env,
    )
    .unwrap();
    assert_eq!(alt_res.llama_revision, alt_rev);
    assert!(!alt_res.tested_revision);
}

#[test]
fn fetch_uses_the_listed_legacy_asset_and_preserves_its_manifest() {
    for (tag, kind, flavor, platform, repository) in [
        ("v0.6.1", "worker", "cpu", "linux-x64", "OttoOps/unridden"),
        (
            "v0.7.0",
            "worker",
            "metal",
            "macos-arm64",
            "OttoOps/unridden",
        ),
        (
            "v0.11.0",
            "snapshot-worker",
            "cuda13",
            "linux-x64",
            RELEASE_REPOSITORY,
        ),
    ] {
        let dir = tempdir().unwrap();
        let source = dir.path().join("source");
        let executable = format!("build/unridden-{kind}");
        release_bundle(&source, &executable, TESTED_LLAMA_REVISION, flavor);
        let manifest_bytes = fs::read(source.join(MANIFEST_NAME)).unwrap();
        let version = tag.strip_prefix('v').unwrap();
        let name = format!("unridden-{kind}-{version}-{platform}-{flavor}.tar.gz");
        let archive = pack(&source, &dir.path().join(&name)).unwrap();
        let checksum = digest(&archive).unwrap();
        fs::write(
            dir.path().join(CHECKSUM_FILE),
            format!("{checksum} *{name}\n"),
        )
        .unwrap();
        let mut env = FakeEnv::linux(dir.path().to_owned());
        env.host = platform.to_owned();
        env.attest = AttestBehavior::Passing;
        let output = dir.path().join("installed");
        let options = FetchOptions {
            output: output.clone(),
            kind: kind.to_owned(),
            flavor: Some(flavor.to_owned()),
            requested_version: Some(tag.to_owned()),
            require_attestation: true,
            ..FetchOptions::default()
        };
        let result = fetch_with(&options, &env).unwrap();
        assert_eq!(result.asset, name);
        assert_eq!(result.sha256, checksum);
        assert_eq!(result.tag, tag);
        assert!(result.attested);
        assert_eq!(*env.recorded_attest_repos.lock().unwrap(), [repository]);
        assert_eq!(verify(&output).unwrap()["executable"], executable);
        assert_eq!(
            fs::read(output.join(MANIFEST_NAME)).unwrap(),
            manifest_bytes
        );
        assert!(!output.join(bundle::kind_executable(kind).unwrap()).exists());
        assert!(
            fetch_with(&options, &env)
                .unwrap_err()
                .message()
                .contains("exists")
        );
        assert_eq!(
            fs::read(output.join(MANIFEST_NAME)).unwrap(),
            manifest_bytes
        );
    }
}

#[test]
fn prefer_sidepull_and_never_retry_a_failed_download_under_the_legacy_name() {
    let dir = tempdir().unwrap();
    let assets = dir.path();
    let env = FakeEnv::linux(assets.to_owned());
    let options = FetchOptions {
        output: assets.join("installed"),
        flavor: Some("cpu".to_owned()),
        requested_version: Some("0.11.0".to_owned()),
        ..FetchOptions::default()
    };
    let publish = |product: &str| {
        let source = assets.join(product);
        release_bundle(
            &source,
            &format!("build/{product}-worker"),
            TESTED_LLAMA_REVISION,
            "cpu",
        );
        let name = format!("{product}-worker-0.11.0-linux-x64-cpu.tar.gz");
        let archive = pack(&source, &assets.join(&name)).unwrap();
        (name, digest(&archive).unwrap())
    };
    let (legacy, old_hash) = publish("unridden");
    let (canonical, new_hash) = publish("sidepull");
    let sums = assets.join(CHECKSUM_FILE);
    for (entry, expected) in [
        (format!("{}  {canonical}", "0".repeat(64)), "hashes to"),
        (format!("invalid  {canonical}"), "invalid SHA256SUMS"),
        (canonical.clone(), "invalid SHA256SUMS"),
        (
            format!("{new_hash}  {canonical}\n{new_hash} *{canonical}"),
            "duplicate SHA256SUMS",
        ),
    ] {
        fs::write(&sums, format!("{old_hash}  {legacy}\n{entry}\n")).unwrap();
        let err = fetch_with(&options, &env).unwrap_err();
        assert!(err.message().contains(expected), "{err}");
        assert!(!options.output.exists());
    }
    fs::write(
        &sums,
        format!("{old_hash}  {legacy}\n{new_hash}  {canonical}\n"),
    )
    .unwrap();
    let result = fetch_with(&options, &env).unwrap();
    assert_eq!(result.asset, canonical);
    assert_eq!(result.sha256, new_hash);
    assert_eq!(
        verify(&options.output).unwrap()["executable"],
        WORKER_RELATIVE
    );
    fs::remove_file(assets.join(&canonical)).unwrap();
    let missing = FetchOptions {
        output: assets.join("missing"),
        ..options
    };
    let err = fetch_with(&missing, &env).unwrap_err();
    assert!(
        err.message().contains("404") && err.message().contains(&canonical),
        "{err}"
    );
    assert!(!missing.output.exists());
}

#[test]
fn neither_spelling_allows_cross_kind_or_tampered_installs() {
    for product in ["sidepull", "unridden"] {
        for (kind, wrong) in [("worker", "snapshot-worker"), ("snapshot-worker", "worker")] {
            let dir = tempdir().unwrap();
            let source = dir.path().join("source");
            let executable = format!("build/{product}-{kind}");
            release_bundle(&source, &executable, TESTED_LLAMA_REVISION, "cpu");
            let archive = pack(&source, &dir.path().join("worker.tar.gz")).unwrap();
            let output = dir.path().join("installed");
            let err = fetch::install(&archive, &output, "test", wrong, "cpu").unwrap_err();
            assert!(err.message().contains("executable"), "{err}");
            assert!(!output.exists());
            fs::write(source.join(&executable), b"changed").unwrap();
            let altered = pack(&source, &dir.path().join("altered.tar.gz")).unwrap();
            let err = fetch::install(&altered, &output, "test", kind, "cpu").unwrap_err();
            assert!(err.message().contains("executable hash"), "{err}");
            assert!(!output.exists());
        }
    }
}

#[test]
fn offline_fetch_checksum_attestation_and_platform_errors() {
    // Corrupt checksum leaves nothing behind.
    let corrupt_dir = tempdir().unwrap();
    let corrupt_assets = create_release_assets(corrupt_dir.path(), true, TESTED_LLAMA_REVISION);
    let corrupt_env = FakeEnv::linux(corrupt_assets);
    let corrupt_out = corrupt_dir.path().join("api-worker");
    let err = fetch_with(
        &FetchOptions {
            output: corrupt_out.clone(),
            flavor: Some("cuda13".to_owned()),
            requested_version: Some(VERSION.to_owned()),
            ..FetchOptions::default()
        },
        &corrupt_env,
    )
    .unwrap_err();
    assert!(err.to_string().contains("hashes to"), "got {err}");
    assert!(!corrupt_out.exists());

    // Missing asset in SHA256SUMS.
    let dir = tempdir().unwrap();
    let assets = create_release_assets(dir.path(), false, TESTED_LLAMA_REVISION);
    fs::write(
        assets.join(CHECKSUM_FILE),
        format!(
            "{}  {}\n",
            "1".repeat(64),
            asset_name(VERSION, "cpu", "worker").unwrap()
        ),
    )
    .unwrap();
    let env = FakeEnv::linux(assets);
    let err = fetch_with(
        &FetchOptions {
            output: dir.path().join("missing"),
            flavor: Some("cuda13".to_owned()),
            requested_version: Some(VERSION.to_owned()),
            ..FetchOptions::default()
        },
        &env,
    )
    .unwrap_err();
    assert!(err.to_string().contains("does not list"), "got {err}");

    // Attestation: missing gh, failing gh, passing gh, and historical repo routing.
    let dir2 = tempdir().unwrap();
    let assets2 = create_release_assets(dir2.path(), false, TESTED_LLAMA_REVISION);
    let mut env2 = FakeEnv::linux(assets2.clone());
    env2.attest = AttestBehavior::MissingGh;
    let strict_out = dir2.path().join("strict-missing-gh");
    let err = fetch_with(
        &FetchOptions {
            output: strict_out.clone(),
            flavor: Some("cpu".to_owned()),
            requested_version: Some(VERSION.to_owned()),
            require_attestation: true,
            ..FetchOptions::default()
        },
        &env2,
    )
    .unwrap_err();
    assert!(err.to_string().contains("gh is not installed"), "got {err}");
    assert!(!strict_out.exists());

    env2.attest = AttestBehavior::Failing("no attestation");
    let err = fetch_with(
        &FetchOptions {
            output: dir2.path().join("strict-fail"),
            flavor: Some("cpu".to_owned()),
            requested_version: Some(VERSION.to_owned()),
            require_attestation: true,
            ..FetchOptions::default()
        },
        &env2,
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("attestation verify failed"),
        "got {err}"
    );
    let lenient = fetch_with(
        &FetchOptions {
            output: dir2.path().join("lenient-fail"),
            flavor: Some("cpu".to_owned()),
            requested_version: Some(VERSION.to_owned()),
            require_attestation: false,
            ..FetchOptions::default()
        },
        &env2,
    )
    .unwrap();
    assert!(!lenient.attested);

    env2.attest = AttestBehavior::Passing;
    let attested = fetch_with(
        &FetchOptions {
            output: dir2.path().join("attested"),
            flavor: Some("cpu".to_owned()),
            requested_version: Some(VERSION.to_owned()),
            require_attestation: true,
            ..FetchOptions::default()
        },
        &env2,
    )
    .unwrap();
    assert!(attested.attested);
    assert_eq!(
        env2.recorded_attest_repos.lock().unwrap().last().unwrap(),
        RELEASE_REPOSITORY
    );

    // Existing output untouched.
    let taken = dir2.path().join("taken");
    fs::create_dir(&taken).unwrap();
    let err = fetch_with(
        &FetchOptions {
            output: taken,
            flavor: Some("cpu".to_owned()),
            requested_version: Some(VERSION.to_owned()),
            ..FetchOptions::default()
        },
        &env2,
    )
    .unwrap_err();
    assert!(err.to_string().contains("exists"), "got {err}");

    // Unsupported host refused before download.
    for (host, expected) in [
        ("macos-x64", "Intel macOS is not supported"),
        (
            "linux-arm64",
            "no worker bundle is published for linux-arm64",
        ),
        (
            "windows-x64",
            "no worker bundle is published for windows-x64",
        ),
    ] {
        let mut bad_env = FakeEnv::linux(assets2.clone());
        bad_env.host = host.to_owned();
        bad_env.fail_if_downloaded = true;
        let out = dir2.path().join(format!("unsupported-{host}"));
        let err = fetch_with(
            &FetchOptions {
                output: out.clone(),
                flavor: None,
                requested_version: Some(VERSION.to_owned()),
                ..FetchOptions::default()
            },
            &bad_env,
        )
        .unwrap_err();
        assert!(err.to_string().contains(expected), "host={host}: got {err}");
        assert!(!out.exists());
    }

    // Snapshot worker refused on macOS.
    let mut mac_env = FakeEnv::linux(assets2.clone());
    mac_env.host = "macos-arm64".to_owned();
    let err = fetch_with(
        &FetchOptions {
            output: dir2.path().join("mac-snap"),
            kind: "snapshot-worker".to_owned(),
            flavor: None,
            requested_version: Some(VERSION.to_owned()),
            ..FetchOptions::default()
        },
        &mac_env,
    )
    .unwrap_err();
    assert!(
        err.to_string()
            .contains("linux-x64 only; this machine is macos-arm64"),
        "got {err}"
    );

    // Cross-platform flavor refused.
    for (host, flavor) in [
        ("linux-x64", "metal"),
        ("macos-arm64", "cuda13"),
        ("macos-arm64", "cpu"),
    ] {
        let mut cross_env = FakeEnv::linux(assets2.clone());
        cross_env.host = host.to_owned();
        let err = fetch_with(
            &FetchOptions {
                output: dir2.path().join(format!("cross-{host}-{flavor}")),
                flavor: Some(flavor.to_owned()),
                requested_version: Some(VERSION.to_owned()),
                ..FetchOptions::default()
            },
            &cross_env,
        )
        .unwrap_err();
        assert!(
            err.to_string()
                .contains(&format!("flavor {flavor} is built for")),
            "got {err}"
        );
    }

    // Non-HTTPS URL refused by real download function.
    let err = fetch::download("http://example.com/SHA256SUMS", &dir2.path().join("x")).unwrap_err();
    assert!(err.to_string().contains("non-HTTPS"), "got {err}");
}

#[test]
fn mislabelled_bundles_are_rejected_and_leave_nothing_behind() {
    let cases: [(&str, Value, &str); 6] = [
        (
            "metal",
            json!({}),
            "platform 'linux-x64', not 'macos-arm64'",
        ),
        (
            "metal",
            json!({"platform": "macos-arm64"}),
            "backend 'cpu', not 'metal'",
        ),
        ("cuda13", json!({}), "backend 'cpu', not 'cuda'"),
        (
            "cuda12",
            json!({"cuda": true, "runtime_sha256": {"libcudart.so.13": "0".repeat(64)}}),
            "carries major 13",
        ),
        (
            "cuda12",
            json!({
                "cuda": true,
                "runtime_sha256": {
                    "libcudart.so.12": "0".repeat(64),
                    "libcudart.so.13": "1".repeat(64),
                }
            }),
            "carries major 12, 13",
        ),
        (
            "cpu",
            json!({"executable": SNAPSHOT_WORKER_RELATIVE}),
            "executable",
        ),
    ];

    for (flavor, fields, expected) in cases {
        let dir = tempdir().unwrap();
        let source = dir.path().join("mislabelled");
        let exec_rel = fields
            .get("executable")
            .and_then(Value::as_str)
            .unwrap_or(WORKER_RELATIVE);
        fs::create_dir_all(source.join(exec_rel).parent().unwrap()).unwrap();
        fs::write(source.join(exec_rel), b"#!/bin/false\n").unwrap();
        fs::create_dir_all(source.join(RUNTIME_RELATIVE)).unwrap();

        let mut manifest = json!({
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "llama_revision": TESTED_LLAMA_REVISION,
            "executable": WORKER_RELATIVE,
            "runtime_dir": RUNTIME_RELATIVE,
        });
        for (k, v) in fields.as_object().unwrap() {
            manifest[k] = v.clone();
        }
        fs::write(source.join(MANIFEST_NAME), manifest.to_string()).unwrap();

        let assets = dir.path().join("assets");
        fs::create_dir(&assets).unwrap();
        let name = asset_name(VERSION, flavor, "worker").unwrap();
        pack(&source, &assets.join(&name)).unwrap();
        let sum = digest(&assets.join(&name)).unwrap();
        fs::write(assets.join(CHECKSUM_FILE), format!("{sum}  {name}\n")).unwrap();

        let mut env = FakeEnv::linux(assets);
        env.host = if flavor == "metal" {
            "macos-arm64".to_owned()
        } else {
            "linux-x64".to_owned()
        };
        let output = dir.path().join("build/api-worker");
        let err = fetch_with(
            &FetchOptions {
                output: output.clone(),
                flavor: Some(flavor.to_owned()),
                requested_version: Some(VERSION.to_owned()),
                ..FetchOptions::default()
            },
            &env,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains(expected),
            "flavor={flavor}, fields={fields}: got {err}"
        );
        assert!(!output.exists());
        assert_eq!(fs::read_dir(output.parent().unwrap()).unwrap().count(), 0);
    }
}

#[test]
fn atomic_noreplace_race_symlink_long_name_nul_and_unsupported() {
    // Directory appearing mid-fetch (empty and non-empty) is left untouched.
    for with_contents in [false, true] {
        let dir = tempdir().unwrap();
        let assets = create_release_assets(dir.path(), false, TESTED_LLAMA_REVISION);
        let output = dir.path().join("build/api-worker");
        let race_output = output.clone();
        let mut env = FakeEnv::linux(assets);
        env.rename_hook = Some(Box::new(move |source, target| {
            fs::create_dir(&race_output).unwrap();
            if with_contents {
                fs::write(race_output.join("theirs.txt"), b"keep me").unwrap();
            }
            rename_noreplace(source, target)
        }));
        let err = fetch_with(
            &FetchOptions {
                output: output.clone(),
                flavor: Some("cpu".to_owned()),
                requested_version: Some(VERSION.to_owned()),
                ..FetchOptions::default()
            },
            &env,
        )
        .unwrap_err();
        assert!(err.to_string().contains("output exists"), "got {err}");
        let entries: Vec<String> = fs::read_dir(&output)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        if with_contents {
            assert_eq!(entries, vec!["theirs.txt"]);
        } else {
            assert!(entries.is_empty());
        }
        let siblings: Vec<String> = fs::read_dir(output.parent().unwrap())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(siblings, vec!["api-worker"]);
    }

    // Dangling symlink at output is refused without replacing.
    #[cfg(unix)]
    {
        let dir = tempdir().unwrap();
        let assets = create_release_assets(dir.path(), false, TESTED_LLAMA_REVISION);
        let output = dir.path().join("build/api-worker");
        fs::create_dir_all(output.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(dir.path().join("nowhere"), &output).unwrap();
        let env = FakeEnv::linux(assets);
        let err = fetch_with(
            &FetchOptions {
                output: output.clone(),
                flavor: Some("cpu".to_owned()),
                requested_version: Some(VERSION.to_owned()),
                ..FetchOptions::default()
            },
            &env,
        )
        .unwrap_err();
        assert!(err.to_string().contains("output exists"), "got {err}");
        assert!(
            fs::symlink_metadata(&output)
                .unwrap()
                .file_type()
                .is_symlink()
        );
    }

    // Filename at 255-byte limit installs cleanly.
    let long_dir = tempdir().unwrap();
    let long_assets = create_release_assets(long_dir.path(), false, TESTED_LLAMA_REVISION);
    let long_env = FakeEnv::linux(long_assets);
    let long_out = long_dir.path().join("w".repeat(255));
    fetch_with(
        &FetchOptions {
            output: long_out.clone(),
            flavor: Some("cpu".to_owned()),
            requested_version: Some(VERSION.to_owned()),
            ..FetchOptions::default()
        },
        &long_env,
    )
    .unwrap();
    assert!(long_out.join(WORKER_RELATIVE).is_file());

    // Direct rename_noreplace never replaces existing empty dir (inode preserved), moves to fresh.
    let rdir = tempdir().unwrap();
    let staged = rdir.path().join("staged");
    fs::create_dir(&staged).unwrap();
    fs::write(staged.join(MANIFEST_NAME), b"ours").unwrap();
    let empty = rdir.path().join("empty");
    fs::create_dir(&empty).unwrap();
    #[cfg(unix)]
    let marker_ino = {
        use std::os::unix::fs::MetadataExt;
        fs::metadata(&empty).unwrap().ino()
    };
    assert!(matches!(
        rename_noreplace(&staged, &empty),
        Err(RenameError::AlreadyExists)
    ));
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        assert_eq!(fs::metadata(&empty).unwrap().ino(), marker_ino);
    }
    assert_eq!(fs::read_dir(&empty).unwrap().count(), 0);
    assert_eq!(fs::read(staged.join(MANIFEST_NAME)).unwrap(), b"ours");

    let fresh = rdir.path().join("fresh");
    rename_noreplace(&staged, &fresh).unwrap();
    assert_eq!(fs::read(fresh.join(MANIFEST_NAME)).unwrap(), b"ours");
    assert!(!staged.exists());

    // Embedded NUL byte refused before syscall.
    let nul_staged = rdir.path().join("nul-staged");
    fs::create_dir(&nul_staged).unwrap();
    let nul_target = rdir.path().join("api\0worker");
    let err = rename_noreplace(&nul_staged, &nul_target).unwrap_err();
    assert!(matches!(err, RenameError::InvalidPath(_)));
    assert!(err.to_string().contains("null byte"), "got {err}");
    assert!(nul_staged.is_dir());

    // Unsupported filesystem/platform rename publishes nothing.
    let udir = tempdir().unwrap();
    let uassets = create_release_assets(udir.path(), false, TESTED_LLAMA_REVISION);
    let mut uenv = FakeEnv::linux(uassets);
    uenv.rename_hook = Some(Box::new(|_src, target| {
        Err(unsupported_rename_error(target))
    }));
    let uout = udir.path().join("build/api-worker");
    let err = fetch_with(
        &FetchOptions {
            output: uout.clone(),
            flavor: Some("cpu".to_owned()),
            requested_version: Some(VERSION.to_owned()),
            ..FetchOptions::default()
        },
        &uenv,
    )
    .unwrap_err();
    assert!(err.to_string().contains("local disk"), "got {err}");
    assert!(!uout.exists());
    assert_eq!(fs::read_dir(uout.parent().unwrap()).unwrap().count(), 0);
}

// =========================================================================
// CLI smoke tests (`sidepull` binary)
// =========================================================================

#[test]
fn cli_help_bundle_roundtrip_and_exit_codes() {
    let bin = env!("CARGO_BIN_EXE_sidepull");

    for args in [
        &["--help"][..],
        &["worker", "fetch", "--help"][..],
        &["bundle", "--help"][..],
        &["bundle", "pack", "--help"][..],
        &["bundle", "unpack", "--help"][..],
        &["bundle", "verify", "--help"][..],
        &["bundle", "info", "--help"][..],
    ] {
        let out = Command::new(bin).args(args).output().unwrap();
        assert!(
            out.status.success(),
            "args={args:?} stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let dir = tempdir().unwrap();
    let source = create_verifiable_bundle(&dir.path().join("api-worker"));
    let archive = dir.path().join("bundle.tar.gz");
    let unpacked = dir.path().join("restored");

    let pack_out = Command::new(bin)
        .args(["bundle", "pack", "--directory"])
        .arg(&source)
        .arg("--output")
        .arg(&archive)
        .output()
        .unwrap();
    assert!(pack_out.status.success());
    assert_eq!(
        String::from_utf8_lossy(&pack_out.stdout).trim(),
        archive.display().to_string()
    );

    let unpack_out = Command::new(bin)
        .args(["bundle", "unpack", "--archive"])
        .arg(&archive)
        .arg("--output")
        .arg(&unpacked)
        .output()
        .unwrap();
    assert!(unpack_out.status.success());
    assert_eq!(
        String::from_utf8_lossy(&unpack_out.stdout).trim(),
        unpacked.display().to_string()
    );

    let verify_out = Command::new(bin)
        .args(["bundle", "verify", "--directory"])
        .arg(&unpacked)
        .output()
        .unwrap();
    assert!(verify_out.status.success());
    let summary: Value = serde_json::from_slice(&verify_out.stdout).unwrap();
    assert_eq!(summary["directory"], unpacked.display().to_string());
    assert_eq!(summary["executable"], WORKER_RELATIVE);
    assert_eq!(summary["backend"], "metal");
    assert_eq!(summary["platform"], "macos-arm64");
    assert_eq!(summary["llama_revision"], "0".repeat(40));
    assert!(summary["runtime_bundle_sha256"].is_string());

    // Tamper and check exit code 2 + stderr `error: ...`.
    fs::write(unpacked.join(WORKER_RELATIVE), b"tampered").unwrap();
    let bad_verify = Command::new(bin)
        .args(["bundle", "verify", "--directory"])
        .arg(&unpacked)
        .output()
        .unwrap();
    assert_eq!(bad_verify.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&bad_verify.stderr).starts_with("error:"),
        "stderr={}",
        String::from_utf8_lossy(&bad_verify.stderr)
    );

    // `sidepull worker fetch` on an existing output directory fails offline with exit code 2.
    let bad_fetch = Command::new(bin)
        .args(["worker", "fetch", "--output"])
        .arg(&unpacked)
        .args(["--flavor", "cpu", "--version", "0.7.0"])
        .output()
        .unwrap();
    assert_eq!(bad_fetch.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&bad_fetch.stderr);
    assert!(stderr.contains("error: output exists"), "stderr={stderr}");

    // Ensure `bundle::bundle_executable` and `verify` agree on standard layout.
    assert!(bundle::verify(&source).is_ok());

    // `sidepull bundle info` exposes compiled constants and optional release asset names.
    let info_out = Command::new(bin).args(["bundle", "info"]).output().unwrap();
    assert!(
        info_out.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&info_out.stderr)
    );
    let info: Value = serde_json::from_slice(&info_out.stdout).unwrap();
    assert_eq!(info["crate_version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(info["macos_minimum"], bundle::MACOS_MINIMUM);
    assert_eq!(
        info["upstream_llama_revision"],
        sidepull::build_worker::UPSTREAM_LLAMA_REVISION
    );
    assert_eq!(
        info["upstream_llama_tag"],
        sidepull::build_worker::UPSTREAM_LLAMA_TAG
    );
    assert_eq!(info["tested_llama_revision"], fetch::TESTED_LLAMA_REVISION);
    assert_eq!(info["tested_llama_tag"], fetch::TESTED_LLAMA_TAG);
    assert!(info.get("asset_name").is_none());

    let metal_out = Command::new(bin)
        .args([
            "bundle",
            "info",
            "--version",
            "0.0.0-ci",
            "--flavor",
            "metal",
        ])
        .output()
        .unwrap();
    assert!(metal_out.status.success());
    let metal: Value = serde_json::from_slice(&metal_out.stdout).unwrap();
    assert_eq!(metal["platform"], "macos-arm64");
    assert_eq!(metal["backend"], "metal");
    assert_eq!(metal["kind"], "worker");
    assert_eq!(metal["executable"], WORKER_RELATIVE);
    assert_eq!(
        metal["asset_name"],
        "sidepull-worker-0.0.0-ci-macos-arm64-metal.tar.gz"
    );

    let snap_out = Command::new(bin)
        .args([
            "bundle",
            "info",
            "--version",
            "0.8.0",
            "--flavor",
            "cuda13",
            "--kind",
            "snapshot-worker",
        ])
        .output()
        .unwrap();
    assert!(snap_out.status.success());
    let snap: Value = serde_json::from_slice(&snap_out.stdout).unwrap();
    assert_eq!(snap["platform"], "linux-x64");
    assert_eq!(snap["backend"], "cuda");
    assert_eq!(snap["kind"], "snapshot-worker");
    assert_eq!(snap["executable"], SNAPSHOT_WORKER_RELATIVE);
    assert_eq!(
        snap["asset_name"],
        "sidepull-snapshot-worker-0.8.0-linux-x64-cuda13.tar.gz"
    );

    // Invalid flavor/kind combination and empty version fail with exit code 2.
    let bad_combo = Command::new(bin)
        .args([
            "bundle",
            "info",
            "--flavor",
            "metal",
            "--kind",
            "snapshot-worker",
        ])
        .output()
        .unwrap();
    assert_eq!(bad_combo.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&bad_combo.stderr)
            .contains("snapshot-worker bundles are not built")
    );

    let empty_ver = Command::new(bin)
        .args(["bundle", "info", "--version", "   ", "--flavor", "cpu"])
        .output()
        .unwrap();
    assert_eq!(empty_ver.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&empty_ver.stderr).contains("--version must not be empty"));
}

#[test]
fn packed_multi_chunk_bundle_roundtrips_as_single_member_gzip() {
    let tmp = tempdir().unwrap();
    let src = tmp.path().join("src-bundle");
    let worker = src.join(WORKER_RELATIVE);
    fs::create_dir_all(worker.parent().unwrap()).unwrap();
    fs::write(&worker, b"#!/bin/false\n").unwrap();
    let runtime = src.join(RUNTIME_RELATIVE);
    fs::create_dir_all(&runtime).unwrap();

    // > 5 MiB spanning multiple 1 MiB parallel chunks and batches, with mixed
    // compressible and pseudo-random bytes so CRC combining and sync flushes
    // are exercised end-to-end.
    let mut payload = vec![0u8; 5 * 1024 * 1024 + 137_911];
    let mut state = 0x1234_5678_9abc_def0u64;
    for (idx, chunk) in payload.chunks_mut(4096).enumerate() {
        if idx % 3 == 0 {
            chunk.fill((idx & 0xff) as u8);
        } else {
            for b in chunk.iter_mut() {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                *b = (state >> 56) as u8;
            }
        }
    }
    let lib = runtime.join("libggml-cuda.so.0.24.0");
    fs::write(&lib, &payload).unwrap();
    let mut checksums = BTreeMap::new();
    checksums.insert("libggml-cuda.so.0.24.0".to_owned(), digest(&lib).unwrap());
    let manifest = json!({
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "llama_revision": "0".repeat(40),
        "executable": WORKER_RELATIVE,
        "executable_sha256": digest(&worker).unwrap(),
        "runtime_dir": RUNTIME_RELATIVE,
        "runtime_sha256": checksums,
        "runtime_bundle_sha256": bundle_digest(&checksums),
    });
    fs::write(
        src.join(MANIFEST_NAME),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let archive = tmp.path().join("multi-chunk.tar.gz");
    pack(&src, &archive).unwrap();

    // Unpack via `bundle::unpack` (which uses `flate2::read::GzDecoder`, requiring
    // a single valid RFC 1952 gzip member and verified CRC32/ISIZE trailer).
    let unpacked = tmp.path().join("unpacked");
    unpack(&archive, &unpacked).unwrap();
    verify(&unpacked).unwrap();
    assert_eq!(
        fs::read(
            unpacked
                .join(RUNTIME_RELATIVE)
                .join("libggml-cuda.so.0.24.0")
        )
        .unwrap(),
        payload
    );

    // Also verify external gzip tooling accepts the stream if installed.
    if let Ok(output) = Command::new("gzip").args(["-t"]).arg(&archive).output() {
        assert!(
            output.status.success(),
            "gzip -t failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
