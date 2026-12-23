//! `sidepull validate upgrade` against fixture workers, and the rules in
//! `sidepull compare upgrade`. CPU only, no model weights.

#![forbid(unsafe_code)]
#![cfg(unix)]

mod support;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use sidepull::{
    CAPABILITY, Engine, GLIMMER, GLIMMER_PROMPT_VERSION, NativeConfig, Options, PREPARED_VERSION,
    PROMPT_VERSION,
    compare::CompareError,
    upgrade::{
        DEFAULT_MAX_LOGIT_CHANGE, Host, Model, Prepared, PreparedStatus, RECORD_SCHEMA, Record,
        Row, Sample, Settings, Worker, cases, compare_records,
        run::{UpgradeArgs, record, run_upgrade},
    },
    validate::ValidateError,
};
use std::{
    fs,
    path::{Path, PathBuf},
};
use tempfile::{TempDir, tempdir};

const LEGACY_HOST: &str = env!("CARGO_BIN_EXE_unridden-server");
const CURRENT_HOST: &str = env!("CARGO_BIN_EXE_sidepull-server");

fn sha256(data: impl AsRef<[u8]>) -> String {
    format!("{:x}", Sha256::digest(data))
}

/// Two fixture releases share the model file and differ in their runtime.
struct Releases {
    root: TempDir,
}

impl Releases {
    fn new() -> Self {
        let root = tempdir().unwrap();
        fs::write(root.path().join("model.gguf"), GLIMMER).unwrap();
        Self { root }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.root.path().join(name)
    }

    fn bundle(&self, name: &str, settings: Value) -> PathBuf {
        let dir = self.path(name);
        fs::create_dir_all(dir.join("runtime")).unwrap();
        support::install_fixture_worker(&dir.join("worker"));
        let settings = settings.to_string();
        fs::write(dir.join("runtime/fixture.json"), &settings).unwrap();
        let inventory = json!({"fixture.json": sha256(settings)});
        let manifest = json!({
            "schema_version": 2,
            "executable": "worker",
            "executable_sha256": support::fixture_worker_sha256(),
            "runtime_dir": "runtime",
            "runtime_sha256": inventory,
            "runtime_bundle_sha256": sha256(inventory.to_string()),
            "llama_revision": "fixture",
            "execution_mode": "full",
            "generated_tokens": 0,
            "callbacks_enabled": false,
            "prepared_capability": CAPABILITY,
        });
        let path = dir.join("build.json");
        fs::write(&path, manifest.to_string()).unwrap();
        path
    }

    fn legacy(&self) -> PathBuf {
        self.bundle("legacy", json!({"force_fallback": true}))
    }

    fn current(&self, logit_shift: f64) -> PathBuf {
        self.bundle(
            "current",
            json!({
                "force_fallback": true,
                "prompt_version": GLIMMER_PROMPT_VERSION,
                "prompt_salt": "2026-12-21",
                "logit_shift": logit_shift,
            }),
        )
    }

    fn args(&self, host: &str, manifest: PathBuf, out: &str) -> UpgradeArgs {
        UpgradeArgs {
            host_binary: host.into(),
            manifest,
            model: self.path("model.gguf"),
            model_sha256: Some(sha256(GLIMMER)),
            out: self.path(out),
            repeats: 2,
            threads: NativeConfig::DEFAULT_THREADS,
            context: 2048,
            batch: 256,
            ubatch: 256,
            prepared_binary: None,
            hardware: None,
            allow_cpu: true,
            allow_gpu: false,
            startup_timeout: 60,
            request_timeout: 60,
        }
    }

    fn script(&self, name: &str, body: &str) -> PathBuf {
        let (path, text) = (self.path(name), self.path(&format!("{name}.sh")));
        fs::write(&text, format!("#!/bin/sh\n{body}\n")).unwrap();
        // Another test's fork can hold a file this process wrote open, and then
        // running it fails with ETXTBSY. A child writes the executable instead.
        let copied = std::process::Command::new("install")
            .args(["-m", "700"])
            .args([&text, &path])
            .status()
            .unwrap();
        assert!(copied.success());
        path
    }
}

fn unexpected_fields(report: &Value, phase: &str) -> Vec<String> {
    let mut fields: Vec<String> = report["phases"][phase]["rows"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|row| row["deltas"].as_array().unwrap())
        .filter(|d| d["expected"] == false)
        .map(|d| d["field"].as_str().unwrap().to_owned())
        .collect();
    fields.sort();
    fields.dedup();
    fields
}

#[tokio::test]
async fn upgrade_records_each_phase_and_explains_adr_0025() {
    let releases = Releases::new();
    let args = releases.args(LEGACY_HOST, releases.legacy(), "legacy.json");
    let legacy = run_upgrade(&args).await.unwrap();
    let args = releases.args(CURRENT_HOST, releases.current(0.2), "current.json");
    let current = run_upgrade(&args).await.unwrap();

    assert_eq!(legacy.host.name.as_deref(), Some("unridden-server"));
    assert_eq!(
        legacy.host.version.as_deref(),
        Some(env!("CARGO_PKG_VERSION"))
    );
    assert_eq!(legacy.worker.llama_revision.as_deref(), Some("fixture"));
    assert_eq!(legacy.worker.backend, None);
    assert_eq!(legacy.prompt_version.as_deref(), Some(PROMPT_VERSION));
    assert_eq!(
        current.prompt_version.as_deref(),
        Some(GLIMMER_PROMPT_VERSION)
    );
    assert_eq!(legacy.settings.device, "cpu");
    assert_eq!(legacy.settings.threads, NativeConfig::DEFAULT_THREADS);

    let set = cases();
    let asked: usize = set.cases.iter().map(|c| c.questions.len()).sum();
    let shared: usize = set
        .cases
        .iter()
        .filter(|c| c.reuse)
        .map(|c| c.questions.len())
        .sum();
    for record in [&legacy, &current] {
        assert_eq!(record.cold.len(), asked + set.prepared.states.len());
        assert_eq!(record.warm.len(), shared);
        assert_eq!(record.fallback.len(), shared);
        assert_eq!(record.prepared.status, PreparedStatus::NotMeasured);
        assert!(record.cold.iter().all(|r| r.samples.len() == 2
            && r.repeat_noise == 0.
            && r.samples.iter().all(|s| s.reused_tokens == 0)));
        assert!(
            record
                .warm
                .iter()
                .all(|r| r.samples.len() == 2 && r.samples.iter().all(|s| s.reused_tokens > 0))
        );
        let copies: usize = record.fallback.iter().map(|r| r.samples.len()).sum();
        assert_eq!(copies, 2 * 31, "the first copy reuses nothing");
        assert!(
            record
                .fallback
                .iter()
                .flat_map(|r| &r.samples)
                .all(|s| s.reused_tokens > 0)
        );
    }
    assert!(current.warm[0].samples[0].reused_tokens % 256 == 0);
    assert!(legacy.warm[0].samples[0].reused_tokens % 256 != 0);

    for name in ["legacy.json", "current.json"] {
        let text = fs::read_to_string(releases.path(name)).unwrap();
        let root = releases.root.path().to_str().unwrap();
        for private in [root, env!("CARGO_MANIFEST_DIR"), "model.gguf", ".log"] {
            assert!(!text.contains(private), "{name} contains {private}");
        }
    }

    let report = compare_records(&legacy, &current, DEFAULT_MAX_LOGIT_CHANGE).unwrap();
    assert_eq!(report["transition"], "adr_0025");
    assert_eq!(report["passed"], true, "{report:#}");
    for phase in ["cold", "warm", "fallback"] {
        let result = &report["phases"][phase];
        assert!(result["expected_deltas"].as_u64().unwrap() > 0, "{phase}");
        assert!((result["largest_logit_change"].as_f64().unwrap() - 0.2).abs() < 1e-9);
    }
    assert_eq!(report["not_compared"].as_array().unwrap().len(), 2);

    let report = compare_records(&legacy, &current, 0.1).unwrap();
    assert_eq!(report["passed"], false);
    for phase in ["cold", "warm", "fallback"] {
        assert!(unexpected_fields(&report, phase).contains(&"raw_label_logits".to_owned()));
    }
}

#[cfg(feature = "cli")]
#[test]
fn upgrade_requires_consent_before_reading_files_or_running_a_host() {
    let releases = Releases::new();
    let started = releases.path("started");
    let host = releases.script("host", &format!("touch '{}'", started.display()));
    let run = |extra: &[&str]| {
        std::process::Command::new(env!("CARGO_BIN_EXE_sidepull"))
            .current_dir(releases.root.path())
            .args(["validate", "upgrade", "--host-binary"])
            .arg(&host)
            .args([
                "--manifest",
                "missing",
                "--model",
                "absent.gguf",
                "--out",
                "record",
            ])
            .args(extra)
            .output()
            .unwrap()
    };
    for flags in [
        &[][..],
        &["--threads", "8"],
        &["--allow-cpu", "--allow-gpu"],
    ] {
        let out = run(flags);
        assert_eq!(out.status.code(), Some(2));
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(
            err.contains("--allow-cpu") && err.contains("--allow-gpu"),
            "{err}"
        );
        assert!(!err.contains("cannot read"), "{err}");
        assert!(out.stdout.is_empty());
    }
    let zero = run(&["--allow-cpu", "--threads", "0"]);
    assert_eq!(zero.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&zero.stderr).contains("--threads"));
    let accepted = run(&["--allow-cpu", "--threads", "5", "--repeats", "7"]);
    let err = String::from_utf8_lossy(&accepted.stderr);
    for detail in [
        "validate upgrade",
        "benchmark",
        "CPU",
        "5 CPU inference threads",
        "7 repeats",
        "cold",
        "warm",
        "fallback",
        "absent.gguf",
        "Ctrl+C",
    ] {
        assert!(
            err.find(detail).unwrap() < err.find("cannot read the manifest").unwrap(),
            "{err}"
        );
    }
    assert!(accepted.stdout.is_empty());
    assert!(!started.exists());
    assert!(!releases.path("record").exists());
}

#[cfg(feature = "cli")]
#[test]
fn upgrade_names_historical_processes_before_loading_weights() {
    let releases = Releases::new();
    let host = releases.script(
        "unridden-server",
        r#"test "${CUDA_VISIBLE_DEVICES-unset}" = "" || exit 1
echo 'unridden-server 0.6.1' > host-called
cat host-called"#,
    );
    let manifest = releases.legacy();
    let mut build: Value = serde_json::from_slice(&fs::read(&manifest).unwrap()).unwrap();
    build["executable"] = json!("build/unridden-worker");
    fs::write(&manifest, build.to_string()).unwrap();
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_sidepull"))
        .current_dir(releases.root.path())
        .env("CUDA_VISIBLE_DEVICES", "test-sentinel")
        .args(["validate", "upgrade", "--allow-cpu", "--host-binary"])
        .arg(&host)
        .arg("--manifest")
        .arg(manifest)
        .args(["--model", "absent.gguf", "--out", "record"])
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success());
    assert!(
        err.contains("unridden-server") && err.contains("build/unridden-worker"),
        "{err}"
    );
    assert!(releases.path("host-called").exists(), "{err}");
    assert!(!releases.path("record").exists());
}

#[cfg(feature = "cli")]
#[test]
fn upgrade_cli_exits_one_only_for_an_unexpected_change() {
    use std::process::{Command, Output};

    fn sidepull(dir: &Path, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_sidepull"))
            .current_dir(dir)
            .args(args)
            .output()
            .unwrap()
    }

    let releases = Releases::new();
    let model = releases.path("model.gguf");
    let mut records = vec![];
    for (name, host, manifest) in [
        ("legacy", LEGACY_HOST, releases.legacy()),
        ("current", CURRENT_HOST, releases.current(0.2)),
        (
            "broken",
            LEGACY_HOST,
            releases.bundle(
                "broken",
                json!({"force_fallback": true, "logit_shift": 0.2}),
            ),
        ),
    ] {
        let out = format!("{name}.json");
        let run = [
            "validate",
            "upgrade",
            "--allow-cpu",
            "--repeats",
            "2",
            "--host-binary",
            host,
            "--manifest",
            manifest.to_str().unwrap(),
            "--model",
            model.to_str().unwrap(),
            "--out",
            &out,
        ];
        let done = sidepull(releases.root.path(), &run);
        assert!(done.status.success(), "{done:?}");
        let err = String::from_utf8_lossy(&done.stderr);
        assert!(err.contains("2 CPU inference threads"), "{err}");
        assert!(!String::from_utf8_lossy(&done.stdout).contains("benchmark"));
        let saved: Record =
            serde_json::from_slice(&fs::read(releases.path(&out)).unwrap()).unwrap();
        assert_eq!(saved.settings.threads, 2);
        records.push(out);
    }
    let compare = |candidate: &str, extra: &[&str]| {
        let mut args = vec!["compare", "upgrade", "--baseline", &records[0]];
        args.extend(["--candidate", candidate]);
        args.extend(extra);
        let out = sidepull(releases.root.path(), &args);
        let summary: Value = serde_json::from_slice(&out.stdout).unwrap_or_default();
        (out.status.code(), summary)
    };

    let report = releases.path("reports/report.json");
    let (code, summary) = compare(&records[1], &["--out", report.to_str().unwrap()]);
    assert_eq!(code, Some(0), "{summary:#}");
    assert_eq!(summary["transition"], "adr_0025");
    assert_eq!(summary["phases"]["cold"]["unexpected_rows"], json!([]));
    let full: Value = serde_json::from_slice(&fs::read(report).unwrap()).unwrap();
    assert!(
        !full["phases"]["warm"]["rows"]
            .as_array()
            .unwrap()
            .is_empty()
    );

    let (code, summary) = compare(&records[2], &[]);
    assert_eq!(code, Some(1), "{summary:#}");
    assert_eq!(summary["transition"], "unchanged");
    for phase in ["cold", "warm", "fallback"] {
        let rows = &summary["phases"][phase]["unexpected_rows"];
        assert!(!rows.as_array().unwrap().is_empty(), "{phase}");
    }

    let (code, _) = compare(model.to_str().unwrap(), &[]);
    assert_eq!(code, Some(2));
}

#[tokio::test]
async fn upgrade_leaves_values_an_old_host_does_not_report_missing() {
    let releases = Releases::new();
    let seen = releases.path("env");
    let host = releases.script(
        "host",
        &format!(
            "[ \"$1\" = --version ] && exit 2\nenv > '{}'\nexec '{LEGACY_HOST}' \"$@\"",
            seen.display()
        ),
    );
    let args = releases.args(host.to_str().unwrap(), releases.legacy(), "old.json");
    let old = record(&args).await.unwrap();
    assert_eq!((old.host.name, old.host.version), (None, None));
    assert_eq!(old.worker.platform, None);

    let env = fs::read_to_string(seen).unwrap();
    assert!(env.lines().any(|line| line == "TZ=UTC"));
    assert!(!env.contains("SIDEPULL_WORKER_EXTENSIONS"));
}

#[tokio::test]
async fn upgrade_refuses_a_run_that_cannot_give_a_sound_record() {
    let releases = Releases::new();

    let manifest = releases.bundle("fits", json!({}));
    let stops = releases.path("stops");
    let host = releases.script(
        "host",
        &format!(
            "[ \"$1\" = --version ] && exit 2\n'{LEGACY_HOST}' \"$@\" &\npid=$!\n\
             trap 'echo stop >> \"{}\"; kill -TERM $pid' TERM\nwait $pid\nwait $pid",
            stops.display()
        ),
    );
    let err = record(&releases.args(host.to_str().unwrap(), manifest, "a.json"))
        .await
        .unwrap_err();
    assert!(
        err.message().contains("fit in the batched context"),
        "{err:?}"
    );
    assert_eq!(err.exit_code(), 2);
    let stops = fs::read_to_string(stops).unwrap();
    assert_eq!(stops.lines().count(), 2, "a failed run also stops its host");

    let mut args = releases.args(LEGACY_HOST, releases.legacy(), "short.json");
    args.batch = 2048;
    args.ubatch = 2048;
    args.manifest = releases.current(0.);
    let err = record(&args).await.unwrap_err();
    assert!(err.message().contains("reused no prefix"), "{err:?}");

    let mut args = releases.args(LEGACY_HOST, releases.legacy(), "b.json");
    args.model_sha256 = Some("0".repeat(64));
    let err = record(&args).await.unwrap_err();
    assert!(err.message().contains("stopped before it was ready"));

    let mut args = releases.args(LEGACY_HOST, releases.legacy(), "c.json");
    args.prepared_binary = Some("parity".into());
    args.context = 4096;
    let err = record(&args).await.unwrap_err();
    assert!(err.message().contains("--prepared-binary needs"));

    fs::write(releases.path("d.json"), "kept").unwrap();
    let args = releases.args(LEGACY_HOST, releases.legacy(), "d.json");
    let err = run_upgrade(&args).await.unwrap_err();
    assert!(matches!(err, ValidateError::Config(_)));
    assert_eq!(fs::read(releases.path("d.json")).unwrap(), b"kept");
}

/// Stands in for the `parity` example, which Cargo doesn't expose to tests.
async fn prepared_output(manifest: &Path, model: &Path, repeats: usize) -> Value {
    let set = cases().prepared;
    let engine = Engine::start(NativeConfig {
        manifest: manifest.into(),
        model: model.into(),
        log: manifest.with_file_name("worker.log"),
        ..NativeConfig::default()
    })
    .await
    .unwrap();
    let options = Options {
        diagnostics: true,
        probe: false,
    };
    let states: Vec<Value> = (0..repeats)
        .flat_map(|_| set.states.iter().map(|s| json!(s)))
        .collect();
    let (mut cold, mut warm) = (vec![], vec![]);
    for state in &states {
        let handle = engine.prepare("test", set.question.clone()).unwrap();
        let answer = engine.decide_prepared(&handle, "topic", state.clone(), options);
        cold.push(answer.await.unwrap());
        engine.invalidate(&handle).await.unwrap();
    }
    let handle = engine.prepare("test", set.question).unwrap();
    for state in states.iter().chain(states.iter().rev()) {
        let answer = engine.decide_prepared(&handle, "topic", state.clone(), options);
        warm.push(answer.await.unwrap());
    }
    engine.close().await;
    json!({"ordinary": [], "cold": cold, "warm": warm})
}

#[tokio::test]
async fn upgrade_covers_prepared_questions_through_the_release_example() {
    let releases = Releases::new();
    let mut records = vec![];
    for (name, host, manifest) in [
        ("legacy", LEGACY_HOST, releases.legacy()),
        ("current", CURRENT_HOST, releases.current(0.2)),
    ] {
        let output = prepared_output(&manifest, &releases.path("model.gguf"), 2).await;
        let (stdin, stdout) = (releases.path("stdin"), releases.path("stdout"));
        fs::write(&stdout, output.to_string()).unwrap();
        let script = format!(
            "[ \"$1\" = --supports-threads ] && {{ echo --threads; exit 0; }}\n[ \"$*\" = '--allow-cpu --threads 3' ] || exit 3\ncat > '{}'\ncat '{}'",
            stdin.display(),
            stdout.display()
        );
        let mut args = releases.args(host, manifest, &format!("{name}.json"));
        args.threads = 3;
        args.prepared_binary = Some(releases.script(&format!("{name}-parity"), &script));
        let record = record(&args).await.unwrap();
        assert_eq!(record.settings.threads, 3);

        let sent: Value = serde_json::from_slice(&fs::read(stdin).unwrap()).unwrap();
        assert_eq!(sent["requests"], json!([]));
        assert_eq!(sent["states"].as_array().unwrap().len(), 6);
        assert_eq!(sent["model_sha256"], record.model.sha256);

        let prepared = &record.prepared;
        assert_eq!(prepared.status, PreparedStatus::Measured);
        assert_eq!((prepared.cold.len(), prepared.warm.len()), (3, 3));
        let samples: usize = prepared.warm.iter().map(|r| r.samples.len()).sum();
        assert_eq!(samples, 11, "the first warm call is cold");
        assert!(prepared.cold.iter().chain(&prepared.warm).all(|r| {
            r.prompt_version.as_deref() == Some(PREPARED_VERSION)
                && record.cold.iter().any(|c| c.case == r.case)
        }));
        records.push(record);
    }
    let report = compare_records(&records[0], &records[1], DEFAULT_MAX_LOGIT_CHANGE).unwrap();
    assert_eq!(report["passed"], true, "{report:#}");
    assert_eq!(report["not_compared"], json!([]));
    assert_eq!(report["phases"]["prepared_warm"]["questions"], 3);

    records[1].prepared = Prepared {
        status: PreparedStatus::Unsupported,
        binary_sha256: None,
        cold: vec![],
        warm: vec![],
    };
    let report = compare_records(&records[0], &records[1], DEFAULT_MAX_LOGIT_CHANGE).unwrap();
    assert_eq!(unexpected_fields(&report, "prepared_cold"), ["result"]);
}

#[tokio::test]
async fn fixed_thread_parity_requires_explicit_eight_before_host_start() {
    let releases = Releases::new();
    let manifest = releases.legacy();
    let output = prepared_output(&manifest, &releases.path("model.gguf"), 2).await;
    let data = releases.path("answers");
    fs::write(&data, output.to_string()).unwrap();
    let binary = releases.script(
        "old-parity",
        &format!(
            "read -r payload || [ -n \"$payload\" ] || exit 1\n[ \"$1\" = --allow-cpu ] || exit 2\ncat '{}'",
            data.display()
        ),
    );
    let mut args = releases.args("missing-host", manifest, "old.json");
    args.prepared_binary = Some(binary);
    for threads in [NativeConfig::DEFAULT_THREADS, 4] {
        args.threads = threads;
        let err = run_upgrade(&args).await.unwrap_err();
        assert_eq!(err.exit_code(), 2);
        assert!(err.message().contains("--threads 8"), "{err}");
        assert!(!args.out.exists());
    }

    args.host_binary = LEGACY_HOST.into();
    args.threads = 8;
    let old = run_upgrade(&args).await.unwrap();
    assert_eq!(old.settings.threads, 8);
    assert_eq!(old.prepared.status, PreparedStatus::Measured);
}

fn row(case: &str, hash: &str, tokens: u64, reused: u64, logits: [f64; 2]) -> Row {
    let sample = Sample {
        raw_label_logits: logits.into(),
        selected: if logits[1] > logits[0] { "no" } else { "yes" }.into(),
        reused_tokens: reused,
    };
    Row {
        case: case.into(),
        group: "issue".into(),
        question: "q".into(),
        options: vec!["yes".into(), "no".into()],
        prompt_version: Some(PROMPT_VERSION.into()),
        prompt_sha256: hash.into(),
        prompt_tokens: tokens,
        repeat_noise: 0.,
        samples: vec![sample.clone(), sample],
    }
}

fn legacy_record() -> Record {
    Record {
        schema: RECORD_SCHEMA.into(),
        utc_date: "2026-12-22".into(),
        host: Host {
            name: Some("unridden-server".into()),
            version: Some("0.6.1".into()),
            sha256: "host".into(),
        },
        worker: Worker {
            sha256: "worker".into(),
            runtime_sha256: "runtime".into(),
            llama_revision: None,
            platform: None,
            backend: None,
        },
        model: Model {
            id: GLIMMER.into(),
            sha256: "model".into(),
        },
        prompt_version: Some(PROMPT_VERSION.into()),
        settings: Settings {
            device: "cpu".into(),
            hardware: None,
            threads: 8,
            context: 2048,
            batch: 256,
            ubatch: 256,
            fallback_batched_context: 2048,
            repeats: 2,
        },
        cases_sha256: "cases".into(),
        cold: vec![
            row("short", "s1", 90, 0, [14.4, 14.2]),
            row("long", "l1", 480, 0, [3.0, 1.0]),
        ],
        warm: vec![row("long", "l1", 480, 400, [3.0, 1.0])],
        fallback: vec![row("long", "l1", 480, 400, [3.0, 1.0])],
        prepared: Prepared {
            status: PreparedStatus::NotMeasured,
            binary_sha256: None,
            cold: vec![],
            warm: vec![],
        },
    }
}

fn rows(record: &mut Record) -> impl Iterator<Item = &mut Row> {
    record
        .cold
        .iter_mut()
        .chain(&mut record.warm)
        .chain(&mut record.fallback)
}

fn upgraded_record() -> Record {
    let mut record = legacy_record();
    record.prompt_version = Some(GLIMMER_PROMPT_VERSION.into());
    for row in rows(&mut record) {
        row.prompt_version = Some(GLIMMER_PROMPT_VERSION.into());
        row.prompt_sha256.push_str("-pinned");
        for sample in &mut row.samples {
            sample.raw_label_logits[0] -= 0.1;
            sample.reused_tokens -= sample.reused_tokens % 256;
        }
    }
    record
}

fn set_logits(row: &mut Row, logits: [f64; 2]) {
    for sample in &mut row.samples {
        sample.raw_label_logits = logits.into();
        sample.selected = if logits[1] > logits[0] { "no" } else { "yes" }.into();
    }
}

fn check(baseline: &Record, candidate: &Record) -> Value {
    compare_records(baseline, candidate, DEFAULT_MAX_LOGIT_CHANGE).unwrap()
}

#[test]
fn unchanged_identity_and_date_explain_nothing() {
    let before = legacy_record();
    assert_eq!(check(&before, &before)["passed"], true);

    let mut after = legacy_record();
    after.cold[0].prompt_sha256 = "other".into();
    set_logits(&mut after.warm[0], [3.0, 1.001]);
    let report = check(&before, &after);
    assert_eq!(report["passed"], false);
    assert_eq!(unexpected_fields(&report, "cold"), ["prompt_sha256"]);
    assert_eq!(
        unexpected_fields(&report, "warm"),
        ["raw_label_logits", "warm_against_cold"]
    );
    assert!(unexpected_fields(&report, "fallback").is_empty());

    let mut later = upgraded_record();
    later.utc_date = "2027-01-05".into();
    assert_eq!(check(&upgraded_record(), &later)["transition"], "unchanged");
    later.cold[0].prompt_sha256 = "other".into();
    assert_eq!(check(&upgraded_record(), &later)["passed"], false);
}

#[test]
fn only_a_legacy_identity_may_change_with_the_date() {
    let before = legacy_record();
    let mut after = legacy_record();
    after.utc_date = "2026-12-23".into();
    for row in rows(&mut after) {
        row.prompt_sha256.push_str("-next-day");
        row.samples
            .iter_mut()
            .for_each(|s| s.raw_label_logits[1] += 0.05);
    }
    let report = check(&before, &after);
    assert_eq!(report["transition"], "legacy_date");
    assert_eq!(report["passed"], true, "{report:#}");

    after.cold[0].prompt_sha256 = before.cold[0].prompt_sha256.clone();
    let report = check(&before, &after);
    assert_eq!(unexpected_fields(&report, "cold"), ["raw_label_logits"]);
}

#[test]
fn adr_0025_explains_only_what_it_describes() {
    let before = legacy_record();
    assert_eq!(check(&before, &upgraded_record())["passed"], true);

    let mut flipped = upgraded_record();
    set_logits(&mut flipped.cold[0], [14.1, 14.2]);
    let report = check(&before, &flipped);
    assert_eq!(report["passed"], true);
    let change = &report["label_changes"][0];
    assert_eq!(
        (&change["phase"], &change["case"]),
        (&json!("cold"), &json!("short"))
    );
    assert_eq!(
        (&change["baseline"], &change["candidate"]),
        (&json!(["yes"]), &json!(["no"]))
    );

    let mut large = upgraded_record();
    set_logits(&mut large.cold[1], [1.0, 2.0]);
    let fields = unexpected_fields(&check(&before, &large), "cold");
    assert_eq!(fields, ["raw_label_logits", "selected"]);

    let mut unaligned = upgraded_record();
    unaligned.warm[0].samples[1].reused_tokens = 300;
    let fields = unexpected_fields(&check(&before, &unaligned), "warm");
    assert_eq!(fields, ["reused_tokens"]);

    let mut lost = upgraded_record();
    lost.fallback[0]
        .samples
        .iter_mut()
        .for_each(|s| s.reused_tokens = 0);
    let fields = unexpected_fields(&check(&before, &lost), "fallback");
    assert_eq!(fields, ["reused_tokens"]);

    let mut noisy = upgraded_record();
    noisy.cold[0].samples[1].raw_label_logits[0] += 0.01;
    let fields = unexpected_fields(&check(&before, &noisy), "cold");
    assert_eq!(fields, ["repeat_noise"]);

    let mut before_noisy = legacy_record();
    before_noisy.cold[0].samples[1].raw_label_logits[0] += 0.001;
    let mut hidden = upgraded_record();
    set_logits(&mut hidden.cold[0], [14.1, 14.2]);
    hidden.cold[0].samples[1].raw_label_logits[0] = 11.0;
    let report = check(&before_noisy, &hidden);
    assert_eq!(
        unexpected_fields(&report, "cold"),
        ["raw_label_logits", "repeat_noise", "selected"]
    );
    assert_eq!(report["label_changes"][0]["case"], "short");

    let (mut steady, mut drifted) = (legacy_record(), legacy_record());
    set_logits(&mut steady.cold[0], [1.01, 1.0]);
    set_logits(&mut drifted.cold[0], [1.01, 1.0]);
    steady.cold[0].samples[1].raw_label_logits[0] = 1.03;
    drifted.cold[0].samples[1].raw_label_logits[0] = 0.99;
    drifted.cold[0].samples[1].selected = "no".into();
    let report = check(&steady, &drifted);
    assert_eq!(
        unexpected_fields(&report, "cold"),
        ["raw_label_logits", "selected"]
    );
    assert_eq!(
        report["label_changes"][0]["candidate"],
        json!(["no", "yes"])
    );
    steady.cold[0].samples.reverse();
    let reordered = steady.clone();
    steady.cold[0].samples.reverse();
    assert_eq!(check(&steady, &reordered)["passed"], true);

    let mut never_equal = legacy_record();
    set_logits(&mut never_equal.warm[0], [3.0, 1.2]);
    let mut still_unequal = upgraded_record();
    set_logits(&mut still_unequal.warm[0], [2.9, 1.1]);
    let fields = unexpected_fields(&check(&never_equal, &still_unequal), "warm");
    assert_eq!(fields, ["warm_against_cold"]);

    let mut unrounded = upgraded_record();
    unrounded.warm[0]
        .samples
        .iter_mut()
        .for_each(|s| s.reused_tokens = 400);
    let fields = unexpected_fields(&check(&before, &unrounded), "warm");
    assert_eq!(fields, ["reused_tokens"]);

    let mut incomplete = upgraded_record();
    incomplete.cold.pop();
    let fields = unexpected_fields(&check(&before, &incomplete), "cold");
    assert_eq!(fields, ["result"]);

    let report = check(&upgraded_record(), &before);
    assert_eq!(report["transition"], "unexplained");
    assert_eq!(report["passed"], false);
}

#[test]
fn records_with_other_inputs_are_not_comparable() {
    let before = legacy_record();
    type Change = (&'static str, fn(&mut Record));
    let changes: [Change; 8] = [
        ("cases", |r| r.cases_sha256 = "x".into()),
        ("model", |r| r.model.sha256 = "x".into()),
        ("device", |r| r.settings.device = "gpu".into()),
        ("threads", |r| r.settings.threads = 4),
        ("context", |r| r.settings.context = 4096),
        ("batch", |r| r.settings.batch = 512),
        ("ubatch", |r| r.settings.ubatch = 64),
        ("repeats", |r| r.settings.repeats = 20),
    ];
    for (name, change) in changes {
        let mut after = upgraded_record();
        change(&mut after);
        let err = compare_records(&before, &after, 0.5).unwrap_err();
        assert!(matches!(err, CompareError::Invalid(_)));
        assert!(
            err.to_string().ends_with(&format!("{name} differs")),
            "{err}"
        );
    }

    let mut after = upgraded_record();
    after.warm.clear();
    assert!(compare_records(&before, &after, 0.5).is_err());
    let mut after = upgraded_record();
    after.cold[0].samples[0].selected = "no".into();
    assert!(compare_records(&before, &after, 0.5).is_err());
    let mut after = upgraded_record();
    after.cold[0].samples[0].raw_label_logits[1] = f64::NAN;
    assert!(compare_records(&before, &after, 0.5).is_err());
    let mut after = upgraded_record();
    after.cold[0].prompt_version = Some(PROMPT_VERSION.into());
    assert!(compare_records(&before, &after, 0.5).is_err());
}
