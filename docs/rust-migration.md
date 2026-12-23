# Sidepull Python-to-Rust Migration and Inspan Transition

Epic [OttoOps/sidepull#79](https://github.com/OttoOps/sidepull/issues/79)
migrated Sidepull's first-party Python code to Rust and retired the application
Python package and scripts in Phase 7c ([ADR 0021](adr/0021-retire-application-python.md)),
while keeping the `llama.cpp` C++ native worker boundary
(`native/*.cpp`, `*.h`, `CMakeLists.txt`, and patches) and the
isolated [ADR 0020](adr/0020-ai-review-status.md) AI-review gate unchanged.

The final release carrying the legacy Python implementation (`sidepull/`,
`unridden/`, `scripts/unridden/`, `pyproject.toml`, `uv.lock`) is archived at
tag `v0.9.0`.

## Current Rust vs. Python inventory

All Rust code enforces `#![forbid(unsafe_code)]`, Rust edition `2024`, and MSRV
`1.95`.

| Area | Status | Location | Tracking issue |
| --- | --- | --- | --- |
| Core v1 engine (validation, compilers, mapping, served calibration, worker supervision) | Rust (default crate) | `rust/src/lib.rs`, `compiler.rs`, `mapping.rs`, `calibration.rs`, `native.rs`, `error.rs` | Baseline (ADR 0014) |
| v2 snapshot engine (`split18-30-v1`, `full-v1`, durable schema 2 store, steering, rider) | Rust (default crate) | `rust/src/snapshots/` | Baseline |
| Standalone HTTP/UDS server (`sidepull-server`, `unridden-server`) & embedded gateway | Rust (`--features server`) | `rust/src/http.rs`, `gateway.rs`, `server.rs`, `main.rs`, `legacy.rs` | Baseline |
| Native bundle tools (`pack`, `unpack`, `verify`) & worker fetch installer | Rust (merged via PR #88; `--features fetch`, `--features cli` -> `sidepull`) | `rust/src/bundle.rs`, `rust/src/fetch.rs`, `rust/src/cli.rs`, `rust/tests/bundle_fetch.rs` | [#80](https://github.com/OttoOps/sidepull/issues/80) (Phase 1) |
| Operational CLI (`run`, `serve`), SemIf interchange, native v1/snapshot worker & base builders, page-cache eviction | Rust (merged via PR #89; `semif` in default crate, builders/cache behind `fetch`, `serve` behind `server,cli`) | `rust/src/semif.rs`, `build_worker.rs`, `build_base.rs`, `cache.rs`, `server.rs`, `cli.rs`, `rust/tests/cli_builder.rs` | [#81](https://github.com/OttoOps/sidepull/issues/81) (Phase 2) |
| Standalone HTTP/UDS upstream gateway, sample systemd units & Inspan transition checks | Rust (merged via PR #90; behind `server`, `sidepull gateway` behind `server,cli`) | `rust/src/harness.rs`, `rust/src/cli.rs`, `rust/tests/harness.rs`, `scripts/sidepull/systemd/` | [#82](https://github.com/OttoOps/sidepull/issues/82) (Phase 3) |
| Offline calibration fitting, escalation gate & metrics (`fit-calibration`, `evaluate-gate`, `sidepull::gate`) | Rust (merged via PR #91; `gate` in default crate, CLI subcommands behind `cli`) | `rust/src/gate.rs`, `rust/src/calibration.rs`, `rust/src/cli.rs`, `rust/tests/gate.rs` | [#83](https://github.com/OttoOps/sidepull/issues/83) (Phase 4a) |
| Validation suites & parity runner (`validate_*`, `rust_parity`) | Rust (merged via PR #93; `#83` **closed** after independent verification on `0eb01ee`: 50/50 controls + 5,144/5,144 historical parity; `validate` behind `server`, `sidepull validate` behind `server,cli`) | `rust/src/validate.rs`, `rust/src/cli.rs`, `rust/tests/validate.rs` | [#83](https://github.com/OttoOps/sidepull/issues/83) (Phase 4b+4c, closed) |
| Snapshot research library (Tuned Lens `tuned-lens-v1` & two-stage micro-deliberation) | Rust (merged via PR #94 (`500f8ae`) in default crate; served API keeps refusing unvalidated early readout / tuned-lens workers) | `rust/src/snapshots/lens.rs`, `rust/src/snapshots/deliberation.rs`, `rust/tests/snapshots_research.rs` | [#84](https://github.com/OttoOps/sidepull/issues/84) (Phase 5a) |
| Snapshot steering, offline comparators, qualification & research CLIs (`snapshots::steering`, `compare_*`, `train_tuned_lens`, `steer_guardrail`, `qualify_snapshots`, `run_usecase_suites`) | Rust (merged via PR #98 (`8dfbb70`); `steering`, `compare`, and offline `research` in default crate, HTTP `steer-guardrail` behind `server`, CLIs behind `cli`/`server,cli`) | `rust/src/snapshots/steering.rs`, `rust/src/compare.rs`, `rust/src/research.rs`, `rust/src/cli.rs`, `rust/tests/research_tools.rs` | [#84](https://github.com/OttoOps/sidepull/issues/84) (Phase 5b) |
| Benchmark drivers, Tetris simulator & competitor adapters (`bench_snapshots`, `bench_harness`, `benchmark_micro_deliberation`, `play_tetris`, `competitor-kev`, `competitor-laya-import`, `competitor-so1-import`) | Rust (merged via PR #101 (`ec201e5`) + SO1 follow-up PR #103 (`fec9cb8`); offline `bench`, `competitors`, & `tetris` in default crate, HTTP `bench harness`, `bench competitor-kev` live HTTP, & `play-tetris` behind `server`, CLIs behind `cli`/`server,cli`; only external third-party Python inference runtimes remain outside Rust) | `rust/src/bench.rs`, `rust/src/competitors.rs`, `rust/src/tetris.rs`, `rust/src/cli.rs`, `rust/tests/benchmarks.rs`, `rust/tests/competitors.rs` | [#84](https://github.com/OttoOps/sidepull/issues/84) (Phase 5c+5d, closed) |
| Contract and regression test suites (Python-free Rust suite + full Python coverage audit) | Rust (Phase 6a merged via PR #105 (`536e9a2`); Phase 6b merged via PR #107 (`bffb942`); Phase 6c merged via PR #108 (`2b486a6`), closing `#85` with `/v2` snapshots suite, 422 field-precision fixes, store/serde guards, and full 509-case coverage map; 22 ADR 0020 `test_ai_review.py` tests stay in Python) | `rust/src/fake_worker.rs`, `rust/src/fixture_worker.rs`, `rust/tests/support/`, `rust/tests/fixtures/compare/`, `rust/tests/parity_server.rs`, `rust/tests/api_contracts.rs`, `rust/tests/snapshots_contracts.rs`, `rust/tests/*.rs`, `unridden/tests/` | [#85](https://github.com/OttoOps/sidepull/issues/85) (Phase 6a+6b+6c, closed) |
| Phase 7a prerequisites (Rust builder provenance off `build.py`, `sidepull changelog-notes`, zero-`.py` Rust suite) | Rust (`build_worker.rs` compile-time provenance, `changelog` in default crate, `sidepull changelog-notes` behind `cli`; all 283+ Rust tests require zero `.py` files on disk) | `rust/src/build_worker.rs`, `rust/src/changelog.rs`, `rust/src/cli.rs`, `rust/tests/cli_builder.rs`, `rust/tests/changelog.rs` | [#86](https://github.com/OttoOps/sidepull/issues/86) (Phase 7a) |
| Reversible Docker, CI & release cutover | Rust (Phase 7b complete: `docker/Dockerfile`, `.dockerignore`, `.github/actions/metal-bundle`, `.github/workflows/release.yml`, and non-Python jobs in `.github/workflows/ci.yml` switched to Rust; Python package, Python CI matrix, and Python parity step preserved until Phase 7c) | `docker/Dockerfile`, `.dockerignore`, `.github/workflows/`, `.github/actions/`, `rust/src/cli.rs`, `rust/src/server.rs` | [#86](https://github.com/OttoOps/sidepull/issues/86) (Phase 7b) |
| Final Python package & script retirement | Complete (Phase 7c: retired the 95 application Python paths including `pyproject.toml`, `uv.lock`, and both `py.typed` markers; archived at tag `v0.9.0`; ADR 0020 AI-review gate and its 22 `unittest` tests stay in Python) | `.github/workflows/ci.yml`, `docs/`, `scripts/sidepull/systemd/`, `docs/adr/0021-retire-application-python.md` | [#86](https://github.com/OttoOps/sidepull/issues/86) (Phase 7c) |

### Cargo feature gating

Embedded library consumers using `sidepull` with default features do not pull
`clap`, `ureq`, `rustls`, `tar`, `flate2`, `rustix`, or `axum`:

- default: core `Engine`, `Snapshots` (including research submodules `snapshots::lens`, `snapshots::deliberation`, and `snapshots::steering`), `semif` interchange, `gate` calibration/escalation library, `changelog` release-notes extractor, offline `compare` comparators, offline `research` drivers (`train_tuned_lens`, `qualify_snapshots`, `run_usecase_suites`), offline `bench` stats/snapshot/micro-deliberation drivers, offline `competitors` adapters (Kev mapping/replay, Laya import/scoring/calibration, SO1 separate+packed import/scoring/calibration), and the deterministic `tetris` game engine and ADR 0010 boundary only.
- `server`: Axum 0.8 routers, shared `sidepull::server` bootstrap (`ServerArgs`, `run_server`), standalone HTTP/UDS upstream gateway (`sidepull::harness`, `harness_router`, `run_gateway`), validation and parity drivers (`sidepull::validate`), HTTP-backed `research::run_steer_guardrail` / `run_steer_guardrail_client`, HTTP/UDS `bench::run_bench_harness` / `measure_harness_case`, HTTP `competitors::run_competitor_kev_http` / `run_competitor_kev_client`, HTTP `tetris::SidepullTetrisClient` / `play_tetris`, and standalone `sidepull-server` / `unridden-server` binaries (direct flags unchanged).
- `fetch`: `sidepull::bundle`, `sidepull::fetch`, `sidepull::build_worker`, `sidepull::build_base`, and `sidepull::cache` library modules (pure-Rust `flate2`/`tar`/`ureq`+`rustls` and safe `rustix` atomic no-replace rename and `posix_fadvise`).
- `cli`: enables `fetch` + `clap` and builds the lean `sidepull` CLI binary (`run`, `semif`, `fit-calibration`, `evaluate-gate`, `compare fallback|observations|competitor-outcomes`, `research train-tuned-lens|qualify-snapshots|run-usecase-suites`, `bench snapshots|micro-deliberation|competitor-kev|competitor-laya-import|competitor-so1-import`, `worker fetch|build|build-snapshot|build-base`, `bundle pack|unpack|verify|info`, `evict-cache`, `changelog-notes`) without pulling `axum`, `hyper`, or `tokio/rt-multi-thread`.
- `server,cli`: builds the full `sidepull` binary including `sidepull serve`, `sidepull gateway`, `sidepull validate`, `sidepull research steer-guardrail`, `sidepull bench harness`, live HTTP `sidepull bench competitor-kev`, and `sidepull play-tetris` alongside `sidepull-server` and `unridden-server`.

## Phase 1 CLI: `sidepull worker fetch` and `sidepull bundle`

Build the CLI with `--features cli` (or `--features server,cli` to build all
binaries together):

```sh
cargo build --locked --release --features cli --bin sidepull
```

### `sidepull worker fetch`

Downloads a published worker bundle from GitHub Releases, verifies its SHA-256
against `SHA256SUMS`, checks GitHub build provenance via `gh attestation verify`
(warning when `gh` is absent or fails unless `--require-attestation` is passed),
validates the unpacked manifest (including legacy pre-macOS manifests and exact
`libcudart.so.<major>` matching), and atomically moves the verified bundle into
place without replacing an existing directory (`renameat2(RENAME_NOREPLACE)` on
Linux, `renameatx_np(RENAME_EXCL)` on macOS).

```sh
sidepull worker fetch \
  [--output PATH] \
  [--kind worker|snapshot-worker] \
  [--flavor cuda13|cuda12|cpu|metal] \
  [--version VER] \
  [--repository REPO] \
  [--require-attestation]
```

The installer looks for the Sidepull asset first in `SHA256SUMS`. It accepts
the older name only when the new one is absent and checks the executable and
runtime hashes before installing. See [ADR 0028](adr/0028-sidepull-worker-names.md).

- `--output`: `build/api-worker` for `worker`, `build/api-snapshot-worker` for `snapshot-worker`. Must not already exist.
- `--flavor`: `metal` on Apple Silicon macOS (requires macOS `14.0` or newer; Intel macOS is refused); on Linux, auto-detected from `nvidia-smi` (`>= 580.65` -> `cuda13`, `>= 525.60` -> `cuda12`, otherwise `cpu`).
- `--version`: defaults to the `sidepull` crate version (`v<CARGO_PKG_VERSION>`); leading `v` is optional.
- `--repository`: defaults to `OttoOps/sidepull`. For official tags `v0.6.0`, `v0.6.1`, and `v0.7.0`, attestation verifies against the historical `OttoOps/unridden` identity (ADR 0019).
- Exit codes: `0` on success (prints the 9-field JSON result and tested/untested `llama.cpp` revision notice to stdout), `2` on error (`error: ...` on stderr, leaving nothing behind).

### `sidepull bundle`

Manages relocatable schema 2 worker bundles offline:

```sh
sidepull bundle pack --directory DIR --output ARCHIVE
sidepull bundle unpack --archive ARCHIVE --output DIR
sidepull bundle verify --directory DIR
```

- `pack` requires a schema 2 manifest and standard layout (`build.json`, `build/sidepull-worker` or `build/sidepull-snapshot-worker`, `runtime/`). It also accepts the [historical filenames](migration.md#worker-names-and-upgrades), preserves shared-library symlinks, omits stray files, and refuses to overwrite an existing archive.
- `unpack`: refuses an existing target directory, rejects absolute paths, `..` traversal, escaping symlinks or hardlinks, and device/FIFO/special entries, verifies `build.json` and the kind-specific executable, and sets executable permissions (`0755` on Unix).
- `verify` re-hashes the executable, every runtime library in `runtime_sha256`, and the sorted compact JSON `runtime_bundle_sha256`. Its JSON output includes `directory`, `executable`, `backend`, `platform`, `llama_revision`, and `runtime_bundle_sha256`.
- Exit codes: `0` on success, `2` on validation or I/O errors (`error: ...` on stderr).

## Phase 2 CLI: `run`, `serve`, `semif`, `worker build|build-snapshot|build-base`, and `evict-cache`

Build the lean CLI (no `axum` or multi-thread runtime) with `--features cli`, or
include `sidepull serve` with `--features server,cli`:

```sh
# Lean CLI without HTTP server dependencies
cargo build --locked --release --features cli --bin sidepull

# Full CLI including `sidepull serve`
cargo build --locked --release --features server,cli --bin sidepull
```

### `sidepull run` and `sidepull serve`

```sh
sidepull run \
  --input REQUESTS.json|.jsonl \
  --output RESPONSES.jsonl \
  [--diagnostics] [--probe] \
  [--model-path PATH] [--manifest PATH] [--worker PATH] [--model-sha256 SHA] \
  [--shard PATH] [--gpu] [--context N] [--batch N] [--ubatch N] [--threads N] \
  [--batched] [--batched-context N] [--request-timeout S] [--startup-timeout S] \
  [--calibration-table PATH] [--gate-config PATH]

# Available when built with `--features server,cli`
sidepull serve \
  [--host 127.0.0.1] [--port 8090] [--uds PATH] \
  [--log-level debug|info|warning|error] \
  [--snapshots] [--no-v1] [--gateway] ...
```

- `run` runs on a single-threaded Tokio runtime, validates inputs (rejecting nonfinite JSON constants, control tokens, and empty input), refuses `--probe` without `--diagnostics`, refuses an existing `--output` before starting the worker, treats `--model-sha256 ""` as unset, and writes exclusive JSONL omitting absent optional fields.
- `serve` reuses `sidepull::server::run_server` directly with `sidepull-server` and `unridden-server`, preserving identical flags and adding `--log-level`.

### `sidepull semif`

```sh
sidepull semif to-api --input SEMIF.jsonl --output API.jsonl
sidepull semif from-api --input API.jsonl --output SEMIF.jsonl
```

Converts JSONL between SemIf rows (one `choice` question, 2 to 16 unique options)
and Sidepull `DecisionRequest` rows, enforcing strict extra-field, nonfinite, and
control-token checks, reporting 1-indexed JSONL error lines, refusing empty input
and existing output files, and preserving explicit `null` values.

#### SemIf-to-Glimmer

`sidepull semif to-api` emits `"model": "local-gemma-unridden-v1"` by default so
existing Gemma and Inspan paths stay undisturbed. When sending converted rows to
a Muse Glimmer v1 server (`local-muse-glimmer-unridden-v1`), either omit `model`
so the active server model is selected, or set `model` explicitly to
`local-muse-glimmer-unridden-v1` (both yield identical answers, logits, and
prompt hashes with `output_tokens: 0`):

```sh
# Option 1: omit `model` to target whichever v1 model the server is running
jq -c 'del(.model)' API.jsonl > GLIMMER.jsonl

# Option 2: pin the Muse Glimmer model id explicitly
jq -c '.model = "local-muse-glimmer-unridden-v1"' API.jsonl > GLIMMER.jsonl
```

### `sidepull worker build`, `build-snapshot`, and `build-base`

```sh
sidepull worker build-base --out DIR [--revision REF] [--llama-source DIR] \
  [--repository URL] [--cuda] [--metal] [--cuda-architectures ARCHS] \
  [--native | --no-native] [--no-cuda-redist] [--jobs 1..4] [--keep-checkout] \
  [--patch PATH]...

sidepull worker build --base DIR --output DIR [--check-glimmer] [--source DIR]

sidepull worker build-snapshot --base DIR --output DIR [--source DIR]
```

- `worker build-base` enforces `--jobs` in `1..=4`, checks host/backend compatibility before fetching, exports committed headers through safe tar extraction, applies recorded patches in order, builds shared libraries, stages CUDA redistributables or validates macOS dylib install names, and writes `build.json`.
- `worker build` validates base checksums, runs `cmake` configure/build (`-j 4`) and `ctest --output-on-failure`, stages runtime libraries preserving symlinks with post-copy re-hashing, removes `cmake/` scratch on success, and writes a relocatable schema 2 `build.json` with no machine-local base path.
- `worker build-snapshot` verifies that `--base` carries only the exact `gemma4-layer-range.patch` digest, builds the `sidepull-snapshot-worker` CMake target (`-j 4`, no `ctest`), stages runtime libraries preserving symlinks with post-copy re-hashing, removes `cmake/` scratch on success, and writes a relocatable schema 2 snapshot `build.json` (`protocol: "unridden-snapshot-v1"`, `profiles` covering `split18-30-v1` and `full-v1`) with no machine-local base path.

### `sidepull evict-cache`

```sh
sidepull evict-cache PATH [PATH ...]
```

Walks files recursively on Linux, flushes and calls safe `rustix::fs::fadvise`
(`POSIX_FADV_DONTNEED`), skips unreadable entries with stderr warnings, and
prints the advised file count, GiB total, and `/proc/meminfo` `MemAvailable`
before and after.

## Phase 3 CLI & Gateway: `sidepull gateway` and sample systemd units

Build the full `sidepull` binary including `sidepull gateway` with
`--features server,cli` (the lean `--features cli` build omits `axum`, `hyper`,
and `tokio/rt-multi-thread`):

```sh
cargo build --locked --release --features server,cli --bin sidepull
```

### `sidepull gateway`

Runs the standalone, model-free HTTP/UDS context gateway in `rust/src/harness.rs`
against an existing `/v2` snapshot backend (leaving the embedded in-process
`sidepull::gateway_router` unchanged):

```sh
sidepull gateway \
  [--backend-url http://127.0.0.1:8091 | --backend-uds /abs/path/to/api.sock] \
  [--host 127.0.0.1|::1] \
  [--port 8092] \
  [--max-contexts 64] \
  [--request-timeout 180.0] \
  [--snapshot-policy auto|manual] \
  [--automatic-ttl 600] \
  [--max-waiting 16] \
  [--queue-timeout 5.0] \
  [--backend-busy-timeout 5.0]
```

- Exposes ONLY `GET /health`, `GET /v1/models`, `POST /v1/contexts`, `GET /v1/contexts/{context_id}`, `DELETE /v1/contexts/{context_id}`, and `POST /v1/decisions` with `Cache-Control: no-store` on every response; never proxies `/v2/*`.
- Uses `hyper` + `hyper-util` over `TcpStream` / `UnixStream` for `http://` and `--backend-uds`, and `ureq` (`rustls`) via `spawn_blocking` only for `https://`, with no redirects, no environment proxy, 5s connect timeout, `request_timeout` overall deadline, and bounded response streaming (`max_response_bytes`).
- Enforces strict JSON body bounds, `StrictModel` validation (rejecting extra fields, nonfinite floats, and chat-template control tokens), bounded FIFO admission queueing (`429 busy` retryable), upstream `429 busy` retries within `--backend-busy-timeout`, cookie-scoped automatic contexts (`unridden_context`, `HttpOnly; SameSite=Strict; Path=/v1`, plus `Secure` over HTTPS), up to 64 questions split across backend-limit batches with `output_tokens: 0`, LRU eviction protecting manual contexts, bounded cleanup debt, background sweeping, and SIGTERM/SIGINT graceful cleanup.
- Exits with code `2` and `error: ...` on stderr on invalid configuration or bind failure.

### Sample systemd units (`scripts/sidepull/systemd/`)

The repository sample units invoke `%h/.cargo/bin/sidepull` while keeping live
host units untouched until cutover (the legacy Python implementation was
retired after tag `v0.9.0`):

- `scripts/sidepull/systemd/localai-sidepull-gateway.service` runs the gateway on port 8092 and depends on `localai-sidepull-snapshots.service`.
- `scripts/sidepull/systemd/90-private-backend.conf` moves the backend to a private socket. Pass `--backend-uds %t/sidepull-backend/api.sock` to the gateway when using that drop-in.

Existing installations can keep their service and socket names. The
[deployment guide](gateway-deployment.md#sample-systemd-units) covers
both sets of samples. Operators control the live units under
`~/.config/systemd/user/`.

## Phase 4a CLI & Library: `sidepull::gate`, `fit-calibration`, and `evaluate-gate`

`sidepull::gate` (exposed in the default library crate with zero new external
dependencies) ports `unridden/api/gate.py` and the offline calibration/gate
pipelines to Rust, sharing `TemperatureCalibrationTable`, `EscalationGateConfig`,
and provenance checks directly with served v1 calibration (`rust/src/calibration.rs`):

- **Per-bucket temperature scaling (`fit_temperature_table`)**: fits one temperature per `(question_type, option_count)` bucket via log-spaced grid + 24-iteration golden-section NLL minimization (never a single global scalar), clamps into `[1.0, 5.0]` by default with warnings on clamped or sparse (`< min_bucket_samples`) buckets, and binds provenance (`model_sha256`, `runtime_sha256`, `prompt_version`).
- **Leave-one-suite-out cross-fitting (`cross_fit_calibrated_uncertainties`)**: calibrates each suite strictly from out-of-fold suites (falling back to 5-fold index splitting for a single suite) so held-out metrics are never circular.
- **Metrics & permutation gate**: provides `stable_softmax`, `logit_margin`, `probability_margin`, `normalized_entropy`, `entropy_concentration`, ECE and equal-mass ECE, top-label and multi-class Brier, gold NLL, tie-group-aware `risk_coverage_curve` / AURC / `coverage_at_risk`, `evaluate_escalation_budget`, `permute_question`, `realign_probabilities`, `compare_permutation_answers`, and two-stage `evaluate_question_gate`.

Both offline CLI subcommands are built into the lean `--features cli` binary
(no `axum` or `hyper` dependencies):

```sh
# Fit a provenance-bound TemperatureCalibrationTable from observations.jsonl
sidepull fit-calibration \
  --observations OBSERVATIONS.jsonl \
  --out TABLE.json \
  [--min-bucket-samples 10]

# Run leave-one-suite-out calibration and paired primary/secondary gate evaluation
sidepull evaluate-gate \
  --primary PRIMARY_OBSERVATIONS.jsonl \
  --secondary SECONDARY_OBSERVATIONS.jsonl \
  [--out REPORT.json] \
  [--calibration-out TABLE.json]
```

- `fit-calibration` skips non-`ok` rows, requires uniform `model_sha256`/`runtime_sha256`/`prompt_version` provenance and `--diagnostics` fields, refuses an existing `--out` file, writes pretty JSON, prints the bucket summary JSON to stdout, and exits with code `2` (`error: ...` on stderr) on invalid input.
- `evaluate-gate` aligns paired primary and secondary observation cases, runs leave-one-suite-out calibration, computes selective-prediction metrics and matched-budget escalation curves across all 9 signals (including `composite_calibrated_gate`), writes optional `--out` and `--calibration-out` JSON files, prints the summary JSON to stdout, and exits with code `2` on error.

## Phase 4b+4c CLI & Library: `sidepull::validate` and `sidepull validate`

Merged via PR #93 (`#83` **closed** after independent verification on `0eb01ee`:
50/50 controls + 5,144/5,144 historical parity). `sidepull::validate`
(gated behind `#[cfg(feature = "server")]`, reusing locked
`axum`, `hyper`, `hyper-util`, `http-body-util`, and `ureq` with zero new
external crates) ports all six validation and parity drivers from
`scripts/unridden/` while keeping the Python scripts intact as the cross-language
oracle. The `sidepull validate` subcommand group is built into `--features
server,cli` (leaving lean `--features cli` free of `axum` and `hyper`):

Local model benchmarks and validations require exactly one of
`--allow-cpu` or `--allow-gpu`. They print the model, device, inference
thread count and planned work to stderr before hashing or loading the
model. The default is two CPU inference threads per worker, including
GPU runs. Override it with `--threads N`. Press Ctrl+C to stop a
foreground run. Clients of a running service announce the requests
they will send. The service controls the device and threads.

`validate api-v1` and `validate api-failures` use Linux `/proc` to check
the worker executable and confirm that the child exits. Both commands
stop before creating the output directory or loading a model when those
checks are unavailable.

```sh
# /v1 API conformance, isolation, contamination, fallback, overlap, and scaling
# (in-process router, no port bound)
sidepull validate api-v1 \
  --model PATH --worker PATH --manifest PATH --out DIR --allow-cpu [--threads N] \
  [--cases examples/api-v1-cases.json] [--extra-log PATH] \
  [--batched] [--batched-context 8192]

# /v2 snapshot validation against a running server (dynamic block counts from /v2/models;
# covers both split18-30-v1 and full-v1 without hardcoding block 30)
sidepull validate api-v2 [--url http://127.0.0.1:18090] [--uds PATH]

# /v1 timeout (408) and worker SIGKILL (500 -> reaped + 529) checks
sidepull validate api-failures \
  --model PATH --worker PATH --manifest PATH --out DIR --allow-cpu [--threads N] \
  [--extra-log PATH]

# Explicit gateway lifecycle and paired HTTP/UDS hop timing
sidepull validate harness \
  [--front http://127.0.0.1:8092] [--backend http://127.0.0.1:8091] \
  [--backend-uds PATH] [--pairs 12] [--output PATH] [--hello PATH]

# Cookie-scoped automatic capture, reuse, isolation, backend_lost recovery, and 34-question batching
sidepull validate harness-automatic \
  [--front http://127.0.0.1:8092] [--backend http://127.0.0.1:8091] \
  [--backend-uds PATH] [--output outputs/harness-check/automatic-live-check.json] [--hello PATH]

# Muse Glimmer ordinary + cold/warm/reversed prepared parity checks
sidepull validate parity --fixture [--binary PATH]
sidepull validate parity --allow-cpu --manifest PATH --model PATH \
  [--binary PATH] [--threads N]
```

- GPU runs check both Sidepull and legacy services with `systemctl --user`
  and free memory with
  `nvidia-smi`. CPU runs skip those checks. Native worker stderr goes to
  `/tmp/llama-server.log`. The API validators also copy new log lines into
  `<out>/native-worker.log` and optional `--extra-log`.
- See [upgrade comparison](upgrade-comparison.md) for `validate upgrade`
  and the explicit eight-thread setting required for old parity binaries.
- **Exit codes**: `0` when all checks pass, `1` when any validation assertion or check fails, and `2` on invalid flags, missing guards, out-of-range parameters (`--pairs` outside `1..=100`), or unreadable config/fixture paths.
- **Offline tests (`rust/tests/validate.rs`)**: cover pure `/v1` audit/distribution/tolerance/diagnostics helpers, in-process `/v1` and failure-path scenarios against the pure-Rust CPU fixture worker, `/v2` validation on both `split18-30-v1` (30 blocks) and `full-v1` (42 blocks), `harness` (TCP and UDS) and `harness-automatic` end-to-end against real `harness_router`, parity comparison/prepared verification, and CLI help/exit-code smoke tests with zero GPU or network access.

## Phase 5a Library: `sidepull::snapshots::lens` and `sidepull::snapshots::deliberation`

Merged via PR #94 (`500f8ae`). Both research modules live in the default `sidepull` crate with `#![forbid(unsafe_code)]`
and zero new external dependencies, reusing `crate::mapping::neumaier_sum`,
`crate::compiler`, `crate::gate`, and `crate::semif::parse_strict_json` while
keeping the Python originals (`unridden/api/snapshots/lens.py` and
`unridden/api/snapshots/deliberation.py`) intact as the reference oracle:

- **`sidepull::snapshots::lens`**: pure-Rust port of the block-18 Tuned Lens
  affine residual translator (`W = I + delta_W` via dual Cholesky ridge
  regression), Gemma 4 RMSNorm, softcap and inverse softcap, KL/CE/NLL losses,
  `GGML_TYPE_F32`/`F16`/`Q8_0` GGUF head weight extraction, strict
  `tuned-lens-v1` schema and provenance binding (`model_sha256`, `profile`,
  `source_block`, `target_block`, `n_embd`, `label_token_ids`), SHA-256 digest
  verification, held-out release-gate evaluation, and early-exit / suffix-handoff
  branch evaluation.
- **Served API invariant preserved**: `sidepull::snapshots::Snapshots` and
  `sidepull-server` continue to refuse unvalidated block-18 early readout
  (`422 capability_unavailable`) and refuse any worker advertising
  `early_head != "none"` until frozen release gates pass (AGENTS.md).
- **`sidepull::snapshots::deliberation`**: pure-Rust port of two-stage
  micro-deliberation (`single_pass`, `discrete_two_stage`, `micro_rider`),
  question-family planning (`date_span`, `block_structure`, `passage_search`,
  `general`), auxiliary probe synthesis (`_aux_day_1_15`, `_aux_day_16_31`,
  `_aux_best_candidate`), cross-question consistency rules (including the
  stated-convention guard), control-token note sanitization, `DeliberationBackend`
  async trait (implemented directly for `sidepull::snapshots::Snapshots`),
  automatic `followup_unsupported` fallback to `context_instructions`, guaranteed
  child snapshot cleanup, and strict `output_tokens == 0` enforcement on all
  decision readouts.
- **Offline tests (`rust/tests/snapshots_research.rs`)**: CPU-only, zero-network
  coverage verifying `tuned-lens-v1` schema/provenance/SHA-256/NaN/Inf/shape
  rejection, bit-level and numeric parity against Python `unridden.api.snapshots.lens`,
  GGUF `F32`/`F16`/`Q8_0` weight extraction, deliberation config validation,
  Stage-1/Stage-2 rules, JSON shape parity against Python, `FollowupUnsupported`
  fallback and child cleanup, and explicit verification that served `Snapshots`
  continues to refuse block-18 early readout and tuned-lens workers.

## Phase 5b Library & CLI: `snapshots::steering`, `sidepull compare`, and `sidepull research`

Merged via PR #98 (`8dfbb70`). Second slice of [#84](https://github.com/OttoOps/sidepull/issues/84) porting H18
steering helpers, the three offline comparators, Tuned Lens training, guardrail
steering evaluation, snapshot qualification, and use-case suite scoring/execution
with zero new external crates (`Cargo.lock` untouched) while keeping the Python
scripts intact as the reference oracle:

- **`sidepull::snapshots::steering`** (default crate): pure-Rust port of
  `unridden/api/snapshots/steering.py` and `sidepull::apply_steering` in
  `worker-utils.h`: `decode_rows`, `decode_rows_value`, `contrastive_direction`,
  `make_steering`, `apply_steering` (`all` vs `last` scope with IEEE-754 f32
  rounding and non-finite/overflow rejection), plus strict `SteeringVector`,
  `H18Steering`, and `VectorArtifact` validation.
- **`sidepull::compare` & `sidepull compare`** (default crate + lean `--features cli`):
  faithful ports of `compare_fallback.py`, `compare_observations.py`, and
  `compare_competitor_outcomes.py` (exact average-rank AUROC, Brier scores,
  linear-interpolated percentiles, bit-identical logit checks, and per-question
  diffs):

```sh
sidepull compare fallback --sequential SEQ/summary.json --batched BATCH/summary.json [--out OUT.json]
sidepull compare observations --left LEFT/observations.jsonl --right RIGHT/observations.jsonl [--out OUT.json]
sidepull compare competitor-outcomes \
  --left LEFT/observations.jsonl --right RIGHT/observations.jsonl \
  [--left-name left] [--right-name right] [--out OUT.json]
```

- **`sidepull::research` & `sidepull research`** (offline drivers in default crate
  and lean `--features cli`; HTTP-backed `steer-guardrail` gated behind
  `#[cfg(feature = "server")]` so `--features cli` remains free of `axum`/`hyper`):

  - **Intentional departure from Python `scripts/unridden/train_tuned_lens.py:116`**:
    the legacy Python trainer pooled `train_samples + val_samples` when recovering
    learned `output_norm` and `unembed` weights without a GGUF, and Python
    `fit_tuned_lens` implicitly fell back to `val_h30` / `val_target_logits` when
    training head arrays were omitted. Rust `sidepull::snapshots::lens::fit_tuned_lens`
    and `sidepull::research::train_and_evaluate_from_samples` intentionally forbid
    both paths: learned head recovery uses `train_samples` exclusively, rejects
    missing or pooled train+val head arrays, and leaves validation splits strictly
    held out (while preserving the explicit GGUF head-weight extraction path
    unchanged).

```sh
# Offline Tuned Lens fitting and release-gate evaluation (lean --features cli)
sidepull research train-tuned-lens \
  --samples SAMPLES.jsonl --model-sha256 SHA --label-token-ids 10,11,12 \
  --output LENS.json [--model MODEL.gguf] [--summary-output SUMMARY.json]

# Native snapshot worker qualification for split18-30-v1 (7 gates) and full-v1
# (dynamic block discovery from handshake, lean --features cli)
sidepull research qualify-snapshots \
  --bundle build/api-snapshot-worker --model MODEL.gguf --allow-cpu \
  [--threads N] [--profile split18-30-v1|full-v1] [--limit N] [--out outputs/snapshots]

# Use-case suite runner and scorer (lean --features cli)
sidepull research run-usecase-suites \
  --suites examples/usecases --out outputs/usecase-suites --allow-gpu \
  [--threads N] [--manifest build/api-worker/build.json] [--model-path MODEL.gguf] [--batched]

# Contrastive H18 guardrail steering evaluation against a running /v2 server
# (requires --features server,cli; supports --dry-run and requires --allow-gpu)
sidepull research steer-guardrail \
  --url http://127.0.0.1:18090 [--uds PATH] [--suite PATH] \
  [--extract-cases 12] [--alphas 0.5 1.0 2.0 4.0] [--scope all|last] \
  [--out OUT.json] [--dry-run | --allow-gpu]
```

- `qualify-snapshots` and `run-usecase-suites` accept `--allow-cpu` or
  `--allow-gpu`. The older `--gpu` switch still requires `--allow-gpu`.
  `steer-guardrail` supports `--dry-run` and refuses
  live GPU calls without `--allow-gpu` or when `/v2/models` omits `h18_steering`.
- **Offline tests (`rust/tests/research_tools.rs`)**: CPU-only, zero-network
  coverage for `snapshots::steering`, all three `compare` drivers (including
  Python parity), `train-tuned-lens` end-to-end against a synthetic GGUF fixture,
  `steer-guardrail` against a mock Axum `/v2` router (`--features server`),
  `qualify-snapshots` pure gate tolerances and device consent,
  `run-usecase-suites` deterministic scoring/summary and offline CPU fixture
  execution, and CLI `--help` smoke checks across all new subcommands.

## Phase 5c+5d Library & CLI: `sidepull bench`, `sidepull play-tetris`, and competitor adapters

Closing slice of [#84](https://github.com/OttoOps/sidepull/issues/84) porting the
snapshot benchmark, gateway paired-overhead benchmark, two-stage micro-deliberation
benchmark, Tetris simulator, Kev `/v1/systemone` driver, and all Sidepull-owned
Laya and SO1 response-import, mapping, scoring, and calibration logic to pure
Rust with `#![forbid(unsafe_code)]` and zero new external crates (`Cargo.lock`
untouched):

- **`sidepull::bench` & `sidepull bench`**:
  - `sidepull bench snapshots` (lean `--features cli`): faithful port of
    `scripts/unridden/bench_snapshots.py`. Reuses `research` snapshot worker and
    context/decision prompt helpers, requires explicit device consent,
    discovers `final_block` and `split_block` dynamically from the
    worker handshake (no hardcoded block `30`; supports both `split18-30-v1` and
    `full-v1`), and computes **nearest-index percentiles with ties rounded to
    even** (`snapshot_percentile`), preserving historical parity with the Python
    driver.
  - `sidepull bench harness` (requires `--features server,cli`, keeping lean
    `--features cli` free of `axum`/`hyper`): faithful port of
    `scripts/unridden/bench_harness.py` over TCP or Unix domain socket via
    `validate::HttpClient`. Dynamically discovers readout depth from `/v2/models`,
    recomputes paired per-row deltas (`front_ms - direct_ms`) before resampling,
    and runs a 5,000-sample bootstrap seeded at `20260927` with a pure-Rust
    CPython-exact `MT19937` PRNG (`PythonRandom`) and **linear-interpolated**
    quantiles (`interpolated_percentile`).
  - `sidepull bench micro-deliberation` (lean `--features cli`): faithful port
    of `scripts/unridden/benchmark_micro_deliberation.py`. Reuses
    `snapshots::deliberation` and `research` suite loading/scoring across all 5
    arms (`single_pass`, `discrete_state_eval`, `discrete_context_instr`,
    `micro_rider_8`, `micro_rider_16`), supports `--dry-run` on CPU without
    touching a model or GPU, requires `--allow-cpu` or `--allow-gpu` for
    live runs, and cleanly handles empty arms and cases where reversals exceed
    rescues (`net_gain_vs_single < 0`).
  - Pure offline summary helpers (`snapshot_percentile`, `snapshot_stats`,
    `interpolated_percentile`, `gateway_stats`, `paired_bootstrap_summary`,
    `summarize_deliberation_arm`, `summarize_deliberation_arms`) live in the
    default crate and are always callable without `server` or GPU.

```sh
# Snapshot cost & restore benchmark (lean --features cli)
sidepull bench snapshots \
  --bundle build/api-snapshot-worker --model MODEL.gguf --allow-cpu \
  [--threads N] [--profile split18-30-v1|full-v1] [--repeats 20] \
  [--prefix-tokens 128 512 1024 1800] [--out outputs/snapshots]

# Paired gateway-vs-direct benchmark (requires --features server,cli)
sidepull bench harness \
  [--front http://127.0.0.1:8092] [--backend http://127.0.0.1:8091] \
  [--backend-uds PATH] [--pairs 100] [--capture-pairs 10] \
  [--mode automatic|manual] --output OUT.json

# Two-stage micro-deliberation vs bounded micro-rider benchmark (lean --features cli)
sidepull bench micro-deliberation \
  [--suites SUITE ...] [--manifest build/api-snapshot-worker/build.json] \
  [--model MODEL.gguf] [--profile full-v1|split18-30-v1] \
  [--out REPORT.json] [--threads N] [--dry-run | --allow-cpu | --allow-gpu]
```

- **`sidepull::tetris` & `sidepull play-tetris`**:
  - Pure deterministic Tetris engine, Pareto pruning, two-move lookahead
    planning, NES real-time gravity/DAS/tapping physics, strict ADR 0010
    one-preview information boundary (`one-preview-confirmed-board-v1`), and
    exact JSONL replay trace writer live in the default crate.
  - HTTP player (`SidepullTetrisClient`, reusing `validate::HttpClient` for
    gateway `:8092`, native `/v2` `:8091`, and ordinary `/v1` `:8090` with
    cookie-scoped automatic sessions and dynamic `/v2/models` readout block
    discovery) and the `sidepull play-tetris` subcommand are gated behind
    `#[cfg(feature = "server")]`.
  - Emits the exact JSONL replay trace format consumed by
    `scripts/sidepull/tetris_replay.html`.

```sh
# Play Tetris via Sidepull gateway (:8092) or deterministic baseline (--features server,cli)
sidepull play-tetris \
  [--agent choice|strategy|score|heuristic|rules|pruned|random] \
  [--api gateway|v2|v1] [--url URL] [--seed 0] [--max-pieces 200] \
  [--realtime] [--start-level 0] [--nes-delays] [--pipeline] [--lookahead] \
  [--prune] [--compact] [--static-state] [--dense-board] [--trace TRACE.jsonl]
```

- **Offline tests (`rust/tests/benchmarks.rs`)**: CPU-only, zero-network
  coverage for CPython MT19937 PRNG parity, `bench_snapshots` ties-to-even vs
  `bench_harness` interpolated quantiles, paired delta recomputation + bootstrap
  controls, fake snapshot worker runs on both `split18-30-v1` (30 blocks) and
  `full-v1` (42 blocks), in-process Axum `harness_router` end-to-end
  `bench_harness` (automatic and manual modes), `benchmark_micro_deliberation`
  empty arms / negative net gain / `--dry-run` / `--allow-gpu` / 5-arm offline
  execution, comprehensive Tetris engine & ADR 0010 lookahead/information
  boundary checks, mock Axum gateway/v1/v2 clients, exact JSONL replay trace
  validation, and CLI `--help` / offline smoke tests.

### Phase 5d Competitor adapters (`sidepull::competitors`) & external runtime boundaries

Outcome comparison (`sidepull compare competitor-outcomes` in
`rust/src/compare.rs`) and all Sidepull-owned competitor request conversion,
response import, mapping, scoring, budget aggregation, and calibration/Brier
logic (`sidepull::competitors` in `rust/src/competitors.rs`) are now pure Rust
with zero new external crates:

- **`sidepull bench competitor-kev`** (offline `--dry-run` and recorded
  `--responses` replay in lean `--features cli`; live HTTP `/v1/systemone`
  client behind `#[cfg(feature = "server")]` reusing `validate::HttpClient`):
  faithful port of `scripts/unridden/bench_competitor_kev.py`. Renormalizes
  Kev's two-decimal probabilities to match Kev's `RemotePredictor`, preserves
  Kev's native confidence (`kev_confidence`) strictly separate from recomputed
  max-probability confidence, flags derived `ln(p)` values with
  `logit_semantics: "natural_log_of_reported_probabilities_v1"` (never comparable
  to full-precision model logits), retries 5xx/transport errors without
  retrying 4xx verdicts, and emits `run.json`, `observations.jsonl`,
  `summary.json`, and `kev-extras.json`.
- **`sidepull bench competitor-laya-import`** (lean `--features cli`): pure-Rust
  port of all Sidepull-owned response-import, `laya_question` conversion,
  mapping, scoring, tokenizer-budget aggregation (`laya_budget_totals`), and
  calibration/Brier portions of `scripts/unridden/bench_competitor_laya.py`.
  Preserves Laya's four-decimal reported distributions without renormalization,
  keeps Laya's reported distributions (`reported_probabilities`) and native
  normalized-entropy confidences (`laya_confidence`) strictly distinct from
  local reader probabilities and max-probability confidences, flags derived
  log-probabilities (`natural_log_of_reported_probabilities_v1`) as derived,
  and emits `run.json`, `observations.jsonl`, `summary.json`, and
  `laya-extras.json`.
- **`sidepull bench competitor-so1-import`** (lean `--features cli`): pure-Rust
  port of all Sidepull-owned question rendering (`so1_question`), recorded
  response import for both `separate` and `packed` layouts (including
  narrower-than-case label sets and exact overflow-safe `per_question_coverage`
  recovery), mapping, scoring, and calibration/Brier portions of
  `scripts/unridden/bench_competitor_so1.py`. Preserves native readout logits
  (`llama_cpp_logits_at_so1_readout_position_v1`), charges packed sequence
  input tokens once per case, and emits `run.json`, `observations.jsonl`,
  `summary.json`, and `so1-extras.json`.

Launching the native SO1 probe requires `--allow-cpu` or `--allow-gpu`
(also spelled `--gpu`). It defaults to two CPU inference threads and
accepts `--threads N`. The probe prints its preflight on stderr and
keeps stdout for JSONL. Importing saved responses needs no device flag.

```sh
# Kev benchmark: --dry-run or offline replay in lean `--features cli`;
# live HTTP POST /v1/systemone when built with `--features server,cli`
sidepull bench competitor-kev \
  --suites examples/usecases \
  [--out outputs/competitor-kev-v1] \
  [--responses RECORDED_KEV.jsonl | --dry-run] \
  [--base-url http://127.0.0.1:8009] [--model kev-latest] \
  [--timeout 300.0] [--retries 3] [--provenance PROVENANCE.json]

# Import, map, score, and calibrate recorded Laya responses (lean `--features cli`)
sidepull bench competitor-laya-import \
  --suites examples/usecases \
  --responses RECORDED_LAYA.jsonl \
  --out outputs/competitor-laya-v1 \
  [--checkpoint typed-decisions] [--reference SIDEPULL_OBS.jsonl] \
  [--provenance PROVENANCE.json]

# Import, map, score, and calibrate recorded SO1 responses (lean `--features cli`)
sidepull bench competitor-so1-import \
  --suites examples/usecases \
  --responses RECORDED_SO1.jsonl \
  --mode separate|packed \
  --out outputs/competitor-so1-v1 \
  [--reference SIDEPULL_OBS.jsonl] [--provenance PROVENANCE.json]
```

- **External third-party inference boundaries remaining outside Rust**:
  only the external third-party ML inference runtimes remain outside Rust (the
  historical Python benchmark wrapper scripts remain archived at tag `v0.9.0`):
  - Python `laya` library runtime (`laya.Router().predict(...)`,
    `laya.agent.Agent`, `laya.common` tokenizer truncation replay).
  - Python `so1` (`so1.decider.Decider`, `ChatFormat`, `PromptBuilder`),
    HuggingFace `transformers.AutoTokenizer` chat-template rendering, and the
    native `sidepull-so1-probe` executable built from `so1_probe.cpp`.
- **Offline tests (`rust/tests/competitors.rs`)**: CPU-only, zero-network,
  zero-vendor-runtime coverage verifying Kev mapping/renormalization/scoring/calibration,
  offline replay + `--dry-run`, mock Axum `/v1/systemone` HTTP retries/4xx/unreachable
  `/v1/models` handling (`#[cfg(feature = "server")]`), Laya import/mapping/budget
  aggregation/distinct native confidences and derived-logit flags, SO1 `separate`
  and `packed` import/mapping/narrower-than-case coverage recovery/scoring, and
  CLI `--help` + offline smoke tests.

## Phase 6a: Python-free Rust test suite and frozen compare oracles

First slice of [#85](https://github.com/OttoOps/sidepull/issues/85), rebase-merged
via PR #105 as `536e9a2` (following Phase 5c+5d PR #101 (`ec201e5`) and SO1
archived-qid ordering follow-up PR #103 (`fec9cb8`), including the verified and
resolved HeyDeer High security fix preferring standalone `sidepull` self-dispatch
over untrusted sibling/parent directory probes in `resolve_parity_fixture_worker`).
Eliminates all runtime Python invocations and compile-time
`include_bytes!("../tests/worker.py")` embeds from `rust/src/` and
`rust/tests/*.rs` so 100% of compiled Rust tests and standalone
`sidepull validate parity --fixture` execute with zero Python on `PATH`:

- **Pure-Rust fixture worker (`rust/src/fake_worker.rs` and `rust/src/fixture_worker.rs`)**:
  - `sidepull::fake_worker` (`#[doc(hidden)]`, default dependencies only,
    `#![forbid(unsafe_code)]`) implements the full v1 fixture worker contract
    (ordinary, prepared Muse Glimmer, batched fallback, control-token and budget
    rejections, and fault modes `corrupt`, `mixed`, `wrong`, `leak`, `overflow`,
    `junk`, `crash`, `hang`, `wrong-rubric`).
  - `sidepull-fixture-worker` (`[[bin]]` in `Cargo.toml`, no optional features
    required) wraps `sidepull::fake_worker` for v1 tests and implements the
    snapshot benchmark (`benchmarks.rs`), snapshot qualification and fault
    matrix (`research_tools.rs`), and tuned-lens refusal / deliberation
    (`snapshots_research.rs`) fixture modes via JSON config in `--model`.
  - `sidepull validate parity --fixture` (`rust/src/validate.rs`) prefers
    self-dispatching `std::env::current_exe()` under the internal
    `sidepull-parity-fixture-worker` executable stem (`rust/src/cli.rs`) when
    invoked via standalone `sidepull` (preventing untrusted sibling binary
    hijacking), and locates the sibling or `target/<profile>/`
    `sidepull-fixture-worker` binary during `cargo test`.
- **Frozen compare golden fixtures (`rust/tests/fixtures/compare/`)**:
  - Stores the frozen Python oracle inputs and `expected.json` outputs for
    `fallback`, `observations`, and `competitor-outcomes` (all 53 numeric fields
    and complete JSON structures verified directly without spawning
    `compare_*.py`).
- **Python interop preserved until Phase 7 (`#86`)**:
  - `rust/tests/worker.py` and `rust/tests/test_parity.py` remain untouched for
    Python `pytest -q rust/tests` and `scripts.unridden.rust_parity --fixture`
    until final Python retirement in [#86](https://github.com/OttoOps/sidepull/issues/86).

## Phase 6b: Server parity and `/v1` HTTP/native contract suites

Second slice of [#85](https://github.com/OttoOps/sidepull/issues/85) porting the
end-to-end server parity suite and the `/v1` HTTP app, contract, native backend,
worker logging, Sidepull compatibility, and HTTP calibration/`?probe=true`
suites to 100% Python-free Rust integration tests (zero new crates,
`Cargo.lock` untouched):

- **Extended pure-Rust fixture worker (`rust/src/fixture_worker.rs` and `rust/src/fake_worker.rs`)**:
  - Added disk-backed stateful snapshot `"parity"` mode mirroring
    `DiskBackedFakeSnapshotBackend` (`split18-30-v1` + `full-v1`, H18 steering
    without parent mutation, `wrong-parent` and `crash` fault recovery, store
    budget `507`, disk integrity verification, TTL expiry, shared-store
    migration, rider, and trace/failure hooks).
  - Extended `sidepull::fake_worker` with deterministic logit/token mode,
    `--runtime-dir` and `--shard` validation, Qwen4/Glimmer/Gemma profile
    routing, request echo logging, deterministic file-based concurrency gating,
    and fault injection (`flood`, `oversize`, `internal`, `control`,
    `stderr-fail`, `empty-questions`, `wrong-qid`, `bad-tokens-sum`,
    `bad-cache-cleared`, `bad-batch-seq`, `silent-fallback`,
    `seq-claims-batched`, `seq-claims-fallback`, `mixed-eval-modes`,
    `fallback-not-taken`, `bad-sibling-count`, handshake overrides).
- **Pure-Rust end-to-end server parity (`rust/tests/parity_server.rs`, `required-features = ["server"]`)**:
  - Ports all 21 cases from `rust/tests/test_parity.py` plus explicit
    `unridden-server` alias verification against compiled `sidepull-server` and
    `unridden-server` binaries over temporary Unix domain sockets with RAII
    `ChildGuard` cleanup (zero hardcoded TCP ports).
- **Pure-Rust `/v1` HTTP, contract, native, logging, compatibility, and calibration tests (`rust/tests/api_contracts.rs`, `required-features = ["server"]`)**:
  - Ports all 71 cases across `test_api_app.py` (20), `test_api_contract.py`
    (19), `test_api_native_backend.py` (24), `test_worker_logging.py` (5), and
    `test_sidepull.py` (3), plus HTTP `?probe=true` and `/v1/models`
    calibration exposure (`test_calibration.py`).
  - **Contract bug fixed (`rust/src/calibration.rs`, `rust/src/gate.rs`)**:
    `Calibration::load`, `load_calibration_table`, and `load_gate_config` now
    explicitly require a JSON object before `serde_json::from_value`, preventing
    `serde`'s derived `#[serde(default)]` sequence visitor from silently
    accepting JSON arrays (`[]`) and launching a worker before schema refusal.
- **Phase 6b merged via PR #107 (`bffb942`)**, including the `BucketCalibration` non-object serde guard fix.

## Phase 6c: `/v2` snapshots contracts, 422 field precision, serde guards, and coverage audit

Closing slice of [#85](https://github.com/OttoOps/sidepull/issues/85) porting the
`/v2` snapshots contract, backend, compiler, full-profile, schema, native-shape,
durable-store, steering, and deliberation suites to 100% Python-free Rust (zero
new crates, `Cargo.lock` untouched):

- **Pure-Rust `/v2` snapshots contract suite (`rust/tests/snapshots_contracts.rs`, `required-features = ["server"]`) & unit tests (`rust/src/snapshots/store.rs`)**:
  - Covers all 131 collected pytest cases across the 9 `unridden/tests/test_snapshots_*.py`
    files (`app`, `backend`, `compiler`, `full_profile`, `native_shapes`,
    `schema`, `store`, plus HTTP/service-level cases from `deliberation` and
    `steering`), reusing `rust/tests/support/mod.rs` and backward-compatible
    optional extensions to `sidepull-fixture-worker` `"parity"` mode.
  - Verifies durable store invariants both at unit level and end-to-end against
    a real worker: `0o700` snapshot directory and `0o600` `manifest.json`
    permissions, unsafe snapshot ID and native filename rejection (`../escape`
    leaving zero leftover staging files), relative `store_root` canonicalization,
    LRU eviction, refcount protection (`409 snapshot_in_use`), `507 snapshot_store_full`,
    restored child lower-cache accounting, disk parent spilling after shared
    child spill, TTL expiry for memory and disk snapshots, restart persistence
    and durable promotion memoization, and tampered manifest / corrupted blob
    restore rejection.
- **Contract, permission, and 422 field-precision fixes**:
  - **`/v2` 422 field precision (`rust/src/snapshots/mod.rs`, `rust/src/snapshots/state.rs`)**:
    element-level invalid checkpoints report `body.checkpoints.0` /
    `body.checkpoints.1`, unsupported state-eval exports report
    `body.readout.export.0` / `.1`, and steering vector field errors report
    `body.steering.vector.dtype` / `.byte_order` / `.shape` / `.base64` while
    preserving aggregate field names (`body.checkpoints`, `body.readout.export`,
    `body.readout`, `body.steering.vector`) for aggregate/cross-field violations.
  - **Preserved stronger control-token refusals**: Rust continues to reject chat
    control tokens (`<|turn>`, `<|thought>`, `<|channel>`, `<turn|>`) in `/v2`
    context state, prompt input, state-evaluation prompts, and rider prompts
    with `422 unsupported_content` on both `split18-30-v1` and `full-v1`.
  - **Durable store hardening (`rust/src/snapshots/store.rs`)**:
    `manifest.json` is created with `0o600` permissions on Unix
    (`OpenOptionsExt::mode(0o600)`), `Store::register` enforces safe unique
    snapshot IDs, `Store::restore` returns the updated resident `Record`, and
    `Snapshots::worker_pid()` exposes the owned child PID for reaping tests.
  - **Serde object-vs-array shape guards**: closed remaining JSON-array
    acceptance holes across `Store::open` (`manifest.json`), `SteeringVector` /
    `H18Steering` / `VectorArtifact` (`snapshots/steering.rs`),
    `TunedLensGateConfig` / `LensQualityThresholds` / `TunedLensArtifact`
    (`snapshots/lens.rs`), `DeliberationConfig` / `DeliberationResult`
    (`snapshots/deliberation.rs`), `NoulCriteria` (`gate.rs`), `Engine::pass`
    worker question rows (`lib.rs`), `SemIfOption` (`semif.rs`), and
    `So1Decision` / `So1Call` (`competitors.rs`).
- **Non-snapshot coverage gap audit**: added regression coverage for
  `.github/workflows/release.yml` CUDA architectures (`cli_builder.rs`),
  automatic gateway profile-identity scope rebuild (`harness.rs`), and
  use-case suite pre-worker validation + wrong-answer failure reporting
  (`research_tools.rs`).

### Phase 6c Python-to-Rust test coverage map (509 collected pytest cases)

| Python test file | Pytest cases | Rust test location | Status / notes |
| --- | ---: | --- | --- |
| `rust/tests/test_parity.py` | 21 | `rust/tests/parity_server.rs` | Ported (plus `unridden-server` alias) |
| `unridden/tests/test_api_app.py` | 20 | `rust/tests/api_contracts.rs` | Ported |
| `unridden/tests/test_api_contract.py` | 19 | `rust/tests/api_contracts.rs` | Ported |
| `unridden/tests/test_api_native_backend.py` | 24 | `rust/tests/api_contracts.rs` | Ported |
| `unridden/tests/test_worker_logging.py` | 5 | `rust/tests/api_contracts.rs` | Ported |
| `unridden/tests/test_sidepull.py` | 3 | `rust/tests/api_contracts.rs` | Ported |
| `unridden/tests/test_api_cli_semif.py` | 5 | `rust/tests/cli_builder.rs` | Ported |
| `unridden/tests/test_calibration.py` | 12 | `rust/tests/gate.rs`, `rust/tests/api_contracts.rs` | Ported |
| `unridden/tests/test_gate.py` | 14 | `rust/tests/gate.rs` | Ported |
| `unridden/tests/test_harness.py` | 36 | `rust/tests/harness.rs` | Ported |
| `unridden/tests/test_harness_automatic.py` | 10 | `rust/tests/harness.rs` | Ported |
| `unridden/tests/test_harness_orchestration.py` | 13 | `rust/tests/harness.rs` | Ported |
| `unridden/tests/test_native_build.py` | 23 | `rust/tests/cli_builder.rs` | Ported (incl. release workflow CUDA arch check) |
| `unridden/tests/test_native_bundle.py` | 29 | `rust/tests/bundle_fetch.rs` | Ported |
| `unridden/tests/test_native_fetch.py` | 49 | `rust/tests/bundle_fetch.rs` | Ported |
| `unridden/tests/test_play_tetris.py` | 20 | `rust/tests/benchmarks.rs` | Ported |
| `unridden/tests/test_play_tetris_gateway.py` | 6 | `rust/tests/benchmarks.rs` | Ported |
| `unridden/tests/test_tetris_information.py` | 20 | `rust/tests/benchmarks.rs` | Ported |
| `unridden/tests/test_tuned_lens.py` | 10 | `rust/tests/snapshots_research.rs`, `rust/tests/research_tools.rs` | Ported (served `/v2` intentionally refuses block-18 early readout per AGENTS.md) |
| `unridden/tests/test_usecase_runner.py` | 17 | `rust/tests/research_tools.rs` | Ported |
| `unridden/tests/test_snapshots_app.py` | 24 | `rust/tests/snapshots_contracts.rs` | Ported |
| `unridden/tests/test_snapshots_backend.py` | 11 | `rust/tests/snapshots_contracts.rs` | Ported |
| `unridden/tests/test_snapshots_compiler.py` | 9 | `rust/tests/snapshots_contracts.rs` | Ported |
| `unridden/tests/test_snapshots_deliberation.py` | 8 | `rust/tests/snapshots_research.rs`, `rust/tests/snapshots_contracts.rs` | Ported (incl. live `FollowupUnsupported` fallback) |
| `unridden/tests/test_snapshots_full_profile.py` | 13 | `rust/tests/snapshots_contracts.rs` | Ported |
| `unridden/tests/test_snapshots_native_shapes.py` | 9 | `rust/tests/snapshots_contracts.rs` | Ported |
| `unridden/tests/test_snapshots_schema.py` | 12 | `rust/tests/snapshots_contracts.rs` | Ported |
| `unridden/tests/test_snapshots_steering.py` | 27 | `rust/tests/research_tools.rs`, `rust/tests/snapshots_contracts.rs` | Ported |
| `unridden/tests/test_snapshots_store.py` | 18 | `rust/src/snapshots/store.rs`, `rust/tests/snapshots_contracts.rs` | Ported (unit + worker-backed) |
| `tests/ci/test_ai_review.py` | 22 | Stays in Python (ADR 0020) | CI PR AI-review gate helper tests; out of Rust migration scope |
| **Total** | **509** | **487 ported to Rust + 22 ADR 0020 Python** | **100% accounted for** |

## Phase 7: Prerequisites (7a), reversible cutover (7b), and Python retirement (7c)

[#86](https://github.com/OttoOps/sidepull/issues/86) finishes the migration in
three ordered stages so CI, Docker, and releases cut over cleanly without
breaking downstream consumers or historical bundles.

### Phase 7a: Non-destructive prerequisites (complete)

Phase 7a removes the final two on-disk `.py` dependencies from the Rust build
and test graph and lands the pure-Rust changelog helper, while keeping every
Python package, workflow, and Dockerfile untouched:

- **Rust worker builder provenance off `build.py` (`rust/src/build_worker.rs`)**:
  - `sidepull worker build` and `sidepull worker build-snapshot` no longer read
    or hash `unridden/api/native/build.py` or `unridden/api/native/snapshots/build.py`.
    Instead, `source_sha256["build_worker.rs"]` records the compile-time SHA-256
    digest of `rust/src/build_worker.rs` (`sidepull::build_worker::builder_source_sha256()`),
    requiring only the native C++/CMake/patch inputs under `--source`.
  - Schema 2 manifest compatibility is preserved in both directions: neither
    Rust (`sidepull::bundle`, `sidepull::fetch`, `sidepull::native`,
    `sidepull::snapshots`) nor Python (`unridden.api.native.bundle`,
    `unridden.api.native.fetch`, `NativeBackend`, `SnapshotNativeBackend`)
    restricts `source_sha256` keys. Historical Python-built manifests carrying
    `source_sha256["build.py"]` and new Rust-built manifests carrying
    `source_sha256["build_worker.rs"]` both verify, pack/unpack, pass fetch
    checks, and start v1 and snapshot workers identically.
- **Pure-Rust release-notes extractor (`rust/src/changelog.rs`, `sidepull changelog-notes`)**:
  - Ports `.github/scripts/changelog_notes.py` into the default `sidepull`
    crate (`sidepull::changelog`) with zero new external dependencies and wires
    `sidepull changelog-notes <changelog-path> <version>` into the lean
    `--features cli` binary (keeping `--features cli` free of `axum` and `hyper`).
  - Matches Python `extract_notes` byte-for-byte across Python `splitlines()`
    separators (including CRLF, CR, and Unicode line breaks), Unicode
    whitespace trimming, optional leading `v`, bracketed/unbracketed headings,
    optional compare URL (`**Full Changelog**: <url>`), optional date suffixes,
    nested `###` sections, and exit code `1` with empty stdout on error.
- **Zero-`.py` Rust suite guarantee**:
  - After Phase 7a, all 283+ Rust tests across the entire crate and CLI suite
    require **zero `.py` files on disk** - neither at runtime nor for builder
    provenance - and pass with no `python` or `python3` on `PATH`.

```sh
# Extract one release's notes from CHANGELOG.md (lean --features cli)
sidepull changelog-notes CHANGELOG.md 0.8.0
sidepull changelog-notes CHANGELOG.md v0.8.0
```

### Phase 7b: Reversible workflow and Docker cutover (complete)

Phase 7b switches container builds, the composite Metal action, the release
workflow, and the non-Python CI jobs onto Rust while keeping the Python source
tree, `pyproject.toml`, `uv.lock`, Python CI jobs (`python (3.12)`,
`python (3.13)`), Python parity checks, and ADR 0020 AI-review workflows intact
so every change remains reversible until Phase 7c:

- **Minimal CLI and server helpers (`rust/src/cli.rs`, `rust/src/server.rs`)**:
  - Added `sidepull bundle info [--version VER] [--flavor FLAVOR] [--kind KIND]`
    under `--features cli` (zero new crates; lean `--features cli` stays free
    of `axum` and `hyper`) to emit compiled bundle constants (`crate_version`,
    `macos_minimum`, `upstream_llama_revision`, `upstream_llama_tag`,
    `tested_llama_revision`, `tested_llama_tag`) and optional release asset
    metadata (`asset_name`, `executable`, `platform`, `backend`) as JSON for workflow scripts.
  - Enabled last-value-wins overrides (`overrides_with`) on `ServerArgs`
    entrypoint flags (`--gpu`, `--host`, `--port`, `--model-path`) so container
    callers can pass `--model-path /models/other.gguf` (or `--host`/`--port`)
    after the Docker `ENTRYPOINT` defaults.
- **`docker/Dockerfile`, `.dockerignore`, and CI Docker smoke test**:
  - Switched `docker/Dockerfile` to a multi-stage Rust-only image: Ubuntu 24.04
    builder with Rust `1.95.0` (matching the CUDA 13 runtime glibc 2.39) compiles
    `sidepull` (`--profile dist --locked --features server,cli`) and
    `sidepull-server` (with `unridden-server` symlink). The runtime stage
    (`nvidia/cuda:13.4.1-runtime-ubuntu24.04`) installs only `libgomp1` and
    `ca-certificates` (zero `python3`, `python3-venv`, or `pip`), replaces
    `sidepull-api serve` with `sidepull serve`, and keeps `ARG BUNDLE`,
    `VOLUME ["/models"]` and `EXPOSE 8090`. Use `SIDEPULL_MODEL` to override
    the default model path. The entrypoint also accepts `UNRIDDEN_MODEL`.
  - Added `.dockerignore` excluding Python sources, caches, `pyproject.toml`,
    `uv.lock`, and `**/*.py` so every Docker build proves it needs zero `.py`
    files.
  - Updated `.github/workflows/ci.yml`'s `docker` job to extract the version
    from `Cargo.toml` with `awk` (no `python3`), verify `--help`,
    `--model-path` command-line override, `build/api-worker/build.json`,
    `sidepull --version`, `sidepull-server --version`, `sidepull gateway --help`,
    and `! command -v python3` / `! command -v python`.
- **`.github/actions/metal-bundle/action.yml` and `.github/workflows/ci.yml`**:
  - Switched `.github/actions/metal-bundle/action.yml` to build and run the
    Rust `sidepull` CLI (`--locked --release --features cli`) for
    `worker build-base --metal --no-native`, `worker build --check-glimmer`,
    `bundle pack|unpack|verify`, and `bundle info` + `jq` manifest /
    `MACOS_MINIMUM` checks (keeping all `otool` and dry worker Metal checks
    intact).
  - Switched `.github/workflows/ci.yml`'s `snapshot` job to build and run
    `sidepull worker build-base`, `sidepull worker build-snapshot`, and
    `sidepull bundle verify` (keeping the `ldd` relocation check intact), and
    added a lean `--features cli` build + zero-`axum`/`hyper` dependency check
    in `Rust library and Python parity`.
  - Preserved `python (3.12)`, `python (3.13)`, `native helper test`, the
    Python parity step inside `Rust library and Python parity`, and the macOS
    Python bundle `pytest` step inside `macos-metal` until Phase 7c.
- **`.github/workflows/release.yml`**:
  - Replaced `python3` `tomllib` in `version` with `awk`, and replaced both
    `.github/scripts/changelog_notes.py` calls (`version` and `publish`) with
    `sidepull changelog-notes CHANGELOG.md "$VERSION"`.
  - Replaced both `python3` notarization JSON reads in `sign-macos` with `jq`
    (`jq -r '.id // empty'` and `jq -r '.status // empty'`).
  - Switched the Linux `bundle` matrix (CPU, CUDA 12, CUDA 13 `worker` and
    `snapshot-worker`) from `uv`/Python to Rust `1.95.0` `sidepull worker
    build-base`, `sidepull worker build` / `build-snapshot`, and
    `sidepull bundle pack` while preserving `CUDA_ARCHITECTURES` and all matrix
    entries intact.
  - Switched the `server` release job to compile and ship both full
    `--features server,cli` `sidepull` and `sidepull-server` (preserving the
    `unridden-server` symlink and `sidepull-server-<version>-<target>.tar.gz`
    archive name under existing `SHA256SUMS` and provenance attestation), with
    extracted-archive smoke checks for `gateway`, `serve`, and `bundle info`.
    Updated `sign-macos` to codesign, notarize, Gatekeeper-assess, and
    quarantine-run both `sidepull-server` and `sidepull`, and documented release
    archive install paths plus the paired `--backend-uds` override in
    `scripts/unridden/systemd/`. For new installations use
    [the Sidepull samples](gateway-deployment.md#sample-systemd-units).
  - Dropped `setup-uv` and `uv sync --dev` from the `metal` release job (now
    self-contained via Rust `./.github/actions/metal-bundle`). The Linux
    workers now build in `.github/workflows/worker-bundles.yml`.
- **Reversible deployment and harness docs (`docs/gateway-deployment.md`,
  `docs/context-harness.md`)**:
  - Updated [gateway-deployment.md](gateway-deployment.md) and
    [context-harness.md](context-harness.md) to lead with Rust `sidepull`
    (`--features server,cli`) commands, exact install locations and release
    archive availability (published archives through `v0.8.0` predate
    `70e98ca`), working-directory and explicit fixture-path behavior, and
    preserved Python `.venv` rollback instructions while deferring `README.md`
    and exclusive Rust docs until Phase 7c.

### Phase 7c: Final Python retirement (complete)

Phase 7c ([ADR 0021](adr/0021-retire-application-python.md)) retired the 95
application Python paths (`pyproject.toml`, `uv.lock`, `sidepull/` including
`sidepull/py.typed`, `unridden/py.typed`, `unridden/` application Python
modules and tests, `scripts/unridden/*.py`, `rust/tests/worker.py`,
`rust/tests/test_parity.py`, and `.github/scripts/changelog_notes.py`),
leaving legacy tag `v0.9.0` as the archived reference for application Python:

- **Preserved ADR 0020 AI-review gate (byte-identical)**:
  `.github/scripts/ai_review.py`, `.github/workflows/ai-review-gate.yml`,
  `.github/workflows/ai-review-relay.yml`, and the 22 stdlib unit tests in
  `tests/ci/test_ai_review.py` remain untouched. The `python (3.12)` and
  `python (3.13)` CI jobs use `actions/setup-python@v6` and run
  `PYTHONPATH=.github/scripts python3 -BPS -m unittest discover -s tests/ci -p test_ai_review.py`
  with zero `uv` or project dependencies, preserving the required check names.
- **Rust-only CI jobs**:
  The `rust` job (`Rust library and CLI`) drops `setup-uv` and Python parity in
  favor of `sidepull validate parity --fixture` (standalone self-dispatch and
  with `sidepull-fixture-worker` + `examples/parity`). The `macos-metal` job
  replaces `setup-uv`/`pytest` with
  `cargo +1.95.0 test --locked --features cli --test bundle_fetch --test cli_builder`
  before running `worker-utils-test.cpp` and `./.github/actions/metal-bundle`.
- **Preserved native C++ workers, fixtures, and compatibility**:
  All C++ sources, headers, `CMakeLists.txt`, and patches under
  `native/`, all JSON fixtures under `examples/`, all
  Rust binaries/aliases, wire contracts, model/protocol IDs, and schema 2
  manifest compatibility (including historical `build.py` provenance) remain
  intact.
- **Active docs, templates, and sample systemd units updated**:
  No active instruction in `README.md`, `docs/`, `native/README.md`,
  `.github/`, `NOTICE`, or `scripts/sidepull/systemd/` requires application
  Python or a `.venv`. Historical results and research reports retain their
  original measurements intact while labeling legacy Python transcripts and
  linking tag `v0.9.0`.

## Inspan transition path

Inspan embeds the Sidepull Rust crate for local Muse Glimmer decisions.
Moving Inspan off any Python virtual-environment startup or install check
(tracked in [OttoOps/inspan#1499](https://github.com/OttoOps/inspan/issues/1499))
must keep two guarantees intact: verified release integrity (ADR 0019 /
[Inspan #1476](https://github.com/OttoOps/inspan/issues/1476) /
[Inspan #1479](https://github.com/OttoOps/inspan/issues/1479)) and fail-closed
unprepared fallback.

### Preserved unprepared fallback contract

This migration checklist records the original `unridden-gemma-choice-v1`
profile. For current Glimmer builds, use `engine.prompt_version()` for the
ordinary path and calibration binding per [ADR 0025](adr/0025-glimmer-prefill.md).

`Engine::prepared_capability()` returns `Some(sidepull::CAPABILITY)`
(`"rubric-prefix-v1"`) only when every precondition holds. It returns `None`
(and `Engine::prepare` fails with `capability_unavailable`) in all five
unprepared fallback cases:

1. **Non-Glimmer model**: loaded model is `local-gemma-unridden-v1` or `local-qwen4-unridden-v1` instead of `local-muse-glimmer-unridden-v1`.
2. **Batched evaluation**: `NativeConfig.batched == true`.
3. **Disabled prefix sharing**: `NativeConfig.share_prefix == false`.
4. **Calibrated v1 engine**: `NativeConfig.calibration_table` is loaded (bound to `unridden-gemma-choice-v1`).
5. **Older worker bundle**: manifest or worker handshake does not advertise `prepared_capability: "rubric-prefix-v1"`.

Inspan must keep checking `engine.prepared_capability() == Some(sidepull::CAPABILITY)`
after `Engine::start` and selecting the ordinary `engine.decide(...)` path
(`unridden-gemma-choice-v1`, `reused_tokens == 0`, `output_tokens == 0`) before
inference whenever preparation is unavailable. Never replay a failed prepared
call onto the ordinary path.

### Pre-cutover startup verification checklist (before removing Inspan's Python venv check)

Verify both startup modes end-to-end before dropping Inspan's Python venv check
(offline contract coverage lives in `rust/tests/decisions.rs` and
`rust/tests/harness.rs::prepared_and_unprepared_startup_transition_contract`):

- **Prepared startup**: `Engine::start` on Muse Glimmer with a `rubric-prefix-v1` worker bundle reports `engine.prepared_capability() == Some(sidepull::CAPABILITY)`, `engine.prepare(...)` succeeds, and `decide_prepared` reports `prompt_version == "unridden-rubric-first-v1"`, cold then warm prefix reuse, and `output_tokens == 0`.
- **Ordinary/unprepared startup**: all five fallback cases above (older manifest, non-Glimmer model, `batched: true`, `share_prefix: false`, and calibrated v1 table) report `engine.prepared_capability() == None`, fail `engine.prepare(...)` with `capability_unavailable`, and succeed on ordinary `engine.decide(...)` with `prompt_version == "unridden-gemma-choice-v1"`, `reused_tokens == 0`, and `output_tokens == 0`.
- **Bundle & pin verification**: `sidepull::bundle::verify` / `sidepull::fetch::fetch` enforces `SHA256SUMS`, historical `OttoOps/unridden` attestation identity for `v0.6.0`/`v0.6.1`/`v0.7.0`, and `Engine::start` enforces `model_sha256` and `runtime_bundle_sha256` without any Python runtime on `PATH`.

### Migration steps for Inspan

1. **Immediate v0.6.1 unblock (ADR 0019 / Inspan #1476, owned by Inspan #1479):**
   Inspan #1479 owns updating Inspan's pinned source download URL and naming transition. Do not duplicate it from Sidepull. The preserved release asset is
   `https://github.com/OttoOps/sidepull/releases/download/v0.6.1/sidepull-source-0.6.1.tar.gz`
   (SHA-256 `aae687c58ec60b61a36110a9e46da082546b474a4d4a3dd9397401b60756c651`).
   Historical assets retain their original names. Use the installer to
   select the published filename and retain the `OttoOps/unridden`
   attestation identity for `v0.6.0`,
   `v0.6.1`, and `v0.7.0`.
2. **Replace the Python venv startup and worker-install check with Rust:**
   Enable the optional `fetch` feature on the `sidepull` crate dependency (or
   shell out to the compiled `sidepull` binary) instead of probing or creating
   a Python `uv`/`.venv` environment:
   - Install missing worker bundles via `sidepull::fetch::fetch` (or `sidepull worker fetch --require-attestation`), which enforces the exact `SHA256SUMS` digest, historical `OttoOps/unridden` attestation mapping, CUDA runtime major check, and atomic no-replace install.
   - Verify already-installed bundles offline via `sidepull::bundle::verify` (or `sidepull bundle verify`) before starting `Engine::start`.
   - Keep `Engine::start` as the single source of truth for `model_sha256`, `runtime_bundle_sha256`, worker handshake verification, and `prepared_capability()` fallback selection.
3. **Upgrade past `v0.7.0`:**
   Switch Cargo dependencies from the historical `unridden` package name (or
   Cargo package alias) to `sidepull`, consume the signed
   `sidepull-source-<version>.tar.gz` asset listed in `SHA256SUMS`, and verify
   attestations against `OttoOps/sidepull` (handled automatically by
   `sidepull::fetch::attestation_repository`).

See [migration.md](migration.md), [rust.md](rust.md), and
[ADR 0019](adr/0019-sidepull-compatibility.md) for wire and release pinning
details.
