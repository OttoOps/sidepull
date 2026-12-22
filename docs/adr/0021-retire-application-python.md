# 0021. Retire application Python while keeping the ADR 0020 review gate

Accepted, 2026-12-21

## Context

Epic #79 ported the decision engine, snapshot service, standalone HTTP/UDS
gateway, native worker and bundle tooling, SemIf interchange, calibration and
escalation gate evaluation, validation and parity runners, research and
benchmark drivers, release-notes extraction, container image, and release
workflows to Rust (`sidepull`, `sidepull-server`, and `unridden-server`).
Tag `v0.9.0` preserves the complete legacy Python tree alongside the Rust
binaries. Continuing to ship and test a parallel Python application,
`pyproject.toml`, `uv.lock`, and cross-language Python parity harness after
parity verification adds maintenance overhead with no active application
callers.

## Decision

- Retire the application Python packages (`sidepull/`, `unridden/` application
  modules), scripts under `scripts/unridden/*.py`, Python parity tests
  (`rust/tests/worker.py`, `rust/tests/test_parity.py`),
  `.github/scripts/changelog_notes.py`, `pyproject.toml`, and `uv.lock`. This
  supersedes the Python-retention clauses of
  [ADR 0014](0014-embedded-rust-decisions.md) and
  [ADR 0019](0019-sidepull-compatibility.md), and the Python-version coupling
  noted in [ADR 0015](0015-release-plz-from-one-cargo-version.md).
- Retain the isolated [ADR 0020](0020-ai-review-status.md) AI-review gate
  unchanged: `.github/scripts/ai_review.py`,
  `.github/workflows/ai-review-gate.yml`,
  `.github/workflows/ai-review-relay.yml`, and its 22 stdlib unit tests in
  `unridden/tests/test_ai_review.py`.
- Keep the `python (3.12)` and `python (3.13)` CI matrix jobs running those 22
  standalone tests with `actions/setup-python` and `unittest` (stdlib and Git
  only, no `uv` or project dependencies) so existing required check names stay
  intact.
- Switch the Rust and macOS CI jobs to Rust-only checks (`sidepull validate
  parity --fixture`, `bundle_fetch`, and `cli_builder`).
- Preserve all native C++ worker sources, headers, CMake files, and patches
  under `unridden/api/native/`, all JSON fixtures under `unridden/examples/`,
  all Rust binaries and aliases, wire contracts, model and protocol IDs, and
  schema 2 manifest compatibility (including historical manifests carrying
  `build.py` provenance).

## Consequences

- Building, testing, serving, and packaging Sidepull requires only Rust 1.95+,
  Git, and (for native worker source builds) a C++17 toolchain and CMake; no
  application Python environment or `uv` is required.
- External third-party ML tools mentioned in documentation or historical
  evaluations (such as optional `huggingface_hub` `hf download`, `laya`, or
  `so1`) remain outside Sidepull's runtime dependencies.
- Callers needing the retired Python package or CLI can check out legacy tag
  `v0.9.0`.
