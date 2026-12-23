# 0030. Move Sidepull sources out of the retired Python package

Accepted, 2026-12-23

Supersedes the directory choices in
[ADR 0021](0021-retire-application-python.md).

## Context

The Rust builder, example commands and review job still looked for files
under a Python package that Sidepull no longer ships. The server archive
and container copied that directory structure to match the CLI defaults.

## Decision

Keep the C++ sources and build patches in `native/`, JSON inputs in
`examples/` and the isolated review tests in `tests/ci/`. Use the same
example paths in the repository, archive and container. Keep the replay
viewer with the other Sidepull tools in `scripts/sidepull/`. The worker
builder checks for the expected files before picking a directory called
`native`. An explicit `--source` still selects a different source tree.

## Consequences

Scripts that specify old paths must use the [migration table](../migration.md).
Retain the old unit templates for hosts with live systemd links. Keep the
review check names and Python versions, example contents, worker manifest
schema and verification rules. Historical records still describe the paths
and commands used to produce them.
