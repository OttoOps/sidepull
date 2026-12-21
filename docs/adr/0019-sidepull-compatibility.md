# 0019. Rename the product to Sidepull and preserve protocol identities

Accepted, 2026-12-21

## Context

The repository and product moved from Unridden to Sidepull. Inspan embeds
the Rust library and verifies downloads by SHA-256. A GitHub-generated tar
archive embeds the repository name in its root directory. Moving the repository
changed the archive bytes for an unchanged commit.

## Decision

Use Sidepull for the repository, packages, commands and new server archives.
Keep the original Python implementation available to both sets of entry points.
Publish the same CUDA image under both names. Ship the old server command as
a relative link to the signed executable on macOS and the same link on Linux.

Keep wire model IDs, compiled prompt versions, snapshot protocols, worker
filenames and installed paths stable. Existing Cargo pins still select the
package at their original revision. A consumer adopting a new revision can
use a Cargo alias to preserve its imports.

Publish a source tarball with the other release assets. The release workflow
archives the checked-out commit with a versioned prefix and a gzip header
without a filename or wall-clock timestamp. It includes the result in
SHA256SUMS and the GitHub provenance attestation. Downstream installers can
pin that artifact independently of GitHub's generated archive.

## Consequences

An older client that verifies the generated archive still needs a URL change.
The [migration guide](../migration.md) records the preserved v0.6.1 bytes.
Compatibility names remain covered by the Python contract tests and Rust
build. The release layout extends [ADR 0015](0015-release-plz-from-one-cargo-version.md).

The v0.6.0, v0.6.1 and v0.7.0 attestations identify OttoOps/unridden as
the signing repository. Downloads use the current URL. The verifier uses the
original identity for exactly those three official tags. Other tags and
custom repositories retain their own identities.
