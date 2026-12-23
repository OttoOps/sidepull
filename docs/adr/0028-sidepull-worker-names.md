# 0028. Name the native executables and release assets after Sidepull

Accepted, 2026-12-23

Supersedes the worker naming decision in
[ADR 0019](0019-sidepull-compatibility.md). The bundle format from
[ADR 0005](0005-relocatable-prebuilt-worker-bundles.md) stays at schema 2.

## Context

The CLI and server became Sidepull, but the processes that own the model
still appeared as Unridden in process monitors. Each published worker also
had the old name in its archive filename and in its manifest. Renaming an
installed executable would break the path recorded in that manifest.

## Decision

Build real CMake executables named `sidepull-worker`,
`sidepull-snapshot-worker` and `sidepull-so1-probe`. The probe stays a
separate diagnostic target. New worker manifests point to
`build/sidepull-worker` or `build/sidepull-snapshot-worker`. Releases use
`sidepull-<kind>-<version>-<platform>-<flavor>.tar.gz` for each worker kind.

Read both generations of bundles in place. Each kind has one exact legacy
path, `build/unridden-worker` or `build/unridden-snapshot-worker`. Never
substitute a sibling executable, redirect between kinds or rewrite a
manifest. The installer uses the Sidepull filename in `SHA256SUMS` when
present. Only its absence allows the matching Unridden filename. A failed
download or verification ends the install. Check the archive digest,
apply the existing attestation policy and verify the staged executable
and runtime hashes before the atomic, no-replace install.

## Consequences

An existing install still runs the original file under its original name.
To change the process name, build or fetch a new bundle in a fresh directory
and select its manifest. An explicit worker path must match that manifest.
The default installation directories, server aliases, historical signing
identities, model IDs, prompts, snapshot protocol and layer patch stay the
same. Older installers that only request Unridden assets can still use
historical releases. Upgrade the installer for new releases.
