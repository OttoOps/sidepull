# 0024. Spend fewer Mac minutes on the Metal bundle

Accepted, 2026-12-22

## Context

Every OttoOps repository shares one pool of about five macOS runners. The
`macos-metal` job ran on every push to a pull request and to `main`, including
documentation and release bumps, and held a Mac for about 5.5 minutes each time.
One release pull request ran it nine times in a day.

The bundle has to be built and started on a Mac
([ADR 0013](0013-macos-arm64-metal-worker-bundle.md)).

## Decision

- **Skip a change that can't affect it.** `.github/scripts/metal-inputs-changed.sh`
  lists the paths the job never reads, and the job is skipped only when every
  changed file is on that list. A new kind of path runs the job until someone
  adds it. A version-only change to `Cargo.toml` and `Cargo.lock` counts as no
  change, because the workflow names the bundle's version. When the check itself
  fails, the job runs.
- **Drop replaced runs.** A push to a pull request cancels that pull request's
  earlier CI run. Runs on `main` always finish.
- **Compile through ccache**, at a pinned version and hash. Only `main` saves the
  cache, so a pull request can't change what a release reads. ccache compares
  the sources, headers, flags and compiler version of every file, so a gap in
  the cache's key costs time and can't ship a stale library.
- **Use the debug build of the `sidepull` CLI** to build and pack the bundle. It
  isn't in the bundle, and in CI the job's tests have already compiled it.

## Consequences

- With a warm cache the job takes about 3 minutes instead of 5.5. The release's
  `metal` job uses the same action and gets faster too.
- A cold build and a warm build of two commits with the same Metal sources gave
  identical files, apart from `build.json` and the two libraries that contain
  Sidepull's commit id.
- `main` can show a skipped `macos-metal` after an earlier commit failed it. The
  failed commit keeps its red mark.
- Any workflow job on `main` can write to the cache, so a compromised one could
  reach a release.
