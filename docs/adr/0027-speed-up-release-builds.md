# 0027. Speed up release builds

Accepted, 2026-12-22

Extends [ADR 0022](0022-ccache-for-release-bundles.md),
[ADR 0023](0023-compile-macos-server-on-linux.md), and
[ADR 0024](0024-fewer-mac-minutes-for-the-metal-bundle.md).

## Context

After ccache for CUDA/Metal bundles (ADR 0022, ADR 0024) and Linux
cross-compilation for the macOS server binaries (ADR 0023), releasing `v0.10.2`
still took 5m 53s until GitHub Release downloads were published (353 s) and
9m 50s until the CUDA 13 Docker image finished pushing (590 s). Step-level
timings from `v0.10.2` (run 51124061257) and `v0.10.1` (run 51097568789)
showed six bottlenecks along the critical path:

1. **Docker rebuilt Rust from scratch (231 s build, +274 s .. +590 s):**
   `docker/Dockerfile` ran a full Ubuntu 24.04 `builder` stage (`apt-get` +
   `rustup` 40 s + cold `cargo build --profile dist` 160 s) even though
   `server (x86_64-unknown-linux-gnu)` had already built and verified the exact
   same Ubuntu 24.04 binaries. The `ADD ${BUNDLE}` instruction also combined
   the ~750 MB CUDA/llama.cpp `runtime/` libraries with the per-commit worker
   executable and `build.json` in one layer after the Rust binaries.
2. **Every Linux bundle container cold-built the `sidepull` CLI serially after
   pulling the CUDA image (67-81 s x 5 jobs):** `worker-bundles.yml` ran each
   leg inside `container:`, blocking for 83-92 s to pull the CUDA devel image
   and then spending another 67-81 s installing `rustup` and compiling
   `sidepull` in release mode inside each container.
3. **Single-threaded gzip in `sidepull bundle pack` (21-49 s per CUDA bundle):**
   `bundle::pack` used single-threaded `flate2::write::GzEncoder` (`miniz_oxide`
   at level 6) on ~1.5 GB uncompressed CUDA bundles (44 s on `worker (cuda12)`
   in `v0.10.2`, 49 s in `v0.10.1`).
4. **Serial `version` job compiling `sidepull` for changelog notes (59 s):**
   `version` installed Rust 1.95.0 and cold-built `sidepull` just to run
   `sidepull changelog-notes`, holding both `server` matrix legs idle for ~66 s.
5. **Cross-crate ThinLTO in `[profile.dist]` (115 s Linux, 77 s macOS cross):**
   Profiling `cargo +1.95.0 rustc --profile dist --bin sidepull -- -Ztime-passes`
   on 4 local cores (`taskset -c 0-3`) showed `LLVM_thinlto` alone took 52.1 s
   out of 75.3 s (69.2%) for `bin sidepull`, and `release.yml` compiled both
   `sidepull` and `sidepull-server` with `lto = "thin"`, `codegen-units = 4`,
   GNU `ld`, and no `Swatinem/rust-cache`.
6. **Uncached CLI build in `worker (metal)` (69.5 s of 161 s):**
   `.github/actions/metal-bundle` cold-compiled `sidepull` on every run without
   `Swatinem/rust-cache`, consuming scarce shared macOS runner minutes.

## Measured local baselines (4 cores, `taskset -c 0-3`, Rust 1.95.0)

| `[profile.dist]` variant (`--features server,cli --bin sidepull --bin sidepull-server`) | Cold build | Warm rebuild (`lib.rs` touch) | `libsidepull.rlib` | `sidepull` | `sidepull-server` | `.tar.gz` | 5x fixture parity |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`opt=3`, `lto="thin"`, `cgu=4`, GNU `ld`) | 99.5 s | 72.4 s | 30.7 MB | 16.85 MB | 3.69 MB | 8.41 MB | 0.11 s |
| `opt=3`, `lto="off"`, `cgu=16`, `mold` | 63.3 s (-36%) | 24.3 s (-66%) | 29.2 MB | 17.12 MB | 4.03 MB | 8.43 MB | 0.09 s |
| **Hybrid (`opt="s"`, deps `opt=3`, `lto="off"`, `cgu=16`, `mold`)** | **73.1 s (-27%)** | **23.1 s (-68%)** | **28.1 MB** | **14.91 MB (-11.5%)** | **3.64 MB (-1.4%)** | **7.41 MB (-11.9%)** | **0.09 s** |
| Hybrid (`opt="s"`, deps `opt=3`, `lto=false`, `cgu=16`, `mold`) | 78.1 s (-22%) | 33.2 s (-54%) | 27.8 MB | 14.58 MB (-13.5%) | 3.56 MB (-3.5%) | 7.34 MB (-12.7%) | 0.08 s |

On 210.9 MB of ELF shared libraries (4 cores, `taskset -c 0-3`), parallel
single-member gzip in `bundle::pack` compressed the archive in 2.21-3.42 s vs
6.34 s single-threaded (identical 66.6 MB output, +0.3% vs `gzip -6` at 66.4 MB
in 5.06 s).

## Decision

- **Hybrid `[profile.dist]` in `Cargo.toml`:** Use `opt-level = "s"`,
  `strip = true`, `lto = "off"`, `codegen-units = 16`, with
  `[profile.dist.package."*"] opt-level = 3` (matching `inspan` ADR 0106). Hot
  dependencies (`tokio`, `axum`, `hyper`, `serde_json`, `sha2`, `miniz_oxide`,
  `crc32fast`, `aws-lc-rs`, `rustls`, `ureq`) stay at `opt-level = 3`, and all
  LLM inference stays in the `-O3` native C++/CUDA/Metal workers.
- **Parallel single-member gzip in `rust/src/bundle.rs`:** Replace
  `GzEncoder` in `bundle::pack` with a safe (`#![forbid(unsafe_code)]`)
  parallel RFC 1952 single-member gzip writer compressing 1 MiB chunks in
  bounded batches via `flate2::Compress` (`FlushCompress::Sync` / `Finish`) and
  `crc32fast::Hasher::combine`, adding `crc32fast` (already in `Cargo.lock`) to
  the `fetch` feature and `[profile.dev.package.crc32fast] opt-level = 3`.
- **Reuse prebuilt Linux binaries in `docker/Dockerfile` and `release.yml`:**
  Add `ARG BINARY_STAGE=builder` and `FROM scratch AS prebuilt` to
  `docker/Dockerfile` so standalone `docker build` still compiles from source
  by default, while `release.yml`'s `docker (cuda13)` job depends on
  `[version, server, bundle]`, unpacks `sidepull` and `sidepull-server` from
  `server-x86_64-unknown-linux-gnu`, and passes `BINARY_STAGE=prebuilt`. Split
  `COPY --from=bundle /bundle/runtime/` into an earlier layer ahead of the
  per-release binaries and manifest. `ci.yml`'s `docker` job exercises both the
  default `builder` path and `BINARY_STAGE=prebuilt`.
- **Overlap container image pull with host CLI build in `worker-bundles.yml`:**
  Run `bundle` on the `ubuntu-24.04` host, pulling `${{ matrix.container }}` in
  parallel with installing Rust 1.95.0, `mold`, and building the debug
  `sidepull` CLI (same glibc 2.39 floor). Execute `build-base` and
  `build`/`build-snapshot` inside the exact pinned container mounted at
  `/__w/<repo>/<repo>` so existing `main` ccache entries keep 99%+ hit rates.
- **Remove the redundant Rust build from `version` and speed up `server` /
  `metal` / `publish`:**
  - `version` only reads and validates `Cargo.toml`; `server` (Linux) extracts
    `release-notes.md` from `CHANGELOG.md` using the freshly built `sidepull`
    binary (~5 ms).
  - `server` installs `mold` via pinned `rui314/setup-mold` (~1 s, verified
    with `readelf -p .comment`) on Linux and uses `Swatinem/rust-cache@v2` on
    both targets. `release.yml` also runs `version` and `server` on `main` when
    `Cargo.toml`, `Cargo.lock`, `.github/workflows/release.yml`, or
    `.github/actions/macos-cross/**` changes so `v*` tags hit warm `dist-*`
    caches (zero macOS runner minutes).
  - `.github/actions/metal-bundle` uses `Swatinem/rust-cache@v2` (`metal-cli`)
    so warm macOS runs skip cold-compiling `sidepull`.
  - `publish` hashes the release tarballs in parallel (`set -euo pipefail` with
    `xargs -P4 sha256sum`).

## Consequences

- Expected critical path drops from ~353 s to ~210-225 s (-36% to -41%) for
  GitHub Release downloads (bounded by the ~90 s CUDA devel container pull and
  ~55 s 3.3 GB release upload) and from ~590 s to ~240-285 s (-52% to -59%) for
  the full release including Docker.
- Server binaries shrink by 11.5% (`sidepull`) and 1.4% (`sidepull-server`),
  with no change to `aws-lc` macOS cross-build protections (`check.sh`), wire
  contracts, or native C++/CUDA/Metal worker codegen.
- `bundle::pack` produces standard single-member RFC 1952 `.tar.gz` archives
  readable by `flate2::read::GzDecoder`, `tar -xzf`, and Docker `ADD`, with
  ~0.3% size difference vs single-threaded `gzip -6` and deterministic output
  across core counts.
- `docker/Dockerfile` keeps full standalone `docker build` compatibility while
  eliminating ~165-200 s of redundant Rust compilation on every release.
