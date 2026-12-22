# 0023. Compile the macOS server binaries on Linux

Accepted, 2026-12-22

## Context

Every OttoOps repository shares one pool of about five macOS runners. The
`server` job held one for 193 to 212 seconds on each release and on each pull
request that touched Rust code, and 175 of those seconds were compiling. A Mac
is only needed to run the binaries, sign them and notarize them.

`sidepull` and `sidepull-server` load `libSystem` and no Apple framework. The
one C and assembly library in them is aws-lc, which `sidepull` uses for TLS.

## Decision

Compile `aarch64-apple-darwin` on `ubuntu-24.04-arm` with
[`cargo-zigbuild`](https://github.com/rust-cross/cargo-zigbuild), the way inspan
does (its ADR 0103). `.github/actions/macos-cross` installs Zig and
cargo-zigbuild at pinned versions and hashes.

- **Protections.** Zig's C compiler leaves out assertions, stack canaries and
  stack probes, which Apple's has on. `CFLAGS` restore the three in aws-lc.
- **Entropy.** `aws-lc-sys` drops CPU jitter entropy, with only a warning, when
  Apple's `CoreServices.h` is missing. aws-lc then takes its seeds from the
  operating system alone. On arm64 the code uses nothing in that header, so the
  action supplies a stand-in, and
  `AWS_LC_SYS_NO_JITTER_ENTROPY=0` makes a build without it fail.
- **Check.** `check.sh` fails the build when a binary targets another macOS than
  14.0 or loads a library not every Mac has, and when aws-lc lost its assembly,
  its jitter entropy or one of the three protections.
- **Running them.** Linux can't run the binaries. On a pull request,
  `verify-macos` runs the extracted archive's checks on a Mac. On a tag,
  `sign-macos` already makes them on the signed archive.

The Metal worker bundle stays on a Mac: it needs Apple's Metal toolchain.

## Consequences

- A pull request holds a Mac for well under a minute for these binaries, and a
  release for the `sign-macos` job only.
- A pull request can't notarize, so a tag is the first time Apple sees a binary
  built this way. If notarization fails, `publish` stops at the missing macOS
  archive and no GitHub release appears. The `docker` job doesn't wait for
  signing, so it can still push its image. inspan's releases since v0.132.0 are built this way and notarized.
- The binaries name the macOS SDK that Zig's library list came from, 27.0, not
  the 15.5 of the runner's Xcode. macOS can turn on newer behavior for them.
- Releases depend on two more pinned build tools. A new Zig can change which
  protections are on by default, which `check.sh` would catch.
