# Moving from Unridden to Sidepull

Sidepull is the new name for Unridden. Existing installations can keep
serving their current models. No weights, prompts or calibration tables
need conversion.

## Source and packages

Use `https://github.com/OttoOps/sidepull.git` for new clones. In an existing
HTTPS clone of the upstream repository, update the remote with
`git remote set-url origin https://github.com/OttoOps/sidepull.git`. If you
use SSH or a fork, change only the upstream repository name. The checkout
directory can keep its current name.

| Surface | Sidepull | Compatibility |
| --- | --- | --- |
| Rust CLI | `sidepull` (`--features server,cli` or `--features cli`) | Replaces retired Python CLIs (`sidepull-api`, `sidepull-semif`, `sidepull-gateway`, available at legacy tag `v0.9.0`) |
| Rust crate | `sidepull` | Tags through v0.7.0 contain `unridden` |
| Rust server | `sidepull-server` | `unridden-server` remains a binary target and an alias in new archives |
| Native workers | `sidepull-worker`, `sidepull-snapshot-worker` | Existing manifests keep their original filenames |
| SO1 diagnostic target | `sidepull-so1-probe` | Built separately from the worker bundles |
| CUDA container | `ghcr.io/ottoops/sidepull` starting with v0.8.0 | The same image also gets the previous `ghcr.io/ottoops/unridden` tags |
| Public replay | [ottoops.com/sidepull](https://ottoops.com/sidepull/) | Update bookmarks separately from Git remotes |

Build the Rust CLI from the updated checkout with
`cargo build --locked --release --features server,cli --bin sidepull` and check
the install with `target/release/sidepull --help`. The legacy Python
distribution (`sidepull` / `unridden`) was retired after tag `v0.9.0`
([ADR 0021](adr/0021-retire-application-python.md)).
Update scripts that name these files directly. Paths in tagged releases
stay as published. See [ADR 0030](adr/0030-sidepull-source-layout.md).

| Previous path | New path |
| --- | --- |
| `unridden/api/native/` | `native/` for CMake, patches and `--source` |
| `unridden/api/README.md` | [native/README.md](../native/README.md) |
| `unridden/examples/` | `examples/` in the checkout, server archive and image |
| `unridden/tests/test_ai_review.py` | `tests/ci/test_ai_review.py` |
| `scripts/unridden/tetris_replay.html` | `scripts/sidepull/tetris_replay.html` |

For new gateway installations, use `scripts/sidepull/systemd/`. Existing
unit links can keep their original templates. See the
[gateway deployment guide](gateway-deployment.md).

Rust consumers that stay on a historical tag should keep their existing
dependency name. Consult the [embedding guide](rust.md) when upgrading.
To upgrade before renaming imports, use Cargo's package alias with a
Sidepull checkout next to your repository.

```toml
[dependencies]
unridden = { package = "sidepull", path = "../sidepull" }
```

For an existing Git dependency, updating the URL also changes Cargo's
source identity. Refresh the lockfile and check the selected revision.

## Runtime compatibility

Keep existing model strings, for example `local-muse-glimmer-unridden-v1`.
HTTP routes and schemas, snapshot protocols and prompt versions are unchanged.
Leave existing service units, socket paths, log destinations and model
caches in place. The container
accepts `SIDEPULL_MODEL` and falls back to `UNRIDDEN_MODEL`.
The historical v0.7.0 CUDA image remains `ghcr.io/ottoops/unridden:0.7.0-cuda13`.
For direct CMake builds use `-DSIDEPULL_CHECK_GLIMMER=ON`. The earlier
`UNRIDDEN_CHECK_GLIMMER` option supplies the default when the new one is unset.
Native code including `worker-utils.h` can use the `sidepull` namespace.
The header retains `unridden` as a source compatibility alias.

For new systemd installations use the [Sidepull service samples](gateway-deployment.md#sample-systemd-units).
Preflight checks list both Sidepull and Unridden user services, including
units with the `localai-` prefix.

The worker installer downloads from OttoOps/sidepull. Official v0.6.0,
v0.6.1 and v0.7.0 workers carry the original OttoOps/unridden signing
identity. An installation that restricts access to that identity may fail
with `--require-attestation`. Keep strict verification enabled and use a
GitHub CLI installation able to verify the original identity.

## Worker names and upgrades

New releases publish `sidepull-worker-<version>-<platform>-<flavor>.tar.gz`
and `sidepull-snapshot-worker-<version>-<platform>-<flavor>.tar.gz`.
`sidepull worker fetch` selects the exact name listed in `SHA256SUMS`.
It prefers Sidepull and accepts the corresponding `unridden-` asset when
the Sidepull name is absent. A failed checksum, download or required
attestation stops the install. The signing identity depends on the tag
and repository, independently of the asset name.

Upgrading just the CLI keeps the old worker process name. To see Sidepull
in process monitors, [build a worker](../README.md#build-details) or fetch
a release with the new names into a fresh directory. For example, with
the CLI from that release, run the following from your checkout.

```sh
sidepull worker fetch --output build/sidepull-v1
sidepull bundle verify --directory build/sidepull-v1
sidepull serve --manifest build/sidepull-v1/build.json --model-path "$MODEL"
```

For snapshots use `worker fetch --kind snapshot-worker` and pass the new
`build.json` to `--snapshot-manifest`. Omit `--worker` and `--snapshot-worker`
to use each manifest's executable. If you set either explicitly, it must
point to the recorded file. `bundle verify` reports that file in
`executable`. `bundle info --flavor <flavor>` describes new builds, even
when given an older version number. Leave old bundles and their hashes intact.
See [ADR 0028](adr/0028-sidepull-worker-names.md).

## Checksum-pinned source installs

The repository move changed the top-level directory inside GitHub's
generated source archives. A client may reject a fresh install or repair
even though the commit and release tag are unchanged.

For Inspan's v0.6.1 pin, use the [preserved v0.6.1 source archive](https://github.com/OttoOps/sidepull/releases/download/v0.6.1/sidepull-source-0.6.1.tar.gz).
Its SHA-256 is `aae687c58ec60b61a36110a9e46da082546b474a4d4a3dd9397401b60756c651`.
This additional asset preserves the original archive root and predates the
new packaging workflow. The original v0.6.1 checksum file does not list it.
[Inspan issue 1476](https://github.com/OttoOps/inspan/issues/1476) tracks the
URL change. Older binaries using the generated URL still need an update.

Future releases include `sidepull-source-<version>.tar.gz` in the signed
release assets and list its digest in `SHA256SUMS`. Pin the release asset
and verify its digest before extracting it. See [ADR 0019](adr/0019-sidepull-compatibility.md).
