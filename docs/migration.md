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
| Python distribution | `sidepull` from this checkout | Old modules remain in `unridden` |
| CLI | `sidepull-api`, `sidepull-semif`, `sidepull-gateway` | `unridden-api`, `unridden-semif` and `python -m unridden.harness` still work |
| Rust crate | `sidepull` | Tags through v0.7.0 contain `unridden` |
| Rust server | `sidepull-server` | `unridden-server` remains a binary target and an alias in new archives |
| CUDA container | `ghcr.io/ottoops/sidepull` starting with the next release | The same image also gets the previous `ghcr.io/ottoops/unridden` tags |
| Public replay | [ottoops.com/sidepull](https://ottoops.com/sidepull/) | Update bookmarks separately from Git remotes |

Run `uv sync` from the updated checkout or install it into a fresh virtual
environment. Avoid installing the two distributions together since they
own overlapping files. Check the install with `sidepull-api --help`.
New applications can use `from sidepull import ApiConfig, create_app`.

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
HTTP routes and schemas, snapshot protocols, prompt versions, worker
executables and bundle names are unchanged. Leave existing service units,
socket paths, log destinations and model caches in place. The container
accepts `SIDEPULL_MODEL` and falls back to `UNRIDDEN_MODEL`.

The worker installer downloads from OttoOps/sidepull. Official v0.6.0,
v0.6.1 and v0.7.0 workers carry the original OttoOps/unridden signing
identity. An installation that restricts access to that identity may fail
with `--require-attestation`. Keep strict verification enabled and use a
GitHub CLI installation able to verify the original identity.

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
