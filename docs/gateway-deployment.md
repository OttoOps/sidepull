# Application gateway deployment

Applications use the gateway; it sends only the intended stable context and
typed question branches to a `/v2` snapshot model service. The
[caller guide](context-harness.md) shows automatic integration, advanced manual
control, and validation commands.

For standard `/v1/decisions` workloads without `/v2` snapshots, **Muse Glimmer
1.5 30B** is the primary recommended model (served directly via `sidepull serve`
or `sidepull-server`; see [README.md](../README.md#quick-start) and
[Muse Glimmer results](results/muse-glimmer.md)). The `/v2` snapshot backend
and this application gateway are qualified for **Gemma 4 models only**
(`split18-30-v1` on Gemma 4 26B-A4B at checkpoint 30, and `full-v1` on Gemma 4
E4B at checkpoint 42 via [e4b-snapshots.md](e4b-snapshots.md)).

## Binary installation and version availability

The standalone context gateway (`sidepull gateway`), model server
(`sidepull serve`), and operational harness tools (`sidepull validate`,
`sidepull bench`) live in the full `sidepull` binary compiled with
`--features server,cli`. The lean `--features cli` build omits `serve`,
`gateway`, `validate`, `bench harness`, and `play-tetris`, and the standalone
`sidepull-server` / `unridden-server` binaries only run the model server.

**Versioned release archive availability:** Published release archives through
`v0.8.0` predate `70e98ca` (PR #110) and package only `sidepull-server` (with
the `unridden-server` symlink) inside `sidepull-server-<version>-<target>.tar.gz`.
The full `sidepull` binary (`--features server,cli`) is packaged alongside
`sidepull-server` inside `sidepull-server-<version>-<target>.tar.gz` starting
with the first release cut after `70e98ca`. Until you are using a release cut
after `70e98ca`, build `sidepull` from source with Rust 1.95+:

```bash
# Option 1: build from source with the release/dist profile and install to ~/.cargo/bin
cargo build --profile dist --locked --features server,cli --bin sidepull
install -m 0755 target/dist/sidepull "$HOME/.cargo/bin/sidepull"

# Or install directly via cargo install (also places sidepull in ~/.cargo/bin)
cargo install --path . --locked --features server,cli --bin sidepull
```

```bash
# Option 2: extract from a release archive cut after 70e98ca (PR #110)
# Use -p when unpacking verified artifacts under a private umask for a different service UID
# so the archive's 0755/0644 modes are preserved.
tar -xzpf sidepull-server-<version>-<target>.tar.gz
install -m 0755 sidepull-server-<version>-<target>/sidepull "$HOME/.local/bin/sidepull"
```

The repository sample units under `scripts/unridden/systemd/` invoke
`%h/.cargo/bin/sidepull` by default. If you extract `sidepull` to
`%h/.local/bin/sidepull` (or another directory), update `ExecStart=` in your
installed user unit or drop-in to match.

## Sample systemd units vs. live host state

The repository checks in two sample user systemd unit files:

- `scripts/unridden/systemd/localai-unridden-gateway.service` - front gateway
  unit (`127.0.0.1:8092`, automatic snapshot policy, loads no model).
- `scripts/unridden/systemd/90-private-backend.conf` - optional drop-in override
  for `localai-unridden-snapshots.service` switching the `/v2` snapshot backend
  from TCP to a private Unix socket (`%t/unridden-backend/api.sock`).

Building `sidepull`, updating repository docs or sample units, or importing the
Python package does **not** install, enable, modify, or restart live user units
under `~/.config/systemd/user/`. Live host units remain under operator control;
inspect `systemctl --user status` and review checkout, binary, and backend unit
paths before installing or modifying any unit on a host.

Documented two-service topology when both user units are installed:

| Service unit | Listener and purpose |
| --- | --- |
| `localai-unridden-gateway.service` | `127.0.0.1:8092`, recommended application gateway (`sidepull gateway --backend-url http://127.0.0.1:8091 --port 8092 --snapshot-policy auto`). Loads no model. |
| `localai-unridden-snapshots.service` | `127.0.0.1:8091` (TCP default) or `%t/unridden-backend/api.sock` (with `90-private-backend.conf`), Gemma 4 `/v2` snapshot-only backend (`sidepull serve --gpu --snapshots --no-v1 ...`). |

Both units are intended for on-demand activation (disabled at boot unless an
operator enables them explicitly). `localai-unridden-gateway.service` declares
`Requires=`, `After=`, and `PartOf=localai-unridden-snapshots.service`, so
starting the gateway starts its backend dependency.

After installing or updating units in `~/.config/systemd/user/` and running
`systemctl --user daemon-reload`:

```bash
systemctl --user start localai-unridden-gateway.service
systemctl --user status localai-unridden-gateway.service
curl --fail http://127.0.0.1:8092/health
curl --fail http://127.0.0.1:8091/health
```

`sidepull gateway` binds only to loopback (`--host 127.0.0.1` by default, or
`::1`), disables access logs, and runs in a single process. Loopback TCP
binding limits exposure to same-host processes; it does not prevent other local
processes from reaching the backend directly. For access from other machines,
place authenticated TLS ingress in front of the gateway and expose only that
ingress.

## Working directory and relative paths

`scripts/unridden/systemd/localai-unridden-gateway.service` sets
`WorkingDirectory=%h/src/ottomation/unridden` (adjust this to your local
checkout path). Path resolution differs by subcommand:

- **`sidepull gateway`**: loads no model and has no relative file defaults.
  When using `--backend-uds`, the socket path must be absolute.
- **`sidepull serve`**: resolves default asset paths relative to the current
  working directory (`WorkingDirectory=` under systemd):
  - `--manifest`: `build/api-worker/build.json`
  - `--model-path`: `models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf`
  - `--snapshot-manifest`: `build/api-snapshot-worker/build.json`
  - `--snapshot-store-dir`: `build/snapshots`
  - `--snapshot-profile`: `split18-30-v1` (pass `--snapshot-profile full-v1`
    with an E4B model and separate `--snapshot-store-dir` for E4B)
  When running `sidepull serve` outside a repository checkout (for example from
  an extracted release archive without a checkout `WorkingDirectory=`), pass
  explicit absolute paths to `--model-path`, `--snapshot-manifest`, and
  `--snapshot-store-dir` (plus `--snapshot-worker` if the worker binary sits
  outside the manifest's bundle directory).
- **`sidepull validate harness`, `sidepull validate harness-automatic`, and
  `sidepull bench harness`**: default `--hello` to
  `unridden/examples/hello.json` (`bench harness` also defaults
  `--guardrail-suite` to
  `unridden/examples/usecases/guardrail-policy-gates.json`, and
  `validate harness-automatic` defaults `--output` to
  `outputs/harness-check/automatic-live-check.json`). Running those commands
  from an extracted archive directory outside a checkout without explicit
  fixture paths exits with code 2 (`cannot read unridden/examples/hello.json`).
  Either run them from the repository root or pass explicit `--hello` (and
  `--guardrail-suite` / `--output`) paths.

## Select backend transport

The application API stays identical across all compatible `/v2` snapshot
backends:

```bash
# Snapshot-only Gemma 4 backend over local TCP (from repo root, or with explicit absolute paths):
sidepull serve --gpu --snapshots --no-v1 --port 8091

# Snapshot-only Gemma 4 backend over a private local Unix socket
# (create the 0700 directory first when running without the systemd drop-in;
# `sidepull serve --uds` does not create parent directories):
install -d -m 0700 "${XDG_RUNTIME_DIR:?}/unridden-backend"
sidepull serve --gpu --snapshots --no-v1 --uds "${XDG_RUNTIME_DIR}/unridden-backend/api.sock"
```

```bash
# Default local TCP backend (matches localai-unridden-gateway.service):
sidepull gateway \
  --backend-url http://127.0.0.1:8091 --port 8092 --snapshot-policy auto

# Separate development gateway port against the same local TCP backend:
sidepull gateway \
  --backend-url http://127.0.0.1:8091 --port 8093

# Compatible remote Sidepull snapshot backend over HTTPS:
sidepull gateway \
  --backend-url https://model-service.example --port 8093

# Optional local Unix socket (replaces --backend-url; flags are mutually exclusive):
sidepull gateway \
  --backend-uds "${XDG_RUNTIME_DIR:?}/unridden-backend/api.sock" --port 8092 --snapshot-policy auto
```

HTTP(S) targets the Sidepull `/v2` snapshot contract, not arbitrary cloud
provider APIs. TLS verification is enabled; environment proxy settings,
redirects, and URL-embedded credentials are rejected. Remote authentication
headers are not implemented in this pass.

| Internal path | Tradeoff |
| --- | --- |
| HTTP(S) over TCP | Local or remote, reuses the base TCP backend unit. Default local configuration. |
| HTTP over a Unix socket | Removes the backend TCP listener and restricts access via `0700` runtime directory permissions. Keeps HTTP serialization and tested snapshot machinery. Optional. |
| In-process embedded gateway (`sidepull serve --snapshots --no-v1 --gateway`) | Avoids the local HTTP hop, but couples front and backend lifetimes and store/recovery ownership. Separate `sidepull gateway` keeps lifetimes decoupled. |

## Optional Unix-socket configuration

`sidepull serve` accepts `--uds`; default `--host` / `--port` TCP mode remains
supported. `scripts/unridden/systemd/90-private-backend.conf` is an optional,
uninstalled sample drop-in that preserves the GPU snapshot-only flags and binds
a Unix socket inside `RuntimeDirectory=unridden-backend` with
`RuntimeDirectoryMode=0700` and `UMask=0077`:

```ini
ExecStart=%h/.cargo/bin/sidepull serve --gpu --snapshots --no-v1 --uds %t/unridden-backend/api.sock
```

When pairing `90-private-backend.conf` with `localai-unridden-gateway.service`,
replace `--backend-url http://127.0.0.1:8091` in the gateway's `ExecStart=`
with `--backend-uds %t/unridden-backend/api.sock`. Do not pass both flags;
`--backend-url` and `--backend-uds` are mutually exclusive and `sidepull gateway`
exits with an argument error if both are provided.

To adopt the drop-in on a host later:

1. Save the existing unit configuration and inspect any local consumers that
   currently call `127.0.0.1:8091` directly.
2. Install only `90-private-backend.conf` under
   `~/.config/systemd/user/localai-unridden-snapshots.service.d/`, run
   `systemctl --user daemon-reload`, and restart
   `localai-unridden-snapshots.service`.
3. Verify socket health (`curl --unix-socket "$XDG_RUNTIME_DIR/unridden-backend/api.sock" --fail http://localhost/health`), check directory permissions (`0700`), and verify the old TCP listener is gone. Same-user processes and root can still reach the socket.
4. Update `localai-unridden-gateway.service` to use `--backend-uds %t/unridden-backend/api.sock` instead of `--backend-url`, reload systemd, and restart the gateway.

To undo the Unix-socket transition, remove only `90-private-backend.conf`,
run `systemctl --user daemon-reload`, restart
`localai-unridden-snapshots.service`, verify `http://127.0.0.1:8091/health`, and
restore `--backend-url http://127.0.0.1:8091` on the gateway unit. Do not delete
the base unit or unrelated drop-ins.

## Manual policy and rollback

Automatic policy (`--snapshot-policy auto`) is the default. Pass
`--snapshot-policy manual` to `sidepull gateway` when callers must explicitly
create, resume, and release contexts. Manual context endpoints work under either
setting; neither setting disables snapshots.

### Stop the gateway (TCP deployment rollback)

For a TCP deployment, rollback to direct `/v2` backend access is stopping the
gateway:

```bash
systemctl --user stop localai-unridden-gateway.service
curl --fail http://127.0.0.1:8091/health
```

Stopping the gateway leaves the backend running on its TCP endpoint. To remove
an installed front unit completely, delete only
`localai-unridden-gateway.service` from `~/.config/systemd/user/` and run
`systemctl --user daemon-reload`.

### Python `.venv` rollback

During Phase 7b, the Python implementation remains installed as a reversible
rollback path matching the `# Python rollback:` lines in
`scripts/unridden/systemd/`:

```ini
# Gateway unit rollback (scripts/unridden/systemd/localai-unridden-gateway.service):
ExecStart=%h/src/ottomation/unridden/.venv/bin/python -m unridden.harness --backend-url http://127.0.0.1:8091 --port 8092 --snapshot-policy auto

# Private UDS backend drop-in rollback (scripts/unridden/systemd/90-private-backend.conf):
ExecStart=%h/src/ottomation/unridden/.venv/bin/python -m unridden.api.cli serve --gpu --snapshots --no-v1 --uds %t/unridden-backend/api.sock
```

For manual CLI fallback from the repository root, `.venv/bin/python -m unridden.harness ...` (or `.venv/bin/sidepull-gateway ...`) and `.venv/bin/python -m unridden.api.cli serve ...` accept the same transport and policy flags (replacing `--backend-url` with `--backend-uds` when paired with the UDS drop-in). After switching `ExecStart=` in any installed unit, run `systemctl --user daemon-reload` and restart the unit.

## Historical transport measurements (Gemma 4 snapshots only)

The matched latency comparison in [results/context-harness.md](results/context-harness.md)
is a historical baseline measured on September 27, 2026 against **Gemma 4
26B-A4B (`split18-30-v1`, checkpoint 30)** using the Python FastAPI/uvicorn
gateway implementation:

- Manual warm paired overhead showed no material latency advantage from
  switching local TCP to a Unix socket (simple 1-question median: 2.023 ms TCP
  vs. 2.002 ms socket; complex 13-question median: 3.911 ms TCP vs. 4.632 ms
  socket).
- Automatic TCP warm paired median overhead was 3.354 ms on the 1-question case
  and 4.274 ms (~0.82% of the 520.9 ms direct median) on the 13-question case.

Unix-socket support is retained for deployment isolation rather than claimed
speed. These numbers are historical Gemma 4 snapshot baselines on the Python
gateway, not live measurements of the Rust gateway or of non-Gemma models;
re-measure on your target host with `sidepull bench harness`.

## Migration boundary

Point ordinary snapshot-backed applications at the gateway with the standard
state-and-questions request shape and a persistent cookie-capable client.
Review actual quality and latency: the gateway uses Gemma 4 `/v2` snapshot
inference, which is not numerically identical to ordinary `/v1` inference in
every uncertain case. Existing diagnostic scripts can continue to reach the raw
`/v2` backend when TCP is enabled.

The gateway deliberately excludes raw `/v2/snapshots`, `/v2/state-evaluations`,
vectors, and `/v2/rider`. It does not proxy the complete native API. Contexts
are ephemeral; manual callers handle lost-context errors, and automatic callers
get bounded recapture from their current request. Multiple gateway processes
cannot share the current in-memory registry.

Before claiming an exclusive shared production gateway, inventory callers,
establish authenticated TLS ingress, restrict backend network access, expose and
pin exact backend identity, and qualify concurrency, memory, and lifecycle.
None of those claims follows merely from installing the local gateway service.
