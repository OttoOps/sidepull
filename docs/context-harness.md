# Sidepull application gateway

Send state and typed questions to one API. By default, the gateway captures the
state before the questions, reuses that context on later requests, and manages
expiry, invalidation, and recovery. Applications do not create snapshot handles.

The gateway loads no model. It calls a `/v2` snapshot service, which owns
inference, immutable branches, restore, and the memory budget.
[ADR 0010](adr/0010-explicit-context-harness.md) explains the division.
[Deployment](gateway-deployment.md) covers binary installation, sample systemd
units, local TCP, optional Unix sockets, remote HTTPS, and rollback.

**Model scope:** For standard `/v1/decisions` without `/v2` snapshots,
**Muse Glimmer 1.5 30B** is the primary recommended model (served directly via
`sidepull serve` or `sidepull-server`, with Rust prepared-question rubric reuse
when applicable; see [README.md](../README.md#quick-start) and
[Muse Glimmer results](results/muse-glimmer.md)). This application gateway sits
in front of a `/v2` snapshot backend, which is qualified for **Gemma 4 models
only** (`split18-30-v1` on Gemma 4 26B-A4B at checkpoint 30, and `full-v1` on
Gemma 4 E4B at checkpoint 42 via [the E4B guide](e4b-snapshots.md)).

## Running the Rust gateway and backend

The operational CLI is `sidepull` built with `--features server,cli` (for
example `cargo build --profile dist --locked --features server,cli --bin sidepull`
or `cargo install --path . --locked --features server,cli --bin sidepull`).
Published release archives through `v0.8.0` predate `70e98ca` (PR #110) and
include only `sidepull-server`; the full `sidepull` binary is packaged in
`sidepull-server-<version>-<target>.tar.gz` starting with the first release cut
after `70e98ca` (see [gateway-deployment.md](gateway-deployment.md)).

Start the Gemma 4 `/v2` snapshot backend and the standalone gateway in two
terminals:

```bash
# Terminal 1: Gemma 4 /v2 snapshot backend (run from repository root, or pass absolute paths)
sidepull serve --gpu --snapshots --no-v1 --port 8091

# Terminal 2: standalone application gateway over local TCP (default policy: auto)
sidepull gateway --backend-url http://127.0.0.1:8091 --port 8092 --snapshot-policy auto
```

For development beside an existing gateway on a separate port, or over a local
Unix socket (replacing `--backend-url` with the mutually exclusive
`--backend-uds` flag):

```bash
# Separate development front port over TCP:
sidepull gateway --backend-url http://127.0.0.1:8091 --port 8093

# Paired with a Unix-socket backend (absolute path required):
sidepull gateway --backend-uds /run/user/1000/unridden-backend/api.sock --port 8092 --snapshot-policy auto
```

**Working-directory behavior for relative paths:**

- `sidepull gateway` loads no model and has no relative file defaults
  (`--backend-uds` must be an absolute path when used).
- `sidepull serve` resolves its defaults relative to the current working
  directory (`--manifest build/api-worker/build.json`,
  `--model-path models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf`,
  `--snapshot-manifest build/api-snapshot-worker/build.json`,
  `--snapshot-store-dir build/snapshots`). When running `sidepull serve` outside
  a repository checkout (for example from an extracted release archive), pass
  explicit absolute paths to `--model-path`, `--snapshot-manifest`, and
  `--snapshot-store-dir` (plus `--snapshot-worker` if outside the manifest
  directory).

Sample user systemd units live in
`scripts/unridden/systemd/localai-unridden-gateway.service` and
`scripts/unridden/systemd/90-private-backend.conf`; they are not installed
automatically on a host. See [gateway-deployment.md](gateway-deployment.md)
before installing or starting user units.

The Rust gateway exposes only `GET /health`, `GET /v1/models`,
`POST /v1/contexts`, `GET /v1/contexts/{context_id}`,
`DELETE /v1/contexts/{context_id}`, and `POST /v1/decisions` (with
`Cache-Control: no-store` on every response). `/health` checks upstream health
and the snapshot profile; `/v1/models` advertises the profile, limits, and
policy. Unlike the Python FastAPI rollback gateway, the Rust gateway does not
serve a `/docs` UI.

## Ordinary integration

Use a persistent HTTP client, as you normally would for connection reuse. Its
cookie jar carries the private context scope automatically:

```python
import httpx

state = "A customer was charged twice for one order."
questions = {"billing": {"type": "noul", "instructions": "Is this a billing issue?"}}
with httpx.Client(base_url="http://127.0.0.1:8092", timeout=180) as client:
    for question_set in (questions, questions):
        response = client.post(
            "/v1/decisions",
            json={"state": state, "questions": question_set},
        )
        response.raise_for_status()
        print(response.json()["answers"])
```

Changing the questions keeps the stable parent. Changing the state captures a
new parent and releases the previous one. Optional top-level `instructions`
are invariant instructions and are part of the parent identity. Per-question
instructions belong in `questions`. No warm-up question, answer, sibling
question, cookie, or gateway diagnostic enters the captured state.

## What automatic policy decides

- Each independent cookie jar has its own unguessable capability scope and one
  latest stable context. Identical state is never matched across scopes.
- The first request captures; subsequent requests with the same canonical state,
  invariant instructions, and advertised backend profile resume the same parent.
  JSON object key order is immaterial; array order and string contents matter.
- Changed input or advertised profile replaces the parent. Idle expiry, front
  restart, or capacity eviction causes a fresh capture on the next request.
- A definitive native `snapshot_not_found` response triggers one recapture only
  before any question batch completes. Loss partway through a larger bundle is
  an explicit incomplete-request error; earlier work is not replayed. Ambiguous
  transport errors, timeouts, and failed inference are never automatically
  replayed.
- The default fixed TTL is ten minutes, measured from capture admission. Access
  does not extend it. `--automatic-ttl` accepts one second through one day
  (`1` to `86400`).
- There are at most 64 context records by default (`--max-contexts`), including
  cleanup debt. Automatic creation may evict the least recently used automatic
  context. Manual contexts are not selected by this eviction policy.
- Expiry cleanup runs independently of traffic, every five seconds, and during
  capture. Failed deletion remains bounded and is retried. Native TTL provides
  a further bound; the native store removes expired entries during store work.

Use one client/cookie jar per intended privacy and reuse scope. Sharing a client
across unrelated users also shares its latest-context scope. A client that does
not retain cookies still works, but captures on every request. Cookie loss and
interleaved changing states affect performance, not which state is evaluated.
For several simultaneously reusable contexts, use separate clients or manual
contexts. There is no global answer cache.

The cookie (`unridden_context`) is `HttpOnly`, `SameSite=Strict`, limited to
`/v1`, and `Secure` only when the request URI scheme seen by the gateway is
`https`. Because the standalone listener speaks plain HTTP over TCP and does
not interpret forwarded scheme headers such as `X-Forwarded-Proto`, a
TLS-terminating ingress proxy must enforce the `Secure` attribute on the cookie
itself unless the gateway receives an HTTPS URI scheme. Its remaining lifetime
follows the original fixed expiry. This is a local capability mechanism, not
user authentication. Treat cookies and manual handles as private. Access
logging is disabled by the gateway.

Automatic policy does not infer which *part* of arbitrary state is invariant,
predict future requests, rewrite questions, switch models, or silently use
ordinary inference. Both automatic and manual modes use snapshots. There is no
no-snapshots mode.

## One call, backend limits handled internally

One or a few questions remain the ordinary integration. The ceiling is **64
independent questions**, within the 1 MiB body limit. This provides bounded
headroom for the verified Tetris Score caller's up to 34 placement questions
(`sidepull play-tetris --agent score --api gateway --url http://127.0.0.1:8092`); the largest
inspected use-case-suite bundle has 13 and hello has three. There is no
demonstrated need for 256 questions, and the initially chosen ceiling was
reduced. This is not a bulk-performance feature or parallel model evaluation.
The gateway discovers the native per-call limit (currently 32), splits
internally, and returns one complete keyed answer bundle. Every question still
sees only its own question and the same immutable parent. Choice, Noul, and
Score semantics are unchanged; oversized Choice alternatives are not converted
into a tournament or given fabricated global probabilities.

Brief contention is handled behind the API. At most 16 requests wait for the
single active operation, for up to five seconds each. Recognized native busy
refusals are retried with bounded backoff, at most twenty attempts and five
seconds per upstream operation. Unknown refusals, timeouts, and network failures
are not replayed. The admitted operation has a 180-second total budget by
default, covering all its batches, discovery, capture, and retries. Queue time
is additional; bounded cleanup may finish after cancellation.

Advanced deployment settings on `sidepull gateway` are `--max-waiting`,
`--queue-timeout`, `--backend-busy-timeout`, and `--request-timeout` (plus
`--max-contexts` and `--automatic-ttl`). Zero wait/retry budgets request
immediate refusal. Queue overflow or exhausted wait returns 429. These are
generic resource limits, independent of automatic versus manual snapshot policy.

Clients do not implement native-sized batching or busy-retry loops. All answers
are returned together; if a later batch fails, the API returns an error rather
than a partial success. Earlier native work may have run, so this is response
atomicity, not rollback of computation. No completed batch is automatically
replayed after parent loss, and no success counter is incremented for an
incomplete bundle.

For interactive questions arriving over time, send ordinary calls using the
same persistent client. Automatic context reuse already applies. Answer streaming
is not implemented; the current default favors a simple complete response.
[Streaming assessment](adr/0010-explicit-context-harness.md#batching-and-streaming)
explains the possible future tradeoff.

## Advanced manual control

Manual contexts are available even when automatic policy is the default. The
developer chooses exactly what and when to capture, which parent to resume,
and when to release it:

```python
import httpx

with httpx.Client(base_url="http://127.0.0.1:8092", timeout=180) as client:
    created = client.post(
        "/v1/contexts",
        json={"state": "A customer was charged twice.", "ttl_seconds": 600},
    )
    created.raise_for_status()
    handle = created.json()["context_id"]
    try:
        result = client.post(
            "/v1/decisions",
            json={
                "context_id": handle,
                "questions": {
                    "billing": {
                        "type": "noul",
                        "instructions": "Is this a billing issue?",
                    }
                },
            },
        )
        result.raise_for_status()
        print(result.json()["answers"])
    finally:
        client.delete(f"/v1/contexts/{handle}").raise_for_status()
```

To require explicit control across a deployment, start `sidepull gateway` with
`--snapshot-policy manual`. Ordinary state-and-questions calls then return
`manual_context_required`; create/resume/release operations remain available.
This disables automatic policy decisions, not snapshot functionality.

| Operation | Meaning |
| --- | --- |
| `POST /v1/decisions` with `state`, `questions` | Automatic lifecycle, default policy. |
| `POST /v1/contexts` | Explicit capture of state, optional invariant instructions, and TTL; returns 201 and a fresh handle. |
| `POST /v1/decisions` with `context_id`, `questions` | Branch from that immutable manual parent. |
| `GET /v1/contexts/{context_id}` | Metadata and successful request count, never the original state. |
| `DELETE /v1/contexts/{context_id}` | Revoke the capability and delete its backend snapshot. |

Manual handles have fixed TTLs and do not survive front restart. Lost or expired
manual contexts produce a distinct error; the developer recreates them.
No automatic recapture is performed for a manual decision. Each create is
independent even for identical state.

## Responses, timing and failure

Successful responses preserve native `model`, `answers`, `usage`, and
`snapshot_usage`, with `context_usage` and `timing` for diagnostics. The happy
path needs only `answers`. Automatic responses omit the manual context handle.

- `context_usage.cache`: `hit` or `miss`.
- `capture_reason`: first scope, expired/evicted scope, changed input/profile,
  same stable context, or definitive backend loss.
- `capture_ms_this_request`: capture HTTP time paid now; zero on a warm hit.
- `capture_ms`: initial backend capture cost of the current parent.
- `successful_decisions`: completed request count, including multi-question
  requests. `amortized_capture_ms` divides setup cost by that count; it does
  not claim time saved.
- `execution`: successful native `decision_batches` and recognized `busy_retries`.
- `timing`: server orchestration, backend HTTP, local work, `queue_ms`, and
  `backoff_ms`. Orchestration includes waiting; local work excludes it. These
  timings exclude HTTP request parsing, response serialization/transmission,
  and client network time. Native restore/inference and token/byte totals are
  summed across successful batches under `snapshot_usage`; suffix tokens remain
  keyed by the original question IDs.

One mutation or decision runs at a time with the bounded waiting policy above.
Request bodies are capped at 1 MiB and each decoded upstream response at 4 MiB.
The native memory budget may evict snapshots before front TTL or capacity is
reached. The limits do not promise room for 64 maximal contexts.

| Failure | Behavior |
| --- | --- |
| 404 `context_not_found`, 410 `context_expired` / `context_lost` | Manual context must be recreated explicitly. Automatic mode handles a missing scope and one definitive lost-snapshot recovery. |
| 429 `busy` / `backend_busy` | Capacity or the internal wait/retry budget was exhausted. Surface the failure or schedule a later application attempt; no client retry loop is required. |
| 503 `backend_unavailable`, 504 `backend_timeout` / `request_timeout` | No automatic replay; inspect health. An ambiguous connection/timeout is marked non-retryable automatically. |
| 410 `context_lost_after_progress` | A later batch lost its parent. No partial bundle is returned and earlier work is not replayed. |
| 507 capacity error | Release manual contexts, let cleanup finish, or reassess memory/capacity. |
| 422 validation or `backend_rejected` | Correct input or reduce it to fit model limits. |
| 502 backend/protocol error | Inspect service logs; raw upstream content is not returned. |

Error responses use `error.code`, `error.message`, `error.retryable`.
Responses carry `Cache-Control: no-store`. Failed first decisions release their
unclaimed capture where possible; cleanup debt still consumes bounded capacity.

## Honest boundaries

The gateway retains metadata after capture, not original state or answers.
Automatic requests send state again, allowing recapture without a retained
prompt store. Input identity covers backend origin/transport, model alias,
profile, prompt version, and checkpoint. The backend does not yet advertise
exact weights/runtime hashes: changing weights behind an identical
advertisement cannot be detected. Pin deployment versions for reproducible use.

Snapshot inference is qualified for Gemma 4 models only and can differ
numerically from ordinary `/v1` inference (for standard `/v1` workloads without
snapshots, use Muse Glimmer 1.5 30B directly). A snapshot-only backend
(`--snapshots --no-v1`) avoids loading a second model instance. The gateway
accepts the ordinary `/v1/decisions` request shape, but is not a transparent
proxy for every native endpoint; raw `/v2/snapshots`, `/v2/state-evaluations`,
vectors, and `/v2/rider` are excluded.

For capture cost C, warm cost R, and fresh ordinary cost F, reuse would pay back
when F > R and N > C / (F - R). The gateway does not know future N or a matched
ordinary baseline. It therefore makes no invented break-even promise. Automatic
first capture is a lifecycle policy for this snapshot API; repeated stable
requests amortize setup. Changing state every request still pays setup.

This version supports a single front process, ephemeral scopes, and local
capabilities. Shared production use needs authenticated TLS ingress, exact
backend identity, an operational capacity policy, and a reviewed shared registry
if multiple front workers or seamless restarts are needed. Gemma 4 E4B
`full-v1` checkpoint discovery is supported, and [the E4B guide](e4b-snapshots.md)
covers the snapshot bundle that serves it.

## Verification and benchmarking

Use the Rust `sidepull` CLI (built with `--features server,cli`) for offline
tests, live gateway validation, and matched overhead benchmarks:

```bash
# Offline CPU-only gateway and validator tests (no model or GPU required):
cargo test --locked --features server,cli --test harness --test validate

# Live automatic cookie-scoped capture, reuse, isolation, recovery, and 34-question batching:
sidepull validate harness-automatic \
  --front http://127.0.0.1:8092 --backend http://127.0.0.1:8091 \
  --output outputs/harness-check/automatic-live-check.json

# Live manual lifecycle and paired HTTP/UDS hop validation:
sidepull validate harness \
  --front http://127.0.0.1:8092 --backend http://127.0.0.1:8091 \
  --pairs 12 --output outputs/harness-check/manual-latest.json

# Matched gateway-vs-direct latency benchmark (--mode automatic or --mode manual):
sidepull bench harness \
  --front http://127.0.0.1:8092 --backend http://127.0.0.1:8091 \
  --mode automatic --output outputs/harness-check/tcp-automatic-matched.json
```

All three live commands accept `--backend-uds /abs/path/to/api.sock` when the
`/v2` backend serves a private Unix socket, and `sidepull validate harness-automatic`
supports configurable `--front` and `--backend` origins (cleaning up its owned
contexts on exit).

**Running validators or benchmarks outside a repository checkout:**
`sidepull validate harness`, `sidepull validate harness-automatic`, and
`sidepull bench harness` default `--hello` to `unridden/examples/hello.json`
(`bench harness` also defaults `--guardrail-suite` to
`unridden/examples/usecases/guardrail-policy-gates.json`, and
`validate harness-automatic` defaults `--output` to
`outputs/harness-check/automatic-live-check.json`). Invoking them from an
extracted release archive directory outside a checkout without explicit fixture
paths currently exits with code `2` (`cannot read unridden/examples/hello.json`).
Until clean-install example packaging lands, either run from the repository
root or pass explicit fixture and output paths:

```bash
sidepull validate harness-automatic \
  --front http://127.0.0.1:8092 --backend http://127.0.0.1:8091 \
  --hello /path/to/sidepull/unridden/examples/hello.json \
  --output ./automatic-live-check.json

sidepull validate harness \
  --front http://127.0.0.1:8092 --backend http://127.0.0.1:8091 \
  --hello /path/to/sidepull/unridden/examples/hello.json \
  --pairs 12 --output ./manual-latest.json

sidepull bench harness \
  --front http://127.0.0.1:8092 --backend http://127.0.0.1:8091 \
  --hello /path/to/sidepull/unridden/examples/hello.json \
  --guardrail-suite /path/to/sidepull/unridden/examples/usecases/guardrail-policy-gates.json \
  --mode automatic --output ./tcp-automatic-matched.json
```

## Rollback and Python fallback

To revert automatic capture without removing the gateway, start
`sidepull gateway` with `--snapshot-policy manual`. To bypass the gateway
entirely on a TCP deployment, stop the gateway and call the `/v2` backend
directly (see [gateway-deployment.md](gateway-deployment.md) for systemd unit
rollback).

During Phase 7b, the Python gateway, backend, and validation scripts remain
available as a fallback from the repository root (matching `# Python rollback:`
in `scripts/unridden/systemd/`):

```bash
# Python backend and gateway fallback:
.venv/bin/python -m unridden.api.cli serve --gpu --snapshots --no-v1 --port 8091
.venv/bin/python -m unridden.harness \
  --backend-url http://127.0.0.1:8091 --port 8092 --snapshot-policy auto
# (.venv/bin/sidepull-gateway exposes the same flags as python -m unridden.harness)

# Python unit tests, validators, and benchmark fallback:
.venv/bin/python -m pytest -q
.venv/bin/python scripts/unridden/validate_harness_automatic.py
.venv/bin/python scripts/unridden/validate_harness.py \
  --front http://127.0.0.1:8092 --backend http://127.0.0.1:8091 \
  --output outputs/harness-check/manual-latest.json
.venv/bin/python scripts/unridden/bench_harness.py --mode automatic \
  --output outputs/harness-check/tcp-automatic-matched.json
```

Note that the Python `validate_harness_automatic.py` script targets the default
localhost ports (`127.0.0.1:8092` and `127.0.0.1:8091`) directly, whereas
`sidepull validate harness-automatic` accepts `--front`, `--backend`, and
`--backend-uds`.

## Historical measurements (Gemma 4 snapshots only)

See [measured results](results/context-harness.md) for the September 27, 2026
gateway latency and transport report. Those measurements were collected on
**Gemma 4 26B-A4B (`split18-30-v1`, checkpoint 30)** on an RTX 5090 using the
Python FastAPI/uvicorn gateway:

- Automatic TCP paired median overhead was **3.354 ms** on the 1-question hello
  case and **4.274 ms** (~0.82% of the 520.9 ms direct median) on the
  13-question guardrail case.
- Earlier manual TCP vs. Unix-socket comparisons showed no material latency
  advantage from switching local TCP to a Unix socket.

These are historical Gemma 4 snapshot measurements on the Python gateway, not
live benchmarks of the Rust gateway or of Muse Glimmer `/v1` inference.
