# Sidepull

![Sidepull. Local decisions. Zero generated tokens. A horse turns toward a gold rein.](docs/assets/brand/sidepull.png)

**Sidepull turns a local model into a decision API.** Give it a state and a
set of questions. It returns choices, scores and probabilities by reading
label logits, with zero generated tokens.

[Run Muse Glimmer 1.5](#quick-start) · [Embed in Rust](docs/rust.md) · [HTTP API](native/README.md) · [Gemma 4](#gemma-4-setup) · [Upgrading from Unridden](docs/migration.md)

## Muse Glimmer 1.5 in Inspan

[Inspan](https://github.com/OttoOps/inspan) can use **Muse Glimmer 1.5 30B**
to label activity. Each update brings new text, but the choices stay the same.
With Sidepull's [prepared questions](docs/rust.md#opt-in-to-a-prepared-question),
the Rust application compiles the rubric once. The native worker can reuse
the fixed prefix on later decisions and prefill only the remaining tokens.

On seven hand-written suites, Glimmer NVFP4 answered **1,211 of 1,286**
questions correctly in sequential mode (94.17%) and **1,217** in batched
mode (94.63%).
Median request times were **198.8 ms** and **167.4 ms** on one RTX 5090.
Each run used 241 ordinary requests without a prepared rubric.
[See the measurements and their limits](docs/results/muse-glimmer.md).

## Quick start

Run **Muse Glimmer 1.5 30B** through the standalone Rust CLI (`sidepull`).
The setup uses Git, Rust 1.95+, `curl`, and `sha256sum` (Linux) or `shasum`
(macOS) - no `uv` or Python is needed. Rust handles the worker download and
serves decisions over the native llama.cpp worker. Check the
[platform requirements](#requirements) first.

### Choose a Glimmer file

| Hardware | [Unsloth GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/tree/2dd5a0f81302c37277e463196ef0f0fe71d331ee) | Download | SHA-256 |
| --- | --- | ---: | --- |
| Blackwell CUDA, tested on RTX 5090 | `Muse-Glimmer-1.5-30B-NVFP4.gguf` | 16.36 GB | `5d663ba8062efe86452504283ce17ade96e9696582b7a2e82a712dfb21308a24` |
| Other supported NVIDIA GPUs, Apple Silicon or CPU | `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` | 15.69 GB | `638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa` |

Allow extra memory for the context and compute buffers. For a smaller
download, jump to [Gemma 4 E4B](#gemma-4-setup).

### Start the server

The commands below use NVFP4. For the other file, set `file` to
`Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` before downloading. For CPU use, fetch
with `--flavor cpu` on Linux and omit `--gpu` from the server command.

Each worker defaults to **two CPU inference threads**, even with GPU
offload. Set `--threads N` to change the count. Use `--threads 1` on a
constrained machine.

Benchmarks, research suites and validations that launch a real model
require `--allow-cpu` or `--allow-gpu`. The CLI announces the work on stderr
before hashing the model. See the [upgrade guide](docs/upgrade-comparison.md)
for older releases.

Use a fresh checkout or skip the fetch if the matching worker is installed.
Pass `--require-attestation` to `worker fetch` to fail if GitHub build
attestation cannot be verified; see [worker verification](#worker-verification)
for integrity checks.

```bash
(
  set -eu
  git clone https://github.com/OttoOps/sidepull.git
  cd sidepull
  cargo build --locked --release --features server,cli --bin sidepull
  target/release/sidepull worker fetch --output build/api-worker

  file=Muse-Glimmer-1.5-30B-NVFP4.gguf
  case "$file" in
    Muse-Glimmer-1.5-30B-NVFP4.gguf)
      sha=5d663ba8062efe86452504283ce17ade96e9696582b7a2e82a712dfb21308a24 ;;
    Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf)
      sha=638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa ;;
    *) echo "Unknown Glimmer file: $file" >&2; exit 1 ;;
  esac
  check_sha() {
    if command -v sha256sum >/dev/null 2>&1; then
      printf '%s  %s\n' "$1" "$2" | sha256sum -c -
    else
      printf '%s  %s\n' "$1" "$2" | shasum -a 256 -c -
    fi
  }
  mkdir -p models
  if ! { [ -f "models/$file" ] && check_sha "$sha" "models/$file"; }; then
    url="https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/2dd5a0f81302c37277e463196ef0f0fe71d331ee/$file"
    if curl -fL -o "models/$file.part" "$url" && check_sha "$sha" "models/$file.part"; then
      mv -f "models/$file.part" "models/$file"
    else
      rm -f "models/$file.part"
      echo "Download or SHA-256 verification failed for $file" >&2
      exit 1
    fi
  fi

  target/release/sidepull serve --model-path "models/$file" --model-sha256 "$sha" --gpu
)
```

The worker must support Glimmer's `inkling2` tokenizer. If an older worker
rejects the GGUF, [update the worker](#build-details). Passing
`--model-path` and `--model-sha256` selects and pins the weights. The default
path still points to Gemma 4 26B-A4B for existing installations.

<details>
<summary>Legacy Python CLI (retired after tag <code>v0.9.0</code>)</summary>

Application Python (`sidepull-api`, `pyproject.toml`, and `uv.lock`) was
retired after tag [`v0.9.0`](https://github.com/OttoOps/sidepull/tree/v0.9.0)
([ADR 0021](docs/adr/0021-retire-application-python.md)). If you need the
legacy Python workflow, check out tag `v0.9.0`. If you prefer downloading model
weights with the external third-party `huggingface_hub` CLI (`hf download`)
instead of `curl`, install and run it separately from Sidepull.

</details>

### Ask a question

From another terminal, check the advertised ID and send one request.

```bash
curl -fsS http://127.0.0.1:8090/v1/models
curl -fsS http://127.0.0.1:8090/v1/decisions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "local-muse-glimmer-unridden-v1",
    "state": "Running the integration tests now. Review starts tomorrow.",
    "questions": {
      "activity": {
        "type": "choice",
        "instructions": "Which activity is happening now?",
        "criteria": {"testing": "Running tests", "review": "Reviewing changes"}
      }
    }
  }'
```

Read `answers.activity.choice` for the selected key and
`answers.activity.probabilities` for both weights. Check that
`usage.output_tokens` is zero. The original `unridden` string in the model
ID is intentional. Keep that string in existing clients.

### Reuse a rubric in Rust

For repeated decisions like Inspan's, check `engine.prepared_capability()`,
call `engine.prepare` once, then call `engine.decide_prepared` with each
new state. This requires a sequential Glimmer worker advertising
`rubric-prefix-v1`. The [embedded example](rust/examples/embedded.rs)
falls back to ordinary decisions when preparation is unavailable. The
HTTP request above runs an ordinary decision.

## Why Sidepull?

A sidepull is a bitless bridle. A rider guides the horse with a direct
pull on either rein. The name fits how this API works. You supply the
possible answers, and Sidepull reads the model's preference in one pass.
The Rust library and standalone server share the same decision engine.

## The three question types

Each request contains one state (a string or any JSON value) and up to 32
questions. Question IDs never reach the prompt. Omit `model` to use the
loaded model, or specify its ID from `GET /v1/models`.

```json
{
  "model": "local-muse-glimmer-unridden-v1",
  "state": {"message": "The card was charged twice"},
  "questions": {
    "route": {
      "type": "choice",
      "instructions": "Choose the best route",
      "criteria": {"billing": null, "technical": "A software defect"}
    },
    "severity": {
      "type": "score",
      "instructions": null,
      "criteria": ["low", "medium", "high"]
    },
    "duplicate": {
      "type": "noul",
      "instructions": "The state describes a duplicate charge"
    }
  }
}
```

The response carries one answer per question id. Choice returns the argmax
option and the full distribution. Score returns the zero-based expected value
`sum(i * p_i)`, so label probabilities `[0.2, 0.3, 0.5]` give `1.3`. Noul returns
only `P(true)`. The example below uses illustrative probabilities and token counts.

```json
{
  "model": "local-muse-glimmer-unridden-v1",
  "answers": {
    "route": {
      "type": "choice",
      "choice": "billing",
      "probabilities": {"billing": 0.8, "technical": 0.2},
      "confidence": 0.8
    },
    "severity": {
      "type": "score",
      "score": 1.3,
      "legend": {"0": "low", "1": "medium", "2": "high"},
      "probabilities": {"0": 0.2, "1": 0.3, "2": 0.5},
      "confidence": 0.5
    },
    "duplicate": {"type": "noul", "noul": 0.9}
  },
  "usage": {"input_tokens": 384, "output_tokens": 0}
}
```

Limits: Choice takes 2 to 255 options at the wire boundary and is then rejected
above the backend's validated label capacity (26); Score takes 2 to 10 levels;
Noul needs instructions or a true/false rubric. `output_tokens` is always 0.

### Combine answers in code

Use [evidence policies](docs/evidence.md) with `sidepull run --evidence`
or Rust's `Engine::decide_with_evidence`. Presence stops at the first
qualifying passage. Ranking keeps every score. Guardrails combine six
hazard checks with a caller-owned permission check. You can also replay
saved answers with `sidepull evidence` without loading a model.

Rebuild the worker for early stopping and [reproducible Glimmer prefill](docs/adr/0025-glimmer-prefill.md).
The template date is fixed at `2026-12-21`. Include any date the task
depends on in the state.

## How it works

![A request is compiled into one prompt per question, the worker prefills it and reads the last-position logits at the A, B, C label tokens only, and a softmax over those labels becomes a Choice, Score or Noul answer](docs/images/decision-readout.svg)

Each question is compiled into its own prompt from the state plus that
question's own instructions and criteria, with its options labelled `A`, `B`,
`C` and so on. The worker prefills that prompt and reads the final-position
logits at the validated single-token label ids, then softmaxes over those labels
only. There is no sampler, no answer token, no autoregressive loop. The label
alphabet is A to Z, which caps a question at 26 options, and the default context
is 2048 tokens (`--context`).

A question never sees its siblings, so anything a question depends on must be in
the state or in that question's own instructions. Within one request the text
every question shares (the system instruction and the state) is prefilled once:
the first question prefills its whole prompt, and each later question trims the
context back to the shared prefix and prefills only its own remainder. The split
point is computed from the question's own prompt alone and the prefix is reused
only on exact token equality, so a question is computed identically alone,
reordered, or beside any siblings. Ordinary requests start fresh. A Rust caller can also [prepare a repeated
Glimmer question](docs/rust.md#opt-in-to-a-prepared-question). The
[Gemma gateway](docs/context-harness.md) uses separate snapshot machinery.

Questions are still evaluated one at a time by default; the request is not a
single combined forward pass. See
[docs/adr/0002](docs/adr/0002-share-state-prefix-within-a-request.md)
for why, and for the cost of the alternative. An opt-in worker mode
(`--batched`) does evaluate a request's questions in one batched decode, which
is faster and gives up that sibling independence:
[docs/adr/0004](docs/adr/0004-optional-batched-question-evaluation.md)
and [docs/results/batched-mode.md](docs/results/batched-mode.md).

Sidepull always reads the full depth of the model. An earlier proof of concept
exited at block 18 of 30 with a head trained for one three-class task, and fell
back to a full pass below a confidence threshold. It was set aside for the
general API ([ADR 0001](docs/adr/0001-full-depth-label-readout-in-an-owned-child.md));
the [whitepaper](docs/whitepaper.md) has the numbers.

![Early-exit cascade from the earlier proof of concept, not part of Sidepull: blocks 1 to 18 and a trained head answer when the top probability is at least 0.71, otherwise a full-depth pass reads the label logits](docs/images/early-exit-cascade.svg)

## Requirements

- For Glimmer, use the [hardware and file guide](#choose-a-glimmer-file).
  Gemma 4 E4B has a 5.13 GB download. Gemma 4 26B-A4B needs about 18 GiB
  free at the default 2048-token context.
- Linux on x86_64, glibc 2.39 or newer (Ubuntu 24.04 and later), or macOS 14.0
  or newer on Apple Silicon. WSL2 counts; native Windows, Intel Macs and
  Rosetta do not. The Linux bundles are built on Ubuntu 24.04, so glibc 2.39 is
  the floor for them; a source build only needs a toolchain that can compile
  llama.cpp.
- On a Mac, the model shares unified memory with everything else. With
  `--gpu` at the default 2048-token context, the worker's resident memory was
  about 5.5 GB for E4B and 17.7 GB for 26B-A4B on a 48 GB M4 Pro, so leave
  roughly 6 GiB and 18 GiB free. Those are estimates from one machine, not
  tested minimums
  ([ADR 0013](docs/adr/0013-macos-arm64-metal-worker-bundle.md),
  [results](docs/results/macos-arm64-metal.md)). The `/v2` snapshot worker
  runs on Linux only; a gateway on a Mac needs a snapshot backend on a Linux
  machine.
- For the Rust CLI (`sidepull`) commands in this README: Git and Rust 1.95+
  (plus `curl` and `sha256sum` on Linux or `shasum` on macOS for verified
  GGUF downloads) - no Python or `uv` is needed. Optional external ML download
  helpers such as `huggingface_hub` (`hf download`) are separate third-party
  tools and are not required by Sidepull. A source build also needs CMake, a
  C++ toolchain and, for an NVIDIA GPU, the CUDA toolkit; on a Mac it builds
  with `--metal` instead of `--cuda` and needs no CUDA toolkit.
  Both workers build from the same [upstream llama.cpp revision](docs/adr/0017-current-llama-runtime.md).
  The snapshot build also needs `patch`.
- For the prebuilt `cuda13` bundle, an NVIDIA driver of 580.65 or newer; for
  `cuda12`, 525.60 or newer. The bundle carries its own `libcudart`,
  `libcublas` and `libcublasLt`, so no CUDA toolkit is needed to run it. The
  one system library every Linux bundle needs is OpenMP's `libgomp.so.1`
  (`libgomp1` on Debian and Ubuntu, `libgomp` on Fedora), which a desktop
  install already has and a minimal container may not. The `metal` bundle
  needs nothing outside itself and macOS.
- About 5.13 GB of disk for the E4B GGUF, or 17 GB for 26B-A4B, downloaded
  separately under the model's licence terms. The v0.7.0 worker download is a
  further ~744 MB for `cuda13`, ~901 MB for `cuda12`, and under 6 MB for `cpu`
  or `metal`. Leave additional room for the unpacked runtime.

## Gemma 4 setup

For **Gemma 4 E4B**, use the 5.13 GB GGUF and the matching release worker
through the standalone Rust CLI (`sidepull`) - no Python or `uv` is needed.
See the [matched model comparison](docs/results/gemma4-e4b-vs-26b-usecases.md)
for the measured speed and accuracy tradeoff. These commands run from the
repository root:

```bash
git clone https://github.com/OttoOps/sidepull.git
cd sidepull
```

```bash
# 1. Build the Rust CLI (no-op if already built in the quick start above).
cargo build --locked --release --features server,cli --bin sidepull

# 2. Download a prebuilt worker. Picks metal on an Apple Silicon Mac, and
#    cuda13, cuda12 or cpu from your NVIDIA driver on Linux, and says which;
#    --flavor overrides it. Checks SHA256SUMS and, when gh is installed, build
#    provenance (--require-attestation requires both).
target/release/sidepull worker fetch --output build/api-worker

# 3. Download E4B into models/ (5.13 GB, Apache-2.0, not gated; you can also
#    use the external third-party huggingface_hub CLI `hf download` if installed).
mkdir -p models
curl -fL -o models/gemma-4-E4B-it-UD-Q4_K_XL.gguf \
  https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/gemma-4-E4B-it-UD-Q4_K_XL.gguf

# 4. Answer the bundled hello request.
target/release/sidepull run \
  --model-path models/gemma-4-E4B-it-UD-Q4_K_XL.gguf \
  --input examples/hello.json --output hello-answers.jsonl --gpu
```

For CPU, remove `--gpu` from `run` and `serve`; the worker download chooses a
CPU bundle when no compatible NVIDIA driver is detected. On a Mac, keep
`--gpu`: the `metal` bundle runs on the GPU only with that flag, and without it
the measured E4B requests took about three times as long. If the output file
already exists, choose a new name. The worker download and build commands also
need an output directory that does not already exist.

`hello.json` is a customer message ("I was charged twice for the same order")
with one question of each type: which team should handle it, how urgent it is,
and whether it reports a duplicate charge. `hello-answers.jsonl` contains the
three typed answers and `usage.output_tokens: 0`. Probabilities vary with the
model and build and are not calibrated; see [Limitations](#limitations).

To serve it over HTTP instead:

```bash
target/release/sidepull serve --gpu \
  --model-path models/gemma-4-E4B-it-UD-Q4_K_XL.gguf \
  --host 127.0.0.1 --port 8090
```

In another terminal, after the server reports that startup is complete:

```bash
curl -s http://127.0.0.1:8090/health
curl -s -X POST http://127.0.0.1:8090/v1/decisions \
  -H 'content-type: application/json' --data @examples/hello.json
```

This is the `/v1` decision API: E4B needs only `--model-path`, with no snapshot
profile. For E4B's experimental `/v2` snapshots, use the
[E4B snapshot setup](docs/e4b-snapshots.md), which fetches the v0.5.0 snapshot
bundle. **Snapshots need Linux and an NVIDIA GPU; there is no snapshot worker
for macOS.** The `run` command evaluates `/v1` requests only.

<details>
<summary>Legacy Python CLI (retired after tag <code>v0.9.0</code>)</summary>

Application Python (`sidepull-api`, `pyproject.toml`, and `uv.lock`) was
retired after tag [`v0.9.0`](https://github.com/OttoOps/sidepull/tree/v0.9.0)
([ADR 0021](docs/adr/0021-retire-application-python.md)). Check out tag `v0.9.0`
if you need the legacy Python workflow.

</details>

### Automatic snapshots for applications

The following snapshot profiles and gateway examples use Gemma 4. See
[reusing a rubric in Rust](#reuse-a-rubric-in-rust) for Glimmer.

The experimental [application gateway](docs/context-harness.md) lets a client
send state and questions while it handles capture, reuse, expiry and safe
recovery. Use a persistent HTTP client with its normal cookie jar; no snapshot
bookkeeping is required. Advanced callers can capture, resume and release
contexts explicitly. Both policies use snapshots.

Once a compatible snapshot backend is healthy on the loopback model endpoint:

```bash
target/release/sidepull gateway --backend-url http://127.0.0.1:8091 --port 8092
```

Applications then call the gateway on port 8092. The backend stays available on
its own loopback port. [Deployment and rollback](docs/gateway-deployment.md)
also cover remote HTTP and optional Unix sockets. There is no snapshot worker
for macOS, so a gateway on a Mac needs its backend on a Linux machine. See
[measured gateway overhead](docs/results/context-harness.md) and the
[Tetris integration](docs/results/tetris-demo.md#current-gateway-path).

### Use the larger 26B-A4B model

26B-A4B scored higher in the [matched use-case comparison](docs/results/gemma4-e4b-vs-26b-usecases.md).
To run it with the same prebuilt worker, download its GGUF and omit `--model-path`
(the API's default still points to 26B-A4B):

```bash
# Download 26B-A4B into models/ (or use external third-party `hf download` from huggingface_hub).
mkdir -p models
curl -fL -o models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf \
  https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/main/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf
target/release/sidepull run \
  --input examples/hello.json --output hello-26b-answers.jsonl --gpu
```

The recorded 26B-A4B hello run on an RTX 5090 takes about 11 seconds, nearly
all of it loading the model; this is not an E4B timing claim.

The container also defaults to **26B-A4B**. It carries the cuda13 worker and
expects that GGUF mounted at `/models`, plus the NVIDIA container toolkit and
a CUDA 13 driver. Use the current Sidepull image or pin a release with
`ghcr.io/ottoops/sidepull:<version>-cuda13` from v0.8.0 onward.

```bash
docker run --gpus all -p 8090:8090 -v "$PWD/models:/models:ro" \
  ghcr.io/ottoops/sidepull:latest-cuda13
```

The E4B commands override the model path. Both models use the worker
named by `build/api-worker/build.json`. New builds run
`build/api-worker/build/sidepull-worker`. The default model remains
`models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf`. Pass `--worker`, `--manifest`
and `--model-path` to use another layout. `run` accepts one JSON object, a JSON
array, or JSONL, and `--diagnostics` adds the per-question readout described
below. The request's `model` field stays `local-gemma-unridden-v1` on either
GGUF; it names the API contract, not a model-selection switch.

## Worker verification

The installer defaults to the CLI's release. Use `--version 0.7.0` to
reproduce the historical Glimmer and Gemma setup. Older releases keep
their original worker filenames and process names. See
[upgrading a worker](docs/migration.md#worker-names-and-upgrades).

Downloaded and locally built workers use the same integrity checks.
Startup re-hashes
the executable and each runtime file listed in its manifest, and refuses to
start on any mismatch. It also hashes the model, and refuses a different model
when you pin the hash with `--model-sha256` or load a `--calibration-table`,
which records the model it was fitted on. The download adds the `SHA256SUMS` check, and the
attestation check when `gh` is installed; a failed attestation is a warning
unless you pass `--require-attestation`. The download removes the compiler,
not a check. See
[ADR 0005](docs/adr/0005-relocatable-prebuilt-worker-bundles.md) and
[verification after the rename](docs/migration.md#runtime-compatibility).

The historical Gemma results used several builds. Apart from the
[macOS measurements](docs/results/macos-arm64-metal.md), which used the v0.5.0
`metal` and `cuda13` bundles, the earlier Gemma GPU results were
measured on a native build for one GPU architecture; other systems' numbers
come from their own servers. The release workflow sets `GGML_NATIVE=OFF` for
all bundles and `CMAKE_CUDA_ARCHITECTURES=80;86;89;90;100;120` for CUDA builds,
so a prebuilt worker may give different answers on the same inputs.
Measured for the 0.2.0 `cuda13` bundle on an RTX 5090: 10 of
1,286 suite answers differ from the native reference run and overall accuracy
is 0.928 against 0.931, which is the same band the batch-size and
llama.cpp-revision controls already showed. Answers stay deterministic per
configuration; they are not identical across configurations. Build from source
if you need the exact configuration the results pages describe.

## Build details

Building from source replaces the prebuilt worker download. It needs
Git, Rust 1.95+ (for `sidepull`), CMake, a C++ toolchain and, for `--cuda`,
the CUDA toolkit.

```bash
# Build the Rust CLI (no-op if already built).
cargo build --locked --release --features server,cli --bin sidepull

# Replace 120 with your GPU's compute capability (120 is an RTX 5090; 89 is a
# 4090). Drop --cuda for CPU only.
target/release/sidepull worker build-base \
  --out build/llama-base --cuda --cuda-architectures 120
target/release/sidepull worker build \
  --base build/llama-base --output build/api-worker
```

`sidepull worker build-base` resolves the requested revision, exports that exact
commit and records the library hashes in `build.json`. Both workers default
to the official [llama.cpp v1.2.0 release](https://github.com/ggml-org/llama.cpp/releases/tag/v1.2.0)
at `7b923e60af99`. The old v0.6.0 bundles cannot read
Glimmer's `inkling2` vocabulary. Fetch a v0.7.0 or newer worker into a fresh
directory or rebuild both stages above. Add `--check-glimmer` to `sidepull worker build` to test the
linked tokenizer without weights on a machine with the runtime dependencies.

The `tested_revision` field identifies the historical Gemma benchmark
revision. A current build reports `false`. Its actual revision is in
`runtime.llama_revision`. See [ADR 0018](docs/adr/0018-llama-release-pin.md)
for snapshot and custom builds. `--revision <tag-or-sha>` overrides the
default, `--repository <url>` selects a fork, `--llama-source <clone>`
reuses a local clone, and `--jobs` caps the compile (1 to 4, default 4).
Without `--cuda-architectures`
llama.cpp builds every architecture it knows, which costs time and memory you
do not need to spend. `--no-native` drops `-march=native`, which is what the
published builds use and what you want if the result has to run anywhere but
this machine. A CUDA build also copies `libcudart`, `libcublas` and
`libcublasLt` in beside the backend so the result needs only a driver;
`--no-cuda-redist` skips that.

`sidepull worker build` compiles the worker against that runtime, runs the
worker's CPU unit test, copies the runtime libraries in beside the executable,
and records every input hash in its own `build.json`. New Rust-built manifests
record `build_worker.rs` provenance in `source_sha256` instead of `build.py`,
while existing manifests carrying `build.py` provenance remain accepted. The
output directory must not already exist; delete it to rebuild. No model is
loaded and no GPU work happens in either build step. At startup the service
re-hashes the worker and the runtime files listed in the manifest, and refuses
to start if any differ. It hashes the model too, and refuses a different model
only when `--model-sha256` pins it or a loaded calibration table was fitted on
another.

New builds and downloads use this relocatable layout.

```
build/api-worker/build.json                the manifest, schema 2
build/api-worker/build/sidepull-worker     the executable
build/api-worker/runtime/*.so*             the libraries it links and dlopens
```

The equivalent snapshot executable is
`build/api-snapshot-worker/build/sidepull-snapshot-worker`. The separate
`sidepull-so1-probe` CMake target is a diagnostic tool. Worker bundles
include only the worker named by their manifest.

`target/release/sidepull bundle pack|unpack` (`pack --directory <dir> --output <archive>`
and `unpack --archive <archive> --output <dir>`) moves one between machines,
and that is what the release workflow publishes. A worker directory built
before 0.2.0 recorded absolute paths (manifest schema 1); it still starts, but
it cannot be moved or packed, so rebuild it if you want either.

<details>
<summary>Legacy Python build scripts (retired after tag <code>v0.9.0</code>)</summary>

The legacy Python worker-build and bundle scripts were retired after tag
[`v0.9.0`](https://github.com/OttoOps/sidepull/tree/v0.9.0)
([ADR 0021](docs/adr/0021-retire-application-python.md)).

</details>

## API routes

The server (`sidepull serve` or `sidepull-server`) exposes
`POST /v1/decisions`, `GET /v1/models` and `GET /health`. Add `?diagnostics=true` to a request for a per-question readout
(raw label logits, token mapping, allowed-label coverage, full-vocabulary
argmax, prompt hash and version, prompt/processed/reused token counts, timing,
model and runtime hashes, and the `generated_tokens: 0` and
`callbacks_enabled: false` invariants, and, when a calibration table is loaded,
the calibrated readout and gate verdict; `?probe=true` adds an option-reversed
re-ask of borderline questions). `GET /v1/models` reports the live limits
and capabilities. A copy of the validated schema is at
[docs/openapi.json](docs/openapi.json). `POST /v1/systemone` is a compatibility
alias that behaves identically to `POST /v1/decisions`, offered as an
interoperability path for clients written against that request shape.

The batch CLI creates its output file only if the path does not exist, and
starts one backend for the whole batch. A JSONL adapter for SemIf-style rows
(`sidepull semif to-api|from-api`) preserves row ids and option
order.

## Errors

Errors are `{"error": {"code", "message", "field?", "retryable"}}`. Native
stderr is never copied into an HTTP body.

| Status | Code | Meaning |
| --- | --- | --- |
| 400 | `malformed_json`, `invalid_content_length` | The body is not valid JSON, or the length header is unusable. |
| 404 | `unknown_model` | The requested ID does not match the active model. Check `GET /v1/models`. |
| 408 | `timeout` | The request exceeded the configured timeout. Retryable. The child is reaped. |
| 413 | `request_too_large` | Body over the configured limit (1 MiB by default). |
| 415 | `unsupported_media_type` | Content type is not `application/json`. |
| 422 | `invalid_request` | The request does not match the schema. Names the field. |
| 422 | `budget_error` | The compiled request exceeds a model limit, such as the context or option capacity. |
| 422 | `unsupported_content` | Caller text spells a model control token, which could forge a turn boundary. Ordinary markup and angle brackets are fine. |
| 429 | `busy` | One inference request runs at a time. Retryable. |
| 500 | `internal_error` | The worker or the protocol failed. Not retryable. |
| 529 | `unavailable` | No usable backend. Retryable, but there is no automatic restart: the app must be restarted. |

A batch never returns a partial success. Any ambiguous transport failure,
timeout, or cancellation reaps the owned child, and the service then answers 529
until it is restarted.

## Limitations

The confidence, isolation and prefix timing examples below come from the
earlier Gemma evaluation. Measure these properties on your own model and
workload before using them as thresholds.

- **Confidence is not calibrated.** It is `max_probability_v1`, the winning
  label's conditional probability. Across the 1,286 use-case questions of the
  first frozen run, 94.7% of answers exceed 0.99, the mean is 0.995 when right
  and 0.945 when wrong, and only 18 answers fall below 0.8. It must not gate
  decisions without task-specific calibration. A server started with
  `--calibration-table` adds a temperature-scaled readout and an escalation
  gate verdict to `?diagnostics=true` ([ADR 0012](docs/adr/0012-calibrated-confidence-on-the-wire.md));
  the table is fitted per model, runtime and prompt version, and a freshly
  fitted one says `fitted_requires_held_out_validation` on every answer.
- **Probabilities are conditional on the options you supplied.** High coverage of
  the full-vocabulary mass does not certify a correct answer.
- **Deterministic per configuration, not across configurations.** With a fixed
  build, batch size, and prefix-reuse setting, repeats are bit-identical and a
  question is unaffected by its siblings (72 isolation comparisons differ by
  exactly 0.0). Change the prefill batch shape and about 1% of borderline
  questions move: 4 of 1,286 answers changed when reuse was turned on, and 6 of
  1,286 when only the batch size changed with reuse off.
- **One request at a time.** Concurrency is 1 and a second request gets 429.
  Question count costs time: prefix reuse makes each extra question over a long
  state cost about 35 ms rather than a full reprefill.
- **Local deployment, not a hardened public service.** Example systemd units
  supervise the gateway and native backend on loopback. They do not add
  authentication or a public-facing rate limit; remote exposure needs an
  appropriate access layer.
- **The quality evidence is synthetic.** The seven use-case suites are original
  hand-authored cases with gold labels frozen before inference, not an
  established public benchmark. One suite is saturated and another sits close to
  ceiling.
- **A question cannot see its siblings.** Shared policy text must live in the
  state or be repeated per question. This trap cost real accuracy in the
  guardrail suite.

## Measured results

### Muse Glimmer 1.5 30B

On the seven suites, batching cut median request time by 31.4 ms for
Glimmer NVFP4. Glimmer got more questions right than the earlier Gemma
26B-A4B runs in both modes. Gemma had lower median latency, while Glimmer
had lower p95 latency. The runs used different workers and llama.cpp
revisions. [Review the counts, timing and setup](docs/results/muse-glimmer.md).

### Gemma 4 experiments

[Explore all twelve corrected games](https://ottoops.com/sidepull/) · [Watch the Tetris demo](https://youtu.be/2_xU7iGI7xI)

**Corrected Tetris simulation (26B gateway):** in four single-move Choice games
on an RTX 5090, median controller compute time was **46.1–49.2 ms per move**.
Both level-18 seeds reached the 300-piece cap; the level-29 seeds reached 171
and 300 pieces. Lookahead decisions took **92.0–102.6 ms median**, and its
level-29 runs ended at 39 and 64 pieces. These are simulated falling-block
games, not a live NES demonstration. The times include controller work and
moves requiring no model call, so they are not API request latencies. See the
[correction and limited rerun](docs/results/tetris-information-correction.md).

**Apple Silicon (`/v1`):** on an M4 Pro MacBook Pro with the v0.5.0 `metal`
bundle, a warm one-question request took a median of 233–288 ms on E4B and
331–348 ms on 26B-A4B, 10.6 to 14.9 times the RTX 5090's time for the same
requests with the v0.5.0 `cuda13` bundle. A 1,400-token prompt took 13.8 to
18.5 times as long. After the first start, startup to the first answer took
3.4 s for E4B and 7.8 s for 26B-A4B with the model file cached; the first start
on the Mac took 18.2 s. Use-case accuracy came within one question of the RTX
5090. See the [macOS measurements](docs/results/macos-arm64-metal.md)
for memory, method and limits.

Earlier E4B snapshot request timings remain in the
[historical detailed report](docs/results/full-depth-snapshots.md#e4b-checkpoint-42).
Its pipelined gameplay outcomes require a rerun under the corrected
information rules.

**Gemma seven-suite comparison (`/v1`):** a separate workload, with both
models using the same decision worker and RTX 5090 on 1,286 authored
questions:

| Model | Median request latency | Question accuracy |
| --- | ---: | ---: |
| E4B UD-Q4_K_XL | 141.7 ms | 87.9% |
| 26B-A4B UD-Q4_K_XL | 201.7 ms | 92.8% |

E4B's median was about 30% lower on these suites, with a 70% smaller GGUF.
This was one run per model; the authored suites are not an established public
benchmark, and repeated runs are needed for a tighter latency estimate.
The Tetris controller times and these suite medians do not establish general
throughput. See the [matched model comparison](docs/results/gemma4-e4b-vs-26b-usecases.md)
for the method, per-suite results, and limitations.

Detailed validation reports and earlier benchmark records remain in
[docs/results/](docs/results/), with their original build and measurement context.

Further reading: [docs/whitepaper.md](docs/whitepaper.md) for the whole
story in one place, [docs/architecture.md](docs/architecture.md) for the process
model and protocol, [docs/usecase-suites.md](docs/usecase-suites.md) for the
suites and how to run them, and [docs/adr/](docs/adr/) for the
decision records that shape v1.

## Licence and attribution

Apache-2.0. See [LICENSE](LICENSE).

The request and response shape follows TypeSafe's publicly documented Jev
interface so that callers can reuse a familiar payload. This project is
independent, and is not affiliated with, endorsed by, or certified by TypeSafe.
No parity with any hosted service is claimed or measured here.

llama.cpp is MIT licensed and is built by you; no
llama.cpp source is vendored in this repository. Model weights are not included:
download Muse Glimmer or Gemma separately and follow the model licence.
