# Gemma 4 E4B snapshots

For a first decision, use the [prebuilt E4B quick start](../README.md#gemma-4-setup).
This guide adds the experimental `/v2` API: create a reusable context snapshot,
then ask questions against it. E4B uses **`full-v1` at checkpoint 42**. It has
no intermediate checkpoint or promotion.

**Release boundary, checked December 17, 2026:** v0.5.0 is the first release
whose snapshot bundles support E4B. The manifests of its `cuda13` and `cuda12`
bundles list `full-v1` beside `split18-30-v1`, and the `cuda13` bundle ran this
guide on an RTX 5090. The v0.4.0 snapshot bundle supports only `split18-30-v1`
for 26B-A4B, so replace it if you have it. There is no snapshot bundle for
macOS or for CPU. See [ADR 0009](adr/0009-full-depth-snapshot-profile.md)
and the [qualification results](results/full-depth-snapshots.md), which were
measured on a source build.

## Install

Use Linux or WSL2 with an NVIDIA GPU, Rust 1.95+, and Git (plus `curl` and `jq`
for the verification commands below; no Python or `uv` is needed). The qualified
setup used an RTX 5090, and a minimum E4B GPU size has not been established.
The model download is 5.13 GB. The worker download is about 630 MB for
`cuda13` and 790 MB for `cuda12`, and the
[README requirements](../README.md#requirements) give the driver each one
needs. Both bundles are compiled for CUDA architectures 80, 86, 89, 90 and 120
(Ampere and newer); an older GPU needs the source build below with its own
`--cuda-architectures` and a CUDA toolkit that still supports that GPU. CUDA 13
does not build for GPUs older than Turing, so those need a CUDA 12 toolkit.

From a clone of this repository, run:

```bash
cargo build --locked --release --features server,cli --bin sidepull

# Download E4B into models/ (5.13 GB, Apache-2.0, not gated; you can also use
# the external third-party huggingface_hub CLI `hf download` if installed).
mkdir -p models
curl -fL -o models/gemma-4-E4B-it-UD-Q4_K_XL.gguf \
  https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/resolve/main/gemma-4-E4B-it-UD-Q4_K_XL.gguf

# The output directory must be new.
target/release/sidepull worker fetch --kind snapshot-worker \
  --version 0.5.0 --output build/api-snapshot-worker
```

### Build from source instead

A source build also needs CMake, a C++ toolchain, the CUDA toolkit for your GPU
and more disk for llama.cpp and its runtime. The build loads no model. It
replaces the `worker fetch` command above:

```bash
# Use your GPU's compute capability: 120 for an RTX 5090, 89 for an RTX 4090.
# Both output directories must be new; choose new names if they already exist.
target/release/sidepull worker build-base \
  --out build/llama-base-e4b-full --cuda --cuda-architectures 120 \
  --patch unridden/api/native/patches/gemma4-layer-range.patch
target/release/sidepull worker build-snapshot \
  --base build/llama-base-e4b-full --output build/api-snapshot-worker
```

The base runtime uses the tested llama.cpp release plus the layer-range patch
required by the snapshot worker build. E4B itself runs all 42 blocks through
the stock whole-model graph. Keep the worker and its own `build.json` together;
do not pair this binary with a manifest from a downloaded or older bundle.

## Check the profile

Either route leaves the manifest in the same place. The v0.5.0 archive keeps
its historical filename. New builds run `build/sidepull-snapshot-worker`
inside the bundle. Let `--snapshot-manifest` select the matching executable.
Check the profile before loading the model.

```bash
jq -e '.profiles["full-v1"] == "full"' build/api-snapshot-worker/build.json >/dev/null \
  && echo "E4B full-v1 profile is available"
```

## Start the server

```bash
target/release/sidepull serve --gpu --snapshots --no-v1 \
  --snapshot-profile full-v1 \
  --model-path models/gemma-4-E4B-it-UD-Q4_K_XL.gguf \
  --snapshot-manifest build/api-snapshot-worker/build.json \
  --snapshot-store-dir build/snapshots-e4b-full \
  --host 127.0.0.1 --port 8091
```

`--no-v1` loads only the snapshot backend, so the service does not load a second
copy of the model. Use a separate store directory for each model and profile;
an existing store from another configuration is rejected. The server stays in
the foreground; wait for startup to complete before sending requests.

## Get a first answer

In a second terminal at the repository root, run this example. It checks the
advertised profile, creates a context snapshot from the bundled hello message,
and asks the same three questions through `/v2/decisions`:

```bash
curl -fsS http://127.0.0.1:8091/v2/models \
  | jq -e '.models[0] | .profile == "full-v1" and .limits.checkpoints == [42]' >/dev/null

snapshot_id=$(
  jq -c '{input: {kind: "context", state: .state}, checkpoints: [42], ttl_seconds: 3600}' \
    unridden/examples/hello.json \
  | curl -fsS -X POST http://127.0.0.1:8091/v2/snapshots \
      -H 'content-type: application/json' --data-binary @- \
  | jq -r '.snapshots[0].id'
)

jq -c --arg id "$snapshot_id" \
  '{snapshot: {id: $id, relationship: "followup"}, questions: .questions, readout: {completed_blocks: 42}}' \
  unridden/examples/hello.json \
| curl -fsS -X POST http://127.0.0.1:8091/v2/decisions \
    -H 'content-type: application/json' --data-binary @- \
| jq .
```

The response contains `route`, `urgency`, and `duplicate_charge` answers,
`usage.output_tokens: 0`, and snapshot usage with profile `full-v1`. Reuse the
snapshot id for more questions about that state until it expires. This example
uses in-memory persistence with a one-hour lifetime; see
[docs/rust.md](rust.md#run-the-standalone-server) and `sidepull serve --help`
for persistence and server options.

The published E4B tests verify exact identity after snapshot restore. They do
not promise identical answers between `/v1` and `/v2`: token chunking can move
probabilities, especially on uncertain questions. The measured Tetris results
and limitations are in the [qualification report](results/full-depth-snapshots.md).
