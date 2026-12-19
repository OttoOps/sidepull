# 0017. Build both native workers from one current llama.cpp revision

- Status: accepted
- Date: 2026-12-19
- Supersedes the build defaults in [ADR 0016](0016-glimmer-runtime.md)

## Context

The stock worker needs the `inkling2` vocabulary. The snapshot worker
needs an exact Gemma layer boundary, unpruned residual rows and a repeatable
restore. Routing every patched build to a historical benchmark revision
coupled those capabilities to the age of the original patch. Most of the
patch no longer applied after upstream moved KV allocation into each model.

## Decision

Use upstream [a5377922fc65](https://github.com/ggml-org/llama.cpp/commit/a5377922fc65d365f423e58a6999dbbfddbda2bd)
for both release builds. Resolve the ref once, check requested commit IDs,
then export by the resolved ID. Record every patch hash and require exact
context. An explicit `--revision` with `--repository` or `--llama-source`
can select a different immutable build, including a rebased fork.

Gemma's own memory filter limits the KV cache to the executed layers.
Snapshot prefills use the extended batch API. Each residual row retains
its original position. The full reference and upper graph both keep every
row through the last block. Only a completed graph reads label logits.
Retain masked SWA cells to reproduce the same attention reduction on restore.

Build a Linux snapshot bundle in CI so changes to patch context, headers
and linkage fail before release. Continue the linked tokenizer check for
stock workers. For a CUDA qualification, run the split and full profiles
against real weights using `scripts/unridden/qualify_snapshots.py`.

```bash
uv run python scripts/unridden/build_base_runtime.py \
  --out build/llama-split --cuda --cuda-architectures 120 \
  --patch unridden/api/native/patches/gemma4-layer-range.patch
uv run python -m unridden.api.native.snapshots.build \
  --base build/llama-split --output build/snapshot-worker
```

## Consequences

Changing the runtime invalidates prepared caches, calibration and saved
states bound to previous binaries. Rebuild the worker and its base together.
The current source works without installing v0.4.1. The published Gemma
results still refer to their original revision. Preserve that meaning for
`tested_revision` across Python and Rust. The worker protocol and zero
generated token contract are unchanged.
