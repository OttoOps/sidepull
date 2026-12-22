# 0022. Compile release bundles through a ccache filled on main

- Status: accepted
- Date: 2026-12-22
- Extends [ADR 0005](0005-relocatable-prebuilt-worker-bundles.md)

## Context

A release took 1.5 to 2 hours. Over 90% of each CUDA job went to compiling
llama.cpp for five or six GPU architectures. From v0.6.1 to v0.7.0 the pin, the
patch and the builder stayed the same. Only the architecture list changed, and
that merged hours before the tag.

GitHub scopes an Actions cache to the ref that saved it. A tag can read caches
from the default branch and never from another tag.

## Decision

`worker-bundles.yml` holds the Linux bundle matrix. `release.yml` calls it for
a tag. It also runs on `main` when the pin, the patch, the builder or the
workflow itself changes, and every three days, because GitHub drops a cache
unread for seven days.

Each leg compiles through ccache, which ggml uses whenever it is installed.
Only `main` saves the cache. A release still runs the whole build: it
configures, compiles, links, tests, packs and attests in its own run, and
ccache supplies the object files it has already compiled from the same sources,
flags and compiler.

The cache's key names the container digest, the architectures, the toolchain
packages, the builder and the patch. ccache hashes `nvcc`, `gcc` and `g++` but
not the assembler or the programs `nvcc` runs. The container digest and the
`binutils` version cover those, so they must stay in the key. Every other part
only decides when to fill the cache again: leaving one out costs time and
cannot ship a stale library.

## Consequences

- The attestation still covers exactly the published archives and names the
  release run.
- Any workflow job running on `main` can write to that cache, so a compromised
  job there could reach a release. Pull requests cannot: their caches are
  scoped to the pull request.
- Images are pinned by digest. Moving to a new image is an edit to the matrix.
- A tag pushed before `main` has filled the cache for a new pin compiles it
  again and takes as long as it used to.

## Alternatives considered

- **Caching the whole compiled base.** It is several times larger, because it
  carries `libcublasLt`, and a gap in its key would ship the wrong binaries.
- **Sharing one cache between the worker and the snapshot worker.** It would
  halve the compiling on `main`, which no release waits for, and it would tie
  the two builds together.
