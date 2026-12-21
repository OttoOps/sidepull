# 0018. Pin both workers to upstream llama.cpp releases

- Status: accepted
- Date: 2026-12-19
- Supersedes the revision and memory filter location in [ADR 0017](0017-current-llama-runtime.md)

## Context

Muse Glimmer 1.5 needs the `inkling2` tokenizer. The upstream
[v1.2.0 release](https://github.com/ggml-org/llama.cpp/releases/tag/v1.2.0)
includes it. The Gemma snapshot worker also needs a layer range.
Upstream [moved KV allocation into the model classes](https://github.com/ggml-org/llama.cpp/pull/35070)
after v1.2.0, so a patch against a later development commit cannot
apply to this release unchanged.

## Decision

Pin both workers to the [commit behind v1.2.0](https://github.com/ggml-org/llama.cpp/commit/7b923e60af99239b876f33c192b736623ab573cf).
Verify the commit when the tag is supplied explicitly. Advance the pin
only after validating the release with both workers. Custom stock builds
can still use `--revision`, `--repository` or `--llama-source`.

On this release, apply the Gemma 4 range filter in the shared memory
allocator. The filter only runs for partial Gemma 4 contexts. Full-depth
models retain their usual KV sharing. Keep the range validation, masked
SWA restore, residual readout and historical benchmark identity from
ADR 0017.

## Consequences

Use the [split worker build commands](0017-current-llama-runtime.md#decision)
with the patch from this checkout. For a different snapshot revision,
check the allocator location and patch context, then qualify both the
split and full profiles with the matching libraries. Runtime changes
invalidate prepared contexts, saved states and runtime-bound calibration.
