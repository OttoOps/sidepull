# Bind ranked excerpts to their original source

Proposed, 2026-12-24

## Context

A [frozen choice prompt](0035-frozen-choice-layout.md) identifies the exact text that reached an adapted worker. A caller may shorten a long message first. The same excerpt can arise from different originals, different ranking policies or a different order of operations. A replay that checks only the shortened message cannot detect that substitution.

## Decision

Offer an opt-in ranked excerpt to the offline Rust reader. The caller owns redaction, segmentation and ranking. It supplies a flat, already redacted source, the selector fingerprint, a character budget, UTF-8 end offsets and a priority permutation. Validate the complete input even when a piece will be omitted. Greedily admit whole pieces in priority order when they fit. Preserve source order and mark every omitted run with three dots. Count each gap and each intervening space. Leave in-budget text unchanged.

Pin the digest of the complete source together with the recipe. Require that expectation in addition to the existing layout, selected state, rendered prompt and token count before releasing a readout. Send only the selected state and its configured reminder to the adapted reader. Keep the compact return record free of source and per-case fingerprints.

## Consequences

The caller needs the source before its usual truncation step. A ranking cannot recover parts already discarded. Character budgets do not guarantee token budgets. The caller still needs an independently rendered expectation and protected local storage. A pinned selector digest identifies the intended policy but cannot attest to a ranker's implementation. Recompute and compare the recipe independently when qualifying an implementation.

This change adds no server route, classifier, calibration, worker mode or automatic deployment. The [benchmark consent rule](0029-inference-threads-and-benchmark-consent.md) still applies. No second decision is required.
