# 0032. Compare prepared choice scores offline

Proposed, 2026-12-24

## Context

An Activity experiment repeatedly evaluated different class intercepts against the same Glimmer readout. Each variant used six numbers already present in the prepared response diagnostics. Running a worker again costs GPU time and introduces additional differences in model loading and prompt rendering. Keeping the full response or the original state also retains more information than the comparison requires.

## Decision

Add an offline library helper in `research::choice_replay` for callers of [prepared adapters](0031-prepared-adapter.md). The caller passes the same adapted choice handle and the diagnostic it received for that handle. The helper keeps the model, runtime, adapter and rubric hashes, prompt version, ordered keys and logits. It accepts no generated tokens or callbacks. The caller owns the association between a response and its originating handle and is responsible for the integrity of the saved record.

A separate trial names the identical source, a positive multiplier, per-option offsets, the abstention key and the minimum probability and margin for display. Reject any mismatch before comparing scores. Apply the trial to the raw allowed-label logits and normalize over those labels. Report the original and alternative winner, probability, margin and optional display choice. Keep confidence semantics and all live answers unchanged.

## Consequences

A caller can replay an arbitrary number of trials after the engine has closed. Raw states, request IDs and prompt hashes stay out of the compact record. Keys and logits can still convey sensitive information, so store records locally with access controls. A comparison predicts how the score rule changes a display decision. An independent reference is needed to tell which choice is right.

The helper never loads a model or changes a worker, prepared handle, cache key or serving route. It has no relationship to the engine's temperature calibration tables. It cannot recover a different prompt or adapter from an old readout. [Benchmark consent](0029-inference-threads-and-benchmark-consent.md) still applies to actual model runs.
