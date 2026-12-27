# Verify rendered inputs for adapted choice studies

Proposed, 2026-12-24

## Context

The [prepared adapter](0031-prepared-adapter.md) pins the static rubric. A classifier trained with a fixed reminder between the note and the reply cue can have exactly the same rubric and ordered labels as an earlier classifier. Changing the state separator, reminder, cue or chat template can change the winning token. A [saved readout](0032-offline-prepared-choice-replay.md) alone cannot establish what the worker received.

## Decision

Offer an opt-in Rust research reader for predeclared cases. Bind the adapted handle to the model, runtime, adapter, rubric, prepared version, renderer version, ordered keys and label token IDs. Fingerprint the exact suffix, state separator, reply cue and answer prefix together with that identity. Derive each expected state digest, rendered prompt digest and token count independently from the frozen study inputs before collecting scores.

Check the layout and original UTF-8 state against the expectation. Reject blank or already decorated states, model delimiters and invalid lengths. Append the literal suffix once. Request diagnostics from one prepared decision with the probe disabled. Compare the complete rendered prompt digest and length before releasing a readout. Return the layout fingerprint alongside the existing compact score record. Keep the handle private and invalidate it explicitly after the batch.

## Consequences

Keep expectations and the binding between each case and its layout in trusted local storage. A caller that generates expectations from the worker response defeats this check. Digests and lengths do not prove token identity for an arbitrary tokenizer. The pinned model, runtime and independent tokenization controls matter. Bad renderer output can cost a worker call, but yields no decision through this reader.

The reader neither changes ordinary prompts nor exposes a new server route. It does not change the [display rule](0032-offline-prepared-choice-replay.md). A label permutation, new model day or reminder requires a new study manifest. The [real-model consent requirement](0029-inference-threads-and-benchmark-consent.md) still applies.
