# Replay variable phrase choices without showing their IDs

Proposed, 2026-12-25

## Context

An ordinary state-first Glimmer choice may contain short literal alternatives with caller identifiers such as `c1` and `c2`. Exposing those identifiers can change which phrase wins. The [prepared choice replay](0032-offline-prepared-choice-replay.md) assumes the same adapted rubric for every case. Here every title can change the options and their number.

## Decision

Add an offline research layout for two through eight distinct literal substrings and a final `unclear` option. Preserve source order. Compile an ordinary choice with each phrase as a key and an empty description. Require the existing renderer to preserve that order. Keep the original one-based caller identifiers by position. Exclude ambiguous, duplicate, overlong, multiline or control-token alternatives. Never silently omit a candidate.

Return the digest of the untemplated user message. Compare an unadapted diagnostic against an independent manifest containing that digest, the rendered native prompt digest, token count, ordered token IDs, model and runtime. Keep native template rendering outside this library. Require the Glimmer prompt version, full mode, allowed-label score semantics, maximum-probability confidence, zero generated tokens and disabled callbacks.

Use only the verified readout in the optional offline example. Compare the same stripped logits with and without a shared coefficient for score, abstention, character count and word count. The example freezes the four coefficients from a 137-question fictional training set. Keep fitting, selection, teacher calls and title sources outside Sidepull. Both rules return the top key, ordered probabilities, confidence, margin, best active option and optional display. Blank is always last.

## Consequences

The stripped baseline requires its own prompt scores. Ordinary scores with numbered identifiers cannot stand in. The importer verifies consistency with a supplied independent manifest. It cannot attest to a manifest constructed from the diagnostic itself. The command reads one local record and emits no title, instructions, phrase text or raw logits. The Rust request constructor is for the trusted host and does contain those fields.

This research code changes no normal prompt, decision response, calibration table or service. A 448-case deterministic comparison covers all seven widths and multilingual text. It checks interoperability only. Real model comparisons remain subject to [ADR 0029](0029-inference-threads-and-benchmark-consent.md).
