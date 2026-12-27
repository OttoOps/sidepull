# Verify an entire offline Report batch before returning scores

Proposed, 2026-12-26

## Context

The [Report reader](0036-report-reader-replay.md) scores one verified prefill at a time. Repeating a process per row would deserialize a large parameter file on every call and could leave a partially scored panel after a bad input.

## Decision

Provide a research example with a bounded stream on standard input. The caller supplies a trusted SHA-256 of the first line through a separate argument. The manifest binds a single parameter file and the complete ordered set of observation digests, prompt digests and token counts. Load the model once. Apply the existing reader to each bound row and keep only scores. Refuse a repeated prompt, malformed frame, short stream or trailing input. Wait for EOF before emitting one result.

Use one JSON object per LF-terminated line. Hash each payload without its framing LF. Reject raw carriage returns. Allow 1 MiB each for manifest and parameters and 256 KiB per observation, with at most 2,048 observations. These limits fit the registered public research draw.

## Consequences

The consumer checks the returned manifest digest and score count against the expected run. It must treat a failed process or a torn output as a failed batch. This gives a bounded replay path on the capture machine without writing another copy of the hidden states or exposing a network endpoint. Keep manifests, weights and records local. Only generated fixtures belong in CI.

The per-record reader and deployed API are unchanged. This example consumes existing observations and cannot collect them or load a Glimmer model.
