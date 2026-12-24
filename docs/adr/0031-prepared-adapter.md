# 0031. Bind an optional adapter to a prepared rubric

Proposed, 2026-12-23

## Context

An embedded caller can fine-tune a Glimmer readout for a single ordered
question. A worker can serve several owners, each with their own questions.
Loading the fine-tune globally would change unrelated decisions. Routing on
question IDs would give correlation metadata a new effect on the result.

## Decision

Keep ordinary startup and preparation unchanged. Allow a Rust caller to
start a sequential prepared Glimmer worker with one local LoRA and to
request an adapted handle explicitly. Require SHA-256 pins for the file,
model, runtime and exact UTF-8 rubric header, and bind the label count.
The header includes the instructions, ordered keys and descriptions up to
the state boundary. The normal compiler and native tokenizer still validate
the input. The worker hashes the adapter and loads it from the same file
descriptor. Runtimes without that API reject the option.

Check the binding in the worker handshake. Verify the header again on
each adapted request and require the adapter digest back on its response.
Treat a missing or unexpected digest as a fatal protocol violation.
Switching weights clears resident KV before scoring. Identical prepared
requests may reuse a verified prefix within one mode. Never route on the
owner, handle text, question ID or a state substring.

## Consequences

The caller owns trusted pins, the local artifact and its evaluation. Keep
the loaded adapter resident until the engine closes. Alternating handles
costs a cold prefill. The adapter digest is part of diagnostic provenance
and belongs in any external cache key. The existing scores and probability
semantics, generation limits and callback settings still apply. No HTTP,
CLI, snapshot, calibration or batched opt-in is introduced. See
[ADR 0025](0025-glimmer-prefill.md) and
[ADR 0029](0029-inference-threads-and-benchmark-consent.md).
