# Replay the Report reader with the final hidden state

Proposed, 2026-12-26

## Context

The Report experiment asks whether an issue title describes a failure, a user-visible change, internal upkeep or an unclear request. A held-out comparison favored a small readout trained with two independent readers. A selector that runs in one pass must reproduce both the category and the decision to display it. The [prepared choice reader](0032-offline-prepared-choice-replay.md) records label logits alone.

## Decision

Add an offline Rust library reader for a single frozen four-class head. The caller supplies independently pinned file digests. Require model, runtime bundle, capture binary, rubric digest, label tokens and key order to agree. A separate manifest binds each full row to its prompt digest and length. Reject malformed or nonfinite arrays, generated or reused tokens, and missing or degenerate states. The host keeps all weights and rows local.

Center and L2-normalize the final 6,656 float32 activations in float64. Project the residual onto four columns, add an intercept and scaled mean-centered label logits, then take softmax. Return the probability winner with its confidence and margin. Separately, the best active category is worth displaying only if twice its probability minus the probability of unclear strictly exceeds one. This reflects the research loss of two for a wrong category and one for an omitted active category.

## Consequences

The deterministic fixture uses all 6,656 coordinates for 48 synthetic cases and checks probabilities rounded to nine places and all four display actions against a NumPy digest. This is an interoperability check. The importer requires a trustworthy, independently supplied manifest. It cannot certify a file whose reference digest the caller computed from the same untrusted payload.

No change to the worker, decision contracts, calibration, production routing or startup. No hidden states on the wire. The fixed threshold is the only deployable rule studied here. Resorting a whole test cohort is a diagnostic. Any real worker trial is subject to [ADR 0029](0029-inference-threads-and-benchmark-consent.md).
