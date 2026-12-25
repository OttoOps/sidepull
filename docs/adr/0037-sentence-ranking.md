# Build an offline excerpt from scored sentences

Proposed, 2026-12-24

## Context

[ADR 0036](0036-ranked-excerpts.md) binds UTF-8 ranges and ranking to a complete, already redacted source. Callers still need to produce these ranges. A split that overlooks punctuation before the end of a quotation can join a completed task to the sentence that updates it. Cutting a long piece by byte index can also break a character.

## Decision

Offer a caller-selected constructor for the existing offline recipe. The caller supplies the selection fingerprint, character limit, clean text and a synchronous scoring function. Split on a single space after sentence punctuation or a semicolon. Allow one closing ASCII quote, parenthesis or square bracket after the punctuation. Split oversized runs on a space within a bounded character window. Preserve byte ranges. Rank by descending finite score, then prefer endpoints, then the later position. In-budget inputs take one unscored piece. Verify all ranges and the source before invoking the scorer.

## Consequences

The caller still owns the scoring policy, redaction, versioned settings and independent expected manifest. A short input can be validated without consulting the ranking function. Inadmissible inputs return an error. No newly inserted wording, additional worker request or automatic truncation enters a production route.

The split is an explicit research choice. Initials, abbreviations and unfamiliar punctuation can require another policy. A caller can still supply precomputed offsets. Both paths use the existing digest and rendering contract. Benchmark consent in [ADR 0029](0029-inference-threads-and-benchmark-consent.md) still applies.
