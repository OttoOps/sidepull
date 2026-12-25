# Reproduce a time-based excerpt outside the worker

Proposed, 2026-12-24

## Context

The [sentence builder](0037-sentence-ranking.md) admits sentence punctuation before a closing delimiter. An earlier Activity comparison uses only punctuation adjacent to the following space. Differences in segmentation can change which words reach a fixed classifier. An application might also have discarded the decisive words before calling the worker.

## Decision

Offer `RankedExcerpt::by_punctuation` alongside `by_sentence`. Share validation, oversized-piece splitting, priority sorting, gap accounting, hashing and rendering. Keep the English scoring rule in an offline example so no application inherits it. Accept one already redacted flat JSON string on standard input and emit the recipe, digest and selected size. Report malformed input without echoing source text. Reject invalid text even in portions the rule would omit.

## Consequences

The selector sees no predictions or sender metadata. Its fingerprint binds the reference implementation and the named policy. The Rust example uses ASCII case folding for English cues. A 512-case synthetic reference compares the projection, rendered text and character count, including multibyte characters. Behavior for other languages or unusual Unicode case folds needs its own qualification. The manifest required by [ADR 0036](0036-ranked-excerpts.md) remains independent.

No application redactor, live request, service, model or default truncation path changes. A caller that has only a prefix cannot use this to recover omitted text. Real model comparisons remain subject to [ADR 0029](0029-inference-threads-and-benchmark-consent.md).
