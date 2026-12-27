# Compare rankings at both observed display counts

Proposed, 2026-12-24

## Context

An adapter can reduce visible errors simply by suppressing more cases. [Paired display changes](0033-paired-choice-panel.md) measure the full effect, including this change in coverage. Choosing one convenient display count after examining references can also favor one trial.

## Decision

Provide an offline research comparison at three operating points. Score the observed gates, then compare both rankings at each trial's observed display count. Compute the probability of the strongest active key after the trial's transformation, including the abstention key in the softmax denominator. Preserve the association between the chosen active key and its probability, even when abstention wins.

Require each trial's top set at its own count to reproduce all its displayed choices exactly. Refuse any cut through tied scores or a selected case with no unique strongest active key. Never break a tie with row order or identifiers. Reuse the source, manifest and reference checks of [ADR 0033](0033-paired-choice-panel.md). Select the union of changed positions across all three comparisons before obtaining votes.

## Consequences

The same blind vote collection covers all three questions. A disagreement can appear only at a matched count. Bounds for the three results are marginal. Their extrema can assume different answers to the same case.

These are retrospective rankings within a fixed batch. The matched sets can include a low-confidence choice that a deployment gate would suppress. Small groups, different marginal choices or incompatible gates can prevent comparison. The ordinary paired comparison remains available. Repeat per independently frozen batch when a quota is specific to that batch. This adds no serving path, model invocation or telemetry. [ADR 0029](0029-inference-threads-and-benchmark-consent.md) continues to govern real model runs.
