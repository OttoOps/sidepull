# 0033. Compare paired display decisions from separate runs

Proposed, 2026-12-24

## Context

[Offline display trials](0032-offline-prepared-choice-replay.md) can change thresholds or offsets on a single readout. Two trained adapters, or two ways to format the caller's state, require separate readouts. Joining on iteration order is unsafe when one collector reorders a batch or drops a case. A judge can answer a smaller question than estimating absolute quality. For any observation where both systems display the same result, both receive the same credit from every possible reference.

## Decision

`research::choice_replay::ChoicePanel` joins two sets of previously captured scores against a third, precommitted ordered manifest. Each row gets an independent random 256-bit key, encoded as 64 lowercase hex digits, unique to this one comparison. Keep it local and use fresh keys for new comparisons. Both runs must cover the manifest exactly. Each readout must match its trial, including the expected adapter. Across trials, match the model, runtime, renderer, prepared prompt version, rubric, key order and abstention key. The adapter, scores and display rules can differ.

Expose only changed manifest positions for selection. Keep case association, state formatting and provenance in the caller. Bind the trial, the formatter and the row at collection time. An offline comparison cannot authenticate these associations. For each independent reference set, require one valid key for every changed display. An unchanged case can be included for blinding. Reject unknown or duplicate rows even when their votes would cancel.

## Consequences

The caller can prepare a blinded task by mapping local positions back to cases, adding decoys, shuffling and stripping metadata. This library sends nothing. Any disclosure of user data needs independent authorization. A decision tied to an unclear class or suppressed by the gate maps to the same blank.

Report the two display counts, total changed, and alternative minus original deltas in hits, wrong displays, active-class swaps and missed displays. A swap is part of the wrong-display count. A changed-only sample identifies these additive differences exactly against the supplied labels. It cannot establish absolute accuracy or the quality of labels. Separate judges can share a panel and keep their differences visible. Per-case weights, sampling uncertainty and utility remain caller decisions. No worker, service, live gate or persistence changes. [Benchmark consent](0029-inference-threads-and-benchmark-consent.md) still applies to collecting any new model runs.
