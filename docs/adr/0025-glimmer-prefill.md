# 0025. Pin Glimmer's template date and prefill boundaries

Accepted, 2026-12-22

## Context

Glimmer's template can read the local date even with the renderer's clock
set to the epoch. A date change alters the prompt hash. With identical
prompt bytes, ending a prefill partway through a batch also changed some
label logits relative to a single uncached prefill.

## Decision

Supply `current_date` as the JSON string `"2026-12-21"` on every Glimmer
render, including alphabet validation and prepared calls. This is the
reference date for the uncached comparison. Pass time-sensitive facts in
the state. Keep the model ID, question text and answer suffix unchanged.

For ordinary Glimmer calls, apply ADR 0002's token checks first. Round the
verified count down to a multiple of the worker's prefill batch size. Keep
the 128-token minimum. Apply the same rule after intersecting prefixes in
batched mode, before checking cell capacity. The suffix of a sequential
prefill now starts where the next uncached decode would start. Batched
suffixes still have their own execution shape under ADR 0004. Preserve
the separate rubric boundary and owner isolation of ADR 0014.

The Rust host opts into worker protocol 3 extensions by setting
`SIDEPULL_WORKER_EXTENSIONS=1` on the child. An updated Glimmer worker
returns `prompt_version=sidepull-glimmer-choice-2026-12-21-v1` in its
hello. Both sides check it on ordinary questions. Diagnostics and ADR
0012 calibration binding use that same version. Hosts without the opt-in
retain the old handshake. Old workers ignore the opt-in and retain their
original behavior. Prepared handles already bind to the worker and its
generation and retain `unridden-rubric-first-v1`.

## Consequences

Rebuild both components together and refit calibration on the new profile.
Older worker bundles cannot supply the new guarantee. A short state may
share no tokens. A smaller shared prefix can also trigger the existing
batched context fallback. Keep the model, runtime, device, batch and
microbatch fixed when testing equivalence.
