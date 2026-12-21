# 0020. Count all supported reviews of the PR head

Accepted, 2026-12-21

## Context

Sidepull has no shared status for AI reviews. A preferred provider can run
out of credits while another has already approved the head or requested
changes. Filtering verdicts by the preferred provider would hide both.

## Decision

Adopt the [Inspan gate and relay](https://github.com/OttoOps/inspan/pull/1480)
at `ffacc1549a9650e68a299138d2dbfa85e3895280`. Publish one `ai-review`
status on the live head. Check all supported reviewers for rejections
before accepting any pass. Consult `AI_REVIEWER` only for wait order and
the throttling fallback. The [contribution guide](../../.github/CONTRIBUTING.md#ai-review-status)
describes provider signals, first-party provenance, skips and releases.

Resolve the PR before joining its per-PR queue. For fork events the
default-branch relay locates the open PR by repository, branch and head
commit. The job with status write access fetches the evaluator by Git blob
ID, verifies its contents and runs it in isolated Python. It never checks
out the contributor's branch.

## Consequences

The status can remain pending when no provider reviews the head. This
decision leaves automatic review settings and merge requirements unchanged.
Updating the evaluator requires a matching workflow pin. The Python CI
matrix tests the local evaluator and verifies its blob ID against the pin.
