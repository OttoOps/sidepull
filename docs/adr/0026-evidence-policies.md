# 0026. Resolve passage and guardrail decisions in the caller

Accepted, 2026-12-22

## Context

One supported passage proves presence. A choice about overall presence
can disagree with the individual scores. Hazard questions describe the
request but cannot establish whether an approval exists. Both problems
can be resolved with explicit caller policies. Severity still needs a
direct rating because identical hazard flags can correspond to different
levels.

## Decision

Keep the three primitives, public HTTP routes and ordinary decision
responses unchanged. Offer opt-in Rust and CLI operations that resolve
named answers under a policy. Question IDs bind results to policy inputs
and stay out of prompt text. The host owns the policy and permission
records. Only the ordinary decision request enters the compiler.

- Presence reads a declared sequence of Noul questions until the first
  probability at least 0.5. A negative result requires the whole sequence.
  A ranked search evaluates every candidate and resolves ties in declared
  order. The first witness can differ from the best passage.
- Resolve hazards in order of support, block and review. For a proposed
  pass, verify the exact required field on a unique authoritative record.
  Missing evidence requires review. In free text, require agreement from
  a direct route before passing. Keep the original answers and diagnostics.
- A sequential worker can advertise `first_true: true` through ADR 0025's
  protocol 3 negotiation. Only the explicit `first_true` request may
  return an ordered prefix of a binary question list. Preflight every
  prompt first. The host validates every returned row and independently
  checks the stopping condition. Reject truncation, extra rows and
  out-of-order replies. No prepared handle or batched suffix can enter
  this path.

## Consequences

The worker shares state within one exchange and reports only actual
prefills. Preflight still tokenizes the inputs. There is no implicit
retry on a worker that lacks this operation. Ranking and saved-answer
replay remain available. Operators must authenticate the source of
permissions and decide which policy applies before accepting any user
text. A route is a recommendation and never performs an action.
