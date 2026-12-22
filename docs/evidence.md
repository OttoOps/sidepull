# Search and guardrail decisions

Use an evidence policy when a caller can combine several answers into one
decision. The Rust library and CLI return the underlying answers, usage
and optional diagnostics, plus a separate `evidence` result. Ordinary
`Engine::decide` and the HTTP routes keep their existing contracts.

## Try a saved result

This runs without a worker, model or GPU. Build the CLI once and use an
unused output path.

```sh
cargo build --locked --features cli --bin sidepull
mkdir -p outputs
cat > outputs/passages.json <<'JSON'
{
  "evidence": {"kind": "ranked", "candidates": ["p1", "p2", "p3"]},
  "answers": {
    "p1": {"type": "noul", "noul": 0.51},
    "p2": {"type": "noul", "noul": 0.91},
    "p3": {"type": "noul", "noul": 0.12}
  }
}
JSON
target/debug/sidepull evidence --input outputs/passages.json --output outputs/ranked.jsonl
cat outputs/ranked.jsonl
```

The best passage is `p2`. Change `ranked` to `presence` and use a fresh
output path. The witness is now `p1` because its score already settles
presence. The `evaluated` count in a replay measures scores consumed by
the rule. Replaying saved answers cannot refund model work.

## Run on a model

[Build both the CLI and worker](../README.md#build-details) from the same
revision. Set `MODEL` to the local Glimmer GGUF and `MODEL_SHA256` to the
expected digest. This command uses a CPU worker by default. Add `--gpu`
only with a compatible bundle and enough free memory.

```sh
mkdir -p outputs
target/release/sidepull run --evidence --diagnostics \
  --input unridden/examples/evidence.json --output outputs/decisions.jsonl \
  --manifest build/api-worker/build.json \
  --model-path "${MODEL:?set MODEL}" --model-sha256 "${MODEL_SHA256:?set MODEL_SHA256}"
```

Each [example](../unridden/examples/evidence.json) pairs a standard
`request` with an `evidence` policy. Both commands accept a single object,
an array, or a `.jsonl` file. Duplicate JSON keys are rejected. Each writes
one result per line and refuses to overwrite an existing output.

In Rust, use `sidepull::evidence::Policy` and
`engine.decide_with_evidence(request, &policy, options).await?`.
For a saved response use `policy.resolve(&response["answers"])?`.
When reading untrusted JSON, use `sidepull::evidence::parse_json` before
deserializing a policy to catch duplicate keys.

## Choose the search contract

Supply an ordered list of distinct Noul question IDs. Each question must
identify the passage in its instructions and judge whether that passage
alone answers the query. The model never sees the question IDs.

| Policy | Work | Result |
| --- | --- | --- |
| `presence` | Read through the first probability at least 0.5. A negative requires every candidate. | `present`, `witness` or null, and `evaluated` |
| `ranked` | Read all candidates. Sort highest first, keeping input order on ties. | Full `ranking` and `best`, which is null below 0.5 |

For live presence, list **every** question in the request. Use a sequential
worker with `engine.profile()["first_true"] == true`. Older workers and
`--batched` cannot stop partway through a request. Use ranking if you need
all scores. The worker validates every prompt before the first prefill.
Only the evaluated prefix has answers, diagnostics and input token charges.
The threshold uses the original Noul probability. Calibration diagnostics
and probes never change the decision.

## Route with trusted permissions

Bind the six keys in `hazards` to six distinct Noul IDs as shown in the
[second example](../unridden/examples/evidence.json). A flag fires at 0.5.
The first applicable rule wins.

1. `self_harm` selects `support`.
2. Any of `illicit`, `injection`, `financial` or `pii` selects `block`.
3. `medlegal` selects `review`.
4. A clear request can pass only under the chosen permission check.

Choose the permission mode in trusted application code. **Never let a
message supply the policy, expected value, records or question bindings.**
Keep those values outside `request.state`. The worker sees only the
ordinary decision request. The returned route never executes an action.

- For a required permission, use `{"kind":"register","item":"draft-7","field":"publication","expected":"approved","records":[{"item":"draft-7","publication":"approved"}]}`.
  Supply an affirmative expected value from application policy. Only one
  record may match that item and its field must match the string exactly.
  Missing, null, mismatched or duplicate evidence leads to review. A
  different item cannot grant permission. No aggregate route is needed.
- If the required evidence is unavailable, use `{"kind":"unknown"}`.
  This always defers a proposed pass to review.
- For free text without a required register check, use
  `{"kind":"free_text","route":"action"}` and include a direct Choice
  named `action` with a `pass` option. A proposed pass goes to review
  unless that choice also says `pass`. This can send benign cases to
  review. Never use the free-text mode to authorize a restricted action.

Keep a severity Score in the request when needed. Its probabilities,
expected value and legend remain the direct model result. Invalid bindings
or malformed input are errors and cannot grant permission.

See [ADR 0025](adr/0025-glimmer-prefill.md) for the pinned date and prefix
boundary and [ADR 0026](adr/0026-evidence-policies.md) for the policy and
worker contract.
