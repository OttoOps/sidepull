# Sidepull project rules

Sidepull is a local structured decision API. The Rust library, server, gateway
and CLI live under `rust/`. They supervise native `llama.cpp` workers. Use
`sidepull`, `sidepull-server`, `sidepull-worker`, `sidepull-snapshot-worker`
and `sidepull-so1-probe` in new builds, commands and operator messages.

## Before running a real benchmark

Use deterministic fixtures for normal development. Unit and contract tests
must never initialize CUDA, load model weights or start a real worker.

**Get the user's explicit approval before starting or scheduling a real-model
benchmark, comparison, validation sweep or repeat run on any device.** Give
the user a plan first, in the conversation where they requested the work.

- Name the benchmark, model, releases, host and processes the user will see.
  Flag any historical executable name before using it.
- State the CPU thread limit, expected peak RAM and VRAM, number of runs,
  estimated duration and stop procedure. Include any helper processes.
  Say when an estimate is unknown.
- Identify any service that would be interrupted and how you will verify
  its recovery. Plan around resident services. Get explicit permission
  before stopping one. Keep desktop applications open.
- An issue assignment, split plan, code review, command-line flag or free
  hardware does not grant permission to run a benchmark. If the budget,
  device or service impact changes, stop and ask again. Never silently
  switch to the CPU when a GPU is unavailable.

After approval, apply the agreed resource limits to the complete process
tree. Use the host's job controls and GPU policy. Start with at most two
CPU inference threads unless the user approved more. Check actual resource
use and the command lines of the worker and any subprocesses. Some old
binaries set their own thread count. Refuse the run if their limits cannot
be enforced. Keep the job identifiable, cancellable and time bounded.

Report when the run starts, stops or fails. On cancellation, stop the
identified job and its children, cancel queued repeats and preserve partial
records separately from completed results. Verify the process tree is gone.
After any approved interruption, check the actual service and worker health.
An accepted start request alone cannot establish recovery.

Keep native diagnostics in the configured worker log. Keep persistent
artifacts outside temporary directories. For published records follow
[the upgrade comparison guide](docs/upgrade-comparison.md).

## Decision contracts

- Standard `/v1/decisions`, `/v1/systemone`, `/v2/decisions`,
  `/v2/state-evaluations` and gateway decisions produce zero output and
  generated tokens with callbacks disabled. Never sample, append or decode
  autoregressive tokens on those routes. Only `/v2/rider` may generate,
  with explicit `rider_mode` on the snapshot worker.
- Keep exactly three question types. A `choice` has 2 to 255 options on the
  wire, bounded by the worker's validated single-token labels (A through Z,
  at most 26). Return the argmax key, all option probabilities and confidence.
  A `score` has 2 to 10 ordered criteria. Return the zero-based expectation
  `sum(i * p_i)`, the string-keyed legend, probabilities and confidence.
  Never rescale the score to 100. For `noul`, A means true and B means false.
  Return only the probability of true, without confidence.
- Keep strict request, response and native protocol validation. Reject
  unknown fields, non-finite values and chat-template control tokens
  (`<|turn>`, `<turn|>`, `<|channel>`, `<channel|>`, `<|thought>`, `<thought|>`).
  See `rust/src/compiler.rs`, `rust/src/lib.rs` and `rust/src/snapshots/`.
- Question IDs are correlation metadata. Keep them out of prompts.
  Sequential siblings may share only the byte-identical state prefix
  (`shared_prefix_bytes`). Logits must be bit-identical alone, reordered or
  alongside siblings (ADR 0002). With `--batched`, report `evaluation.mode`
  and any `batched_fallback` reason (ADR 0004).
- Use Sidepull for product names. Preserve identifiers used by clients,
  calibration tables, snapshots, signed release artifacts and historical
  measurements. Do not rewrite existing model IDs, prompt versions,
  manifests or digests as part of a rename. See [migration](docs/migration.md).

## Snapshots and gateway

- `split18-30-v1` requires the 30-block Gemma 4 26B-A4B layout, split at
  block 18, uniform KV across layers and no `inp_per_layer`. Checkpoint 18
  holds lower KV and H18. Checkpoint 30 holds upper KV and H30.
- `full-v1` has one checkpoint at `n_layer` (42 on Gemma 4 E4B with shared
  KV layers and `per_layer_tok_embd`). Discover `final_block` from the
  handshake in both the snapshot service and gateway (ADR 0009).
- Block 18 supports only continue, promote and inspect. Promote to the final
  block before readout unless a calibrated projection or Tuned Lens head
  passes the frozen release gates.
- Preserve immutable parents and exact A, B, A isolation for decisions,
  state evaluations and Rider. Steering (ADR 0011) requires the split
  profile and advertised `steering_mode`. Refuse `full-v1` with
  `capability_unavailable`. Apply `alpha * v` on the host to a copy of
  suffix H18 rows, with `scope` all or last and an f32 direction of width
  `n_embd`. A worker promotion uses a copy of full H18. Store a child's
  actual steered rows. Keep service promotion, create and Rider unsteered.
  Unsteered results stay bit-identical.
- The gateway in `rust/src/gateway.rs` exposes only `/health`, `/v1/models`,
  `/v1/contexts`, `/v1/contexts/{id}` and `/v1/decisions`. Keep inline
  context orchestration (ADR 0010). Never proxy raw v2 routes.

## Uncertainty and calibration

- Preserve `max_probability_v1` for choice and score confidence. Keep
  logit margin, probability margin, normalized entropy, calibration and
  escalation diagnostics separate from primary answers.
- Bind a calibration table to `model_sha256`, `runtime_sha256` and the
  ordinary prompt identity. Reject missing or mismatched provenance at
  startup. A loaded table disables prepared questions. See
  [refitting calibration](docs/rust.md#refit-calibration-for-a-new-prompt-identity).
- Fit per question type and option count. Default to temperatures in
  `[1.0, 5.0]` and warn on clamping or fewer than 10 samples. Use
  leave-one-suite-out cross-fitting for held-out ECE, equal-mass ECE,
  Brier score, gold NLL, AURC and escalation curves. See `rust/src/gate.rs`
  and `rust/src/calibration.rs`.
- A probe may reverse choice or score options. Verify the same options and
  descriptions, realign probabilities, retain the primary answer and count
  probe input tokens with zero output tokens. Simulators may use only
  information available at the decision timestamp.

## Verification

Run from the repository root through the host's configured build runner.
These checks need no model, benchmark or GPU.

```sh
cargo +1.95.0 fmt --check
cargo +1.95.0 clippy --locked --all-targets --all-features -- -D warnings
cargo +1.95.0 check --locked --features cli
cargo +1.95.0 test --locked
cargo +1.95.0 test --locked --all-features
cargo +1.95.0 build --locked --features server --bins --examples
cargo +1.95.0 build --locked --features server,cli --bin sidepull --bin sidepull-fixture-worker
PYTHONPATH=.github/scripts python3 -BPS -m unittest discover -s unridden/tests -p test_ai_review.py
```

Use the [CI workflow](.github/workflows/ci.yml) and
[contribution guide](.github/CONTRIBUTING.md) for fixture parity, native
helper checks and release packaging. Keep builds and their test executables
in the same environment. Python is used for the standalone review gate.
The application moved to Rust in [ADR 0021](docs/adr/0021-retire-application-python.md).
