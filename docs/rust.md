# Embedding Sidepull and migrating the server

The [Rust crate](../Cargo.toml) owns prompt compilation, validation,
probability mapping, served calibration, snapshot orchestration and worker
supervision. The standalone binary enables the optional `server` feature.
Both paths use an owned, resident C++ process per enabled backend. No Python
interpreter, GGUF, llama.cpp checkout or GPU is required to compile the crate.
The [architecture decision](adr/0014-embedded-rust-decisions.md) describes
the process boundary.

## Link the library

Use Rust 1.95 or later. The crate is distributed through Git. This example
assumes a sibling checkout of Sidepull. Tags through v0.7.0 have the original
package name. See [migration](migration.md) for existing pins and aliases.

```toml
[dependencies]
sidepull = { path = "../sidepull" }
serde_json = { version = "1", features = ["preserve_order"] }
tokio = { version = "1", features = ["rt", "macros"] }
```

Pass the bundle manifest and local GGUF to `Engine::start` inside a Tokio
runtime. Keep the engine alive for subsequent calls. It is safe to share
through `Arc`. The default configuration uses CPU. Each worker uses two CPU
inference threads by default. Override `NativeConfig.threads` or pass
`--threads N` to `run` or `serve`. This also sets the CPU thread count with
GPU offload. Set `model_sha256` to the
trusted digest of the primary GGUF to enforce a pin. For a separate Qwen4
shard, set `shard` and verify that file separately. The advertised model
digest covers the primary file.

```rust
use serde_json::json;
use sidepull::{Engine, NativeConfig, Options};

async fn classify(config: NativeConfig) -> sidepull::Result<()> {
    let engine = Engine::start(config).await?;
    let result = engine.decide(json!({
        "state": "Please replace my damaged card",
        "questions": {
            "route": {"type": "choice", "criteria": {
                "cards": "Card services", "billing": "Charges"
            }}
        }
    }), Options::default()).await?;
    println!("{}", result["answers"]["route"]["choice"]);
    engine.close().await;
    Ok(())
}
```

The public JSON values have the same shape as the HTTP bodies. Preserve
insertion order for options and questions. Pass state as a string, array or
object. Omitting `model` selects the active v1 model. A choice is limited by
the worker's verified alphabet. A score is a zero-based expected level.
Noul returns only the probability of true. Set `Options.diagnostics` to
request raw logits and provenance. Set `probe` only with diagnostics and a
bound calibration table. The gate can add one reversed pass to usage while
the primary answer stays unchanged.

`Engine::profile()` exposes the verified handshake. `health()` and `models()`
provide discovery. `Error` exposes `status`, `code`, `field`, `retryable` and
`body()`. One call at a time owns the worker, including any probe. A busy
response means admission failed. A timeout, cancellation during I/O,
malformed reply or provenance violation discards the v1 worker. Start a
fresh engine and reprepare handles before accepting new work. An interrupted
call can have run already. The engine never retries it automatically.

Use [evidence policies](evidence.md) for passage presence, ranking or
guardrail routing. `Engine::decide_with_evidence` accepts an explicit
policy, and `Policy::resolve` works on saved answers without a worker.

## Opt in to a prepared question

See the [complete embedded example](../rust/examples/embedded.rs). Run it
with a CPU-compatible bundle and model.

```sh
cargo run --release --example embedded -- \
  "$BUNDLE/build.json" "$MODEL"
```

1. Check `engine.prepared_capability() == Some(sidepull::CAPABILITY)`.
   Only sequential Muse Glimmer with the matching manifest and handshake
   offers `rubric-prefix-v1`. Rebuild the v1 bundle with the existing
   [native build tooling](../native/README.md) to obtain it. Older
   workers remain usable through `decide`. To build just the worker against
   an existing compatible base, run the following from the repository root
   with a new output directory.

   ```sh
   cargo build --locked --release --features cli --bin sidepull
   target/release/sidepull worker build --base build/llama-base \
     --output build/prepared-worker
   export BUNDLE=build/prepared-worker
   ```
2. Call `engine.prepare(owner, question)?` once per ordered rubric. Keep this
   opaque handle private to the owner. It contains compiled text, model and
   worker generation identity, and no caller state, question ID or answer.
3. Call `engine.decide_prepared(&handle, id, state, options).await?`.
   The first call populates a single native slot. On subsequent calls the
   worker renders the complete prompt again and checks the actual tokens.
   It excludes the boundary token, trims the state suffix after scoring,
   and verifies the retained length. A token mismatch causes a cold
   call. The diagnostics report actual reused and
   processed tokens.
4. Call `engine.invalidate(&handle).await?` when retiring a rubric. A
   different handle or ordinary request evicts the slot. Eviction allows
   another cold evaluation. Explicit invalidation and engine replacement
   make the old handle stale. Dropping the handle alone does not synchronously
   erase worker memory. Close the engine to release the entire process.

Check `engine.prompt_version()` for the ordinary profile. With a rebuilt
Glimmer worker it is `sidepull-glimmer-choice-2026-12-21-v1`. Every Glimmer
render uses that fixed date. Include current facts in the state and
[refit any calibration table](#refit-calibration-for-a-new-prompt-identity).
Ordinary Glimmer reuse ends on a full batch boundary. Legacy workers and
other models report `unridden-gemma-choice-v1`.
See [ADR 0025](adr/0025-glimmer-prefill.md) for upgrade behavior.

Prepared calls
use `unridden-rubric-first-v1`, which puts the question before the state.
This changes the input and can change probabilities. Compare warm calls to
cold calls of **that same prompt**. Validate application thresholds again
before adoption. A v1 calibration table disables preparation. Keep the
ordinary path for calibrated traffic and for unsupported workers. Select the
fallback before inference. Do not replay failed calls through another path.

For prepared Glimmer questions the native worker also verifies the label
mapping after the last `<|message|>` marker at startup. It can reuse that
mapping when the tokenizer splits BPE text at the marker, appending a
single label cannot complete a special token, and the rendered input ends
in the exact verified token sequence. Otherwise it checks each extension
against the entire prompt. Both paths validate caller text, render the
template, tokenize the full input, and enforce the same context budget.
The mapping contains no caller data. It does not affect KV reuse counts.

`handle.identity()` is a unique, generation-local identifier. It does not
identify an answer. If storing decisions, include the actual prompt
semantics, ordered rubric, rendered template inputs, model, runtime, worker
and numeric settings in the cache policy. Avoid durable answer reuse when
those inputs cannot be established.

### Opt in to one local Glimmer adapter

Use a worker rebuilt with support for loading LoRA from a file handle.
Keep the model, runtime, adapter, rubric hashes and label count together
in the trusted training record. Verify the rubric digest with
`handle.rubric_sha256()` on a plain prepared handle. Reordering the
options, changing whitespace or changing an instruction changes that hash.

```rust
let adapter = sidepull::PreparedAdapter {
    path: adapter_path,
    sha256: adapter_pin,
    model_sha256: model_pin,
    runtime_sha256: runtime_pin,
    rubric_sha256: rubric_pin,
    label_count: option_count,
};
let engine = sidepull::Engine::start_with_adapter(config, adapter).await?;
let handle = engine.prepare_adapted(owner, question)?;
let result = engine.decide_prepared(&handle, id, state, options).await?;
engine.close().await;
```

Only an adapted handle opts in. Ordinary calls and plain `prepare` handles
use the base model even when the rubric matches. A changed rubric fails
at preparation. A receipt mismatch closes the worker. Include the digest
from `handle.adapter_sha256()` or the per-question diagnostics in any
stored decision key. Switching between base and adapted handles evicts the
prefix. This embedded API requires sequential, shared-prefix Glimmer,
without shards or calibration. The server, batch CLI and snapshot routes
keep their existing behavior. See [ADR 0031](adr/0031-prepared-adapter.md).

### Verify an adapted replay against frozen prompts

Use [the frozen choice reader](adr/0035-frozen-choice-layout.md) when an adapter depends on formatting after the raw note. Prepare a trusted `ChoiceLayout` and one `FrozenPrompt` per case with an independent renderer before collection. Protect that manifest and the case-to-state mapping locally. A real worker run still requires [a plan and consent](adr/0029-inference-threads-and-benchmark-consent.md).

```rust,ignore
use sidepull::research::choice_replay::{ChoiceLayout, FrozenPrompt};

let layout: ChoiceLayout = serde_json::from_slice(&layout_bytes)?;
let expected: FrozenPrompt = serde_json::from_slice(&case_bytes)?;
let reader = layout.prepare(&engine, "offline-study", question)?;
let row = reader.capture(&raw_note, &expected).await?;
let score = trial.compare(&row.readout)?;
reader.invalidate().await?;
```

The layout carries `source`, ordered `label_token_ids` and `state_suffix`. For plain states use the empty string. A reminder starts with two newlines. Hash the exact compact UTF-8 JSON array below with SHA-256, using literal Unicode and no extra whitespace or final newline. `ChoiceLayout::sha256` implements that encoding. Freeze its result with each independently rendered case.

```text
["sidepull-frozen-choice-v1",model_sha256,runtime_sha256,adapter_sha256,rubric_sha256,prompt_version,renderer_version,keys,label_token_ids,"\n",state_suffix,"\n\nReply with one option label only.","Answer:\n"]
```

Set `layout_sha256` to that fingerprint. Hash the raw state bytes into `state_sha256`. Hash the full rendered prompt including the model template and answer prefix into `prompt_sha256`. Set `prompt_tokens` to the full input length including any beginning-of-sequence token. Keep leading and trailing whitespace. Pass the undecorated state to `capture`, which adds the suffix once and requests a single diagnostic. A mismatch returns an error. Keep `row.layout_sha256` with the readout when collecting multiple layouts. The returned record omits states and per-case hashes. Logits and keys may still be sensitive.

### Replay one bounded excerpt

When the caller has the full, already redacted note, [ranked excerpts](adr/0036-ranked-excerpts.md) let the same reader verify what a character budget kept and discarded. Prepare a single flat line with one ASCII space between pieces. Include at most 128 pieces. Each entry in `ends` is an exclusive UTF-8 **byte** offset before a separating space, except the last, which equals the byte length. `priority` lists each zero-based piece index once, highest first. `limit_chars` counts Unicode scalar values, including gap markers. Bind the ranking code, settings and any learned parameters into `selector_sha256`.

```rust,ignore
use sidepull::research::choice_replay::{RankedExcerpt, FrozenExcerpt};
let plan: RankedExcerpt = serde_json::from_slice(&recipe_bytes)?;
let expected: FrozenExcerpt = serde_json::from_slice(&manifest_bytes)?;
let result = reader.capture_excerpt(&flat_note, &plan, &expected).await?;
```

Freeze `projection_sha256` from this compact JSON array using the encoding above. The nested `prompt` is a `FrozenPrompt` for the selected text. Prepare both independently of the worker output.

```text
["sidepull-ranked-excerpt-v1",sha256_of_flat_source,selector_sha256,limit_chars,ends,priority,"..."]
```

The renderer tries each piece once in priority order. It keeps a piece if the total after insertion fits, with retained text in original order and one `...` for each consecutive gap. It rejects invalid boundaries, repeated or missing indices, hidden control tokens and budgets that admit no piece. A changed omitted word invalidates the projection even when the final state is identical. Use `plan.render(&flat_note)` for fixture checks. No text is redacted by this function.

### Build the recipe locally

[Sentence ranking](adr/0037-sentence-ranking.md) accepts a deterministic scorer supplied by the caller. This example favors a phrase on a flat, already redacted note. Use an independently prepared selector digest and expectation in a real comparison.

```rust,ignore
let plan = RankedExcerpt::by_sentence(&flat_note, &selector_sha256, 400, |sentence| {
    if sentence.contains("in progress") { 1.0 } else { 0.0 }
})?;
let selected = plan.render(&flat_note)?;
let result = reader.capture_excerpt(&flat_note, &plan, &expected).await?;
```

If the source fits, the result contains one piece and the scorer is never called. Otherwise the constructor recognizes a space after a period, exclamation point, question mark or semicolon, including one intervening closing ASCII quote, parenthesis or square bracket. For a 400-character limit, a piece over 390 characters splits at the last space in the first 240 characters, with at least 100 characters to its left. Other budgets scale the window and minimum to three fifths and one quarter, rounded down, reserving ten characters for omission markers and spaces. An unsplittable run, more than 128 pieces or a nonfinite score fails the request. Equal scores favor either endpoint, then the later position. Check `ends`, `priority` and the projection digest against the reference before collecting results.

### Try a time-based Activity excerpt

The [Activity example](adr/0038-offline-activity-excerpt.md) ranks sentences with English tense and progress cues. Pass **one already redacted, flat JSON string** before the application's clipping step. The example accepts up to 64 KiB of JSON including the final newline. The character budget is 400. This fixture needs no model, server or live board.

```sh
printf '%s\n' '"Earlier tests passed. I am reviewing the change now."' |
  cargo +1.95.0 run --locked --example activity-excerpt
```

The result contains `plan`, `projection_sha256` and `selected_chars`. It omits source and excerpt text. Keep the recipe and digest private. Deserialize `plan` as a `RankedExcerpt` and use `render` with the same redacted source. Compare the projection against the independent manifest before supplying it to `capture_excerpt`. Computing an expectation from the same output would miss a change to the ranking policy. The example has no access to the board's configured redactor. Never feed it raw board data.

`RankedExcerpt::by_punctuation` has the same arguments and validation as `by_sentence`. It places a boundary only at a space immediately after `.`, `!`, `?` or `;`. The existing constructor also looks past one closing delimiter. The example uses the narrower rule to reproduce the original time-cue comparison. Keep the two selector identities distinct. Short inputs retain their exact bytes. The example favors present or continuous work and discounts completed, future and quoted work. It does not infer ownership or understand negation.

### Replay a variable phrase choice offline

Use [PhraseLayout](adr/0039-phrase-replay.md) with an already screened one-line title, instructions, two to eight distinct literal phrases in original order and a description for `unclear`. The first phrase maps to `c1`. The final option always abstains. The following synthetic check compiles the stripped question and prints its content digest and width. It starts no worker.

```sh
printf '%s\n' '{"action":"inspect","layout":{"state":"Fix duplicate receipts after reconnect","instructions":"Choose the best name.","phrases":["duplicate receipts","reconnect"],"unclear":"Neither phrase."}}' |
  cargo +1.95.0 run --locked --example phrase-replay
```

`PhraseLayout::compile()?.request()` provides a normal state-first request for the trusted host. Freeze the expected rendered prompt separately before scoring. For a saved record, use `action` set to `replay`, the identical `layout`, the question's `diagnostic` object and the independent `expected` fields from `PhraseBinding`. These are `content_sha256`, `model_sha256`, `runtime_sha256`, `prompt_sha256`, `prompt_tokens` and `label_token_ids` in A-first order. The first digest covers the user content only. The prompt digest covers the exact native template and answer prefix. Never derive the expected fields from the diagnostic under test.

Pass one JSON object of at most 64 KiB on standard input to the compiled example. Keep private records on their original machine. Inspect returns only a digest and option count. Replay returns two digests, the `stripped` decision and the `stripped_shape` alternative. The latter combines centered scores, a blank intercept, Unicode character count divided by 32 and whitespace-delimited word count divided by six. Both keep the original order and display a nonblank winner at probability 0.60 or above with margin at least 0.15. Neither uses the numbered prompt's scores. See the [synthetic parity tests](../rust/examples/phrase_replay/tests.rs).

### Compare a display rule on cached adapted choices

Capture the compact readout with the engine and the live adapted handle that made the decision. Do this before invalidation. The engine checks the handle generation. Capture checks the model, runtime and exact token mapping against the engine profile. Pair the diagnostic with its actual request at collection time. Keep the readout private.

```rust,ignore
use sidepull::research::choice_replay::{ChoiceReadout, ChoiceTrial};

let saved = ChoiceReadout::capture(&engine, &handle, &response["diagnostics"][id])?;
let private_record = serde_json::to_vec(&saved)?;
let readout: ChoiceReadout = serde_json::from_slice(&private_record)?;
let trial: ChoiceTrial = serde_json::from_slice(&trial_bytes)?;
let scores = trial.compare(&readout)?;
```

The trial must carry its own expected `source`. Pin the model, runtime, adapter, exact rubric, prepared prompt version, renderer version and ordered keys when fitting the trial. Reject a different source. The alternative uses `softmax(logit_scale * logits + offsets)` in key order. Both comparisons use the same `minimum_probability` and `minimum_margin`, inclusive. Winning `abstain_key` or missing either threshold yields `displayed: None`. A caller can compare the two displayed choices to its references without a worker.

The two version fields have separate meanings. `prompt_version` identifies the prepared layout (`unridden-rubric-first-v1`). `renderer_version` identifies the worker template (`sidepull-glimmer-choice-2026-12-21-v1`), which includes the fixed Glimmer date. A rule fitted under a different date can change decisions even with the same prepared layout. The offline reader rejects earlier research records without a renderer version. Recover provenance from the exact worker receipt or recapture the readout before fitting a new trial. Never fill a missing field from the current build.

When the display thresholds also change, use `readout.compare_trials(&baseline, &candidate)?`. Each trial applies its own scale, offsets, minimum probability and minimum margin. The two trials must refer to the same readout source and designate the same abstention key. The first score is the transformed baseline. For an unchanged baseline use scale one, zero offsets and the original display thresholds.

For example, an Activity study charges two for a wrong displayed class and one for a blank on an active note. Under calibrated probabilities the expected cost of showing class `k` is `2 * (1 - p[k])`. Leaving it blank costs `1 - p[U]`. Adding `ln(2)` to the calibrated abstention logit and using a 0.50 threshold with zero minimum margin implements that comparison, with display eligible at equal cost. Keep the original 0.60 and 0.15 thresholds on the baseline. A probability after this cost adjustment is a decision score. Use the unadjusted probabilities to assess calibration.

This research helper has no persistence, serving or routing side effects. [ADR 0032](adr/0032-offline-prepared-choice-replay.md) describes the limits of offline replay.

### Match the number of visible choices

Use a separate calibration sample when one rule shows substantially fewer badges. Fix the target count with the baseline on those same cases. This fit uses no reference labels. Each readout supplied to the method must belong to one pinned source.

```rust,ignore
let fit = candidate.match_display_count(&calibration, baseline_displays)?;
let trial = &fit.trial;
let comparison = held_out.compare_trials(&candidate, trial)?;
```

Freeze the fitted trial before evaluating held-out cases. The target is a count on the calibration sample. It does not impose a quota on future requests. Record `requested`, `matched`, `available` and `samples`. The fitted `adjustment` adds to the existing abstention offset after logit scaling. The active ranking, probability floor and minimum margin stay fixed. This rule changes a display score and makes no probability calibration claim.

A probability floor `p` strictly between 0.5 and 1 guarantees a gap of at least `2p - 1` to the runner-up. The method rejects a stricter gap. Let `w` be the best active key and `u` the abstention key. After applying the trial, the highest additional offset that can display `w` is

```text
z[w] - z[u] + ln((1 - p) / p - sum(exp(z[j] - z[w]) for j != w, u))
```

A nonpositive logarithm argument means another active choice already takes too much probability mass. Such cases do not contribute to `available`. Equal cutoffs stay together. Pick the nearest attainable count, preferring fewer on a tie. Keep zero adjustment if the trial already attains that count. Otherwise use a midpoint between the adjacent cutoffs, or one logit outside the range at an extreme. Replay the calibration sample and reject a count that cannot be reproduced.

Use a new fit for each adapter and prompt identity. Keep any analysis combining held-out scores from separately trained folds in the experiment's own provenance ledger. The library rejects mixed adapters even if the label order is identical.

### Compare two sets of saved decisions

Freeze a manifest before collecting either run. Give each case an independent random 256-bit hex key and use it only for this comparison. Keep the keys local. Avoid hashes of text, user identifiers and other guessable inputs. Each row is a pair of that key and its own compact readout. Pin each trial separately, including the adapter expected for that run. Preserve the association between raw cases and any caller-side formatting in your own private collection record.

```rust,ignore
use sidepull::research::choice_replay::{ChoicePanel, ChoiceRun};

let panel = ChoicePanel::compare(
    &manifest,
    ChoiceRun { trial: &direct, rows: &first },
    ChoiceRun { trial: &refit, rows: &second },
)?;
let positions = panel.changed_rows().collect::<Vec<_>>();
let delta = panel.score(&references)?;
let effects = panel.effects(&references)?;
```

The zero-based positions index the frozen manifest, independent of collection order. A vote pairs the local key with a rubric key. Obtain a vote for every changed display, including changes to or from a blank. Unchanged rows can serve as decoys. Score each judge separately. If a blank replaces a wrong visible activity on an active case, the wrong and swap counts decrease by one and the miss count increases by one. Equal displays cancel, including two suppressed winners. These differences do not identify either system's absolute accuracy. See [ADR 0033](adr/0033-paired-choice-panel.md).

Use `effects` when an aggregate gain might hide a regression. It returns one row per changed display in manifest order. Each row carries its zero-based index and two outcomes. `Hit` and `CorrectBlank` are correct. `Spurious` is a visible badge on an unclear case. `Swap` is the wrong badge on an active case and counts in both wrong and swap totals. `Missed` is a blank on an active case.

For sender-level analysis, join these positions to private groups locally. Give unchanged rows zero paired effect and retain their groups and denominators. Run this for each judge independently before averaging. A hit becoming a swap under one judge can look like a swap becoming a hit under the other. Both matter even when the totals cancel. The types carry no text, class names, case keys or sender IDs. A row position can still link back to a private record through its manifest.

### Compare rankings at the same display count

Suppose one trial displays 24 badges and the other displays 20. Compare both at 24 and both at 20 before deciding how much of a quality change comes from selecting better rows. Keep the original comparison as well.

```rust,ignore
use sidepull::research::choice_replay::{ChoiceRanks, ChoiceRun};

let ranks = ChoiceRanks::compare(
    &manifest,
    ChoiceRun { trial: &direct, rows: &first },
    ChoiceRun { trial: &refit, rows: &second },
)?;
let positions = ranks.changed_rows();
let observed = ranks.observed.score(&references)?;
let at_first = ranks.at_original_count.score(&references)?;
let at_second = ranks.at_alternative_count.score(&references)?;
```

Collect votes on the union returned by `changed_rows()`. A row can enter this set even when both gates originally agreed. For each trial, rank by the largest active probability after scale and offsets, keeping the abstention key in the denominator. At its own count the ranked selection must reproduce the trial's actual displays. A nonmonotone margin gate can fail this check. A tie across a cutoff or between a selected row's best active keys also fails. Ties completely inside or outside a selected group are fine when selected keys are unique.

The example below also accepts `rank-changes` and `rank-score`. The first returns the union for blinded selection. The second returns three standard score objects under `observed`, `at_original_count` and `at_alternative_count`. Missing votes affect only comparisons where the row changed. Read the bounds separately. This diagnostic uses the entire batch to set counts. Use `match_display_count` on a separate calibration sample to fit a fixed intercept. See [ADR 0034](adr/0034-paired-display-counts.md).

### Bound the impact of uncertain references

Use `bounds` to see whether an unresolved case could reverse the comparison. Pass only the trusted votes and one integer value per outcome. This example reports the change in total cost, with lower values preferred.

```rust,ignore
use sidepull::research::choice_replay::ChoiceOutcome;

let range = panel.bounds(&trusted, |outcome| match outcome {
    ChoiceOutcome::Hit | ChoiceOutcome::CorrectBlank => 0,
    ChoiceOutcome::Missed => 1,
    ChoiceOutcome::Spurious | ChoiceOutcome::Swap => 2,
})?;
```

For each changed display without a trusted vote the panel tries every allowed reference, including the blank. Both runs share that reference. It takes the smallest and largest alternative-minus-original difference on that case, then sums the endpoints. A badge becoming a blank contributes between -2 and +1. A blank becoming a badge contributes between -1 and +2. Different notes can have different references. The range is exact under those assumptions. It says nothing about sampling uncertainty or the reliability of the trusted votes.

`unresolved` counts only changed cases without a trusted reference. Duplicate, unknown and out-of-rubric votes fail even on unchanged rows. `score` and `effects` still require every changed display to have a reference.

### Check how many reference corrections matter

Use `panel.revision_bounds(&votes, k, cost)` to ask what the paired difference could be if at most `k` of the supplied votes changed. Each missing vote is independently free and does not consume a correction. The output still reports how many changed displays have no vote. Revisions on unchanged displays never affect the result. Zero revisions gives the same bounds as `panel.bounds(&votes, cost)`.

For each supplied vote on a changed display the method finds the smallest and largest possible paired effects over the rubric. The lower endpoint takes the `k` largest decreases from observed effects. The upper endpoint takes the `k` largest increases. Each endpoint is attainable because cases can be revised independently. For example, a cost interval strictly below zero after two revisions means any two corrections still leave the alternative cheaper on that panel. This sensitivity calculation assigns no likelihood to a mistake. A shared reference error affecting several cases consumes one revision per affected case.

### Run the saved choice comparison

The [choice-panel example](../rust/examples/choice_panel.rs) reads two independently frozen `ChoiceTrial` files and one JSON object on standard input. It uses no model, network, engine or service. Test it with `cargo +1.95.0 test --locked --example choice-panel`. Keep the real inputs and output on the machine holding the private readouts. Use a local copy of the compiled example there. A remote build runner should receive only source and synthetic fixtures.

```sh
choice-panel changes original.json alternative.json < blinded.json
choice-panel score original.json alternative.json < voted.json
```

Supply the following fields together in the input object.

| Field | Value |
| --- | --- |
| `manifest` | Array of unique, opaque row keys in the precommitted order |
| `original` and `alternative` | Each is an array of `[row_key, choice_readout]` pairs covering exactly the manifest. Use the complete serialized `ChoiceReadout` with its captured source and raw logits. Collection orders can differ. |
| `references` | Optional array of `[row_key, rubric_key]` pairs from one judge. Omit it when selecting changes. |
| `max_revisions` | Optional nonnegative integer number of supplied references that could change, zero by default |

Run `changes` before collecting labels. It returns only the case count and zero-based positions of changed displays. Keep the positions local. Shuffle the items with controls and remove identifying information before any separately authorized review. A trial must come from the original study. Copying provenance from an unrelated saved score invalidates the comparison.

Run `score` separately for each judge. All differences are alternative minus original. `observed_delta` is null until each changed decision has a vote. `cost_delta` and `hit_delta` give exact total ranges for all missing votes and the specified revision budget. One wrong display costs two, a miss costs one and a correct decision costs zero. A swap is one wrong display. Bounds describe possible scores under other labels, without estimating the probability of those changes. The example returns only aggregates and static error messages.

## Refit calibration for a new prompt identity

A calibration table binds to `model_sha256`, `runtime_sha256` and
`prompt_version`. Startup refuses a table when any of them is missing or
different ([ADR 0012](adr/0012-calibrated-confidence-on-the-wire.md)). A
rebuilt Glimmer worker reports `sidepull-glimmer-choice-2026-12-21-v1`, so it
refuses tables fitted for `unridden-gemma-choice-v1`. It also refuses tables
that name the prepared identity `unridden-rubric-first-v1`, because calibration
covers ordinary questions only. Don't edit `prompt_version` in an old table.
Its temperatures came from logits for a different prompt.

You need `jq`, a worker bundle (`BUNDLE`) and the GGUF (`MODEL`). Choose
`--allow-cpu` for CPU inference or `--allow-gpu` for the Linux GPU path,
which checks the NVIDIA GPU and `systemd --user` session before starting.
The suite runner loads its own copy of the model. Check that there is
enough memory for it alongside any running server.

For custom settings, call `sidepull::research::run_usecase_suites_with_config` from
Rust with a copy of the `NativeConfig` you deploy. Set `calibration_table` and
`gate_config` to `None` in that copy. With the old table still set, the engine
won't start. Then continue from step 2.

1. Collect labeled observations with the worker and model you will serve.
   `--out` must be a new directory.

   ```sh
   cargo build --locked --release --features server,cli --bin sidepull
   target/release/sidepull research run-usecase-suites \
     --suites examples/usecases \
     --manifest "$BUNDLE/build.json" --model-path "$MODEL" \
     --out outputs/glimmer-refit --allow-gpu
   jq .errored_cases outputs/glimmer-refit/run.json
   jq -r '.response.diagnostics[]?.prompt_version' \
     outputs/glimmer-refit/observations.jsonl | sort | uniq -c
   ```

   Expect zero errored cases and only the new identity. The table doesn't
   record the device or the server's `--context`, `--batch`, `--ubatch`,
   `--threads`, `--batched` and `--batched-context` settings, so use the same
   values here. The defaults match. The runner has `--threads`, `--batched`,
   `--batched-context` and a `--batch-size` that sets both batch sizes. To
   change the others, use `run_usecase_suites_with_config`.
2. Fit one temperature for each question type and option count. `--out` must
   be a new file.

   ```sh
   target/release/sidepull fit-calibration \
     --observations outputs/glimmer-refit/observations.jsonl \
     --out models/calibration/glimmer.json
   ```

   Read the printed `warnings`. A bucket with fewer than 10 samples uses the
   temperature for its question type. The checked-in suites have only three
   two-option choices, so add
   [suites from your own task](usecase-suites.md) if you serve those.
3. Validate on held-out data. With one model, pass the same file twice.

   ```sh
   target/release/sidepull evaluate-gate \
     --primary outputs/glimmer-refit/observations.jsonl \
     --secondary outputs/glimmer-refit/observations.jsonl \
     --out outputs/glimmer-refit/gate.json
   ```

   The command scores each suite with temperatures fitted on the other suites.
   Under `calibration_held_out_leave_one_suite_out`, compare `raw` with
   `calibrated` for calibration error, Brier score and `gold_nll`. Lower is
   better. Use at least two suites. With one suite the command splits by
   question, so questions from the same case can land in both the fit and the
   held-out part. Ignore the escalation results here because they compare the
   run with itself. To measure escalation, pass a second model's run of the
   same suites as `--secondary`.
4. Load the table and check the binding. Stop the old server first, or pass
   another `--port` and use it in the `curl` command. If the old server still
   holds the port, the new one fails to start and `curl` reaches the old one.

   ```sh
   target/release/sidepull serve --manifest "$BUNDLE/build.json" \
     --model-path "$MODEL" --gpu \
     --calibration-table models/calibration/glimmer.json
   curl -s http://127.0.0.1:8090/v1/models | jq '.models[0].calibration'
   ```

   For CPU inference, omit `--gpu` from the server command.
   Run `curl` from another terminal. Embedded hosts set
   `NativeConfig.calibration_table` and read `engine.models()`.

`fit-calibration` sets the table's `status` to
`fitted_requires_held_out_validation`. With `?diagnostics=true`, the server
repeats it for each question as `calibration.table_status` under `diagnostics`.
No command changes it. If you accept the held-out report, set
`status` to `validated_on_held_out` yourself and keep the report with the
table. Refit whenever the model, worker bundle or prompt identity changes.

## Run the standalone server

Build once from the repository root. The server uses the same verified
worker bundle as the library. It accepts schema 1 absolute and schema 2
relocatable manifests. A supplied `--worker` must resolve to the manifest
executable. New builds run `sidepull-worker` or `sidepull-snapshot-worker`.
[Existing bundles](migration.md#worker-names-and-upgrades) run their original
executables. The default log for native stderr is `/tmp/llama-server.log`.

```sh
cargo build --locked --release --features server
target/release/sidepull-server --manifest "$BUNDLE/build.json" \
  --model-path "$MODEL" --model-sha256 "$MODEL_SHA256" --port 8090
```

`sidepull-server` takes flags directly, while `sidepull serve` exposes the same
server as a CLI subcommand with `--log-level`. A copy of the validated OpenAPI
schema lives at [docs/openapi.json](openapi.json) (the retired Python server
remains available at tag `v0.9.0`; see
[ADR 0021](adr/0021-retire-application-python.md)). Use `--uds` with an unused Unix socket path
in a private directory, or use the loopback TCP default. After a UDS host
exits, remove its inactive socket before reusing that path. Use one supervisor
per deployment. Do not start a second copy of a resident model when switching
hosts. The servers have no built-in authentication. Check `--help` for model,
shard, batching, request and startup timeout options. GPU use requires
explicit `--gpu` and a compatible runtime.

| Mode | Flags | Public routes |
| --- | --- | --- |
| v1 | default | Health, v1 models, decisions and systemone |
| Snapshots only | `--snapshots --no-v1` | Health, v2 models, snapshot create, metadata, delete, vectors, decisions, state evaluations and rider. v1 discovery is empty and decisions unavailable |
| Both engines | `--snapshots` | v1 and v2. Loads two independent workers |
| Context gateway | `--snapshots --no-v1 --gateway` | Health, v1 models, contexts and decisions only |

For snapshot modes pass `--snapshot-manifest`, `--snapshot-store-dir` and
`--snapshot-profile split18-30-v1` or `full-v1`. The library equivalent is
`Snapshots::start(SnapshotConfig)` in `sidepull::snapshots`. Use `create`,
`metadata`, `decide`, `state_eval`, `vectors`, `delete` and `close`. Only
`ride` can generate and requires an advertised rider worker. Readout depth
comes from `profile()["n_layer"]`. A dead snapshot worker makes health
checks return 529 during recovery. The replacement must match the original
handshake and reloads durable state on demand. Split parents promote without steering.
Branches can steer only on an advertising split worker. The Rust service refuses early readout and tuned-lens workers. Use
`sidepull research` and `sidepull bench` (`--features cli` or
`--features server,cli`) for offline research, qualification, and benchmark
runs.

The gateway links a dedicated snapshot engine. It implements explicit
contexts, cookie-scoped automatic reuse, a bounded queue and 32-question
batches up to 64 questions. Its fingerprint uses the embedded backend
identity, and backend HTTP time is zero. Gateway handles are process-local.
Use `sidepull gateway` (`--features server,cli`) for a separate HTTP or UDS
upstream and configurable queue or session policies. To mount routes in another Axum 0.8 host, enable
`server` and choose `router(Arc<Engine>)`, `snapshot_router(Option<Arc<Engine>>,
Arc<Snapshots>)` or `gateway_router(Arc<Snapshots>)`. Keep the public
gateway separate from raw v2 routes.

## Cutover and rollback

1. Keep the same trusted manifest, weights, execution settings and prompt
   version across upgrades. If using calibration, supply `--calibration-table`
   and optionally `--gate-config`. A missing or mismatched model, runtime or
   prompt binding prevents startup. If one of them has to change, finish steps
   1 to 3 of the [refit guide](#refit-calibration-for-a-new-prompt-identity)
   first.
2. Quiesce the old server. Back up a durable snapshot directory before
   transferring it. Use a single writer. The store reads schema 2 manifests
   and validates identity and file integrity. Memory snapshots and gateway
   cookies must be recreated. Test a copy before switching a live store.
3. Compare discovery, prompt hashes, logits, answer order, usage, gate
   results and failure bodies on representative inputs. Check saved branches
   in A, B, A order. Compare timings separately.
   For Muse Glimmer, [compare the two releases](upgrade-comparison.md) on the
   public cases first.
4. Application Python was retired after tag `v0.9.0`
   ([ADR 0021](adr/0021-retire-application-python.md)). Any legacy Python
   rollback requires checking out tag `v0.9.0`. Discard prepared handles on
   restart.

## Verification

Run the CPU suite from the repository root:

```sh
cargo +1.95.0 fmt --check
cargo +1.95.0 clippy --locked --all-targets --all-features -- -D warnings
cargo +1.95.0 test --locked
cargo +1.95.0 test --locked --all-features
cargo +1.95.0 build --locked --features server --bins --examples
cargo +1.95.0 build --locked --features server,cli --bin sidepull --bin sidepull-fixture-worker
./target/debug/sidepull validate parity --fixture
SIDEPULL_FIXTURE_WORKER=./target/debug/sidepull-fixture-worker \
  ./target/debug/sidepull validate parity --fixture --binary ./target/debug/examples/parity
```

The parity check uses pure-Rust deterministic JSONL fixtures and verifies both
ordinary and prepared Muse Glimmer decisions with zero Python dependencies. It
also supports a separately authorized real Glimmer run. Use a release build for
large GGUF files. The check loads one worker at a time and compares raw logits
exactly. Choose `--allow-cpu` or `--allow-gpu` for a real model.
The [legacy parity rule](upgrade-comparison.md#prepared-questions) also
applies to `validate parity --binary`.

```sh
cargo build --locked --release --features server,cli --bin sidepull
cargo build --locked --release --example parity
target/release/sidepull validate parity --allow-gpu \
  --binary target/release/examples/parity \
  --manifest "$BUNDLE/build.json" --model "$MODEL"
```

CPU fixtures check protocol and orchestration. Hardware equivalence and
task accuracy require separate validation with the deployed weights.
