# Compare Glimmer answers before an upgrade

`sidepull validate upgrade` records how one release answers a fixed set of
public prompts. `sidepull compare upgrade` reads two records and marks each
change as expected under [ADR 0025](adr/0025-glimmer-prefill.md) or as
unexpected. Use them to decide whether you can move an application that embeds
Muse Glimmer decisions, such as from 0.6.1 to 0.10.3.

The runner sends its requests to each release's own server and worker,
so it works with releases older than itself. It needs Linux or macOS.

## Record each release

1. Build the runner from this repository.

   ```sh
   cargo build --locked --release --features server,cli --bin sidepull
   ```

2. Download the server and the worker bundle of each release from the
   [releases page](https://github.com/OttoOps/sidepull/releases), check them
   against its `SHA256SUMS` file, and unpack them. Take both from the same
   release. Use `unridden-server` for v0.6.1 and v0.7.0, and
   `sidepull-server` from v0.8.0. The [worker rename](migration.md#worker-names-and-upgrades)
   came later. Use each bundle's manifest to select its worker.

3. Record each release. `HOST` is the server binary, `BUNDLE` the unpacked
   worker bundle and `MODEL` the GGUF.

   ```sh
   target/release/sidepull validate upgrade --allow-cpu \
     --host-binary "$HOST" --manifest "$BUNDLE/build.json" --model "$MODEL" \
     --hardware "Ryzen 9 9950X" --out records/0.6.1-cpu.json
   ```

Choose exactly one of `--allow-cpu` and `--allow-gpu`. Without consent the
runner exits with code 2 before reading the model or starting a host. It
prints the model, device, CPU inference threads, phases and repeats to stderr
before hashing the GGUF. It lists the host, worker and any prepared binary
before starting them. Older bundles run their original `unridden-worker`.
Large models can keep those cores busy for a long time. Press Ctrl+C to
stop the foreground run.

The runner loads the model once for cold and warm requests, then again for
fallback. The defaults are two CPU inference threads per worker, context 2048,
batch and microbatch 256, and three repeats. Use `--threads N` to override
the count. GPU runs require a Linux host with an NVIDIA GPU and a
`systemd --user` session. The preflight also prints the free GPU memory
and lists running services under `sidepull-*`, `localai-sidepull-*`,
`unridden-*` and `localai-unridden-*`. Use identical settings for both releases.

Worker versions before ADR 0025 put the current date in the prompt. The runner
sets the worker's time zone to UTC and stores the UTC date. It stops if the
date changes during a run. To see the effect of the date alone, record the same
old release on two days.

## Compare two records

```sh
target/release/sidepull compare upgrade \
  --baseline records/0.6.1-cpu.json --candidate records/0.10.3-cpu.json \
  --out records/0.6.1-to-0.10.3-cpu.json
```

The command prints a summary and exits with 0 when every change is expected, 1
when one isn't, and 2 when it can't compare the records. The records must share
the model, the cases, the device and the numeric settings.

## What a record holds

| Group | How it is measured |
| --- | --- |
| `cold` | Each question alone, so nothing is reused |
| `warm` | Questions about one long state in one request. Each reuses the state that an extra first question loaded |
| `fallback` | A `--batched` server gets 32 questions that don't fit its context and answers them one by one. The first answer reuses nothing, so it isn't recorded |
| `prepared` | Prepared questions, cold and warm, when you pass `--prepared-binary` |

Prepared questions aren't available in the `fallback` group's batched server,
and an application that can't use them sends ordinary requests. Compare the
`prepared` rows with the `cold` rows of the same case to see how the two paths
differ.

Each row has the prompt identity and hash, the token count and its samples. A
sample has the raw label logits, the selected label and the reused tokens.
`cold` and `warm` rows have one sample per repeat. `fallback` and prepared warm
rows have more, because each run asks those questions several times.
`repeat_noise` is the largest change of one logit between samples. The record
also has the UTC date, the digests of the server, worker, runtime and model,
and the settings. A value that a release doesn't report is `null`. Records
leave out paths, host names and logs. `--hardware` is stored as you type it.

The [cases](../rust/src/upgrade/cases.json) are the three from
[issue 138](https://github.com/OttoOps/sidepull/issues/138), five with balanced
or conditional evidence, and one long state with four questions. The report
gives the logit margin of each question, so you can see which ones were close.

### Prepared questions

Only the Rust crate offers [prepared questions](rust.md#opt-in-to-a-prepared-question),
so a server can't answer them. The `parity` example has accepted the same
JSON requests on standard input since 0.6.1. Build it from the release's
source and pass it to the runner.

```sh
cargo build --locked --release --example parity
```

Pass `--prepared-binary target/release/examples/parity` for a third model
load. Keep the default context, batch and microbatch. Current examples
honor the runner's `--threads` setting. Examples through 0.11.0 always use
eight threads, even if given a different flag. To include one, explicitly
pass **`--threads 8` on both recordings**. This authorizes eight threads in
every phase, including GPU runs. Otherwise the runner detects the
incompatible example before starting the host.

To keep the two-thread default when comparing those releases, omit
`--prepared-binary`. The record says `not_measured` for a worker that supports
prepared questions, and the comparison lists the group under `not_compared`.
Existing records retain their original settings. `compare upgrade` runs
offline and rejects mismatched thread counts.

## Which changes are expected

| Change | Expected when |
| --- | --- |
| Prompt identity | It goes from `unridden-gemma-choice-v1` to `sidepull-glimmer-choice-2026-12-21-v1` |
| Prompt hash and token count | The identity changes as above, or both records have the old identity and different dates |
| Reused tokens | The new count is the old one rounded down to a full batch, or zero below 128. Prepared questions keep their count. A change in prompt length shifts both |
| Raw label logits | No logit moved more than `--max-logit-change`, and either the prompt changed for a reason above or it is long enough for the new prefill boundary. The boundary also applies to cold answers |
| Selected label | The logit change that caused it is expected |

Everything else is unexpected. That covers a missing answer, more noise between
repeats than the old release had, and a warm answer that differs from the cold
answer to the same prompt, even if the old release had that problem too.

ADR 0025 doesn't say how far a logit may move. The default limit of 0.5 is a
choice for this report. The largest change in issue 138 was 0.213224.

The comparison looks at every repeat. The report lists every question whose
labels changed under `label_changes`, including the expected changes. Check those against your own thresholds. A pass doesn't replace
[refitting your calibration table](rust.md#refit-calibration-for-a-new-prompt-identity).
