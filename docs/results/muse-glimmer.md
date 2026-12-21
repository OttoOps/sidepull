# Muse Glimmer 1.5 30B on the seven Sidepull suites

On one RTX 5090, Glimmer NVFP4 answered 1,211 of 1,286 questions correctly
in sequential mode. With batching enabled it answered 1,217 correctly and
the median request took 31.4 ms less. These results cover the ordinary v1
decision path. Inspan's [prepared questions](../rust.md#opt-in-to-a-prepared-question)
use a different prompt order and cache.

## What was measured

Each pass evaluated [seven hand-written suites](../usecase-suites.md)
with 241 requests and 1,286 questions. The median and p95 describe time
per request, including every question in it. Model startup is excluded.
Both Glimmer passes completed all requests with zero generated tokens and
callbacks disabled.

| Glimmer mode | Choice | Noul | Score | Overall | Median | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential | 378/400 | 755/782 | 78/104 | 1,211/1,286 (94.17%) | 198.8 ms | 461.1 ms |
| Batched | 384/400 | 755/782 | 78/104 | 1,217/1,286 (94.63%) | 167.4 ms | 385.9 ms |

Choice must select the expected key. Noul uses a 0.5 threshold. Score
counts an exact match on the most probable level. The API still returns
the expected value. Choice accounts for the net gain of six correct answers. All 1,286 questions in the batched run used batched evaluation.

## How Gemma compares

The [earlier Gemma 4 26B-A4B runs](batched-mode.md#the-seven-suites-in-batched-mode)
used the same 241 states, ordered questions and gold answers on an RTX 5090.

| Gemma mode | Correct | Median | p95 |
| --- | ---: | ---: | ---: |
| Sequential | 1,197/1,286 (93.08%) | 182.9 ms | 512.0 ms |
| Batched | 1,192/1,286 (92.69%) | 153.1 ms | 456.0 ms |

Glimmer got 14 more questions right sequentially and 25 more with batching.
Gemma had the lower median in both modes. Glimmer had the lower p95.
Each configuration ran once. The models, quantizations and worker builds
changed between the September Gemma and December Glimmer runs. These
measurements cannot isolate the effect of the weights or predict latency
on another task.

## Identifying the Glimmer runs

The December 18 runs used the same model, native executable, shared state
prefix and batch size of 256. Batched evaluation reserved 8,192 context
cells. The seven checked-in suite files match the SHA-256 digests recorded
before the Glimmer runs.

- Model: [Muse-Glimmer-1.5-30B-NVFP4.gguf](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/blob/2dd5a0f81302c37277e463196ef0f0fe71d331ee/Muse-Glimmer-1.5-30B-NVFP4.gguf)
- Model SHA-256: `5d663ba8062efe86452504283ce17ade96e9696582b7a2e82a712dfb21308a24`
- Worker SHA-256: `1f56c9e3d867b0a01de24c403997a3788070796b2859969403ea5672669730f4`
- Experimental llama.cpp revision: `8e0ada4d3a1fd96d24d327634b6e03d0172760a8`

The experimental harness recorded a Gemma compatibility ID in both Glimmer
runs. The native load logs identify Muse Glimmer, and every question's
diagnostics record the NVFP4 file hash above. The current Glimmer API ID
is `local-muse-glimmer-unridden-v1`.

## Run the suites on a current build

Follow the [Glimmer quick start](../../README.md#quick-start) through the
model download. Leave the server stopped so the evaluation owns the GPU.
The [current worker](../adr/0018-llama-release-pin.md) uses a different
llama.cpp build. Record the results as a new measurement.

```bash
uv run python -m scripts.unridden.run_usecase_suites \\
  --suites unridden/examples/usecases \\
  --model-path models/Muse-Glimmer-1.5-30B-NVFP4.gguf \\
  --out outputs/glimmer-sequential --allow-gpu
uv run python -m scripts.unridden.run_usecase_suites \\
  --suites unridden/examples/usecases \\
  --model-path models/Muse-Glimmer-1.5-30B-NVFP4.gguf \\
  --out outputs/glimmer-batched --allow-gpu --batched
```

Choose new output directories for each run. Compare `run.json` for identity,
`summary.json` for aggregate results and `observations.jsonl` for each answer.
Use sequential execution when you need sibling isolation or prepared questions.
