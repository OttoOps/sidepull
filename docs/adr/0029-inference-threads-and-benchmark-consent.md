# 0029. Bound inference threads and require benchmark consent

Accepted, 2026-12-23

## Context

An upgrade recording can keep eight CPU cores busy across repeated model
loads and many prefills. The old command selected CPU whenever the GPU flag
was absent. Older parity examples ignore thread arguments and always use
eight threads, even when the host runs with fewer.

## Decision

Default to two CPU inference threads per native worker, for both decode and
batch processing. Allow an explicit positive thread count. Keep this default
independent of the machine building a bundle. Ordinary decisions and servers
keep their device selection and wire protocols.

Require an explicit device choice before a benchmark launches a local worker.
Print the work and resource settings to stderr before hashing the model. Keep
fixture runs, offline comparisons and ordinary embedded calls independent of
benchmark consent.

Use the same thread count in every phase of an upgrade recording. Before
passing a model to a parity example, check for thread support using
`--supports-threads` and empty stdin. Legacy examples exit before loading
the model. An explicit `--threads 8` permits either generation. Keep the
device flag first for legacy GPU selection and preserve the JSON payload.

## Consequences

Each enabled backend has its own thread budget. This setting does not cap
total process CPU use or change build parallelism. A smaller budget can make
a run take longer. Existing records and comparison rules stay unchanged.
For older releases, either omit prepared measurements or deliberately
use eight threads for every release being compared.
