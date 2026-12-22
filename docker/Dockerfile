# Sidepull, CUDA 13 flavor: the Rust CLI/server plus a prebuilt worker bundle.
#
# The builder stage compiles the full Rust `sidepull` binary (which replaces
# `sidepull-api` via `sidepull serve ...` and also includes `gateway`, `run`,
# `worker`, and `bundle`) plus `sidepull-server` on Ubuntu 24.04 (glibc 2.39,
# matching the CUDA 13 runtime stage). Model weights are never baked in: mount
# the directory holding your GGUF at /models.
#
#   docker build -f docker/Dockerfile \
#     --build-arg BUNDLE=dist/unridden-worker-<version>-linux-x64-cuda13.tar.gz .
#   docker run --gpus all -p 8090:8090 -v /path/to/models:/models:ro <image>
#
# The runtime base carries the CUDA runtime, and the bundle carries its own
# libcudart/libcublas/libcublasLt, so the only host requirement is an NVIDIA
# driver new enough for CUDA 13 (580.65 or newer) plus the container toolkit.
FROM ubuntu:24.04 AS builder

ENV RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH="/usr/local/cargo/bin:${PATH}"

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       build-essential ca-certificates cmake curl \
    && rm -rf /var/lib/apt/lists/* \
    && curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
       | sh -s -- -y --profile minimal --default-toolchain 1.95.0

WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY rust ./rust

RUN cargo +1.95.0 build --profile dist --locked --features server,cli \
      --bin sidepull --bin sidepull-server

FROM nvidia/cuda:13.4.1-runtime-ubuntu24.04

ARG BUNDLE

# libgomp1 is the one system library the bundle does not carry: ggml's CPU
# backend links OpenMP, and the CUDA runtime image ships without it.
# ca-certificates keeps TLS working if an operator runs HTTPS tools inside the
# container. No Python runtime is installed.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /src/target/dist/sidepull /usr/local/bin/sidepull
COPY --from=builder /src/target/dist/sidepull-server /usr/local/bin/sidepull-server
RUN ln -s sidepull-server /usr/local/bin/unridden-server

WORKDIR /srv/sidepull
COPY LICENSE NOTICE ./
COPY unridden/examples/hello.json unridden/examples/api-v1-cases.json ./unridden/examples/
COPY unridden/examples/usecases/guardrail-policy-gates.json \
     unridden/examples/usecases/candidate-span-and-date-extraction.json \
     unridden/examples/usecases/passage-rerank-and-line-search.json \
     ./unridden/examples/usecases/
RUN chmod 0755 unridden unridden/examples unridden/examples/usecases \
    && chmod 0644 unridden/examples/*.json unridden/examples/usecases/*.json

# `build/api-worker/build/unridden-worker` and `build/api-worker/build.json`
# are Sidepull's defaults, so `sidepull serve` needs no worker flags.
# ADD extracts a local tar archive into the destination, so the bundle lands
# unpacked and the tarball itself never becomes a layer.
ADD ${BUNDLE} build/api-worker/

# One GGUF, mounted read-only. Override it with SIDEPULL_MODEL, UNRIDDEN_MODEL,
# or --model-path on the command line if yours is named differently.
VOLUME ["/models"]
ENV UNRIDDEN_MODEL=/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf

EXPOSE 8090
# One request at a time and no auth: put this behind something (see the
# README's Limitations) before exposing it beyond a trusted network.
# `sidepull serve` replaces the legacy `sidepull-api serve` entrypoint.
ENTRYPOINT ["/bin/sh", "-c", \
  "exec sidepull serve --gpu --host 0.0.0.0 --port 8090 \
   --model-path \"${SIDEPULL_MODEL:-$UNRIDDEN_MODEL}\" \"$@\"", "sidepull"]
