# syntax=docker/dockerfile:1.7
FROM debian:bookworm-slim AS nemo
ARG NEMO_VERSION=0.3.0
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
    && rm -rf /var/lib/apt/lists/*
RUN set -eux; \
    archive="nemo-speech-${NEMO_VERSION}-linux-x86_64-cuda.tar.gz"; \
    base="https://github.com/NVIDIA/NeMo-Speech.cpp/releases/download/v${NEMO_VERSION}"; \
    curl -fL --retry 3 -o /tmp/nemo.tar.gz "${base}/${archive}"; \
    curl -fL --retry 3 -o /tmp/nemo.sha256 "${base}/${archive}.sha256"; \
    expected=$(awk 'NR==1{print $1}' /tmp/nemo.sha256); \
    echo "${expected}  /tmp/nemo.tar.gz" | sha256sum -c -; \
    mkdir -p /tmp/extract /opt/nemo-speech; \
    tar -xzf /tmp/nemo.tar.gz -C /tmp/extract; \
    root=/tmp/extract; \
    set -- /tmp/extract/*; \
    if [ "$#" -eq 1 ] && [ -d "$1" ]; then root="$1"; fi; \
    cp -a "$root/." /opt/nemo-speech/; \
    test -x /opt/nemo-speech/bin/nemo-speech

FROM nvidia/cuda:12.4.1-devel-ubuntu22.04 AS cuda

FROM rust:1.95-bookworm AS builder
ARG CUDA_ARCH=75

COPY --from=cuda /usr/local/cuda /usr/local/cuda

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        clang \
        libclang-dev \
        pkg-config \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

ENV LIBCLANG_PATH=/usr/lib/llvm-14/lib \
    CUDAToolkit_ROOT=/usr/local/cuda \
    CMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH} \
    PATH=/usr/local/cuda/bin:$PATH \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64

WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY src ./src
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    cargo build --release --locked --features cuda \
    && cp /src/target/release/rs_sub_stt /rs_sub_stt \
    && mkdir -p /cuda-libs \
    && ln -s /opt/nemo-speech/lib/libcublas.so.12 /cuda-libs/libcublas.so.12 \
    && ln -s /opt/nemo-speech/lib/libcublasLt.so.12 /cuda-libs/libcublasLt.so.12 \
    && ln -s /opt/nemo-speech/lib/libcudart.so.12 /cuda-libs/libcudart.so.12

FROM mwader/static-ffmpeg:latest AS ffmpeg

FROM gcr.io/distroless/cc-debian12

COPY --from=builder /rs_sub_stt /app/rs_sub_stt/rs_sub_stt
COPY --from=builder /cuda-libs /opt/cuda-libs
COPY --from=nemo /opt/nemo-speech /opt/nemo-speech
COPY --from=ffmpeg /ffmpeg /usr/local/bin/ffmpeg
COPY --from=ffmpeg /ffprobe /usr/local/bin/ffprobe
COPY templates /app/rs_sub_stt/templates
COPY static /app/rs_sub_stt/static
COPY config /app/rs_sub_stt/config

WORKDIR /app/rs_sub_stt
ENV TRANSCRIPTOR_WEB_ROOT=/app/rs_sub_stt \
    TRANSCRIPTOR_MODELS_DIR=/app/rs_sub_stt/models \
    TRANSCRIPTOR_SETTINGS=/app/rs_sub_stt/config/settings.json \
    TRANSCRIPTOR_JOBS=/app/rs_sub_stt/jobs \
    TRANSCRIPTOR_OUTPUT_DIR=/app/rs_sub_stt/resultados \
    NEMO_BIN=/opt/nemo-speech/bin/nemo-speech \
    FFMPEG=/usr/local/bin/ffmpeg \
    FFPROBE=/usr/local/bin/ffprobe \
    LD_LIBRARY_PATH=/opt/cuda-libs \
    HOST=0.0.0.0 \
    PORT=8000

EXPOSE 8000
ENTRYPOINT ["/app/rs_sub_stt/rs_sub_stt"]
CMD ["serve"]
