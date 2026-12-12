# =============================================================================
# GAFIME CUDA Source-Build Development Image
#
# This image is for maintainers who want a reproducible Linux/NVIDIA source
# build environment. It intentionally uses the same Maturin/PEP 517 build path
# as local development instead of hand-compiling backend artifacts.
#
# Usage:
#   docker build -t gafime:cuda-dev .
#   docker run --gpus all --rm gafime:cuda-dev
#
# Requirements:
#   - NVIDIA Container Toolkit for runtime GPU access
#   - Docker BuildKit recommended
# =============================================================================

ARG CUDA_IMAGE=nvidia/cuda:13.5.0-devel-ubuntu24.04@sha256:d3fa71793540a2b76ab227ee00016e754da2758b7a51b49bc8a72543af5a8bc2
FROM ${CUDA_IMAGE}

ARG EXTRA_PIP_PACKAGES=""
ARG INSTALL_CUDA_PAYLOAD=1
ARG CUDA_PAYLOAD_DIR=/tmp/gafime-cuda-payload

ENV DEBIAN_FRONTEND=noninteractive \
    VIRTUAL_ENV=/opt/gafime-venv \
    PATH="/opt/gafime-venv/bin:/root/.cargo/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-dev \
    python3-venv \
    python3-pip \
    build-essential \
    cmake \
    ninja-build \
    curl \
    git \
    ca-certificates \
    pkg-config \
    libssl-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --profile minimal --default-toolchain 1.100.1

WORKDIR /workspace/GAFIME
COPY . .

RUN python3 -m venv "$VIRTUAL_ENV" \
    && python -m pip install --upgrade \
        pip \
        setuptools \
        wheel \
        "maturin==1.16.0" \
        pybind11 \
        cmake \
    && python -m pip install --no-build-isolation -e ".[dev,sklearn,bench]" \
    && if [ "$INSTALL_CUDA_PAYLOAD" = "1" ]; then \
        python .github/scripts/stage_gpu_payload.py cuda "$CUDA_PAYLOAD_DIR" \
        && python -m pip install --no-build-isolation --no-deps "$CUDA_PAYLOAD_DIR"; \
      fi \
    && rm -rf "$CUDA_PAYLOAD_DIR" \
    && if [ -n "$EXTRA_PIP_PACKAGES" ]; then python -m pip install $EXTRA_PIP_PACKAGES; fi

HEALTHCHECK --interval=60s --timeout=20s --retries=3 \
    CMD gafime --check --backend cuda || exit 1

CMD ["gafime", "--check", "--backend", "cuda"]
