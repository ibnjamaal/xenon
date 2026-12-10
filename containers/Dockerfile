# ---- stage 1: build xenon-engine (Vulkan backend) --------------------------
FROM ubuntu:26.04 AS builder
# glslc is REQUIRED by llama.cpp's Vulkan build (shader compiler);
# glslang-tools/spirv-headers are supporting tooling.
RUN apt-get update && apt-get install -y --no-install-recommends \
        git cmake g++ make libvulkan-dev glslc glslang-tools spirv-headers ca-certificates \
    && rm -rf /var/lib/apt/lists/*
ARG LLAMA_CPP_REPO=https://github.com/ggml-org/llama.cpp.git
RUN git clone --depth 1 "$LLAMA_CPP_REPO" /src/llm-src
COPY engine /src/xenon/engine
RUN cmake -B /src/xenon/engine/build -S /src/xenon/engine \
        -DXENON_LLAMA_CPP_DIR=/src/llm-src -DXENON_BACKEND=vulkan \
        -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /src/xenon/engine/build --target xenon-engine -j "$(nproc)"

# ---- stage 2: xenon runtime ------------------------------------------
# Same base as the builder on purpose: a binary compiled against Ubuntu 26.04's
# glibc will not run on an older runtime (GLIBC_2.43 not found). python:3.12-slim
# (Debian bookworm) is too old; a matching Ubuntu base keeps the ABI consistent.
FROM ubuntu:26.04
# mesa-vulkan-drivers provides the RADV ICD for AMD GPUs (incl. Strix Halo);
# drop it for a CPU-only image. libgomp1 is the OpenMP runtime the engine
# links against — without it the binary dies with rc=127 at load.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-venv mesa-vulkan-drivers libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
COPY --from=builder /src/xenon/engine/build/xenon-engine /usr/local/bin/xenon-engine
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY xenon ./xenon
RUN pip install --no-cache-dir .
# Mount your registry at /config/models.yaml (see examples/models.yaml). The
# default engines.xenon_engine ("xenon-engine") resolves to the binary installed
# above, so the stock example config works in the image as-is.
ENV XENON_CONFIG=/config/models.yaml
EXPOSE 8731
ENTRYPOINT ["xenon"]
CMD ["serve", "-c", "/config/models.yaml"]