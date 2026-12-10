# ---- stage 1: build llama-server (Vulkan backend) -------------------------
FROM ubuntu:26.04 AS builder
# glslc is REQUIRED by llama.cpp's Vulkan build (shader compiler);
# glslang-tools/spirv-headers are supporting tooling.
RUN apt-get update && apt-get install -y --no-install-recommends \
        git cmake g++ make libvulkan-dev glslc glslang-tools spirv-headers ca-certificates \
    && rm -rf /var/lib/apt/lists/*
ARG LLAMA_CPP_REPO=https://github.com/ggml-org/llama.cpp.git
RUN git clone --depth 1 "$LLAMA_CPP_REPO" /src/llama.cpp
RUN cmake -B /src/llama.cpp/build -S /src/llama.cpp \
        -DGGML_VULKAN=ON -DGGML_CUDA=OFF -DGGML_HIP=OFF \
        -DBUILD_SHARED_LIBS=OFF -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /src/llama.cpp/build --target llama-server -j "$(nproc)"

# ---- stage 2: openhalogen runtime ------------------------------------------
# Same base as the builder on purpose: a binary compiled against Ubuntu 26.04's
# glibc will not run on an older runtime (GLIBC_2.43 not found). python:3.12-slim
# (Debian bookworm) is too old; a matching Ubuntu base keeps the ABI consistent.
FROM ubuntu:26.04
# mesa-vulkan-drivers provides the RADV ICD for AMD GPUs (incl. Strix Halo);
# drop it for a CPU-only image. libgomp1 is the OpenMP runtime llama-server
# links against — without it the binary dies with rc=127 at load.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-venv mesa-vulkan-drivers libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
COPY --from=builder /src/llama.cpp/build/bin/llama-server /usr/local/bin/llama-server
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY openhalogen ./openhalogen
RUN pip install --no-cache-dir .
# mount your registry at /config/models.yaml (see examples/models.yaml)
ENV OPENHALOGEN_CONFIG=/config/models.yaml
EXPOSE 8731
ENTRYPOINT ["openhalogen"]
CMD ["serve", "-c", "/config/models.yaml"]
