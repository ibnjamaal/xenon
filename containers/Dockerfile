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
FROM python:3.12-slim
# mesa-vulkan-drivers provides the RADV ICD for AMD GPUs (incl. Strix Halo);
# drop it for a CPU-only image.
RUN apt-get update && apt-get install -y --no-install-recommends \
        mesa-vulkan-drivers \
    && rm -rf /var/lib/apt/lists/*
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
