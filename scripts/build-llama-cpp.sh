#!/usr/bin/env bash
# Build llama-server (the open inference engine openhalogen drives) from source.
#
#   scripts/build-llama-cpp.sh [--cpu|--vulkan|--rocm|--cuda] [--prefix DIR]
#
# Default: --vulkan (works on AMD iGPUs/dGPUs via Mesa RADV, including Strix
# Halo's 8060S; no ROCm stack needed). --cpu is the safest fallback.
set -euo pipefail

FLAG="--vulkan"
PREFIX=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --cpu) FLAG="--cpu" ;;
    --vulkan) FLAG="--vulkan" ;;
    --rocm) FLAG="--rocm" ;;
    --cuda) FLAG="--cuda" ;;
    --prefix) PREFIX="$2"; shift ;;
    --prefix=*) PREFIX="${1#--prefix=}" ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
  shift
done

SRC="${OPENHALOGEN_LLAMA_SRC:-$HOME/workspace/llama.cpp}"
JOBS="$(nproc)"

mkdir -p "$SRC"
if [[ ! -f "$SRC/CMakeLists.txt" ]]; then
  echo "==> cloning llama.cpp (shallow) into $SRC"
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$SRC"
fi

CMAKE_FLAGS=(-DGGML_CUDA=OFF -DGGML_HIP=OFF -DBUILD_SHARED_LIBS=OFF -DCMAKE_BUILD_TYPE=Release)
case "$FLAG" in
  --cpu)    CMAKE_FLAGS+=(-DGGML_VULKAN=OFF) ;;
  --vulkan) CMAKE_FLAGS+=(-DGGML_VULKAN=ON) ;;
  --rocm)   CMAKE_FLAGS+=(-DGGML_VULKAN=OFF -DGGML_HIP=ON) ;;
  --cuda)   CMAKE_FLAGS+=(-DGGML_VULKAN=OFF -DGGML_CUDA=ON) ;;
esac

echo "==> configuring ($FLAG) in $SRC/build"
cmake -B "$SRC/build" "${CMAKE_FLAGS[@]}" -S "$SRC"
echo "==> building llama-server with $JOBS jobs"
cmake --build "$SRC/build" --target llama-server -j "$JOBS"

BIN="$SRC/build/bin/llama-server"
echo "==> built: $BIN"
"$BIN" --version 2>/dev/null | head -2 || true

if [[ -n "$PREFIX" ]]; then
  mkdir -p "$PREFIX/bin"
  install -m 755 "$BIN" "$PREFIX/bin/llama-server"
  echo "==> installed to $PREFIX/bin/llama-server"
  echo "    point engines.llama_server at it in models.yaml"
fi
