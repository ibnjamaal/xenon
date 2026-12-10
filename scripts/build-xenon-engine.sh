#!/usr/bin/env bash
# Build xenon-engine (which builds the llama.cpp libraries it links) for one
# backend. Nothing else in the repo needs llama.cpp; this is the engine build.
#
#   scripts/build-xenon-engine.sh [--backend cpu|vulkan|hip|cuda] [--prefix DIR]
#
# Default backend: vulkan (works on AMD iGPU/dGPU via Mesa RADV, including
# Strix Halo, with no ROCm install). Use --backend hip for the ROCm path
# (needs rocm-hip-sdk on the host).
set -euo pipefail

BACKEND="vulkan"
PREFIX=""
SRC="${XENON_LLAMA_SRC:-$HOME/workspace/xenon/llm-src}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend) BACKEND="$2"; shift ;;
    --backend=*) BACKEND="${1#--backend=}" ;;
    --prefix) PREFIX="$2"; shift ;;
    --prefix=*) PREFIX="${1#--prefix=}" ;;
    --src) SRC="$2"; shift ;;
    --src=*) SRC="${1#--src=}" ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
  shift
done

case "$BACKEND" in cpu|vulkan|hip|cuda) ;; *) echo "backend must be cpu|vulkan|hip|cuda" >&2; exit 2 ;; esac

if [[ ! -f "$SRC/CMakeLists.txt" ]]; then
  echo "==> cloning llama.cpp (shallow) into $SRC"
  mkdir -p "$SRC"
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$SRC"
fi

BUILD="$REPO/engine/build-$BACKEND"

# hip builds benefit from naming the GPU target on distro ROCm
if [[ "$BACKEND" == "hip" ]]; then
  export HSA_OVERRIDE_GFX_VERSION="${HSA_OVERRIDE_GFX_VERSION:-11.5.1}"  # Strix Halo gfx1151
  echo "==> HSA_OVERRIDE_GFX_VERSION=$HSA_OVERRIDE_GFX_VERSION"
fi

echo "==> configuring xenon-engine ($BACKEND backend, llama.cpp at $SRC)"
cmake -B "$BUILD" -S "$REPO/engine" \
  -DXENON_LLAMA_CPP_DIR="$SRC" \
  -DXENON_BACKEND="$BACKEND" \
  -DCMAKE_BUILD_TYPE=Release

echo "==> building (this compiles llama.cpp's libraries too; it takes a while)"
cmake --build "$BUILD" --target xenon-engine -j "$(nproc)"

BIN="$BUILD/xenon-engine"
echo "==> built: $BIN"
"$BIN" --version

if [[ -n "$PREFIX" ]]; then
  mkdir -p "$PREFIX/bin"
  install -m 755 "$BIN" "$PREFIX/bin/xenon-engine"
  echo "==> installed to $PREFIX/bin/xenon-engine"
  echo "    point engines.xenon_engine at it in models.yaml"
fi
