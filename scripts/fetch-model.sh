#!/usr/bin/env bash
# Download a GGUF model from Hugging Face into a local models dir.
#
#   scripts/fetch-model.sh <output.gguf> <repo> <filename> [--revision REF]
#
# Example:
#   scripts/fetch-model.sh ~/models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
#       bartowski/Qwen3-4B-Instruct-2507-GGUF Qwen3-4B-Instruct-2507-Q4_K_M.gguf
#
# Uses plain curl (no dependencies). Set HF_TOKEN to download gated repos.
set -euo pipefail

if [[ $# -lt 3 ]]; then
  sed -n '2,12p' "$0"
  exit 2
fi

OUT="$1"; REPO="$2"; FILE="$3"; shift 3
REV="main"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --revision) REV="$2"; shift ;;
    --revision=*) REV="${1#--revision=}" ;;
  esac
  shift
done

URL="https://huggingface.co/$REPO/resolve/$REV/$FILE"
mkdir -p "$(dirname "$OUT")"

echo "==> downloading $URL"
if [[ -n "${HF_TOKEN:-}" ]]; then
  curl -fL --retry 3 -H "Authorization: Bearer $HF_TOKEN" -o "$OUT.part" "$URL"
else
  curl -fL --retry 3 -o "$OUT.part" "$URL"
fi
mv "$OUT.part" "$OUT"
echo "==> saved: $OUT ($(du -h "$OUT" | cut -f1))"
echo "    register it in models.yaml under models: with backend llamacpp"
