#!/usr/bin/env bash
# Install openhalogen into a virtualenv.
#
#   scripts/install.sh [--npu] [--venv DIR]
#
# --npu adds the tokenizers extra (needed only for the halogen-NPU bridge).
set -euo pipefail

VENV="${OPENHALOGEN_VENV:-$HOME/.openhalogen/venv}"
EXTRA=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --npu) EXTRA="[npu]" ;;
    --venv) VENV="$2"; shift ;;
    --venv=*) VENV="${1#--venv=}" ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
  shift
done

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "==> creating venv at $VENV"
python3 -m venv "$VENV"
"$VENV/bin/pip" install --upgrade pip wheel >/dev/null
echo "==> installing openhalogen$EXTRA from $REPO"
"$VENV/bin/pip" install "$REPO$EXTRA"

cat <<EOF

==> done.
    server:  $VENV/bin/openhalogen serve -c models.yaml
    check:   $VENV/bin/openhalogen check -c models.yaml

Next: build or locate llama-server (scripts/build-llama-cpp.sh), then see
docs/getting-started.md.
EOF
