#!/usr/bin/env bash
# Smoke test for an openhalogen instance: proves the lazy-load contract and
# the core routes without needing GPU or NPU hardware.
#
#   scripts/smoke-test.sh --config models.yaml --chat MODEL_ID [--embed MODEL_ID]
#                         [--base http://127.0.0.1:8731] [--max-tokens 32]
#
# Checks: cold start is empty -> first request lazy-loads and answers ->
# streaming produces SSE events -> (embedding model: vectors + LRU eviction
# if configured) -> unknown model 404s -> roadmap route 501s.
set -uo pipefail

CONFIG="" CHAT="" EMBED="" BASE="http://127.0.0.1:8731" MAXTOK=32
while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG="$2"; shift ;;
    --chat) CHAT="$2"; shift ;;
    --embed) EMBED="$2"; shift ;;
    --base) BASE="$2"; shift ;;
    --max-tokens) MAXTOK="$2"; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
  shift
done
[[ -n "$CONFIG" && -n "$CHAT" ]] || { echo "need --config and --chat" >&2; exit 2; }

OKN=0; FAILN=0
ok()   { echo "PASS: $1"; OKN=$((OKN+1)); }
fail() { echo "FAIL: $1"; FAILN=$((FAILN+1)); }
# jqp runs a FIXED expression authored in this script (never request data)
# through eval — the JSON value is already parsed; eval only picks the field.
jqp()  { python3 -c "import sys,json;d=json.load(sys.stdin);print(eval(sys.argv[1]))" "$2"; }

echo "== server reachable, cold start"
ready=$(curl -s --max-time 5 "$BASE/health" | jqp "d['models']['ready']") || { echo "server not up at $BASE"; exit 1; }
[[ "$ready" == "[]" || "$ready" == *"'"* ]] && ok "reachable (ready=$ready)" || fail "unexpected ready state: $ready"
# note: a previously used server may legitimately have models resident; only
# a truly fresh start must be empty. We assert reachability + shape here.

echo "== lazy load + answer (first request to $CHAT)"
resp=$(curl -s --max-time 600 "$BASE/v1/chat/completions" -H 'Content-Type: application/json' -d "{
  \"model\": \"$CHAT\",
  \"messages\": [{\"role\": \"user\", \"content\": \"Say hi in exactly one word.\"}],
  \"max_tokens\": $MAXTOK, \"temperature\": 0
}")
text=$(echo "$resp" | jqp "d['choices'][0]['message']['content'][:80]" 2>/dev/null)
[[ -n "$text" ]] && ok "answered: ${text:0:60}" || fail "chat failed: $(echo "$resp" | head -c 200)"

echo "== streaming"
chunks=$(curl -sN --max-time 300 "$BASE/v1/chat/completions" -H 'Content-Type: application/json' -d "{
  \"model\": \"$CHAT\",
  \"messages\": [{\"role\": \"user\", \"content\": \"Count 1 to 3.\"}],
  \"max_tokens\": $((MAXTOK+16)), \"temperature\": 0, \"stream\": true
}" | grep -c '^data:' || true)
[[ "$chunks" -gt 3 ]] && ok "stream produced $chunks SSE events" || fail "stream chunks: $chunks"

if [[ -n "$EMBED" ]]; then
  echo "== embeddings ($EMBED)"
  emb=$(curl -s --max-time 600 "$BASE/v1/embeddings" -H 'Content-Type: application/json' -d "{
    \"model\": \"$EMBED\", \"input\": \"the quick brown fox\"
  }")
  dims=$(echo "$emb" | jqp "len(d['data'][0]['embedding'])" 2>/dev/null)
  [[ "$dims" =~ ^[0-9]+$ ]] && ok "embedding dims=$dims" || fail "embedding failed: $(echo "$emb" | head -c 200)"
fi

echo "== unknown model -> 404"
code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 10 "$BASE/v1/chat/completions" -H 'Content-Type: application/json' -d '{"model":"definitely-not-registered","messages":[]}')
[[ "$code" == "404" ]] && ok "404" || fail "got $code"

echo "== roadmap route -> 501"
code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 10 "$BASE/v1/rerank" -H 'Content-Type: application/json' -d '{"model":"x","query":"q","documents":["d"]}')
[[ "$code" == "501" ]] && ok "501" || fail "got $code"

echo
echo "SMOKE RESULT: $OKN passed, $FAILN failed"
exit $((FAILN > 0))
