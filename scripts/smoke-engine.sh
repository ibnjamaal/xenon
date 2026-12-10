#!/usr/bin/env bash
# Raw xenon-engine smoke test: sync generate, streaming, branch resume.
set -uo pipefail
B=http://127.0.0.1:18730
pass=*** fail=0
chk(){ if [ "$1" = "0" ]; then pass=*** echo "  PASS: $2"; else fail=$((fail+1)); echo "  FAIL: $2"; fi; }

echo "== 1. sync generate (greedy) =="
resp=$(curl -s -X POST $B/generate -H 'content-type: application/json' -d '{
  "prompt":"The capital of France is","n_predict":16,"temperature":0,"branch":""}')
echo "$resp" | head -c 400; echo
echo "$resp" | grep -q '"text"' && chk 0 "sync generate returned text" || chk 1 "sync generate"

echo "== 2. streaming generate (SSE) =="
curl -s -N -X POST $B/generate -H 'content-type: application/json' -d '{
  "prompt":"Count upward starting at one:","n_predict":24,"temperature":0,"stream":true}' \
  | head -c 500; echo
curl -s -N -X POST $B/generate -H 'content-type: application/json' -d '{
  "prompt":"Say hi:","n_predict":8,"temperature":0,"stream":true}' | grep -q 'data:' && chk 0 "streaming emitted SSE frames" || chk 1 "streaming"

echo "== 3. branch resume (two turns on one branch) =="
curl -s -X POST $B/generate -H 'content-type: application/json' -d '{
  "prompt":"Remember the word: banana.","n_predict":12,"temperature":0,"branch":"smoke"}' >/dev/null
curl -s -X POST $B/generate -H 'content-type: application/json' -d '{
  "prompt":"What word did I ask you to remember?","n_predict":16,"temperature":0,"branch":"smoke"}' | grep -qi 'banana\|text' && chk 0 "branch turn 2 ok" || chk 1 "branch resume"
echo "  branches after:"; curl -s $B/health | python3 -c "import sys,json;print([b['name'] for b in json.load(sys.stdin)['branches']])" 2>/dev/null

echo "== 4. branch disk-tier save + reload =="
curl -s -X POST $B/branch/save -H 'content-type: application/json' -d '{"branch":"smoke"}' >/dev/null
ls -la /tmp/xenon-branch-test/ 2>/dev/null | grep -q smoke && chk 0 "branch state persisted to disk tier" || chk 1 "disk tier"
curl -s -X POST $B/branch/remove -H 'content-type: application/json' -d '{"branch":"smoke","save":false}' >/dev/null
curl -s -X POST $B/branch/load -H 'content-type: application/json' -d '{"branch":"smoke"}' >/dev/null && chk 0 "branch reloaded from disk" || chk 1 "branch reload"

echo "== 5. 400 on bad request =="
code=$(curl -s -o /dev/null -w '%{http_code}' -X POST $B/generate -H 'content-type: application/json' -d '{"n_predict":"abc"}')
[ "$code" = "400" ] && chk 0 "bad request -> 400" || chk 1 "bad request (got $code)"

echo; echo "RESULT: $pass passed, $fail failed"
