#!/bin/sh
# Live check of the deployed module: /ready, a greedy Paris request, then the restore suite on its
# own port (the suite starts its own server, so ours must be gone first).
set -u
M=/models/bartowski/Ling-3.2-air-GGUF/Ling-3.2-air-Q4_K_M/Ling-3.2-air-Q4_K_M-00001-of-00003.gguf
PORT=${PORT:-8148}
RESTORE_PORT=${RESTORE_PORT:-8147}
GUFO=/gufo/gufo
"$GUFO" serve --host 127.0.0.1 --port "$PORT" --sessions 1 --max-connections 8 \
  --model "$M" --served-model-name ling3-air --context 4096 --max-tokens 256 \
  --log-progress > /work/campaign/live-serve.log 2>&1 &
SRV=$!
for i in $(seq 1 120); do
  if curl -fsS "http://127.0.0.1:$PORT/ready" >/dev/null 2>&1; then echo "ready: 200 after ${i}s"; break; fi
  sleep 2
done
echo "=== module the server loaded"
grep -oE "ling3_air[^\"]*\.so|source: module[^,]*" /work/campaign/live-serve.log | head -3
echo "=== Paris"
curl -s -H 'content-type: application/json' "http://127.0.0.1:$PORT/v1/chat/completions" \
  -d '{"model":"ling3-air","messages":[{"role":"user","content":"The capital of France is"}],"max_tokens":64,"temperature":0}' \
  > /work/campaign/paris.json
grep -o '"content":"[^"]*"' /work/campaign/paris.json | head -2
echo "paris mentions: $(grep -c Paris /work/campaign/paris.json)"
grep -o '"prompt_tokens_per_second":[0-9.]*' /work/campaign/paris.json | head -1
kill $SRV 2>/dev/null
wait $SRV 2>/dev/null
sleep 3
echo "=== restore suite"
/work/venv2/bin/python3 /work/ext-build-0381/tools/check_http_restore.py --gufo "$GUFO" \
  --model "$M" --port "$RESTORE_PORT" 2>&1 | tail -8
echo "=== done"
