#!/bin/sh
# One arm of the benchmark: decode depth 0/512/2048 (steps 16) and pp2048 prefill.
# Usage: bench.sh <label>          (knobs come from EXTRA_ENV)
set -u
M=/models/bartowski/Ling-3.2-air-GGUF/Ling-3.2-air-Q4_K_M/Ling-3.2-air-Q4_K_M-00001-of-00003.gguf
E=/work/engine_wrap_0381.sh
R=/work/ext-build-0381/tools/bench_report.py
L=${1:-arm}
echo "=== arm $L $(date -Is) knobs='${EXTRA_ENV:-}'"
env $EXTRA_ENV python3 "$R" --engine "$E" --model "$M" --depths 0 512 2048 --steps 16 \
  --runs 3 --no-roofline > "/work/campaign/bench-$L-decode.log" 2>&1
grep -E "^ +[0-9]+ +[0-9.]+|decode min|tg128" "/work/campaign/bench-$L-decode.log"
echo "=== prefill 3381 rows, chunk 1024 ($L)"
env $EXTRA_ENV LING3_PREFILL_CHUNK=1 LING3_CHUNK_SIZE=1024 python3 "$R" --engine "$E" \
  --model "$M" --prompt-file /work/pp2048.txt --depths 0 --steps 1 --runs 3 \
  --expect-prefill-rows 3381 --no-roofline > "/work/campaign/bench-$L-prefill.log" 2>&1
grep -E "^ +[0-9]+ +[0-9.]+|prefill min|rows in" "/work/campaign/bench-$L-prefill.log"
