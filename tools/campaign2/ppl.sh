#!/bin/sh
set -u
M=/models/bartowski/Ling-3.2-air-GGUF/Ling-3.2-air-Q4_K_M/Ling-3.2-air-Q4_K_M-00001-of-00003.gguf
B=/work/ext-hip-0381/extensions/build/ling3_air/build/ling3_air_forward_test
export LING3_GGUF=$M LING3_CONTEXT=4096
for v in 0 1; do
  echo "=== LING3_DECODE_F16=$v"
  env LING3_DECODE_F16=$v /work/venv2/bin/python3 /work/ext-build-0381/tools/ppl_check.py \
    --engine "$B" --model "$M" --text /work/p1_real_1.txt --positions 24 2>&1 | tail -3
done
