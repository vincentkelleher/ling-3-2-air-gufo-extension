#!/bin/sh
set -u
M=/models/bartowski/Ling-3.2-air-GGUF/Ling-3.2-air-Q4_K_M/Ling-3.2-air-Q4_K_M-00001-of-00003.gguf
env $EXTRA_ENV LING3_GGUF=$M /work/campaign/opgpu > /work/campaign/opgpu-env.log 2>&1
echo "rc=$?"
grep -E "grouped moe wmma (q8_0|matches|relative)" /work/campaign/opgpu-env.log | head -6
