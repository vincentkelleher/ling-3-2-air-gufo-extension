#!/bin/sh
# Correctness gate: ctest, golden set, operator suite.
set -u
# An empty LING3_PROMPT_FILE (passed through by pod.sh) makes the harness try to open "" .
[ -z "${LING3_PROMPT_FILE:-}" ] && unset LING3_PROMPT_FILE
unset LING3_PREFILL_CHUNK LING3_CHUNK_SIZE 2>/dev/null || true
M=/models/bartowski/Ling-3.2-air-GGUF/Ling-3.2-air-Q4_K_M/Ling-3.2-air-Q4_K_M-00001-of-00003.gguf
B=/work/ext-hip-0381/extensions/build/ling3_air/build/ling3_air_forward_test
export LING3_GGUF=$M LING3_CONTEXT=4096
echo "=== ctest -R '^ling3_air'"
ctest --test-dir /work/ext-hip-0381 -R '^ling3_air' 2>&1 | tail -8
echo
echo "=== golden set (24 steps)"
LING3_GGUF=$M python3 /work/ext-build-0381/tools/golden_set_ids.py \
  --engine "$B" --llama-greedy /work/llama-greedy --model "$M" \
  --steps 24 --workdir /work/campaign 2>&1 | tail -6
echo
echo "=== operator suite"
cd /work/ext-build-0381 || exit 1
# Only the translation units: gemm_wmma/wmma_iu8/wmma_f16 are include-only headers.
hipcc -O3 --offload-arch=gfx1151 tests/operator_gpu_test.cpp -I. \
  src/hip/kernels.hip src/hip/layers.hip src/hip/attention.hip src/hip/moe.hip \
  src/hip/ops.hip src/hip/vision.hip \
  -o /work/campaign/opgpu > /work/campaign/opgpu-build.log 2>&1
echo "opgpu build_rc=$?"
LING3_GGUF=$M /work/campaign/opgpu > /work/campaign/opgpu.log 2>&1
echo "opgpu run_rc=$?"
grep -E "FAIL|failures" /work/campaign/opgpu.log | head -20
