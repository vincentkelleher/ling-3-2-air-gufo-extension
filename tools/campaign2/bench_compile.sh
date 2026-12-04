#!/bin/sh
# Builds the standalone benches so a kernel change cannot silently break them.
set -u
cd /work/ext-build-0381 || exit 1
for tool in gemm_bench expert_gemm_bench mla_bench kda_bench pair_gemv_bench; do
  EXTRA=""
  [ "$tool" = "mla_bench" ] && EXTRA="src/hip/attention.hip src/hip/ops.hip src/hip/layers.hip"
  [ "$tool" = "pair_gemv_bench" ] && EXTRA="src/hip/kernels.hip"
  hipcc -O3 --offload-arch=gfx1151 tools/$tool.hip $EXTRA -I. -o /work/campaign/$tool > /work/campaign/$tool.log 2>&1
  echo "$tool rc=$? $(grep -c 'error:' /work/campaign/$tool.log) errors"
done
