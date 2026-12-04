#!/bin/sh
# The D5 verification pass: the chunked two-row pass against two sequential token steps, with
# `LING3_VERIFY_PAIR` (the narrow-batch prepared/pair dot path in `PrefillChunk`) on and off, and
# the exactness assertions both ways.
set -u
M=/models/bartowski/Ling-3.2-air-GGUF/Ling-3.2-air-Q4_K_M/Ling-3.2-air-Q4_K_M-00001-of-00003.gguf
B=/work/ext-hip-0381/extensions/build/ling3_air/build/ling3_air_mtp_test
unset LING3_PROMPT_FILE
cmake --build /work/ext-hip-0381 --target ling3_air_mtp_test --parallel 20 \
  > /work/campaign/mtp-build.log 2>&1
echo "build_rc=$? errors=$(grep -c 'error:' /work/campaign/mtp-build.log)"
run() {
  env LING3_GGUF=$M LING3_CONTEXT=4096 LING3_SPEC_TIMING=1 $1 "$B" > /work/campaign/mtp-$2.log 2>&1
  echo "=== $2 (rc=$?)"
  grep -E "^\[spec\] rows|^\[spec\] draft|loop:|failures" /work/campaign/mtp-$2.log | tail -5
}
run "LING3_VERIFY_SEQ=1" seq
run "LING3_VERIFY_SEQ=0" chunk
run "LING3_VERIFY_SEQ=0 LING3_VERIFY_PAIR=0" chunk-tile
