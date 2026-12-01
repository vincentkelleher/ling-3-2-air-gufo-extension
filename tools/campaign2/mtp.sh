#!/bin/sh
# The D5 baseline: does the speculative path still reproduce plain decode exactly on the current tree?
set -u
M=/models/bartowski/Ling-3.2-air-GGUF/Ling-3.2-air-Q4_K_M/Ling-3.2-air-Q4_K_M-00001-of-00003.gguf
B=/work/ext-hip-0381/extensions/build/ling3_air/build/ling3_air_mtp_test
cmake --build /work/ext-hip-0381 --target ling3_air_mtp_test --parallel 20 > /work/campaign/mtp-build.log 2>&1
echo "build_rc=$? errors=$(grep -c 'error:' /work/campaign/mtp-build.log)"
env LING3_GGUF=$M LING3_CONTEXT=4096 "$B" > /work/campaign/mtp.log 2>&1
echo "mtp_rc=$?"
grep -E "accepted|failures|FAIL|draft" /work/campaign/mtp.log | tail -8
