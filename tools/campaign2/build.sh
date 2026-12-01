#!/bin/sh
# Rebuild the extension targets from the synced tree.
set -u
find /work/ext-hip-0381/extensions -name '*.o' -path '*ling3*' -delete 2>/dev/null
cmake --build /work/ext-hip-0381 --target ling3_air_forward_test ling3_air_dot_test \
  ling3_air_mtp_test --parallel 20 > /work/campaign/build.log 2>&1
echo "build_rc=$?"
grep -E "error:" /work/campaign/build.log | head -20
echo "warnings: $(grep -cE 'warning:' /work/campaign/build.log)"
B=/work/ext-hip-0381/extensions/build/ling3_air/build/ling3_air_forward_test
ls -la "$B" 2>/dev/null
if grep -qF "engine: chunked prefill failed" "$B" 2>/dev/null; then
  echo "marker: present (build picked up the sources)"
else
  echo "marker: ABSENT -- do not trust measurements"
fi
