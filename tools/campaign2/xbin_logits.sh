#!/bin/sh
# Same prompt, two binaries, final logits compared bit for bit (a cross-binary check is exact --
# no timing noise -- so it is how a change with no knob proves it is bit-identical).
set -u
M=/models/bartowski/Ling-3.2-air-GGUF/Ling-3.2-air-Q4_K_M/Ling-3.2-air-Q4_K_M-00001-of-00003.gguf
A=${1:?arm A binary}
B=${2:?arm B binary}
STEPS=${STEPS:-4}
export LING3_GGUF=$M LING3_CONTEXT=4096
env LING3_FINAL_LOGITS_F32=/work/campaign/xa.f32 "$A" "$M" "$STEPS" >/work/campaign/xa.log 2>&1
echo "A rc=$? $(grep -c . /work/campaign/xa.log) lines"
env LING3_FINAL_LOGITS_F32=/work/campaign/xb.f32 "$B" "$M" "$STEPS" >/work/campaign/xb.log 2>&1
echo "B rc=$?"
grep -q "^tokens:" /work/campaign/xa.log && diff <(grep "^tokens:" /work/campaign/xa.log) \
  <(grep "^tokens:" /work/campaign/xb.log) >/dev/null && echo "tokens: identical" || echo "tokens: differ/absent"
python3 - <<'PY'
from array import array
a = array('f', open('/work/campaign/xa.f32','rb').read())
b = array('f', open('/work/campaign/xb.f32','rb').read())
if len(a) != len(b):
    print(f"logits: LENGTH DIFFERS {len(a)} vs {len(b)}"); raise SystemExit
differ = sum(1 for x, y in zip(a, b) if x != y)
worst = max((abs(x - y) for x, y in zip(a, b)), default=0.0)
print(f"logits: {differ} of {len(a)} differ, worst abs {worst:.6g}")
PY
