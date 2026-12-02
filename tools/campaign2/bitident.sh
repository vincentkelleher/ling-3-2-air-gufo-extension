#!/bin/sh
# Proves a knob's two settings produce the same logits: dumps the final logits of the same
# run with the knob off and on and diffs them, then runs the golden set with the knob on.
set -u
M=/models/bartowski/Ling-3.2-air-GGUF/Ling-3.2-air-Q4_K_M/Ling-3.2-air-Q4_K_M-00001-of-00003.gguf
B=${BIN:-/work/ext-hip-0381/extensions/build/ling3_air/build/ling3_air_forward_test}
KNOB=${1:?usage: bitident.sh <KNOB>=<off> default=<on>}
OFF=${2:-0}
STEPS=${STEPS:-4}
export LING3_GGUF=$M LING3_CONTEXT=4096
export LING3_PREFILL_CHUNK=${LING3_PREFILL_CHUNK:-}
export LING3_CHUNK_SIZE=${LING3_CHUNK_SIZE:-}
# pod.sh forwards `LING3_PROMPT_FILE` even when it is empty, and an empty value is not an
# unset one: the harness tries to open "".
[ -z "${LING3_PROMPT_FILE:-}" ] && unset LING3_PROMPT_FILE
echo "=== logits, $KNOB=$OFF and $KNOB=1 ($STEPS steps)"
env "$KNOB"="$OFF" LING3_FINAL_LOGITS_F32=/work/campaign/lg-off.f32 "$B" "$M" "$STEPS" >/work/campaign/run-off.log 2>&1
echo "rc_off=$?"
env "$KNOB"=1 LING3_FINAL_LOGITS_F32=/work/campaign/lg-on.f32 "$B" "$M" "$STEPS" >/work/campaign/run-on.log 2>&1
echo "rc_on=$?"
grep -E "^tokens:" /work/campaign/run-off.log | head -1 > /work/campaign/tok-off.txt
grep -E "^tokens:" /work/campaign/run-on.log | head -1 > /work/campaign/tok-on.txt
if cmp -s /work/campaign/tok-off.txt /work/campaign/tok-on.txt; then
  echo "tokens: identical"; else echo "tokens: DIFFER"; diff /work/campaign/tok-off.txt /work/campaign/tok-on.txt | head -4; fi
python3 - <<'PY'
from array import array
a = array('f', open('/work/campaign/lg-off.f32','rb').read())
b = array('f', open('/work/campaign/lg-on.f32','rb').read())
if len(a) != len(b):
    print(f"logits: LENGTH DIFFERS {len(a)} vs {len(b)}"); raise SystemExit
diff = [abs(x - y) for x, y in zip(a, b)]
worst = max(diff)
count = sum(1 for d in diff if d != 0.0)
print(f"logits: {count} of {len(a)} differ, worst abs {worst:.6g}")
PY
echo
echo "=== golden set with $KNOB=1"
env "$KNOB"=1 python3 /work/ext-build-0381/tools/golden_set_ids.py \
  --engine "$B" --llama-greedy /work/llama-greedy --model "$M" --steps 24 \
  --workdir /work/campaign 2>&1 | tail -6
