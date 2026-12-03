#!/bin/sh
# LING3_Q5K_GROUPS: the routed Q5_K `down` dot (2 layers, 768-wide rows) with its 256-element
# loop cut into the eight 32-value sub-blocks its scales are constant over, instead of
# re-deriving the sub-block's scale/minimum, nibble selection and half conversions on every
# element. The values and the association are unchanged, so it must be bit-exact; this script
# proves that on logits and tokens, prints the kernel's own time from a trace, then runs the
# interleaved A/B at the four decode depths and the golden set with the knob on.
set -u
BIN=/work/ext-hip-0381/extensions/build/ling3_air/build/ling3_air_forward_test
AB=/work/campaign/bench_ab.py
M=/models/bartowski/Ling-3.2-air-GGUF/Ling-3.2-air-Q4_K_M/Ling-3.2-air-Q4_K_M-00001-of-00003.gguf
unset LING3_PROMPT_FILE LING3_PREFILL_CHUNK LING3_CHUNK_SIZE
export LING3_GGUF=$M LING3_CONTEXT=4096

echo "=== logits and tokens, off vs on (4 steps), must be bit-identical"
for arm in 0 1; do
  env LING3_Q5K_GROUPS=$arm LING3_FINAL_LOGITS_F32="/work/campaign/q5-lg-$arm.f32" \
    "$BIN" "$M" 4 > "/work/campaign/q5-run-$arm.log" 2>&1
  grep -E '^tokens:' "/work/campaign/q5-run-$arm.log" | head -1 > "/work/campaign/q5-tok-$arm.txt"
done
if cmp -s /work/campaign/q5-tok-0.txt /work/campaign/q5-tok-1.txt; then
  echo "tokens: identical"
else
  echo "tokens: DIFFER"
  diff /work/campaign/q5-tok-0.txt /work/campaign/q5-tok-1.txt | head -4
fi
python3 - <<'PY'
from array import array
a = array('f', open('/work/campaign/q5-lg-0.f32', 'rb').read())
b = array('f', open('/work/campaign/q5-lg-1.f32', 'rb').read())
d = [abs(x - y) for x, y in zip(a, b)]
print(f'logits: {sum(1 for v in d if v != 0.0)} of {len(d)} differ, worst abs {max(d):.6g}')
PY

echo
echo "=== kernel trace, 6 steps an arm: the Q5_K dot's own ms/token"
for arm in 0 1; do
  rm -rf "/work/campaign/q5t-$arm"
  mkdir -p "/work/campaign/q5t-$arm"
  env LING3_Q5K_GROUPS=$arm rocprofv3 --kernel-trace --output-format csv \
    -o "/work/campaign/q5t-$arm/trace" -- "$BIN" "$M" 6 > "/work/campaign/q5t-$arm/stdout.log" 2>&1
  python3 - "/work/campaign/q5t-$arm" "$arm" <<'PY'
import csv, glob, sys, collections
d, arm = sys.argv[1], sys.argv[2]
files = glob.glob(f"{d}/trace*kernel_trace.csv")
tot = collections.Counter()
cnt = collections.Counter()
for row in csv.DictReader(open(files[0])):
    name = row['Kernel_Name'].split('::')[-1].split('(')[0]
    dur = (int(row['End_Timestamp']) - int(row['Start_Timestamp'])) / 1e6
    tot[name] += dur
    cnt[name] += 1
print(f"  arm {arm}: total {sum(tot.values())/6:.2f} ms/step over {sum(cnt.values())/6:.0f} launches/step")
q5 = tot.get('GemvExpertsQ5KPreRintKernel', 0.0)
print(f"  arm {arm}: Q5_K down {q5/6:.3f} ms/step ({cnt.get('GemvExpertsQ5KPreRintKernel', 0)/6:.1f} launches/step)")
for name in sorted(tot, key=tot.get, reverse=True)[:6]:
    print(f"    {tot[name]/6:7.3f} ms/step {cnt[name]/6:6.1f}/step  {name}")
PY
done

echo
echo "=== interleaved A/B at depths 0/512/2048/8192, reps 3"
python3 "$AB" --a "$BIN" --b "$BIN" --label q5k-groups --reps 3 --depths 0 512 2048 8192 \
  --context 16384 --env-a LING3_Q5K_GROUPS=0

echo
echo "=== golden set with the knob at its default (on)"
python3 /work/ext-build-0381/tools/golden_set_ids.py \
  --engine "$BIN" --llama-greedy /work/llama-greedy --model "$M" --steps 24 \
  --workdir /work/campaign 2>&1 | tail -6
