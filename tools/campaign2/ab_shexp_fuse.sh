#!/bin/sh
# LING3_SHEXP_FUSE: the shared expert's gate/up dots take the silu*mul (epi 2) and the down dot
# takes the residual Axpy (epi 1), so two 768-/2 560-element launches a layer disappear. The
# epilogues are the folded kernels' own float expressions, so the results must be bit-identical;
# this script proves that on logits and tokens, prints the shared/dense window, then runs the
# interleaved A/B at the four decode depths and the golden set with the knob on.
set -u
BIN=/work/ext-hip-0381/extensions/build/ling3_air/build/ling3_air_forward_test
AB=/work/campaign/bench_ab.py
M=/models/bartowski/Ling-3.2-air-GGUF/Ling-3.2-air-Q4_K_M/Ling-3.2-air-Q4_K_M-00001-of-00003.gguf
unset LING3_PROMPT_FILE LING3_PREFILL_CHUNK LING3_CHUNK_SIZE
export LING3_GGUF=$M LING3_CONTEXT=4096

echo "=== logits and tokens, off vs on (4 steps)"
for arm in 0 1; do
  env LING3_SHEXP_FUSE=$arm LING3_FINAL_LOGITS_F32="/work/campaign/sf-lg-$arm.f32" \
    "$BIN" "$M" 4 > "/work/campaign/sf-run-$arm.log" 2>&1
  grep -E '^tokens:' "/work/campaign/sf-run-$arm.log" | head -1 > "/work/campaign/sf-tok-$arm.txt"
done
if cmp -s /work/campaign/sf-tok-0.txt /work/campaign/sf-tok-1.txt; then
  echo "tokens: identical"
else
  echo "tokens: DIFFER"
fi
python3 - <<'PY'
from array import array
a = array('f', open('/work/campaign/sf-lg-0.f32', 'rb').read())
b = array('f', open('/work/campaign/sf-lg-1.f32', 'rb').read())
d = [abs(x - y) for x, y in zip(a, b)]
print(f'logits: {sum(1 for v in d if v != 0.0)} of {len(d)} differ, worst abs {max(d):.6g}')
PY

echo
echo "=== shared/dense window, 2 reps an arm"
for arm in 0 1; do
  for rep in 1 2; do
    env LING3_PROFILE=1 LING3_SHEXP_FUSE=$arm "$BIN" "$M" 16 > "/work/campaign/sf-p-$arm-$rep.log" 2>&1
    printf 'fuse=%s rep%s  ' "$arm" "$rep"
    grep -h 'profile-moe' "/work/campaign/sf-p-$arm-$rep.log" | tail -1 | sed 's/.*tokens, //'
  done
done

echo
echo "=== interleaved A/B at depths 0/512/2048/8192, reps 3"
python3 "$AB" --a "$BIN" --b "$BIN" --label shexp-fuse --reps 3 --depths 0 512 2048 8192 \
  --context 16384 --env-a LING3_SHEXP_FUSE=0

echo
echo "=== golden set with the knob at its default (on)"
python3 /work/ext-build-0381/tools/golden_set_ids.py \
  --engine "$BIN" --llama-greedy /work/llama-greedy --model "$M" --steps 24 \
  --workdir /work/campaign 2>&1 | tail -6
