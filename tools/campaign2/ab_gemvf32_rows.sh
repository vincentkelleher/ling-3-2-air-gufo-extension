#!/bin/sh
# LING3_GEMV_F32ROWS: the F32 GEMV (router gate dot 512x2560 = 5.2 MB, and the F32
# absorb matrices) with ROWS rows per warp and eight lines of each operand in
# flight instead of one warp per row. The per-lane accumulation order and the
# WarpSum tree are the single-row kernel's, so it must be bit-exact; this script
# proves that on logits and tokens, prints the ffn/moe window, then runs the
# interleaved A/B at the four decode depths.
set -u
BIN=/work/ext-hip-0381/extensions/build/ling3_air/build/ling3_air_forward_test
AB=/work/campaign/bench_ab.py
M=/models/bartowski/Ling-3.2-air-GGUF/Ling-3.2-air-Q4_K_M/Ling-3.2-air-Q4_K_M-00001-of-00003.gguf
unset LING3_PROMPT_FILE LING3_PREFILL_CHUNK LING3_CHUNK_SIZE
export LING3_GGUF=$M LING3_CONTEXT=4096

echo "=== ffn/moe window, rows 0/2/4/8 per warp, 2 reps"
for arm in 0 2 4 8; do
  for rep in 1 2; do
    env LING3_PROFILE=1 LING3_GEMV_F32ROWS=$arm "$BIN" "$M" 16 > "/work/campaign/gr-$arm-$rep.log" 2>&1
    printf 'rows=%s rep%s  ' "$arm" "$rep"
    grep -h 'profile-moe' "/work/campaign/gr-$arm-$rep.log" | tail -1 | sed 's/.*tokens, //'
    printf '            step '
    grep -h '^step 15' "/work/campaign/gr-$arm-$rep.log" | sed 's/.*in //'
  done
done

echo
echo "=== logits and tokens, rows 0 vs 2/4/8 (4 steps), must be bit-identical"
for arm in 0 2 4 8; do
  env LING3_GEMV_F32ROWS=$arm LING3_FINAL_LOGITS_F32="/work/campaign/gr-lg-$arm.f32" \
    "$BIN" "$M" 4 > "/work/campaign/gr-run-$arm.log" 2>&1
  grep -E '^tokens:' "/work/campaign/gr-run-$arm.log" | head -1 > "/work/campaign/gr-tok-$arm.txt"
done
for arm in 2 4 8; do
  if cmp -s /work/campaign/gr-tok-0.txt "/work/campaign/gr-tok-$arm.txt"; then
    echo "rows=$arm tokens: identical"
  else
    echo "rows=$arm tokens: DIFFER"
    diff /work/campaign/gr-tok-0.txt "/work/campaign/gr-tok-$arm.txt" | head -4
  fi
done
python3 - <<'PY'
from array import array
base = array('f', open('/work/campaign/gr-lg-0.f32', 'rb').read())
for arm in (2, 4, 8):
    cur = array('f', open(f'/work/campaign/gr-lg-{arm}.f32', 'rb').read())
    d = [abs(x - y) for x, y in zip(base, cur)]
    print(f'rows={arm} logits: {sum(1 for v in d if v != 0.0)} of {len(d)} differ, worst abs {max(d):.6g}')
PY

echo
echo "=== interleaved A/B at depths 0/512/2048/8192, reps 3"
python3 "$AB" --a "$BIN" --b "$BIN" --label gemv-f32rows2 --reps 3 --depths 0 512 2048 8192 \
  --context 16384 --env-b LING3_GEMV_F32ROWS=2
python3 "$AB" --a "$BIN" --b "$BIN" --label gemv-f32rows4 --reps 3 --depths 0 512 2048 8192 \
  --context 16384 --env-b LING3_GEMV_F32ROWS=4
python3 "$AB" --a "$BIN" --b "$BIN" --label gemv-f32rows8 --reps 3 --depths 0 512 2048 8192 \
  --context 16384 --env-b LING3_GEMV_F32ROWS=8
