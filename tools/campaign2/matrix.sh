#!/bin/sh
# The campaign-level benchmark matrix, as one command.
#
#   matrix.sh <label> [quick|full|deep] [arm]
#
# Covers what the campaign's gate list names beyond the per-change arms (`bench.sh`): prefill at
# 512/2048/4096/8192 rows, TG128 and TG256, decode at depths 0/512/2048/8192 (and 32768 in `full`
# mode), and the MTP pair. Knobs come from EXTRA_ENV, as everywhere else in this directory.
#
# Prefill fixtures are cut from the pinned pp2048 file: each size gets a file whose row count the
# engine reports itself, and `bench_report.py` checks rows == prompt tokens - 1 and prints the rate it
# divides, so a fixture that frames differently is rejected rather than silently changing the number.
# The decode depths above 4096 get the context they need through `engine_wrap.sh`, which honours
# LING3_CONTEXT (the older wrapper pinned 4096 and would have capped them).
set -u
L=${1:-matrix}
# `quick` (default) leaves out depth 32768: the harness fills a depth one decode step per token, so
# that arm alone costs ~22 min per run at 40 ms/token. `full` includes it.
MODE=${2:-quick}
ARM=${3:-${EXTRA_ENV:-default}}
M=/models/bartowski/Ling-3.2-air-GGUF/Ling-3.2-air-Q4_K_M/Ling-3.2-air-Q4_K_M-00001-of-00003.gguf
E=/work/campaign/engine_wrap_c2.sh
R=/work/ext-build-0381/tools/bench_report.py
SRC=/work/pp2048.txt
OUT=/work/campaign/matrix-$L
mkdir -p "$OUT"
unset LING3_PROMPT_FILE

echo "=== matrix $L arm '$ARM' $(date -Is)"

# --- prefill sizes. `$SRC` holds 3 381 rows, so anything larger has to be built by *repeating* it:
# truncating the file (what this script used to do) silently ran pp4096 and pp8192 on the same
# 3 381 rows and printed them as 8 192-row numbers. The source is repeated until the fixture is at
# least `PP * 4` bytes (~4 characters a token in English prose) and the engine's own row count is
# what the rate is divided by, so every row prints the size it actually evaluated.
for PP in 512 2048 4096 8192; do
  FILE="$SRC"
  if [ "$PP" != "2048" ]; then
    FILE="$OUT/pp-$PP.txt"
    : > "$FILE"
    while [ "$(wc -c < "$FILE")" -lt $((PP * 4)) ]; do cat "$SRC" >> "$FILE"; done
    head -c $((PP * 4)) "$FILE" > "$FILE.tmp" && mv "$FILE.tmp" "$FILE"
  fi
  env $EXTRA_ENV LING3_PREFILL_CHUNK=1 LING3_CHUNK_SIZE=1024 \
    python3 "$R" --engine "$E" --model "$M" --context $((PP + 2048)) \
    --prompt-file "$FILE" --depths 0 --steps 1 --runs ${PREFILL_RUNS:-2} --no-roofline \
    > "$OUT/pp-$PP.log" 2>&1
  printf 'pp%-6s ' "$PP"
  grep -E 'prefill min|rows in' "$OUT/pp-$PP.log" | tail -1
done

# --- decode: TG128/256 and the depth ladder. `--steps` is the generated length; the report's tg
# block runs its own 128-step arm, so TG256 comes from a separate 256-step invocation.
env $EXTRA_ENV python3 "$R" --engine "$E" --model "$M" --context 4096 \
  --depths 0 512 2048 --steps 16 --runs 2 --no-roofline > "$OUT/decode-short.log" 2>&1
grep -E '^ +[0-9]+ +[0-9.]+|tg128|decode min' "$OUT/decode-short.log"

DEPTHS="8192"
[ "$MODE" = "full" ] && DEPTHS="8192 32768"
# `deep` runs only the 32 768-depth arm, so a session that is short of a full 45-minute window can
# still fill the one row it is missing.
[ "$MODE" = "deep" ] && DEPTHS="32768"
for D in $DEPTHS; do
  C=$((D + 2048))
  env $EXTRA_ENV python3 "$R" --engine "$E" --model "$M" --context "$C" \
    --depths "$D" --steps 16 --runs 2 --no-roofline > "$OUT/decode-$D.log" 2>&1
  printf 'depth %-6s ' "$D"
  grep -E 'decode min' "$OUT/decode-$D.log" | tail -1
done

env $EXTRA_ENV python3 "$R" --engine "$E" --model "$M" --context 4096 \
  --depths 0 --steps 256 --runs 2 --no-roofline > "$OUT/tg256.log" 2>&1
printf 'tg256   '
grep -E 'decode min' "$OUT/tg256.log" | tail -1

# --- MTP on/off: the same speculative loop with the draft path on (LING3_SPEC_DRAFTS=1, which the
# test itself sets) and with plain decode interleaved, so the pair is one run's two arms rather than
# two builds. The test prints both rates and the acceptance counters.
env $EXTRA_ENV LING3_GGUF=$M LING3_CONTEXT=4096 \
  /work/ext-hip-0381/extensions/build/ling3_air/build/ling3_air_mtp_test "$M" \
  > "$OUT/mtp.log" 2>&1
printf 'mtp-on  '
grep -E 'loop:|failures|accepted' "$OUT/mtp.log" | tr '\n' ' '
printf '\nmtp-off '
# The off arm is plain decode at the same prompt: the mtp test's own greedy reference rate is
# printed beside the loop's, so "MTP on" and "MTP off" are one line each on the same state.
grep -E 'plain decode|reference' "$OUT/mtp.log" | head -1 || printf 'see decode depth-0 arm\n'
echo
echo "=== logs in $OUT"
