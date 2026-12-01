#!/bin/sh
# The stage profile `tools/bytes_per_token.py` joins the engine's byte counts with.
#
#   profile_stages.sh            decode stages at the gate depths (0/512/2048/8192), one run each
#                                with LING3_PROFILE=1, and one pp2048 pass with LING3_MOE_TIMING=1
#
# Writes /work/campaign/prof-<depth>.log and /work/campaign/moe-stage.log. Depths above 4096 get the
# context they need; `engine_wrap.sh` is the wrapper that honours LING3_CONTEXT.
set -u
M=/models/bartowski/Ling-3.2-air-GGUF/Ling-3.2-air-Q4_K_M/Ling-3.2-air-Q4_K_M-00001-of-00003.gguf
BIN=/work/ext-hip-0381/extensions/build/ling3_air/build/ling3_air_forward_test
# The pod passes LING3_PROMPT_FILE through even when it is empty, and an empty value is not an unset
# one: forward_test tries to open "" and exits 2. Unset it for the decode arms.
unset LING3_PROMPT_FILE

for D in 0 512 2048 8192; do
  case $D in
    0 | 512 | 2048) C=4096 ;;
    8192) C=12288 ;;
    *) C=40960 ;;
  esac
  # The binary directly, not through tools/bench_report.py: the report parses the engine's
  # output and prints only its own summary, so the `profile:` line would be lost.
  env LING3_GGUF=$M LING3_CONTEXT=$C LING3_DEPTH=$D LING3_PROFILE=1 \
    "$BIN" "$M" 16 > "/work/campaign/prof-$D.log" 2>&1
  printf 'depth %-5s ' "$D"
  grep -E '^profile:' "/work/campaign/prof-$D.log" | tail -1
done

# One pp2048 pass with the routed stage timed per chunk. The MoE event pair brackets the routed
# gather only, so this is the prefill number the decode 103 GB/s is compared against.
export LING3_GGUF=$M LING3_CONTEXT=4096 LING3_PREFILL_CHUNK=1 LING3_CHUNK_SIZE=1024
export LING3_PROMPT_FILE=/work/pp2048.txt LING3_MOE_TIMING=1
"$BIN" "$M" 1 > /work/campaign/moe-stage.log 2>&1
echo "--- prefill moe per chunk"
grep -E '^\[moe\]|prefill:' /work/campaign/moe-stage.log | tail -8
