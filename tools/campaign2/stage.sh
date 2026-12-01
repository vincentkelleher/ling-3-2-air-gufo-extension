#!/bin/sh
# One prefill pass with the stage timers on, for a named binary.
set -u
M=/models/bartowski/Ling-3.2-air-GGUF/Ling-3.2-air-Q4_K_M/Ling-3.2-air-Q4_K_M-00001-of-00003.gguf
BIN=${1:?binary}
LABEL=${2:-run}
export LING3_GGUF=$M LING3_CONTEXT=4096 LING3_PREFILL_CHUNK=1 LING3_CHUNK_SIZE=1024
export LING3_PROMPT_FILE=/work/pp2048.txt LING3_MOE_TIMING=1 LING3_MLA_TIMING=1
"$BIN" "$M" 1 2>&1 | grep -E "^\[(moe|mla)\]|prefill:" | sed "s/^/$LABEL /"
