#!/bin/sh
# Which of the two KDA fusions changes the output? Runs four knob combinations and prints the
# token stream of each.
set -u
M=/models/bartowski/Ling-3.2-air-GGUF/Ling-3.2-air-Q4_K_M/Ling-3.2-air-Q4_K_M-00001-of-00003.gguf
B=/work/ext-hip-0381/extensions/build/ling3_air/build/ling3_air_forward_test
export LING3_GGUF=$M LING3_CONTEXT=4096
for cfg in "0 0" "1 0" "0 1" "1 1"; do
  set -- $cfg
  out=$(env LING3_KDA_CONV_FUSE=$1 LING3_KDA_EPI_FUSE=$2 "$B" "$M" 4 2>&1 | grep -m1 "^tokens:")
  echo "conv=$1 epi=$2 -> $out"
done
