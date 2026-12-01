#!/bin/sh
set -u
M=/models/bartowski/Ling-3.2-air-GGUF/Ling-3.2-air-Q4_K_M/Ling-3.2-air-Q4_K_M-00001-of-00003.gguf
B=/work/ext-hip-0381/extensions/build/ling3_air/build/ling3_air_image_forward_test
export LING3_GGUF=$M LING3_MMPROJ=/models/bartowski/Ling-3.2-air-GGUF/mmproj-Ling-3.2-air-bf16.gguf
export LING3_CONTEXT=4096
"$B" "$M" "$LING3_MMPROJ" /work/campaign/test-image.png 8 > /work/campaign/img.log 2>&1
echo "rc=$?"
tail -n 14 /work/campaign/img.log
