#!/bin/sh
# Host driver: build the current ~/Source/ling32-air-gufo tree's forward_test into
# ~/ling32-work/campaign/bins/<name>.bin so it can be A/B'd later.
set -eu
NAME=$1
~/ling32-work/campaign/sync.sh >/dev/null
~/ling32-work/campaign/pod.sh build.sh nogpu 2>&1 | grep -E "build_rc|marker|error" | sed 's/^/  /'
cp /home/ai-box/ling32-work/ext-hip-0381/extensions/build/ling3_air/build/ling3_air_forward_test \
   "/home/ai-box/ling32-work/campaign/bins/$NAME.bin"
echo "saved bins/$NAME.bin"
