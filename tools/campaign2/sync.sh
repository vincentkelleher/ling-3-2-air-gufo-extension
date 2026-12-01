#!/bin/sh
# Host-side sync of the repo into the build tree (rsync lives on the host, not in the devshell).
set -eu
rsync -a --delete --exclude .git --exclude '__pycache__' \
  /home/ai-box/Source/ling32-air-gufo/ /home/ai-box/ling32-work/ext-build-0381/
echo "sync: ok ($(find /home/ai-box/ling32-work/ext-build-0381/src -name '*.cpp' -o -name '*.hip' | wc -l) sources)"
