#!/bin/sh
# Usage: pod.sh <script-name> [args...]   -- runs /work/campaign/<script-name> in the 0.38.1 devshell
# Set NOGPU=1 to run without the GPU devices (host-only work such as compiling).
#
# The model directories under ~/Models are symlinks into /mnt/ai-secondary-dsk/models
# (moved there on 2026-12-04), so that path is bind-mounted too -- otherwise the
# /models/... LING3_GGUF path does not resolve inside the container.
set -u
SCRIPT=$1
shift || true
ARGS="$*"
if [ "${NOGPU:-0}" = "1" ]; then
  DEV=""
else
  DEV="--device /dev/kfd --device /dev/dri --group-add keep-groups"
fi
exec podman run --rm --security-opt label=disable --cgroups=split --ulimit memlock=-1:-1 \
  $DEV \
  -e NIX_CONFIG=$'experimental-features = nix-command flakes\nsandbox = false' \
  -e LING3_GGUF=/models/bartowski/Ling-3.2-air-GGUF/Ling-3.2-air-Q4_K_M/Ling-3.2-air-Q4_K_M-00001-of-00003.gguf \
  -e EXTRA_ENV="${EXTRA_ENV:-}" \
  -e LING3_PREFILL_CHUNK="${LING3_PREFILL_CHUNK:-}" \
  -e LING3_CHUNK_SIZE="${LING3_CHUNK_SIZE:-}" \
  -e LING3_PROMPT_FILE="${LING3_PROMPT_FILE:-}" \
  -v gufo-nix:/nix -v /home/ai-box/ling32-work:/work -v /home/ai-box/Models:/models:ro \
  -v /mnt/ai-secondary-dsk/models:/mnt/ai-secondary-dsk/models:ro \
  -v /home/ai-box/ling32-work/nix-cache:/root/.cache/nix \
  -w /work/gufo-src-0381 docker.io/nixos/nix:latest \
  sh -c "exec nix develop --accept-flake-config -c sh /work/campaign/$SCRIPT $ARGS"
