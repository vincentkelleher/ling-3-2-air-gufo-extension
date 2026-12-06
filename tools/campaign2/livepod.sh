#!/bin/sh
# The model directories under ~/Models are symlinks into /mnt/ai-secondary-dsk/models, so that
# path is bind-mounted too (see pod.sh).
exec podman run --rm --security-opt label=disable --cgroups=split --ulimit memlock=-1:-1 \
  --device /dev/kfd --device /dev/dri --group-add keep-groups \
  -v gufo-nix:/nix \
  -v /home/ai-box/Inference/ling-3-2-air/runtime:/gufo:ro \
  -v /home/ai-box/Inference/ling-3-2-air/runtime/ext:/ext:ro \
  -v /home/ai-box/ling32-work:/work \
  -v /home/ai-box/Models:/models:ro \
  -v /mnt/ai-secondary-dsk/models:/mnt/ai-secondary-dsk/models:ro \
  -e GUFO_EXTENSIONS_DIR=/ext -e LING3_GGUF=/models/bartowski/Ling-3.2-air-GGUF/Ling-3.2-air-Q4_K_M/Ling-3.2-air-Q4_K_M-00001-of-00003.gguf \
  -p 127.0.0.1:8147-8148:8147-8148 \
  --entrypoint /bin/sh docker.io/nixos/nix:latest -c "exec sh /work/campaign/live.sh"
