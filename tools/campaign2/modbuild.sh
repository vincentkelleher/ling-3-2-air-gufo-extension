#!/bin/sh
# Builds the module from the synced tree against the 0.38.1 SDK and installs it into a fresh store.
set -u
STORE=/work/campaign/store-final
rm -rf "$STORE"; mkdir -p "$STORE"
GUFO_SDK_DIR=/work/ext-hip-0381/sdk GUFO_EXTENSIONS_DIR=$STORE \
  /work/ext-hip-0381/gufo extension install /work/ext-build-0381 --yes --replace-builtin \
  > /work/campaign/install.log 2>&1
echo "install_rc=$?"
grep -E "Installed|installed|error" /work/campaign/install.log | head -6
GUFO_SDK_DIR=/work/ext-hip-0381/sdk GUFO_EXTENSIONS_DIR=$STORE /work/ext-hip-0381/gufo extension list 2>&1 | head -4
ls -la $STORE/ling3_air/modules/ 2>/dev/null | head -3
sha256sum $STORE/ling3_air/modules/*.so 2>/dev/null | head -2
