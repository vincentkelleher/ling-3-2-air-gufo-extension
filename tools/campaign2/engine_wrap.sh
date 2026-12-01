#!/bin/sh
# The harness wrapper the campaign-2 matrix and profile runs go through.
#
# It differs from `~/ling32-work/engine_wrap_0381.sh` in one way: `LING3_CONTEXT` is taken from the
# caller, so `tools/bench_report.py --context 12288 --depths 8192` measures depth 8192 at a context
# that can hold it. The old wrapper pinned 4096, which silently caps every depth above it.
set -u
export LING3_GGUF="$1"
export LING3_CONTEXT="${LING3_CONTEXT:-4096}"
exec /work/ext-hip-0381/extensions/build/ling3_air/build/ling3_air_forward_test "$1" "$2" "${3:-}"
