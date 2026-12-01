#!/bin/sh
# Runs inside the container: interleaved A/B of the two saved binaries.
set -u
exec python3 /work/campaign/bench_ab.py "$@"
