#!/bin/sh
# Kernel-level accounting of one prefill pass, per kernel symbol (rocprofv3 kernel trace).
set -u
M=/models/bartowski/Ling-3.2-air-GGUF/Ling-3.2-air-Q4_K_M/Ling-3.2-air-Q4_K_M-00001-of-00003.gguf
BIN=${1:?binary}
OUT=${2:-/work/campaign/prof}
export LING3_GGUF=$M LING3_CONTEXT=4096 LING3_PREFILL_CHUNK=1 LING3_CHUNK_SIZE=1024
export LING3_PROMPT_FILE=/work/pp2048.txt
rm -rf "$OUT"; mkdir -p "$OUT"
rocprofv3 --kernel-trace --output-format csv -o "$OUT/trace" -- "$BIN" "$M" 1 \
  > "$OUT/stdout.log" 2>&1
grep -E "prefill:" "$OUT/stdout.log"
python3 - "$OUT" <<'PY'
import csv, sys, glob, collections
d = sys.argv[1]
files = glob.glob(f"{d}/trace*kernel_trace.csv") or glob.glob(f"{d}/*kernel_trace.csv")
if not files:
    print("no trace csv"); raise SystemExit
tot = collections.Counter(); cnt = collections.Counter()
for row in csv.DictReader(open(files[0])):
    name = row.get("Kernel_Name", "")
    dur = float(row["End_Timestamp"]) - float(row["Start_Timestamp"])
    short = name.split("GLOBAL__N_1")[-1][:64]
    tot[short] += dur; cnt[short] += 1
total = sum(tot.values())
print(f"total kernel time {total/1e6:.1f} ms over {sum(cnt.values())} launches")
for name, ns in tot.most_common(14):
    print(f"  {ns/1e6:8.1f} ms {cnt[name]:7d}  {name}")
PY
