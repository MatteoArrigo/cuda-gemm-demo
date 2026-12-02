#!/usr/bin/env bash
# Collect Nsight Compute (--set full) reports for every kernel, then extract the metrics we quote.
#   usage: scripts/profile_all.sh [build-dir]        (needs GPU performance counters enabled)
# The .ncu-rep files go to profiles/ (gitignored); the extracted summary profiles/ncu_summary.csv is committed.
set -euo pipefail
BUILD=${1:-build-sm120}
# Nsight Compute >= 2026.1 is required for recent Windows drivers under WSL2 (2025.1 fails with LibraryNotLoaded).
NCU=${NCU:-/opt/nvidia/nsight-compute/2026.1.1/ncu}
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}
mkdir -p profiles
# id : kernel-name regex : problem size (naive/coalesced are profiled at 2048 - ncu replays each pass ~40x)
declare -A RX=( [1]="k01_" [2]="k02_" [3]="k03_" [4]="k04_" [5]="k05_" [6]="k06_" [7]="k07_" [8]="k08_" [9]="k09_" [10]="k10_" [11]="k10_" [1031]="k10_" [1032]="k10_" [14]="k14_" [15]="k15_" )
for id in 1 2 3 4 5 6 7 8 9 10 11 1031 1032 14 15 0 100 101; do
  size=4096; [[ $id == 1 || $id == 2 ]] && size=2048
  skip=0; [[ $id == 100 || $id == 101 ]] && skip=2   # no -k filter there: skip the 2 fp32->fp16 conversion kernels (k9/k10 are name-filtered)
  sel=(); [[ -n "${RX[$id]:-}" ]] && sel=(-k "regex:${RX[$id]}")
  printf -v nn "%03d" "$id"
  echo "== profiling kernel $id at $size"
  $NCU --set full --import-source yes "${sel[@]}" --launch-skip $skip --launch-count 1 \
      -f -o profiles/k$nn "$BUILD/gemm" --kernel $id --size $size --reps 1 --warmup 0 > /dev/null
done
python3 scripts/ncu_extract.py profiles/k*.ncu-rep > profiles/ncu_summary.csv
echo "wrote profiles/ncu_summary.csv"
