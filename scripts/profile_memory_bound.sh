#!/usr/bin/env bash
# Nsight Compute (--set full) for the memory-bound kernels of Part "memory-bound inference kernels", then extraction.
#   usage: scripts/profile_memory_bound.sh [build-dir]       (ncu >= 2026.1 + GPU counters, see docs/gemm_walkthrough.md)
# ncu flushes caches between replay passes (--cache-control all, the default), the same "from DRAM" regime as the
# benchmarks. Each case profiles ALL kernels of one implementation (e.g. split kernel + combine, or the 3 unfused kernels);
# the extractor sums their durations and DRAM bytes. Reports: profiles/mb_*.ncu-rep (gitignored);
# summary: profiles/ncu_memory_bound.csv (committed).
set -euo pipefail
BUILD=${1:-build-sm120}
NCU=${NCU:-/opt/nvidia/nsight-compute/2026.1.1/ncu}
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}
mkdir -p profiles
prof() {   # name, kernel regex, launch count, command...
  local name=$1 rx=$2 cnt=$3; shift 3
  echo "== $name"
  $NCU --set full -k "regex:$rx" --launch-count "$cnt" -f -o "profiles/mb_$name" "$@" > /dev/null
}
DEC="$BUILD/decode --hq 32 --reps 1 --warmup 0"
prof dec_v1_b1_g4_32k    "paged|combine" 1 $DEC --impl v1 --b 1 --hkv 8 --d 128 --ctx 32768
prof dec_v2_b1_g4_32k    "paged|combine" 2 $DEC --impl v2 --b 1 --hkv 8 --d 128 --ctx 32768
prof dec_v3_b1_g4_32k    "paged|combine" 2 $DEC --impl v3 --b 1 --hkv 8 --d 128 --ctx 32768
prof dec_v2_b32_g8_8k    "paged|combine" 2 $DEC --impl v2 --b 32 --hkv 4 --d 128 --ctx 8192
prof dec_v3_b32_g8_8k    "paged|combine" 2 $DEC --impl v3 --b 32 --hkv 4 --d 128 --ctx 8192
prof dec_v2_b8_g8_d64_1k "paged|combine" 2 $DEC --impl v2 --b 8 --hkv 4 --d 64 --ctx 1024
prof dec_v3_b8_g8_d64_1k "paged|combine" 2 $DEC --impl v3 --b 8 --hkv 4 --d 64 --ctx 1024
# PyTorch SDPA baselines on the same cases (same pool layout; K/V already gathered, as in the benchmark). Only the
# SDPA call is captured: torch_decode.py --profile brackets it with cudaProfilerStart/Stop.
TORCH_PY=${TORCH_PY:-$HOME/venv-torch/bin/python}
if [ -x "$TORCH_PY" ]; then
  tprof() {   # name, op, config
    echo "== $1"
    $NCU --set full --profile-from-start off -f -o "profiles/mb_$1" "$TORCH_PY" bench/torch_decode.py --configs "$3" --only "$2" --profile > /dev/null
  }
  tprof dec_cudnn_b1_g4_32k torch_sdpa_cudnn "1,32,8,128,32768,16"
  tprof dec_flash_b1_g4_32k torch_sdpa_flash "1,32,8,128,32768,16"
  tprof dec_cudnn_b32_g8_8k torch_sdpa_cudnn "32,32,4,128,8192,16"
  tprof dec_flash_b32_g8_8k torch_sdpa_flash "32,32,4,128,8192,16"
fi
GEMV="$BUILD/gemv --reps 1 --warmup 0"
for M in 1 16; do
  prof gemv_w4_m${M}_11008x4096     "wq_gemm" 1 $GEMV --impl w4  --m $M --n 11008 --k 4096
  prof gemv_fp8_m${M}_11008x4096    "wq_gemm" 1 $GEMV --impl fp8 --m $M --n 11008 --k 4096
  prof gemv_cublas_m${M}_11008x4096 "."       1 $GEMV --impl cublas --m $M --n 11008 --k 4096
done
NORM="$BUILD/norm --reps 1 --warmup 0 --t 4096 --h 4096"
prof norm_fused_4096   "fused_add"                        1 $NORM --impl fused
prof norm_unfused_4096 "add_kernel|rmsnorm|quant_fp8"     3 $NORM --impl unfused
# T = 1024: the unfused intermediates (h, y: 8 MB each) fit in the 32 MB L2 -> DRAM bytes show whether they stay there
NORM1K="$BUILD/norm --reps 1 --warmup 0 --t 1024 --h 4096"
prof norm_fused_1024   "fused_add"                        1 $NORM1K --impl fused
prof norm_unfused_1024 "add_kernel|rmsnorm|quant_fp8"     3 $NORM1K --impl unfused
if [ -x "$TORCH_PY" ]; then          # Inductor's generated kernel(s) for the same op, at both hidden sizes
  for H in 4096 8192; do
    echo "== norm_compile_4096x$H"
    $NCU --set full --profile-from-start off -f -o "profiles/mb_norm_compile_4096x$H" "$TORCH_PY" bench/torch_norm.py \
         --configs "4096,$H" --only torch_compile --profile > /dev/null
  done
fi
python3 scripts/ncu_memory_bound.py profiles/mb_*.ncu-rep > profiles/ncu_memory_bound.csv
echo "wrote profiles/ncu_memory_bound.csv"
