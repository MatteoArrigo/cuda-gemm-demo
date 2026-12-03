#!/usr/bin/env bash
# run_kaggle.sh — every multi-GPU measurement of the repo, on a Kaggle "GPU T4 x2" notebook (2x Tesla T4, sm_75).
#
#   bash kaggle/run_kaggle.sh            # full run (~30-45 min)
#   QUICK=1 bash kaggle/run_kaggle.sh    # smoke test + short sweeps only (~5 min), to check the setup first
#
# Everything lands in  $OUT = /kaggle/working/results_kaggle_<UTC date-time>/  and, whatever happens (success, a failed
# step, a timeout, Ctrl-C / "Stop session"), the EXIT trap packs it into  /kaggle/working/results_kaggle_<...>.tar.gz,
# which is what you download. Each step runs under `timeout`; a failing step is logged in steps.tsv and the run goes on.
# Outside Kaggle (any Linux box with >= 1 NVIDIA GPU, CUDA toolkit, Python with pip) set WORK=/some/dir.
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="${WORK:-/kaggle/working}"
STAMP="$(date -u +%Y%m%d_%H%M%S)"
OUT="$WORK/results_kaggle_$STAMP"
BUILD="${BUILD:-/tmp/cuda_gemm_build_sm75}"
QUICK="${QUICK:-0}"
mkdir -p "$OUT"
export REPO WORK OUT BUILD QUICK
STEPS="$OUT/steps.tsv"; printf "step\tstatus\tseconds\tstart_local\n" > "$STEPS"

pack() {
  local rc=$?
  echo "== packing results (exit code $rc)"
  [ -n "${CLOCKS_PID:-}" ] && kill "$CLOCKS_PID" 2>/dev/null
  cp -f "$0" "$OUT/run_kaggle.sh.copy" 2>/dev/null
  (cd "$REPO" && git rev-parse HEAD > "$OUT/git_commit.txt" 2>/dev/null; git status --short > "$OUT/git_status.txt" 2>/dev/null)
  tar -czf "$WORK/results_kaggle_$STAMP.tar.gz" -C "$WORK" "results_kaggle_$STAMP" \
    && echo "== DOWNLOAD THIS: $WORK/results_kaggle_$STAMP.tar.gz ($(du -h "$WORK/results_kaggle_$STAMP.tar.gz" | cut -f1))"
}
trap pack EXIT
trap 'echo "== interrupted"; exit 130' INT TERM

# step NAME TIMEOUT_SECONDS command...   (stdout+stderr -> $OUT/NAME.log, status -> steps.tsv)
step() {
  local name="$1" tmo="$2"; shift 2
  echo "== [$name] $*"
  local t0=$SECONDS ts; ts="$(date +%Y/%m/%d\ %H:%M:%S)"   # local time, like nvidia-smi timestamps in gpu_clocks.csv
  if declare -F "$1" >/dev/null; then   # a shell function: `timeout` needs a process, so run it in a child bash
    timeout --signal=INT --kill-after=30 "$tmo" bash -c "$(declare -f "$1"); $(printf '%q ' "$@")" > "$OUT/$name.log" 2>&1
  else
    timeout --signal=INT --kill-after=30 "$tmo" "$@" > "$OUT/$name.log" 2>&1
  fi
  local rc=$?
  local st=OK; [ $rc -eq 124 ] && st=TIMEOUT; [ $rc -ne 0 ] && [ $rc -ne 124 ] && st="FAIL($rc)"
  printf "%s\t%s\t%d\t%s\n" "$name" "$st" $((SECONDS - t0)) "$ts" >> "$STEPS"
  echo "   -> $st in $((SECONDS - t0)) s   (tail of $name.log:)"; tail -n 4 "$OUT/$name.log" | sed 's/^/      /'
  return $rc
}

# ---------------------------------------------------------------- 1. environment discovery
env_info() {
  echo "### date (UTC)"; date -u
  echo "### uname"; uname -a
  echo "### nvidia-smi"; nvidia-smi
  echo "### nvidia-smi -L"; nvidia-smi -L
  echo "### topology (how the GPUs are connected: PIX/PXB/PHB/NODE/SYS = PCIe paths, NV# = NVLink)"; nvidia-smi topo -m
  echo "### clocks / power limits"; nvidia-smi --query-gpu=index,name,pci.bus_id,clocks.max.sm,clocks.max.mem,power.limit,pcie.link.gen.max,pcie.link.width.max,pcie.link.gen.current,pcie.link.width.current --format=csv
  echo "### nvcc"; (command -v nvcc && nvcc --version) || /usr/local/cuda/bin/nvcc --version
  echo "### cmake"; cmake --version 2>/dev/null || echo "cmake missing"
  echo "### python"; python3 --version; python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'nccl', torch.cuda.nccl.version())" 2>&1
  echo "### pip nccl"; python3 -c "import nvidia.nccl, os; d=list(nvidia.nccl.__path__)[0]; print(d); print(os.listdir(d+'/lib'))" 2>&1
  echo "### nsys"; command -v nsys || echo "nsys not on PATH"
  echo "### cpu"; lscpu | head -20; nproc
  echo "### memory"; free -g
}
step env 120 env_info

# SM clock, temperature, power and active throttle reasons of every GPU, every 500 ms, for the whole run. The first
# 2x T4 run showed the two GPUs running the same GEMM up to 1.5x apart, with the gap changing over time, and recorded
# nothing that could say why. Rows are matched to steps by timestamp (steps.tsv has each step's duration).
nvidia-smi --query-gpu=timestamp,index,clocks.sm,clocks.mem,temperature.gpu,power.draw,clocks_throttle_reasons.active \
  --format=csv -lms 500 > "$OUT/gpu_clocks.csv" 2>&1 &
CLOCKS_PID=$!

# ---------------------------------------------------------------- 2. toolchain: cmake >= 3.24, NCCL headers + lib
export PATH="/usr/local/cuda/bin:$PATH"
prep() {
  set -e
  if ! cmake --version 2>/dev/null | awk 'NR==1{split($3,v,"."); exit !(v[1]>3 || (v[1]==3 && v[2]>=24))}'; then
    pip install -q "cmake>=3.24"; hash -r
  fi
  cmake --version | head -1
  # NCCL: Kaggle's PyTorch already depends on the nvidia-nccl-cu12 wheel (headers + libnccl.so.2); install it otherwise.
  python3 -c "import nvidia.nccl" 2>/dev/null || pip install -q nvidia-nccl-cu12
  local d; d=$(python3 -c "import nvidia.nccl; print(list(nvidia.nccl.__path__)[0])")
  ls "$d/include/nccl.h" "$d/lib/libnccl.so.2"
  # nccl-tests links with -lnccl, which needs an unversioned libnccl.so: make a private NCCL_HOME with that symlink.
  rm -rf /tmp/nccl_home && mkdir -p /tmp/nccl_home/lib
  ln -s "$d/include" /tmp/nccl_home/include
  ln -s "$d/lib/libnccl.so.2" /tmp/nccl_home/lib/libnccl.so.2
  ln -s "$d/lib/libnccl.so.2" /tmp/nccl_home/lib/libnccl.so
}
step prep 600 prep || { echo "toolchain preparation failed: see $OUT/prep.log"; exit 1; }
export NCCL_HOME=/tmp/nccl_home
export PATH LD_LIBRARY_PATH
export LD_LIBRARY_PATH="$NCCL_HOME/lib:${LD_LIBRARY_PATH:-}"

# ---------------------------------------------------------------- 3. build (multi-GPU programs only)
# Architecture of GPU 0 (75 on Kaggle's T4); override with ARCH=... . Used for our build and for nccl-tests.
ARCH="${ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' .')}"
export ARCH
echo "== building for sm_$ARCH"
build() {
  set -e
  cmake -S "$REPO" -B "$BUILD" -DMULTIGPU_ONLY=ON -DCMAKE_CUDA_ARCHITECTURES="$ARCH" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CUDA_COMPILER="$(command -v nvcc)" -DPython3_EXECUTABLE="$(command -v python3)"
  cmake --build "$BUILD" -j"$(nproc)"
  ls -l "$BUILD/nccl_allreduce" "$BUILD/tp_mlp"
}
step build 900 build || { echo "build failed: see $OUT/build.log"; exit 1; }
AR="$BUILD/nccl_allreduce"; TP="$BUILD/tp_mlp"
NG=$(nvidia-smi -L | wc -l)
NS="1"; [ "$NG" -gt 1 ] && NS="1 $NG"
export AR TP NG
echo "== $NG GPU(s) visible"

# ---------------------------------------------------------------- 4. smoke test (correctness on every rank, small sizes)
# NCCL_DEBUG=INFO records which transport NCCL picked between the two T4s (P2P/IPC, SHM, or via host memory).
step smoke_allreduce 300 env NCCL_DEBUG=INFO "$AR" --dtype both --min-bytes 4096 --max-bytes 1048576 --iters 3 --warmup 1
step smoke_tp_mlp    300 "$TP" --m 256 --h 1024 --f 4096 --chunks 1,2 --iters 2 --warmup 1
grep -q "status=FAIL" "$OUT"/smoke_*.log && echo "!! a smoke test reported FAIL: numbers below are not to be trusted"

# ---------------------------------------------------------------- 5. all-reduce bandwidth: ours, 1 and N GPUs
MAXB=$((512 << 20)); ITERS=20
[ "$QUICK" = 1 ] && { MAXB=$((64 << 20)); ITERS=5; }
step allreduce_n"$NG" 1800 "$AR" --ngpus "$NG" --dtype both --min-bytes 4096 --max-bytes $MAXB --iters $ITERS --warmup 5
[ "$NG" -gt 1 ] && step allreduce_n1 900 "$AR" --ngpus 1     --dtype half --min-bytes 4096 --max-bytes $MAXB --iters $ITERS --warmup 5
# The same FP16 sweep with NCCL's protocol pinned. The first run's curve had two regimes (below ~128 KB calls were
# 1.7-3.3x cheaper than the large-message alpha-beta line), attributed to NCCL switching protocol by size, unverified.
# If LL is the cheap one at small sizes and Simple the one that sets the large-message line, that explanation holds.
# NCCL_DEBUG=INFO + NCCL_DEBUG_SUBSYS=TUNING in the unpinned run logs the protocol NCCL picks for each call.
if [ "$NG" -gt 1 ]; then
  for P in LL LL128 Simple; do
    step allreduce_proto_${P}_n"$NG" 900 env NCCL_PROTO=$P "$AR" --ngpus "$NG" --dtype half --min-bytes 4096 --max-bytes $MAXB --iters $ITERS --warmup 5
  done
  step allreduce_tuning_n"$NG" 600 env NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=TUNING "$AR" --ngpus "$NG" --dtype half --min-bytes 4096 --max-bytes $((16 << 20)) --iters 2 --warmup 1
fi

# ---------------------------------------------------------------- 6. official nccl-tests (reference for our numbers)
nccl_tests() {
  set -e
  rm -rf /tmp/nccl-tests
  git clone --depth 1 https://github.com/NVIDIA/nccl-tests.git /tmp/nccl-tests
  (cd /tmp/nccl-tests && git log -1 --format="nccl-tests commit %H %cd")
  make -C /tmp/nccl-tests -j"$(nproc)" MPI=0 CUDA_HOME=/usr/local/cuda NCCL_HOME="$NCCL_HOME" \
       NVCC_GENCODE="-gencode=arch=compute_${ARCH},code=sm_${ARCH}" > /tmp/nccl-tests-build.log 2>&1 || { tail -30 /tmp/nccl-tests-build.log; exit 1; }
  ls /tmp/nccl-tests/build/all_reduce_perf
}
if step nccl_tests_build 900 nccl_tests; then
  E=512M; [ "$QUICK" = 1 ] && E=64M
  # -g NG: one process drives NG GPUs, like our benchmark. -c 1: check results. -n iters, -w warmup.
  step nccl_tests_allreduce_half  1200 /tmp/nccl-tests/build/all_reduce_perf -b 4K -e $E -f 2 -g "$NG" -d half  -c 1 -n $ITERS -w 5
  step nccl_tests_allreduce_float 1200 /tmp/nccl-tests/build/all_reduce_perf -b 4K -e $E -f 2 -g "$NG" -d float -c 1 -n $ITERS -w 5
fi

# ---------------------------------------------------------------- 7. tensor-parallel MLP (1 GPU and NG GPUs)
# Shapes: H=4096 / F=16384 (a 7B-class MLP with 4x expansion) at several token counts M, and one H=8192 / F=28672
# (70B-class) shape. --ngpus 1 gives the same code path with p = 1 (all-reduce is a local no-op) as the baseline.
# tp_mlp interleaves its modes (single, tp, serial/overlap/overlap_hp per chunk count) round by round, so GPU clock
# drift hits them alike; chunks 16 was dropped (worst in every shape of the first run).
if [ "$QUICK" = 1 ]; then SHAPES="1024,4096,16384"; else SHAPES="512,4096,16384 2048,4096,16384 8192,4096,16384 4096,8192,28672"; fi
for s in $SHAPES; do
  IFS=, read -r M H F <<< "$s"
  for n in $NS; do
    step "tp_mlp_n${n}_M${M}_H${H}_F${F}" 1800 "$TP" --ngpus "$n" --m "$M" --h "$H" --f "$F" --chunks 1,2,4,8 --iters 10 --warmup 3 \
         --timeline "$OUT/timeline_n${n}_M${M}_H${H}_F${F}.csv"
  done
done

# ---------------------------------------------------------------- 8. Nsight Systems timeline of the overlapped TP MLP
# nsys was in the Kaggle image on 2026-12-03; if it is missing, try the NVIDIA apt repository, and if that fails the
# cudaEvent timelines written by --timeline above are the fallback (scripts/plot_multigpu.py draws them).
# The traced run interleaves single, tp, serial_4, overlap_4, overlap_hp_4 (INFO order= in nsys.log), which
# scripts/nsys_tp_trace.py uses to label the iterations of the kernel trace.
nsys_try() {
  if ! command -v nsys >/dev/null; then
    (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq nsight-systems-cli) || return 3
    hash -r
  fi
  command -v nsys || { ls -d /opt/nvidia/nsight-systems*/ 2>/dev/null; return 4; }
  nsys --version
  nsys profile -t cuda,nvtx,osrt --cuda-memory-usage=false -o "$OUT/tp_mlp_overlap" --force-overwrite true \
       "$TP" --ngpus "$NG" --m 2048 --h 4096 --f 16384 --chunks 1,4 --iters 4 --warmup 1 --no-check
  nsys stats -r cuda_gpu_trace -f csv -o "$OUT/tp_mlp_overlap" "$OUT/tp_mlp_overlap.nsys-rep" || true
}
[ "$QUICK" = 1 ] || step nsys 1200 nsys_try

echo "== done. steps:"; column -t "$STEPS"
