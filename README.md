# CUDA GEMM from scratch — naive to Tensor Cores

Ten kernels, one optimization at a time, each verified against cuBLAS and measured on real hardware.
Part 1 is FP32 SGEMM (kernels 1–8); Part 2 is FP16 inputs with FP32 accumulation on Tensor Cores (kernels 9–10, plus cuBLAS and CUTLASS baselines).

> **Status of the evidence.** Timings, correctness, SASS and the sustained-peak measurements are real runs (CSV in `results/`).
> **Nsight Compute metrics are pending**: ncu could not read GPU counters under WSL2 (see [Profiling status](#profiling-status)). Every ncu-related field below is marked `PENDING`; claims about *why* a kernel is faster are therefore stated as the mechanism the code implements plus SASS proof, not as measured counter values.

## Hardware and toolchain (measured)
| | |
|---|---|
| GPU | NVIDIA RTX PRO 2000 Blackwell Generation **Laptop** GPU, cc 12.0 (sm_120), 8 GB, 128-bit memory bus |
| SMs / smem per SM / L2 | 26 / 100 KB (99 KB per block opt-in) / 32 MB |
| Driver / CUDA | 596.71 (WSL2 passthrough) / nvcc 12.8.93, cuBLAS 12.8, CUTLASS v3.9.2 |
| Clocks | `nvidia-smi` max SM 3090 MHz; observed 1.1–2.6 GHz under benchmark (laptop power/thermal management) |

**Roofline ceilings are measured, not quoted from a datasheet.** I do not have an official spec sheet for this exact laptop SKU and a 60 W part cannot sustain boost clocks, so `scripts/peaks.cu` measures what a register-only loop sustains (`results/peaks.json`, max of 3 runs):
FP32 FFMA **16.722 TFLOPS**, FP16 `mma.sync` with FP32 accumulate **72.799 TFLOPS**, DRAM copy **328.4 GB/s**.
(The architectural FP32 lane count is 26 SMs × 128 = 3328; the datasheet formula `3328 × 2 × boost` would give 20.6 TFLOPS at 3090 MHz, which is not sustained.) *If you want the official numbers beside these, paste them from NVIDIA's datasheet for this SKU.*

## Results at 4096³ (median over 3 interleaved rounds × 20 timed launches)
| id | kernel | TFLOPS (4096³) | % of cuBLAS (same precision) | % of measured ceiling |
|---|---|---|---|---|
| 0 | cublas_sgemm | 6.80 | 100.0 | 40.7 |
| 1 | naive | 0.13 | 1.9 | 0.8 |
| 2 | coalesced | 0.49 | 7.2 | 2.9 |
| 3 | smem_tiling | 0.88 | 13.0 | 5.3 |
| 4 | regblock_1d | 2.55 | 37.5 | 15.3 |
| 5 | regblock_2d | 5.27 | 77.5 | 31.5 |
| 6 | vectorized | 6.30 | 92.7 | 37.7 |
| 7 | warptile | 5.99 | 88.0 | 35.8 |
| 8 | async_3stage | 6.46 | 94.9 | 38.6 |
| 100 | cublas_gemmex_f16 | 26.41 | 100.0 | 36.3 |
| 101 | cutlass_f16 | 32.68 | 123.8 | 44.9 |
| 9 | wmma | 27.68 | 104.8 | 38.0 |
| 10 | mma_ptx | 30.68 | 116.2 | 42.1 |

Plots: [`docs/img/perf_vs_size.png`](docs/img/perf_vs_size.png), [`docs/img/bar_4096.png`](docs/img/bar_4096.png). Roofline: `PENDING` (needs ncu DRAM bytes).
Full data, including LLM shapes (4096×11008×4096, 4096×4096×11008, 2048×8192×8192), GPU/driver/CUDA metadata, clocks per row: [`results/full_sweep.csv`](results/full_sweep.csv). Tuning sweep: [`results/tuning_mma_ptx.csv`](results/tuning_mma_ptx.csv).

### How to read these numbers (important caveats)
* **Noisy laptop GPU.** Throughput of the *same* kernel swings 10–30% between launches and falls with sustained load (cuBLAS FP16 measured 40 TFLOPS in a short 2048³ run and 23 TFLOPS at 8192³). Only comparisons *within a size, from interleaved rounds* are meaningful; cross-size trends are confounded by throttling. Differences under ~5% are noise (e.g. kernel 6 vs 7 vs 8).
* **">100% of cuBLAS" does not mean "faster than cuBLAS in general".** On this Blackwell laptop part, `cublasGemmEx` FP16 reaches only ~36% of the measured Tensor Core ceiling; CUTLASS (32.7 TFLOPS) is the stronger reference and kernel 10 is at ~94% of it at 4096³ (not at the 8192 point, where results vary run to run).
* Naive/coalesced kernels are only run up to 4096 (hours otherwise); slow points use reduced reps (the `reps`, `warmup`, `rounds` columns say so).
* No L2 flush between launches by default (`--flush` available); small sizes are therefore partly L2-resident (32 MB L2).
* Kernel numbering differs slightly from the original plan: the vectorization and warp-tiling steps of "kernel 6" are kernels 6 and 7, so async pipeline = 8, WMMA = 9, PTX = 10.

## The steps
Row-major everywhere: `C = alpha·A·B + beta·C`, A is M×K, B K×N, C M×N. cuBLAS is column-major, so the baselines compute `Cᵀ = Bᵀ·Aᵀ` with swapped operands (`src/baselines.cuh`). FP32 baseline is `cublasSgemm` in `CUBLAS_DEFAULT_MATH` (no TF32).

### 1. Naive — [`01_naive.cuh`](src/kernels/01_naive.cuh) (0.13 TFLOPS, 1.9% of cuBLAS)
One thread per C element; `threadIdx.x` indexes the **row**, so a warp's loads of A are K floats apart and stores of C are N floats apart (uncoalesced, 32 sectors per request). Limiter: memory transactions. ncu: `PENDING`.

### 2. Coalescing — [`02_coalesced.cuh`](src/kernels/02_coalesced.cuh) (0.49, 7.2%)
`threadIdx.x` indexes the column: A is a warp-broadcast, B and C are 128-byte contiguous. Only the thread mapping changed (3.7× in this run). Next limiter: every thread still re-reads K values of A and B from global/L2.

### 3. Shared-memory tiling — [`03_smem_tiling.cuh`](src/kernels/03_smem_tiling.cuh) (0.88, 13%)
32×32 tiles of A and B staged in shared memory, reused 32×. Now shared-memory instruction throughput dominates: 2 LDS per FFMA (SASS: 32 scalar `LDS` per 33 `FFMA`, see [`docs/sass_summary.md`](docs/sass_summary.md)).

### 4. 1D register blocking — [`04_regblock_1d.cuh`](src/kernels/04_regblock_1d.cuh) (2.55, 37.5%)
Each thread computes 8 outputs of a column: one `Bs` load feeds 8 FFMAs → (8+1)/8 LDS per FFMA.

### 5. 2D register blocking — [`05_regblock_2d.cuh`](src/kernels/05_regblock_2d.cuh) (5.27, 77.5%)
8×8 outer product per thread, 128×128×8 block tile: 16 LDS per 64 FFMA. SASS: 576 FFMA in the unrolled loop, still 72 scalar `LDG`.

### 6. Vectorized loads + conflict-free layout — [`06_vectorized.cuh`](src/kernels/06_vectorized.cuh) (6.30, 92.7%)
`float4` global loads (`LDG.E.128`), A stored transposed with +4 padding so each thread's 4 rows are one `LDS.128`, and the thread→column mapping split into two 4-wide bands so a quarter-warp's `LDS.128` covers 128 contiguous bytes. SASS: 18 `LDG.E.128`, 32 `LDS.128`, 0 `LDL/STL`. Bank-conflict counters: `PENDING`.

### 7. Explicit warp tiling — [`07_warptile.cuh`](src/kernels/07_warptile.cuh) (5.99, 88%)
Block 128×128 → 8 warps of 32×64 → lanes 4×8 of 2×2 sub-tiles of 4×4. **No measurable gain over kernel 6** (within noise): reported as measured. Its value is structural: it is the hierarchy the Tensor Core kernels use.

### 8. cp.async multi-stage pipeline — [`08_async_pipeline.cuh`](src/kernels/08_async_pipeline.cuh) (6.46, 94.9%)
`cp.async.cg` (SASS `LDGSTS`) into a ring of S shared-memory stages; copy of tile k+S−1 overlaps compute on tile k. 2/3/4 stages (ids 82/8/84) are all within noise at 4096³, which suggests this FP32 kernel is already issue/compute-limited rather than latency-limited — **to be confirmed with ncu** (`PENDING`).

### 9. Tensor Cores with WMMA — [`09_wmma.cuh`](src/kernels/09_wmma.cuh) (27.7 TFLOPS, 104.8% of cuBLAS)
FP16 in, FP32 accumulate, 16×16×16 fragments, 128×128×32 block, padded shared memory, synchronous loads. SASS: 32 `HMMA`; the compiler emitted `LDSM` (ldmatrix) for the fragment loads itself.

### 10. `ldmatrix` + `mma.sync.m16n8k16` + swizzle + cp.async — [`10_mma_ptx.cuh`](src/kernels/10_mma_ptx.cuh) (30.7 TFLOPS, 116% of cuBLAS GemmEx, ~94% of CUTLASS)
XOR-swizzled shared memory (derivation in the file header) for conflict-free `ldmatrix`, `.trans` variant for B, 3-stage cp.async pipeline, tuned tile 256×128×32 / warp 64×64. SASS: 128 `HMMA`, 32 `LDSM` (including `.MT88` transposed), 24 `LDGSTS.E.BYPASS.128`, 0 spills. Tuning sweep over 8 configs + stage ablation: [`results/tuning_mma_ptx.csv`](results/tuning_mma_ptx.csv). `sm__pipe_tensor_op_hmma_cycles_active`: `PENDING`.

```mermaid
flowchart LR
  G[(global A,B fp16)] -- cp.async 16B, swizzled dst --> S[smem ring: STAGES x (A 256x32, B 32x128)]
  S -- ldmatrix.x4 / .trans --> R[fragments in registers]
  R -- mma.sync m16n8k16 --> ACC[fp32 accumulators 64x64 per warp]
  ACC -- float2 stores, alpha/beta --> C[(global C fp32)]
```

## Correctness
See [`docs/correctness.md`](docs/correctness.md): fixed seeds, whole-matrix comparison to cuBLAS, independent double-precision CPU recheck of 512 samples, K-scaled FP16 tolerance justified there.

## Profiling status
* **ncu: not collected, blocked under WSL2.** `ncu` 2025.1 (CUDA 12.8) fails with `Failed to initialize the profiler: LibraryNotLoaded` on every run. What was tried: `RmProfilingAdminOnly=0` set in the Windows registry (verified), two full Windows restarts, `--clock-control none`, `LD_LIBRARY_PATH=/usr/lib/wsl/lib`. The driver libraries load fine (`LD_DEBUG`), and the WSL driver package (596.71) contains no profiler library, so this does not look like a permission problem. Not tried: installing the CUDA toolkit and Visual Studio Build Tools on Windows to profile a native build, or a different driver. All scripts are ready (`scripts/profile_all.sh`, `ncu_extract.py`, `roofline.py`), so on a machine where ncu works this is one command. Until then **no ncu number is claimed anywhere**; the roofline plot and the `PENDING` fields stay empty.
* **nsys:** a timeline of a short benchmark run was captured (`profiles/timeline.nsys-rep`, gitignored) but under WSL2 it recorded no CUDA kernel events, so it carries no useful GPU timeline.
* **SASS:** static counts per kernel in [`docs/sass_summary.md`](docs/sass_summary.md), snippets in [`docs/sass/`](docs/sass/).

## Reproduce
```bash
export PATH=/usr/local/cuda-12.8/bin:$PATH        # CUDA >= 12.8 needed for sm_120
cmake -S . -B build-sm120 -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc
cmake --build build-sm120 -j                       # CUTLASS fetched at configure time (-DWITH_CUTLASS=OFF to skip)
./build-sm120/gemm --list
./build-sm120/gemm --kernel 10 --size 4096 --check --beta 0.5
python3 -m venv .venv && .venv/bin/pip install matplotlib pandas numpy
python3 bench/run_all.py --rounds 3 --out results/full_sweep.csv      # ~25 min
.venv/bin/python scripts/plot_perf.py results/full_sweep.csv
python3 scripts/sass_report.py build-sm120/gemm
build-sm120/peaks                                   # sustained ceilings
scripts/profile_all.sh build-sm120                  # needs GPU counters (see above)
.venv/bin/python scripts/roofline.py profiles/ncu_summary.csv results/peaks.json
```
Other GPUs: change `CMAKE_CUDA_ARCHITECTURES`. Kernels 8–10 need sm_80+; on sm_75 the `m16n8k16` path would need `m16n8k8`.

## What's next
Hopper `wgmma` + TMA (not available on this sm_120 part), a CuTe/CUTLASS 3.x port, arbitrary M/N/K via predicated tiles, epilogue fusion (bias+ReLU), a FlashAttention-style fused kernel.

## References
* S. Boehm, "How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance" — the progression of ideas (coalescing → tiling → register blocking → vectorization → warp tiling); code here is written independently.
* NVIDIA CUTLASS (v3.9.2) and its documentation on tensor-op tile hierarchies; used only as a measured baseline.
* NVIDIA CUDA C++ Programming Guide and PTX ISA: `cp.async`, `ldmatrix`, `mma.sync.m16n8k16`, WMMA.
