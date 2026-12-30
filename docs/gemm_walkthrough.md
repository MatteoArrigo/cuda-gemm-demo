# GEMM walkthrough — naive to Tensor Cores (full detail)

> Detailed, step-by-step companion to the project [README](../README.md): every kernel, its ncu/SASS evidence, caveats, stretch features and the WSL2 profiling story.

Ten kernels, one optimization at a time, each verified against cuBLAS and measured on real hardware.
Part 1 is FP32 SGEMM (kernels 1–8); Part 2 is FP16 inputs with FP32 accumulation on Tensor Cores (kernels 9–10, plus cuBLAS and CUTLASS baselines).

> **Evidence.** Timings, correctness, SASS, sustained peaks **and Nsight Compute counters** are all real runs: CSVs in `results/`, counters in `profiles/ncu_summary.csv`, interpretation in [`docs/ncu_findings.md`](ncu_findings.md). ncu runs at locked clocks, so its TFLOPS are a separate regime from the free-running benchmark; both are reported.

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

Plots: [`docs/img/perf_vs_size.png`](img/perf_vs_size.png), [`docs/img/bar_4096.png`](img/bar_4096.png). Roofline (ncu-measured DRAM bytes, measured ceilings): [`docs/img/roofline.png`](img/roofline.png), points in [`profiles/roofline_points.csv`](../profiles/roofline_points.csv).
Full data, including LLM shapes (4096×11008×4096, 4096×4096×11008, 2048×8192×8192), GPU/driver/CUDA metadata, clocks per row: [`results/full_sweep.csv`](../results/full_sweep.csv). Tuning sweep: [`results/tuning_mma_ptx.csv`](../results/tuning_mma_ptx.csv).

### How to read these numbers (important caveats)
* **Noisy laptop GPU.** Throughput of the *same* kernel swings 10–30% between launches and falls with sustained load (cuBLAS FP16 measured 40 TFLOPS in a short 2048³ run and 23 TFLOPS at 8192³). Only comparisons *within a size, from interleaved rounds* are meaningful; cross-size trends are confounded by throttling. Differences under ~5% are noise (e.g. kernel 6 vs 7 vs 8).
* **">100% of cuBLAS" does not mean "faster than cuBLAS in general".** cuBLAS here runs generic `cutlass_80_*` kernels (ncu kernel names), reaching only ~36% of the measured Tensor Core ceiling free-running. The ranking depends on the clock regime: free-running (benchmark) kernel 10 = 116% of cuBLAS GemmEx / 94% of CUTLASS; under ncu's locked ~1.6 GHz clocks kernel 10 = 92% of cuBLAS / 81% of CUTLASS (31.3 vs 33.9 vs 38.7 TFLOPS). Quote both, not one.
* Naive/coalesced kernels are only run up to 4096 (hours otherwise); slow points use reduced reps (the `reps`, `warmup`, `rounds` columns say so).
* No L2 flush between launches by default (`--flush` available); small sizes are therefore partly L2-resident (32 MB L2).
* Extra ids: 11/12 fused/unfused bias+ReLU, 1031/1032 grouped block order, 1002–1004 stage ablation, 1082–1084 padded kernel 8, 1101–1108 tuning sweep.
* Kernel numbering differs slightly from the original plan: the vectorization and warp-tiling steps of "kernel 6" are kernels 6 and 7, so async pipeline = 8, WMMA = 9, PTX = 10.

## The steps
Row-major everywhere: `C = alpha·A·B + beta·C`, A is M×K, B K×N, C M×N. cuBLAS is column-major, so the baselines compute `Cᵀ = Bᵀ·Aᵀ` with swapped operands (`src/1_gemm/baselines.cuh`). FP32 baseline is `cublasSgemm` in `CUBLAS_DEFAULT_MATH` (no TF32).

### 1. Naive — [`01_naive.cuh`](../src/1_gemm/kernels/01_naive.cuh) (0.13 TFLOPS, 1.9% of cuBLAS)
One thread per C element; `threadIdx.x` indexes the **row**, so a warp's loads of A are K floats apart and stores of C are N floats apart (uncoalesced, 32 sectors per request). ncu: stall `lg_throttle` = 165 cycles/issue (LSU queue saturated by uncoalesced requests), FMA pipe 1%.

### 2. Coalescing — [`02_coalesced.cuh`](../src/1_gemm/kernels/02_coalesced.cuh) (0.49, 7.2%)
`threadIdx.x` indexes the column: A is a warp-broadcast, B and C are 128-byte contiguous. Only the thread mapping changed (3.7× in this run). ncu: `lg_throttle` 165 → 16.6, FMA pipe 8%. Next limiter: every thread still re-reads K values of A and B from global/L2.

### 3. Shared-memory tiling — [`03_smem_tiling.cuh`](../src/1_gemm/kernels/03_smem_tiling.cuh) (0.88, 13%)
32×32 tiles of A and B staged in shared memory, reused 32×. Now shared-memory instruction issue dominates: 2 LDS per FFMA (SASS: 32 scalar `LDS` per 33 `FFMA`, [`docs/sass_summary.md`](sass_summary.md)); ncu: top stall `mio_throttle` = 23, FMA pipe 8%, 9.0 GB DRAM traffic.

### 4. 1D register blocking — [`04_regblock_1d.cuh`](../src/1_gemm/kernels/04_regblock_1d.cuh) (2.55, 37.5%)
Each thread computes 8 outputs of a column: one `Bs` load feeds 8 FFMAs → (8+1)/8 LDS per FFMA. ncu: `mio_throttle` 23 → 8, FMA pipe 25%, DRAM 9.0 → 4.6 GB.

### 5. 2D register blocking — [`05_regblock_2d.cuh`](../src/1_gemm/kernels/05_regblock_2d.cuh) (5.27, 77.5%)
8×8 outer product per thread, 128×128×8 block tile: 16 LDS per 64 FFMA. SASS: 576 FFMA in the unrolled loop, still 72 scalar `LDG`. ncu: FMA pipe 59%, but **268 M shared-load bank conflicts** (A read down a column of `As[m][k]`).

### 6. Vectorized loads + conflict-free layout — [`06_vectorized.cuh`](../src/1_gemm/kernels/06_vectorized.cuh) (6.30, 92.7%)
`float4` global loads (`LDG.E.128`), A stored transposed with +4 padding so each thread's 4 rows are one `LDS.128`, and the thread→column mapping split into two 4-wide bands so a quarter-warp's `LDS.128` covers 128 contiguous bytes. SASS: 18 `LDG.E.128`, 32 `LDS.128`, 0 `LDL/STL`. ncu: conflicts **268 M → 4,483**, FMA pipe 69%; top stall is now `not_selected` (scheduler saturated: issue/FMA-bound).

### 7. Explicit warp tiling — [`07_warptile.cuh`](../src/1_gemm/kernels/07_warptile.cuh) (5.99, 88%)
Block 128×128 → 8 warps of 32×64 → lanes 4×8 of 2×2 sub-tiles of 4×4. **No measurable gain over kernel 6** (within noise); ncu agrees (FMA pipe 69%, IPC 2.69 vs 2.72). Its value is structural: it is the hierarchy the Tensor Core kernels use.

### 8. cp.async multi-stage pipeline — [`08_async_pipeline.cuh`](../src/1_gemm/kernels/08_async_pipeline.cuh) (6.46, 94.9%)
`cp.async.cg` (SASS `LDGSTS`) into a ring of S shared-memory stages; copy of tile k+S−1 overlaps compute on tile k. 2/3/4 stages (ids 82/8/84) are all within noise at 4096³, ncu confirms it is issue/FMA-bound, not latency-bound: FMA pipe 76%, IPC 3.02. It still has 135 M shared-load bank conflicts; padding the A tile removes them (→ 5) but gives no speedup because the larger stage halves SM residency (see [`docs/ncu_findings.md`](ncu_findings.md), `results/k8_padding_ablation.csv`). cuBLAS runs a CUTLASS-derived 128×64 SIMT kernel with the same ~69% FMA utilisation but 5× less DRAM traffic (419 MB vs 2.3 GB): L2-aware block ordering is the next step (not done).

### 9. Tensor Cores with WMMA — [`09_wmma.cuh`](../src/1_gemm/kernels/09_wmma.cuh) (27.7 TFLOPS, 104.8% of cuBLAS)
FP16 in, FP32 accumulate, 16×16×16 fragments, 128×128×32 block, padded shared memory, synchronous loads. SASS: 32 `HMMA`; the compiler emitted `LDSM` (ldmatrix) for the fragment loads itself. ncu: tensor pipe 78%, top stall `long_scoreboard` (synchronous global loads), 9.8 M smem store conflicts.

### 10. `ldmatrix` + `mma.sync.m16n8k16` + swizzle + cp.async — [`10_mma_ptx.cuh`](../src/1_gemm/kernels/10_mma_ptx.cuh) (30.7 TFLOPS, 116% of cuBLAS GemmEx, ~94% of CUTLASS)
XOR-swizzled shared memory (derivation in the file header) for conflict-free `ldmatrix`, `.trans` variant for B, 3-stage cp.async pipeline, tuned tile 256×128×32 / warp 64×64. SASS: 128 `HMMA`, 32 `LDSM` (including `.MT88` transposed), 24 `LDGSTS.E.BYPASS.128`, 0 spills. Tuning sweep over 8 configs + stage ablation: [`results/tuning_mma_ptx.csv`](../results/tuning_mma_ptx.csv). ncu: shared-memory conflicts **1,827** over 35.7 M wavefronts (swizzle works), `sm__pipe_tensor_op_hmma_cycles_active` **74%** vs cuBLAS 87% / CUTLASS 95%, 190 regs/thread → achieved occupancy 16.6%, stalls `wait`, `math_pipe_throttle`, `barrier`.

```mermaid
flowchart LR
  G[(global A,B fp16)] -- cp.async 16B, swizzled dst --> S[smem ring: STAGES x (A 256x32, B 32x128)]
  S -- ldmatrix.x4 / .trans --> R[fragments in registers]
  R -- mma.sync m16n8k16 --> ACC[fp32 accumulators 64x64 per warp]
  ACC -- float2 stores, alpha/beta --> C[(global C fp32)]
```

## Stretch goals (kernel 10 extensions)
All three are template parameters of [`10_mma_ptx.cuh`](../src/1_gemm/kernels/10_mma_ptx.cuh); the aligned fast path of the tuned kernel is unchanged. Data: [`results/stretch_sweep.csv`](../results/stretch_sweep.csv) (5 interleaved rounds, all 42 points pass `--check`).

* **Arbitrary M (N, K multiples of 8).** `cp.async` with `src-size = 0` zero-fills out-of-range 16-byte chunks, so ragged tiles add zeros; epilogue stores are guarded. N and K must be multiples of 8 (16-byte aligned rows), the same alignment rule cuBLAS needs for tensor-op paths; fully arbitrary N/K would need scalar edge handling (not done). Verified with `--check` on 1001×1000×1000, 333×520×72, 999×1032×520, 4000³, 3001×5000×2000.
* **Fused epilogue** `relu(alpha·AB + beta·C + bias[col])` (id 11) vs the same GEMM followed by a separate bias+ReLU kernel (id 12). The unfused pass re-reads and re-writes all of C, so its cost is ≈ 8·M·N bytes / DRAM bandwidth; the measured gaps match that prediction (table). ncu: fusing costs nothing in the GEMM (31.28 vs 31.25 TFLOPS under ncu).
* **Grouped block order** (ids 1031/1032): decodes a 1-D grid so consecutive blocks walk GROUP tile-rows. **ncu proves the traffic effect**: DRAM 464 MB → 228 MB (group 4) → 163 MB (group 8), L2 hit 75% → 88% → 92% (cuBLAS: 369 MB, 92%). **But under ncu's locked clocks kernel time does not change** (4.40 / 4.44 / 4.41 ms, tensor pipe 73–74%), so L2 traffic was not the limiter there. The +9–16% in the free-running benchmark below is not explained by that profile; a possible cause (less DRAM power → more clock headroom on this power-capped laptop part) is a hypothesis I have not tested. Group 8 at 8192³ was *slower* than default in one measurement, so treat the gains as indicative.

### Fused vs unfused bias+ReLU epilogue (median ms, kernel 10 tile; fused = id 11, unfused = GEMM + separate pass = id 12)

| shape | GEMM only (10) | fused (11) | unfused (12) | fused speed-up vs unfused | extra C traffic of unfused pass (2·4·M·N bytes at 328 GB/s) |
|---|---|---|---|---|---|
| 2048x2048x2048 | 0.395 | 0.391 | 0.414 | +5.9% | 0.10 ms (measured gap 0.02 ms) |
| 4096x4096x4096 | 4.748 | 4.546 | 4.833 | +6.3% | 0.41 ms (measured gap 0.29 ms) |
| 8192x8192x8192 | 41.285 | 40.831 | 41.909 | +2.6% | 1.64 ms (measured gap 1.08 ms) |
| 4096x11008x4096 | 12.275 | 12.185 | 13.515 | +10.9% | 1.10 ms (measured gap 1.33 ms) |
| 4000x4000x4000 | 4.440 | 4.497 | 4.805 | +6.9% | 0.39 ms (measured gap 0.31 ms) |
| 3001x5000x2000 | 2.046 | 2.053 | 2.454 | +19.6% | 0.37 ms (measured gap 0.40 ms) |

### Grouped (L2-friendly) block order (median TFLOPS)

| shape | default order (10) | group 4 (1031) | group 8 (1032) |
|---|---|---|---|
| 2048x2048x2048 | 43.5 | 43.2 | 43.7 |
| 4096x4096x4096 | 28.9 | 31.5 | 32.5 |
| 8192x8192x8192 | 26.6 | 30.8 | 25.5 |
| 4096x11008x4096 | 30.1 | 33.6 | 33.8 |

### Ragged shapes (EDGE path; median TFLOPS, % of cuBLAS GemmEx)

| shape | mma_ptx (10) | cuBLAS GemmEx | CUTLASS |
|---|---|---|---|
| 4000x4000x4000 | 28.8 (111%) | 26.0 | 32.3 |
| 3001x5000x2000 | 29.3 (108%) | 27.1 | 36.6 |


## FP8 (E4M3): kernel 13 — [`13_fp8_mma.cuh`](../src/1_gemm/kernels/13_fp8_mma.cuh)
`mma.sync.m16n8k32` E4M3 with FP32 accumulate: twice the math per instruction. The A/B fragment layouts coincide with the
FP16 `ldmatrix` path when B is stored `[N][K]`, so the swizzle and pipeline carry over unchanged; alpha carries the
per-tensor dequantisation scale. Raw output: [`results/fp8_results.txt`](../results/fp8_results.txt).

| 4096³ (median of 3 runs, same process) | TFLOPS |
|---|---|
| **FP8 kernel (this repo)** | **58.0** |
| FP16 kernel 10 (this repo) | 29.9 |
| cuBLAS FP16 | 35.0 |

* 2048³: 72 TFLOPS. Large sizes throttle on this laptop part; the FP8 `mma` register-only ceiling measured 109 TFLOPS
  when cool.
* Correctness: the kernel matches an FP16 GEMM of the same quantised inputs to 1e-7. This checks the kernel, not the FP8
  quantisation error.
* No ragged-edge path yet.

## Correctness
See [`docs/correctness.md`](correctness.md): fixed seeds, whole-matrix comparison to cuBLAS, independent double-precision CPU recheck of 512 samples, K-scaled FP16 tolerance justified there.

## Profiling under WSL2 (what it took)
`ncu` 2025.1.1 (CUDA 12.8) failed with `Failed to initialize the profiler: LibraryNotLoaded` on a Windows 596.71 driver (CUDA 13.2) regardless of counter permissions (`RmProfilingAdminOnly=0`, two restarts did not help). **The fix was a newer Nsight Compute**: `sudo apt install nsight-compute-2026.1.1` (from the NVIDIA WSL repo), run as `/opt/nvidia/nsight-compute/2026.1.1/ncu` with `LD_LIBRARY_PATH=/usr/lib/wsl/lib`. Counter permission in Windows (NVIDIA Control Panel → Developer → Manage GPU Performance Counters, or `RmProfilingAdminOnly=0`) is also required.
* ncu: `scripts/profile_all.sh` → `profiles/ncu_summary.csv`; findings in [`docs/ncu_findings.md`](ncu_findings.md).
* **nsys:** same cause as ncu. nsys 2024.6.2 (CUDA 12.8 toolkit) recorded no CUDA events on this driver; `sudo apt install nsight-systems-2026.1.3` fixes it (binary: `/opt/nvidia/nsight-systems/2026.1.3/target-linux-x64/nsys`). Kernel summary of a benchmark run: [`profiles/nsys_kernel_summary.txt`](../profiles/nsys_kernel_summary.txt) (the `.nsys-rep` is gitignored). Practical note: wrapping a long, many-process sweep hung at report finalization; the committed capture is a shorter run (`nsys profile --trace=cuda,osrt python3 bench/run_all.py --sizes 2048 --no-llm --kernels 0,3,4,5,6,7,8,100,101,9,10 --rounds 1`, then `nsys stats --report cuda_gpu_kern_sum`). It confirms cuBLAS launches `cutlass_80_simt_sgemm_128x64_8x5` and `cutlass_80_tensorop_s16816gemm_f16_64x64_32x6`.
* SASS: [`docs/sass_summary.md`](sass_summary.md), snippets in [`docs/sass/`](sass/).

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
python3 bench/run_all.py --kernels 100,101,10,11,12,1031,1032 --sizes 2048,4096,8192 --shapes 4096x11008x4096,4000x4000x4000,3001x5000x2000 --rounds 5 --out results/stretch_sweep.csv
build-sm120/peaks                                   # sustained ceilings
scripts/profile_all.sh build-sm120                  # ncu >= 2026.1 + GPU counters (see 'Profiling under WSL2')
.venv/bin/python scripts/roofline.py profiles/ncu_summary.csv results/peaks.json
```
Other GPUs: change `CMAKE_CUDA_ARCHITECTURES`. Kernels 8–10 need sm_80+; on sm_75 the `m16n8k16` path would need `m16n8k8`.

## What's next
Hopper `wgmma` + TMA (not available on this sm_120 part), a CuTe/CUTLASS 3.x port, scalar edge handling for N/K not multiple of 8, grouped ordering for the FP32 kernels (cuBLAS's FP32 kernel moves 5× less DRAM than kernel 8), software-pipelining the ldmatrix→mma fragments in kernel 10 (the untested hypothesis for its `wait` stalls), a FlashAttention-style fused kernel.

## References
* S. Boehm, "How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance" — the progression of ideas (coalescing → tiling → register blocking → vectorization → warp tiling); code here is written independently.
* NVIDIA CUTLASS (v3.9.2) and its documentation on tensor-op tile hierarchies; used only as a measured baseline.
* NVIDIA CUDA C++ Programming Guide and PTX ISA: `cp.async`, `ldmatrix`, `mma.sync.m16n8k16`, WMMA.
