# Kernel 10 in CuTe (kernel 14) and with a TMA + mbarrier + warp-specialised mainloop (kernel 15)

Both kernels compute exactly what kernel 10 computes: FP16 × FP16 → FP32 GEMM with `mma.sync.m16n8k16`, an
`alpha·AB + beta·C` epilogue, and the same block and warp tiles. Kernel 14 changes **how the kernel is written**: every
index formula becomes a CuTe layout. Kernel 15 changes **how data reaches shared memory and how the pipeline
synchronises**: TMA, transaction-count mbarriers, and a producer warp. Code:
[`src/1_gemm/kernels/14_cute_mma.cuh`](../src/1_gemm/kernels/14_cute_mma.cuh), [`src/1_gemm/kernels/15_tma_ws.cuh`](../src/1_gemm/kernels/15_tma_ws.cuh).

## 1. What limits kernel 10 (the starting point)

From [ncu_findings.md](ncu_findings.md), at 4096³ with locked clocks:

* tensor pipe active 74 %;
* no spills; 1.8 K shared-memory conflicts over 36 M wavefronts (the swizzle works);
* top stalls `wait` and `math_pipe_throttle`, which means it is issue-bound around the MMAs.

cuBLAS (a generic `cutlass_80` kernel on this part) reaches 87 % and CUTLASS 95 %. The remaining gap is in how
densely the warps keep the tensor pipe fed. Kernel 15 attacks the instruction overhead around the MMAs. Kernel 14
changes nothing in the instruction stream, by construction.

## 2. Kernel 14: CuTe

**Layouts mapped exactly onto kernel 10.** CuTe's `Swizzle<B, M, S>` XORs B bits taken from position M+S of the
element offset into position M. With M = 3 it permutes whole 16-byte chunks:

| tile | kernel 10 (hand-written) | CuTe |
|---|---|---|
| A [BM][32] | `chunk ^ ((r/2) % 4)` | `Swizzle<2,3,3>` ∘ (8, 32):(32, 1) |
| A [BM][64] | `chunk ^ (r % 8)` | `Swizzle<3,3,3>` ∘ (8, 64):(64, 1) |
| B [32][BN] (n contiguous) | `chunk ^ (k & 7)` | `Swizzle<3,3,log2(BN)−3>` ∘ (BN, 8):(1, BN) |

[`scripts/cute_swizzle_check.cu`](../scripts/cute_swizzle_check.cu) evaluates the CuTe layouts for every
(row, column, stage) of the three tile configurations used and compares each with kernel 10's formula: **0 of
118,784 offsets differ**. The warp tiling uses a permuted `TiledMMA`. `Tile<PermM, PermN, _16>` with
PermM = (16, WARPS_M, WM/16):(1, WM, 16) gives every warp one contiguous WM × WN tile, as in kernel 10, instead of
CuTe's default interleaving at 16-row granularity.

**Same instructions** (`scripts/sass_report.py` → [sass_summary.md](sass_summary.md)):

* `LDGSTS…128`, `LDSM.16.M88.4` / `LDSM.16.MT88.4`, `HMMA.16816.F32`;
* per k-tile, 64 HMMA and 16 LDSM per warp in both kernels. Kernel 10's static count is double because nvcc peeled
  one iteration;
* no spills; registers 182 (k14) vs 188 (k10).

The one real difference is the epilogue: the element-wise `tCgC(i) = …` loop emits scalar `STG.E`, while kernel 10
stores `float2` (`STG.E.64`).

**Lines of code** (non-blank, non-comment):

* kernel 10: 161 (with EDGE / GROUP / EPI variants);
* kernel 14: 99 (no variants).

The index arithmetic disappears, but the layouts still had to be derived to match kernel 10.

## 3. Kernel 15: TMA + mbarrier + warp specialisation

What sm_120 executes was checked first, by [`scripts/tma_probe.cu`](../scripts/tma_probe.cu), which verifies the
bytes, not just compilation:

* `mbarrier` with `expect_tx`;
* 1-D `cp.async.bulk`;
* 2-D `cp.async.bulk.tensor` with a `CUtensorMap` in SWIZZLE_NONE / 64B / 128B. The 64B mode on 64-byte rows is
  `c ^ ((r/2) % 4)` and the 128B mode is `c ^ (r % 8)`: exactly kernel 10's patterns;
* thread-block clusters (max size 8).

**No wgmma.**

Design (BM 256 × BN 128 × BK 32, 4 stages of 24 KB, 9 warps):

* **Producer:** warp 8, one lane. Waits `empty[s]`, arms `full[s]` with `expect_tx(24 KB)`, issues 3 TMA boxes:
  A 256 × 32 with SWIZZLE_64B, and B as two 32 × 64 boxes with SWIZZLE_128B. 128B swizzle rows are at most 128 bytes.
* **Consumers:** warps 0–7, kernel 10's 4 × 2 grid of 64 × 64 warp tiles. Each waits `full[s]`, runs
  `ldmatrix` + `mma.sync` over the stage, and arrives on `empty[s]`. There is no `__syncthreads` in the main loop.
* **Shared memory** is aligned to 1024 B (the 128B swizzle pattern is a function of address bits [4, 10)). Tensor maps
  are encoded once and cached outside the timed region.
* **SASS finding, fixed:** with the TMA destination written as `.shared::cluster`, ptxas guarded every TMA issue with
  a CTA-id check and a cold-path call (30 extra `CALL`/`STL` instructions, `STACK:8`). The kernel is not launched as a
  cluster, so the destination is now `.shared::cta`. The producer path is then `UTMALDG` and nothing else
  (`LDL/STL` = 0, 1360 instead of 1784 static instructions). Results are unchanged (`--check`), and the numbers below
  are from the fixed kernel.

## 4. Results (free-running)

`results/cute_tma_sweep.csv`: 5 interleaved rounds, L2 flushed before every launch, `--check` passed at every point
(33/33). TFLOPS are medians over rounds.

| kernel | 2048³ | 4096³ | 8192³ |
|---|---|---|---|
| 100 cuBLAS GemmEx | 42.0 | 28.1 | 23.1 |
| 101 CUTLASS 3.9 | 54.4 | 36.1 | 20.5 |
| 10 mma_ptx 256×128×32 w64×64 s3 | 44.4 | 32.2 | 24.7 |
| **14 CuTe, same config** | **47.2** | **34.7** | **26.1** |
| **15 TMA + warp-specialised, same tiles** | **54.1** | **37.8** | **30.6** |
| 1101 / 1401 128×128×32 w64×64 s3 (k10 / k14) | 48.8 / 50.2 | 33.8 / 33.4 | 22.8 / 23.0 |
| 1104 / 1404 128×128×64 w64×32 s3 | 42.3 / 43.5 | 30.2 / 31.2 | 20.7 / 22.5 |
| 1105 / 1405 128×128×32 w32×64 s4 | 39.1 / 45.0 | 28.5 / 30.8 | 20.8 / 20.7 |

* **Kernel 15 / kernel 10 = 1.22 / 1.17 / 1.24.** Kernel 15 is ahead of cuBLAS at every size, level with CUTLASS at 2048³ and ahead of it at 4096³
  and 8192³. At 8192³ the sustained load drops every kernel's median SM clock to 1.2–1.5 GHz, so the ranking there is
  the noisiest. The locked-clock numbers below are the evidence.
* **Kernel 14 vs kernel 10 at the same configuration:** −1.2 % to +15 % across the 12 pairs, median +4.5 %. "Same
  instructions" predicts no systematic difference, so the safe claim is *no cost for the abstraction*.
* **The `.shared::cta` fix** (section 3) made no measurable difference. A run with the previous kernel 15 had
  kernel 15 / kernel 10 = 1.20 / 1.14 / 1.09, within noise at 2048³ and 4096³. The removed code was a cold path.

## 5. Why kernel 15 is faster (Nsight Compute, 4096³)

`profiles/ncu_cute_tma.csv` and `profiles/ncu_summary.csv`. ncu locks the clocks, but the locked SM clock differed
slightly between sessions (1.47–1.63 GHz), so the comparison is in **cycles** = duration × SM clock.

| kernel | duration (µs) | SM GHz | Mcycles | tensor pipe active | IPC | top stalls |
|---|---|---|---|---|---|---|
| 10 mma_ptx | 4422 | 1.62 | 7.17 | 73 % | 0.70 | wait, math_pipe_throttle, **barrier** |
| 14 CuTe | 4075 | 1.63 | 6.65 | 79 % | 0.66 | wait, math_pipe_throttle |
| **15 TMA + WS** | **3513** | 1.59 | **5.59** | **94 %** | 0.79 | wait, math_pipe_throttle |
| 100 cuBLAS | 4051 | 1.47 | 5.97 | 87 % | 1.24 | wait, math_pipe_throttle |
| 101 CUTLASS | 3553 | 1.55 | 5.51 | 95 % | 0.78 | math_pipe_throttle, wait |

* **Kernel 15 needs 22 % fewer cycles than kernel 10**, 6 % fewer than cuBLAS, and is within 1.5 % of CUTLASS. Its
  tensor pipe is busy 94 % of the time against kernel 10's 73 %: essentially CUTLASS's 95 %.
* **Where the 21 points of tensor-pipe time come from.** The math per k-tile is identical: 64 HMMA and 16 LDSM per
  warp, with the same DRAM traffic (390 vs 402 MB read) and no spills. What disappears is everything around the math:
  * **The copy issue.** In kernel 10 every thread issues 6 LDGSTS plus address arithmetic per k-tile. In kernel 15
    one lane issues 3 `UTMALDG` per k-tile.
  * **The per-k-tile `__syncthreads`.** Kernel 10's third stall reason is `barrier`. Kernel 15 has no CTA-wide
    barrier in the main loop, so each consumer warp waits only for its data (`full[s]`) and releases its slot
    (`empty[s]`) on its own schedule.

  The remaining stalls in kernel 15 are `wait` and `math_pipe_throttle`: the MMA dependency chain and the tensor pipe
  itself. Those are the limiters that are left when the pipe is nearly saturated.
* **Kernel 14 needs 7 % fewer cycles than kernel 10** with the same per-k-tile instruction mix. It also has no
  `barrier` in its top stalls. The difference comes from the compiled schedule: nvcc peeled kernel 10's loop and not
  kernel 14's, and kernel 14 uses 182 registers to kernel 10's 188. These profiles do not attribute it further, so it
  is reported as measured, not explained.
* What kernel 15 still cannot do on sm_120: on Hopper, **wgmma** reads A and B straight from shared memory (no
  `ldmatrix`) and is asynchronous, so two consumer warpgroups can ping-pong MMAs and epilogues. Here the consumers
  still issue 16 LDSM per k-tile per warp and wait on each `mma.sync`.

## References (ideas, not code)

* NVIDIA CUTLASS 3.x / CuTe documentation (layouts, Swizzle, TiledCopy, TiledMMA); CUTLASS changelog for SM120
  support.
* NVIDIA PTX ISA: `cp.async.bulk.tensor`, `mbarrier`, `.shared::cta` vs `.shared::cluster` state spaces; CUDA C++
  Programming Guide, "Tensor Memory Access".
* Hopper warp-specialised GEMM design (producer warp + consumer warpgroups) as described in the CUTLASS 3 docs and
  the FlashAttention-3 paper.
