# Nsight Compute findings (real counters, ncu 2026.1.1 on WSL2)

Collected with `scripts/profile_all.sh` (`ncu --set full`, one launch per kernel, 4096³; kernels 1–2 at 2048³ because ncu replays each pass ~40×).
**ncu locks the SM clock (~1.6 GHz here), so its TFLOPS differ from `results/full_sweep.csv`, which runs free-clocked.** Both are reported; they are different regimes, not contradictions.

| id | kernel | size | TFLOPS @ncu clocks | regs/thr | achieved occ. % | smem ld / st bank conflicts | local ld/st | DRAM MB | L2 hit % | busiest pipe | IPC | top warp stalls (cycles/issue) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | cublas_sgemm | 4096³ | 7.10 | 128 | 24.8 | 96,589 / 45,209 | 0/0 | 419 | 94 | 69% FMA | 3.16 | not_selected=1.29; selected=1.00; barrier=0.45 |
| 1 | naive | 2048³ | 0.08 | 40 | 65.9 | 0 / 0 | 0/0 | 249 | 90 | 1% FMA | 0.15 | lg_throttle=165.28; long_scoreboard=32.76; not_selected=2.25 |
| 2 | coalesced | 2048³ | 0.61 | 40 | 66.6 | 0 / 0 | 0/0 | 88 | 96 | 8% FMA | 1.08 | lg_throttle=16.56; long_scoreboard=6.46; not_selected=3.06 |
| 3 | smem_tiling | 4096³ | 0.81 | 38 | 66.9 | 0 / 31,690,173 | 0/0 | 8,964 | 49 | 8% FMA | 0.79 | mio_throttle=23.31; long_scoreboard=7.15; not_selected=3.39 |
| 4 | regblock_1d | 4096³ | 2.41 | 49 | 66.1 | 74,032 / 4,160,419 | 0/0 | 4,557 | 49 | 25% FMA | 1.44 | mio_throttle=8.24; long_scoreboard=5.05; barrier=2.50 |
| 5 | regblock_2d | 4096³ | 5.29 | 128 | 33.4 | 268,438,028 / 0 | 0/0 | 2,386 | 49 | 59% FMA | 2.36 | not_selected=1.88; selected=1.00; dispatch_stall=0.94 |
| 6 | vectorized | 4096³ | 6.77 | 113 | 32.8 | 4,483 / 0 | 0/0 | 2,310 | 47 | 69% FMA | 2.72 | not_selected=1.86; selected=1.00; long_scoreboard=0.85 |
| 7 | warptile | 4096³ | 6.69 | 114 | 33.3 | 2,438 / 0 | 0/0 | 2,304 | 47 | 69% FMA | 2.69 | not_selected=1.98; selected=1.00; long_scoreboard=0.85 |
| 8 | async_3stage | 4096³ | 7.14 | 128 | 33.0 | 135,506,673 / 0 | 0/0 | 2,340 | 47 | 76% FMA | 3.02 | not_selected=2.27; selected=1.00; dispatch_stall=0.82 |
| 9 | wmma | 4096³ | 32.63 | 122 | 32.7 | 255,136 / 9,827,001 | 0/0 | 788 | 67 | 78% tensor | 0.82 | long_scoreboard=4.98; wait=4.08; math_pipe_throttle=2.93 |
| 10 | mma_ptx | 4096³ | 31.25 | 190 | 16.6 | 1,827 / 0 | 0/0 | 464 | 75 | 74% tensor | 0.72 | wait=3.92; math_pipe_throttle=2.62; barrier=1.28 |
| 100 | cublas_gemmex_f16 | 4096³ | 33.92 | 96 | 16.6 | 200,821 / 120,580 | 0/0 | 369 | 92 | 87% tensor | 1.24 | wait=2.02; math_pipe_throttle=1.99; selected=1.00 |
| 101 | cutlass_f16 | 4096³ | 38.68 | 238 | 16.5 | 158,756 / 68,094 | 0/0 | 546 | 78 | 95% tensor | 0.78 | math_pipe_throttle=4.22; wait=3.98; selected=1.00 |
| 1083 | async_3stage_pad4 | 4096³ | 6.65 | 128 | 16.7 | 5 / 0 | 0/0 | 2,377 | 57 | 70% FMA | 2.76 | selected=1.00; not_selected=0.83; dispatch_stall=0.47 |

Raw per-kernel reports are gitignored (`profiles/*.ncu-rep`); the extracted metrics are in `profiles/ncu_summary.csv`, the roofline points in `profiles/roofline_points.csv`.

## What the counters say, step by step
* **1 naive** — stall `lg_throttle` = 165 cycles/issue: the load/store queue is saturated by uncoalesced requests; FMA pipe 1%.
* **2 coalesced** — `lg_throttle` drops 10× (165 → 16.6), FMA pipe 1% → 8%. Same algorithm, only the thread mapping changed.
* **3 smem tiling** — bottleneck moves to shared-memory instruction issue (`mio_throttle` = 23); FMA pipe still 8%. 31.7 M store bank conflicts. DRAM traffic 9.0 GB (L2 hit 49%).
* **4 1D register blocking** — `mio_throttle` 23 → 8, FMA pipe 25%, DRAM 9.0 → 4.6 GB.
* **5 2D register blocking** — FMA pipe 59%, but **268 M shared-load bank conflicts** (A is read down a column of `As[m][k]`). This is exactly what kernel 6 targets.
* **6 vectorized / transposed** — conflicts 268 M → **4,483**; FMA pipe 69%; the top stall is now `not_selected` (a different warp was issued: the scheduler is saturated, i.e. issue/FMA-bound, not latency-bound).
* **7 warp tiling** — essentially identical counters to kernel 6 (FMA 69%, IPC 2.69 vs 2.72), matching the measured no-gain.
* **8 cp.async pipeline** — FMA pipe 76%, IPC 3.02; still **135 M** load conflicts (the A reads of lane groups 4 rows apart land on the same banks at a 16-float row stride). **Padding experiment (`1082–1084`, `PAD=4`):** conflicts 135 M → **5**, wavefronts −25%, *but no speedup* (interleaved benchmark in `results/k8_padding_ablation.csv`, best-case TFLOPS equal within noise; under ncu 6.65 vs 7.14 TFLOPS): the +4 KB per stage makes a 3-stage block 55 KB, so only **one** block fits in an SM (`launch__occupancy_limit_shared_mem` 2 → 1, achieved occupancy 33% → 16.7%). Conclusion: for these FP32 kernels bank conflicts were not the limiter once the FMA pipe is ~70–76% busy; the shipped kernel 8 keeps PAD=0.
* **FP32 vs cuBLAS** — cuBLAS runs `cutlass_80_simt_sgemm_128x64_8x5` (not an sm_120-specific kernel): FMA pipe 69%, IPC 3.16, **DRAM traffic 419 MB vs 2.3 GB for kernels 6–8**. Same FMA-pipe utilization, much better L2/DRAM locality (L2 hit 94% vs 47%). The next FP32 step would be block-order swizzling for L2 reuse (not implemented).
* **9 WMMA** — tensor pipe 78%; 9.8 M *store* bank conflicts (global→smem stores into the padded layout); top stall `long_scoreboard` (synchronous global loads), which the cp.async pipeline of kernel 10 removes.
* **10 mma.sync + ldmatrix + swizzle + cp.async** — shared-memory conflicts **1,827** over 35.7 M wavefronts: the swizzle works. Tensor pipe 74% (cuBLAS 87%, CUTLASS 95%). 190 registers/thread → one 8-warp block per SM → achieved occupancy 16.6%. Stalls: `wait` (fixed-latency dependency), `math_pipe_throttle`, `barrier`. DRAM 464 MB. The 74% → 95% tensor-pipe gap to CUTLASS is the remaining headroom; software-pipelining the ldmatrix → mma fragments across k16 steps is the untested hypothesis for the `wait` stalls.
* **cuBLAS FP16** here is `cutlass_80_tensorop_s16816gemm_f16_64x64_32x6` (small tile, 96 regs, 6 stages): again a generic sm_80 kernel running on sm_120.

## Stretch features under ncu (4096³)
Grouped block order cuts DRAM traffic 464 → 228 MB (group 4) → 163 MB (group 8) and raises L2 hit rate 75% → 88% → 92%, but kernel time under locked clocks is unchanged (4397 / 4443 / 4410 µs; tensor pipe 73.6 / 72.5 / 72.5%). The fused bias+ReLU epilogue (id 11) has the same kernel time as the plain GEMM (31.28 vs 31.25 TFLOPS). See the README for the free-running benchmark, which does show gains for grouping; that discrepancy is unexplained.

## Roofline (ceilings measured by `scripts/peaks.cu`: FP32 16.7 TFLOPS, tensor 72.8 TFLOPS, DRAM 328 GB/s)
Arithmetic intensity = 2·M·N·K / (ncu DRAM bytes). Ridge points: 51 FLOP/B (FP32), 222 FLOP/B (tensor).
```
kernel,size,AI_flop_per_byte,tflops_ncu,ridge,pct_of_roof,position
0,4096,327.8,7.1,50.9,42.5,right of ridge (DRAM not the limit)
1,2048,68.9,0.08,50.9,0.5,right of ridge (DRAM not the limit)
2,2048,195.3,0.61,50.9,3.6,right of ridge (DRAM not the limit)
3,4096,15.3,0.81,50.9,16.1,left of ridge (DRAM could limit)
4,4096,30.2,2.41,50.9,24.4,left of ridge (DRAM could limit)
5,4096,57.6,5.29,50.9,31.7,right of ridge (DRAM not the limit)
6,4096,59.5,6.77,50.9,40.5,right of ridge (DRAM not the limit)
7,4096,59.7,6.69,50.9,40.0,right of ridge (DRAM not the limit)
8,4096,58.7,7.14,50.9,42.7,right of ridge (DRAM not the limit)
9,4096,174.5,32.63,221.7,57.0,left of ridge (DRAM could limit)
10,4096,296.3,31.25,221.7,42.9,right of ridge (DRAM not the limit)
100,4096,372.5,33.92,221.7,46.6,right of ridge (DRAM not the limit)
101,4096,251.8,38.68,221.7,53.1,right of ridge (DRAM not the limit)
1083,4096,57.8,6.65,50.9,39.7,right of ridge (DRAM not the limit)
```
Reading it: kernels 3–4 are left of the FP32 ridge (low reuse; their DRAM+shared-memory traffic limits them). Kernels 5–8 are right of the ridge, i.e. DRAM is not their limit, and sit at 32–43% of the FP32 roof with the FMA pipe 59–76% busy. Kernel 9 is left of the tensor ridge (AI 174 vs 222: smaller footprint reuse), kernel 10 right of it. Kernels 1–2 (2048³, matrices L2-resident) show a high DRAM-based intensity but are nowhere near a roof: they are limited by the LSU queue (`lg_throttle`), which a DRAM roofline cannot show. Plot: `docs/img/roofline.png`.

## Caveats
* ncu replays kernels with locked clocks and cache control; absolute TFLOPS are not comparable to the free-running benchmark.
* Single launch per kernel; derived percentages are counter values from one run.
* The `wait`-stall explanation for kernel 10 is a hypothesis, not yet tested.
