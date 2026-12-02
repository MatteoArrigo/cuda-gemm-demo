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
| 11 | mma_ptx_fused_bias_relu | 4096³ | 31.28 | 188 | 16.7 | 974 / 0 | 0/0 | 450 | 76 | 73% tensor | 0.71 | wait=3.98; math_pipe_throttle=2.74; barrier=1.21 |
| 100 | cublas_gemmex_f16 | 4096³ | 33.92 | 96 | 16.6 | 200,821 / 120,580 | 0/0 | 369 | 92 | 87% tensor | 1.24 | wait=2.02; math_pipe_throttle=1.99; selected=1.00 |
| 101 | cutlass_f16 | 4096³ | 38.68 | 238 | 16.5 | 158,756 / 68,094 | 0/0 | 546 | 78 | 95% tensor | 0.78 | math_pipe_throttle=4.22; wait=3.98; selected=1.00 |
| 1031 | mma_ptx_group4 | 4096³ | 30.94 | 190 | 16.6 | 1,129 / 0 | 0/0 | 228 | 88 | 73% tensor | 0.70 | wait=4.07; math_pipe_throttle=2.74; barrier=1.43 |
| 1032 | mma_ptx_group8 | 4096³ | 31.17 | 190 | 16.6 | 1,130 / 0 | 0/0 | 163 | 92 | 73% tensor | 0.70 | wait=4.07; math_pipe_throttle=2.74; barrier=1.43 |
| 1083 | async_3stage_pad4 | 4096³ | 6.65 | 128 | 16.7 | 5 / 0 | 0/0 | 2,377 | 57 | 70% FMA | 2.76 | selected=1.00; not_selected=0.83; dispatch_stall=0.47 |
