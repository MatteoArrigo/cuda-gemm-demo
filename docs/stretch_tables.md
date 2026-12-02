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
