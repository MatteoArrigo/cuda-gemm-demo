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
