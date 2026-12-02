# SASS instruction counts per kernel (static, from `cuobjdump -sass`)

| kernel | instrs | LDG_128 | LDG_other | LDS_128 | LDS_other | STS | LDGSTS | LDSM | HMMA | FFMA | LDL_STL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| k01_naive | 176 | 0 | 31 | 0 | 0 | 0 | 0 | 0 | 0 | 16 | 0 |
| k03_smem_tiling | 136 | 0 | 3 | 8 | 32 | 2 | 0 | 0 | 0 | 33 | 0 |
| k05_regblock_2d | 1024 | 0 | 72 | 32 | 0 | 8 | 0 | 0 | 0 | 576 | 0 |
| k06_vectorized | 1008 | 18 | 0 | 32 | 0 | 5 | 0 | 0 | 0 | 640 | 0 |
| k07_warptile | 992 | 18 | 0 | 32 | 0 | 5 | 0 | 0 | 0 | 640 | 0 |
| k08_async_3stage | 2856 | 16 | 20 | 128 | 12 | 0 | 16 | 0 | 0 | 2176 | 0 |
| k09_wmma | 608 | 4 | 32 | 0 | 12 | 4 | 0 | 12 | 32 | 64 | 0 |
| k10_mma_ptx | 1520 | 0 | 92 | 0 | 44 | 0 | 24 | 32 | 128 | 256 | 0 |
