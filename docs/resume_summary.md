# Resume summary (all numbers from results/full_sweep.csv, 4096³, median of 3 interleaved rounds)

**CUDA GEMM from scratch: naive → Tensor Cores** — GPU: NVIDIA RTX PRO 2000 Blackwell Laptop (sm_120, 26 SMs), CUDA 12.8.
* Built 10 GEMM kernels (coalescing, smem tiling, 1D/2D register blocking, `float4` + conflict-free layouts, warp tiling, `cp.async` multi-stage pipelines, WMMA, hand-written `ldmatrix` + `mma.sync.m16n8k16` with XOR-swizzled shared memory), each verified bit/tolerance-exact against cuBLAS with an independent CPU recheck.
* **FP32: best 6.46 TFLOPS = 94.9% of cuBLAS SGEMM** (naive: 0.13 TFLOPS → 49× improvement).
* **FP16-in/FP32-accumulate (Tensor Cores): best 30.7 TFLOPS = 116% of cuBLAS GemmEx and ~94% of CUTLASS 3.9** on this GPU (cuBLAS reaches only ~36% of the measured 72.8 TFLOPS Tensor ceiling here, so quote the CUTLASS ratio too).
* Autotuned 8 tile/warp/stage configurations; benchmark harness with interleaved rounds to handle a throttling laptop GPU; SASS-level evidence (`LDG.E.128`, `LDS.128`, `LDGSTS`, `LDSM`, `HMMA`, no spills).
(Nsight Compute counters are not included until profiling is enabled; do not cite occupancy/conflict numbers before that.)
