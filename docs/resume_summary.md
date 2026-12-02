# Resume summary (all numbers from results/full_sweep.csv, 4096³, median of 3 interleaved rounds)

**CUDA GEMM from scratch: naive → Tensor Cores** — GPU: NVIDIA RTX PRO 2000 Blackwell Laptop (sm_120, 26 SMs), CUDA 12.8.
* Built 10 GEMM kernels (coalescing, smem tiling, 1D/2D register blocking, `float4` + conflict-free layouts, warp tiling, `cp.async` multi-stage pipelines, WMMA, hand-written `ldmatrix` + `mma.sync.m16n8k16` with XOR-swizzled shared memory), each verified bit/tolerance-exact against cuBLAS with an independent CPU recheck.
* **FP32: best 6.46 TFLOPS = 94.9% of cuBLAS SGEMM** (naive: 0.13 TFLOPS → 49× improvement).
* **FP16-in/FP32-accumulate (Tensor Cores): best 30.7 TFLOPS free-running = 116% of cuBLAS GemmEx and 94% of CUTLASS 3.9; under ncu's locked clocks 92% of cuBLAS and 81% of CUTLASS** (cuBLAS runs generic sm_80 kernels here, ~36% of the measured 72.8 TFLOPS Tensor ceiling; quote the range and the CUTLASS ratio).
* Autotuned 8 tile/warp/stage configurations; benchmark harness with interleaved rounds to handle a throttling laptop GPU; SASS-level evidence (`LDG.E.128`, `LDS.128`, `LDGSTS`, `LDSM`, `HMMA`, no spills).
* Nsight Compute-driven: removed 268 M → 4.5 K shared-memory bank conflicts (kernel 5 → 6), verified the XOR swizzle (1.8 K conflicts over 36 M wavefronts), found and measured that padding fixes conflicts but halves SM residency (no speedup), fixed ncu on WSL2 (version mismatch with the Windows driver).
* Extended the Tensor Core kernel with predicated edge handling (`cp.async` zero-fill; ragged M, 8-aligned N/K), a fused bias+ReLU epilogue (+3–20% vs a separate pass, matching the predicted C-traffic cost) and L2-friendly grouped block ordering (ncu: DRAM 464 → 163 MB; benchmark gain +9–16%, not explained by locked-clock profiling).
* Fixed Nsight Compute and Nsight Systems on WSL2 (tool version vs Windows driver mismatch).
