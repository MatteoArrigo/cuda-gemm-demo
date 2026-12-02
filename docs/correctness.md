# Correctness methodology

* Inputs: xorshift32 with fixed seeds, uniform in [-1, 1) (`include/common.cuh`). A, B, and the initial C are different streams.
* `--check` runs with `beta = 0.5` in the benchmark driver so the `beta*C` path is exercised, and compares the whole C matrix to the cuBLAS result of the same precision (`cublasSgemm` for Part 1, `cublasGemmEx` FP16 in / FP32 accumulate for Part 2).
* Metric: `max|x - ref| / max|ref|` (max-norm). Element-wise relative error is meaningless because many C entries are sums of signed terms and land near 0.
* **Independent check of the reference itself:** 512 random C entries are recomputed on the CPU in double precision (FP16 kernels use the FP16-rounded inputs) -> `cpu_rel_err` in the output. Both the kernel and cuBLAS must be within tolerance of it.
* FP32 tolerance: 1e-4 (observed ~1e-6, i.e. FP32 rounding with different summation orders).
* FP16-input / FP32-accumulate tolerance: `16 * sqrt(K) * 2^-24`. Rationale: the accumulation is FP32 (unit roundoff u = 2^-24), and rounding errors of a length-K sum of random-sign terms grow like sqrt(K), not K. Tensor Core accumulation is not IEEE-exact (alignment truncation inside the MMA), so we allow a factor 16. Observed `cpu_rel_err`: 1.6e-6 (K=1024), 5e-6 (K=4096) against tolerances of 3.1e-5 and 6.1e-5, i.e. >10x headroom, chosen after looking at the data, not to make failures pass.
* Observed: every `mma.sync`/WMMA kernel is **bit-identical** to cuBLAS/CUTLASS (`rel_err_vs_cublas = 0`). This is expected: all of them accumulate over k in the same sequential order into one FP32 accumulator per output, and tensor-core accumulation is deterministic.
* Tile-multiple assertion: kernels 3–9 and the FP8 kernel assume tile-multiple shapes; the runner prints `status=SKIP_TILE` instead of running them otherwise. Kernels 1–2 are bounds-checked (any shape); kernel 10 and its fused/grouped variants handle any M and N, K multiples of 8 (zero-filled `cp.async` edges, guarded stores).
* Timing runs use `beta = 0`; the `beta = 0.5` check is a separate, untimed run (`bench/run_all.py`).
