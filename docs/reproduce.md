# Reproduce: every command

All single-GPU numbers come from these commands on an sm_120 part with CUDA ≥ 12.8. For another GPU, change
`CMAKE_CUDA_ARCHITECTURES`. Results land in [`results/`](../results/), figures in [`img/`](img/).

```bash
export PATH=/usr/local/cuda-12.8/bin:$PATH        # CUDA >= 12.8 for sm_120 (change CMAKE_CUDA_ARCHITECTURES for other GPUs)
cmake -S . -B build-sm120 -DCMAKE_CUDA_ARCHITECTURES=120 && cmake --build build-sm120 -j     # fetches CUTLASS v3.9.2
build-sm120/gemm --kernel 10 --size 4096 --check --beta 0.5                                     # GEMM (ids: --list)
build-sm120/attn --b 2 --h 16 --s 4096 --d 64 --causal --check                                   # fused attention
build-sm120/gemm_fp8 --size 4096                                                                 # FP8 GEMM
build-sm120/layer --b 4 --s 2048 --h 16 --d 64 --check --cpu-check                               # end-to-end layer (CPU check: small configs)
python3 bench/run_attn.py && python3 bench/run_layer.py && python3 bench/run_all.py              # sweeps -> results/*.csv
python3 scripts/plot_showcase.py                                                                 # figures -> docs/img/
python python/test_and_bench.py                                                                  # PyTorch ops (torch cu128 wheel)
build-sm120/decode --impl v2 --b 1 --hq 32 --hkv 8 --d 128 --ctx 32768 --ragged --check           # paged decode (v1|v2|v3)
build-sm120/gemv --impl w4 --m 1 --n 11008 --k 4096 --check                                       # W4A16 GEMV (w4|fp8|cublas)
build-sm120/norm --impl fused --t 4096 --h 4096 --check                                            # fused norm (fused|unfused)
build-sm120/gemm --kernel 15 --size 4096 --check && build-sm120/tma_probe && build-sm120/cute_swizzle_check
python3 bench/run_decode.py && python3 bench/run_gemv_norm.py && scripts/profile_memory_bound.sh   # memory-bound sweeps + ncu
python3 scripts/roofline_memory_bound.py                                                          # -> docs/img/roofline_memory_bound.png
# multi-GPU: see kaggle/README.md (Kaggle 2x T4); then ingest_kaggle.py <tarball>, plot_multigpu.py, nsys_tp_trace.py,
#            gpu_clocks_report.py <run dir>, alpha_beta_model.py
```

GEMM profiling under WSL2 (ncu, locked clocks) and per-kernel ids: [gemm_walkthrough.md](gemm_walkthrough.md#reproduce).
