# Hand-written CUDA kernels for transformers: GEMM, fused attention, inference decode, multi-GPU

I hold an M.Sc. in High Performance Computing. My thesis ported a production fusion-plasma code to multi-node H100 clusters with HIP: up to **32.9× over the CPU code** and **8.6× over the previous OpenMP GPU port**, scaling to 48 GPUs ([thesis, DOI](https://doi.org/10.17617/2.3737841)).

This repo is the transformer forward pass, written from scratch in CUDA C++ and inline PTX (`cp.async`, `ldmatrix`, `mma.sync`, TMA, mbarrier). Each kernel is profiled with Nsight Compute and benchmarked against **cuBLAS, CUTLASS, PyTorch and nccl-tests** on the same hardware.

*Developed with AI coding assistants; I designed the experiments, reviewed the code and verified every result against FP64 references and profiler counters.*

![summary](docs/img/hero.png)
*RTX PRO 2000 Blackwell Laptop (sm_120), CUDA 12.8; medians of interleaved rounds. GEMM panel: kernels 1–10 from one
sweep; kernel 15 and the baselines beside it from a second sweep, where kernel 10 runs at 32.2 TFLOPS.*

| What | Strongest measured result | Proof |
|---|---|---|
| **FP16 Tensor Core GEMM**: PTX `mma.sync`, then a TMA + mbarrier + warp-specialised mainloop | **within 1.5 % of CUTLASS in cycles, 6 % fewer than cuBLAS** (ncu, locked clocks); tensor pipe 94 % (CUTLASS 95 %); 37.8 TFLOPS @ 4096³ free-running | [cute_gemm.md](docs/cute_gemm.md), [walkthrough](docs/gemm_walkthrough.md) |
| **Fused attention** (FlashAttention-style, causal/full) | **24–34 TFLOPS, 3.7–6.2× faster than unfused cuBLAS, ~70× less HBM traffic** | [attention.md](docs/attention.md) |
| **Paged-KV decode attention** (GQA, split-K, Tensor Cores) | **median 81 % (65–93 %) of DRAM copy bandwidth** at context ≥ 8k; within ±5 % of cuDNN SDPA in most configs | [memory_bound.md](docs/memory_bound.md) |
| **W4A16 GEMV** (INT4, pre-shuffled weights, Tensor Cores) | **2.3–2.9× faster than cuBLAS FP16 at batch 1** | [memory_bound.md](docs/memory_bound.md#2-weight-only-quantised-gemv-w4a16-int4-group-128-and-w8a16-fp8-per-channel) |
| **NCCL tensor parallelism** (Megatron MLP, 2× T4) | high-priority comm stream cuts NCCL start delay **1.34 → 0.17 ms**: iteration **−22 % vs serial** | [multi_gpu.md](docs/multi_gpu.md) |

*Single-GPU numbers: a laptop RTX PRO 2000 Blackwell (sm_120), on which cuBLAS runs generic sm_80 kernels, so CUTLASS
is the stricter baseline. All caveats: [How to trust the numbers](#how-to-trust-the-numbers).*

## 1 · GEMM: 0.13 → 37.8 TFLOPS, one idea at a time
From naive FP32 to PTX Tensor Cores and a TMA mainloop. The FP32 steps reach 95 % of cuBLAS SGEMM, and the Tensor Core steps
pass cuBLAS GemmEx. Each step is explained with ncu counters and SASS in the [walkthrough](docs/gemm_walkthrough.md),
along with the autotune sweep, the L2-friendly block order (ncu: DRAM traffic 464 → 163 MB), ragged M and fused epilogues.

| # | step | TFLOPS @4096³ | what the profiler said |
|---|---|---|---|
| 1 | naive | 0.13 | uncoalesced: `lg_throttle` 165 cycles/issue |
| 5 | 2D register blocking | 5.27 | FMA pipe 59 %, but 268 M bank conflicts |
| 8 | `cp.async` pipeline | 6.46 | FMA pipe 76 %; issue-bound, not latency-bound |
| 9 | WMMA | 27.7 | tensor pipe 78 %, stalled on synchronous loads |
| 10 | **`ldmatrix` + `mma.sync` PTX + XOR swizzle** | **30.7** | **1,827 bank conflicts in 35.7 M wavefronts** |
| — | cuBLAS GemmEx / CUTLASS 3.9 | 26.4 / 32.7 | baselines, same process, interleaved |
| 15 | **TMA + mbarrier + warp-specialised producer** ([§6](#6--cute-and-a-hopper-style-mainloop-on-sm_120)) | **37.8** | tensor pipe 94 %; second sweep, where kernel 10 / cuBLAS / CUTLASS run at 32.2 / 28.1 / 36.1 |

## 2 · Fused attention: the S×S matrix never touches memory
One kernel computes `softmax(QKᵀ/√d)V` with an online softmax. **P is repacked from the S accumulators straight into the A
operand of the second MMA**, with no shared-memory round trip. Causal tiles above the diagonal are skipped, and Q/K/V are
read with strides straight from a packed QKV buffer. ncu: compute-bound, 0 spills, DRAM 4 % utilised.
[Details](docs/attention.md).

| | fused | unfused cuBLAS+softmax |
|---|---|---|
| TFLOPS (D=64 / 128, full mask) | **26–30 / 30–34** | 4–6 / 6–9 |
| HBM traffic, S=4096, 32 heads | **60 MB (ncu-measured)** | ≥ 4.3 GB (analytic minimum) |
| max error vs FP64 CPU | **3 × 10⁻⁴** (FP16 rounding floor) | 1.5 × 10⁻³ |

## 3 · FP8 GEMM
`mma.sync.m16n8k32` E4M3 with FP32 accumulate. The fragment layouts match the FP16 `ldmatrix` path, so the swizzle and
pipeline carry over unchanged. At 4096³: **58.0 TFLOPS, 1.9× my FP16 kernel and 1.7× cuBLAS FP16** (29.9 / 35.0).
[Details and raw output](docs/gemm_walkthrough.md#fp8-e4m3-kernel-13--13_fp8_mmacuh).

## 4 · A full decoder layer, and PyTorch ops
Seven kernels for one layer (LayerNorm, QKV, attention, projection, MLP), with bias/GELU/residual fused into the GEMM
epilogues. It is **1.3–3.3× faster than composing cuBLAS calls**, and 6 × 10⁻⁴ from an FP64 reference. As PyTorch custom
ops (`gemm_fused`, `flash_attn`) the same layer beats PyTorch 2.11 eager (cuBLASLt + SDPA). The gain comes from fusion:
plain GEMM+bias is 0.79× of cuBLASLt, and cuDNN attention is ahead in most configs.
[Details, SDPA backend comparison](docs/layer_and_pytorch.md).

| Full GPT-style layer, causal FP16 | PyTorch eager | ops from this repo | speed-up |
|---|---|---|---|
| dm=1024, 16×64, B=4 S=2048 | 10.9 ms | **9.1 ms** | 1.21× |
| dm=1024, 16×64, B=2 S=4096 | 13.9 ms | **11.3 ms** | 1.24× |
| dm=4096, 32×128 (7B-class), B=2 S=2048 | 79.8 ms | **64.7 ms** | 1.23× |

## 5 · Memory-bound inference: decode attention, quantised GEMV, fused norm
Here the metric is **% of the measured DRAM copy bandwidth** (328 GB/s), not FLOPs.
* **Paged-KV GQA decode:** flash-decoding split-K with a wave-efficiency rule, and a Tensor Core variant once the CUDA-core
  version becomes instruction-bound. Reading the pages directly is **5.4× faster (median) than gather + SDPA**.
* **W4A16 / W8A16 GEMV:** W4 2.3–2.9× faster than cuBLAS FP16 at batch 1, 1.7–2.1× at batch 16.
* **Fused residual + RMSNorm + FP8 quant:** 1.6–1.9× faster than three kernels; `torch.compile` matches it.

Where cuDNN is still ahead, and the ncu evidence for every claim: [docs/memory_bound.md](docs/memory_bound.md).

![memory-bound roofline](docs/img/roofline_memory_bound.png)

## 6 · CuTe and a Hopper-style mainloop on sm_120
Kernel 14 rewrites kernel 10 in CuTe (CUTLASS 3.x); a checker proves the layouts identical (0 of 118,784 offsets
differ). A probe showed that sm_120 runs TMA, transaction mbarriers and clusters, but not `wgmma`. So kernel 15 keeps the
`mma.sync` consumers and replaces the `cp.async` ring with one producer warp issuing TMA into a full/empty mbarrier ring.
Free-running it is 1.17–1.24× kernel 10. [Details](docs/cute_gemm.md).

| 4096³, ncu | kernel 10 (`cp.async`) | kernel 15 (TMA + warp spec.) | CUTLASS |
|---|---|---|---|
| tensor pipe busy | 73 % | **94 %** | 95 % |
| cycles | baseline | **−22 %** | |

## 7 · Multi-GPU: NCCL all-reduce and tensor parallelism
An all-reduce benchmark and a Megatron-style tensor-parallel MLP (one all-reduce per MLP), run on Kaggle's 2× T4 by an
unattended script. The all-reduce **matches nccl-tests (1.00–1.03× at ≥ 16 MB)**, and NCCL's tuning log confirms the
LL → Simple protocol switch exactly where the curve steps. Overlap beats one-all-reduce TP by 1.07–1.37×. Nsight Systems
showed each chunk's NCCL kernel starting one GEMM chunk late. **A high-priority comm stream fixes that** (1.34 → 0.17 ms):
the iteration is 22 % shorter than serial instead of 14 %. Speed-ups against one GPU (1.47–2.31×) are inflated by the
T4's 70 W power cap; [docs/multi_gpu.md](docs/multi_gpu.md) has the clock log.

![nsys trace: serial vs overlap vs high-priority overlap](docs/img/tp_nsys_trace.png)

## Scaling to datacenter GPUs
This GPU has no `wgmma` or `tcgen05`, so I did not write kernels I cannot measure. [docs/hopper_blackwell_port.md](docs/hopper_blackwell_port.md)
maps each design choice here to Hopper (sm_90a) and datacenter Blackwell (sm_100a): what carries over, what changes,
and what I would build first. Kernel 15 already is the TMA + producer-warp half of a Hopper mainloop. For multi-GPU, an
α-β model fitted on the measured all-reduce (α = 51 µs, B = 4.05 GB/s) extrapolates a 70B-class MLP to 2–8× H100. This
is a **model, not a measurement**: datasheet peaks × assumed efficiencies, all printed
([docs/multi_gpu.md §4](docs/multi_gpu.md#4-alpha-beta-model-and-the-8-h100-extrapolation)).

## How to trust the numbers
* **Measured ceilings, not datasheets:** FP16 `mma` 72.8, FP8 `mma` up to 109 TFLOPS, DRAM 328 GB/s ([`scripts/peaks.cu`](scripts/peaks.cu)).
* **Laptop GPU:** a power-capped RTX PRO 2000 Blackwell Laptop (sm_120, 26 SMs, 8 GB), CUDA 12.8. It swings ±10–30 %,
  so comparisons use interleaved rounds and differences under ~5 % are noise. Free-running and ncu locked-clock numbers
  are both reported.
* **cuBLAS on sm_120** runs a generic `cutlass_80_*` kernel (confirmed with nsys). ">100 % of cuBLAS" means that: under
  locked clocks kernel 10 is 92 % of cuBLAS and 81 % of CUTLASS.
* **Multi-GPU:** 2× T4 over PCIe through host memory, capped at 70 W, so speed-ups against one GPU are optimistic; mode
  comparisons are paired within a round. The H100 numbers are a labelled model.
* **Correctness is independent:** FP64 CPU references, FP16-rounded inputs, K-scaled tolerances, fuzzed tile configs
  ([`docs/correctness.md`](docs/correctness.md)). It caught a real bug in my *baseline's* softmax.
* **Raw data:** every CSV in [`results/`](results/), ncu profiles in [`profiles/`](profiles/), SASS audit in [`docs/sass_summary.md`](docs/sass_summary.md).

## Reproduce
```bash
cmake -S . -B build-sm120 -DCMAKE_CUDA_ARCHITECTURES=120 && cmake --build build-sm120 -j   # CUDA >= 12.8; fetches CUTLASS v3.9.2
build-sm120/gemm --kernel 10 --size 4096 --check                     # GEMM (ids: --list; 15 = TMA kernel)
build-sm120/attn --b 2 --h 16 --s 4096 --d 64 --causal --check       # fused attention
build-sm120/decode --impl v2 --b 1 --hq 32 --hkv 8 --d 128 --ctx 32768 --ragged --check
python python/test_and_bench.py                                      # PyTorch ops vs eager / SDPA
```
Every sweep, plot and profiling command: [docs/reproduce.md](docs/reproduce.md). Multi-GPU: [kaggle/README.md](kaggle/README.md).

## Limits and next steps
* **Forward pass only.** The FlashAttention-2 backward is designed, not implemented ([roadmap](docs/roadmap.md)).
* **Attention:** D ∈ {64, 128}, no sliding window. cuDNN is ahead in most attention configs and in decode at batch 1
  with G = 1.
* **W4 GEMV at batch 16** is limited by X-fragment loads (ncu `lg_throttle`). Next: stage X through `ldmatrix`.
* **No `wgmma` / `tcgen05` on this part.** Next: persistent stream-K scheduling, and wgmma consumers on kernel 15's
  producer once I have Hopper access.
* **Multi-GPU:** PCIe T4s only; bandwidth differed by 1.9× between two Kaggle machines.

| Code map | |
|---|---|
| GEMM kernels 1–15 (incl. FP8, CuTe, TMA) | [`src/kernels/`](src/kernels/) |
| Fused attention, decoder layer | [`src/attention/`](src/attention/), [`src/layer/`](src/layer/) |
| Decode, GEMV, norm | [`src/decode/`](src/decode/), [`src/gemv/`](src/gemv/), [`src/norm/`](src/norm/) |
| PyTorch extension | [`python/`](python/) |
| NCCL benchmarks, Kaggle package | [`src/multigpu/`](src/multigpu/), [`kaggle/`](kaggle/) |
| Benchmarks, plots, profiling | [`bench/`](bench/), [`scripts/`](scripts/), [`profiles/`](profiles/) |

*Reference ideas: S. Boehm's matmul walkthrough, NVIDIA CUTLASS docs, FlashAttention 1/2 papers; no code copied from the referenced projects.*

License: [MIT](LICENSE) · Matteo Arrigo · [linkedin.com/in/matteoarrigo](https://www.linkedin.com/in/matteoarrigo)
