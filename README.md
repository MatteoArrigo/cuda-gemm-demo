# From naive GEMM to a fused transformer layer — hand-written CUDA on Blackwell

Every kernel here is written from scratch in CUDA C++ / inline PTX (`cp.async`, `ldmatrix`, `mma.sync`), verified against an independent
reference, profiled with Nsight Compute, and benchmarked against **cuBLAS, CUTLASS and PyTorch**. No kernel is a wrapper around a library.

![summary](docs/img/hero.png)

## Headline results
*RTX PRO 2000 Blackwell Laptop (sm_120, 26 SMs, 8 GB), CUDA 12.8. Medians of interleaved rounds; ceilings are measured, not datasheet.*

| What | Result | Proof |
|---|---|---|
| **FP16 Tensor Core GEMM** (kernel 10: swizzled smem + `cp.async` ring + `ldmatrix` + `mma.sync.m16n8k16`) | **30.7 TFLOPS @ 4096³ = 236× the naive kernel, 116 % of cuBLAS, 94 % of CUTLASS** (free-running; under ncu's locked clocks 92 % / 81 %) | [walkthrough](docs/gemm_walkthrough.md), ncu, SASS |
| **FP8 (E4M3) GEMM** (`mma.sync.m16n8k32`) | **58 TFLOPS @ 4096³ = 1.9× my FP16 kernel, 1.7× cuBLAS FP16** · kernel matches an FP16 GEMM of the same quantised inputs to 1e-7 (checks the kernel, not FP8 quantisation error) | [`results/fp8_results.txt`](results/fp8_results.txt) |
| **Fused attention** (FlashAttention-style, causal/full, D=64/128, any S) | **24–34 TFLOPS; 3.7–6× faster than unfused cuBLAS (up to 12× causal); ~70× less HBM traffic; 5× more accurate** | [docs/attention.md](docs/attention.md) |
| **Full transformer layer** (fused epilogues + fused attention, one pipeline) | **1.3–3.3× faster than composing cuBLAS calls**; **1.2× faster than PyTorch 2.11 eager** (cuBLASLt + SDPA) on the same layer | [`results/layer_sweep.csv`](results/layer_sweep.csv) |
| **PyTorch integration** (custom ops, drop-in in a real layer) | `gemm_fused` / `flash_attn` ops match PyTorch's own FP16 accuracy; a full layer built from them is **1.21–1.24× faster than PyTorch eager**; attention is within 0.7–1.2× of PyTorch's FlashAttention backend | [`python/`](python/) |
| **Correctness** | every kernel gated by an independent **FP64 CPU reference** (not just "matches cuBLAS"); ragged shapes, fuzzed tile configs | [correctness](docs/correctness.md) |

## What is in the repo

```mermaid
flowchart LR
  A["10 GEMM kernels<br/>naive → Tensor Cores"] --> B["FP8 GEMM<br/>mma.m16n8k32"]
  A --> C["Fused attention<br/>online softmax, P in registers"]
  A --> D["Fused epilogues<br/>bias · GELU · residual · FP16 out"]
  C --> E["Transformer layer<br/>LN → QKV → attn → proj → MLP"]
  D --> E
  E --> F["PyTorch ops<br/>vs eager + SDPA"]
  G["Nsight Compute · SASS · measured roofline"] -.-> A & C & E
```

| Area | Files |
|---|---|
| GEMM, 10 steps (FP32 SGEMM → WMMA → PTX Tensor Cores), CUTLASS/cuBLAS baselines, autotune, grouped block order, ragged M, fused epilogue | [`src/kernels/`](src/kernels/), [`src/main.cu`](src/main.cu) |
| FP8 GEMM | [`src/kernels/13_fp8_mma.cuh`](src/kernels/13_fp8_mma.cuh), [`src/fp8_main.cu`](src/fp8_main.cu) |
| Fused attention + unfused baseline | [`src/attention/`](src/attention/), [`src/attn_main.cu`](src/attn_main.cu) |
| End-to-end layer (fused vs library) | [`src/layer/transformer_layer.cuh`](src/layer/transformer_layer.cuh), [`src/layer_main.cu`](src/layer_main.cu) |
| PyTorch extension + tests/benchmarks | [`python/`](python/) |
| Benchmarks, plots, profiling scripts | [`bench/`](bench/), [`scripts/`](scripts/), [`profiles/`](profiles/) |

## 1 · GEMM: 0.13 → 30.7 TFLOPS, one idea at a time
FP32 steps (1–8) reach 95 % of cuBLAS SGEMM; the Tensor Core steps (9–10) then pass cuBLAS GemmEx. Each row is explained with ncu counters and SASS in the [walkthrough](docs/gemm_walkthrough.md).

| # | step | TFLOPS @4096³ | what the profiler said |
|---|---|---|---|
| 1 | naive | 0.13 | uncoalesced: `lg_throttle` 165 cycles/issue |
| 3 | shared-memory tiling | 0.88 | 2 `LDS` per `FFMA` — shared-memory issue bound |
| 5 | 2D register blocking | 5.27 | FMA pipe 59 %, but 268 M bank conflicts |
| 6 | `float4` + conflict-free layout | 6.30 | conflicts 268 M → 4 k; scheduler saturated |
| 8 | `cp.async` pipeline | 6.46 | FMA pipe 76 %; issue-bound, not latency-bound |
| 9 | WMMA | 27.7 | tensor pipe 78 %, stalled on synchronous loads |
| 10 | **`ldmatrix` + `mma.sync` PTX + XOR swizzle** | **30.7** | **1,827 bank conflicts in 35.7 M wavefronts; tensor pipe 74 %** (cuBLAS 87 %, CUTLASS 95 %) |
| — | cuBLAS GemmEx / CUTLASS 3.9 | 26.4 / 32.7 | baselines, same process, interleaved |

Extras on kernel 10: autotuned tile/stage sweep (8 configs), L2-friendly grouped block order (**ncu-proven DRAM traffic 464 → 163 MB**), ragged M via `cp.async` zero-fill, and a fused bias+ReLU epilogue that matches its predicted 8·M·N-byte saving.
Honest reading of ">100 % of cuBLAS": cuBLAS runs a generic `cutlass_80_*` kernel on this sm_120 part (confirmed with nsys); under locked clocks my kernel is 92 % of it.

## 2 · Fused attention: the S×S matrix never touches memory
One kernel does `softmax(QKᵀ/√d)V` with an online softmax; **P is repacked from the S accumulators straight into the A operand of the second MMA** (no shared-memory round trip). Causal tiles above the diagonal are skipped, blocks are scheduled heaviest-first, Q/K/V are read with strides (zero-copy from a packed QKV buffer).

![attention](docs/img/attn_tflops.png)

| | fused | unfused cuBLAS+softmax |
|---|---|---|
| TFLOPS (D=64 / 128, full mask) | **26–30 / 30–34** | 4–6 / 6–9 |
| HBM traffic, S=4096, 32 heads | **60 MB (ncu-measured)** | ≥ 4.3 GB (S written, softmax read+write, read again) |
| max error vs FP64 CPU | **3 × 10⁻⁴** (FP16 rounding floor) | 1.5 × 10⁻³ (scores rounded to FP16 in HBM) |

Nsight Compute: **tensor pipe 65–69 % active, 0 register spills, 0 shared-store conflicts, DRAM 4 % utilised** → compute-bound at ≈ 2,300 FLOP/B (ridge ≈ 220). 24–34 TFLOPS is ~40–47 % of the measured 72.8 TFLOPS `mma` ceiling and on par with the repo's best GEMM. Causal speed-ups (up to 12×) are partly the skipped half, as the unfused path does full S² work. Details, tile autotune and limits: [docs/attention.md](docs/attention.md).

## 3 · FP8: twice the math per instruction
`mma.sync.m16n8k32` E4M3 with FP32 accumulate. The A/B fragment layouts coincide with the FP16 `ldmatrix` path when B is stored `[N][K]`, so the swizzle and pipeline carry over unchanged; alpha carries the per-tensor dequantisation scale.

| 4096³ (median of 3 runs, same process) | TFLOPS |
|---|---|
| **FP8 kernel (this repo)** | **58.0** |
| FP16 kernel 10 (this repo) | 29.9 |
| cuBLAS FP16 | 35.0 |

(2048³: 72 TFLOPS. Large sizes throttle on this laptop part; the FP8 `mma` register-only ceiling measured 109 TFLOPS when cool.)

## 4 · End-to-end: one decoder layer, fused vs composed
LayerNorm → QKV GEMM(+bias) → causal attention reading the packed QKV buffer → output GEMM(+bias+residual) → LayerNorm → MLP GEMM(+bias+GELU) → GEMM(+bias+residual): 7 kernels, FP16 activations end to end.
The baseline is the standard composition: cuBLAS GEMMs + separate bias/GELU/residual kernels + unfused attention.

![layer](docs/img/layer_e2e.png)

Fused layer vs FP64 CPU reference: **6 × 10⁻⁴** (5 configs, incl. ragged S and D=128). Gain grows with sequence length because the unfused path pays O(S²) HBM traffic; on a 7B-class layer at S ≤ 1k the GEMMs dominate, so the gain is smaller (1.3×).

## 5 · PyTorch integration
Two custom ops ([`python/`](python/), built with `torch.utils.cpp_extension`): `gemm_fused(x, w, bias, gelu, residual)` and `flash_attn(q, k, v, causal, out_bshd)` (strided inputs, so q/k/v are zero-copy views of the packed QKV tensor). Validated against an FP32 reference (errors **identical to torch's own FP16 kernels**: 2.8–4.4 × 10⁻⁴), then benchmarked against PyTorch 2.11 + cu128 on the same GPU ([`results/torch_bench.csv`](results/torch_bench.csv), single-shot medians, so ±10 % noise):

| Full GPT-style layer, causal FP16 | PyTorch eager (cuBLASLt + SDPA) | same layer, ops from this repo | speed-up |
|---|---|---|---|
| dm=1024, 16×64, B=4 S=2048 | 10.9 ms | **9.1 ms** | 1.21× |
| dm=1024, 16×64, B=2 S=4096 | 13.9 ms | **11.3 ms** | 1.24× |
| dm=4096, 32×128 (7B-class), B=2 S=2048 | 79.8 ms | **64.7 ms** | 1.23× |

Attention alone vs every PyTorch SDPA backend (ms, lower is better; math backend is 20–100× slower and omitted):

| config | **ours** | FlashAttention (PyTorch) | mem-efficient | cuDNN |
|---|---|---|---|---|
| D=64, S=2048, causal | **1.15** | 1.38 | 2.45 | 1.06 |
| D=64, S=4096, full | 4.96 | 4.11 | 9.62 | 3.96 |
| D=128, S=2048, full | **6.71** | 7.56 | 10.31 | 4.68 |
| D=128, S=4096, full | **9.14** | 9.65 | 17.99 | 7.66 |
| D=128, S=4096, causal | 5.38 | 4.74 | 9.74 | 4.29 |

Reading it straight: a from-scratch kernel **beats PyTorch's FlashAttention and mem-efficient backends on D=128 full-mask and is 1.4–2.1× faster than the mem-efficient backend in every case**, trails FlashAttention by up to ~30 % on D=64 and is **behind NVIDIA's cuDNN attention in most cases** (cuDNN is the one to beat, and the gap is the tensor-pipe utilisation analysed in [docs/attention.md](docs/attention.md)). For GEMMs, the fused bias+GELU epilogue is 1.28× faster than eager F.linear+gelu, residual is on par (1.02×), but plain GEMM+bias is **0.79× of cuBLASLt**, which already fuses bias natively. The layer-level win comes from fusing epilogues and attention, not from beating cuBLAS at raw GEMM.

## How to trust the numbers
* **Measured ceilings, not datasheets**: FP32 16.7, FP16 `mma` 72.8, FP8 `mma` up to 109 TFLOPS, DRAM 328 GB/s ([`scripts/peaks.cu`](scripts/peaks.cu)).
* **Laptop GPU noise** (power-capped, ±10–30 % swings, throttles under sustained load): comparisons use interleaved rounds within the same size; differences under ~5 % are noise; both free-running and ncu-locked-clock numbers are reported.
* **Correctness is independent**: FP64 CPU references on sampled rows/entries, FP16-rounded inputs, K-scaled tolerances ([`docs/correctness.md`](docs/correctness.md)). The process caught a real bug in my *baseline's* softmax — the fused kernel was right.
* **Everything is reproducible** from CSVs in [`results/`](results/) and the commands below.

## What this maps to
| Role requirement | Where it is shown |
|---|---|
| Low-level CUDA C++ / PTX / SASS | inline PTX for `cp.async`, `ldmatrix`, `mma` (FP16, FP8); SASS audit of every kernel ([`docs/sass_summary.md`](docs/sass_summary.md)) |
| GEMM, attention, Tensor Cores, CUTLASS | §1–§3; CUTLASS 3.9 used as the measured baseline |
| Nsight profiling, memory- vs compute-bound reasoning | ncu stall attribution, roofline from measured ceilings, traffic analysis of fusion ([`docs/ncu_findings.md`](docs/ncu_findings.md), [`docs/attention.md`](docs/attention.md)) |
| Production-grade performance for research workloads | end-to-end layer, PyTorch ops, ragged shapes, fused epilogues |
| Large-scale clusters / multi-GPU | **not covered — single-GPU laptop**. Porting notes for Hopper/datacenter Blackwell (TMA, `wgmma`, `tcgen05`, warp specialisation): [`docs/hopper_blackwell_port.md`](docs/hopper_blackwell_port.md) |

## Reproduce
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
```

## Limits and next steps
Forward pass only (no attention backward); D ∈ {64,128}; no GQA/sliding-window; FP8 GEMM has no ragged-edge path; single GPU (no NCCL/tensor-parallel overlap); no `wgmma`/TMA because this part is sm_120 — see the port notes. Next: `ldmatrix`→`mma` software pipelining in attention, FP8 attention, CuTe/CUTLASS 3.x port, persistent stream-K scheduling, multi-GPU overlap.

*Reference ideas: S. Boehm's matmul walkthrough (progression of ideas), NVIDIA CUTLASS docs, FlashAttention 1/2 papers; all code here written independently.*
