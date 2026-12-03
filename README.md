# From naive GEMM to a fused transformer layer — hand-written CUDA on Blackwell

Every kernel here is written from scratch in CUDA C++ / inline PTX (`cp.async`, `ldmatrix`, `mma.sync`), verified against an independent
reference, profiled with Nsight Compute, and benchmarked against **cuBLAS, CUTLASS and PyTorch**. No kernel is a wrapper around a library.

![summary](docs/img/hero.png)

## Headline results
*RTX PRO 2000 Blackwell Laptop (sm_120, 26 SMs, 8 GB), CUDA 12.8. Medians of interleaved rounds; ceilings are measured, not datasheet.*

| What | Result | Proof |
|---|---|---|
| **FP16 Tensor Core GEMM** (kernel 10: swizzled smem + `cp.async` ring + `ldmatrix` + `mma.sync.m16n8k16`) | **30.7 TFLOPS @ 4096³ = 232× the naive kernel, 116 % of cuBLAS, 94 % of CUTLASS** (free-running; under ncu's locked clocks 92 % / 81 %) | [walkthrough](docs/gemm_walkthrough.md), ncu, SASS |
| **FP8 (E4M3) GEMM** (`mma.sync.m16n8k32`) | **58 TFLOPS @ 4096³ = 1.9× my FP16 kernel, 1.7× cuBLAS FP16** · kernel matches an FP16 GEMM of the same quantised inputs to 1e-7 (checks the kernel, not FP8 quantisation error) | [`results/fp8_results.txt`](results/fp8_results.txt) |
| **Fused attention** (FlashAttention-style, causal/full, D=64/128, any S) | **24–34 TFLOPS; 3.7–6× faster than unfused cuBLAS (up to 12× causal); ~70× less HBM traffic; 5× more accurate** | [docs/attention.md](docs/attention.md) |
| **Full transformer layer** (fused epilogues + fused attention, one pipeline) | **1.3–3.3× faster than composing cuBLAS calls**; **1.2× faster than PyTorch 2.11 eager** (cuBLASLt + SDPA) on the same layer | [`results/layer_sweep.csv`](results/layer_sweep.csv) |
| **PyTorch integration** (custom ops, drop-in in a real layer) | `gemm_fused` / `flash_attn` ops match PyTorch's own FP16 accuracy; a full layer built from them is **1.21–1.24× faster than PyTorch eager**; attention is within 0.7–1.2× of PyTorch's FlashAttention backend | [`python/`](python/) |
| **Paged-KV decode attention** (GQA, flash-decoding split-K, Tensor Core variant) | reads the paged cache directly at 79–93 % of DRAM copy bandwidth; **within ±5 % of PyTorch's cuDNN SDPA in most configs** (which needs a contiguous cache: gather + SDPA = **5.4× slower**, median) | [docs/memory_bound.md](docs/memory_bound.md) |
| **W4A16 / W8A16 GEMV** (INT4 g128, FP8 per-channel, Tensor Cores, pre-shuffled weights) | **2.3–2.9× faster than cuBLAS FP16 at batch 1** (W4), 1.5–1.6× (FP8); ncu explains the batch-16 limit | [docs/memory_bound.md](docs/memory_bound.md) |
| **Kernel 10 in CuTe, and with TMA + mbarrier + warp specialisation** | CuTe: layouts proven identical (0 / 118,784 offsets differ), same SASS mix, no cost; TMA version: **−22 % cycles vs kernel 10, tensor pipe 94 % (CUTLASS 95 %)**, 1.17–1.24× free-running | [docs/cute_gemm.md](docs/cute_gemm.md) |
| **Multi-GPU** (NCCL all-reduce busbw, Megatron TP MLP, compute/comm overlap), on Kaggle 2× T4 | all-reduce **matches nccl-tests (1.00–1.03× at ≥ 16 MB)**, NCCL's LL→Simple protocol switch verified; overlap **1.07–1.37×** the one-all-reduce TP; nsys: a **high-priority comm stream** cuts NCCL's start delay 1.34 → 0.17 ms (iteration −22 % vs serial, from −14 %) | [docs/multi_gpu.md](docs/multi_gpu.md) |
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
| Memory-bound inference kernels: paged decode, quantised GEMV, fused norm | [`src/decode/`](src/decode/), [`src/gemv/`](src/gemv/), [`src/norm/`](src/norm/) + runners `src/{decode,gemv,norm}_main.cu` |
| CuTe GEMM (kernel 14), TMA + warp-specialised GEMM (kernel 15), sm_120 TMA probe | [`src/kernels/14_cute_mma.cuh`](src/kernels/14_cute_mma.cuh), [`src/kernels/15_tma_ws.cuh`](src/kernels/15_tma_ws.cuh), [`scripts/tma_probe.cu`](scripts/tma_probe.cu) |
| Multi-GPU (NCCL): all-reduce benchmark, tensor-parallel MLP, Kaggle package | [`src/multigpu/`](src/multigpu/), [`kaggle/`](kaggle/) |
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

## 6 · Memory-bound inference: decode attention, quantised GEMV, fused norm
The metric here is **% of the measured DRAM copy bandwidth** (328 GB/s), not FLOPs. Full analysis in
[docs/memory_bound.md](docs/memory_bound.md).

* **Paged-KV decode with GQA** ([`src/decode/paged_decode.cuh`](src/decode/paged_decode.cuh)):
  * **v1** (one CTA per sequence × KV head) keeps DRAM only 17 % busy at batch 1.
  * **v2** splits the sequence (flash-decoding + LSE combine), with a wave-efficiency rule that avoids a partial last
    wave (measured: 80 CTAs on 78 slots lose 18 %). 4.8× under ncu.
  * **v3** maps the G query heads onto Tensor Core rows when the CUDA-core version becomes instruction-bound
    (G = 8: issue 54 % → 18 %).
  * **vs PyTorch:** within ±5 % of cuDNN SDPA in most configs, and 1.0–1.5× faster than the flash backend. SDPA needs a
    contiguous cache, and **gather + SDPA is 5.4× slower (median)** than reading the pages directly. cuDNN is ahead by
    about 17 % at batch 1 with G = 1, and by 12 % under ncu at B = 32, G = 8 (87 % vs 77 % DRAM busy).
* **W4A16 / W8A16 GEMV** ([`src/gemv/wq_gemv.cuh`](src/gemv/wq_gemv.cuh)): Tensor Cores even at batch 1, with
  weights pre-shuffled so one 128-bit load = one lane's MMA fragments, and FP16 magic-number INT4 dequant.
  * **W4 is 2.3–2.9× faster than cuBLAS FP16 at batch 1** and 1.7–2.1× at batch 16; FP8 1.3–1.6×.
  * ncu shows why W4 at batch 16 drops to 43 % DRAM busy: the X-fragment loads fill the LSU queue (`lg_throttle`).
  * Roofline model: W4 would stay weight-bound up to batch 62.
* **Fused residual + RMSNorm + per-token FP8** ([`src/norm/fused_norm.cuh`](src/norm/fused_norm.cuh)):
  * 7H instead of 13H bytes per token → **1.6–1.9× faster than three kernels** once the intermediates no longer fit
    the 32 MB L2 (they do at T = 256–1024, where the gain is 1.19–1.34×).
  * 3–6.6× faster than PyTorch eager.
  * **`torch.compile` matches it** (identical under ncu, 11–32 % faster free-running at mid sizes). Reported as is.

![memory-bound roofline](docs/img/roofline_memory_bound.png)

## 7 · CuTe and a Hopper-style mainloop on sm_120
* **Kernel 14** is kernel 10 rewritten in CuTe (CUTLASS 3.x): `Swizzle<2,3,3>` / `Swizzle<3,3,log2(BN)−3>` and a
  permuted `TiledMMA` reproduce kernel 10's layouts. [`scripts/cute_swizzle_check.cu`](scripts/cute_swizzle_check.cu)
  proves it element by element (0 of 118,784 offsets differ). Same SASS instruction mix per k-tile; 99 instead of 161
  lines; performance level or slightly ahead (median +4.5 % over 12 paired configs).
* **Kernel 15**: a probe ([`scripts/tma_probe.cu`](scripts/tma_probe.cu)) shows sm_120 runs TMA, transaction mbarriers
  and clusters, but not wgmma. So kernel 15 keeps the `mma.sync` consumers and replaces the cp.async ring with one
  producer warp issuing TMA into a full/empty mbarrier ring. Under ncu: **22 % fewer cycles than kernel 10, tensor
  pipe 94 % busy (kernel 10: 73 %, CUTLASS: 95 %)**, the per-k-tile `__syncthreads` gone. Free-running 1.17–1.24×
  kernel 10 and ahead of cuBLAS at every size. A SASS audit found ptxas guarding each TMA with a cluster check; using
  the `.shared::cta` destination removed it. Details: [docs/cute_gemm.md](docs/cute_gemm.md).

## 8 · Multi-GPU: NCCL all-reduce and tensor parallelism
[`src/multigpu/`](src/multigpu/):
* `nccl_allreduce` measures algbw and busbw (busbw = algbw · 2(n−1)/n), with every element verified first.
* `tp_mlp` runs a Megatron-style MLP: W1 split by columns, W2 by rows, **one all-reduce per MLP**. It is checked
  against the single-GPU result and an FP64 CPU reference, timed serial and chunked, with **GEMM/all-reduce overlap
  on separate streams**, and writes a per-chunk timeline.

The development machine has one GPU, so the measurements run on Kaggle's free **2× T4**.
[`kaggle/run_kaggle.sh`](kaggle/run_kaggle.sh) runs unattended, with per-step timeouts and a results tarball on exit:
environment discovery, the sm_75 build, smoke tests, nccl-tests as a reference, protocol-pinned sweeps, the
interleaved TP sweep, nsys, and a GPU clock/power log. The final run is below; a first run, on another machine, is
kept for the record ([docs/multi_gpu.md](docs/multi_gpu.md)).

* **All-reduce:**
  * every size checked exactly; our timing overlays nccl-tests (1.00–1.03× at ≥ 16 MB);
  * 4.03 GB/s busbw over PCIe through host memory. The first run's machine reached 7.50: Kaggle allocations
    differ by 1.9×.
* **Protocol, verified:** NCCL's tuning log shows LL up to 64 KB and Simple from 128 KB, exactly where the curve
  steps. Pinned, LL costs 1.83–2.00× at large sizes. The α-β fit on ≥ 1 MiB gives α = 51 µs, B = 4.05 GB/s; one
  line over all sizes misfits by 40 %.
* **TP MLP:** all shapes pass. Modes interleaved round by round, compared as same-round ratios.
  * Overlap beats the one-all-reduce TP by 1.07–1.37×.
  * Against one GPU: 1.47–2.31×. The values above 2× come from the T4's **70 W power cap**: the clock log shows
    `SwPowerCap` in 97 % of busy GEMM samples, 375–1365 MHz instead of 1590. A lone GPU under continuous load clocks
    lowest.
* **Overlap, from Nsight Systems:**
  * With a normal-priority comm stream, each chunk's NCCL kernel starts only as the *next* GEMM chunk ends
    (median 1.34 ms late).
  * **A high-priority comm stream fixes that** (0.17 ms): the iteration is 22 % shorter than serial instead of
    14 %.
  * Cost: GEMM chunks running beside NCCL slow by 15–28 %.
* **α-β model (MODEL, not measured):** fitted on these numbers, extrapolated to 8× H100 under stated assumptions
  ([`scripts/alpha_beta_model.py`](scripts/alpha_beta_model.py)).

![nsys trace: serial vs overlap vs high-priority overlap](docs/img/tp_nsys_trace.png)

## How to trust the numbers
* **Measured ceilings, not datasheets**: FP32 16.7, FP16 `mma` 72.8, FP8 `mma` up to 109 TFLOPS, DRAM 328 GB/s ([`scripts/peaks.cu`](scripts/peaks.cu)).
* **Laptop GPU noise** (power-capped, ±10–30 % swings, throttles under sustained load): comparisons use interleaved rounds within the same size; differences under ~5 % are noise; both free-running and ncu-locked-clock numbers are reported.
* **Correctness is independent**: FP64 CPU references on sampled rows/entries, FP16-rounded inputs, K-scaled tolerances ([`docs/correctness.md`](docs/correctness.md)). The process caught a real bug in my *baseline's* softmax — the fused kernel was right.
* **Everything is reproducible** from CSVs in [`results/`](results/) and the commands below.

## Skills demonstrated
| Skill | Where it is shown |
|---|---|
| Low-level CUDA C++ / PTX / SASS | inline PTX for `cp.async`, `ldmatrix`, `mma` (FP16, FP8); SASS audit of every kernel ([`docs/sass_summary.md`](docs/sass_summary.md)) |
| GEMM, attention, Tensor Cores, CUTLASS | §1–§3; CUTLASS 3.9 used as the measured baseline |
| Nsight profiling, memory- vs compute-bound reasoning | ncu stall attribution, roofline from measured ceilings, traffic analysis of fusion ([`docs/ncu_findings.md`](docs/ncu_findings.md), [`docs/attention.md`](docs/attention.md)) |
| End-to-end performance work | end-to-end layer, PyTorch ops, ragged shapes, fused epilogues |
| Memory-bound / inference kernels | paged-KV GQA decode, W4A16/W8A16 GEMV, fused norm + FP8 quant, % of DRAM bandwidth with ncu evidence (§6) |
| CUTLASS 3.x / CuTe, TMA, warp specialisation | kernel 14 (CuTe, proven layout-equal), kernel 15 (TMA + mbarrier + producer warp) after probing sm_120 (§7); port notes for Hopper/datacenter Blackwell: [`docs/hopper_blackwell_port.md`](docs/hopper_blackwell_port.md) |
| Multi-GPU | NCCL all-reduce (algbw/busbw), Megatron tensor-parallel MLP with compute/communication overlap, α-β model (§8) |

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
build-sm120/decode --impl v2 --b 1 --hq 32 --hkv 8 --d 128 --ctx 32768 --ragged --check           # paged decode (v1|v2|v3)
build-sm120/gemv --impl w4 --m 1 --n 11008 --k 4096 --check                                       # W4A16 GEMV (w4|fp8|cublas)
build-sm120/norm --impl fused --t 4096 --h 4096 --check                                            # fused norm (fused|unfused)
build-sm120/gemm --kernel 15 --size 4096 --check && build-sm120/tma_probe && build-sm120/cute_swizzle_check
python3 bench/run_decode.py && python3 bench/run_gemv_norm.py && scripts/profile_memory_bound.sh   # memory-bound sweeps + ncu
python3 scripts/roofline_memory_bound.py                                                          # -> docs/img/roofline_memory_bound.png
# multi-GPU: see kaggle/README.md (Kaggle 2x T4); then ingest_kaggle.py <tarball>, plot_multigpu.py, nsys_tp_trace.py,
#            gpu_clocks_report.py <run dir>, alpha_beta_model.py
```

## Limits and next steps
* **Training:** forward pass only. The FlashAttention-2 backward is designed but not implemented
  ([docs/roadmap.md](docs/roadmap.md)).
* **Attention:** D ∈ {64, 128}; no sliding window. The FP8 GEMM has no ragged-edge path.
* **Decode:** cuDNN remains ahead at batch 1 with G = 1 and keeps DRAM busier at large batch (more bytes in flight
  than v3's 2-stage ring). Next: a deeper ring at D = 128, BF16/FP8 KV.
* **W4 GEMV at batch 16** is limited by its X-fragment loads (ncu `lg_throttle`). Next: stage X through shared memory
  / `ldmatrix`.
* **Fused norm:** level with `torch.compile`. Its value is as part of a larger fusion (into the next GEMM's prologue).
* **Hopper features:** this part (sm_120) has TMA and mbarriers but no `wgmma` / `tcgen05`, so kernel 15 is half of a
  Hopper mainloop ([port notes](docs/hopper_blackwell_port.md)). Next: persistent stream-K scheduling, TMA multicast
  across a cluster (measure first: kernel 10 is not L2-bound here).
* **Multi-GPU:**
  * 2× T4 over PCIe, through host memory. Bandwidth differed by 1.9× between two Kaggle machines.
  * Power-capped GPUs make speed-ups against one GPU optimistic; comparisons between modes are paired within a round.
  * Untested: `NCCL_P2P_LEVEL`, NCCL channel/thread counts, and why pinned Simple beats NCCL's own choice at
    128 KB–1 MB.
  * The H100 numbers are a labelled model, not a measurement.

*Reference ideas: S. Boehm's matmul walkthrough (progression of ideas), NVIDIA CUTLASS docs, FlashAttention 1/2 papers; all code here written independently.*
