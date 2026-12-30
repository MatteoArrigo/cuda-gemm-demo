# Fused attention (FlashAttention-style) — design, correctness, evidence

Source: [`src/2_layer/flash_attn.cuh`](../src/2_layer/flash_attn.cuh) (kernel + launcher),
[`attn_baseline.cuh`](../src/2_layer/attn_baseline.cuh) (unfused cuBLAS pipeline = baseline and reference),
[`src/2_layer/attn_main.cu`](../src/2_layer/attn_main.cu) (check + benchmark), [`bench/run_attn.py`](../bench/run_attn.py) (sweep).
FP16 in / FP16 out, FP32 softmax statistics and accumulation, head dim 64 or 128, causal or full, any sequence length, strided Q/K/V/O.

## Dataflow (one thread block = 64–128 query rows; one warp = 16 rows)

```mermaid
flowchart LR
  subgraph HBM
    Q[(Q)]; K[(K)]; V[(V)]; O[(O)]
  end
  Q -- "cp.async, once" --> QS[Q tile smem] -- "ldmatrix.x4, once" --> QR[Q frags in registers]
  K -- "cp.async, 2-stage ring" --> KS[K tile smem, XOR-swizzled]
  V -- "cp.async, 2-stage ring" --> VS[V tile smem, XOR-swizzled]
  KS -- "ldmatrix.x4" --> S1["mma.m16n8k16: S = Q·Kᵀ<br/>(fp32 accumulators)"]
  QR --> S1
  S1 --> SM["online softmax in registers<br/>row max: 2 shuffles · p = 2^(x−m) · rescale O, l"]
  SM -- "pack to half2: accumulator layout == A-fragment layout" --> S2
  VS -- "ldmatrix.x4.trans" --> S2["mma.m16n8k16: O += P·V"]
  S2 --> EPI["O / l → fp16"] --> O
```

The S×S score matrix never exists in memory: each warp holds a 16×BN slab in registers, and **P goes from the S
accumulators straight into the A operand of the second MMA** (the m16n8 accumulator layout of two adjacent n8 tiles is
exactly the m16k16 A-fragment layout), so there is no shared-memory round trip between the two GEMMs.

## What is implemented
| Feature | How |
|---|---|
| Online softmax | log2 domain (`ex2.approx`), running max/sum per row, `O` and `l` rescaled when the max grows, quad-reduce of the row max (2 `shfl_xor`), row sum reduced once at the end |
| Causal masking | tiles fully above the diagonal are **skipped** (≈2× less work); only diagonal tiles evaluate the mask; blocks are launched heaviest-first (reverse block index) to shorten the tail |
| Ragged sequence length | `cp.async` zero-fill (src-size 0) for out-of-range K/V/Q rows, keys masked to −∞, out-of-range query rows not stored |
| Bank-conflict-free smem | 16-byte-chunk XOR swizzle `chunk ^ (row & 7)` on the destination of every `cp.async` (same derivation as kernel 10) |
| Strided layouts | Q/K/V/O addressed by (batch, head, seq) strides: attention reads Q/K/V directly out of a packed QKV buffer `[B,S,3,H,D]` and writes `[B,S,H*D]`, with no split/transpose copies (used by the end-to-end layer) |
| Optional logsumexp output | per-row natural-log LSE (what a backward pass would need) |
| Tile autotune | 4 variants (BM 64/128 × BN 32/64) per head dim and causal/non-causal, winners in [`results/attn_tuning.csv`](../results/attn_tuning.csv) |

Not implemented (honest scope): backward pass, GQA/MQA head sharing, dropout, ALiBi/sliding-window masks, FP8/BF16 variants, D other than 64/128.

## Correctness
* Gate: independent **double-precision CPU** recomputation of 48 sampled output rows (always including the first and last
  row) from the FP16-rounded inputs. Inputs are scaled so the softmax is *peaked* (logit std ≈ 3): with uniform attention a wrong
  mask or a wrong rescale would average out and go unnoticed.
* Result: fused kernel **2.5–3.6 × 10⁻⁴** max-norm relative error (FP16 output rounding is 4.9 × 10⁻⁴), for all of:
  D ∈ {64,128} × causal/non-causal × 4 tile variants × S ∈ {8, 100, 777, 1000, 1024, 2048, 4096} (32 combinations run in CI-style loop, all pass).
* The unfused cuBLAS pipeline is **~5× less accurate** (1.5 × 10⁻³): it rounds raw scores and probabilities to FP16 in HBM, while the fused
  kernel keeps scores and statistics in FP32 registers. Whole-tensor cross-check between the two implementations ≤ 4.2 × 10⁻³ (dominated by the baseline's error).
* A bug found by this process: the first version of the *baseline's* softmax broadcast the block max from the wrong warp and produced NaNs for S ≥ 1024; the
  CPU-reference gate is what showed the fused kernel was right and the baseline wrong.

## Results (RTX PRO 2000 Blackwell Laptop, FP16, 16 heads, 16 k tokens per run, median of 3 interleaved rounds)
Plot: [`docs/img/attn_tflops.png`](img/attn_tflops.png); data: [`results/attn_sweep.csv`](../results/attn_sweep.csv).

| head dim | mask | fused TFLOPS | unfused TFLOPS | speed-up |
|---|---|---|---|---|
| 64 | full | 26–30 | 4–6 | 4.8–6.2× |
| 64 | causal | 27–29 | 2–3 | 8.9–12.1× |
| 128 | full | 30–34 | 6–9 | 3.7–5.3× |
| 128 | causal | 24–29 | 3–4 | 5.6–9.0× |

* TFLOPS use the FlashAttention convention (4·B·H·S²·D, halved when causal). **Causal speed-ups are inflated by design**: the
  unfused pipeline (like PyTorch's math path) computes the full S×S product and masks it; the fused kernel skips the masked half. The full-mask rows are the like-for-like numbers.
* 24–34 TFLOPS is **~40–47 % of the measured 72.8 TFLOPS `mma.sync` ceiling and on par with this repo's best GEMM (30.7)**: attention, which has an extra softmax and two dependent GEMMs, runs at the same efficiency as a pure GEMM.
* Same-GPU caveat as everywhere in this repo: a power-capped laptop part swings ±10–30 %; only same-round comparisons are meaningful.

## Nsight Compute (S = 4096, 32 heads·batch, locked ncu clocks ≈ 1.6 GHz)
Raw: [`profiles/ncu_attention.csv`](../profiles/ncu_attention.csv).

| | D=64 full (BM128) | D=64 causal (BM64) | D=128 causal (BM64) |
|---|---|---|---|
| tensor pipe active | **65 %** | **69 %** | **66 %** |
| DRAM throughput | 4 % (60 MB moved) | 6 % | 5.5 % |
| local loads / stores (spills) | **0 / 0** | 0 / 0 | 0 / 0 |
| smem store bank conflicts | **0** | 0 | 0 |
| smem load conflicts / wavefronts | 0 / 71 M | 74 k / 38 M (0.2 %) | 70 k / 72 M (0.1 %) |
| registers / thread, achieved occupancy | 135, 16.6 % | 122, 32.9 % | 167, 16.6 % |
| top stalls (cycles / issue) | `wait` 1.8, `math_pipe_throttle` 1.3 | `math_pipe_throttle` 2.1, `wait` 1.5 | `wait` 2.0, `math_pipe_throttle` 0.8 |

Reading: the kernel is **compute-bound, not memory-bound** — DRAM is 4–6 % utilised and the traffic is exactly Q+K+V read once and O written once (60 MB at
D=64, 4096×32 heads). Arithmetic intensity ≈ 2,300 FLOP/B against a ridge point of ≈ 220 FLOP/B (72.8 TFLOPS / 328 GB/s). The unfused pipeline must at minimum write S (1.07 GB),
read+write it in softmax, and read it again: **≥ 4.3 GB of HBM traffic for the same problem, ~70× more** (analytic minimum; the fused number is ncu-measured). The remaining headroom is in the tensor pipe
(65–69 % vs 74 % for this repo's GEMM and 87–95 % for cuBLAS/CUTLASS): stalls are `wait` (fixed-latency dependencies between mma/ldmatrix) and `math_pipe_throttle`, i.e. the MMA issue slot itself, with occupancy capped at one 8-warp block per SM by registers (135) and shared memory.
Obvious next steps (not done): software-pipeline the `ldmatrix` for the next k-step under the current `mma`s; split the two GEMMs between warp groups (FlashAttention-3 style, needs wgmma on Hopper — see [`hopper_blackwell_port.md`](hopper_blackwell_port.md)).
