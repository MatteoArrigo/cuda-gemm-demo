# Memory-bound inference kernels: decode attention, quantised GEMV, fused norm

At decode time an LLM moves far more bytes than it computes FLOPs on. Each new token streams the whole KV cache and
every weight matrix once. So the metric for these kernels is **the fraction of DRAM bandwidth reached**, against the
measured copy bandwidth of this GPU: `dram_copy_GBps` = **328.4 GB/s** (`results/peaks.json`, `scripts/peaks.cu`).
Ceilings are measured, not datasheet. All numbers below come from the CSVs named in each section.

**Hardware and method:**
* RTX PRO 2000 Blackwell Laptop: sm_120, 26 SMs, 32 MB L2, 8 GB, CUDA 12.8, WSL2.
* **Free-running sweeps:**
  * interleaved rounds (3, or 5 where stated), median over rounds;
  * the L2 is flushed (untimed memset of 4 × L2) before every timed launch;
  * every config passes `--check` against an FP64 CPU reference before it is timed.
* **ncu** (`scripts/profile_memory_bound.sh` → `profiles/ncu_memory_bound.csv`): locked clocks, caches flushed
  before each kernel.
* **Noise:** both the SM and the memory clock of this laptop part move between runs. Free-running numbers are
  ±10–15 %, and a few rows exceed the copy "peak" because they ran at a higher memory clock than the peak measurement.
  Conclusions therefore come from **same-round ratios** and from **ncu**, never from one absolute number.

![roofline](img/roofline_memory_bound.png)

*Memory-bound roofline (`scripts/roofline_memory_bound.py`): ncu points for decode / GEMV / norm, the free-running
GEMV batch sweep, and (labelled MODEL) the batch at which an 11008 × 4096 layer stops being weight-bound for each
weight format.*

---

## 1. Paged-KV decode attention with GQA

Code: [`src/3_decode/paged_decode.cuh`](../src/3_decode/paged_decode.cuh), [`src/3_decode/decode_main.cu`](../src/3_decode/decode_main.cu).
Baselines: [`bench/torch_decode.py`](../bench/torch_decode.py). Sweep: [`bench/run_decode.py`](../bench/run_decode.py)
→ `results/decode_sweep.csv`.

One query token per sequence attends to its whole history. Arithmetic intensity is about G FLOP/byte (G = query heads
per KV head), so the KV stream is everything.

* **Cache layout:** paged like vLLM: `[pages][Hkv][page][D]` pools, a block table, shuffled page allocation.
* **Implementations:**

| impl | idea |
|---|---|
| **v1** | one CTA per (sequence, KV head) serves all G query heads (each K/V byte read once); 4-stage `cp.async` ring of 4 KB K/V tiles; per-lane-group online softmax in the log2 domain; merge by shuffles + shared memory |
| **v2** | v1 + **split-K over the sequence** (flash-decoding): each split writes unnormalised (acc, m, l); a combine kernel merges with log-sum-exp. Split count from a **wave-efficiency** rule |
| **v3** | v2 on **Tensor Cores**: the G query heads are the M rows of `mma.m16n8k16`; S = Q Kᵀ and O += P V with P repacked from the accumulators; swizzled 64-token tiles |
| PyTorch | `pool[block_table]` gather to a contiguous cache (timed separately), then `scaled_dot_product_attention(enable_gqa=True)` with the **flash** and the **cuDNN** backends forced in turn |

### 1.1 What limits v1, and the split heuristic

v1's grid is (Hkv, B). At B = 1, Hkv = 8 that is 8 CTAs on 26 SMs. Under ncu (B = 1, G = 4, ctx 32k), **v1 keeps
DRAM 16.6 % busy and reaches 62.5 GB/s**: there is simply not enough parallelism. v2 splits the sequence.

`results/decode_splits.csv` (`bench/run_decode_splits.py`, v2, B = 1, Hkv = 8, ctx 32768, 5 rounds) sweeps the split
count. The occupancy API gives 3 CTAs per SM, so a wave is 78 CTAs:

| CTAs | 8 | 16 | 24 | 32 | 40–72 | **80** | 88 | 96 | 104 | 112–128 |
|---|---|---|---|---|---|---|---|---|---|---|
| GB/s (median) | 88 | 151 | 242 | 256 | 261–263 | **215** | 229 | 239 | 285* | 259–262 |

*The 104-CTA median (285) has a wide spread across rounds (253–292).

* **Bandwidth saturates** at about 32–40 CTAs (1.2–1.5 per SM).
* **Wave quantisation:** going just past one full wave costs 18 %. 80 CTAs are 78 + a 2-CTA tail, so the machine runs
  two waves for 1.03 waves of work.
* **The rule:** `decode_auto_splits` picks the smallest split count whose wave efficiency
  `n / (ceil(n/wave)·wave)` is ≥ 0.85 × the best, with ≥ 256 tokens per split. Here that is **9 splits = 72 CTAs →
  263 GB/s, the best measured point**.

### 1.2 Results vs PyTorch (free-running)

D = 128, page 16, B ∈ {1, 8, 32} × G ∈ {1, 4, 8} × ctx 512–32768, plus a D = 64 and a page 32/64 slice. All 210
timed rows of v1/v2/v3 passed the ragged-length check (`cpu_rel_err` ≤ 1e-3).

| comparison (median over ctx of the per-config ratio) | B = 1 | B = 8 | B = 32 |
|---|---|---|---|
| best of ours / **cuDNN** SDPA, G = 1 | 0.83 | 1.03 | 0.92 |
| best of ours / **cuDNN** SDPA, G = 4 | 1.03 | 1.00 | 0.99 |
| best of ours / **cuDNN** SDPA, G = 8 | 0.99 | 0.96 | 0.96 |
| best of ours / **flash** SDPA (all G) | 1.04–1.08 | 1.02–1.46 | 1.11–1.46 |

(Ratios > 1 mean ours is faster.)

* **Same data volume, different layout.** Our kernels read the **paged** cache directly. PyTorch's SDPA reads a
  **contiguous** cache, which a paged server would first have to build. That gather alone runs at 55–60 GB/s
  decode-equivalent, so **gather + cuDNN SDPA takes 1.9–10.6× (median 5.4×) the time of our best kernel** for the
  same output.
* **Against SDPA alone** (no gather), the paged kernels are within ±5 % of cuDNN in most groups. The exception is
  **B = 1, G = 1, where cuDNN is ahead by about 17 %**. At B = 1, ctx 8192: v2 0.509 ms vs cuDNN 0.422 ms, with
  Hkv = 32 → 7 splits = 224 CTAs, about 2.9 waves. This gap is open.
* **Best-of-ours fraction of the copy bandwidth, ctx ≥ 8192:** median 81 %, 65–93 % over the 30 configurations
  (one row reads 102 %, the memory-clock noise described above). The lowest are B = 1 with G = 4 or 8 and B = 32 with
  G = 4.
* **v2 / v1:** 2.4× at B = 1, G = 4 and 5–7× at B = 1, G = 8. About 1.0 at B ≥ 8, where (B·Hkv) already fills the GPU
  and the heuristic picks few splits.
* **v3 / v2:** about 1.0 at G ≤ 4. **1.14–1.22× at B = 32, G = 8**.
* **Short contexts** (512–1024) are launch/latency-dominated for every implementation.

### 1.3 Why (ncu, locked clocks)

| case | impl | time (µs) | GB/s | DRAM busy | issue active | tensor pipe | top stall |
|---|---|---|---|---|---|---|---|
| B=1 G=4 ctx 32k | v1 | 2173 | 62.5 | 16.6 % | 28 % | — | wait |
| | v2 (+combine) | 449 | 302 | 80.1 % | 57 % | — | wait |
| | v3 (+combine) | 496 | 274 | 72.5 % | 19 % | 12 % | wait |
| | cuDNN (+reduction) | 441 | 308 | 81.7 % | 9 % | 15 % | long_scoreboard |
| | flash split-KV (+combine) | 412 | 329 | 87.3 % | 21 % | 65 % | wait |
| B=32 G=8 ctx 8k | v2 (+combine) | 2398 | 226 | 59.9 % | **54 %** | — | selected / wait |
| | **v3** | 1853 | **291** | 77.2 % | **18 %** | 11 % | wait |
| | cuDNN | 1649 | 327 | 86.6 % | 7 % | 13 % | long_scoreboard |
| | flash | 2120 | 255 | 88.5 % | 27 % | 76 % | wait |

* **v1 → v2:** DRAM busy goes 16.6 % → 80.1 %, with the same 134 MB read. The fix was parallelism, not access
  pattern.
* **v2 → v3 at G = 8:** v2's issue slots are 54 % busy. With 8 heads, each 16 bytes of K cost 64 FFMA + 32 shuffles
  per lane, so the instruction stream, not DRAM, is the limit (DRAM only 60 % busy). v3 moves the dot products to the
  tensor pipe: issue drops to 18 % and DRAM rises to 77 %.
* **What is left vs cuDNN (B = 32, G = 8):** cuDNN keeps DRAM 87 % busy with issue at 7 %, against v3's 77 %. Its
  stalls are `long_scoreboard`, i.e. it is waiting on memory, which is where a pure streaming kernel should be. v3
  stalls on `wait` (MMA/ldmatrix dependencies) with 2 pipeline stages of 32 KB. More bytes in flight per SM is the
  next lever: 3 stages at D = 128 need the 64-token tile shrunk, or BF16/FP8 K/V.
* **Flash split-KV at B = 1 G = 4** is the fastest under ncu (87 % DRAM busy, 412 vs 449 µs for v2). Free-running,
  ours was 1.06–1.08× faster than flash in that group: the two regimes rank them differently by less than the
  noise, so neither ranking is claimed.

---

## 2. Weight-only quantised GEMV: W4A16 (INT4, group 128) and W8A16 (FP8 per-channel)

Code: [`src/3_decode/wq_gemv.cuh`](../src/3_decode/wq_gemv.cuh), [`src/3_decode/gemv_main.cu`](../src/3_decode/gemv_main.cu). Sweep:
`bench/run_gemv_norm.py gemv` → `results/gemv_sweep.csv`.

* **Tensor Cores even at M = 1.** `Yᵀ = W · Xᵀ` with W as the `mma.m16n8k16` A operand and up to 8 tokens per MMA.
* **Pre-shuffled weights** (Marlin's idea): packed offline so that one 128-bit load per lane is that lane's A
  fragments for 4 k16 tiles (INT4) or 2 (FP8). Fully coalesced, with no shared memory.
* **INT4 dequant** with the FP16 magic number: `(v >> 4j) & 0x000F000F | 0x64006400`, then `− 1032`, then `× scale`.
  Exactly `fp16(q·s)`.
* **FP8 dequant:** `cvt.rn.f16x2.e4m3x2`, with the per-row scale applied in FP32 after the K sum.
* **Two separate error measures:**
  * `rel_err` checks the kernel against an FP64 GEMV on the *dequantised* weights. Max 4.1e-4, against a tolerance of
    5.5e-4 (FP16 output rounding plus √K·FP32 accumulation).
  * `quant_err` measures the format itself: **W4 g128 8.3 %, FP8 per-channel 3.0 %** of max|y| on random weights.

### 2.1 Results (free-running, 3 rounds, all 45 points PASS)

Time ratio of cuBLAS FP16 (`cublasGemmEx`) to ours (higher = ours faster):

| N × K | W4, M = 1 | W4, M = 16 | FP8, M = 1 | FP8, M = 16 |
|---|---|---|---|---|
| 11008 × 4096 (MLP up) | **2.89×** | 2.08× | 1.60× | 1.39× |
| 4096 × 11008 (MLP down) | 2.64× | 1.84× | 1.52× | 1.26× |
| 4096 × 4096 (attention proj.) | 2.27× | 1.67× | 1.48× | 1.32× |

The ideal from bytes alone is 3.9× for W4 (2 B → 0.516 B per weight) and 2.0× for FP8. cuBLAS FP16 runs at
224–256 GB/s in these shapes; W4 at 105–183 GB/s, FP8 at 157–196 GB/s, as must-move bytes over time.

### 2.2 Why (ncu, 11008 × 4096)

| impl | M | time (µs) | GB/s | DRAM busy | LDG sectors/req | top stalls |
|---|---|---|---|---|---|---|
| cuBLAS FP16 | 1 | 341 | 265 | 92.2 % | 1.5 | long_scoreboard |
| **W4** | 1 | **103** (3.33×) | 227 | 78.9 % | 2.4 | long_scoreboard |
| FP8 | 1 | 193 (1.76×) | 239 | 83.2 % | 4.0 | long_scoreboard |
| cuBLAS FP16 | 16 | 334 | 275 | 95.5 % | 16 | long_scoreboard, mio_throttle |
| **W4** | 16 | **188** (1.78×) | 125 | **43.3 %** | 7.7 | **lg_throttle**, long_scoreboard |
| FP8 | 16 | 237 (1.41×) | 196 | 68.2 % | 8.8 | long_scoreboard, **lg_throttle** |

* **At M = 1 the kernels are memory-bound, as designed:** they stall on the weight loads (`long_scoreboard`) with
  DRAM 79–83 % busy. The remaining distance to cuBLAS's 92 % is not attributed by these profiles. A candidate, not
  measured: W4 moves only 23 MB in 103 µs, so the ramp-up and tail of its 688-CTA grid are a larger fraction of the
  kernel than for cuBLAS's 341 µs.
* **At M = 16, W4 is no longer DRAM-bound (43 % busy).** The top stall becomes `lg_throttle`: the load/store queue is
  full. The cause is the **X fragments**. Each MMA needs every lane to load two 4-byte pieces of X per 8-token tile
  straight from global/L2 (`__ldg`): about 7.7 sectors per request instead of 16, and 2 MT = 4 such loads per k16 tile
  per lane. These are small L2-resident loads, but there are many of them. At M = 1 they are 4× fewer and hidden. FP8
  shows the same signature, smaller.
* **Next step:** stage the X tile once per CTA in shared memory and feed the B fragments with `ldmatrix` (one
  instruction per 4 fragments), or load 16 bytes of X per lane and shuffle. That should give W4 at M = 16 back the
  DRAM-bound regime it has at M = 1.

### 2.3 Where quantisation stops helping (roofline MODEL)

For an 11008 × 4096 layer the intensity is `I(M) = 2MNK / (b_w·N·K + 2MK + 2MN)`. It reaches the tensor ridge
(72.8 TFLOPS / 328 GB/s = 222 FLOP/B) at **M\* = 240 tokens for FP16, 120 for FP8 per-channel and 62 for W4 g128**.
This is a roofline model, not a measurement. Below M\* the layer is weight-bandwidth-bound and fewer bits per weight
are proportionally faster, *if* dequantisation stays hidden. Section 2.2 shows that on this part, the W4 kernel's own
instruction and load stream stops being hidden by M = 16, far below 62. That is why production W4 kernels (Marlin and
others) switch to shared-memory-staged GEMM tiles well before the roofline crossover.

---

## 3. Fused residual add + RMSNorm + per-token FP8 quantisation

Code: [`src/3_decode/fused_norm.cuh`](../src/3_decode/fused_norm.cuh), [`src/3_decode/norm_main.cu`](../src/3_decode/norm_main.cu). Baselines:
[`bench/torch_norm.py`](../bench/torch_norm.py). Sweep: `bench/run_gemv_norm.py norm` → `results/norm_sweep.csv`.

```
h = fp16(x + residual)   (written: next layer's residual)
y = h · rsqrt(mean(h²) + eps) · gamma
scale = max|y| / 448     y_fp8 = e4m3(y / scale)   (per token)
```

**Traffic:**
* fused: read x, residual; write h, y_fp8 = **7H bytes/token**;
* unfused (add → RMSNorm → quant, 3 kernels): **13H**;
* predicted speed-up at equal bandwidth: **1.86×**.

**The fused kernel:**
* one CTA per token; values kept in registers between the two block reductions, so each input is read once;
* h is rounded to FP16 once, and the norm uses that rounded value.

**Checks** (every token):
* h bit-exact;
* scale within 1e-5;
* every FP8 code correctly rounded (≤ 0.5 ulp measured: 0.500);
* for the unfused path, its FP16 intermediate is also verified to be correctly rounded (0.500 FP16 ulp).

### 3.1 Results (free-running, 3 rounds, all 28 of our runs PASS)

| H | T (tokens) | fused (ms) | unfused / fused | eager / fused | **compile / fused** |
|---|---|---|---|---|---|
| 4096 | 1 | 0.009 | 1.65 | 4.7 | 0.86 |
| 4096 | 256 | 0.032 | 1.34 | 3.7 | **0.68** |
| 4096 | 1024 | 0.116 | 1.19 | 3.0 | **0.81** |
| 4096 | 4096 | 0.451 | 1.70 | 6.6 | **0.78** |
| 4096 | 16384 | 1.933 | **1.93** | 6.1 | 0.99 |
| 8192 | 1024 | 0.233 | 1.28 | 4.1 | **0.73** |
| 8192 | 4096 | 1.046 | 1.72 | 6.0 | 0.89 |
| 8192 | 16384 | 3.643 | 1.62 | 5.6 | 1.01 |

(compile/fused < 1 means `torch.compile` is faster.)

* **Fusion vs the same three steps unfused:** 1.62–1.93× once the problem is larger than the L2 (T ≥ 4096), against
  a predicted 1.86×. The fused kernel runs at 224–260 GB/s (68–79 % of the copy bandwidth).
* **Smaller T: the unfused path is helped by the L2.** At T ≤ 1024 its intermediates h and y (≤ 8 MB each) stay in
  the 32 MB L2 between the three kernels: its "own-traffic" bandwidth reads 319–396 GB/s, up to 1.2× the DRAM copy peak.
  The contrast with ncu confirms it. ncu flushes the L2 before *each* kernel, and then unfused at T = 1024 reads
  36 MB from DRAM and takes **2.1×** the fused time (142 vs 67 µs), against 1.19× free-running. Fusion's byte saving is
  a DRAM saving only when the intermediates would have left the L2.
* **Against PyTorch:**
  * eager is 3–6.6× slower (several kernels, FP32 temporaries).
  * **`torch.compile` (Inductor) generates a single fused Triton kernel, which is 11–32 % faster than ours
    free-running at T = 256–4096, and level at T = 16384.**
  * Under ncu at T = 4096, H = 4096 the two are **identical**: 366.7 µs vs 368.3 µs, the same 98 MB of DRAM traffic,
    both 93 % DRAM busy. Our kernel shows more `long_scoreboard` + `barrier` stalls, but they hide behind the same
    DRAM time.
  * So the free-running gap is not explained by the kernels' memory behaviour under locked clocks. Candidates are
    clock behaviour and the two harnesses (different processes, different flush kernels). It is reported as
    measured, not explained. **The honest conclusion: a compiler fuses this pattern as well as the hand-written
    kernel.** The hand-written version earns its place only as part of a larger fusion, e.g. into the next GEMM's
    prologue.
* A **baseline bug found and fixed** along the way: one `torch.compile`d function called with 14 static shapes hits
  dynamo's recompile limit (8) and silently falls back to eager. The first sweep's "compile" numbers for H = 8192
  were eager PyTorch, which made the fused kernel look 4–7× faster than Inductor. ncu showed Inductor's kernel was
  fine. The baseline now compiles per shape.

---

## 4. What this part shows, in one paragraph

On memory-bound kernels, the first-order levers are about the *machine*, not the arithmetic:

* enough independent CTAs to keep DRAM busy, without a wave tail: v1 → v2, 4.8× under ncu;
* not letting the instruction stream become the bottleneck: v2 → v3 at G = 8, and the W4 GEMV's X loads at M = 16;
* and not moving bytes at all: paging instead of gathering, 5.4× median; fewer bits per weight, 2.9× at M = 1; and
  fusion, 1.6–1.9×, but only when the intermediates would have left the L2.

The library and compiler baselines are strong. cuDNN SDPA is the reference for decode, and Inductor matches a
hand-fused norm. The measurements say where hand-written kernels win (paged access, quantised formats, GQA-specific
mapping) and where they don't.

## References (ideas, not code)

* W. Kwon et al., *Efficient Memory Management for LLM Serving with PagedAttention* (vLLM), SOSP 2023. Paged KV cache.
* T. Dao, D. Haziza, F. Massa, G. Sizov, *Flash-Decoding for long-context inference*, 2023; FlashAttention-2's
  `num_splits` heuristic. Split-K decode with an LSE combine; wave-efficiency splitting.
* J. Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models*, 2023.
* E. Frantar, R. Castro, J. Chen, T. Hoefler, D. Alistarh, *MARLIN: Mixed-Precision Auto-Regressive Parallel
  Inference*, 2024. Pre-shuffled INT4 weights for Tensor Core fragments, and the FP16 magic-number dequant.
* B. Zhang, R. Sennrich, *Root Mean Square Layer Normalization*, 2019; NVIDIA FP8 formats paper (Micikevicius et
  al., 2022). E4M3 range and per-tensor/per-token scaling.
