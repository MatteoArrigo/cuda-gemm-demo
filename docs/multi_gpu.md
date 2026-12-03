# Multi-GPU: NCCL all-reduce and a tensor-parallel MLP

The development machine has one GPU, so this part is measured on a Kaggle notebook with **2× Tesla T4**
(sm_75, 16 GB, 70 W, PCIe). How to run it and bring the results back is in [kaggle/README.md](../kaggle/README.md).
Every program also runs with a single rank. That is how the code paths and checks were exercised locally, and the
1-rank run is the baseline in every comparison.

> **Status:** measured on Kaggle, 2026-12-03 (repo commit 7f43eed). Every step passed, and every all-reduce size and
> TP shape passed its check. Results are in section 5. Raw logs and the Nsight Systems report are in
> `results/kaggle/results_kaggle_20261203_104141/`.

## 1. All-reduce bandwidth: what is measured

`src/multigpu/allreduce_bench.cu` (`nccl_allreduce`): one process, one communicator per GPU (`ncclCommInitAll`),
every collective issued for all ranks inside `ncclGroupStart/End`. For each message size from 4 KB to 512 MB:

* **check first**. Every rank fills element *i* with `(i mod 7) + rank`. After the all-reduce, every element of every
  rank must equal the exact sum. These are small integers, so the check is exact in FP16 and FP32. A size that fails
  is reported `FAIL` and not used.
* **time**: event-timed loop of `iters` back-to-back all-reduces per rank, worst rank, divided by `iters`.
* **algbw** = bytes / time: how fast the user's buffer was reduced.
* **busbw** = algbw · 2(n−1)/n. A ring all-reduce is a reduce-scatter followed by an all-gather, each of n−1 steps
  moving bytes/n per rank. So every rank sends and receives 2(n−1)/n · bytes, and busbw is directly comparable with
  the link bandwidth whatever the number of GPUs. This is the definition nccl-tests uses. With n = 1 the factor is 0
  (NCCL does a local copy), so busbw is 0 and only algbw means anything.

The same sizes are run with NVIDIA's **nccl-tests** (`all_reduce_perf -g 2`, built with `MPI=0`) in the same
single-process setup. Our curve should overlay theirs: a gap would point at our timing method, not at NCCL.

**What to expect from the hardware (reasoning, not a result).** Kaggle's T4s have no NVLink. Data moves over PCIe:
directly between the GPUs if peer-to-peer is allowed, otherwise staged through host memory. `nvidia-smi topo -m` and
NCCL's `via P2P/…` lines in `smoke_allreduce.log` say which, and the results section reports what they say. Small
messages are latency-bound (a fixed cost per call). Large ones approach the link's achievable bandwidth. The
**alpha-beta model** of section 4 puts a number on both regimes.

## 2. Tensor-parallel MLP (Megatron-style)

`src/multigpu/tp_mlp.cu` (`tp_mlp`): `Y = GELU(X W1) W2`, X [M][H], W1 [H][F], W2 [F][H], FP16 with FP32
accumulation (cuBLAS GemmEx), over p ranks:

```
W1 split by COLUMNS: rank r owns W1[:, rF/p : (r+1)F/p]  ->  Z_r = GELU(X W1_r)            [M][F/p]   no communication
W2 split by ROWS   : rank r owns W2[rF/p : (r+1)F/p, :]  ->  Y_r = Z_r W2_r (partial sum)  [M][H]
Y = Σ_r Y_r        : ONE all-reduce of M·H FP16 values
```

GELU is elementwise, so it commutes with the column split. That is why column-then-row needs one all-reduce per MLP
instead of two: the split was chosen to make the activation function local. Per rank, compute is 1/p of the
single-GPU MLP (4·M·H·F/p flops). Communication is an all-reduce of M·H·2 bytes, which does **not** shrink with p.
So the fraction of time spent communicating grows with p and shrinks with M·F/p (the work per rank).

**Correctness.** The TP result is compared with the single-GPU result over the whole tensor (tolerance 5e-3), and with
an FP64 CPU reference on 16 sampled rows (tolerance 1e-2: Z is rounded to FP16 on the GPU, as in any FP16 inference
stack). `CHECK status=…` is printed before any timing. A failing shape is reported as such.

**Shapes run on Kaggle.** H = 4096, F = 16384 (7B-class MLP with 4× expansion) at M = 512, 2048 and 8192 tokens.
H = 8192, F = 28672 (70B-class) at M = 4096. Each runs with p = 1 and p = 2.

## 3. Overlapping the all-reduce with the second GEMM

With one chunk, the all-reduce can only start after the whole of GEMM2. Splitting GEMM2 and the all-reduce into C
chunks along M (rows of Y are independent) gives a two-stage pipeline:

```
compute stream : GEMM1+GELU | GEMM2[0] | GEMM2[1] | GEMM2[2] | ...
comm stream    :                        | AR[0]   | AR[1]   | AR[2] | ...      (cudaEvent edge GEMM2[i] -> AR[i])
```

`tp_mlp` times four modes so that each cost is visible separately:

| mode | what it isolates |
|---|---|
| `single` | the whole MLP on GPU 0: the 1-GPU baseline |
| `tp` (C = 1) | GEMM1+GELU, GEMM2, all-reduce on one stream: the serial TP cost |
| `serial_C` | C chunks on **one** stream: the cost of chunking alone (smaller GEMMs, C all-reduce launches) |
| `overlap_C` | C chunks, compute and comm streams: chunking plus overlap |

`overlap_C − serial_C` is the gain from overlap. `serial_C − tp` is the price of chunking. In the best case the overlap
hides all but the last chunk's all-reduce. Two things eat into that:

* NCCL's all-reduce runs as **kernels on the SMs**, so it competes with the GEMM for SMs and memory bandwidth.
* Each chunk pays the per-call latency α.

So the best C is a trade-off, and it is measured, not assumed.

**Timeline.** `--timeline` writes the start and end (cudaEvent timestamps, per rank and stream) of every GEMM and
all-reduce of the best overlap run. `scripts/plot_multigpu.py` draws it (`docs/img/tp_timeline.png`). This works even
without Nsight Systems. The run script also tries `nsys` and, if it can be installed, keeps the `.nsys-rep` as a
cross-check.

## 4. Alpha-beta model and the 8× H100 extrapolation

`scripts/alpha_beta_model.py` does three things, each clearly separated in its output:

1. **Fit (from measured data):** `t(bytes) = α + 2(n−1)/n · bytes / B_bus`, by least squares on the relative error.
   It reports α, B_bus, the worst residual, the residual of every size, and n½: the message size at which the latency
   and bandwidth terms are equal. The measured curve has two regimes (section 5.2), so the fit used downstream covers
   messages ≥ 1 MiB (`--min-bytes`). The all-size fit is printed next to it.
2. **Check (model vs measurement on the same GPUs):** the serial and pipelined TP times predicted from the measured
   GEMM times plus the fitted all-reduce, next to the measured totals. The gap in overlap mode is the cost of NCCL and
   the GEMM sharing the SMs, which the pipeline formula ignores.
3. **Extrapolation, labelled MODEL, NOT MEASURED:** a 70B-class MLP (H = 8192, F = 28672) on p = 2, 4, 8 H100 SXM.
   * Compute: a roofline over datasheet peaks (989 TFLOPS dense FP16, 3.35 TB/s HBM3) times **assumed** efficiencies.
   * All-reduce: the alpha-beta form with the datasheet NVLink bandwidth (450 GB/s per direction), times an
     **assumed** bus efficiency, plus an **assumed** α.

   The assumptions are command-line arguments, printed on every table and swept over a range, because they are
   assumptions. What the model is good for is the shape of the answer: at small M (decode), α dominates and TP on 8
   GPUs mostly buys memory bandwidth for the weights. At large M (prefill), the bandwidth term dominates and overlap
   matters.

## 5. Results (2× T4, Kaggle)

### 5.1 The machine (`results/kaggle_env.txt`)

* **GPUs:** 2× Tesla T4, sm_75, 70 W, max SM clock 1590 MHz; driver 580.178, CUDA 13.0; NCCL 2.32.3 (pip wheel, used
  by our programs and by nccl-tests 2.22.0).
* **Interconnect:**
  * PCIe Gen3 x16 per GPU (current = max);
  * topology `PHB`: the path between the GPUs goes through the CPU's host bridge;
  * `cudaDeviceCanAccessPeer` = 0 both ways, so there is **no peer-to-peer**.
  * NCCL picked `via SHM/direct` on both channels, i.e. through host memory.
* **Host:** 4 vCPUs (Xeon @ 2.00 GHz), 31 GB RAM.

### 5.2 All-reduce (`results/kaggle_allreduce.csv`, `docs/img/allreduce_busbw.png`)

![all-reduce bandwidth](img/allreduce_busbw.png)

All 54 of our sizes passed the exact-sum check, as did nccl-tests' own validation (`#wrong` = 0).

* **Ours vs nccl-tests:**
  * ≥ 1 MB: the time ratio is within 0.94–1.05.
  * ≥ 16 MB: within 0.98–1.04.
  * Below 1 MB: 0.88–1.12, where both are tens of microseconds.

  The two curves overlay, so the measurement method adds no visible cost.
* **Plateau:** busbw is **7.50 GB/s (FP16) and 7.59 GB/s (FP32)** at 512 MB (nccl-tests: 7.42 / 7.32).
  * That is 48 % of PCIe Gen3 x16's 15.75 GB/s per-direction signalling rate (a spec figure, not measured here).
  * Without peer-to-peer, the data is staged through host memory. That is a candidate for the gap, untested, since no
    P2P-capable pair was available to compare.
* **Small messages:** the fixed cost is 22–25 µs (FP16) and 14–16 µs (FP32) per call at 4–16 KB. FP32 is faster than
  FP16 up to 2 MB in nccl-tests too, so this is NCCL's behaviour, not our harness. The FP16 time nearly doubles from
  64 KB to 128 KB (46.7 → 88.9 µs, same in nccl-tests).
* **Two regimes, so the α-β fit is done on the large one:**

  | fit | α | B_bus | worst residual |
  |---|---|---|---|
  | all 18 sizes (one line) | 25.9 µs | 6.87 GB/s | **49.5 %** (at 128 KB) |
  | sizes ≥ 1 MiB (used below) | **72.4 µs** | **7.49 GB/s** | 1.4 % (≤ 2.3 % from 128 KB up) |

  One straight line cannot describe both regimes. Below 128 KB the measured calls are 1.7–3.3× cheaper than the
  large-message line predicts. That pattern is consistent with NCCL switching protocol by message size, but
  `NCCL_PROTO` was not pinned or logged, so that cause is not verified. n½ of the large-message fit is 530 KiB. Every
  TP chunk below is ≥ 256 KB, i.e. in the regime the fit describes.

### 5.3 Tensor-parallel MLP (`results/kaggle_tp_mlp.csv`, `docs/img/tp_mlp.png`)

**Correctness:** every shape passes. The TP result vs the single-GPU result has a relative error of 8.1e-4 to 9.1e-4;
vs FP64 on the CPU, 6.0e-4 to 7.7e-4.

Totals, ms per MLP forward (median of 10 iterations). The 1-GPU baseline was run in the same process, just before.

| shape | 1 GPU | TP, 1 all-reduce | best chunked serial | best chunked overlap | speed-up (TP / best) |
|---|---|---|---|---|---|
| M=512, H=4096, F=16384 | 7.01 | 4.34 | 4.69 (C=2) | **3.84 (C=8)** | 1.61× / 1.82× |
| M=2048, H=4096, F=16384 | 27.33 | 16.03 | 13.27 (C=8) | 13.21 (C=8) | 1.70× / 2.07× |
| M=8192, H=4096, F=16384 | 135.20 | 64.38 | 66.69 (C=4) | 66.71 (C=4) | 2.10× / 2.10× |
| M=4096, H=8192, F=28672 | 255.45 | 121.38 | 119.83 (C=2) | 122.02 (C=2) | 2.10× / 2.13× |

![TP MLP speed-up](img/tp_mlp.png)

**These totals cannot rank the modes, and speed-ups above 2× are not super-linear scaling. The GPUs' speed drifted
during the run.**

* **Evidence from the sweep:** GEMM1 + GELU does identical work in every TP mode of a shape, yet its time varied
  1.26–1.43× across the modes of one 2-GPU run. In the 1-GPU runs it varied 1.07–1.92× (at H = 8192: 126.5–242.6 ms).
* **Evidence from the nsys trace** (below):
  * the same cuBLAS kernel ran GPU 0's single-GPU GEMM1 at about 21 TFLOPS (1024 CTAs in 13.1 ms);
  * seconds later, in the TP iterations, it reached about 33 TFLOPS (512 CTAs in 4.18 ms);
  * meanwhile GPU 1 ran its identical TP GEMM1 in 6.38 ms, so the two GPUs were 1.5× apart.
* **The 1-GPU baseline itself** moved ±10 % between processes (M = 8192: 121.2 vs 135.2 ms).
* **Cause:** SM clocks and throttle reasons were not recorded, so this is not attributed. T4s are 70 W, passively
  cooled cards; `run_kaggle.sh` now logs clocks, temperature, power and throttle reasons every 500 ms.

So: on these two T4s, tensor parallelism measured **1.5–2.1× faster than one GPU** across all shapes and modes
(1.8–2.1× for the best mode per shape). Differences between modes smaller than about 40 % are inside the drift and
are not claimed from the totals. That includes the low 1.5–1.7× of the small shapes, which the drift could
produce as easily as the communication. The clean comparison of
serial and overlap comes from the trace.

**The per-component columns need care.** `gemm1_gelu_ms`, `gemm2_ms` and `allreduce_ms` are each a max over ranks,
taken separately. An all-reduce span starts when *that* rank reaches the collective, so the rank that arrives first
also counts the time it waits for the other one. The event timeline of M = 8192 shows it: GPU 1's first all-reduce
span is 33.9 ms, most of it waiting for GPU 0. The components therefore do not add up to `total_ms` and are not
communication times. `tp_mlp` now also prints `*_min_ms` (the faster rank, and for the all-reduce the last rank to
arrive, which waits least). This run predates that change.

### 5.4 What the overlap does, from the Nsight Systems trace

`nsys` was available in the Kaggle image. The traced run is M = 2048, H = 4096, F = 16384 with C = 4.
`scripts/nsys_tp_trace.py` splits the GPU kernel trace into iterations and writes
`results/kaggle_nsys_iterations.csv` and `docs/img/tp_nsys_trace.png`. GPU 1 had the most compute in every TP
iteration, so it sets the pace. In the last serial and the first overlap iterations its GEMM1 ran at the same speed
(6.077–6.079 ms), which makes those four iterations a like-for-like comparison. Iteration 12 is the overlap mode's
warm-up iteration (`--warmup 1`): the same work, not counted in the event medians, and within 0.03 ms of iteration 13.

| iterations (GPU 1 GEMM1 6.077–6.079 ms) | span | GPU 1 compute kernels | span not covered by GPU 1 compute |
|---|---|---|---|
| serial C=4 (10, 11) | 15.58 ms | 13.09 ms | 2.48–2.49 ms |
| overlap C=4 (12 warm-up, 13) | **14.64 ms** | 13.56 ms | **1.08 ms** |

![nsys trace serial vs overlap](img/tp_nsys_trace.png)

* **Overlap saves 6.0 %** at equal GPU speed. It hides 1.4 of the 2.5 ms that serial leaves uncovered.
* **It costs 0.47 ms of compute.** The GEMM2 chunks that run beside an NCCL kernel take 1.81–1.86 ms instead of
  1.59–1.60 ms (+15 %). NCCL's all-reduce runs as kernels on the same SMs.
* **The all-reduce starts one chunk late.** In every overlapped chunk on GPU 1, the NCCL kernel for chunk c started
  1.59–1.74 ms after GEMM2 chunk c finished, i.e. about when GEMM2 chunk c+1 was ending, although its only dependency
  (the event after chunk c) had completed. Only the last chunk's all-reduce, with nothing queued in front of it,
  started promptly (0.35–0.38 ms). So chunk c's communication overlaps chunk c+2. That is why only chunks 2 and 3 slow
  down, and why one chunk's all-reduce stays exposed at the end. The trace shows when the kernels ran, not why the
  NCCL kernel waited.
  * **Next experiment:** create the communication stream with higher priority (`cudaStreamCreateWithPriority`), so
    its kernel is scheduled ahead of the queued GEMM.
* A chunk's all-reduce takes 0.59–0.60 ms when the kernel does not wait for the other rank (4 MB: the standalone
  benchmark measured 0.63 ms).

### 5.5 α-β check and the H100 model (`results/alpha_beta_model.csv`)

* **CHECK** (measured compute terms + fitted all-reduce vs measured totals, same GPUs):
  * one-chunk serial: within +0 to +4 %;
  * overlap: −19 % to +14 % (the model is optimistic by 6–19 % at the two large shapes with C ≥ 2).

  Contention and the late NCCL start (5.4) both make the real pipeline worse than the formula. The compute terms come
  from the drifting component columns (5.3), so this is a consistency check, not a validation.
* **MODEL, NOT MEASURED:** 70B-class MLP (H 8192, F 28672) on H100 SXM. Inputs are datasheet peaks × assumed
  efficiencies (GEMM 0.5–0.7 of 989 TFLOPS, HBM 0.8 of 3.35 TB/s, NVLink bus 0.70–0.85 of 450 GB/s, α 10–25 µs).
  * At p = 8 the all-reduce is 20–38 % of a serial layer at M = 16 (α-dominated) and 24–36 % at M = 8192
    (bandwidth-dominated).
  * Serial speed-up over one GPU: 5.0–6.35× (M = 16) and 5.15–6.06× (M = 8192), against about 8× with perfect overlap.

  These numbers are the model's, under those assumptions. The measured part of this section is the 2× T4 above.

### 5.6 Limits of this run

* One run, one 2-GPU pair; 10 timed iterations per mode, with modes run one after another, so drift is not averaged
  out. Interleaving the modes, as the single-GPU sweeps do, is the fix, along with the clock log, which is now in
  the script.
* PCIe without P2P is far from NVLink. The scaling lesson carries over: communication volume M·H·2 per layer does
  not shrink with p. The numbers do not.

## References (ideas, not code)

* M. Shoeybi et al., *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism*, 2019.
  The column/row split of the MLP with one all-reduce.
* NVIDIA nccl-tests, `doc/PERFORMANCE.md`: algbw/busbw definitions and the 2(n−1)/n factor for all-reduce.
* P. Patarasuk, X. Yuan, *Bandwidth optimal all-reduce algorithms for clusters of workstations*, 2009. Ring
  all-reduce.
* R. Hockney, *The communication challenge for MPP: Intel Paragon and Meiko CS-2*, 1994. The α-β (latency-bandwidth)
  model.
* NVIDIA Tesla T4 and H100 datasheets: peak figures used only in the labelled MODEL part.
