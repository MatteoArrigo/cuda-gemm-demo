# Multi-GPU: NCCL all-reduce and a tensor-parallel MLP

The development machine has one GPU, so this part is measured on a Kaggle notebook with **2× Tesla T4**
(sm_75, 16 GB, 70 W, PCIe). How to run it and bring the results back is in [kaggle/README.md](../kaggle/README.md).
Every program also runs with a single rank. That is how the code paths and checks were exercised locally, and the
1-rank run is the baseline in every comparison.

> **Status:** final. Two Kaggle runs on 2026-12-03 passed every step and every check.
> * **Run 2** (repo commit 7962c47) is the reference for section 5. Modes are interleaved, the protocol is pinned,
>   there is a high-priority stream experiment, and a clock log. Raw data: `results/kaggle/results_kaggle_20261203_150553/`.
> * **Run 1** (commit 7f43eed): `results/kaggle_run1/` and `results/kaggle/results_kaggle_20261203_104141/`. Section
>   5.7 says what it found and what changed.

## 1. All-reduce bandwidth: what is measured

`src/4_multigpu/allreduce_bench.cu` (`nccl_allreduce`): one process, one communicator per GPU (`ncclCommInitAll`),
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

`src/4_multigpu/tp_mlp.cu` (`tp_mlp`): `Y = GELU(X W1) W2`, X [M][H], W1 [H][F], W2 [F][H], FP16 with FP32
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

`tp_mlp` times five modes so that each cost is visible separately. They are **interleaved**: every round runs each
mode once, so a change in GPU clocks during the run affects them alike. Every result line also carries the median of
same-round ratios (`vs_single_paired`, `vs_serial_paired`).

| mode | what it isolates |
|---|---|
| `single` | the whole MLP on GPU 0: the 1-GPU baseline |
| `tp` (C = 1) | GEMM1+GELU, GEMM2, all-reduce on one stream: the serial TP cost |
| `serial_C` | C chunks on **one** stream: the cost of chunking alone (smaller GEMMs, C all-reduce launches) |
| `overlap_C` | C chunks, compute and comm streams: chunking plus overlap |
| `overlap_hp_C` | as `overlap_C`, with the comm stream at the device's highest priority (`cudaStreamCreateWithPriority`) |

`overlap_C − serial_C` is the gain from overlap. `serial_C − tp` is the price of chunking. In the best case the overlap
hides all but the last chunk's all-reduce. Two things eat into that:

* NCCL's all-reduce runs as **kernels on the SMs**, so it competes with the GEMM for SMs and memory bandwidth.
* Each chunk pays the per-call latency α.

So the best C is a trade-off, and it is measured, not assumed.

**Timeline.** `--timeline` writes the start and end (cudaEvent timestamps, per rank and stream) of every GEMM and
all-reduce of the best overlap run. `scripts/plot_multigpu.py` draws it (`docs/img/tp_timeline.png`). This works even
without Nsight Systems. The Kaggle image has `nsys`, and the run script traces one interleaved run
(M = 2048, C = 4), analysed per iteration by `scripts/nsys_tp_trace.py` (section 5.5).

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

## 5. Results (2× T4, Kaggle, run 2)

### 5.1 The machine (`results/kaggle_env.txt`)

* **GPUs:** 2× Tesla T4, sm_75, **70 W power limit**, max SM clock 1590 MHz. Driver 580.178, CUDA 13.0. NCCL 2.32.3
  (pip wheel), used by our programs and by nccl-tests 2.22.0.
* **Interconnect:**
  * PCIe Gen3 x16 per GPU; topology `PHB`, i.e. through the CPU's host bridge.
  * `cudaDeviceCanAccessPeer` = 1 both ways on this machine (run 1's had 0).
  * NCCL nevertheless chose `via SHM/direct`, through host memory, on both channels.
  * `NCCL_P2P_LEVEL` was not changed, so whether P2P would be faster here is untested.
* **Host:** 4 vCPUs (Xeon @ 2.00 GHz), 31 GB RAM.

### 5.2 All-reduce (`results/kaggle_allreduce.csv`, `docs/img/allreduce_busbw.png`)

![all-reduce bandwidth](img/allreduce_busbw.png)

All 144 of our measurements passed the exact-sum check, as did nccl-tests' own validation (`#wrong` = 0).

* **Ours vs nccl-tests** (time ratio):
  * ≥ 16 MB: 1.00–1.03;
  * ≥ 1 MB: 0.96–1.03;
  * below 1 MB: 0.95–1.15, where both take tens of microseconds.

  The curves overlay: the harness adds no visible cost.
* **Plateau: 4.03 GB/s busbw** (FP16) and 4.01 GB/s (FP32); nccl-tests 3.93 / 3.99.
  * That is 26 % of PCIe Gen3 x16's 15.75 GB/s per-direction signalling rate (a spec figure).
  * **Run 1, on another Kaggle machine with the same GPU, CPU model and PCIe report, measured 7.50 GB/s.** The
    interconnect a Kaggle session gets varies between allocations by 1.9×. Nothing recorded on either machine
    explains why.
* **Small messages:** 21–27 µs per call (FP16) and 17–19 µs (FP32) at 4–16 KB.
* **NCCL's protocol, verified this time.** The `NCCL_DEBUG_SUBSYS=TUNING` run logs NCCL's choice per call:
  * Ring algorithm with **LL up to 64 KB** and **Simple from 128 KB**;
  * 1 channel up to 8 KB, 2 channels from 16 KB.

  The same FP16 sweep with each protocol pinned (`NCCL_PROTO`), as time relative to NCCL's own choice:

  | size | LL | LL128 | Simple |
  |---|---|---|---|
  | 4–64 KB (NCCL picks LL) | **0.92–0.95** | 1.06–1.37 | 1.01–1.57 |
  | 128 KB–1 MB (NCCL picks Simple) | 0.83–1.72 | 0.85–1.49 | **0.70–0.92** |
  | ≥ 2 MB (NCCL picks Simple) | 1.83–2.00 | 1.66–1.69 | **0.98–1.00** |

  * **The step in the curve between 64 and 128 KB is NCCL switching from LL to Simple.** That was run 1's untested
    explanation of its two regimes, and it is now verified.
  * LL moves 8-byte units, each carrying a 4-byte flag with its data. It has the lowest latency and about half
    Simple's bandwidth: the measured 1.83–2.00× at large sizes.
  * One thing is not explained. From 128 KB to 1 MB, a run with Simple *pinned* was 8–30 % faster than NCCL's own
    choice, which the tuning log says is also Simple, ring, 2 channels. nccl-tests' default is just as slow there
    (97.7 vs our 97.6 µs at 128 KB). Reported as measured.
* **α-β:**

  | fit | α | B_bus | worst residual |
  |---|---|---|---|
  | all 18 sizes (one line) | 23.6 µs | 3.80 GB/s | **40.5 %** |
  | sizes ≥ 1 MiB (used below) | **51.2 µs** | **4.05 GB/s** | 3.9 % (−6 % to −15 % at 128–512 KB) |

  n½ = 203 KiB. Below 128 KB the measured calls are up to 2.4× cheaper than the line: that is the LL regime.

### 5.3 Why the GPUs' speed varies: the 70 W power cap (`results/kaggle_gpu_clocks_by_step.csv`)

`scripts/gpu_clocks_report.py` matches the 500 ms `nvidia-smi` samples (SM clock, power, NVML throttle reasons) to
the steps. "Busy" means samples at ≥ 40 W.

* **During the TP MLP steps, the `SwPowerCap` reason is set in 192 of 197 busy samples (97 %).** In those samples the SM
  clock is 375–1365 MHz, against the 1590 MHz maximum. No thermal-slowdown bit was set in any sample.
* **During the all-reduce steps, both GPUs run at 1590 MHz** (median of every step). NCCL's kernels draw 42–49 W,
  and `SwPowerCap` appears in only 3 of about 300 busy samples, all in the nccl-tests steps.
* **The more continuous GEMM work a GPU does, the lower its clock.**
  * H = 8192: GPU 0 alone (1-GPU run, `single` and `tp` with p = 1) has a busy median of **480 MHz**.
  * In the 2-GPU run of the same shape, GPU 0 runs at **540 MHz** and GPU 1 at **615 MHz**.
  * GPU 0 also runs every `single` iteration of the 2-GPU runs and reached 76 °C (GPU 1: 66 °C).
* At 500 ms sampling, most of a step's samples fall in host phases (data generation, the FP64 check). The log
  resolves the clock per step, not per mode.

This is what run 1 saw as "drift": GPU 1 running the same GEMM 1.5× slower than GPU 0, and the same kernel at 21 or
33 TFLOPS seconds apart. It is the power cap, now recorded. It also changes how the TP speed-up must be read (5.4).

### 5.4 Tensor-parallel MLP (`results/kaggle_tp_mlp.csv`, `docs/img/tp_mlp.png`)

**Correctness:** every shape passes. The TP result vs the single-GPU result has a relative error of 8.1e-4 to 9.1e-4;
vs FP64 on the CPU, 6.0e-4 to 7.7e-4.

Speed-up over one GPU, as the **median of same-round ratios** (10 timed rounds, after 3 warm-up rounds):

| shape | 1 GPU (ms) | TP, 1 all-reduce | best chunked serial | best overlap | best overlap, high-priority stream |
|---|---|---|---|---|---|
| M=512, H=4096, F=16384 | 4.73 | 1.38× | 1.28× (C=2) | **1.47× (C=2)** | 1.44× (C=2) |
| M=2048, H=4096, F=16384 | 20.21 | 1.37× | 1.52× (C=4) | 1.75× (C=8) | **1.83× (C=4)** |
| M=8192, H=4096, F=16384 | 113.29 | 1.60× | 1.93× (C=2) | **2.19× (C=4)** | 2.17× (C=4) |
| M=4096, H=8192, F=28672 | 214.70 | 1.72× | 2.20× (C=2) | **2.31× (C=4)** | 2.28× (C=2) |

![TP MLP speed-up](img/tp_mlp.png)

* **Overlap pays at every shape.** Taking the best mode against TP with one all-reduce: 1.07× at M = 512, 1.34× at
  2048, 1.37× at 8192, 1.34× at the 70B-class shape.
* **Speed-ups above 2× (2.17–2.31×) are not super-linear parallelism; they come from the power cap (5.3).**
  * Two T4s have a 140 W budget, against 70 W for one.
  * The 1-GPU baseline keeps one GPU continuously busy, at the lowest clocks in the log (480 MHz busy median at
    H = 8192).
  * In TP each GPU does half the GEMM work and spends part of each iteration in low-power communication, and its
    clock during the GEMMs is higher (540–615 MHz in the same shape).
  * On a part that is not power-capped under GEMM load, the ceiling would be 2×. These numbers are a property of
    T4s, not of the TP scheme.
* **Overlap vs chunked serial, same round, same C** (`vs_serial_paired`; > 1 means overlap faster):

  | shape | overlap C=2 / 4 / 8 | high-priority overlap C=2 / 4 / 8 |
  |---|---|---|
  | M=512 | 1.14 / 1.23 / 1.31 | 1.13 / 1.24 / 1.31 |
  | M=2048 | 1.07 / 1.13 / 1.27 | **1.24** / **1.21** / 1.27 |
  | M=8192 | 1.00 / 1.23 / 1.22 | 1.07 / 1.23 / 1.09 |
  | M=4096, H=8192 | 1.01 / 1.10 / 1.03 | 1.04 / 1.09 / 0.99 |

  The high-priority stream helps most where the plain overlap was weakest: M = 2048 at C = 2 and 4, and M = 8192 at
  C = 2. Elsewhere the two are within about ±5 % of each other, except M = 8192 at C = 8, where it is worse
  (1.09 vs 1.22). Clocks under the power cap move while a configuration runs, so a single-shape difference of a few
  percent is not claimed. The mechanism is measured directly in 5.5.
* The component columns (`gemm1_gelu_ms`, …, and the new `*_min_ms`) are per-rank max/min. `allreduce_ms` includes the
  first rank's wait for the other. They do not add up to `total_ms` and are not used for conclusions.

### 5.5 What the overlap does, from the Nsight Systems trace (`results/kaggle_nsys_iterations.csv`)

The traced run is M = 2048, C = 4, interleaved: `single, tp, serial_4, overlap_4, overlap_hp_4` per round, with
1 warm-up round and 4 timed rounds. `scripts/nsys_tp_trace.py` labels each iteration from that order and measures
every kernel on each GPU.

| mode (4 timed rounds) | span / serial span, same round | NCCL kernel start after its GEMM2 chunk ends (critical GPU) | span not covered by compute |
|---|---|---|---|
| serial C=4 | 1 | 0.006–0.009 ms (same stream) | 3.71–4.34 ms |
| overlap C=4 | **0.86** (0.86–0.91) | **1.34 ms** median (0.64–1.84) | 1.79–1.82 ms |
| overlap_hp C=4 | **0.78** (0.75–0.87) | **0.17 ms** median (0.01–0.22) | 0.95–1.01 ms |

![nsys trace: serial vs overlap vs high-priority overlap](img/tp_nsys_trace.png)

* **The late start reproduces, and the priority fixes it.**
  * With a normal-priority comm stream, the NCCL kernel for chunk c starts about when GEMM2 chunk c+1 ends, as in
    run 1, although its only dependency was satisfied a chunk earlier.
  * With the comm stream at the highest priority, it starts 0.17 ms after its input is ready.
  * This is consistent with the block scheduler preferring the higher-priority stream's CTAs over the queued GEMM.
    The trace shows the start times, not the scheduler's decision.
* **What it buys:** the span not covered by compute halves (≈ 1.8 → ≈ 1.0 ms), and the iteration is 22 % shorter than
  serial instead of 14 %.
* **What it costs:** in round 1, where both GPUs ran GEMM1 at the same speed (6.55 ms), the GEMM2 chunks beside an
  NCCL kernel took 1.98–2.21 ms instead of 1.72 ms (+15–28 %).
  * With high priority this applies to chunks 1–3, because communication now starts earlier.
  * With normal priority, only chunks 2 and 3 are affected.

  The all-reduce runs as kernels on the same SMs.
* The remaining ≈ 1 ms is the last chunk's all-reduce (nothing left to hide it behind) plus the wait for the slower
  GPU.

### 5.6 α-β check and the H100 model (`results/alpha_beta_model.csv`)

* **CHECK** (measured compute terms + fitted all-reduce vs measured totals, same GPUs):
  * one-chunk serial: within 0 to +5 %;
  * overlap: −7 % to +17 %. The model is *pessimistic* by 15–17 % at the 70B-class shape with C = 2 and 4.

  The compute terms come from per-rank component columns, and the clocks move under the power cap, so this is a
  consistency check, not a validation.
* **MODEL, NOT MEASURED:** 70B-class MLP (H 8192, F 28672) on H100 SXM. Inputs are datasheet peaks × assumed
  efficiencies (GEMM 0.5–0.7 of 989 TFLOPS, HBM 0.8 of 3.35 TB/s, NVLink bus 0.70–0.85 of 450 GB/s, α 10–25 µs).
  * At p = 8 the all-reduce is 20–38 % of a serial layer at M = 16 (α-dominated) and 24–36 % at M = 8192
    (bandwidth-dominated).
  * Serial speed-up 5.0–6.35× (M = 16) and 5.15–6.06× (M = 8192), against about 8× with perfect overlap.

  These are the model's numbers under those assumptions.

### 5.7 Run 1 and what changed

Run 1 (`results/kaggle_run1/`) ran on a different machine: `cudaDeviceCanAccessPeer` = 0 and **7.50 GB/s** busbw.
It timed the modes one after another, which raised three problems:

* **Its totals could not rank the modes.** GEMM1 (identical work) varied 1.26–1.43× across the modes of one run,
  and its speed-ups above 2× looked like drift. Run 2 interleaves the modes, and its clock log shows the cause: the
  power cap.
* **Its nsys trace first showed the late NCCL start**, with overlap saving 6 % at equal clocks. Run 2 reproduced it
  and tested the fix: the high-priority stream.
* **Its α-β fit** revealed the two regimes. Run 2 pinned the protocol and confirmed the LL → Simple switch.

Run 1's α-β fit on ≥ 1 MiB: α = 72.4 µs, B = 7.49 GB/s, within 2.3 % from 128 KB up. Its correctness results are
identical to run 2's: same inputs, same checks.

### 5.8 Limits

* **Two machines, one run each.** The interconnect differed by 1.9× between them. Numbers in GB/s describe *that*
  allocation, not "Kaggle T4s".
* **PCIe through host memory** is far from NVLink. The scaling lesson carries over: communication volume M·H·2 per
  layer does not shrink with p. The numbers do not.
* **Power-capped GPUs** make speed-ups against one GPU optimistic (above 2×). The comparisons between modes are
  paired within a round.
* **Clock samples are 500 ms apart**, too coarse to give a clock per mode. Untested: `NCCL_P2P_LEVEL`, NCCL channel
  and thread counts, and why pinned Simple beats NCCL's own choice at 128 KB–1 MB.

## References (ideas, not code)

* M. Shoeybi et al., *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism*, 2019.
  The column/row split of the MLP with one all-reduce.
* NVIDIA nccl-tests, `doc/PERFORMANCE.md`: algbw/busbw definitions and the 2(n−1)/n factor for all-reduce.
* P. Patarasuk, X. Yuan, *Bandwidth optimal all-reduce algorithms for clusters of workstations*, 2009. Ring
  all-reduce.
* R. Hockney, *The communication challenge for MPP: Intel Paragon and Meiko CS-2*, 1994. The α-β (latency-bandwidth)
  model.
* NVIDIA Tesla T4 and H100 datasheets: peak figures used only in the labelled MODEL part.
