# Multi-GPU: NCCL all-reduce and a tensor-parallel MLP

The development machine has one GPU, so this part is measured on a Kaggle notebook with **2× Tesla T4**
(sm_75, 16 GB, 70 W, PCIe). How to run it and bring the results back is in [kaggle/README.md](../kaggle/README.md).
Every program also runs with a single rank. That is how the code paths and checks were exercised locally, and the
1-rank run is the baseline in every comparison.

> **Status:** code, Kaggle package and analysis scripts are in the repo. The 2-GPU **results section below is
> filled only from a Kaggle run** (`results/kaggle_*.csv`). Until that run is ingested, it has no numbers on purpose.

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
| `tp` (C = 1) | breakdown GEMM1+GELU, GEMM2, all-reduce, one stream: the serial TP cost |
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

1. **Fit (from measured data):** `t(bytes) = α + 2(n−1)/n · bytes / B_bus`, by least squares on the relative error,
   so small and large messages weigh equally. It reports α, B_bus, the worst residual, and n½: the message size at
   which the latency and bandwidth terms are equal.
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

*No Kaggle run has been ingested yet.* After `scripts/ingest_kaggle.py`, this section is written from:

* `results/kaggle_env.txt`: GPUs, topology, NCCL version, transport.
* `results/kaggle_allreduce.csv` and `docs/img/allreduce_busbw.png`: ours vs nccl-tests.
* `results/kaggle_tp_mlp.csv` and `docs/img/tp_mlp.png`: breakdown, chunking, overlap.
* `docs/img/tp_timeline.png`.
* `results/alpha_beta_model.csv`: the fit, the check, and the MODEL rows.

## References (ideas, not code)

* M. Shoeybi et al., *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism*, 2019.
  The column/row split of the MLP with one all-reduce.
* NVIDIA nccl-tests, `doc/PERFORMANCE.md`: algbw/busbw definitions and the 2(n−1)/n factor for all-reduce.
* P. Patarasuk, X. Yuan, *Bandwidth optimal all-reduce algorithms for clusters of workstations*, 2009. Ring
  all-reduce.
* R. Hockney, *The communication challenge for MPP: Intel Paragon and Meiko CS-2*, 1994. The α-β (latency-bandwidth)
  model.
* NVIDIA Tesla T4 and H100 datasheets: peak figures used only in the labelled MODEL part.
