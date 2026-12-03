# Running the multi-GPU part on Kaggle (2× Tesla T4)

The development machine has a single GPU, so the NCCL all-reduce and tensor-parallel MLP numbers in
[docs/multi_gpu.md](../docs/multi_gpu.md) come from a free Kaggle notebook with two T4s (sm_75, 16 GB, PCIe).
Only the multi-GPU programs are built there (`-DMULTIGPU_ONLY=ON`). The single-GPU kernels need sm_80 or newer
(`cp.async`, `mma.m16n8k16`) and are not built for the T4.

## What runs

[`run_kaggle.sh`](run_kaggle.sh) performs these steps. Each step runs under `timeout` and logs to `<step>.log`. Its status, duration and start time (local, like the timestamps in `gpu_clocks.csv`) go to `steps.tsv`.
Times below are from the final run (2026-12-03, about 21 minutes in all):

| step | what | time (full run) |
|---|---|---|
| `env` | `nvidia-smi`, `topo -m`, PCIe link, clocks, nvcc / cmake / torch / NCCL versions, CPU, RAM. Then a background `nvidia-smi` logs SM clock, temperature, power and throttle reasons every 500 ms to `gpu_clocks.csv` for the rest of the run | 12 s |
| `prep` | cmake ≥ 3.24 (pip if older), NCCL headers + lib from the `nvidia-nccl-cu12` wheel (already installed with PyTorch) | < 1 s |
| `build` | `cmake -DMULTIGPU_ONLY=ON`, architecture read from `nvidia-smi` (sm_75 on the T4) → `nccl_allreduce`, `tp_mlp` | 12 s |
| `smoke_*` | small sizes with the checks on. `NCCL_DEBUG=INFO` records which transport NCCL picked between the GPUs | 10 s |
| `allreduce_n2`, `allreduce_n1` | our all-reduce benchmark, 4 KB → 512 MB, FP16 and FP32 (2 GPUs), FP16 on 1 GPU | 16 s |
| `allreduce_proto_{LL,LL128,Simple}_n2`, `allreduce_tuning_n2` | the FP16 sweep with `NCCL_PROTO` pinned, and a short run with `NCCL_DEBUG_SUBSYS=TUNING` that logs the protocol NCCL picks per call | 40 s |
| `nccl_tests_*` | clone + build NVIDIA's nccl-tests (`MPI=0`), `all_reduce_perf -g 2`, FP16 and FP32: the reference for our numbers | 2.5 min |
| `tp_mlp_n{1,2}_M…` | TP MLP, 4 shapes × {1, 2} GPUs, checked; modes interleaved round by round (single, tp, serial / overlap / overlap_hp for C = 2, 4, 8), with a cudaEvent timeline | 17 min |
| `nsys` | profiles one run (M = 2048, chunks 1 and 4) and exports the GPU kernel trace as CSV. `nsys` was already in the Kaggle image; if it is missing, the script tries apt, and the cudaEvent timelines are the fallback | 10 s |

All of it ends up in `/kaggle/working/results_kaggle_<UTC date>_<time>/`. A shell `trap` on EXIT packs that folder
into **`/kaggle/working/results_kaggle_<…>.tar.gz`**. The trap fires whether the run ends normally, a step fails or times
out, or you stop the session.

## Step by step

1. **Push the repo to GitHub.** The notebook clones it. If the repo is private, make it public for the run, or upload a
   zip of the repo as a Kaggle Dataset and change the clone cell to copy it from `/kaggle/input/...`.
2. **Phone-verify your Kaggle account** (Settings → Phone verification). Without it, GPUs and Internet access are
   unavailable.
3. **Create the notebook.** Kaggle → Code → New Notebook → File → Import Notebook → upload
   [`cuda_gemm_multigpu.ipynb`](cuda_gemm_multigpu.ipynb).
4. **Configure the session** in the right panel (Session options):
   * *Accelerator*: **GPU T4 x2**. Don't pick "GPU P100", which is a single GPU.
   * *Internet*: **On**.
   * *Persistence*: no need.
5. **Quick check, interactive.** In the first code cell set `QUICK = True`, then Run All (about 5 minutes).
   At the end:
   * `steps.tsv` should show `OK` for `prep`, `build`, `smoke_allreduce` and `smoke_tp_mlp`.
   * The smoke logs should contain `status=PASS`.
   * The cell output shows `2 GPU(s) visible`.

   If `build` failed, open `build.log` in the output folder.
6. **Full run, in the background.** Set `QUICK = False`, then **Save Version → Save & Run All (Commit)**. The notebook
   runs on Kaggle's side (up to 12 h; this takes ~30–45 min), and you can close the browser.
7. **Download.** Open the notebook's viewer page → the version you saved → **Output** tab. Download
   `results_kaggle_<…>.tar.gz`. If you ran interactively instead, the last cell prints a download link, or use the
   file browser on the right under `/kaggle/working`.
8. **Ingest it into the repo** (on your machine, from the repo root):

   ```bash
   python3 scripts/ingest_kaggle.py ~/Downloads/results_kaggle_<…>.tar.gz   # -> results/kaggle_*.csv, results/kaggle/
   .venv/bin/python scripts/plot_multigpu.py                                # -> docs/img/allreduce_busbw.png, tp_mlp.png, tp_timeline.png
   .venv/bin/python scripts/nsys_tp_trace.py                                # nsys kernel trace per iteration -> results/kaggle_nsys_iterations.csv, docs/img/tp_nsys_trace.png
   python3 scripts/gpu_clocks_report.py results/kaggle/results_kaggle_<stamp>  # clock / power / throttle reasons per step -> results/kaggle_gpu_clocks_by_step.csv
   python3 scripts/alpha_beta_model.py                                      # fit + check + H100 MODEL -> results/alpha_beta_model.csv
   ```

   `ingest_kaggle.py` prints `steps.tsv` and warns about any row whose check failed. Those rows are kept in the CSVs, marked
   `FAIL`, and are not to be reported.

## Notes and pitfalls

* **Kaggle's GPU quota** is about 30 h per week. A full run uses well under 1 h.
* **Two T4s on Kaggle are connected through PCIe, not NVLink.** `env.log` (`nvidia-smi topo -m`) shows the actual path.
  The `p2p=` field in each program's `INFO` line and the `NCCL INFO … via P2P/…` lines in `smoke_allreduce.log` show
  whether NCCL could use direct peer-to-peer copies or had to go through host memory. Report what the logs say; it
  differs between Kaggle machines.
* **T4 clocks vary.** The T4 is a 70 W card that drops its clocks under sustained load, so GEMM-heavy runs vary more
  than the all-reduce. `tp_mlp` reports medians over 10 iterations.
* **No MPI.** One process drives both GPUs: `ncclCommInitAll` in our programs, `-g 2` in nccl-tests. This is the same
  setup in both, so the two all-reduce curves are directly comparable.
* **Running outside Kaggle** (any Linux machine with NVIDIA GPUs): `WORK=$PWD/out bash kaggle/run_kaggle.sh`. The CUDA architecture is taken from GPU 0
  (`nvidia-smi --query-gpu=compute_cap`); set `ARCH=86` (for example) to override it.
