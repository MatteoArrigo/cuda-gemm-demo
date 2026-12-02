#!/usr/bin/env python3
"""TFLOPS vs problem size per kernel, from the benchmark CSV.  usage: scripts/plot_perf.py results/full_sweep.csv"""
import sys, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
csv = sys.argv[1] if len(sys.argv) > 1 else "results/full_sweep.csv"
d = pd.read_csv(csv); d = d[d.check == "PASS"]
sq = d[(d.M == d.N) & (d.N == d.K)].copy(); sq["tflops"] = sq.tflops.astype(float)
fig, ax = plt.subplots(1, 2, figsize=(13, 5), sharey=False)
for a, ids, title in ((ax[0], [0, 1, 2, 3, 4, 5, 6, 7, 8], "Part 1: FP32 SGEMM"), (ax[1], [100, 101, 9, 10], "Part 2: FP16 in / FP32 accumulate")):
    for kid in ids:
        s = sq[sq.kernel_id == kid].sort_values("M")
        if s.empty: continue
        a.plot(s.M, s.tflops, marker="o", lw=2.2 if kid in (0, 100) else 1.4, ls="--" if kid in (0, 100, 101) else "-",
               label=f"{kid}: {s.kernel.iloc[0]}")
    a.set_xscale("log", base=2); a.set_yscale("log"); a.set_xlabel("M = N = K"); a.set_ylabel("TFLOPS (median over rounds)")
    a.set_title(title); a.grid(True, which="both", alpha=.3); a.legend(fontsize=8)
fig.suptitle(f"{d.gpu.iloc[0]} — driver {d.driver.iloc[0]}, CUDA {d.cuda_toolkit.iloc[0]}", fontsize=10)
fig.tight_layout(); import os; os.makedirs("docs/img", exist_ok=True); fig.savefig("docs/img/perf_vs_size.png", dpi=140)
# bar chart at 4096^3
b = sq[sq.M == 4096].sort_values("tflops")
fig, a = plt.subplots(figsize=(8, 5)); a.barh(b.kernel_id.astype(str) + ": " + b.kernel, b.tflops)
a.set_xscale("log"); a.set_xlabel("TFLOPS at 4096^3"); a.grid(True, axis="x", alpha=.3); fig.tight_layout(); fig.savefig("docs/img/bar_4096.png", dpi=140)
print("wrote docs/img/perf_vs_size.png, docs/img/bar_4096.png")
