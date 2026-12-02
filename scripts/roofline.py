#!/usr/bin/env python3
"""Roofline from ncu-measured DRAM traffic.  usage: scripts/roofline.py profiles/ncu_summary.csv results/peaks.json
x = arithmetic intensity = (2*M*N*K algorithmic FLOP) / (DRAM bytes read+written measured by ncu); y = achieved FLOP/s
(2*M*N*K / ncu kernel duration). Ceilings = *measured* sustained FFMA / mma / DRAM peaks (scripts/peaks.cu)."""
import json, sys, pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ncu = pd.read_csv(sys.argv[1]); peaks = json.load(open(sys.argv[2]))
size = {1: 2048, 2: 2048}; names = {}
ncu["id"] = ncu.report.str.extract(r"k(\d+)\.ncu-rep")[0].astype(int)
bw = peaks["dram_copy_GBps"] * 1e9; f32 = peaks["fp32_ffma_tflops"] * 1e12; tc = peaks["fp16_mma_f32acc_tflops"] * 1e12
fig, ax = plt.subplots(figsize=(9, 6)); x = np.logspace(-1, 4, 200)
ax.plot(x, np.minimum(x * bw, f32), "k-", label=f"FP32 roof: {peaks['fp32_ffma_tflops']:.1f} TFLOPS, {peaks['dram_copy_GBps']:.0f} GB/s")
ax.plot(x, np.minimum(x * bw, tc), "k--", label=f"Tensor roof (FP16/FP32acc): {peaks['fp16_mma_f32acc_tflops']:.1f} TFLOPS")
for _, r in ncu.iterrows():
    n = size.get(r.id, 4096); flop = 2.0 * n ** 3; byt = r.dram_read_bytes + r.dram_write_bytes
    ai = flop / byt; perf = flop / (r.duration_us * 1e-6)
    ax.scatter(ai, perf, s=45); ax.annotate(str(r.id), (ai, perf), textcoords="offset points", xytext=(4, 4), fontsize=8)
    print(f"kernel {r.id}: AI={ai:.1f} FLOP/B  perf={perf/1e12:.2f} TFLOPS  ridge FP32={f32/bw:.1f} TC={tc/bw:.1f} ->",
          "memory-bound" if ai < (tc if r.id >= 9 and r.id != 0 else f32) / bw else "compute-side")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Arithmetic intensity (FLOP / DRAM byte, ncu-measured)"); ax.set_ylabel("FLOP/s")
ax.grid(True, which="both", alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig("docs/img/roofline.png", dpi=140)
