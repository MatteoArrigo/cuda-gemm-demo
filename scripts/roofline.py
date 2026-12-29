#!/usr/bin/env python3
"""Roofline from ncu-measured DRAM traffic.  usage: scripts/roofline.py profiles/ncu_summary.csv results/peaks.json
x = arithmetic intensity = (2*M*N*K algorithmic FLOP) / (DRAM bytes read+written measured by ncu); y = achieved FLOP/s
(2*M*N*K / ncu kernel duration). Ceilings = *measured* sustained FFMA / mma / DRAM peaks (scripts/peaks.cu)."""
import json, sys, pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ncu = pd.read_csv(sys.argv[1]); peaks = json.load(open(sys.argv[2]))
size = {1: 2048, 2: 2048}; names = {}  # size[id] := GEMM size profiled (default 4096)
ncu["id"] = ncu.report.str.extract(r"k(\d+)\.ncu-rep")[0].astype(int)
# bw := DRAM B/s, f32 / tc := FP32 / Tensor Core FLOP/s ceilings
bw = peaks["dram_copy_GBps"] * 1e9; f32 = peaks["fp32_ffma_tflops"] * 1e12; tc = peaks["fp16_mma_f32acc_tflops"] * 1e12
fig, ax = plt.subplots(figsize=(9, 6)); x = np.logspace(-1, 4, 200)
ax.plot(x, np.minimum(x * bw, f32), "k-", label=f"FP32 roof: {peaks['fp32_ffma_tflops']:.1f} TFLOPS, {peaks['dram_copy_GBps']:.0f} GB/s")
ax.plot(x, np.minimum(x * bw, tc), "k--", label=f"Tensor roof (FP16/FP32acc): {peaks['fp16_mma_f32acc_tflops']:.1f} TFLOPS")
# TC_IDS := kernel ids that run on Tensor Cores
TC_IDS = {9, 10, 11, 14, 15, 100, 101, 1031, 1032, 1101, 1104, 1105, 1401, 1404, 1405}
rows = []
for _, r in ncu.iterrows():
    # n := size, flop := algorithmic FLOP, byt := DRAM bytes (ncu)
    n = size.get(r.id, 4096); flop = 2.0 * n ** 3; byt = r.dram_read_bytes + r.dram_write_bytes
    ai = flop / byt; perf = flop / (r.duration_us * 1e-6)  # ai := arithmetic intensity, perf := FLOP/s
    peak = tc if r.id in TC_IDS else f32; ridge = peak / bw  # ridge := AI where the roof turns flat
    roof = min(ai * bw, peak)
    side = "left of ridge (DRAM could limit)" if ai < ridge else "right of ridge (DRAM not the limit)"
    ax.scatter(ai, perf, s=45, marker="s" if r.id in TC_IDS else "o"); ax.annotate(str(r.id), (ai, perf), textcoords="offset points", xytext=(4, 4), fontsize=8)
    rows.append(dict(kernel=r.id, size=n, AI_flop_per_byte=round(ai, 1), tflops_ncu=round(perf / 1e12, 2), ridge=round(ridge, 1),
                     pct_of_roof=round(100 * perf / roof, 1), position=side))
pd.DataFrame(rows).to_csv("profiles/roofline_points.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))
ax.set_title("Roofline (ncu DRAM bytes; ncu runs at locked ~1.6 GHz; circles FP32 kernels, squares Tensor Core kernels; 1,2 at 2048^3 are L2-resident)", fontsize=8)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Arithmetic intensity (FLOP / DRAM byte, ncu-measured)"); ax.set_ylabel("FLOP/s")
ax.grid(True, which="both", alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig("docs/img/roofline.png", dpi=140)
