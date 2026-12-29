#!/usr/bin/env python3
"""Roofline for the memory-bound inference kernels (decode attention, quantised GEMV, fused norm).
    usage: scripts/roofline_memory_bound.py   (reads profiles/ncu_memory_bound.csv, results/gemv_sweep.csv, results/peaks.json)
Measured points (ncu, locked clocks): x = algorithmic FLOP / ncu DRAM bytes (read + write), y = algorithmic FLOP / ncu time.
  decode: 4 * B * Hq * ctx * D (q.k and p.v);  gemv: 2 * M * N * K;  norm: 7 counted ops per element (add, square-accumulate
  = 2, x rstd, x gamma, |.|-max, x 1/scale) - norm sits at ~1 FLOP/B whatever the exact count.
Free-running GEMV batch sweep (results/gemv_sweep.csv): x = 2MNK / must-move bytes, y = 2MNK / median time.
MODEL (labelled on the plot): roofline-attainable TFLOPS of an N x K = 11008 x 4096 layer vs batch M for each weight format,
  I(M) = 2MNK / (b_w N K + 2 M K + 2 M N), and the batch M* at which I(M*) reaches the tensor ridge (where the layer stops being
  weight-bandwidth bound). Writes docs/img/roofline_memory_bound.png and profiles/roofline_memory_bound_points.csv."""
import json, re
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

peaks = json.load(open("results/peaks.json"))
bw, tc = peaks["dram_copy_GBps"] * 1e9, peaks["fp16_mma_f32acc_tflops"] * 1e12  # bw := DRAM B/s, tc := mma FLOP/s
ncu = pd.read_csv("profiles/ncu_memory_bound.csv")


# flops(rep) := (family, algorithmic FLOP) decoded from the report name
def flops(rep):
    m = re.match(r"mb_dec_(\w+?)_b(\d+)_g(\d+)_(d64_)?(\d+)k", rep)
    if m:
        B, G, D, ctx = int(m[2]), int(m[3]), 64 if m[4] else 128, int(m[5]) * 1024
        return "decode", 4.0 * B * 32 * ctx * D
    m = re.match(r"mb_gemv_(\w+)_m(\d+)_(\d+)x(\d+)", rep)
    if m: return "gemv", 2.0 * int(m[2]) * int(m[3]) * int(m[4])
    m = re.match(r"mb_norm_compile_(\d+)x(\d+)", rep)
    if m: return "norm", 7.0 * int(m[1]) * int(m[2])
    m = re.match(r"mb_norm_\w+_(\d+)$", rep)
    if m: return "norm", 7.0 * int(m[1]) * 4096
    return None, None


rows = []
for _, r in ncu.iterrows():
    fam, fl = flops(r.report)
    if fam is None: continue
    byt = (r.dram_read_MB + r.dram_write_MB) * 1e6  # byt := DRAM bytes (ncu)
    ai, perf = fl / byt, fl / (r.duration_us * 1e-6)  # ai := FLOP/B, perf := FLOP/s
    rows.append(dict(case=r.report[3:], family=fam, flop=fl, dram_bytes=byt, AI_flop_per_byte=ai, tflops=perf / 1e12,
                     pct_of_bw_roof=100 * perf / min(ai * bw, tc), achieved_gbps=r.achieved_gbps))
pts = pd.DataFrame(rows)
pts.round(3).to_csv("profiles/roofline_memory_bound_points.csv", index=False)
print(pts.round(2).to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 6.5))
x = np.logspace(-1, 3.5, 300)
ax.plot(x, np.minimum(x * bw, tc) / 1e12, "k-", lw=1.2,
        label=f"measured roof: {peaks['dram_copy_GBps']:.0f} GB/s copy, {peaks['fp16_mma_f32acc_tflops']:.1f} TFLOPS mma")
mk = {"decode": "o", "gemv": "s", "norm": "^"}
for fam, g in pts.groupby("family"):
    ax.scatter(g.AI_flop_per_byte, g.tflops, marker=mk[fam], s=40, label=f"{fam} (ncu, locked clocks)")
    for _, r in g.iterrows():
        ax.annotate(r.case, (r.AI_flop_per_byte, r.tflops), textcoords="offset points", xytext=(4, 2), fontsize=6)

# free-running GEMV batch sweep, 11008 x 4096
gs = pd.read_csv("results/gemv_sweep.csv")
gs = gs[(gs.N == 11008) & (gs.K == 4096)]
for impl, col in (("cublas", "C3"), ("fp8", "C4"), ("w4", "C2")):
    g = gs[gs.impl == impl].sort_values("M")
    ai = 2.0 * g.M * g.N * g.K / g.bytes
    ax.plot(ai, g.tflops, "-", marker=".", color=col, lw=0.8, label=f"{impl} M=1..16 (free-running sweep)")

# MODEL: attainable TFLOPS vs batch M, and the crossover batch M*
N, K, ridge = 11008, 4096, tc / bw  # ridge := tensor ridge point (FLOP/B)
print(f"\nMODEL (roofline): tensor ridge = {ridge:.0f} FLOP/B")
for name, bw_b, col in (("FP16", 2.0, "C3"), ("FP8 per-channel", 1.0 + 4.0 / K, "C4"), ("W4 g128", 0.5 + 2.0 / 128, "C2")):
    M = np.arange(1, 4097)
    I = 2.0 * M * N * K / (bw_b * N * K + 2.0 * M * K + 2.0 * M * N)  # I(M) := intensity of the layer at batch M
    mstar = int(M[np.argmax(I >= ridge)]) if (I >= ridge).any() else None  # mstar := first M reaching the ridge
    print(f"  {name:16s} bytes/weight {bw_b:.4f}: I(M=1) = {I[0]:.2f}, I(M=16) = {I[15]:.1f} FLOP/B, crossover M* = {mstar}")
    ax.plot(I[:512], np.minimum(I[:512] * bw, tc) / 1e12, ":", color=col, lw=1)
    if mstar: ax.annotate(f"MODEL {name}: M*={mstar}", (ridge, tc / 1e12), textcoords="offset points",
                          xytext=(-150, -14 - 11 * ["FP16", "FP8 per-channel", "W4 g128"].index(name)), fontsize=7, color=col)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("arithmetic intensity (FLOP / DRAM byte)"); ax.set_ylabel("TFLOPS")
ax.set_title("Memory-bound kernels on the measured roofline (dotted: MODEL, attainable TFLOPS of an 11008x4096 layer vs batch M)", fontsize=8)
ax.grid(True, which="both", alpha=.3); ax.legend(fontsize=7, loc="upper left"); fig.tight_layout()
fig.savefig("docs/img/roofline_memory_bound.png", dpi=140); print("wrote docs/img/roofline_memory_bound.png")
