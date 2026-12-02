#!/usr/bin/env python3
"""Showcase figures: attention TFLOPS, end-to-end layer, and a one-page hero summary.
usage: scripts/plot_showcase.py   (reads results/{attn_sweep,layer_sweep,full_sweep,peaks}.csv|json)"""
import json, os, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd
OURS, LIB, REF, GRID = "#2563eb", "#9ca3af", "#ea580c", "#e5e7eb"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "axes.axisbelow": True})
os.makedirs("docs/img", exist_ok=True)
peak = json.load(open("results/peaks.json"))["fp16_mma_f32acc_tflops"]
at = pd.read_csv("results/attn_sweep.csv"); ly = pd.read_csv("results/layer_sweep.csv")

# ---- 1. attention TFLOPS vs sequence length ----
fig, axs = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
for ax, (D, c) in zip(axs, [(64, 0), (64, 1), (128, 0), (128, 1)]):
    for impl, col, lab in (("flash", OURS, "fused (this repo)"), ("unfused", LIB, "unfused cuBLAS + softmax")):
        s = at[(at.D == D) & (at.causal == c) & (at.impl == impl)].sort_values("S")
        ax.plot(s.S, s.tflops, "-o", color=col, lw=2.2, label=lab)
        if impl == "flash":
            u = at[(at.D == D) & (at.causal == c) & (at.impl == "unfused")].sort_values("S")
            for x, f, t in zip(s.S, s.median_ms.values, u.median_ms.values):
                ax.annotate(f"{t / f:.1f}×", (x, s.tflops[s.S == x].iloc[0]), textcoords="offset points", xytext=(0, 7),
                            ha="center", color=OURS, fontsize=8.5, fontweight="bold")
    ax.axhline(peak, color=REF, ls="--", lw=1.2); ax.set_xscale("log", base=2); ax.set_ylim(0, peak * 1.08)
    ax.set_title(f"head dim {D}, {'causal' if c else 'non-causal'}", fontsize=10); ax.set_xlabel("sequence length")
axs[0].set_ylabel("TFLOPS"); axs[0].legend(loc="center left", fontsize=8.5, frameon=False)
axs[0].text(520, peak * 1.01, f"measured mma ceiling {peak:.0f}", color=REF, fontsize=8, va="bottom")
fig.suptitle("Fused attention forward (FP16, 16 heads, 16 k tokens/run): speed-up over the unfused cuBLAS pipeline in blue", fontsize=10.5, y=1.02)
fig.tight_layout(); fig.savefig("docs/img/attn_tflops.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# ---- 2. end-to-end layer ----
models = list(dict.fromkeys(ly.model))
fig, axs = plt.subplots(1, len(models), figsize=(11.5, 3.8))
for ax, m in zip(axs, models):
    s = ly[ly.model == m]; Ss = sorted(s.S.unique()); w = 0.38
    f = [s[(s.S == S) & (s.impl == "fused")].median_ms.iloc[0] for S in Ss]
    l = [s[(s.S == S) & (s.impl == "library")].median_ms.iloc[0] for S in Ss]
    x = range(len(Ss))
    ax.bar([i - w / 2 for i in x], l, w, color=LIB, label="library composition"); ax.bar([i + w / 2 for i in x], f, w, color=OURS, label="fused (this repo)")
    for i, (a, b) in enumerate(zip(f, l)):
        ax.text(i + w / 2, a, f"{b / a:.2f}×", ha="center", va="bottom", color=OURS, fontweight="bold", fontsize=9)
    ax.set_xticks(list(x)); ax.set_xticklabels([f"S={S}\nB={s[s.S == S].B.iloc[0]}" for S in Ss]); ax.set_ylabel("ms per layer forward"); ax.set_title(m, fontsize=10)
axs[0].legend(frameon=False, fontsize=8.5)
fig.suptitle("GPT-style decoder layer, causal, FP16: fused kernels vs cuBLAS + separate epilogue/attention kernels", fontsize=10.5, y=1.02)
fig.tight_layout(); fig.savefig("docs/img/layer_e2e.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# ---- 3. hero: one-page summary ----
gm = pd.read_csv("results/full_sweep.csv"); gm = gm[(gm.M == 4096) & (gm.N == 4096) & (gm.K == 4096)]
g = gm.groupby(["kernel_id", "kernel"]).tflops.median().reset_index()
order = [(1, "naive"), (3, "smem tiling"), (5, "2D reg-block"), (6, "vectorised"), (8, "cp.async pipe"), (9, "WMMA"), (10, "mma.sync PTX\n(ours)")]
ref = [(100, "cuBLAS"), (101, "CUTLASS")]
fig = plt.figure(figsize=(15, 4.2)); gs = fig.add_gridspec(1, 3, width_ratios=[1.5, 1.1, 1.0])
ax = fig.add_subplot(gs[0]); names, vals, cols = [], [], []
for k, n in order:
    v = g[g.kernel_id == k].tflops; names.append(n); vals.append(float(v.iloc[0]) if len(v) else 0); cols.append(OURS)
for k, n in ref:
    v = g[g.kernel_id == k].tflops; names.append(n); vals.append(float(v.iloc[0])); cols.append(REF)
ax.bar(range(len(vals)), vals, color=cols); ax.set_yscale("log"); ax.set_xticks(range(len(vals))); ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
for i, v in enumerate(vals): ax.text(i, v * 1.08, f"{v:.1f}", ha="center", fontsize=8)
tf = dict(zip(g.kernel_id, g.tflops)); first, best = tf[order[0][0]], tf[10]
ax.set_ylabel("TFLOPS @ 4096³ (log)")
ax.set_title(f"1  GEMM: {first:.2f} → {best:.1f} TFLOPS ({best / first:.0f}×), {100 * best / tf[100]:.0f}% of cuBLAS", fontsize=10, loc="left")
ax = fig.add_subplot(gs[1]); s = at[(at.D == 64) & (at.causal == 1)]
sp = [(S, s[(s.S == S) & (s.impl == "unfused")].median_ms.iloc[0] / s[(s.S == S) & (s.impl == "flash")].median_ms.iloc[0]) for S in sorted(s.S.unique())]
ax.bar([str(a) for a, _ in sp], [b for _, b in sp], color=OURS)
for i, (_, b) in enumerate(sp): ax.text(i, b + .2, f"{b:.1f}×", ha="center", fontsize=9, fontweight="bold")
ax.set_xlabel("sequence length"); ax.set_ylabel("speed-up vs unfused"); ax.set_title("2  Fused attention (causal, D=64)", fontsize=10, loc="left")
ax = fig.add_subplot(gs[2]); s = ly[ly.model.str.startswith("gpt2")]
sp = [(S, s[(s.S == S) & (s.impl == "library")].median_ms.iloc[0] / s[(s.S == S) & (s.impl == "fused")].median_ms.iloc[0]) for S in sorted(s.S.unique())]
ax.bar([str(a) for a, _ in sp], [b for _, b in sp], color=OURS)
for i, (_, b) in enumerate(sp): ax.text(i, b + .05, f"{b:.2f}×", ha="center", fontsize=9, fontweight="bold")
ax.set_xlabel("sequence length"); ax.set_ylabel("speed-up vs library composition"); ax.set_title("3  Full transformer layer", fontsize=10, loc="left")
fig.tight_layout(); fig.savefig("docs/img/hero.png", dpi=150, bbox_inches="tight")
print("wrote docs/img/{attn_tflops,layer_e2e,hero}.png")
