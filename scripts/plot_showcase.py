#!/usr/bin/env python3
"""Showcase figures: attention TFLOPS, end-to-end layer, and a one-page hero summary.
usage: scripts/plot_showcase.py   (reads results/{attn_sweep,layer_sweep,full_sweep,cute_tma_sweep,decode_sweep}.csv,
   results/peaks.json, profiles/ncu_{cute_tma,summary}.csv)"""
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

# ---- 3. hero: one-page summary (every number below is computed from results/ and profiles/) ----
K15 = "#1e3a8a"
plt.rcParams.update({"font.size": 15})
gm = pd.read_csv("results/full_sweep.csv"); gm = gm[(gm.M == 4096) & (gm.N == 4096) & (gm.K == 4096)]
run1 = gm.groupby("kernel_id").tflops.median()                       # ladder run: medians of interleaved rounds
tm = pd.read_csv("results/cute_tma_sweep.csv"); tm = tm[(tm.M == 4096) & (tm.N == 4096) & (tm.K == 4096)]
run2 = tm.groupby("kernel_id").tflops.median()                       # kernel-15 run: k10, k15 and baselines together
ncu = pd.concat([pd.read_csv("profiles/ncu_cute_tma.csv"), pd.read_csv("profiles/ncu_summary.csv")]).drop_duplicates("report")
cyc = {int(r.report[1:4]): r.duration_us * r.sm_clock_ghz for r in ncu.itertuples() if r.report[1:4] in ("010", "015", "100", "101")}
k15_vs_cutlass = 100 * (cyc[15] / cyc[101] - 1)

fig = plt.figure(figsize=(19, 6.2)); gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 1.0, 1.0], wspace=0.28)
# panel 1: GEMM ladder (run 1) | same-run comparison with kernel 15 (run 2)
ax = fig.add_subplot(gs[0])
ladder = [(1, "naive"), (3, "smem tiling"), (5, "2D reg-block"), (6, "float4"), (8, "cp.async"), (9, "WMMA"), (10, "mma.sync PTX")]
same_run = [(10, "k10 mma.sync", OURS), (15, "k15 TMA + WS", K15), (100, "cuBLAS", REF), (101, "CUTLASS", REF)]
xs, vals, cols, names = [], [], [], []
for i, (k, n) in enumerate(ladder): xs.append(i); vals.append(run1[k]); cols.append(OURS); names.append(n)
x0 = len(ladder) + 0.8
for j, (k, n, c) in enumerate(same_run): xs.append(x0 + j); vals.append(run2[k]); cols.append(c); names.append(n)
ax.bar(xs, vals, color=cols, width=0.8); ax.set_yscale("log"); ax.set_ylim(0.08, 150)
ax.set_xticks(xs); ax.set_xticklabels(names, rotation=40, ha="right", fontsize=12.5)
for x, v in zip(xs, vals): ax.text(x, v * 1.12, f"{v:.2f}" if v < 1 else f"{v:.1f}", ha="center", fontsize=11.5)
ax.axvline(len(ladder) - 0.1, color="#6b7280", ls="--", lw=1.2)
ax.text((len(ladder) - 1) / 2, 75, "run 1: kernels 1–10", ha="center", fontsize=12, color="#374151")
ax.text(x0 + 1.5, 75, "run 2: same-run\nvs baselines", ha="center", fontsize=12, color="#374151")
ax.set_ylabel("TFLOPS @ 4096³ (log)")
ax.set_title(f"GEMM: {run1[1]:.2f} → {run2[15]:.1f} TFLOPS; k15 within {k15_vs_cutlass:.1f} %\nof CUTLASS in cycles (ncu, locked clocks)",
             fontsize=15, loc="left")
# panel 2: fused attention, full mask, speed-up vs unfused
ax = fig.add_subplot(gs[1]); full = at[at.causal == 0]
pv = full.pivot_table(index=["D", "S"], columns="impl", values="median_ms"); pv["sp"] = pv.unfused / pv.flash
for D, col, mk in ((64, OURS, "o"), (128, K15, "s")):
    s = pv.loc[D]; ax.plot(s.index, s.sp, "-" + mk, color=col, lw=2.6, ms=8, label=f"head dim {D}")
    for S, v in s.sp.items(): ax.annotate(f"{v:.1f}×", (S, v), textcoords="offset points", xytext=(0, 9 if D == 64 else -21),
                                          ha="center", fontsize=11.5, color=col, fontweight="bold")
ax.set_xscale("log", base=2); ax.set_ylim(0, pv.sp.max() * 1.3); ax.set_xlabel("sequence length")
Ss = sorted(full.S.unique()); ax.set_xticks(Ss); ax.set_xticklabels([f"{c // 1024}k" if c >= 1024 else str(c) for c in Ss]); ax.set_ylabel("speed-up vs unfused cuBLAS")
ax.legend(frameon=False, fontsize=12.5, loc="lower right")
ax.set_title(f"Fused attention, full mask:\n{pv.sp.min():.1f}–{pv.sp.max():.1f}× vs unfused cuBLAS", fontsize=15, loc="left")
# panel 3: paged decode, % of measured DRAM copy bandwidth vs context
ax = fig.add_subplot(gs[2]); dram = json.load(open("results/peaks.json"))["dram_copy_GBps"]
dc = pd.read_csv("results/decode_sweep.csv"); key = ["B", "Hq", "Hkv", "D", "ctx", "page"]
ms = dc.pivot_table(index=key, columns="impl", values="median_ms"); byts = dc[dc.impl.isin(["v1", "v2", "v3"])].groupby(key).bytes.first()
ours = ms[["v1", "v2", "v3"]].min(axis=1)
pct = lambda t: 100 * byts / (t * 1e-3) / 1e9 / dram
cur = pd.DataFrame({"ours": pct(ours), "cudnn": pct(ms.torch_sdpa_cudnn), "gather": pct(ms.torch_gather + ms.torch_sdpa_cudnn)})
head = cur.ours[cur.index.get_level_values("ctx") >= 8192].median()
both = cur.dropna().groupby(level="ctx").median()
for c, lab, col, mk in (("ours", "ours, paged (best of v1–v3)", OURS, "o"), ("cudnn", "PyTorch cuDNN SDPA, contiguous", REF, "s"),
                        ("gather", "gather + cuDNN SDPA", LIB, "^")):
    ax.plot(both.index, both[c], "-" + mk, color=col, lw=2.6, ms=8, label=lab)
ax.set_xscale("log", base=2); ax.set_ylim(0, 100); ax.set_xlabel("context length (tokens)"); ax.set_ylabel("% of measured DRAM copy BW")
ax.set_xticks(both.index); ax.set_xticklabels([f"{c // 1024}k" if c >= 1024 else str(c) for c in both.index])
ax.legend(frameon=False, fontsize=11.5, loc="center left", bbox_to_anchor=(0.0, 0.42))
ax.set_title(f"Paged-KV decode: median {head:.0f} % of DRAM\ncopy bandwidth at context ≥ 8k", fontsize=15, loc="left")
fig.savefig("docs/img/hero.png", dpi=110, bbox_inches="tight")
print("wrote docs/img/{attn_tflops,layer_e2e,hero}.png")
print(f"hero: naive {run1[1]:.3f}, k10 run1 {run1[10]:.2f}, run2 k10 {run2[10]:.2f} k15 {run2[15]:.2f} cuBLAS {run2[100]:.2f} CUTLASS {run2[101]:.2f};"
      f" k15 vs CUTLASS {k15_vs_cutlass:+.2f} %; attn full {pv.sp.min():.3f}-{pv.sp.max():.3f}; decode median ctx>=8k {head:.1f} %")
print("decode medians per ctx (configs with all impls):"); print(both.round(1).to_string())
