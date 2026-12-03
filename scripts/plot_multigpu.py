#!/usr/bin/env python3
"""Plots for the multi-GPU part, from the CSVs written by scripts/ingest_kaggle.py (measured data only).

  docs/img/allreduce_busbw.png  : all-reduce busbw (and algbw) vs message size, ours vs nccl-tests, FP16 / FP32
  docs/img/tp_mlp.png           : TP MLP time per shape: 1 GPU, TP serial (stacked breakdown), best chunked serial,
                                  best chunked overlap
  docs/img/tp_timeline.png      : per-rank compute / comm stream timeline of the best overlap run (cudaEvent stamps)
"""
import csv, glob, os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("docs/img", exist_ok=True)


def read(p):
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


def size_label(b):
    b = int(b)
    return f"{b >> 20}M" if b >= 1 << 20 else f"{b >> 10}K" if b >= 1 << 10 else str(b)


# ---------------------------------------------------------------- all-reduce bandwidth
ar = [r for r in read("results/kaggle_allreduce.csv") if not r["status"].startswith("FAIL")]
if ar:
    ng = max(int(r["ngpus"]) for r in ar)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    style = {"ours": "-o", "nccl-tests": "--s"}
    for (src, dt), col in zip([("ours", "half"), ("nccl-tests", "half"), ("ours", "float"), ("nccl-tests", "float")],
                              ["C0", "C1", "C2", "C3"]):
        rows = sorted((r for r in ar if r["source"] == src and r["dtype"] == dt and int(r["ngpus"]) == ng),
                      key=lambda r: int(r["bytes"]))
        if not rows: continue
        x = [int(r["bytes"]) for r in rows]
        axs[0].plot(x, [float(r["busbw_GBps"]) for r in rows], style[src], ms=3, color=col, label=f"{src} {dt}")
        axs[1].plot(x, [float(r["time_us"]) for r in rows], style[src], ms=3, color=col, label=f"{src} {dt}")
    one = sorted((r for r in ar if r["source"] == "ours" and int(r["ngpus"]) == 1), key=lambda r: int(r["bytes"]))
    if one and ng > 1:
        axs[1].plot([int(r["bytes"]) for r in one], [float(r["time_us"]) for r in one], ":", color="gray",
                    label="ours, 1 GPU (local copy)")
    axs[0].set_ylabel("busbw (GB/s) = algbw * 2(n-1)/n"); axs[1].set_ylabel("time per all-reduce (us)")
    axs[1].set_yscale("log")
    for a in axs:
        a.set_xscale("log", base=2); a.set_xlabel("message size (bytes per GPU)"); a.grid(True, which="both", alpha=.3)
        a.legend(fontsize=8)
    fig.suptitle(f"NCCL all-reduce, {ng} GPUs (measured)")
    fig.tight_layout(); fig.savefig("docs/img/allreduce_busbw.png", dpi=140); print("wrote docs/img/allreduce_busbw.png")

# ---------------------------------------------------------------- TP MLP
tp = read("results/kaggle_tp_mlp.csv")
if tp:
    shapes = sorted({(int(r["M"]), int(r["H"]), int(r["F"])) for r in tp}, key=lambda s: (s[1], s[0]))
    ng = max(int(r["ngpus"]) for r in tp)
    fig, ax = plt.subplots(figsize=(max(7, 2.4 * len(shapes)), 4.5))
    w = 0.2
    for i, (M, H, F) in enumerate(shapes):
        rs = [r for r in tp if (int(r["M"]), int(r["H"]), int(r["F"])) == (M, H, F)]
        single = [float(r["total_ms"]) for r in rs if r["mode"] == "single"]
        tps = [r for r in rs if r["mode"] == "tp" and int(r["ngpus"]) == ng]
        ser = [r for r in rs if r["mode"] == "serial" and int(r["ngpus"]) == ng]
        ov = [r for r in rs if r["mode"] == "overlap" and int(r["ngpus"]) == ng]
        base = single[0] if single else None
        if base: ax.bar(i - 1.5 * w, base, w, color="gray", label="1 GPU" if i == 0 else None)
        if tps:
            t = tps[0]; g1, g2, a = float(t["gemm1_gelu_ms"]), float(t["gemm2_ms"]), float(t["allreduce_ms"])
            ax.bar(i - 0.5 * w, g1, w, color="C0", label="TP: GEMM1+GELU" if i == 0 else None)
            ax.bar(i - 0.5 * w, g2, w, bottom=g1, color="C1", label="TP: GEMM2" if i == 0 else None)
            ax.bar(i - 0.5 * w, a, w, bottom=g1 + g2, color="C3", label="TP: all-reduce" if i == 0 else None)
        for j, (lst, col, name) in enumerate([(ser, "C4", "chunked, serial"), (ov, "C2", "chunked, overlapped")]):
            if lst:
                b = min(lst, key=lambda r: float(r["total_ms"]))
                ax.bar(i + (0.5 + j) * w, float(b["total_ms"]), w, color=col, label=f"best {name}" if i == 0 else None)
                ax.text(i + (0.5 + j) * w, float(b["total_ms"]), f"C={b['chunks']}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(len(shapes)), [f"M={M}\nH={H} F={F}" for M, H, F in shapes], fontsize=8)
    ax.set_ylabel("ms per MLP forward"); ax.set_title(f"Tensor-parallel MLP on {ng} GPUs (measured)")
    ax.grid(True, axis="y", alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig("docs/img/tp_mlp.png", dpi=140); print("wrote docs/img/tp_mlp.png")

# ---------------------------------------------------------------- timeline (largest GPU count, M=2048 if present)
tl = sorted(glob.glob("results/kaggle/timeline_n*.csv"))
tl = [p for p in tl if not os.path.basename(p).startswith("timeline_n1_")] or tl
if tl:
    pick = next((p for p in tl if "_M2048_" in p), tl[0])
    rows = read(pick)
    ranks = sorted({int(r["rank"]) for r in rows})
    fig, ax = plt.subplots(figsize=(11, 1.2 + 0.9 * len(ranks)))
    color = {"gemm1_gelu": "C0", "gemm2": "C1", "allreduce": "C3"}
    yt, yl = [], []
    for k, rk in enumerate(ranks):
        for s, stream in enumerate(["compute", "comm"]):
            y = k * 2.5 + s
            yt.append(y); yl.append(f"rank {rk} {stream}")
            for r in rows:
                if int(r["rank"]) == rk and r["stream"] == stream:
                    a, b = float(r["start_ms"]), float(r["end_ms"])
                    ax.barh(y, b - a, left=a, height=0.8, color=color[r["op"]], edgecolor="k", lw=.3)
                    if r["chunk"] != "-1": ax.text((a + b) / 2, y, r["chunk"], ha="center", va="center", fontsize=6)
    ax.set_yticks(yt, yl); ax.invert_yaxis(); ax.set_xlabel("ms since the start of the forward (per rank)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=o) for o, c in color.items()], fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title(f"overlap timeline (cudaEvent timestamps, measured): {os.path.basename(pick)}")
    fig.tight_layout(); fig.savefig("docs/img/tp_timeline.png", dpi=140); print("wrote docs/img/tp_timeline.png")
