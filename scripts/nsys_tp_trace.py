#!/usr/bin/env python3
"""Per-iteration analysis of the Nsight Systems trace of tp_mlp (kaggle/run_kaggle.sh, step nsys).

    python3 scripts/nsys_tp_trace.py [results/kaggle/tp_mlp_overlap_cuda_gpu_trace.csv]

The traced run is `tp_mlp --ngpus 2 --m 2048 --h 4096 --f 16384 --chunks 1,4 --iters 3 --warmup 1`: in order,
single-GPU iterations, TP with one chunk, TP chunked serial (C=4), TP chunked overlap (C=4). Kernels are measured on the
GPU, per device, on one clock (nsys), so this shows what the cudaEvent totals cannot: how long each GEMM and each NCCL
kernel took on each GPU, and whether the NCCL kernel ran at the same time as a GEMM.

Iterations are split on each device at its own GEMM1 launches (GEMM1 = the GEMM right before a GELU). Mode per
iteration: one GEMM2 per device -> tp1; several GEMM2 with no NCCL/GEMM2 overlap in time -> serial; with overlap ->
overlap. Writes results/kaggle_nsys_iterations.csv and docs/img/tp_nsys_trace.png (the last serial iteration next to
the overlap iteration whose critical-path GPU ran GEMM1 at the closest speed, so the two are comparable).
"""
import csv, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = sys.argv[1] if len(sys.argv) > 1 else "results/kaggle/tp_mlp_overlap_cuda_gpu_trace.csv"
K = []
for r in csv.DictReader(open(src)):
    if "memset" in r["Name"] or "memcpy" in r["Name"]: continue
    s, d = int(r["Start (ns)"]) / 1e6, int(r["Duration (ns)"]) / 1e6
    kind = "nccl" if "nccl" in r["Name"].lower() else "gelu" if "gelu" in r["Name"] else "gemm"
    K.append(dict(dev=int(r["Device"].split("(")[-1].rstrip(")")), strm=r["Strm"], kind=kind, s=s, e=s + d, d=d,
                  grid=(r["GrdX"], r["GrdY"])))
K.sort(key=lambda x: x["s"])
gemms0 = [x for x in K if x["kind"] == "gemm" and x["dev"] == 0]
# GEMM1 = the GEMM whose grid has the most CTAs among those launched right before a GELU on the same device
g1_grids = {max((g for g in gemms0 if g["e"] <= x["s"] + 1e-6), key=lambda g: g["e"])["grid"]
            for x in K if x["kind"] == "gelu" and x["dev"] == 0}
def g1_starts(dev):
    return [x["s"] for x in K if x["kind"] == "gemm" and x["dev"] == dev and x["grid"] in g1_grids]
def window(dev, st, j):          # kernels of device `dev` from its j-th GEMM1 launch to its next one
    end = st[j + 1] if j + 1 < len(st) else float("inf")
    return [x for x in K if x["dev"] == dev and st[j] <= x["s"] < end]
s0, s1 = g1_starts(0), g1_starts(1)
n_single = len(s0) - len(s1)     # single-GPU iterations run first, on device 0 only
rows, its = [], []
for i in range(len(s0)):
    ks = window(0, s0, i)
    if i >= n_single: ks = ks + window(1, s1, i - n_single)
    else: ks = [x for x in ks if not (n_single < len(s0) and x["s"] >= s0[n_single])]
    devs = sorted({x["dev"] for x in ks})
    g1 = {dv: next(x["d"] for x in ks if x["dev"] == dv and x["kind"] == "gemm") for dv in devs}
    g2 = {dv: [x for x in ks if x["dev"] == dv and x["kind"] == "gemm"][1:] for dv in devs}
    nc = [x for x in ks if x["kind"] == "nccl"]
    ov = sum(max(0.0, min(n["e"], g["e"]) - max(n["s"], g["s"])) for n in nc for g in g2[n["dev"]])
    mode = "single" if len(devs) == 1 else "tp1" if len(g2[0]) == 1 else ("overlap" if ov > 0 else "serial")
    span = max(x["e"] for x in ks) - min(x["s"] for x in ks)
    comp = {dv: sum(x["d"] for x in ks if x["dev"] == dv and x["kind"] != "nccl") for dv in devs}
    crit = max(devs, key=lambda dv: comp[dv])          # the GPU with the most compute sets the pace
    row = dict(iter=i, mode=mode, span_ms=round(span, 3), critical_gpu=crit, nccl_gemm_overlap_ms=round(ov, 3),
               nccl_min_ms=round(min((n["d"] for n in nc), default=0), 3), nccl_kernels=len(nc))
    for dv in devs:
        row[f"gemm1_gpu{dv}_ms"] = round(g1[dv], 3)
        row[f"gemm2_gpu{dv}_ms"] = ";".join(f"{x['d']:.3f}" for x in g2[dv])
        row[f"compute_gpu{dv}_ms"] = round(comp[dv], 3)
    # time not covered by the slower GPU's compute kernels: exposed communication + waiting + launch gaps
    row["exposed_ms"] = round(span - comp[crit], 3)
    rows.append(row); its.append(ks)

seen = set()                     # --warmup 1: the first iteration of each mode is a warm-up (the first TP one includes
for r in rows:                   # NCCL's lazy connection setup)
    r["warmup"] = r["mode"] not in seen; seen.add(r["mode"])
rows_t = [r for r in rows if not r["warmup"]]
fields = list(dict.fromkeys(k for r in rows for k in r))
with open("results/kaggle_nsys_iterations.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
print("wrote results/kaggle_nsys_iterations.csv")

# ---------------------------------------------------------------- figure: serial vs overlap, comparable iterations
ser = [r for r in rows_t if r["mode"] == "serial"]
ovl = [r for r in rows_t if r["mode"] == "overlap"]
if ser and ovl:
    a = ser[-1]; c = a["critical_gpu"]
    b = min(ovl, key=lambda r: abs(r.get(f"gemm1_gpu{c}_ms", 1e9) - a[f"gemm1_gpu{c}_ms"]))
    fig, axs = plt.subplots(2, 1, figsize=(11, 4.6), sharex=True)
    col = {"gemm": "C1", "gelu": "C0", "nccl": "C3"}
    for ax, r in zip(axs, (a, b)):
        ks = its[r["iter"]]; t0 = min(x["s"] for x in ks)
        lanes = sorted({(x["dev"], x["kind"] == "nccl") for x in ks})
        for y, (dv, isn) in enumerate(lanes):
            for x in ks:
                if x["dev"] == dv and (x["kind"] == "nccl") == isn:
                    ax.barh(y, x["d"], left=x["s"] - t0, height=0.8, color=col[x["kind"]], edgecolor="k", lw=.3)
        ax.set_yticks(range(len(lanes)), [f"GPU{dv} {'NCCL' if isn else 'compute'}" for dv, isn in lanes], fontsize=8)
        ax.invert_yaxis()
        ax.set_title(f"{r['mode']} (C=4), iteration {r['iter']}: span {r['span_ms']:.2f} ms, critical GPU{c} GEMM1 "
                     f"{r[f'gemm1_gpu{c}_ms']:.3f} ms, not covered by GPU{c} compute {r['exposed_ms']:.2f} ms", fontsize=9)
    axs[1].set_xlabel("ms since the iteration's first kernel (nsys GPU timestamps)")
    from matplotlib.patches import Patch
    axs[0].legend(handles=[Patch(color=v, label=k) for k, v in col.items()], fontsize=8, loc="upper right")
    fig.suptitle("TP MLP M=2048 H=4096 F=16384 on 2x T4, Nsight Systems kernel trace (measured)", fontsize=10)
    fig.tight_layout(); fig.savefig("docs/img/tp_nsys_trace.png", dpi=140); print("wrote docs/img/tp_nsys_trace.png")
