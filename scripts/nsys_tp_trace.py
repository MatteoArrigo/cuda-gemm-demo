#!/usr/bin/env python3
"""Per-iteration analysis of the Nsight Systems trace of tp_mlp (kaggle/run_kaggle.sh, step nsys).

    python3 scripts/nsys_tp_trace.py [results/kaggle/tp_mlp_overlap_cuda_gpu_trace.csv [path/to/nsys.log]]

With a run that interleaves its modes (tp_mlp prints INFO order=... into nsys.log, found next to the trace by
default), iterations are labelled from that order, a same-round ratio of the spans is printed, and the figure shows
serial, overlap and overlap_hp from the last timed round. The first run (2026-12-03) ran the modes in sequence: there
the mode is inferred from the trace, as described below.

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
K = []  # K := every kernel of the trace: device, stream, kind, start / end / duration (ms), grid
for r in csv.DictReader(open(src)):
    if "memset" in r["Name"] or "memcpy" in r["Name"]: continue
    s, d = int(r["Start (ns)"]) / 1e6, int(r["Duration (ns)"]) / 1e6
    kind = "nccl" if "nccl" in r["Name"].lower() else "gelu" if "gelu" in r["Name"] else "gemm"
    K.append(dict(dev=int(r["Device"].split("(")[-1].rstrip(")")), strm=r["Strm"], kind=kind, s=s, e=s + d, d=d,
                  grid=(r["GrdX"], r["GrdY"])))
K.sort(key=lambda x: x["s"])
gemms0 = [x for x in K if x["kind"] == "gemm" and x["dev"] == 0]  # gemms0 := GEMMs on device 0
# GEMM1 = the GEMM whose grid has the most CTAs among those launched right before a GELU on the same device
g1_grids = {max((g for g in gemms0 if g["e"] <= x["s"] + 1e-6), key=lambda g: g["e"])["grid"]
            for x in K if x["kind"] == "gelu" and x["dev"] == 0}
# g1_starts(dev) := start times of GEMM1 on dev (one per iteration)
def g1_starts(dev):
    return [x["s"] for x in K if x["kind"] == "gemm" and x["dev"] == dev and x["grid"] in g1_grids]
def window(dev, st, j):          # kernels of device `dev` from its j-th GEMM1 launch to its next one
    end = st[j + 1] if j + 1 < len(st) else float("inf")
    return [x for x in K if x["dev"] == dev and st[j] <= x["s"] < end]
import os, re
s0, s1 = g1_starts(0), g1_starts(1)  # s0 / s1 := iteration starts on GPU 0 / 1
# Interleaved runs (tp_mlp prints "INFO order=single0,tp1,serial4,overlap4,overlap_hp4 rounds=R warmup_rounds=W"):
# iteration i on device 0 is configuration order[i % len(order)]. Without that line (the first run, modes in sequence),
# the mode is inferred from the trace.
log = sys.argv[2] if len(sys.argv) > 2 else next(iter(sorted(
    __import__("glob").glob(os.path.join(os.path.dirname(src), "results_kaggle_*", "nsys.log")))[-1:]), None)
order, wr = None, 0  # order := configuration order of each round, wr := warm-up rounds
if log and os.path.exists(log):
    m = re.search(r"INFO order=(\S+) rounds=(\d+) warmup_rounds=(\d+)", open(log, errors="replace").read())
    if m: order, wr = m.group(1).split(","), int(m.group(3))
NAME = {"single": "single", "tp": "tp1", "serial": "serial", "overlap": "overlap", "overlap_hp": "overlap_hp"}
labels = []  # labels[i] := (mode, round) of iteration i
if order:
    print(f"order from {log}: {order}, {wr} warm-up round(s)")
    for i in range(len(s0)):
        if i < len(order) * (len(s0) // len(order)):
            m = re.match(r"([a-z_]+?)(\d+)$", order[i % len(order)]); labels.append((NAME[m.group(1)], i // len(order)))
        else: labels.append(("timeline", -1))
else:
    n_single = len(s0) - len(s1)
    labels = [("single", -1) if i < n_single else (None, -1) for i in range(len(s0))]
rows, its = [], []  # rows := one summary per iteration, its := its kernels
j1 = 0  # j1 := next iteration index on GPU 1
for i in range(len(s0)):
    lab, rnd = labels[i]
    ks = window(0, s0, i)  # ks := kernels of iteration i (GPU 0, then GPU 1 appended)
    if lab != "single" and j1 < len(s1):
        ks = ks + window(1, s1, j1); j1 += 1
    elif not order:
        ks = [x for x in ks if not (len(s1) and x["s"] >= s0[len(s0) - len(s1)])]
    devs = sorted({x["dev"] for x in ks})
    # g1[dv] := GEMM1 duration, g2[dv] := the GEMM2 chunks, nc := NCCL kernels
    g1 = {dv: next(x["d"] for x in ks if x["dev"] == dv and x["kind"] == "gemm") for dv in devs}
    g2 = {dv: [x for x in ks if x["dev"] == dv and x["kind"] == "gemm"][1:] for dv in devs}
    nc = [x for x in ks if x["kind"] == "nccl"]
    # ov := total time NCCL kernels ran concurrently with a GEMM2 chunk on the same GPU
    ov = sum(max(0.0, min(n["e"], g["e"]) - max(n["s"], g["s"])) for n in nc for g in g2[n["dev"]])
    mode = lab or ("single" if len(devs) == 1 else "tp1" if len(g2[0]) == 1 else ("overlap" if ov > 0 else "serial"))
    span = max(x["e"] for x in ks) - min(x["s"] for x in ks)  # span := wall time of the iteration
    # comp[dv] := busy compute time of GPU dv
    comp = {dv: sum(x["d"] for x in ks if x["dev"] == dv and x["kind"] != "nccl") for dv in devs}
    crit = max(devs, key=lambda dv: comp[dv])          # the GPU with the most compute sets the pace
    row = dict(iter=i, round=rnd, mode=mode, span_ms=round(span, 3), critical_gpu=crit, nccl_gemm_overlap_ms=round(ov, 3),
               nccl_min_ms=round(min((n["d"] for n in nc), default=0), 3), nccl_kernels=len(nc))
    for dv in devs:
        row[f"gemm1_gpu{dv}_ms"] = round(g1[dv], 3)
        row[f"gemm2_gpu{dv}_ms"] = ";".join(f"{x['d']:.3f}" for x in g2[dv])
        row[f"compute_gpu{dv}_ms"] = round(comp[dv], 3)
        # start of the c-th NCCL kernel minus the end of GEMM2 chunk c on this GPU (its only dependency)
        ncd = [x for x in nc if x["dev"] == dv]
        if len(ncd) == len(g2[dv]) and len(g2[dv]) > 1:
            row[f"nccl_start_delay_gpu{dv}_ms"] = ";".join(f"{n['s'] - g['e']:.3f}" for n, g in zip(ncd, g2[dv]))
    # time not covered by the slower GPU's compute kernels: exposed communication + waiting + launch gaps
    row["exposed_ms"] = round(span - comp[crit], 3)
    rows.append(row); its.append(ks)

if order:
    for r in rows: r["warmup"] = 0 <= r["round"] < wr
else:
    seen = set()                 # --warmup 1, modes in sequence: the first iteration of each mode is a warm-up (the
    for r in rows:               # first TP one includes NCCL's lazy connection setup)
        r["warmup"] = r["mode"] not in seen; seen.add(r["mode"])
rows_t = [r for r in rows if not r["warmup"]]  # rows_t := timed iterations only
fields = list(dict.fromkeys(k for r in rows for k in r))
with open("results/kaggle_nsys_iterations.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
print("wrote results/kaggle_nsys_iterations.csv")

# ---------------------------------------------------------------- paired summary (interleaved runs)
if order:
    import statistics as st
    print("\nsame-round ratios (median over timed rounds):")
    by = {}  # by[round][mode] := row
    for r in rows_t: by.setdefault(r["round"], {})[r["mode"]] = r
    for m in ("overlap", "overlap_hp"):
        q = [d[m]["span_ms"] / d["serial"]["span_ms"] for d in by.values() if m in d and "serial" in d]
        if q: print(f"   span {m} / serial = {st.median(q):.4f}  (rounds: {', '.join(f'{x:.3f}' for x in q)})")
    for m in ("overlap", "overlap_hp"):
        dl = [float(v) for r in rows_t if r["mode"] == m
              for v in r.get(f"nccl_start_delay_gpu{r['critical_gpu']}_ms", "").split(";") if v]
        if dl: print(f"   {m}: NCCL start delay after its GEMM2 chunk on the critical GPU: median {st.median(dl):.3f} ms,"
                     f" range {min(dl):.3f}-{max(dl):.3f} ms ({len(dl)} kernels)")

# ---------------------------------------------------------------- figure: serial vs overlap(s), comparable iterations
# modes := modes present, pick := iterations to plot
modes = [m for m in ("serial", "overlap", "overlap_hp") if any(r["mode"] == m for r in rows_t)]
if order and len(modes) >= 2:
    rnd = max(r["round"] for r in rows_t if r["mode"] == "serial")     # last timed round: adjacent in time
    pick = [next(r for r in rows_t if r["round"] == rnd and r["mode"] == m) for m in modes]
elif "serial" in modes and "overlap" in modes:
    a0 = [r for r in rows_t if r["mode"] == "serial"][-1]; c0 = a0["critical_gpu"]
    pick = [a0, min((r for r in rows_t if r["mode"] == "overlap"),
                    key=lambda r: abs(r.get(f"gemm1_gpu{c0}_ms", 1e9) - a0[f"gemm1_gpu{c0}_ms"]))]
else:
    pick = []
if pick:
    c = pick[0]["critical_gpu"]
    fig, axs = plt.subplots(len(pick), 1, figsize=(11, 2.3 * len(pick)), sharex=True)
    col = {"gemm": "C1", "gelu": "C0", "nccl": "C3"}
    for ax, r in zip(axs, pick):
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
    axs[-1].set_xlabel("ms since the iteration's first kernel (nsys GPU timestamps)")
    from matplotlib.patches import Patch
    axs[0].legend(handles=[Patch(color=v, label=k) for k, v in col.items()], fontsize=8, loc="upper right")
    fig.suptitle("TP MLP M=2048 H=4096 F=16384 on 2x T4, Nsight Systems kernel trace (measured)", fontsize=10)
    fig.tight_layout(); fig.savefig("docs/img/tp_nsys_trace.png", dpi=140); print("wrote docs/img/tp_nsys_trace.png")
