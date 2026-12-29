#!/usr/bin/env python3
"""Attention benchmark: tile-variant tuning + sequence-length sweep, fused (flash) vs unfused cuBLAS pipeline.
Interleaved rounds + median (the GPU is a power-capped laptop part: only same-round comparisons are meaningful)."""
import argparse, csv, re, statistics, subprocess, sys

# run := one ./attn run, its RESULT line as a dict (None on failure)
def run(exe, impl, B, H, S, D, causal, variant, reps, check=False):
    cmd = [exe, "--impl", impl, "--b", str(B), "--h", str(H), "--s", str(S), "--d", str(D),
           "--variant", str(variant), "--reps", str(reps)] + (["--causal"] if causal else []) + (["--check"] if check else [])
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    m = re.search(r"RESULT (.*)", out)
    if not m: return None
    return dict(kv.split("=", 1) for kv in m.group(1).split())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default="build-sm120/attn"); ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--tuning-out", default="results/attn_tuning.csv"); ap.add_argument("--out", default="results/attn_sweep.csv")
    ap.add_argument("--tokens", type=int, default=16384, help="B*S tokens per run (B = tokens // S)")
    a = ap.parse_args()
    H = 16
    rows = []
    # ---- 1. tile-variant tuning at S=4096 ----
    tune = []  # tune := one row per (D, causal, variant), median TFLOPS
    for D in (64, 128):
        for causal in (0, 1):
            res = {v: [] for v in range(4)}  # res[v] := TFLOPS of variant v, one per round
            for r in range(a.rounds):
                for v in range(4):
                    x = run(a.exe, "flash", 4, H, 4096, D, causal, v, 15)
                    if x: res[v].append(float(x["tflops"]))
            for v in range(4):
                tune.append(dict(D=D, causal=causal, variant=v, tflops=round(statistics.median(res[v]), 2)))
                print("tune", tune[-1], flush=True)
    with open(a.tuning_out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["D", "causal", "variant", "tflops"]); w.writeheader(); w.writerows(tune)
    best = {}  # best[(D, causal)] := fastest tile variant
    for D in (64, 128):
        for causal in (0, 1):
            c = [t for t in tune if t["D"] == D and t["causal"] == causal]
            best[(D, causal)] = max(c, key=lambda t: t["tflops"])["variant"]
    print("best variants", best, flush=True)
    # ---- 2. sweep over sequence length ----
    cfgs = [(D, c, S) for D in (64, 128) for c in (0, 1) for S in (512, 1024, 2048, 4096, 8192)]
    acc = {}  # acc[(D, causal, S, impl)] := list of (tflops, median_ms, B), one per round
    for r in range(a.rounds):
        for (D, c, S) in cfgs:
            B = max(1, a.tokens // S)  # B := batch giving ~a.tokens tokens
            for impl in ("flash", "unfused"):
                x = run(a.exe, impl, B, H, S, D, c, best[(D, c)], 15)
                if x: acc.setdefault((D, c, S, impl), []).append((float(x["tflops"]), float(x["median_ms"]), B))
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["D", "causal", "S", "B", "H", "impl", "variant", "median_ms", "tflops"])
        for (D, c, S, impl), v in sorted(acc.items()):
            w.writerow([D, c, S, v[0][2], H, impl, best[(D, c)] if impl == "flash" else "-",
                        round(statistics.median(t[1] for t in v), 4), round(statistics.median(t[0] for t in v), 2)])
    print("wrote", a.out)

if __name__ == "__main__":
    main()
