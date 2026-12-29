#!/usr/bin/env python3
"""End-to-end decoder-layer benchmark: fused (this project) vs library composition (cuBLAS + separate kernels + unfused attention)."""
import argparse, csv, re, statistics, subprocess

def run(exe, impl, B, S, H, D, reps=15, check=False):
    cmd = [exe, "--impl", impl, "--b", str(B), "--s", str(S), "--h", str(H), "--d", str(D), "--reps", str(reps)] + (["--check"] if check else [])
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    m = re.search(r"RESULT (.*)", out)
    return dict(kv.split("=", 1) for kv in m.group(1).split()) if m else None

ap = argparse.ArgumentParser()
ap.add_argument("--exe", default="build-sm120/layer"); ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--out", default="results/layer_sweep.csv")
a = ap.parse_args()
# cfgs := (name, H, D, tokens per run, sequence lengths)
cfgs = [("gpt2-medium-like (dm=1024, 16x64)", 16, 64, 8192, [512, 1024, 2048, 4096]),
        ("7B-class (dm=4096, 32x128)", 32, 128, 4096, [512, 1024, 2048])]
acc = {}  # acc[(name, H, D, S, B, impl)] := list of (ms, tflops, tokens/s), one per round
for r in range(a.rounds):
    for name, H, D, tokens, Ss in cfgs:
        for S in Ss:
            B = max(1, tokens // S)
            for impl in ("fused", "library"):
                x = run(a.exe, impl, B, S, H, D)
                if x: acc.setdefault((name, H, D, S, B, impl), []).append((float(x["median_ms"]), float(x["tflops"]), float(x["tokens_per_s"])))
                print(r, name, S, impl, x and x["median_ms"], flush=True)
with open(a.out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["model", "H", "D", "S", "B", "tokens", "impl", "median_ms", "tflops", "tokens_per_s"])
    for (name, H, D, S, B, impl), v in sorted(acc.items()):
        w.writerow([name, H, D, S, B, B * S, impl] + [round(statistics.median(t[i] for t in v), 3) for i in range(3)])
