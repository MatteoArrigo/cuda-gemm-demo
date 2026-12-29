#!/usr/bin/env python3
"""Wave quantisation in flash-decoding: v2 at B=1, Hq=32, Hkv=8 (8 (batch, kv-head) CTAs per split), D=128, ctx=32768,
for every forced split count 1..16 (8..128 CTAs) plus the automatic heuristic. 5 interleaved rounds, median GB/s.
Columns: ctas, ctas_per_sm (occupancy API), wave = SMs x ctas_per_sm, waves = ceil(ctas / wave),
wave_eff = ctas / (waves * wave) (the quantity decode_auto_splits maximises).  -> results/decode_splits.csv"""
import csv, math, re, statistics, subprocess, sys

EXE = "build-sm120/decode"
BASE = ["--impl", "v2", "--b", "1", "--hq", "32", "--hkv", "8", "--d", "128", "--ctx", "32768", "--reps", "30", "--warmup", "5"]
SPLITS = list(range(1, 17)) + [0]            # 0 = automatic


def run(s):
    args = [EXE] + BASE + (["--splits", str(s)] if s else [])
    out = subprocess.run(args, capture_output=True, text=True, check=True).stdout
    line = next(l for l in out.splitlines() if l.startswith("RESULT"))
    return dict(re.findall(r"(\w+)=(\S+)", line))


def main():
    sms = int(sys.argv[1]) if len(sys.argv) > 1 else 26     # SM count (build-sm120/devquery); 26 on this GPU
    res = {s: [] for s in SPLITS}; meta = {}  # res[s] := GB/s per round, meta[s] := last RESULT
    for rnd in range(5):
        for s in SPLITS:
            r = run(s)
            if not r["status"].startswith("PASS") and r["status"] != "NOCHECK":
                sys.exit(f"bad status {r['status']}")
            res[s].append(float(r["gbps"])); meta[s] = r
        print(f"round {rnd} done", flush=True)
    rows = []
    for s in SPLITS:
        r = meta[s]; ctas, cps = int(r["ctas"]), int(r["ctas_per_sm"]); wave = sms * cps; waves = math.ceil(ctas / wave)
        rows.append(dict(requested_splits=s or "auto", splits=int(r["splits"]), ctas=ctas, ctas_per_sm=cps, wave=wave,
                         waves=waves, wave_eff=round(ctas / (waves * wave), 3), gbps_median=round(statistics.median(res[s]), 1),
                         gbps_min=round(min(res[s]), 1), gbps_max=round(max(res[s]), 1), rounds=5))
        print(rows[-1])
    with open("results/decode_splits.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote results/decode_splits.csv")


if __name__ == "__main__":
    main()
