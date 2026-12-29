#!/usr/bin/env python3
"""Sweeps for the two other memory-bound kernels (same methodology as bench/run_decode.py: --check gate first, L2 flushed
before every timed launch, interleaved rounds, SM + memory clock sampled per row, median over rounds).

  gemv : weight-only quantised GEMV/GEMM  (build-sm120/gemv, impl w4 | fp8 | cublas), batch M in {1,2,4,8,16},
         LLM projection shapes N x K (out x in): 4096x4096, 11008x4096 (up/gate), 4096x11008 (down)
         -> results/gemv_sweep.csv
  norm : fused residual-add + RMSNorm + FP8 quant  (build-sm120/norm, impl fused | unfused) + PyTorch eager / compile,
         T tokens in {1 ... 16384}, H in {4096, 8192}                                     -> results/norm_sweep.csv
usage: python3 bench/run_gemv_norm.py [gemv|norm|both] [--rounds 3]
"""
import argparse, csv, datetime, json, os, statistics, subprocess, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_decode import ClockSampler, parse  # noqa: E402


def run(cmd):
    r = parse(subprocess.run(cmd, capture_output=True, text=True).stdout)
    if not r: raise RuntimeError("no RESULT from " + " ".join(cmd))
    return r[0]


# sweep := check gate + timed rounds + CSV for one kernel family
def sweep(kind, a, sampler, peak, gpu, date):
    if kind == "gemv":
        shapes = [(4096, 4096), (11008, 4096), (4096, 11008)]
        cfgs = [(M, N, K) for (N, K) in shapes for M in (1, 2, 4, 8, 16)]
        impls = ["w4", "fp8", "cublas"]
        cmd = lambda impl, c, extra: ["build-sm120/gemv", "--impl", impl, "--m", str(c[0]), "--n", str(c[1]), "--k", str(c[2])] + extra
        keys = ("M", "N", "K")
    else:
        cfgs = [(T, H) for H in (4096, 8192) for T in (1, 16, 64, 256, 1024, 4096, 16384)]
        impls = ["fused", "unfused"]
        cmd = lambda impl, c, extra: ["build-sm120/norm", "--impl", impl, "--t", str(c[0]), "--h", str(c[1])] + extra
        keys = ("T", "H")
    if a.quick: cfgs = cfgs[:2]
    ok = {}  # ok[(impl, c)] := RESULT of the --check run
    for c in cfgs:
        for impl in impls:
            r = run(cmd(impl, c, ["--check", "--reps", "1", "--warmup", "0"]))
            ok[(impl, c)] = r
            if r["status"] != "PASS": print("!! check", kind, impl, c, r, file=sys.stderr)
    print(kind, "checks:", sum(r["status"] == "PASS" for r in ok.values()), "PASS of", len(ok), flush=True)
    acc = {}  # acc[(impl, c)] := timings + clocks over rounds
    def add(impl, c, r, clk):
        e = acc.setdefault((impl, c), {"ms": [], "sm": [], "mem": [], "x": r})
        e["ms"].append(float(r["median_ms"])); e["sm"].append(clk[0]); e["mem"].append(clk[1])
    for rnd in range(a.rounds):
        for c in cfgs:
            for impl in impls:
                if ok[(impl, c)]["status"] != "PASS": continue
                sampler.take(); r = run(cmd(impl, c, ["--reps", str(a.reps)])); add(impl, c, r, sampler.take())
                print(f"[{kind} r{rnd}] {impl} {c} {r['median_ms']} ms {r['gbps']} GB/s", flush=True)
        if kind == "norm" and a.torch_python:
            sampler.take()
            out = subprocess.run([a.torch_python, "bench/torch_norm.py", "--configs", ";".join(f"{T},{H}" for T, H in cfgs),
                                  "--reps", str(a.reps)], capture_output=True, text=True).stdout
            clk = sampler.take()
            for r in parse(out): add(r["impl"], (int(r["T"]), int(r["H"])), r, clk)
            print(f"[{kind} r{rnd}] torch done", flush=True)
    rows = []
    for (impl, c), e in acc.items():
        med = statistics.median(e["ms"]); x = e["x"]; chk = ok.get((impl, c), {})
        row = dict(gpu=gpu, date=date, impl=impl, **dict(zip(keys, c)), median_ms=f"{med:.4f}", rounds=len(e["ms"]),
                   sm_clock_mhz=f"{statistics.median(e['sm']):.0f}", mem_clock_mhz=f"{statistics.median(e['mem']):.0f}")
        if kind == "gemv":
            byts = float(x["bytes"]); M, N, K = c
            row.update(bytes=f"{byts:.0f}", gbps=f"{byts / (med * 1e-3) / 1e9:.1f}",
                       pct_of_dram=f"{100 * byts / (med * 1e-3) / 1e9 / peak:.1f}",
                       tflops=f"{2.0 * M * N * K / (med * 1e-3) / 1e12:.3f}", flop_per_byte=f"{2.0 * M * N * K / byts:.2f}",
                       check=chk.get("status", ""), rel_err=chk.get("rel_err", ""), tol=chk.get("tol", ""),
                       quant_err=chk.get("quant_err", ""))
        else:
            T, H = c
            own = float(x.get("own_bytes", x.get("min_bytes"))); mn = float(x["min_bytes"])
            row.update(own_bytes=f"{own:.0f}" if "own_bytes" in x else "", min_bytes=f"{mn:.0f}",
                       gbps_own=f"{own / (med * 1e-3) / 1e9:.1f}" if "own_bytes" in x else "",
                       pct_of_dram_own=f"{100 * own / (med * 1e-3) / 1e9 / peak:.1f}" if "own_bytes" in x else "",
                       gbps_min_bytes=f"{mn / (med * 1e-3) / 1e9:.1f}",
                       check=chk.get("status", "n/a (library)"), fp8_ulp_err=chk.get("fp8_ulp_err", ""),
                       quant_err=chk.get("quant_err", ""))
        rows.append(row)
    rows.sort(key=lambda r: tuple(r[k] for k in reversed(keys)) + (r["impl"],))
    out = f"results/{kind}_sweep.csv" if not a.quick else f"build-sm120/{kind}_quick.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("wrote", out, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="?", default="both", choices=["gemv", "norm", "both"])
    ap.add_argument("--rounds", type=int, default=3); ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--torch-python", default=os.path.expanduser("~/venv-torch/bin/python"))
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    peak = json.load(open("results/peaks.json"))["dram_copy_GBps"]
    gpu = subprocess.run("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip()
    date = datetime.date.today().isoformat()
    sampler = ClockSampler(); sampler.start()
    for kind in (["gemv", "norm"] if a.what == "both" else [a.what]):
        sweep(kind, a, sampler, peak, gpu, date)
    sampler.close()


if __name__ == "__main__":
    main()
