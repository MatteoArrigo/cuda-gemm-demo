#!/usr/bin/env python3
"""Paged decode attention sweep: v1 vs v2 vs v3 (this repo) vs PyTorch SDPA (flash / cuDNN backends) + the page gather.

Methodology (memory-bound version of bench/run_all.py):
  * every (impl, config) is first run once with --check (FP64 CPU reference through the block table, ragged lengths);
    a config whose check FAILS gets no numbers. Timed runs then use uniform lengths = ctx.
  * L2 is flushed (untimed write of 4x the L2 size) before every timed launch, in the CUDA runner and in the torch script.
  * `rounds` interleaved rounds: in each round every config runs v1, v2 and (one process for all configs) torch, so slow
    clock drifts hit every implementation equally. The CSV keeps the median over rounds of each round's median.
  * this laptop part varies its SM *and memory* clock (memory 9.4-11.2 GHz observed), so both are sampled from
    nvidia-smi while each implementation runs and stored per row.
  * bandwidth = bytes that must move (K+V once, q, o, block table) / time; pct_of_dram = vs results/peaks.json dram_copy_GBps.
"""
import argparse, csv, datetime, json, os, re, statistics, subprocess, sys, threading


class ClockSampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True); self.samples = []; self.lock = threading.Lock()
        self.proc = subprocess.Popen(["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,power.draw",
                                      "--format=csv,noheader,nounits", "-lms", "200"], stdout=subprocess.PIPE, text=True)
    def run(self):
        for line in self.proc.stdout:
            try:
                v = [float(x) for x in line.split(",")]
                with self.lock: self.samples.append(v)
            except ValueError:
                pass
    def take(self):
        with self.lock: s, self.samples = self.samples, []
        return [statistics.median(x[i] for x in s) for i in range(3)] if s else [float("nan")] * 3
    def close(self): self.proc.terminate()


# parse(out) := every RESULT line of a run, as dicts
def parse(out):
    res = []
    for m in re.finditer(r"RESULT (.*)", out):
        res.append(dict(kv.split("=", 1) for kv in m.group(1).split() if "=" in kv))
    return res


# run_decode := one ./decode run for config c = (B, Hq, Hkv, D, ctx, page)
def run_decode(exe, impl, c, reps, check=False):
    B, Hq, Hkv, D, ctx, page = c
    cmd = [exe, "--impl", impl, "--b", str(B), "--hq", str(Hq), "--hkv", str(Hkv), "--d", str(D), "--ctx", str(ctx),
           "--page", str(page), "--reps", str(reps)]
    if check: cmd += ["--check", "--ragged", "--reps", "1", "--warmup", "0"]
    r = parse(subprocess.run(cmd, capture_output=True, text=True).stdout)
    if not r: raise RuntimeError("no RESULT from " + " ".join(cmd))
    return r[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default="build-sm120/decode")
    ap.add_argument("--torch-python", default=os.path.expanduser("~/venv-torch/bin/python"), help="'' to skip PyTorch")
    ap.add_argument("--rounds", type=int, default=3); ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--quick", action="store_true", help="tiny sweep to test the script")
    ap.add_argument("--out", default="results/decode_sweep.csv")
    a = ap.parse_args()

    Hq = 32
    cfgs = []  # cfgs := list of (B, Hq, Hkv, D, ctx, page)
    ctxs = [512, 1024, 2048, 4096, 8192, 16384, 32768]
    for B in (1, 8, 32):                                  # main grid: D=128, all GQA ratios, page 16
        for G in (1, 4, 8):
            for ctx in ctxs:
                cfgs.append((B, Hq, Hq // G, 128, ctx, 16))
    for ctx in ctxs: cfgs.append((8, Hq, Hq // 4, 64, ctx, 16))        # D=64 slice
    for page in (32, 64): cfgs.append((8, Hq, 8, 128, 8192, page))     # page-size slice (page 16 is in the grid)
    if a.quick: cfgs = [(1, Hq, 8, 128, 4096, 16), (8, Hq, 4, 64, 1024, 32)]
    # peak := measured DRAM copy bandwidth (GB/s)
    peaks = json.load(open("results/peaks.json")); peak = peaks["dram_copy_GBps"]

    gpu = subprocess.run("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip()
    date = datetime.date.today().isoformat()
    sampler = ClockSampler(); sampler.start()

    # 1. correctness gate (ragged lengths, FP64 CPU reference)
    ok = {}  # ok[(impl, c)] := check status, ok[(impl, c, 'err')] := its error
    for c in cfgs:
        for impl in ("v1", "v2", "v3"):
            r = run_decode(a.exe, impl, c, 1, check=True)
            ok[(impl, c)] = r["status"]; ok[(impl, c, "err")] = r.get("cpu_rel_err", "")
            if r["status"] not in ("PASS", "SKIP_MEM"): print("!! check", impl, c, r, file=sys.stderr)
    print("checks:", sum(v == "PASS" for k, v in ok.items() if len(k) == 2), "PASS of", len(cfgs) * 3, flush=True)

    # 2. interleaved timed rounds
    acc = {}  # acc[(impl, c)] := timings + clocks over rounds
    def add(impl, c, r, clk):
        if r.get("status") not in ("PASS", "NOCHECK"): return
        e = acc.setdefault((impl, c), {"ms": [], "sm": [], "mem": [], "pw": [], "extra": r})
        e["ms"].append(float(r["median_ms"])); e["sm"].append(clk[0]); e["mem"].append(clk[1]); e["pw"].append(clk[2])
    for rnd in range(a.rounds):
        for c in cfgs:
            for impl in ("v1", "v2", "v3"):
                if ok[(impl, c)] != "PASS": continue
                sampler.take(); r = run_decode(a.exe, impl, c, a.reps); add(impl, c, r, sampler.take())
                if r["status"].startswith("SKIP"):          # uniform lengths can exceed 8 GB where the ragged check fit
                    print(f"[r{rnd}] {impl} {c} {r['status']}", flush=True); continue
                print(f"[r{rnd}] {impl} B={c[0]} G={c[1]//c[2]} D={c[3]} ctx={c[4]} page={c[5]} splits={r['splits']} {r['gbps']} GB/s", flush=True)
        if a.torch_python:
            # spec := all configs for the torch script, 'B,Hq,Hkv,D,ctx,page;...'
            spec = ";".join(",".join(str(x) for x in c) for c in cfgs)
            sampler.take()
            out = subprocess.run([a.torch_python, "bench/torch_decode.py", "--configs", spec, "--reps", str(a.reps)],
                                 capture_output=True, text=True).stdout
            clk = sampler.take()
            for r in parse(out):
                c = (int(r["B"]), int(r["Hq"]), int(r["Hkv"]), int(r["D"]), int(r["ctx"]), int(r["page"]))
                add(r["impl"], c, r, clk)
            print(f"[r{rnd}] torch done", flush=True)
    sampler.close()

    rows = []
    for (impl, c), e in acc.items():
        B, Hq_, Hkv, D, ctx, page = c
        med = statistics.median(e["ms"]); x = e["extra"]; byts = float(x["bytes"])
        rows.append(dict(gpu=gpu, date=date, impl=impl, B=B, Hq=Hq_, Hkv=Hkv, G=Hq_ // Hkv, D=D, ctx=ctx, page=page,
                         splits=x.get("splits", ""), ctas=x.get("ctas", ""), median_ms=f"{med:.4f}", bytes=f"{byts:.0f}",
                         gbps=f"{byts / (med * 1e-3) / 1e9:.1f}", pct_of_dram=f"{100 * byts / (med * 1e-3) / 1e9 / peak:.1f}",
                         own_gbps=f"{float(x['own_bytes']) / (med * 1e-3) / 1e9:.1f}" if "own_bytes" in x else "",
                         rounds=len(e["ms"]), check=ok.get((impl, c), "n/a (library)"), cpu_rel_err=ok.get((impl, c, "err"), ""),
                         sm_clock_mhz=f"{statistics.median(e['sm']):.0f}", mem_clock_mhz=f"{statistics.median(e['mem']):.0f}",
                         power_w=f"{statistics.median(e['pw']):.1f}"))
    rows.sort(key=lambda r: (r["D"], r["page"], r["B"], r["G"], r["ctx"], r["impl"]))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
