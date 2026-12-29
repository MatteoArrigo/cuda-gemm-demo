#!/usr/bin/env python3
"""Sweep kernels x sizes with the ./gemm runner and write results/<gpu>_<date>.csv.

Methodology (also documented in the README):
  * each point = `rounds` interleaved rounds (round-robin over kernels so slow drifts of the
    laptop GPU's clocks hit every kernel equally); each round runs gemm with warmup+reps
    cudaEvent timings and reports the median of `reps`.  The CSV reports the median over rounds
    of those medians (median_ms) plus the best single launch ever seen (min_ms).
  * a separate untimed pass runs --check (beta=0.5) first: a kernel whose check FAILS gets no numbers.
    The timed rounds use beta=0 (no read of C), the usual GEMM benchmark setting.
  * very slow points (est. > budget) are run once with fewer reps; that is recorded in the CSV
    (rounds/reps/warmup columns) rather than hidden.
  * SM clock / power / temperature are sampled from nvidia-smi in a background thread while
    the benchmark runs; the median is stored per row.
"""
import argparse, csv, datetime, os, re, statistics, subprocess, sys, threading

FP32_KERNELS = [0, 1, 2, 3, 4, 5, 6, 7, 8]  # kernel ids of ./gemm (0 = cuBLAS SGEMM)
FP16_KERNELS = [100, 101, 9, 10, 14, 15]  # 100 = cuBLAS FP16, 101 = CUTLASS
SQUARE = [512, 1024, 2048, 4096, 8192]
LLM = [(4096, 11008, 4096), (4096, 4096, 11008), (2048, 8192, 8192)]  # (M, N, K) of LLM-like GEMMs
SLOW_MAX_SIZE = {1: 4096, 2: 4096}      # naive / coalesced skip 8192 and LLM shapes (hours otherwise)


# sh(cmd) := stdout of a shell command
def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


class ClockSampler(threading.Thread):
    """Streams `nvidia-smi -lms 200` (one long-lived process, so sampling is cheap) and keeps the
    samples that arrive between two take() calls."""
    def __init__(self):
        super().__init__(daemon=True); self.samples = []; self.lock = threading.Lock()
        self.proc = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=clocks.sm,power.draw,temperature.gpu", "--format=csv,noheader,nounits", "-lms", "200"],
            stdout=subprocess.PIPE, text=True)
    def run(self):
        for line in self.proc.stdout:
            try:
                c, p, t = [float(x) for x in line.split(",")]
                with self.lock: self.samples.append((c, p, t))
            except ValueError:
                pass
    def take(self):
        with self.lock: s, self.samples = self.samples, []
        if not s: return (float("nan"),) * 3
        return (statistics.median(x[0] for x in s), statistics.median(x[1] for x in s), max(x[2] for x in s))
    def close(self): self.proc.terminate()


# run_gemm := one ./gemm run, its RESULT line as a dict
def run_gemm(exe, kid, M, N, K, reps, warmup, check, flush):
    cmd = [exe, "--kernel", str(kid), "--m", str(M), "--n", str(N), "--k", str(K),
           "--reps", str(reps), "--warmup", str(warmup)]
    if check: cmd += ["--check", "--beta", "0.5"]
    if flush: cmd += ["--flush"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    m = re.search(r"RESULT (.*)", r.stdout)
    if not m: raise RuntimeError(f"no RESULT from {' '.join(cmd)}\n{r.stdout}\n{r.stderr}")
    return dict(kv.split("=", 1) for kv in m.group(1).split() if "=" in kv) | {"_raw": m.group(1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default="build-sm120/gemm")
    ap.add_argument("--kernels", default="", help="comma list; default = all main kernels")
    ap.add_argument("--sizes", default="", help="comma list of square sizes; default 512..8192 + LLM shapes")
    ap.add_argument("--shapes", default="", help="extra MxNxK shapes, comma separated")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--flush", action="store_true", help="flush L2 before every timed launch")
    ap.add_argument("--budget-ms", type=float, default=15000, help="slow-point budget per round")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    # kernels := ids to run, shapes := (M, N, K) list
    kernels = [int(x) for x in a.kernels.split(",")] if a.kernels else FP32_KERNELS + FP16_KERNELS
    shapes = [(s, s, s) for s in ([int(x) for x in a.sizes.split(",")] if a.sizes else SQUARE)]
    if not a.sizes and not a.no_llm: shapes += LLM
    for s in filter(None, a.shapes.split(",")): shapes.append(tuple(int(v) for v in s.split("x")))

    gpu = sh("nvidia-smi --query-gpu=name --format=csv,noheader")
    driver = sh("nvidia-smi --query-gpu=driver_version --format=csv,noheader")
    maxclk = sh("nvidia-smi --query-gpu=clocks.max.sm --format=csv,noheader,nounits")
    nvcc = re.search(r"release ([\d.]+)", sh("/usr/local/cuda-12.8/bin/nvcc --version || nvcc --version")).group(1)
    cuda_drv = re.search(r"CUDA Version: ([\d.]+)", sh("nvidia-smi")).group(1)
    date = datetime.date.today().isoformat()
    tag = re.sub(r"[^A-Za-z0-9]+", "_", gpu).strip("_")  # tag := GPU name usable in a file name
    out = a.out or f"results/{tag}_{date}.csv"
    os.makedirs(os.path.dirname(out), exist_ok=True)

    sampler = ClockSampler(); sampler.start()
    rows = []
    for (M, N, K) in shapes:
        # 1. correctness pass (beta=0.5, --check): gates each kernel and sizes its timing budget. Its timing is
        #    not used, because beta != 0 adds a read of C that the timed rounds (beta = 0) do not have.
        pts = {}  # pts[kid] := per-kernel state of this shape (check result, collected timings)
        for kid in kernels:
            if kid in SLOW_MAX_SIZE and max(M, N, K) > SLOW_MAX_SIZE[kid]:
                continue
            r = run_gemm(a.exe, kid, M, N, K, reps=1, warmup=0, check=True, flush=False)
            st = pts[kid] = {"name": r["name"], "dtype": r["dtype"], "check": "PASS", "rel_err": "", "cpu_err": "",
                             "reps": a.reps, "warmup": a.warmup, "rounds": a.rounds,
                             "med": [], "min": [], "clk": [], "pow": [], "tmp": []}
            if r["status"].startswith("SKIP"):
                st["check"] = "SKIP_TILE"; continue
            if r["status"] == "FAIL":
                print(f"!! kernel {kid} FAILED check at {M}x{N}x{K}: {r['_raw']}", file=sys.stderr)
                st["check"] = "FAIL"; continue
            st["rel_err"], st["cpu_err"] = r["rel_err"], r["cpu_rel_err"]
            if float(r["median_ms"]) * (a.reps + a.warmup) > a.budget_ms:      # very slow point: one short round
                st.update(reps=3, warmup=1, rounds=1)
        # 2. timed rounds, interleaved over kernels
        for rnd in range(a.rounds):
            for kid, st in pts.items():
                if st["check"] != "PASS" or len(st["med"]) >= st["rounds"]:
                    continue
                sampler.take()
                r = run_gemm(a.exe, kid, M, N, K, st["reps"], st["warmup"], check=False, flush=a.flush)
                clk, pw, tmp = sampler.take()
                st["med"].append(float(r["median_ms"])); st["min"].append(float(r["min_ms"]))
                st["clk"].append(clk); st["pow"].append(pw); st["tmp"].append(tmp)
                print(f"[{M}x{N}x{K} r{rnd}] k{kid:<5} {st['name']:<20} {float(r['tflops']):7.2f} TFLOPS  sm={clk:.0f}MHz {pw:.0f}W {tmp:.0f}C", flush=True)
        for kid, st in pts.items():
            med = statistics.median(st["med"]) if st["med"] else float("nan")  # med := median over rounds
            best = min(st["min"]) if st["min"] else float("nan")  # best := fastest single launch
            rows.append(dict(
                gpu=gpu, driver=driver, cuda_toolkit=nvcc, cuda_driver_api=cuda_drv, date=date, max_sm_clock_mhz=maxclk,
                kernel_id=kid, kernel=st["name"], dtype=st["dtype"], M=M, N=N, K=K,
                median_ms=f"{med:.4f}", min_ms=f"{best:.4f}" if st["min"] else "",
                tflops=f"{2*M*N*K/(med*1e-3)/1e12:.3f}" if st["med"] else "",
                tflops_best=f"{2*M*N*K/(best*1e-3)/1e12:.3f}" if st["min"] else "",
                rounds=len(st["med"]), reps=st["reps"], warmup=st["warmup"], flush=int(a.flush),
                check=st["check"], rel_err_vs_cublas=st["rel_err"], rel_err_vs_cpu=st["cpu_err"],
                sm_clock_mhz=f"{statistics.median(st['clk']):.0f}" if st["clk"] else "",
                power_w=f"{statistics.median(st['pow']):.1f}" if st["pow"] else "",
                temp_c_max=f"{max(st['tmp']):.0f}" if st["tmp"] else ""))
    sampler.close()
    # % of cuBLAS (same precision): fp32 kernels vs kernel 0, fp16 kernels vs kernel 100
    # base[(dtype, M, N, K)] := cuBLAS median time of that shape
    base = {(r["dtype"], r["M"], r["N"], r["K"]): float(r["median_ms"]) for r in rows if r["kernel_id"] in (0, 100) and r["median_ms"] != "nan"}
    for r in rows:
        b = base.get((r["dtype"], r["M"], r["N"], r["K"]))
        r["pct_of_cublas"] = f"{100*b/float(r['median_ms']):.1f}" if (b and r["median_ms"] not in ("", "nan")) else ""
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
