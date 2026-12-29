#!/usr/bin/env python3
"""Bring a Kaggle results tarball (kaggle/run_kaggle.sh) back into the repo.

    python3 scripts/ingest_kaggle.py ~/Downloads/results_kaggle_20261203_101500.tar.gz

* extracts the raw logs into  results/kaggle/<results_kaggle_...>/   (kept as the record of what was run)
* writes / overwrites
    results/kaggle_allreduce.csv : source (ours | ours_proto_<LL|LL128|Simple> | nccl-tests), dtype, ngpus, bytes, time_us, algbw_GBps, busbw_GBps, status
    results/kaggle_tp_mlp.csv    : one row per tp_mlp RESULT line (+ the run's CHECK status and errors)
    results/kaggle_env.txt       : GPU names, topology, driver / CUDA / NCCL versions, transport NCCL picked
* copies the cudaEvent timelines (timeline_*.csv) to results/kaggle/ and the nsys report if present.
Nothing is estimated here: the CSVs contain only what the logs say. Rows whose check failed are kept, marked FAIL.
"""
import csv, glob, os, re, shutil, sys, tarfile

KV = re.compile(r"(\w+)=(\S+)")  # KV := matches the key=value pairs of a RESULT line


def kv(line):
    return dict(KV.findall(line))


# parse_ours := RESULT rows of our all-reduce benchmark log
def parse_ours(path, source="ours"):
    rows = []
    for line in open(path, errors="replace"):
        if line.startswith("RESULT op=allreduce"):
            d = kv(line)
            rows.append(dict(source=source, dtype=d["dtype"], ngpus=int(d["ngpus"]), bytes=int(d["bytes"]),
                             time_us=float(d["time_us"]), algbw_GBps=float(d["algbw_GBps"]),
                             busbw_GBps=float(d["busbw_GBps"]), status=d["status"]))
    return rows


def parse_nccl_tests(path, dtype):
    """all_reduce_perf table: size count type redop root | out-of-place time algbw busbw #wrong | in-place ...
    The out-of-place columns are used (our benchmark is out-of-place too)."""
    rows, ngpus = [], None
    for line in open(path, errors="replace"):
        m = re.search(r"nThread \d+ nGpus (\d+)", line)
        if m: ngpus = int(m.group(1))
        t = line.split()
        if len(t) >= 9 and t[0].isdigit() and t[1].isdigit() and t[2] in ("half", "float", "bfloat16", "double"):
            try:
                tm, alg, bus, wrong = float(t[5]), float(t[6]), float(t[7]), t[8]
            except ValueError:
                continue
            rows.append(dict(source="nccl-tests", dtype=t[2], ngpus=ngpus, bytes=int(t[0]), time_us=tm, algbw_GBps=alg,
                             busbw_GBps=bus, status="PASS" if wrong in ("0", "N/A") else f"FAIL({wrong})"))
    return rows


# parse_tp := RESULT rows of a tp_mlp log, each tagged with the run's CHECK result
def parse_tp(path):
    rows, check = [], {}
    for line in open(path, errors="replace"):
        if line.startswith("CHECK"): check = kv(line)
        if line.startswith("RESULT mode="):
            d = kv(line)
            rows.append(d)
    for r in rows:
        r["check_status"] = check.get("status", "NOCHECK")
        r["rel_err_vs_single_gpu"] = check.get("rel_err_vs_single_gpu", "")
        r["rel_err_vs_fp64_cpu"] = check.get("rel_err_vs_fp64_cpu", "")
        r["log"] = os.path.basename(path)
    return rows


def write_csv(path, rows, fields=None):
    if not rows:
        print(f"  (no rows for {path})"); return
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    print(f"  wrote {path} ({len(rows)} rows)")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    tgz = sys.argv[1]
    os.makedirs("results/kaggle", exist_ok=True)
    with tarfile.open(tgz) as t:
        names = t.getnames()
        top = names[0].split("/")[0]  # top := results_kaggle_<stamp> directory of the tarball
        if not top.startswith("results_kaggle_") or any(n.startswith("/") or ".." in n.split("/") for n in names):
            sys.exit("unexpected tarball layout")
        t.extractall("results/kaggle", filter="data")
    d = os.path.join("results/kaggle", top)
    print(f"extracted to {d}")
    print(open(os.path.join(d, "steps.tsv")).read())

    ar = []  # ar := all-reduce rows (ours, pinned-protocol runs, nccl-tests)
    for p in sorted(glob.glob(f"{d}/allreduce_n*.log")): ar += parse_ours(p)
    for p in sorted(glob.glob(f"{d}/allreduce_proto_*_n*.log")):          # NCCL_PROTO pinned: source ours_proto_<P>
        ar += parse_ours(p, "ours_proto_" + re.search(r"allreduce_proto_(\w+?)_n\d+", p).group(1))
    for dt in ("half", "float"):
        p = f"{d}/nccl_tests_allreduce_{dt}.log"
        if os.path.exists(p): ar += parse_nccl_tests(p, dt)
    write_csv("results/kaggle_allreduce.csv", ar,
              ["source", "dtype", "ngpus", "bytes", "time_us", "algbw_GBps", "busbw_GBps", "status"])

    tp = []  # tp := TP MLP rows
    for p in sorted(glob.glob(f"{d}/tp_mlp_n*.log")): tp += parse_tp(p)
    write_csv("results/kaggle_tp_mlp.csv", tp)

    # environment summary + the transport NCCL chose (from the NCCL_DEBUG=INFO smoke test)
    with open("results/kaggle_env.txt", "w") as f:
        f.write(f"source: {top}\n")
        env = open(os.path.join(d, "env.log"), errors="replace").read()
        f.write(env)
        sm = os.path.join(d, "smoke_allreduce.log")
        if os.path.exists(sm):
            f.write("\n### NCCL transport lines (smoke test, NCCL_DEBUG=INFO)\n")
            for line in open(sm, errors="replace"):
                if re.search(r"NCCL INFO (Connected|Using network|NCCL version|.*via (P2P|SHM|NET))", line):
                    f.write(line)
            for line in open(sm, errors="replace"):
                if line.startswith("INFO"): f.write(line)
    print("  wrote results/kaggle_env.txt")
    for p in glob.glob(f"{d}/timeline_*.csv") + glob.glob(f"{d}/*.nsys-rep") + glob.glob(f"{d}/*cuda_gpu_trace*.csv"):
        shutil.copy(p, "results/kaggle/")
    # bad := rows whose correctness check failed
    bad = [r for r in ar if r["status"].startswith("FAIL")] + [r for r in tp if r["check_status"] == "FAIL"]
    if bad: print(f"!! {len(bad)} rows with a failed check: do not report them")
    print("next: python3 scripts/plot_multigpu.py && python3 scripts/alpha_beta_model.py")


if __name__ == "__main__":
    main()
