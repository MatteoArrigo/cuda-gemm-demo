#!/usr/bin/env python3
"""GPU clock / power / throttle-reason summary per step of a Kaggle run (kaggle/run_kaggle.sh logs both).

    python3 scripts/gpu_clocks_report.py results/kaggle/results_kaggle_<stamp>

gpu_clocks.csv is an nvidia-smi sample every 500 ms (local time); steps.tsv has each step's local start time and
duration. Every sample is assigned to the step running at that time. Two summaries per (step, GPU):
  * all samples: dominated by host-side phases (data generation, the FP64 CPU check), when the GPU is near idle;
  * "busy" samples, power >= --busy-watts (default 40 W of the T4's 70 W limit): the GPU under load.
Throttle reasons are NVML's clocks_event_reasons bit mask, decoded: 0x1 GpuIdle, 0x2 ApplicationsClocksSetting,
0x4 SwPowerCap, 0x8 HwSlowdown, 0x20 SwThermalSlowdown, 0x40 HwThermalSlowdown, 0x80 HwPowerBrakeSlowdown.
Writes results/kaggle_gpu_clocks_by_step.csv. Samples are 500 ms apart, so short steps have few busy samples.
"""
import argparse, collections, csv, datetime as dt, os, statistics as st

# BITS := NVML clocks_event_reasons bit -> short name
BITS = {0x1: "GpuIdle", 0x2: "AppClocks", 0x4: "SwPowerCap", 0x8: "HwSlowdown", 0x20: "SwThermal",
        0x40: "HwThermal", 0x80: "HwPowerBrake"}


def decode(mask):
    m = int(mask, 16)
    return "+".join(n for b, n in BITS.items() if m & b) or "none"


ap = argparse.ArgumentParser()
ap.add_argument("run_dir")
ap.add_argument("--busy-watts", type=float, default=40.0)
ap.add_argument("--out", default="results/kaggle_gpu_clocks_by_step.csv")
a = ap.parse_args()

# steps := run steps with their local [t0, t1) time window
steps = list(csv.DictReader(open(os.path.join(a.run_dir, "steps.tsv")), delimiter="\t"))
for s in steps:
    s["t0"] = dt.datetime.strptime(s["start_local"], "%Y/%m/%d %H:%M:%S")
    s["t1"] = s["t0"] + dt.timedelta(seconds=int(s["seconds"]) + 1)
S = collections.defaultdict(list)  # S[(step, gpu)] := samples (sm MHz, temp C, power W, reasons)
rows = list(csv.reader(open(os.path.join(a.run_dir, "gpu_clocks.csv"))))
for r in rows[1:]:
    if len(r) < 7: continue
    try:
        t = dt.datetime.strptime(r[0].strip().split(".")[0], "%Y/%m/%d %H:%M:%S")
        smp = (float(r[2].split()[0]), float(r[4]), float(r[5].split()[0]), decode(r[6].strip()))
    except ValueError:
        continue
    step = next((s["step"] for s in steps if s["t0"] <= t < s["t1"]), None)
    if step: S[(step, int(r[1]))].append(smp)

out = []
for s in steps:
    for g in sorted({g for (st_, g) in S if st_ == s["step"]}):
        v = S[(s["step"], g)]; b = [x for x in v if x[2] >= a.busy_watts]  # v := all samples, b := busy samples
        row = dict(step=s["step"], gpu=g, samples=len(v), sm_mhz_median_all=st.median(x[0] for x in v),
                   busy_samples=len(b))
        if b:
            rc = collections.Counter(x[3] for x in b)
            row.update(busy_sm_mhz_median=st.median(x[0] for x in b), busy_sm_mhz_min=min(x[0] for x in b),
                       busy_sm_mhz_max=max(x[0] for x in b), busy_power_w_median=round(st.median(x[2] for x in b), 1),
                       temp_c_max=max(x[1] for x in v),
                       busy_reasons=";".join(f"{k}:{n}" for k, n in rc.most_common()))
        out.append(row)
fields = list(dict.fromkeys(k for r in out for k in r))
with open(a.out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(out)
for r in out:
    if r["busy_samples"]:
        print(f"{r['step']:32s} gpu{r['gpu']} busy {r['busy_samples']:3d}/{r['samples']:3d}  SM MHz median "
              f"{r['busy_sm_mhz_median']:5.0f} [{r['busy_sm_mhz_min']:.0f}-{r['busy_sm_mhz_max']:.0f}]  "
              f"{r['busy_power_w_median']:5.1f} W  max {r['temp_c_max']:.0f} C  {r['busy_reasons']}")
allb = [x for v in S.values() for x in v if x[2] >= a.busy_watts]  # allb := busy samples of the whole run
if allb:
    pc = sum("SwPowerCap" in x[3] for x in allb)
    th = sum("Thermal" in x[3] for x in allb)
    print(f"\nall busy samples: {len(allb)}, SwPowerCap set in {pc} ({100 * pc / len(allb):.0f} %), thermal slowdown in {th};"
          f" SM clock median {st.median(x[0] for x in allb):.0f} MHz (max clock 1590)")
print(f"wrote {a.out}")
