#!/usr/bin/env python3
"""Memory-bound metrics from the .ncu-rep files of scripts/profile_memory_bound.sh -> CSV on stdout (one row per report;
kernels inside one report, e.g. split kernel + combine, are summed: durations and bytes add, percentages are
duration-weighted).
  achieved_gbps    = (DRAM bytes read + written) / summed kernel duration     (ncu clocks are locked, see README)
  dram_active_pct  = dram__cycles_active vs peak (the hardware's own "% of DRAM bandwidth")
  l2_hit_pct       = lts__t_sector_hit_rate (low = streaming from DRAM, as intended)
  sectors_per_req  = global-load sectors / requests for LDG and LDGSTS (16 = 32 lanes x 16 B, perfectly coalesced 128-bit)
"""
import csv, io, os, re, subprocess, sys
NCU = os.environ.get("NCU", "/opt/nvidia/nsight-compute/2026.1.1/ncu")
SCALE = {"byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "ns": 1e-3, "nsecond": 1e-3, "us": 1, "usecond": 1,
         "ms": 1e3, "msecond": 1e3}
STALL = re.compile(r"smsp__average_warps_issue_stalled_(\w+?)_per_issue_active\.ratio")


def num(x):
    try: return float(x.replace(",", ""))
    except Exception: return None


# kernels(rep) := one dict of metrics per kernel inside the report
def kernels(rep):
    out = subprocess.run([NCU, "-i", rep, "--page", "raw", "--csv"], capture_output=True, text=True).stdout
    # i := header line of the raw CSV
    lines = out.splitlines(); i = next((k for k, l in enumerate(lines) if l.startswith('"ID"')), None)
    if i is None: return []
    rd = list(csv.reader(io.StringIO("\n".join(lines[i:]))))
    hdr, units = rd[0], rd[1]
    res = []
    for vals in rd[2:]:
        d = dict(zip(hdr, vals)); u = dict(zip(hdr, units))
        # g(k) := metric k as a float (0 if missing), unit-scaled if asked
        g = lambda k, scale=False: (num(d[k]) * (SCALE.get(u[k], 1) if scale else 1)) if k in d and num(d[k]) is not None else 0.0
        res.append(dict(
            name=d.get("Kernel Name", "")[:50], us=g("gpu__time_duration.sum", True),
            rd=g("dram__bytes_op_read.sum", True), wr=g("dram__bytes_op_write.sum", True),
            dram_pct=g("dram__cycles_active.avg.pct_of_peak_sustained_elapsed"), l2=g("lts__t_sector_hit_rate.pct"),
            ld_sec=g("l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"), ld_req=g("l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum"),
            gs_sec=g("sm__sass_l1tex_t_sectors_pipe_lsu_mem_global_op_ldgsts_cache_bypass.sum"),
            gs_req=g("sm__sass_l1tex_t_requests_pipe_lsu_mem_global_op_ldgsts_cache_bypass.sum"),
            occ=g("sm__warps_active.avg.pct_of_peak_sustained_active"), issue=g("smsp__issue_active.avg.pct_of_peak_sustained_active"),
            tensor=g("sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active") or g("sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active"),
            regs=g("launch__registers_per_thread"), clk=g("sm__cycles_elapsed.avg.per_second"),
            stalls=sorted(((num(d[k]) or 0, STALL.match(k).group(1)) for k in d if STALL.match(k)), reverse=True)[:3]))
    return res


rows = []
for rep in sys.argv[1:]:
    ks = kernels(rep)
    if not ks: continue
    # us := summed duration, w(f) := duration-weighted mean of metric f
    us = sum(k["us"] for k in ks); w = lambda f: sum(k[f] * k["us"] for k in ks) / us
    main = max(ks, key=lambda k: k["us"])  # main := longest kernel of the report
    rows.append(dict(
        report=os.path.basename(rep).replace(".ncu-rep", ""), kernels=" + ".join(k["name"].split("(")[0] for k in ks),
        n_kernels=len(ks), duration_us=f"{us:.2f}", dram_read_MB=f"{sum(k['rd'] for k in ks) / 1e6:.2f}",
        dram_write_MB=f"{sum(k['wr'] for k in ks) / 1e6:.2f}",
        achieved_gbps=f"{sum(k['rd'] + k['wr'] for k in ks) / (us * 1e-6) / 1e9:.1f}",
        dram_active_pct=f"{w('dram_pct'):.1f}", l2_hit_pct=f"{w('l2'):.1f}",
        ldg_sectors_per_req=f"{sum(k['ld_sec'] for k in ks) / max(1, sum(k['ld_req'] for k in ks)):.2f}",
        ldgsts_sectors_per_req=f"{sum(k['gs_sec'] for k in ks) / max(1, sum(k['gs_req'] for k in ks)):.2f}" if any(k['gs_req'] for k in ks) else "",
        warps_active_pct=f"{w('occ'):.1f}", issue_active_pct=f"{w('issue'):.1f}", tensor_pipe_pct=f"{w('tensor'):.1f}",
        main_kernel_regs=f"{main['regs']:.0f}", sm_clock_ghz=f"{main['clk'] / 1e9:.2f}",
        main_kernel_top_stalls="; ".join(f"{n}={v:.2f}" for v, n in main["stalls"])))
w = csv.DictWriter(sys.stdout, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
