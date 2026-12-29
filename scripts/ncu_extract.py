#!/usr/bin/env python3
"""Extract the metrics quoted in the README from .ncu-rep files -> CSV on stdout."""
import csv, io, re, subprocess, sys, os
NCU = os.environ.get("NCU", "/opt/nvidia/nsight-compute/2026.1.1/ncu")
M = {  # column -> list of candidate metric names (first one present wins)
 "duration_us": ["gpu__time_duration.sum"],  # converted to microseconds below
 "regs_per_thread": ["launch__registers_per_thread"],
 "occupancy_achieved_pct": ["sm__warps_active.avg.pct_of_peak_sustained_active"],
 "occupancy_theoretical_pct": ["sm__maximum_warps_per_active_cycle_pct"],
 "local_ld": ["smsp__sass_inst_executed_op_local_ld.sum"],
 "local_st": ["smsp__sass_inst_executed_op_local_st.sum"],
 "dram_read_bytes": ["dram__bytes_op_read.sum", "dram__bytes_read.sum"], "dram_write_bytes": ["dram__bytes_op_write.sum", "dram__bytes_write.sum"],
 "dram_read_pct": ["dram__bytes_op_read.sum.pct_of_peak_sustained_elapsed"], "dram_write_pct": ["dram__bytes_op_write.sum.pct_of_peak_sustained_elapsed"],
 "sm_clock_ghz": ["sm__cycles_elapsed.avg.per_second"],
 "l1_hit_pct": ["l1tex__t_sector_hit_rate.pct"], "l2_hit_pct": ["lts__t_sector_hit_rate.pct"],
 "smem_bank_conflicts": ["l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum"],
 "smem_ld_conflicts": ["l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum"],
 "smem_st_conflicts": ["l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum"],
 "smem_wavefronts": ["l1tex__data_pipe_lsu_wavefronts_mem_shared.sum"],
 "tensor_pipe_active_pct": ["sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active",
                            "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active"],
 "fma_pipe_active_pct": ["sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active"],
 "ipc": ["sm__inst_executed.avg.per_cycle_elapsed"],
}
# STALL := per-reason warp-stall metric names
STALL = re.compile(r"smsp__average_warps_issue_stalled_(\w+?)_per_issue_active\.ratio")
# SCALE[unit] := factor to bytes or microseconds
SCALE = {"byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "Tbyte": 1e12,
         "ns": 1e-3, "nsecond": 1e-3, "us": 1, "usecond": 1, "ms": 1e3, "msecond": 1e3, "s": 1e6, "second": 1e6}  # bytes->bytes, time->microseconds
# num(x) := float of an ncu value ('1,234' -> 1234.0), None if not numeric
def num(x):
    try: return float(x.replace(",", ""))
    except Exception: return None
rows = []
for rep in sys.argv[1:]:
    out = subprocess.run([NCU, "-i", rep, "--page", "raw", "--csv"], capture_output=True, text=True).stdout
    # i := header line of the raw CSV
    lines = out.splitlines(); i = next((k for k, l in enumerate(lines) if l.startswith('"ID"')), None)
    if i is None: continue
    rd = list(csv.reader(io.StringIO("\n".join(lines[i:]))))
    hdr, units, vals = rd[0], rd[1], rd[2]       # row 1 = units, row 2 = values
    d = dict(zip(hdr, vals)); un = dict(zip(hdr, units))  # d[metric] := value, un[metric] := unit
    row = {"report": os.path.basename(rep), "kernel": d.get("Kernel Name", "")[:60]}
    for col, cands in M.items():
        row[col] = next((num(d[c]) * SCALE.get(un[c], 1) if (col in ("duration_us", "dram_read_bytes", "dram_write_bytes")) else num(d[c])
                         for c in cands if c in d and num(d[c]) is not None), "")
    # st := the 3 largest stall reasons
    st = sorted(((num(d[k]) or 0, STALL.match(k).group(1)) for k in d if STALL.match(k)), reverse=True)[:3]
    row["top_stalls"] = "; ".join(f"{n}={v:.2f}" for v, n in st)
    rows.append(row)
w = csv.DictWriter(sys.stdout, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
