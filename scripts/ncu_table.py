#!/usr/bin/env python3
"""Regenerate docs/ncu_table.md from profiles/ncu_summary.csv."""
import pandas as pd
d = pd.read_csv("profiles/ncu_summary.csv"); d["id"] = d.report.str.extract(r"k(\d+)")[0].astype(int); d = d.sort_values("id")
names = {0: "cublas_sgemm", 1: "naive", 2: "coalesced", 3: "smem_tiling", 4: "regblock_1d", 5: "regblock_2d", 6: "vectorized", 7: "warptile",
         8: "async_3stage", 9: "wmma", 10: "mma_ptx", 11: "mma_ptx_fused_bias_relu", 100: "cublas_gemmex_f16", 101: "cutlass_f16",
         1031: "mma_ptx_group4", 1032: "mma_ptx_group8", 1083: "async_3stage_pad4"}
d["name"] = d.id.map(names); d["size"] = d.id.map(lambda i: 2048 if i in (1, 2) else 4096)
d["tflops_ncu"] = 2 * d["size"] ** 3 / (d.duration_us * 1e-6) / 1e12; d["dram_mb"] = (d.dram_read_bytes + d.dram_write_bytes) / 1e6
d["busiest"] = d.apply(lambda r: f"{r.tensor_pipe_active_pct:.0f}% tensor" if r.tensor_pipe_active_pct > 1 else f"{r.fma_pipe_active_pct:.0f}% FMA", axis=1)
L = ["| id | kernel | size | TFLOPS @ncu clocks | regs/thr | achieved occ. % | smem ld / st bank conflicts | local ld/st | DRAM MB | L2 hit % | busiest pipe | IPC | top warp stalls (cycles/issue) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for _, r in d.iterrows():
    L.append(f"| {r.id} | {r['name']} | {r['size']}³ | {r.tflops_ncu:.2f} | {r.regs_per_thread:.0f} | {r.occupancy_achieved_pct:.1f} | {r.smem_ld_conflicts:,.0f} / {r.smem_st_conflicts:,.0f} | {r.local_ld:.0f}/{r.local_st:.0f} | {r.dram_mb:,.0f} | {r.l2_hit_pct:.0f} | {r.busiest} | {r.ipc:.2f} | {r.top_stalls} |")
open("docs/ncu_table.md", "w").write("\n".join(L) + "\n"); print(len(L) - 2, "rows")
