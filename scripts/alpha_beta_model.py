#!/usr/bin/env python3
"""Alpha-beta model of a ring all-reduce, fitted to the measured Kaggle all-reduce, checked against the measured TP MLP,
then used to extrapolate to 8x H100. The extrapolation is a MODEL, NOT A MEASUREMENT: every row it prints says so.

    python3 scripts/alpha_beta_model.py [--ar results/kaggle_allreduce.csv] [--tp results/kaggle_tp_mlp.csv]

1. FIT (from measured data). Ring all-reduce over n ranks: every rank sends S = 2 (n-1)/n * bytes, so
       t(bytes) = alpha + S / B_bus
   alpha = fixed cost per call (launch + synchronisation + per-step latency), B_bus = asymptotic bus bandwidth
   (what nccl-tests calls busbw). Fitted by least squares on the RELATIVE error (weights 1/t^2).
   One straight line does not fit the measured 2x T4 curve: below ~128 KB the calls are much cheaper than the
   large-message line predicts (a different regime, consistent with NCCL switching protocol by size; not verified,
   NCCL_PROTO was not pinned). So the fit used downstream is over sizes >= --min-bytes (default 1 MiB), the
   all-size fit is printed for comparison, and every size's residual is listed.
2. CHECK (model vs measurement, same machine). For each measured TP MLP shape:
       serial   : T = t_gemm1 + t_gemm2 + t_ar(M H 2)                          (all measured but t_ar from the fit)
       overlap_C: two-stage pipeline of C chunks, T = t_gemm1 + g + (C-1) max(g, a) + a, g = t_gemm2(C)/C, a = t_ar(M H 2 / C)
   (the pipeline ignores that NCCL's kernels and the GEMM share the SMs: the gap to the measured time shows that cost).
3. EXTRAPOLATE (MODEL, not measured) to H100 SXM with NVLink: compute from datasheet peak x an assumed efficiency,
   all-reduce from the alpha-beta form with datasheet link bandwidth x an assumed efficiency. Assumptions are CLI
   arguments and are printed with every table.
"""
import argparse, csv, math, os

# Datasheet figures (NVIDIA product pages / datasheets), used only in the MODEL part:
T4_FP16_TC_TFLOPS = 65.0          # Tesla T4: 65 TFLOPS FP16 Tensor Core (mixed precision), 70 W
H100_FP16_TC_TFLOPS = 989.0       # H100 SXM5: 989 TFLOPS dense FP16/BF16 Tensor Core (1979 with 2:4 sparsity)
H100_HBM_GBPS = 3350.0            # H100 SXM5: 3.35 TB/s HBM3
H100_NVLINK_GBPS_PER_DIR = 450.0  # H100 SXM5: NVLink 4, 900 GB/s total bidirectional per GPU -> 450 GB/s each way


def read(p):
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


def fit(points):
    """weighted least squares for t = a + S*b, weights 1/t^2 -> returns (alpha_us, B_bus_GBps, max_rel_residual)"""
    sw = swx = swy = swxx = swxy = 0.0  # weighted sums of 1, S, t, S^2, S*t (normal equations)
    for S, t in points:
        w = 1.0 / (t * t)
        sw += w; swx += w * S; swy += w * t; swxx += w * S * S; swxy += w * S * t
    det = sw * swxx - swx * swx  # det := determinant of the 2x2 normal-equation matrix
    a = (swxx * swy - swx * swxy) / det
    b = (sw * swxy - swx * swy) / det
    res = max(abs(a + b * S - t) / t for S, t in points)  # res := worst relative residual
    return a, 1e-3 / b, res        # t in us, S in bytes -> b in us/byte -> B = 1/b bytes/us = 1e-3/b GB/s


# t_ar := modelled ring all-reduce time (us) of bytes_ over n ranks
def t_ar(bytes_, n, alpha_us, bbus_gbps):
    if n == 1: return 0.0
    return alpha_us + 2.0 * (n - 1) / n * bytes_ / (bbus_gbps * 1e3)    # us


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ar", default="results/kaggle_allreduce.csv")
    ap.add_argument("--tp", default="results/kaggle_tp_mlp.csv")
    ap.add_argument("--dtype", default="half")
    ap.add_argument("--min-bytes", type=int, default=1 << 20, help="fit only sizes >= this (large-message regime)")
    ap.add_argument("--gemm-eff", default="0.5,0.7", help="ASSUMED fraction of H100 dense FP16 peak reached by the GEMMs")
    ap.add_argument("--hbm-eff", type=float, default=0.8, help="ASSUMED fraction of HBM bandwidth when the GEMM is weight-bound")
    ap.add_argument("--bus-eff", default="0.7,0.85", help="ASSUMED NCCL busbw as a fraction of 450 GB/s NVLink per direction")
    ap.add_argument("--alpha-us", default="10,25", help="ASSUMED all-reduce fixed cost on 8x H100 (us)")
    ap.add_argument("--out", default="results/alpha_beta_model.csv")
    a = ap.parse_args()

    # ------------------------------------------------------------ 1. fit
    # ar := measured multi-GPU all-reduce rows of this dtype
    ar = [r for r in read(a.ar) if r["source"] == "ours" and r["dtype"] == a.dtype and int(r["ngpus"]) > 1
          and not r["status"].startswith("FAIL")]
    if not ar:
        raise SystemExit(f"no multi-GPU all-reduce rows in {a.ar}: run kaggle/run_kaggle.sh and scripts/ingest_kaggle.py first")
    n = int(ar[0]["ngpus"])  # n := number of ranks
    # pts_all := (bytes sent per rank, measured us) per size
    pts_all = [(2.0 * (n - 1) / n * int(r["bytes"]), float(r["time_us"])) for r in ar]
    a_all, b_all, r_all = fit(pts_all)
    pts = [(S, t) for S, t in pts_all if S / (2.0 * (n - 1) / n) >= a.min_bytes]  # pts := large-message points only
    alpha, bbus, res = fit(pts)
    peak_meas = max(float(r["busbw_GBps"]) for r in ar)  # peak_meas := best measured busbw
    half_size = alpha * 1e-6 * bbus * 1e9 / (2.0 * (n - 1) / n)   # bytes at which latency = bandwidth term ("n_1/2")
    print(f"== 1. FIT (measured, {n} GPUs, {a.dtype}, {len(ar)} sizes {ar[0]['bytes']}..{ar[-1]['bytes']} B)")
    print(f"   all sizes      : alpha = {a_all:.1f} us   B_bus = {b_all:.2f} GB/s   max relative residual = {100 * r_all:.1f}%")
    print(f"   >= {a.min_bytes} B (used below): alpha = {alpha:.1f} us   B_bus = {bbus:.2f} GB/s   max relative residual"
          f" = {100 * res:.1f}%")
    print(f"   {'bytes':>11}{'measured us':>13}{'fit us':>10}{'residual':>10}")
    for r in ar:
        b_ = int(r["bytes"]); m_ = float(r["time_us"]); f_ = t_ar(b_, n, alpha, bbus)
        print(f"   {b_:>11}{m_:>13.2f}{f_:>10.2f}{100 * (f_ - m_) / m_:>9.1f}%")
    print(f"   highest measured busbw = {peak_meas:.2f} GB/s; half-bandwidth message size n_1/2 = {half_size / 1024:.0f} KiB")
    # nt := nccl-tests rows on the same GPU count
    nt = [r for r in read(a.ar) if r["source"] == "nccl-tests" and r["dtype"] == a.dtype and int(r["ngpus"] or 0) == n]
    if nt:
        big = max(nt, key=lambda r: int(r["bytes"]))
        ours = next((r for r in ar if int(r["bytes"]) == int(big["bytes"])), None)
        print(f"   nccl-tests at {int(big['bytes']) >> 20} MiB: busbw {float(big['busbw_GBps']):.2f} GB/s"
              + (f" (ours {float(ours['busbw_GBps']):.2f})" if ours else ""))

    out = [dict(kind="FIT (measured)", gpu=f"{n}x measured", p=n, chunks="", alpha_us=f"{alpha:.2f}",
                bus_GBps=f"{bbus:.3f}", fit_min_bytes=a.min_bytes, max_rel_residual=f"{res:.4f}"),
           dict(kind="FIT all sizes (measured, for comparison)", gpu=f"{n}x measured", p=n, chunks="",
                alpha_us=f"{a_all:.2f}", bus_GBps=f"{b_all:.3f}", fit_min_bytes=0, max_rel_residual=f"{r_all:.4f}")]
    # ------------------------------------------------------------ 2. check on the measured TP MLP
    # tp := measured TP MLP rows on the same GPU count
    tp = [r for r in read(a.tp) if int(r["ngpus"]) == n and r.get("check_status") != "FAIL"]
    if tp:
        print(f"\n== 2. CHECK: model vs measured TP MLP on the same {n} GPUs (compute terms measured, t_ar from the fit)")
        print("   compute terms = the 'tp' row's gemm1_gelu_ms / the serial row's gemm2_ms: max over ranks, i.e. the slower")
        print("   GPU at the time that mode ran. The T4s' clocks vary under the 70 W power cap (gpu_clocks_report.py), so this is a consistency check.")
        print(f"   {'shape':<24}{'mode':<11}{'measured ms':>12}{'model ms':>10}{'err':>7}")
        shapes = sorted({(int(r["M"]), int(r["H"]), int(r["F"])) for r in tp})
        for M, H, F in shapes:
            rs = [r for r in tp if (int(r["M"]), int(r["H"]), int(r["F"])) == (M, H, F)]
            base = next((r for r in rs if r["mode"] == "tp"), None)  # base := the unchunked TP row
            if not base: continue
            g1 = float(base["gemm1_gelu_ms"])
            ser = {int(r["chunks"]): r for r in rs if r["mode"] == "serial"}  # ser[C] := serial row with C chunks
            for r in [base] + [r for r in rs if r["mode"] == "overlap"]:
                C = int(r["chunks"])
                g2 = float(base["gemm2_ms"]) if C == 1 else float(ser[C]["gemm2_ms"]) if C in ser else float(base["gemm2_ms"])
                ac = t_ar(M * H * 2 / C, n, alpha, bbus) * 1e-3  # ac := modelled all-reduce of one chunk (ms)
                model = g1 + g2 + ac if C == 1 else g1 + g2 / C + (C - 1) * max(g2 / C, ac) + ac
                meas = float(r["total_ms"])
                tag = "serial" if C == 1 else f"overlap{C}"
                print(f"   M={M:<5}H={H:<5}F={F:<7}{tag:<11}{meas:>12.3f}{model:>10.3f}{100 * (model - meas) / meas:>6.0f}%")
                out.append(dict(kind="CHECK (measured compute + fitted all-reduce)", gpu=f"{n}x measured", p=n, M=M, H=H,
                                F=F, chunks=C, measured_ms=f"{meas:.4f}", model_ms=f"{model:.4f}"))
        singles = [float(r["tflops"]) for r in read(a.tp) if r["mode"] == "single"]  # singles := single-GPU TFLOPS
        if singles:
            eff = max(singles) / T4_FP16_TC_TFLOPS
            print(f"   (best single-GPU MLP reached {100 * eff:.0f}% of the T4's 65 TFLOPS datasheet FP16 peak)")

    # ------------------------------------------------------------ 3. extrapolation: MODEL, NOT MEASURED
    print("\n== 3. MODEL, NOT MEASURED: tensor-parallel MLP on H100 SXM (NVLink), per layer forward")
    print(f"   inputs: {H100_FP16_TC_TFLOPS:.0f} TFLOPS dense FP16 peak and {H100_NVLINK_GBPS_PER_DIR:.0f} GB/s NVLink"
          f" per direction, {H100_HBM_GBPS:.0f} GB/s HBM3 (datasheet); efficiencies and alpha are ASSUMPTIONS"
          f" (--gemm-eff, --hbm-eff={a.hbm_eff}, --bus-eff, --alpha-us)")
    effs = [float(x) for x in a.gemm_eff.split(",")]
    buss = [float(x) for x in a.bus_eff.split(",")]
    alphas = [float(x) for x in a.alpha_us.split(",")]
    H, F = 8192, 28672                      # a 70B-class MLP (hidden 8192, intermediate 28672)
    print(f"   shape H={H} F={F} (two GEMMs, 4 M H F flops), all-reduce of M*H FP16 per layer")
    print(f"   {'M':>6}{'p':>3}{'gemm_eff':>9}{'bus_eff':>8}{'alpha':>6}{'compute ms':>11}{'allred ms':>10}"
          f"{'comm % (serial)':>16}{'speedup vs 1 (serial)':>22}{'(perfect overlap)':>18}")
    for M in (16, 256, 2048, 8192):
        for ge in effs:
            for be in buss:
                for al in alphas:
                    # roofline per GPU: max(flops / achieved FLOP rate, bytes / achieved HBM rate); bytes = the rank's
                    # weight slices (2 H F / p FP16) + X, Z, Y activations. Small M is weight-bound (decode-like).
                    def comp_ms(p):
                        fl = 4.0 * M * H * F / p
                        by = 2.0 * (2 * H * F / p + M * H + M * F / p + M * H)
                        return max(fl / (ge * H100_FP16_TC_TFLOPS * 1e12), by / (a.hbm_eff * H100_HBM_GBPS * 1e9)) * 1e3
                    t1 = comp_ms(1)  # t1 := 1-GPU compute time
                    for p in (2, 4, 8):
                        comp = comp_ms(p)
                        # comm := modelled all-reduce (ms)
                        comm = t_ar(M * H * 2, p, al, be * H100_NVLINK_GBPS_PER_DIR) * 1e-3
                        ser, ov = comp + comm, max(comp, comm)  # ser := no overlap, ov := perfect overlap
                        if p == 8 or (ge == effs[0] and be == buss[0] and al == alphas[0]):
                            print(f"   {M:>6}{p:>3}{ge:>9.2f}{be:>8.2f}{al:>6.0f}{comp:>11.4f}{comm:>10.4f}"
                                  f"{100 * comm / ser:>15.0f}%{t1 / ser:>22.2f}{t1 / ov:>18.2f}")
                        out.append(dict(kind="MODEL, NOT MEASURED", gpu="H100 SXM (datasheet x assumptions)", p=p, M=M, H=H,
                                        F=F, chunks="", gemm_eff=ge, hbm_eff=a.hbm_eff, bus_eff=be, alpha_us=al, compute_ms=f"{comp:.5f}",
                                        allreduce_ms=f"{comm:.5f}", model_ms=f"{ser:.5f}", model_overlap_ms=f"{ov:.5f}"))
    print("   (small M is latency-bound: alpha dominates the all-reduce; large M: the 2(n-1)/n * bytes term)")
    fields = list(dict.fromkeys(k for r in out for k in r))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(out)
    print(f"\nwrote {a.out} (column 'kind' marks MODEL rows)")


if __name__ == "__main__":
    main()
