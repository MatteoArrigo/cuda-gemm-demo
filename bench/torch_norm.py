#!/usr/bin/env python3
"""PyTorch baselines for residual-add + RMSNorm + per-token FP8 quantisation (run with ~/venv-torch/bin/python).

  eager   : h = x + r; y = F.rms_norm(h, gamma); scale = amax(|y|)/448; q = (y / scale).to(float8_e4m3fn)
  compile : the same function through torch.compile (Inductor generates fused Triton kernels): the "a compiler can fuse
            this too" baseline.
Configs "T,H" separated by ';'. L2 flushed before every timed call (as in the CUDA runners). One RESULT line per op.
--only NAME --profile: run that op once untimed (compiling it), then once between cudaProfilerStart/Stop (for ncu).
Bandwidth uses the fused kernel's minimum traffic (7H bytes per token) so GB/s are comparable to `build-sm120/norm`.
"""
import argparse, statistics
import torch
import torch.nn.functional as F


# step := the eager reference: returns h, FP8 codes, per-token scales
def step(x, r, g):
    h = x + r
    y = F.rms_norm(h, (h.shape[-1],), g, 1e-6)
    s = y.abs().amax(-1, keepdim=True).float() / 448.0
    q = (y.float() / s).to(torch.float8_e4m3fn)
    return h, q, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", required=True); ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--only", choices=["torch_eager", "torch_compile"]); ap.add_argument("--profile", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cuda")
    flush = torch.empty(max(4 * torch.cuda.get_device_properties(dev).L2_cache_size, 64 << 20), dtype=torch.uint8, device=dev)
    for cfg in a.configs.split(";"):
        T, H = (int(v) for v in cfg.split(","))
        # A fresh compile per shape: one compiled function called with many static shapes recompiles per shape, and after
        # torch._dynamo.config.cache_size_limit (8) recompiles it silently falls back to EAGER, which made the "compile"
        # rows for the later shapes measure eager PyTorch (found when ncu showed Inductor's kernel 6x faster than the sweep).
        torch._dynamo.reset()
        compiled = torch.compile(step, dynamic=False)
        x = torch.rand(T, H, device=dev, dtype=torch.float16) * 2 - 1
        r = torch.rand(T, H, device=dev, dtype=torch.float16) * 2 - 1
        g = 1 + 0.5 * (torch.rand(H, device=dev, dtype=torch.float16) * 2 - 1)
        min_bytes = 7.0 * T * H + 4 * T + 2 * H  # min_bytes := fused kernel's traffic (7H per token + scales + gamma)
        for name, fn in (("torch_eager", step), ("torch_compile", compiled)):
            if a.only and name != a.only: continue
            fn(x, r, g); torch.cuda.synchronize()
            if a.profile:
                flush.zero_(); torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStart(); fn(x, r, g); torch.cuda.synchronize(); torch.cuda.cudart().cudaProfilerStop()
                print(f"RESULT impl={name} T={T} H={H} status=PROFILED", flush=True); continue
            ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(a.reps + a.warmup)]
            for e0, e1 in ev:
                flush.zero_(); e0.record(); fn(x, r, g); e1.record()
            torch.cuda.synchronize()
            ms = [e0.elapsed_time(e1) for e0, e1 in ev[a.warmup:]]
            med = statistics.median(ms)
            print(f"RESULT impl={name} T={T} H={H} status=NOCHECK median_ms={med:.4f} min_ms={min(ms):.4f} min_bytes={min_bytes:.0f} "
                  f"gbps_min_bytes={min_bytes / (med * 1e-3) / 1e9:.1f}", flush=True)


if __name__ == "__main__":
    main()
