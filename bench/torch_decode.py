#!/usr/bin/env python3
"""PyTorch baseline for paged decode attention (run with a torch cu12x environment, e.g. ~/venv-torch/bin/python).

For each config "B,Hq,Hkv,D,ctx,page" (uniform lengths = ctx) it builds the same paged pool layout as src/3_decode/decode_main.cu
([num_pages, Hkv, page, D] FP16, shuffled pages, block table), then times separately:
  gather : pool[block_table] -> contiguous [B, Hkv, ctx, D] K and V (what a non-paged kernel needs first)
  sdpa   : F.scaled_dot_product_attention(q[B,Hq,1,D], k, v, enable_gqa=True) on the contiguous cache, with the
           FlashAttention backend and with the cuDNN backend forced in turn (mem-efficient does not support this case)
L2 is flushed (zeroing a 4x-L2 buffer, untimed) before every timed call, like the CUDA runner.
Bandwidth uses the same "bytes that must move" as the runner (K+V once, q, o), so GB/s are comparable.
Prints one RESULT line per (config, op).
--only OP runs a single op; --profile (with --only) runs it once untimed, then once more between
cudaProfilerStart/Stop, for  ncu --profile-from-start off  (scripts/profile_memory_bound.sh).
"""
import argparse, statistics, sys
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


# time_op := per-call CUDA-event times (ms) of fn, L2 flushed before each, warmup dropped
def time_op(fn, flush, reps, warmup):
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps + warmup)]
    for a, b in ev:
        flush.zero_()
        a.record(); fn(); b.record()
    torch.cuda.synchronize()
    return [a.elapsed_time(b) for a, b in ev[warmup:]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", required=True, help="semicolon list of B,Hq,Hkv,D,ctx,page")
    ap.add_argument("--reps", type=int, default=20); ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--only", choices=["torch_gather", "torch_sdpa_flash", "torch_sdpa_cudnn"])
    ap.add_argument("--profile", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cuda")
    l2 = torch.cuda.get_device_properties(dev).L2_cache_size
    flush = torch.empty(max(4 * l2, 64 << 20), dtype=torch.uint8, device=dev)  # flush := buffer of >= 4x L2
    g = torch.Generator(device="cpu").manual_seed(4321)
    for cfg in a.configs.split(";"):
        B, Hq, Hkv, D, ctx, page = (int(x) for x in cfg.split(","))
        tag = f"B={B} Hq={Hq} Hkv={Hkv} G={Hq // Hkv} D={D} ctx={ctx} page={page}"
        pages_per_seq = -(-ctx // page); n_pages = B * pages_per_seq  # ceil(ctx / page) pages per sequence
        # pool (K+V) + gathered contiguous copy (K+V) + transient copies: skip if it cannot fit in free device memory.
        # (On WSL2/WDDM an over-subscribed cudaMalloc does not fail: it silently spills to system memory and crawls.)
        need = 2 * 2 * n_pages * Hkv * page * D * 2 * 1.25
        free, _ = torch.cuda.mem_get_info()
        if need > 0.85 * (free - flush.numel()):
            print(f"RESULT impl=torch_all {tag} status=SKIP_MEM (needs {need / 1e9:.1f} GB)", flush=True)
            continue
        try:
            perm = torch.randperm(n_pages, generator=g)  # perm := shuffled page ids (as in the CUDA runner)
            table = perm.view(B, pages_per_seq).to(dev)  # table[b, i] := page id of page i of sequence b
            # kp / vp := K / V page pools
            kp = (torch.rand(n_pages, Hkv, page, D, device=dev, dtype=torch.float16) * 2 - 1) * 3
            vp = torch.rand(n_pages, Hkv, page, D, device=dev, dtype=torch.float16) * 2 - 1
            q = (torch.rand(B, Hq, 1, D, device=dev, dtype=torch.float16) * 2 - 1) * 3

            def gather(pool):   # [B, P, Hkv, page, D] -> [B, Hkv, P*page, D] -> first ctx tokens
                return pool[table].permute(0, 2, 1, 3, 4).reshape(B, Hkv, pages_per_seq * page, D)[:, :, :ctx]
            k = gather(kp).contiguous(); v = gather(vp).contiguous()
            out = {}  # out := keeps results alive so the timed ops are not optimised away
            def g_fn(): out["k"] = gather(kp).contiguous(); out["v"] = gather(vp).contiguous()
            def sdpa(backend):
                def f():
                    with sdpa_kernel([backend]): out["o"] = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
                return f
            kv_bytes = 2.0 * B * Hkv * ctx * D * 2  # kv_bytes := K + V of every token, FP16
            must = kv_bytes + 2.0 * B * Hq * D * 2  # must := bytes that must move (K, V, q, o)
            ops = [("torch_gather", g_fn, 2 * kv_bytes), ("torch_sdpa_flash", sdpa(SDPBackend.FLASH_ATTENTION), must),
                   ("torch_sdpa_cudnn", sdpa(SDPBackend.CUDNN_ATTENTION), must)]
            for op, fn, byts in ops:
                if a.only and op != a.only: continue
                try:
                    fn(); torch.cuda.synchronize()
                except RuntimeError as e:          # backend not available for this shape
                    print(f"RESULT impl={op} {tag} status=SKIP_BACKEND", flush=True); continue
                if a.profile:
                    flush.zero_(); torch.cuda.synchronize()
                    torch.cuda.cudart().cudaProfilerStart(); fn(); torch.cuda.synchronize(); torch.cuda.cudart().cudaProfilerStop()
                    print(f"RESULT impl={op} {tag} status=PROFILED", flush=True); continue
                ms = time_op(fn, flush, a.reps, a.warmup)
                med = statistics.median(ms)
                # gather moves 2x the cache (read pool + write copy): report both its own traffic and the decode-equivalent GB/s
                print(f"RESULT impl={op} {tag} status=NOCHECK median_ms={med:.4f} min_ms={min(ms):.4f} bytes={must:.0f} "
                      f"gbps={must / (med * 1e-3) / 1e9:.1f} own_bytes={byts:.0f} own_gbps={byts / (med * 1e-3) / 1e9:.1f}", flush=True)
            del kp, vp, k, v, q, out, table
        except torch.cuda.OutOfMemoryError:
            print(f"RESULT impl=torch_all {tag} status=SKIP_MEM", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
