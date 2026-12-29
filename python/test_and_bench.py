#!/usr/bin/env python3
"""Validates the PyTorch ops against torch.nn.functional (fp32 reference) and benchmarks them against PyTorch eager:
cuBLASLt F.linear, F.gelu, scaled_dot_product_attention (every available backend), and a full decoder layer.
usage: ~/venv-torch/bin/python python/test_and_bench.py [--out results/torch_bench.csv]"""
import argparse, csv, statistics, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from build_ext import load

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results/torch_bench.csv"); args = ap.parse_args()
ops = load()  # ops := the compiled extension (gemm_fused, flash_attn)
dev = "cuda"; torch.manual_seed(0)
rows = []

# bench(fn) := median CUDA-event time of fn in ms
def bench(fn, reps=20, warm=5):
    for _ in range(warm): fn()
    torch.cuda.synchronize(); ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
    for a, b in ev: a.record(); fn(); b.record()
    torch.cuda.synchronize(); return statistics.median(a.elapsed_time(b) for a, b in ev)

# relerr := max |x - ref| / max |ref| (max-norm relative error)
def relerr(x, ref): return ((x.float() - ref).abs().max() / ref.abs().max()).item()

# ---------------- correctness ----------------
print("== correctness (max-norm error vs FP32 reference; torch's own FP16 result shown for scale) ==")
for (M, K, N) in [(512, 1024, 1024), (1000, 1024, 4096), (333, 256, 768)]:
    x = torch.randn(M, K, device=dev, dtype=torch.half); w = (torch.randn(K, N, device=dev) / K ** .5).half()
    b = (torch.randn(N, device=dev) * .1).half(); r = torch.randn(M, N, device=dev, dtype=torch.half)
    ref = x.float() @ w.float() + b.float()  # ref := FP32 reference
    # e1 := ours, e1t := torch FP16 (scale of a normal FP16 error)
    e1 = relerr(ops.gemm_fused(x, w, b), ref); e1t = relerr(F.linear(x, w.t().contiguous(), b), ref)
    e2 = relerr(ops.gemm_fused(x, w, b, True), F.gelu(ref, approximate="tanh"))
    e3 = relerr(ops.gemm_fused(x, w, b, False, r), ref + r.float())
    print(f"gemm {M}x{K}x{N}: bias {e1:.2e} (torch {e1t:.2e})  bias+gelu {e2:.2e}  bias+residual {e3:.2e}")
    assert max(e1, e2, e3) < 2e-3
for (B, H, S, D, causal) in [(2, 8, 512, 64, True), (2, 8, 777, 64, False), (1, 4, 1024, 128, True), (3, 2, 100, 128, False)]:
    q, k, v = [(torch.randn(B, H, S, D, device=dev) * 2).half() for _ in range(3)]
    ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=causal)
    # eo := ours, et := torch SDPA FP16
    eo = relerr(ops.flash_attn(q, k, v, causal), ref); et = relerr(F.scaled_dot_product_attention(q, k, v, is_causal=causal), ref)
    print(f"attn B{B} H{H} S{S} D{D} causal={causal}: ours {eo:.2e}   torch SDPA fp16 {et:.2e}")
    assert eo < 2e-3
# invalid inputs must be rejected on the host, not read out of bounds on the device
x = torch.randn(64, 64, device=dev, dtype=torch.half); w = torch.randn(64, 64, device=dev, dtype=torch.half)
for bad in (lambda: ops.gemm_fused(x, w, torch.zeros(32, device=dev, dtype=torch.half)),            # bias too short
            lambda: ops.gemm_fused(x, w, torch.zeros(64, device=dev)),                                # fp32 bias
            lambda: ops.gemm_fused(x, w, torch.zeros(64, device=dev, dtype=torch.half), False, x.float())):  # fp32 residual
    try: bad(); raise AssertionError("invalid input accepted")
    except RuntimeError: pass
print("all correctness checks passed\n")

# ---------------- attention vs every SDPA backend ----------------
print("== attention forward: ours vs torch SDPA backends (ms; TFLOPS in csv) ==")
# backends := every SDPA implementation torch offers
backends = {"flash": SDPBackend.FLASH_ATTENTION, "mem_efficient": SDPBackend.EFFICIENT_ATTENTION, "cudnn": SDPBackend.CUDNN_ATTENTION, "math": SDPBackend.MATH}
for (D, H, S, B) in [(64, 16, 2048, 4), (64, 16, 4096, 2), (128, 32, 2048, 2), (128, 32, 4096, 1)]:
    for causal in (True, False):
        q, k, v = [torch.randn(B, H, S, D, device=dev, dtype=torch.half) for _ in range(3)]
        flops = 4.0 * B * H * S * S * D * (0.5 if causal else 1.0)  # QK^T + PV; causal: half
        res = {"ours": bench(lambda: ops.flash_attn(q, k, v, causal))}  # res[impl] := ms
        for name, be in backends.items():
            try:
                with sdpa_kernel(be): res[name] = bench(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=causal))
            except Exception: res[name] = None
        print(f"D{D} H{H} S{S} B{B} {'causal' if causal else 'full  '}: " + "  ".join(f"{n}={t:.2f}" if t else f"{n}=n/a" for n, t in res.items()))
        for n, t in res.items():
            if t: rows.append(dict(kind="attention", config=f"D{D} H{H} S{S} B{B} causal={int(causal)}", impl=n, ms=round(t, 3), tflops=round(flops / t / 1e9, 2)))

# ---------------- GEMM + epilogue vs eager ----------------
print("\n== GEMM + fused epilogue vs eager (cuBLASLt F.linear + separate op), ms ==")
for (T, K, N, kind) in [(8192, 1024, 4096, "gelu"), (8192, 4096, 1024, "residual"), (8192, 1024, 3072, "bias")]:
    # w := [K,N] for ours, wt := [N,K] for F.linear
    x = torch.randn(T, K, device=dev, dtype=torch.half); w = (torch.randn(K, N, device=dev) / K ** .5).half(); wt = w.t().contiguous()
    b = (torch.randn(N, device=dev) * .1).half(); r = torch.randn(T, N, device=dev, dtype=torch.half)
    ours = bench(lambda: ops.gemm_fused(x, w, b, kind == "gelu", r if kind == "residual" else None))
    eager = bench(lambda: (F.gelu(F.linear(x, wt, b), approximate="tanh") if kind == "gelu" else F.linear(x, wt, b) + r if kind == "residual" else F.linear(x, wt, b)))
    fl = 2.0 * T * K * N
    print(f"{T}x{K}x{N} {kind:8s}: ours {ours:.3f}  torch eager {eager:.3f}  ({eager / ours:.2f}x)")
    for n, t in (("ours", ours), ("torch_eager", eager)):
        rows.append(dict(kind="gemm_" + kind, config=f"{T}x{K}x{N}", impl=n, ms=round(t, 3), tflops=round(fl / t / 1e9, 2)))

# ---------------- full decoder layer: PyTorch eager vs the same layer with this project's kernels ----------------
print("\n== full GPT-style decoder layer (causal, FP16): torch eager (cuBLASLt + SDPA) vs ops from this repo, ms ==")
# make_layer := FP16 layer weights; *_t := transposed copies for F.linear
def make_layer(H, D):
    dm = H * D; s = lambda *sh: (torch.randn(*sh, device=dev) / sh[0] ** .5).half()
    p = dict(g1=torch.ones(dm, device=dev).half(), b1=torch.zeros(dm, device=dev).half(), g2=torch.ones(dm, device=dev).half(), b2=torch.zeros(dm, device=dev).half(),
             wqkv=s(dm, 3 * dm), bqkv=(torch.randn(3 * dm, device=dev) * .02).half(), wo=s(dm, dm), bo=(torch.randn(dm, device=dev) * .02).half(),
             w1=s(dm, 4 * dm), c1=(torch.randn(4 * dm, device=dev) * .02).half(), w2=s(4 * dm, dm), c2=(torch.randn(dm, device=dev) * .02).half())
    p.update({k + "_t": p[k].t().contiguous() for k in ("wqkv", "wo", "w1", "w2")})
    return p
# layer_eager := the layer in plain PyTorch (cuBLASLt + SDPA)
def layer_eager(x, p, B, S, H, D):
    dm = H * D; h = F.layer_norm(x, (dm,), p["g1"], p["b1"]); qkv = F.linear(h, p["wqkv_t"], p["bqkv"]).view(B, S, 3, H, D).permute(2, 0, 3, 1, 4)
    a = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], is_causal=True).transpose(1, 2).reshape(B, S, dm)
    x2 = F.linear(a, p["wo_t"], p["bo"]) + x; h = F.layer_norm(x2, (dm,), p["g2"], p["b2"])
    return F.linear(F.gelu(F.linear(h, p["w1_t"], p["c1"]), approximate="tanh"), p["w2_t"], p["c2"]) + x2
# layer_ours := same layer, F.layer_norm + this repo's ops (zero-copy q/k/v views)
def layer_ours(x, p, B, S, H, D):
    dm = H * D; h = F.layer_norm(x, (dm,), p["g1"], p["b1"]).view(B * S, dm)
    qkv = ops.gemm_fused(h, p["wqkv"], p["bqkv"]).view(B, S, 3, H, D).permute(2, 0, 3, 1, 4)
    a = ops.flash_attn(qkv[0], qkv[1], qkv[2], True, True).view(B * S, dm)
    x2 = ops.gemm_fused(a, p["wo"], p["bo"], False, x.view(B * S, dm)); h = F.layer_norm(x2, (dm,), p["g2"], p["b2"])
    return ops.gemm_fused(ops.gemm_fused(h, p["w1"], p["c1"], True), p["w2"], p["c2"], False, x2).view(B, S, dm)
for (name, H, D, B, S) in [("gpt2-medium-like", 16, 64, 4, 2048), ("gpt2-medium-like", 16, 64, 2, 4096), ("7B-class", 32, 128, 2, 2048)]:
    p = make_layer(H, D); x = torch.randn(B, S, H * D, device=dev, dtype=torch.half)
    # e := ours vs eager in FP32 (small shapes only)
    e = relerr(layer_ours(x, p, B, S, H, D), layer_eager(x.float(), {k: v.float() for k, v in p.items()}, B, S, H, D)) if S <= 2048 and H * D <= 1024 else float("nan")
    # te / to := eager / ours, ms
    te = bench(lambda: layer_eager(x, p, B, S, H, D), reps=10, warm=3); to = bench(lambda: layer_ours(x, p, B, S, H, D), reps=10, warm=3)
    flops = 24.0 * B * S * (H * D) ** 2 + 2.0 * B * S * S * H * D
    print(f"{name} B{B} S{S}: torch eager {te:.2f}  ours {to:.2f}  ({te / to:.2f}x)   rel-err of ours vs fp32 torch: {e:.2e}")
    for n, t in (("torch_eager", te), ("ours", to)):
        rows.append(dict(kind="layer", config=f"{name} B{B} S{S}", impl=n, ms=round(t, 3), tflops=round(flops / t / 1e9, 2)))

with open(args.out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["kind", "config", "impl", "ms", "tflops"]); w.writeheader(); w.writerows(rows)
print("wrote", args.out, "| torch", torch.__version__, "| cuda", torch.version.cuda, "|", torch.cuda.get_device_name())
