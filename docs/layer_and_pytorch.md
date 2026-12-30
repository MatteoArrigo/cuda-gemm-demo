# End-to-end: one decoder layer, fused vs composed, and the PyTorch ops

*RTX PRO 2000 Blackwell Laptop (sm_120), CUDA 12.8, PyTorch 2.11 + cu128. Same-GPU caveats as in the
[README](../README.md#how-to-trust-the-numbers).*

## 1. The fused layer vs composed cuBLAS calls
LayerNorm → QKV GEMM(+bias) → causal attention reading the packed QKV buffer → output GEMM(+bias+residual) → LayerNorm →
MLP GEMM(+bias+GELU) → GEMM(+bias+residual): 7 kernels, FP16 activations end to end
([`src/2_layer/transformer_layer.cuh`](../src/2_layer/transformer_layer.cuh), [`src/2_layer/layer_main.cu`](../src/2_layer/layer_main.cu)).
The baseline is the standard composition: cuBLAS GEMMs + separate bias/GELU/residual kernels + unfused attention.
Raw data: [`results/layer_sweep.csv`](../results/layer_sweep.csv).

![layer](img/layer_e2e.png)

* **1.3–3.3× faster than composing cuBLAS calls.**
* Fused layer vs FP64 CPU reference: **6 × 10⁻⁴** (5 configs, incl. ragged S and D=128).
* The gain grows with sequence length because the unfused path pays O(S²) HBM traffic. On a 7B-class layer at S ≤ 1k the
  GEMMs dominate, so the gain is smaller (1.3×).

## 2. PyTorch integration
Two custom ops ([`python/`](../python/), built with `torch.utils.cpp_extension`): `gemm_fused(x, w, bias, gelu, residual)`
and `flash_attn(q, k, v, causal, out_bshd)` (strided inputs, so q/k/v are zero-copy views of the packed QKV tensor).
Validated against an FP32 reference (errors **identical to torch's own FP16 kernels**: 2.8–4.4 × 10⁻⁴), then benchmarked
against PyTorch 2.11 + cu128 on the same GPU ([`results/torch_bench.csv`](../results/torch_bench.csv), single-shot
medians, so ±10 % noise):

| Full GPT-style layer, causal FP16 | PyTorch eager (cuBLASLt + SDPA) | same layer, ops from this repo | speed-up |
|---|---|---|---|
| dm=1024, 16×64, B=4 S=2048 | 10.9 ms | **9.1 ms** | 1.21× |
| dm=1024, 16×64, B=2 S=4096 | 13.9 ms | **11.3 ms** | 1.24× |
| dm=4096, 32×128 (7B-class), B=2 S=2048 | 79.8 ms | **64.7 ms** | 1.23× |

Attention alone vs every PyTorch SDPA backend (ms, lower is better; math backend is 20–100× slower and omitted):

| config | **ours** | FlashAttention (PyTorch) | mem-efficient | cuDNN |
|---|---|---|---|---|
| D=64, S=2048, causal | **1.15** | 1.38 | 2.45 | 1.06 |
| D=64, S=4096, full | 4.96 | 4.11 | 9.62 | 3.96 |
| D=128, S=2048, full | **6.71** | 7.56 | 10.31 | 4.68 |
| D=128, S=4096, full | **9.14** | 9.65 | 17.99 | 7.66 |
| D=128, S=4096, causal | 5.38 | 4.74 | 9.74 | 4.29 |

Reading it straight:
* A from-scratch kernel **beats PyTorch's FlashAttention and mem-efficient backends on D=128 full-mask and is 1.4–2.1×
  faster than the mem-efficient backend in every case**.
* It trails FlashAttention by up to ~30 % on D=64 and is **behind NVIDIA's cuDNN attention in most cases**. cuDNN is
  the one to beat; the gap is the tensor-pipe utilisation analysed in [attention.md](attention.md).
* GEMMs: the fused bias+GELU epilogue is 1.28× faster than eager F.linear+gelu, residual is on par (1.02×), but plain
  GEMM+bias is **0.79× of cuBLASLt**, which already fuses bias natively.
* So the layer-level win comes from fusing epilogues and attention, not from beating cuBLAS at raw GEMM.
