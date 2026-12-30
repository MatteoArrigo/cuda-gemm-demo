# Porting notes: from this sm_120 part to Hopper (sm_90a) and datacenter Blackwell (sm_100a)

Everything in this repo runs on one **consumer Blackwell laptop GPU (sm_120)**, which has `mma.sync` Tensor Cores
(FP16/BF16/FP8), `cp.async`, and 100 KB of shared memory per SM. It does **not** have `wgmma` (Hopper warp-group MMA) or
`tcgen05`/TMEM (datacenter Blackwell). I did not write or run Hopper/datacenter kernels, because I cannot measure them; this
page records what would change, so the design intent is explicit rather than implied.

## What sm_120 *does* have from the Hopper toolbox (measured, not assumed)

[`scripts/tma_probe.cu`](../scripts/tma_probe.cu) runs a minimal kernel per feature and checks the bytes:

| feature | sm_120 | evidence |
|---|---|---|
| `mbarrier` with transaction counts (`arrive.expect_tx`, `try_wait.parity`) | **yes** | 1-D `cp.async.bulk` completes on it, data verified |
| TMA: `cp.async.bulk.tensor.2d` + `CUtensorMap` | **yes** | every 16-B chunk lands where predicted |
| TMA swizzle modes | **yes** | SWIZZLE_64B on 64-B rows = `c ^ ((r/2) % 4)` and SWIZZLE_128B = `c ^ (r % 8)`: exactly kernel 10's hand-written swizzles |
| thread-block clusters | **yes** | driver reports max cluster size 8, a size-2 cluster launches |
| `wgmma`, `tcgen05` / TMEM | **no** | sm_90a / sm_100a only |

So half of the Hopper GEMM design can be built and measured here: the **TMA + mbarrier ring with a producer warp**.
Kernel 15 ([`src/1_gemm/kernels/15_tma_ws.cuh`](../src/1_gemm/kernels/15_tma_ws.cuh), [cute_gemm.md](cute_gemm.md)) keeps kernel 10's
tiles and `mma.sync` consumers. It replaces the cp.async ring and its per-k-tile `__syncthreads` with 3 TMA issues
from one lane plus full/empty mbarriers. Under ncu at 4096³ it needs **22 % fewer cycles than kernel 10, with the
tensor pipe 94 % busy (kernel 10: 73 %, CUTLASS: 95 %)**, and it is 1.17–1.24× kernel 10 free-running. The half that
cannot be built here is wgmma's operand-from-shared-memory, asynchronous MMA. That is what removes the remaining
`ldmatrix` traffic on Hopper. Kernel 14 is kernel 10 rewritten in CuTe (CUTLASS 3.x), proven layout-identical, as the
starting point for a CUTLASS-3 mainloop.

| Concern | This repo (sm_80 → sm_120 ISA) | Hopper sm_90a | Datacenter Blackwell sm_100a |
|---|---|---|---|
| MMA instruction | `mma.sync.m16n8k16` (warp-level, A/B/C in registers) | `wgmma.mma_async` (4-warp group, 64×N×16, **A/B from shared memory**, C in registers, async) | `tcgen05.mma` (single-thread issue, **accumulator in TMEM**, 2-CTA pairs, A/B from smem/TMEM) |
| Global→shared copy | `cp.async` 16 B per thread, swizzle computed by hand | **TMA** (`cp.async.bulk.tensor`): one thread issues a tile copy described by a tensor map; hardware applies the swizzle; completion via `mbarrier` | TMA (+ multicast across a cluster) |
| Data movement to registers | `ldmatrix` for every fragment | not needed for A/B (wgmma reads smem directly), only for epilogue | not needed; epilogue reads TMEM (`tcgen05.ld`) |
| Pipeline | multistage ring + `__syncthreads` | multistage ring of `mbarrier`s, **warp specialisation** (producer warp issues TMA, consumer warp-groups issue wgmma), setmaxnreg to rebalance registers | same, with a dedicated MMA warp and epilogue warps |
| Scheduling | grid-level (my grouped block order) | persistent kernel + tile scheduler (stream-K, L2-aware rasterisation) | persistent + cluster scheduling |
| FP8 | `mma.m16n8k32.e4m3` (kernel 13) | `wgmma` e4m3/e5m2 with FP32 accumulate (promotion every N k-steps for accuracy) | + block-scaled MXFP8 / NVFP4 (`tcgen05.mma.kind::mxf8f6f4`) |

## What carries over unchanged
* **The decomposition** — block tile → warp tile → instruction tile, accumulators in registers, K-loop software pipeline.
* **Shared-memory swizzle reasoning.** TMA/wgmma use a hardware swizzle (32/64/128 B modes), the same XOR-of-row-bits idea
  derived in `10_mma_ptx.cuh`; the bank-conflict analysis is the reason that mode exists.
* **Online softmax and the "P stays in registers" trick** of the fused attention kernel. In FlashAttention-3 the same
  algorithm is restructured around wgmma (P·V reads P from registers as the A operand) and ping-pong scheduling between two
  consumer warp-groups to overlap softmax with the next GEMM.
* **Epilogue fusion** (bias / GELU / residual, FP16 out) and **grouped block order** (becomes the CUTLASS tile scheduler).
* **The profiling method** — roofline from *measured* ceilings, ncu stall attribution, SASS inspection.

## What I would build next with Hopper/B200 access
1. wgmma consumers (warpgroups, A/B from shared memory) on top of kernel 15's TMA producer, written in CuTe (kernel 14's layouts carry over); kernels 10/15 are the measured "before".
2. FlashAttention-3-style attention (wgmma + TMA + producer/consumer + softmax/GEMM overlap).
3. Persistent stream-K scheduling for skinny / ragged (MoE grouped-GEMM) shapes.
4. FP8 with fine-grained (per-block) scaling; MXFP8/NVFP4 on Blackwell.
5. Multi-GPU: tensor-parallel GEMM overlapped with NCCL all-reduce is implemented and measured on 2× T4 ([multi_gpu.md](multi_gpu.md)); on NVLink machines the next step is fusing the communication into the GEMM (userbuffers / NVSHMEM-style producer-consumer) instead of chunking.
