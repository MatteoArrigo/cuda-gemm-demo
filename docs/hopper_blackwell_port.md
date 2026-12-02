# Porting notes: from this sm_120 part to Hopper (sm_90a) and datacenter Blackwell (sm_100a)

Everything in this repo runs on one **consumer Blackwell laptop GPU (sm_120)**, which has `mma.sync` Tensor Cores
(FP16/BF16/FP8), `cp.async`, and 100 KB of shared memory per SM. It does **not** have `wgmma` (Hopper warp-group MMA) or
`tcgen05`/TMEM (datacenter Blackwell). I did not write or run Hopper/datacenter kernels, because I cannot measure them; this
page records what would change, so the design intent is explicit rather than implied.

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
1. CuTe/CUTLASS 3.x mainloop with TMA + wgmma + warp specialisation for the GEMM; compare to my mma.sync kernel as the "before".
2. FlashAttention-3-style attention (wgmma + TMA + producer/consumer + softmax/GEMM overlap).
3. Persistent stream-K scheduling for skinny / ragged (MoE grouped-GEMM) shapes.
4. FP8 with fine-grained (per-block) scaling; MXFP8/NVFP4 on Blackwell.
5. Multi-GPU: overlap of tensor-parallel GEMM with NCCL all-reduce (not done here: single-GPU machine).
