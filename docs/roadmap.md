# Roadmap: FlashAttention-2 backward (design note, not implemented)

The repo has a fused attention **forward** ([attention.md](attention.md), `src/attention/flash_attn.cuh`). This note
designs the backward pass that training would need, sized for the hardware here (sm_120: about 100 KB of shared memory
per SM, 64 K registers, `mma.sync` m16n8k16, no wgmma). Nothing below is measured. There are no performance numbers
here because none exist yet.

## 1. What the backward computes

For one (batch, head), with `S = scale · Q Kᵀ` and the forward's per-row natural-log `LSE`. The forward already emits it
as the optional `lse` output, and it is exactly what the backward needs:

| quantity | formula | shape |
|---|---|---|
| P (recomputed, never stored) | `exp(S − LSE)` row-wise | Sq × Skv |
| dV | `Pᵀ dO` | Skv × D |
| dP | `dO Vᵀ` | Sq × Skv |
| Dᵢ (one scalar per query row) | `rowsum(dO ∘ O)` = `rowsum(P ∘ dP)` | Sq |
| dS | `P ∘ (dP − D)` | Sq × Skv |
| dQ | `scale · dS K` | Sq × D |
| dK | `scale · dSᵀ Q` | Skv × D |

The identity `rowsum(P ∘ dP) = rowsum(dO ∘ O)` is the key to a fused backward. It turns the softmax Jacobian's
row-wise term into one scalar per row, which a small **preprocessing kernel** computes from dO and O before the main
kernel. So the main kernel never needs a whole row of P at once, just like the forward.

FLOPs: the forward is 2 GEMMs (`4·Sq·Skv·D`). The backward is 5 GEMMs: recompute S, dV, dP, dQ, dK, so
`10·Sq·Skv·D`. With a causal mask, both are halved. TFLOPS for the backward will be reported with that convention,
which is the one the FlashAttention papers use.

## 2. Parallelisation: one CTA per K/V block (FA2's choice)

dK and dV are sums over **query** rows, and dQ is a sum over **key** rows, so one of them must be accumulated across
CTAs whichever loop order is chosen. FA2's answer, which this design follows:

* **Grid**: one CTA per (batch, head, block of `Bc` key rows). The CTA loads its K and V tiles into shared memory once,
  keeps the **dK and dV accumulators in registers (FP32)** for the whole kernel, and loops over every block of `Br`
  query rows. With a causal mask it starts at the first Q block that can see its keys.
* **Per Q block**: load Q, dO (tiles), LSE and D (vectors), then:
  1. `Sᵀ = K Qᵀ` (MMA). P is recomputed in registers from Sᵀ and LSE.
  2. `dV += Pᵀ dO`
  3. `dPᵀ = V dOᵀ`
  4. `dSᵀ = Pᵀ ∘ (dPᵀ − D)`
  5. `dK += dSᵀ Q`
  6. `dQ_partial = dS K`, added to a global FP32 `dQaccum` buffer with `atomicAdd` (or `red.global.add.f32`).
* **Postprocessing kernel**: `dQ = scale · dQaccum`, converted to FP16.

**Why compute Sᵀ instead of S.** The m16n8k16 accumulator of `K Qᵀ` already holds the tile in the layout that the next
MMAs (`Pᵀ dO`, `dSᵀ Q`) need as the **A** operand. The same register-repacking trick is already used in the forward
(P from the S accumulator into an A fragment) and in decode v3. Computing S would force a transpose of P and dS through
shared memory (`stmatrix` / `ldmatrix.trans`) twice per Q block.

**dQ atomics vs a second kernel.** Atomics make dQ **non-deterministic**: the FP32 addition order varies between runs,
so results agree to about 1 ulp of FP32, not bit-for-bit. The alternative is a separate dQ kernel, parallel over Q
blocks, that recomputes S and dP. It is deterministic but costs 2 extra GEMMs (`+4·Sq·Skv·D`). Plan: implement the atomic
version first. Add `--deterministic` (the two-kernel variant) and measure what determinism costs, rather than assuming
it.

## 3. Resource budget on sm_120 (D = 128, FP16)

| item | size | where |
|---|---|---|
| K, V tiles (`Bc = 64`) | 2 × 64 × 128 × 2 B = 32 KB | smem, loaded once |
| Q, dO tiles (`Br = 64`), double-buffered | 2 × 2 × 16 KB = 64 KB | smem, cp.async ring |
| LSE, D for one Q block | 2 × 64 × 4 B | smem |
| dK, dV accumulators | 2 × 64 × 128 FP32 = 64 KB → 64 regs/thread with 8 warps | registers |
| Sᵀ / P, dPᵀ / dS tiles | 64 × 64 FP32 each | registers (reused) |

32 + 64 KB = 96 KB of smem fits on sm_120, but with only one CTA per SM. Register pressure is the real limit:
64 regs/thread of accumulators, plus the Sᵀ and dPᵀ fragments, plus addressing, lands near the 255-reg cap with
8 warps. The first configurations to try, in this order:

* `Br = 64, Bc = 64`, Q/dO single-buffered (64 KB smem, two CTAs per SM).
* `Br = 32` (halves the Sᵀ/dPᵀ registers).
* D = 64 (halves everything; it is the easy case to bring up first).

Decide by measurement under ncu: spills (`lmem`), achieved occupancy, tensor pipe utilisation, and `long_scoreboard`
on the Q/dO loads.

## 4. Correctness plan (same rules as the rest of the repo)

* **FP64 CPU reference**: the explicit formulas of section 1 with full S and P matrices, on small shapes (S ≤ 1024)
  over every (batch, head). The reference is checked against central finite differences of the FP64 forward, with
  relative error < 1e-6 on a few random directions, so the gradient formulas are tested independently of the GPU code.
* **Tolerances**: K-scaled as in [correctness.md](correctness.md). The longest reduction is over Skv for dQ and over
  Sq for dK and dV, so the bound scales with √S rather than √D.
* **Edge cases**: causal and non-causal; S not a multiple of `Br`/`Bc` (masked tails); a row whose LSE is −inf
  (all keys masked) must give zero gradients, not NaN.
* **Baseline**: `torch.nn.functional.scaled_dot_product_attention(...).backward()` with the flash backend forced, timed
  in the same interleaved, L2-flushed harness as `bench/run_attn.py`.

## 5. Order of work (one commit each)

1. Preprocessing kernel (D = rowsum(dO ∘ O)) and the FP64 reference with its finite-difference self-test.
2. Main kernel, D = 64, non-causal, `Br = Bc = 64`, atomic dQ; `--check` passing.
3. Causal masking and tails.
4. D = 128 and the `Br`/`Bc`/buffering sweep under ncu.
5. Deterministic two-kernel dQ variant and its measured cost.
6. Docs: results vs PyTorch, ncu explanation of the limiter, SASS check (HMMA count per tile, no spills).

## References (ideas, not code)

* T. Dao, D. Y. Fu, S. Ermon, A. Rudra, C. Ré, *FlashAttention: Fast and Memory-Efficient Exact Attention with
  IO-Awareness*, NeurIPS 2022. Recomputation of P in the backward; the `rowsum(dO ∘ O)` identity.
* T. Dao, *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*, 2023. KV-block outer loop
  for the backward and atomic dQ accumulation.
