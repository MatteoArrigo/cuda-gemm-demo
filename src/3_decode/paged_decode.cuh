// paged_decode.cuh — decode-step attention over a paged KV cache with grouped-query attention (GQA).
//
//   o[b, hq, :] = softmax( q[b, hq, :] · K[b, hkv, :len_b, :]^T / sqrt(D) ) · V[b, hkv, :len_b, :]     hkv = hq / G
//
// One query token per sequence, so there is no data reuse across tokens: every K/V byte is used for G query heads and
// then never again. Arithmetic intensity is ~G FLOP/byte (4·G FLOP per 4 bytes of K+V), far below the ridge point
// (~220 FLOP/B here), so the only metric that matters is the fraction of DRAM bandwidth reached.
//
// ---- memory layout ---------------------------------------------------------------------------------------------
//   K pool, V pool : [num_pages][Hkv][page_size][D] FP16   (one page = page_size consecutive tokens of one sequence)
//   block_table    : [B][max_pages] int32, page id of the p-th page of sequence b (unused slots may hold garbage)
//   seq_lens       : [B] int32, any value (last page may be partly filled)
// Within a page, the tokens of one kv-head are contiguous (page_size·D halves), so a "tile" of tokens is a
// handful of contiguous 16-byte chunks: every load below is a 128-bit, fully coalesced cp.async.
//
// ---- work decomposition ------------------------------------------------------------------------------------------
// * Grid (Hkv, B, num_splits). A CTA owns one (batch, kv-head) and a contiguous token range [t0, t1) of the
//   sequence. It serves all G query heads of its group, so each K/V byte is read from DRAM exactly once.
//   num_splits = 1 is "v1": one CTA per (b, kv-head) writes the final output directly.
//   num_splits > 1 is "v2" (flash-decoding): each split writes an unnormalised partial (acc, m, l) and
//   decode_combine() merges them with a log-sum-exp reduction.
// * 128 threads = 4 warps. A K row (D halves = D/8 chunks of 16 B) is spread over LPT = D/8 lanes, one chunk each,
//   so a warp works on GPW = 32/LPT tokens at once (2 for D=128, 4 for D=64) and the CTA on NGRP = 4·GPW "lane
//   groups". Each lane holds q[j][8·c .. 8·c+7] for all G heads (pre-scaled by log2(e)/sqrt(D)) in registers.
// * Tokens are staged in tiles of TT = 2·NGRP tokens (TT·D·2 = 4 KB of K + 4 KB of V) through a STAGES-deep
//   cp.async ring in shared memory, i.e. up to (STAGES-1)·8 KB per CTA in flight while one tile is consumed. A tile
//   may span pages: every 16-byte chunk looks up its own page in the block table. Chunks past the end of the
//   sequence are zero-filled (cp.async src-size 0) and their scores masked to -inf.
// * Scores: partial dot product over 8 elements, then a butterfly over the LPT lanes of the group (log2(LPT)
//   shuffles). Each lane group runs its own online softmax (running max m, sum l, acc[G][8] in FP32) over the 2
//   tokens it owns in each tile; groups are merged once at the end (shuffles inside a warp, shared memory across
//   warps), with the usual rescale by 2^(m_g - M).
// * Shared-memory reads: in step s, the GPW groups of a warp read GPW consecutive rows = 512 contiguous bytes with
//   LDS.128, so each quarter-warp phase covers 128 contiguous bytes: conflict-free without any swizzle.
#pragma once
#include "common.cuh"
#include "ptx.cuh"

struct DecodeParams {
  const __half* q;      // [B, Hq, D]
  __half* o;            // [B, Hq, D]
  const __half* k_pool; // [num_pages, Hkv, page_size, D]
  const __half* v_pool;
  const int* block_table; // [B, max_pages]
  const int* seq_lens;    // [B]
  int B, Hq, Hkv, page_size, max_pages;
  float scale_log2;     // log2(e) / sqrt(D)
  int num_splits;       // 1 = v1 (direct output); >1 = v2 (partials + combine)
  int tokens_per_split; // multiple of the tile size; split s covers [s*tps, (s+1)*tps)
  float* part_acc;      // [B, Hq, num_splits, D]  unnormalised partial outputs (only if num_splits > 1)
  float* part_ml;       // [B, Hq, num_splits, 2]  (m in log2 units, l)
};

__device__ __forceinline__ float ex2f(float x) { // 2^x via ex2.approx; 2^-inf = 0
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void unpack8(const uint4& u, float (&f)[8]) {
  const __half2* h = reinterpret_cast<const __half2*>(&u);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 t = __half22float2(h[i]);
    f[2 * i] = t.x;
    f[2 * i + 1] = t.y;
  }
}

template <int D> struct DecodeTile {
  static constexpr int kThreads = 128;
  static constexpr int LPT = D / 8;               // lanes per token row (one 16-byte chunk each)
  static constexpr int GPW = 32 / LPT;            // lane groups (= tokens in flight) per warp
  static constexpr int NGRP = 4 * GPW;            // lane groups per CTA
  static constexpr int TT = 2 * NGRP;             // tokens per tile: 16 (D=128) or 32 (D=64)
  static constexpr int kTileHalves = TT * D;      // 2048 halves = 4 KB for both head dims
  static constexpr int kChunks = kTileHalves / 8; // 256 chunks of 16 B per K (or V) tile
};

template <int D, int G, int STAGES> __global__ void __launch_bounds__(128) paged_decode_kernel(const DecodeParams p) {
  using T = DecodeTile<D>;
  constexpr int LPT = T::LPT, GPW = T::GPW, NGRP = T::NGRP, TT = T::TT;
  static_assert(STAGES >= 2, "ring needs at least 2 stages");
  static_assert(4 * G * D * 4 <= STAGES * 2 * T::kTileHalves * 2, "merge buffer must fit in the ring");
  __shared__ __align__(16) __half ring[STAGES][2][T::kTileHalves]; // [stage][K|V][TT*D]
  __shared__ float red_ml[4][G][2]; // red_ml[w][j] := (m, l) of warp w for head j, cross-warp merge

  // kvh := kv-head, b := sequence, split := token range id
  const int kvh = blockIdx.x, b = blockIdx.y, split = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5; // lane := lane id, warp := warp id
  const int cl = lane % LPT;                                     // which 16-byte chunk of the row this lane owns
  const int grp = warp * GPW + lane / LPT;                       // lane group id within the CTA

  const int len = p.seq_lens[b];             // len := tokens in sequence b
  const int t0 = split * p.tokens_per_split; // [t0, t1) := token range of this CTA
  const int t1 = min(len, t0 + p.tokens_per_split);
  const int ntiles = t1 > t0 ? cdiv(t1 - t0, TT) : 0;      // ntiles := TT-token tiles in [t0, t1)
  const int* bt = p.block_table + (size_t)b * p.max_pages; // bt[i] := page id of the i-th page of sequence b
  // page_stride := halves per page, head_off := offset of kv-head kvh inside a page
  const size_t page_stride = (size_t)p.Hkv * p.page_size * D, head_off = (size_t)kvh * p.page_size * D;

  // q for the G heads of this group, this lane's 8 elements, pre-scaled so scores come out in log2 units.
  float q[G][8]; // q[j][e] := q[head kvh*G + j][8*cl + e] * scale_log2
  #pragma unroll
  for (int j = 0; j < G; ++j) {
    const uint4 u = *reinterpret_cast<const uint4*>(p.q + ((size_t)b * p.Hq + kvh * G + j) * D + cl * 8);
    unpack8(u, q[j]);
    #pragma unroll
    for (int e = 0; e < 8; ++e) q[j][e] *= p.scale_log2;
  }

  // Issue the cp.asyncs of tile `it` into ring stage `st`: 2 K chunks + 2 V chunks per thread.
  auto load_tile = [&](int it, int st) {
    const int tb = t0 + it * TT; // tb := first token of tile `it`
    #pragma unroll
    for (int r = 0; r < T::kChunks / 128; ++r) {
      // c := chunk id, row := token in tile, col := 16 B chunk in row, t := global token
      const int c = tid + r * 128, row = c / LPT, col = c % LPT, t = tb + row;
      const bool valid = t < t1; // valid := token exists (else zero-fill)
      size_t off = 0;            // off := element offset of the chunk in the K / V pool
      if (valid) off = (size_t)bt[t / p.page_size] * page_stride + head_off + (size_t)(t % p.page_size) * D + col * 8;
      cp_async16_zfill(&ring[st][0][row * D + col * 8], p.k_pool + off, valid);
      cp_async16_zfill(&ring[st][1][row * D + col * 8], p.v_pool + off, valid);
    }
  };

  float m[G], l[G], acc[G][8]; // per lane group and head j: running max, running sum, unnormalised o[8*cl .. +7]
  #pragma unroll
  for (int j = 0; j < G; ++j) {
    m[j] = -INFINITY;
    l[j] = 0.f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) acc[j][e] = 0.f;
  }

  #pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < ntiles) load_tile(s, s);
    cp_async_commit();
  }

  for (int it = 0; it < ntiles; ++it) {
    cp_async_wait<STAGES - 2>();
    __syncthreads(); // tile `it` visible to all; stage (it-1)%STAGES free again
    {
      const int nx = it + STAGES - 1;
      if (nx < ntiles) load_tile(nx, nx % STAGES);
      cp_async_commit();
    }
    const int st = it % STAGES, tb = t0 + it * TT; // st := ring stage of tile `it`, tb := its first token

    float sc[2][G]; // sc[s][j] := score of my s-th token for head j (log2 units, -inf if past t1)
    float v[2][8];  // v[s] := my 8 V elements of my s-th token
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
      const int row = s * NGRP + grp; // row := token of this lane group in the tile (2 per tile)
      float kf[8];                    // kf := my 8 K elements of that token
      unpack8(*reinterpret_cast<const uint4*>(&ring[st][0][row * D + cl * 8]), kf);
      unpack8(*reinterpret_cast<const uint4*>(&ring[st][1][row * D + cl * 8]), v[s]);
      #pragma unroll
      for (int j = 0; j < G; ++j) {
        float d = 0.f; // d := partial dot product q[j] . k over my 8 elements, then over the whole row
        #pragma unroll
        for (int e = 0; e < 8; ++e) d = fmaf(q[j][e], kf[e], d);
        #pragma unroll
        for (int o = LPT / 2; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        sc[s][j] = (tb + row < t1) ? d : -INFINITY;
      }
    }
    #pragma unroll
    for (int j = 0; j < G; ++j) {
      const float mn = fmaxf(m[j], fmaxf(sc[0][j], sc[1][j])); // mn := new running max
      if (mn == -INFINITY) continue;                           // nothing valid seen yet by this group
      // alpha := rescale of old l/acc, p0/p1 := softmax weights of the 2 tokens
      const float alpha = ex2f(m[j] - mn), p0 = ex2f(sc[0][j] - mn), p1 = ex2f(sc[1][j] - mn);
      m[j] = mn;
      l[j] = l[j] * alpha + p0 + p1;
      #pragma unroll
      for (int e = 0; e < 8; ++e) acc[j][e] = fmaf(acc[j][e], alpha, fmaf(p0, v[0][e], p1 * v[1][e]));
    }
  }
  cp_async_wait<0>();
  __syncthreads(); // ring is reused below as the cross-warp merge buffer

  // ---- merge the GPW lane groups of each warp (lanes with the same chunk index cl) ----
  #pragma unroll
  for (int j = 0; j < G; ++j) {
    float M = m[j]; // M := max over the GPW lane groups of this warp
    #pragma unroll
    for (int o = LPT; o < 32; o <<= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
    const float sf = (m[j] == -INFINITY) ? 0.f : ex2f(m[j] - M); // sf := rescale of this group to max M
    float ls = l[j] * sf;                                        // ls := warp-level sum of l
    #pragma unroll
    for (int o = LPT; o < 32; o <<= 1) ls += __shfl_xor_sync(0xffffffffu, ls, o);
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      float a = acc[j][e] * sf;
      #pragma unroll
      for (int o = LPT; o < 32; o <<= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
      acc[j][e] = a;
    }
    m[j] = M;
    l[j] = ls;
  }
  float* red_acc = reinterpret_cast<float*>(&ring[0][0][0]); // [4 warps][G][D]
  if (lane < LPT) {
    #pragma unroll
    for (int j = 0; j < G; ++j) {
      float* dst = red_acc + ((size_t)warp * G + j) * D + cl * 8; // dst := red_acc[warp][j][8*cl]
      *reinterpret_cast<float4*>(dst) = make_float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
      *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[j][4], acc[j][5], acc[j][6], acc[j][7]);
      if (lane == 0) {
        red_ml[warp][j][0] = m[j];
        red_ml[warp][j][1] = l[j];
      }
    }
  }
  __syncthreads();

  // ---- merge the 4 warps and write either the final output (v1) or this split's partial (v2) ----
  for (int idx = tid; idx < G * D; idx += 128) {
    const int j = idx / D, d = idx % D, hq = kvh * G + j; // j := head in group, d := output element, hq := query head
    float M = -INFINITY;
    #pragma unroll
    for (int w = 0; w < 4; ++w) M = fmaxf(M, red_ml[w][j][0]);
    float L = 0.f, A = 0.f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float mw = red_ml[w][j][0];
      const float sf = (mw == -INFINITY) ? 0.f : ex2f(mw - M);
      L += red_ml[w][j][1] * sf;
      A += red_acc[((size_t)w * G + j) * D + d] * sf;
    }
    const size_t row = (size_t)b * p.Hq + hq; // row := (b, hq) row of o / of the partials
    if (p.num_splits == 1) {
      p.o[row * D + d] = __float2half(L > 0.f ? A / L : 0.f);
    } else {
      const size_t pr = row * p.num_splits + split; // pr := partial slot of (b, hq, split)
      p.part_acc[pr * D + d] = A;
      if (d == 0) {
        p.part_ml[pr * 2] = M;
        p.part_ml[pr * 2 + 1] = L;
      }
    }
  }
}

// Log-sum-exp combine of the split partials: o = sum_s 2^(m_s - M) acc_s / sum_s 2^(m_s - M) l_s.
// One CTA per (head, batch), one thread per output element.
template <int D> __global__ void __launch_bounds__(D) decode_combine_kernel(const DecodeParams p) {
  const int hq = blockIdx.x, b = blockIdx.y, d = threadIdx.x, S = p.num_splits; // S := number of splits to merge
  const size_t row = (size_t)b * p.Hq + hq;
  const float* ml = p.part_ml + row * S * 2;           // ml[2s], ml[2s+1] := (m, l) of split s
  float M = -INFINITY;                                 // M := max over the 4 warps
  for (int s = 0; s < S; ++s) M = fmaxf(M, ml[2 * s]); // M := max over splits
  float L = 0.f, A = 0.f;                              // L := merged denominator, A := merged numerator of o[d]
  for (int s = 0; s < S; ++s) {
    const float ms = ml[2 * s];
    if (ms == -INFINITY) continue; // empty split (beyond this sequence's length)
    const float sf = ex2f(ms - M);
    L += ml[2 * s + 1] * sf;
    A += p.part_acc[(row * S + s) * D + d] * sf;
  }
  p.o[row * D + d] = __float2half(L > 0.f ? A / L : 0.f);
}

// =====================================================================================================================
// v3: the same decode step on Tensor Cores. Why: at G = 4..8 the CUDA-core kernel above spends ~64 FFMA + 8 butterfly
// reductions per lane per 16 bytes of K (and 64 FFMA per 16 bytes of V); on this power-capped part (SM clock often
// 1.2-1.9 GHz) that instruction stream, not DRAM, becomes the limit (ncu: DRAM 45 % busy, warps stalled on `wait` /
// `short_scoreboard`, not on memory). Here the G query heads of a group are the M dimension of mma.m16n8k16 (padded
// to 16 rows: half of the MMA is wasted at G = 8, which is irrelevant because the tensor pipe is nearly idle anyway):
//   * Q (16 x D, rows >= G are zero) is loaded once straight into A-fragment registers.
//   * Tile = 64 tokens, warp w owns tokens 16w..16w+15 of each tile:
//       S[16 x 16] = Q · K_w^T       K tile [token][d] is "col" for the B operand -> ldmatrix.x4 (no .trans)
//       online softmax on the S accumulators (row max over a quad, 2 shuffles)
//       O[16 x D] += P · V_w         P repacked from the S accumulators into an A fragment (no smem round trip),
//                                     V [token][d] = [k][n] -> ldmatrix.x4.trans     (same trick as flash_attn.cuh)
//   * K/V tiles go through a cp.async ring (2 stages at D = 128: 2 x 32 KB; 3 at D = 64) with the 16-byte-chunk XOR
//     swizzle  phys_chunk = chunk ^ (row & 7)  on every destination, so each ldmatrix phase hits 8 distinct banks groups.
//   * The 4 warps' (m, l, O) are merged in shared memory and written either as the final output or as a split partial,
//     in exactly the format of the CUDA-core kernel, so the split heuristic and decode_combine_kernel are shared.
// =====================================================================================================================
template <int D> struct DecodeTcTile {
  static constexpr int TT = 64; // tokens per tile, 16 per warp
  static constexpr int STAGES = D == 128 ? 2 : 3;
  static constexpr int CPR = D / 8;                                             // 16-byte chunks per row
  static constexpr size_t kSmem = (size_t)STAGES * 2 * TT * D * sizeof(__half); // kSmem := K + V ring bytes
};
__device__ __forceinline__ int swz(int row, int chunk) { return chunk ^ (row & 7); }

template <int D, int G> __global__ void __launch_bounds__(128) paged_decode_tc_kernel(const DecodeParams p) {
  using T = DecodeTcTile<D>;
  // KT := k16 steps over D, NT := n8 tiles of O
  constexpr int TT = T::TT, STAGES = T::STAGES, CPR = T::CPR, KT = D / 16, NT = D / 8;
  static_assert(G <= 16, "G heads must fit the 16 MMA rows");
  extern __shared__ __align__(16) __half smem[]; // [STAGES][K|V][TT][D], swizzled 16-byte chunks
  __shared__ float red_ml[4][16][2];             // red_ml[w][row] := (m, l) of warp w for MMA row (= head) row

  const int kvh = blockIdx.x, b = blockIdx.y, split = blockIdx.z;
  // g := accumulator row (and g+8), t4 := accumulator column pair 2*t4, 2*t4+1
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t4 = lane & 3;
  const int len = p.seq_lens[b];
  const int t0 = split * p.tokens_per_split;
  const int t1 = min(len, t0 + p.tokens_per_split);
  const int ntiles = t1 > t0 ? cdiv(t1 - t0, TT) : 0;
  const int* bt = p.block_table + (size_t)b * p.max_pages;
  const size_t page_stride = (size_t)p.Hkv * p.page_size * D, head_off = (size_t)kvh * p.page_size * D;
  auto kbuf = [&](int st) { return smem + (size_t)st * 2 * TT * D; };          // kbuf(st) := K tile of stage st
  auto vbuf = [&](int st) { return smem + (size_t)st * 2 * TT * D + TT * D; }; // vbuf(st) := V tile of stage st

  // Q -> A fragments (unscaled FP16: scaling here would add a second rounding; scores are scaled in FP32 instead).
  // a0: (row g, k 2t..2t+1), a1: row g+8, a2: k+8, a3: row g+8, k+8. Rows >= G are zero padding.
  uint32_t qa[KT][4]; // qa[kk] := A fragment of Q for k16 step kk
  {
    const __half* qb = p.q + ((size_t)b * p.Hq + kvh * G) * D; // qb := q of the first head of this group
    auto ld = [&](int row, int col) -> uint32_t {
      return row < G ? *reinterpret_cast<const uint32_t*>(qb + (size_t)row * D + col) : 0u;
    };
    #pragma unroll
    for (int kk = 0; kk < KT; ++kk) {
      qa[kk][0] = ld(g, kk * 16 + 2 * t4);
      qa[kk][1] = ld(g + 8, kk * 16 + 2 * t4);
      qa[kk][2] = ld(g, kk * 16 + 8 + 2 * t4);
      qa[kk][3] = ld(g + 8, kk * 16 + 8 + 2 * t4);
    }
  }

  auto load_tile = [&](int it, int st) {
    const int tb = t0 + it * TT;
    __half* kd = kbuf(st);
    __half* vd = vbuf(st);
    #pragma unroll
    for (int r = 0; r < TT * CPR / 128; ++r) {
      // c := chunk id, row := token in tile, col := 16 B chunk in row, t := global token
      const int c = tid + r * 128, row = c / CPR, col = c % CPR, t = tb + row;
      const bool valid = t < t1;
      size_t off = 0;
      if (valid) off = (size_t)bt[t / p.page_size] * page_stride + head_off + (size_t)(t % p.page_size) * D + col * 8;
      const int dst = row * D + swz(row, col) * 8; // dst := swizzled smem offset (halves)
      cp_async16_zfill(kd + dst, p.k_pool + off, valid);
      cp_async16_zfill(vd + dst, p.v_pool + off, valid);
    }
  };

  float o[NT][4]; // o[n][0..3] := unnormalised O, n8 tile n of D, rows g / g+8
  #pragma unroll
  for (int n = 0; n < NT; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f; // rows g and g+8 (per-thread partial sums)

  #pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < ntiles) load_tile(s, s);
    cp_async_commit();
  }

  for (int it = 0; it < ntiles; ++it) {
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    {
      const int nx = it + STAGES - 1;
      if (nx < ntiles) load_tile(nx, nx % STAGES);
      cp_async_commit();
    }
    const int st = it % STAGES;
    const __half* ks = kbuf(st) + (size_t)warp * 16 * D; // this warp's 16 token rows
    const __half* vs = vbuf(st) + (size_t)warp * 16 * D;
    const int rbase = warp * 16;           // row index inside the tile (swizzle key)
    const int tok0 = t0 + it * TT + rbase; // tok0 := global token of this warp's first row
    if (tok0 >= t1) continue;              // whole warp slice past the end (no barrier below)

    // ---- S = Q K^T : two n8 tiles (tokens 0-7, 8-15) ----
    float s[2][4] = {}; // s[n] := scores of tokens 8n..8n+7 of this warp's slice
    #pragma unroll
    for (int kk = 0; kk < KT; ++kk) {
      // q := ldmatrix matrix, row := token row, chunk := d chunk this lane addresses
      const int q = lane >> 3, row = 8 * (q >> 1) + (lane & 7), chunk = 2 * kk + (q & 1);
      uint32_t r0, r1, r2, r3;
      ldmatrix_x4(r0, r1, r2, r3, ks + row * D + swz(rbase + row, chunk) * 8);
      const uint32_t b0[2] = {r0, r1}, b1[2] = {r2, r3};
      mma_m16n8k16_f16(s[0], qa[kk], b0);
      mma_m16n8k16_f16(s[1], qa[kk], b1);
    }
    // ---- scale to log2 units, mask, online softmax; c0,c1: row g, tokens n*8+2t+{0,1}; c2,c3: row g+8 ----
    #pragma unroll
    for (int n = 0; n < 2; ++n)
      #pragma unroll
      for (int e = 0; e < 4; ++e)
        s[n][e] = (tok0 + n * 8 + 2 * t4 + (e & 1) >= t1) ? -INFINITY : s[n][e] * p.scale_log2;
    float mx0 = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1])); // mx0 / mx1 := tile max of row g / g+8
    float mx1 = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
    #pragma unroll
    for (int o2 = 1; o2 < 4; o2 <<= 1) {
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o2));
    }
    const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1); // finite: tok0 < t1, so >= 1 valid token
    const float al0 = ex2f(m0 - mn0), al1 = ex2f(m1 - mn1); // al0 / al1 := rescale of old O and l
    m0 = mn0;
    m1 = mn1;
    float pr[2][4]; // pr := P = 2^(s - m), same layout as s
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
      pr[n][0] = ex2f(s[n][0] - mn0);
      pr[n][1] = ex2f(s[n][1] - mn0);
      pr[n][2] = ex2f(s[n][2] - mn1);
      pr[n][3] = ex2f(s[n][3] - mn1);
    }
    l0 = l0 * al0 + pr[0][0] + pr[0][1] + pr[1][0] + pr[1][1];
    l1 = l1 * al1 + pr[0][2] + pr[0][3] + pr[1][2] + pr[1][3];
    #pragma unroll
    for (int n = 0; n < NT; ++n) {
      o[n][0] *= al0;
      o[n][1] *= al0;
      o[n][2] *= al1;
      o[n][3] *= al1;
    }
    // ---- O += P V : P as the A operand (k = 16 tokens) ----
    const uint32_t pa[4] = {pack_h2(pr[0][0], pr[0][1]), pack_h2(pr[0][2], pr[0][3]), pack_h2(pr[1][0], pr[1][1]),
                            pack_h2(pr[1][2], pr[1][3])};
    #pragma unroll
    for (int dd = 0; dd < D / 16; ++dd) {
      // q := ldmatrix matrix, row := token row, chunk := d chunk this lane addresses
      const int q = lane >> 3, row = 8 * (q & 1) + (lane & 7), chunk = 2 * dd + (q >> 1);
      uint32_t r0, r1, r2, r3;
      ldmatrix_x4_trans(r0, r1, r2, r3, vs + row * D + swz(rbase + row, chunk) * 8);
      const uint32_t b0[2] = {r0, r1}, b1[2] = {r2, r3};
      mma_m16n8k16_f16(o[2 * dd], pa, b0);
      mma_m16n8k16_f16(o[2 * dd + 1], pa, b1);
    }
  }
  cp_async_wait<0>();
  __syncthreads();

  // ---- merge the 4 warps. Row sums are per-thread partials: finish them over the quad first. ----
  #pragma unroll
  for (int o2 = 1; o2 < 4; o2 <<= 1) {
    l0 += __shfl_xor_sync(0xffffffffu, l0, o2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, o2);
  }
  float* red_o = reinterpret_cast<float*>(smem); // [4 warps][16 rows][D]
  if (g < G) {
    #pragma unroll
    for (int n = 0; n < NT; ++n)
      *reinterpret_cast<float2*>(red_o + ((size_t)warp * 16 + g) * D + n * 8 + 2 * t4) = make_float2(o[n][0], o[n][1]);
    if (t4 == 0) {
      red_ml[warp][g][0] = m0;
      red_ml[warp][g][1] = l0;
    }
  }
  if (g + 8 < G) {
    #pragma unroll
    for (int n = 0; n < NT; ++n)
      *reinterpret_cast<float2*>(red_o + ((size_t)warp * 16 + g + 8) * D + n * 8 + 2 * t4) =
          make_float2(o[n][2], o[n][3]);
    if (t4 == 0) {
      red_ml[warp][g + 8][0] = m1;
      red_ml[warp][g + 8][1] = l1;
    }
  }
  __syncthreads();
  for (int idx = tid; idx < G * D; idx += 128) {
    const int j = idx / D, d = idx % D, hq = kvh * G + j; // j := head in group, d := output element, hq := query head
    float M = -INFINITY;
    #pragma unroll
    for (int w = 0; w < 4; ++w) M = fmaxf(M, red_ml[w][j][0]);
    float L = 0.f, A = 0.f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float mw = red_ml[w][j][0];
      const float sf = (mw == -INFINITY) ? 0.f : ex2f(mw - M);
      L += red_ml[w][j][1] * sf;
      A += red_o[((size_t)w * 16 + j) * D + d] * sf;
    }
    const size_t row = (size_t)b * p.Hq + hq;
    if (p.num_splits == 1) {
      p.o[row * D + d] = __float2half(L > 0.f ? A / L : 0.f);
    } else {
      const size_t pr2 = row * p.num_splits + split; // pr2 := partial slot of (b, hq, split)
      p.part_acc[pr2 * D + d] = A;
      if (d == 0) {
        p.part_ml[pr2 * 2] = M;
        p.part_ml[pr2 * 2 + 1] = L;
      }
    }
  }
}

constexpr int kDecodeStages = 4;
// Always opt in: at D = 64 the dynamic buffer is exactly 48 KB, and with the static red_ml array the total exceeds the
// default 48 KB limit (opt_in_smem() only opts in strictly above 48 KB of *dynamic* memory).
template <int D, int G> inline bool tc_smem_opt_in() {
  CUDA_CHECK(cudaFuncSetAttribute(paged_decode_tc_kernel<D, G>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  (int)DecodeTcTile<D>::kSmem));
  return true;
}
inline int decode_tile_tokens(int D, bool tc) {
  return tc ? DecodeTcTile<128>::TT : (D == 64 ? DecodeTile<64>::TT : DecodeTile<128>::TT);
}

template <int D, int G> inline int decode_ctas_per_sm(bool tc) {
  int n = 0;
  if (tc) {
    tc_smem_opt_in<D, G>();
    CUDA_CHECK(
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, paged_decode_tc_kernel<D, G>, 128, DecodeTcTile<D>::kSmem));
  } else {
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, paged_decode_kernel<D, G, kDecodeStages>, 128, 0));
  }
  return n;
}

// Split heuristic (v2/v3): wave quantisation. With n = B*Hkv*splits equal CTAs and `wave` = SMs x CTAs/SM resident
// slots, the machine is busy for ceil(n/wave) waves, of which n/(ceil(n/wave)*wave) is useful ("wave efficiency").
// Measured on this GPU (results/decode_splits.csv, bench/run_decode_splits.py: v2, B=1, Hkv=8, D=128, ctx=32768, 3 CTAs/SM ->
// wave = 78): 8 CTAs 88 GB/s, 16 -> 151, 32-72 -> 256-263 (plateau), 80 CTAs = one wave + a 2-CTA tail -> 215, back to
// ~260 from 112 CTAs. The heuristic picks 9 splits = 72 CTAs (263 GB/s). We pick the smallest split count whose efficiency is >= 0.85 x the best one (fewer
// splits = less partial-output traffic); the same idea as FlashAttention-2's num_splits heuristic. A split never gets
// fewer than kMinSplitTokens tokens, so the partial write + combine stay negligible next to the K/V stream.
constexpr int kMinSplitTokens = 256;
inline int decode_auto_splits(int B, int Hkv, int max_len, int num_sms, int ctas_per_sm) {
  const int base = B * Hkv, wave = num_sms * ctas_per_sm; // base := CTAs per split, wave := resident CTA slots
  const int smax = std::max(1, std::min(128, cdiv(max_len, kMinSplitTokens))); // smax := largest split count tried
  auto eff = [&](int s) { // eff(s) := wave efficiency with s splits
    const double n = (double)base * s;
    return n / (std::ceil(n / wave) * wave);
  };
  double best = 0; // best := best efficiency over all s
  for (int s = 1; s <= smax; ++s) best = std::max(best, eff(s));
  for (int s = 1; s <= smax; ++s)
    if (eff(s) >= 0.85 * best) return s;
  return 1;
}
// Fill num_splits / tokens_per_split for a requested split count (rounded so every split is a whole number of tiles).
inline void decode_set_splits(DecodeParams& p, int D, bool tc, int max_len, int splits) {
  const int TT = decode_tile_tokens(D, tc); // TT := tokens per tile of the chosen kernel
  p.tokens_per_split = cdiv(cdiv(std::max(max_len, 1), splits), TT) * TT;
  p.num_splits = std::max(1, cdiv(std::max(max_len, 1), p.tokens_per_split));
}
inline size_t decode_workspace_floats(int B, int Hq, int splits, int D) { return (size_t)B * Hq * splits * (D + 2); }

template <int D, int G, bool TC> inline void launch_paged_decode_t(const DecodeParams& p, cudaStream_t s) {
  dim3 grid(p.Hkv, p.B, p.num_splits); // grid := (kv-heads, sequences, splits)
  if constexpr (TC) {
    constexpr size_t smem = DecodeTcTile<D>::kSmem;
    static const bool ok = tc_smem_opt_in<D, G>();
    (void)ok;
    paged_decode_tc_kernel<D, G><<<grid, 128, smem, s>>>(p);
  } else {
    paged_decode_kernel<D, G, kDecodeStages><<<grid, 128, 0, s>>>(p);
  }
  if (p.num_splits > 1) decode_combine_kernel<D><<<dim3(p.Hq, p.B), D, 0, s>>>(p);
}

// tc = false: CUDA-core kernel (v1 when num_splits == 1, v2 otherwise); tc = true: Tensor Core kernel (v3).
inline void launch_paged_decode(const DecodeParams& p, int D, bool tc = false, cudaStream_t s = 0) {
  const int G = p.Hq / p.Hkv; // G := query heads per kv-head (GQA group size)
#define PD_CASE(DD)                                                                                                    \
  switch (G) {                                                                                                         \
    case 1: tc ? launch_paged_decode_t<DD, 1, true>(p, s) : launch_paged_decode_t<DD, 1, false>(p, s); break;          \
    case 2: tc ? launch_paged_decode_t<DD, 2, true>(p, s) : launch_paged_decode_t<DD, 2, false>(p, s); break;          \
    case 4: tc ? launch_paged_decode_t<DD, 4, true>(p, s) : launch_paged_decode_t<DD, 4, false>(p, s); break;          \
    case 8: tc ? launch_paged_decode_t<DD, 8, true>(p, s) : launch_paged_decode_t<DD, 8, false>(p, s); break;          \
    default: fprintf(stderr, "paged_decode: G=%d unsupported (1,2,4,8)\n", G); exit(2);                                \
  }
  if (D == 64) {
    PD_CASE(64)
  } else if (D == 128) {
    PD_CASE(128)
  } else {
    fprintf(stderr, "paged_decode: D=%d unsupported (64 or 128)\n", D);
    exit(2);
  }
#undef PD_CASE
  CUDA_CHECK(cudaGetLastError());
}

inline int decode_ctas_per_sm(int D, int G, bool tc) {
#define PD_OCC(DD)                                                                                                     \
  switch (G) {                                                                                                         \
    case 1: return decode_ctas_per_sm<DD, 1>(tc);                                                                      \
    case 2: return decode_ctas_per_sm<DD, 2>(tc);                                                                      \
    case 4: return decode_ctas_per_sm<DD, 4>(tc);                                                                      \
    default: return decode_ctas_per_sm<DD, 8>(tc);                                                                     \
  }
  if (D == 64) {
    PD_OCC(64)
  } else {
    PD_OCC(128)
  }
#undef PD_OCC
}
