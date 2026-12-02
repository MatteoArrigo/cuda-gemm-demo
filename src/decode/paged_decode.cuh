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
  const __half* q;            // [B, Hq, D]
  __half* o;                  // [B, Hq, D]
  const __half* k_pool;       // [num_pages, Hkv, page_size, D]
  const __half* v_pool;
  const int* block_table;     // [B, max_pages]
  const int* seq_lens;        // [B]
  int B, Hq, Hkv, page_size, max_pages;
  float scale_log2;           // log2(e) / sqrt(D)
  int num_splits;             // 1 = v1 (direct output); >1 = v2 (partials + combine)
  int tokens_per_split;       // multiple of the tile size; split s covers [s*tps, (s+1)*tps)
  float* part_acc;            // [B, Hq, num_splits, D]  unnormalised partial outputs (only if num_splits > 1)
  float* part_ml;             // [B, Hq, num_splits, 2]  (m in log2 units, l)
};

__device__ __forceinline__ float ex2f(float x) {             // 2^x via ex2.approx; 2^-inf = 0
  float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
}
__device__ __forceinline__ void unpack8(const uint4& u, float (&f)[8]) {
  const __half2* h = reinterpret_cast<const __half2*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) { float2 t = __half22float2(h[i]); f[2 * i] = t.x; f[2 * i + 1] = t.y; }
}

template <int D> struct DecodeTile {
  static constexpr int kThreads = 128;
  static constexpr int LPT = D / 8;                 // lanes per token row (one 16-byte chunk each)
  static constexpr int GPW = 32 / LPT;              // lane groups (= tokens in flight) per warp
  static constexpr int NGRP = 4 * GPW;              // lane groups per CTA
  static constexpr int TT = 2 * NGRP;               // tokens per tile: 16 (D=128) or 32 (D=64)
  static constexpr int kTileHalves = TT * D;        // 2048 halves = 4 KB for both head dims
  static constexpr int kChunks = kTileHalves / 8;   // 256 chunks of 16 B per K (or V) tile
};

template <int D, int G, int STAGES>
__global__ void __launch_bounds__(128) paged_decode_kernel(const DecodeParams p) {
  using T = DecodeTile<D>;
  constexpr int LPT = T::LPT, GPW = T::GPW, NGRP = T::NGRP, TT = T::TT;
  static_assert(STAGES >= 2, "ring needs at least 2 stages");
  static_assert(4 * G * D * 4 <= STAGES * 2 * T::kTileHalves * 2, "merge buffer must fit in the ring");
  __shared__ __align__(16) __half ring[STAGES][2][T::kTileHalves];     // [stage][K|V][TT*D]
  __shared__ float red_ml[4][G][2];

  const int kvh = blockIdx.x, b = blockIdx.y, split = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int cl = lane % LPT;                        // which 16-byte chunk of the row this lane owns
  const int grp = warp * GPW + lane / LPT;          // lane group id within the CTA

  const int len = p.seq_lens[b];
  const int t0 = split * p.tokens_per_split;
  const int t1 = min(len, t0 + p.tokens_per_split);
  const int ntiles = t1 > t0 ? cdiv(t1 - t0, TT) : 0;
  const int* bt = p.block_table + (size_t)b * p.max_pages;
  const size_t page_stride = (size_t)p.Hkv * p.page_size * D, head_off = (size_t)kvh * p.page_size * D;

  // q for the G heads of this group, this lane's 8 elements, pre-scaled so scores come out in log2 units.
  float q[G][8];
#pragma unroll
  for (int j = 0; j < G; ++j) {
    const uint4 u = *reinterpret_cast<const uint4*>(p.q + ((size_t)b * p.Hq + kvh * G + j) * D + cl * 8);
    unpack8(u, q[j]);
#pragma unroll
    for (int e = 0; e < 8; ++e) q[j][e] *= p.scale_log2;
  }

  // Issue the cp.asyncs of tile `it` into ring stage `st`: 2 K chunks + 2 V chunks per thread.
  auto load_tile = [&](int it, int st) {
    const int tb = t0 + it * TT;
#pragma unroll
    for (int r = 0; r < T::kChunks / 128; ++r) {
      const int c = tid + r * 128, row = c / LPT, col = c % LPT, t = tb + row;
      const bool valid = t < t1;
      size_t off = 0;
      if (valid) off = (size_t)bt[t / p.page_size] * page_stride + head_off + (size_t)(t % p.page_size) * D + col * 8;
      cp_async16_zfill(&ring[st][0][row * D + col * 8], p.k_pool + off, valid);
      cp_async16_zfill(&ring[st][1][row * D + col * 8], p.v_pool + off, valid);
    }
  };

  float m[G], l[G], acc[G][8];
#pragma unroll
  for (int j = 0; j < G; ++j) {
    m[j] = -INFINITY; l[j] = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[j][e] = 0.f;
  }

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) { if (s < ntiles) load_tile(s, s); cp_async_commit(); }

  for (int it = 0; it < ntiles; ++it) {
    cp_async_wait<STAGES - 2>();
    __syncthreads();                                // tile `it` visible to all; stage (it-1)%STAGES free again
    { const int nx = it + STAGES - 1; if (nx < ntiles) load_tile(nx, nx % STAGES); cp_async_commit(); }
    const int st = it % STAGES, tb = t0 + it * TT;

    float sc[2][G];
    float v[2][8];
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      const int row = s * NGRP + grp;
      float kf[8];
      unpack8(*reinterpret_cast<const uint4*>(&ring[st][0][row * D + cl * 8]), kf);
      unpack8(*reinterpret_cast<const uint4*>(&ring[st][1][row * D + cl * 8]), v[s]);
#pragma unroll
      for (int j = 0; j < G; ++j) {
        float d = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) d = fmaf(q[j][e], kf[e], d);
#pragma unroll
        for (int o = LPT / 2; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        sc[s][j] = (tb + row < t1) ? d : -INFINITY;
      }
    }
#pragma unroll
    for (int j = 0; j < G; ++j) {
      const float mn = fmaxf(m[j], fmaxf(sc[0][j], sc[1][j]));
      if (mn == -INFINITY) continue;                // nothing valid seen yet by this group
      const float alpha = ex2f(m[j] - mn), p0 = ex2f(sc[0][j] - mn), p1 = ex2f(sc[1][j] - mn);
      m[j] = mn;
      l[j] = l[j] * alpha + p0 + p1;
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[j][e] = fmaf(acc[j][e], alpha, fmaf(p0, v[0][e], p1 * v[1][e]));
    }
  }
  cp_async_wait<0>();
  __syncthreads();                                  // ring is reused below as the cross-warp merge buffer

  // ---- merge the GPW lane groups of each warp (lanes with the same chunk index cl) ----
#pragma unroll
  for (int j = 0; j < G; ++j) {
    float M = m[j];
#pragma unroll
    for (int o = LPT; o < 32; o <<= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
    const float sf = (m[j] == -INFINITY) ? 0.f : ex2f(m[j] - M);
    float ls = l[j] * sf;
#pragma unroll
    for (int o = LPT; o < 32; o <<= 1) ls += __shfl_xor_sync(0xffffffffu, ls, o);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      float a = acc[j][e] * sf;
#pragma unroll
      for (int o = LPT; o < 32; o <<= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
      acc[j][e] = a;
    }
    m[j] = M; l[j] = ls;
  }
  float* red_acc = reinterpret_cast<float*>(&ring[0][0][0]);          // [4 warps][G][D]
  if (lane < LPT) {
#pragma unroll
    for (int j = 0; j < G; ++j) {
      float* dst = red_acc + ((size_t)warp * G + j) * D + cl * 8;
      *reinterpret_cast<float4*>(dst) = make_float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
      *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[j][4], acc[j][5], acc[j][6], acc[j][7]);
      if (lane == 0) { red_ml[warp][j][0] = m[j]; red_ml[warp][j][1] = l[j]; }
    }
  }
  __syncthreads();

  // ---- merge the 4 warps and write either the final output (v1) or this split's partial (v2) ----
  for (int idx = tid; idx < G * D; idx += 128) {
    const int j = idx / D, d = idx % D, hq = kvh * G + j;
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
    const size_t row = (size_t)b * p.Hq + hq;
    if (p.num_splits == 1) {
      p.o[row * D + d] = __float2half(L > 0.f ? A / L : 0.f);
    } else {
      const size_t pr = row * p.num_splits + split;
      p.part_acc[pr * D + d] = A;
      if (d == 0) { p.part_ml[pr * 2] = M; p.part_ml[pr * 2 + 1] = L; }
    }
  }
}

// Log-sum-exp combine of the split partials: o = sum_s 2^(m_s - M) acc_s / sum_s 2^(m_s - M) l_s.
// One CTA per (head, batch), one thread per output element.
template <int D>
__global__ void __launch_bounds__(D) decode_combine_kernel(const DecodeParams p) {
  const int hq = blockIdx.x, b = blockIdx.y, d = threadIdx.x, S = p.num_splits;
  const size_t row = (size_t)b * p.Hq + hq;
  const float* ml = p.part_ml + row * S * 2;
  float M = -INFINITY;
  for (int s = 0; s < S; ++s) M = fmaxf(M, ml[2 * s]);
  float L = 0.f, A = 0.f;
  for (int s = 0; s < S; ++s) {
    const float ms = ml[2 * s];
    if (ms == -INFINITY) continue;                  // empty split (beyond this sequence's length)
    const float sf = ex2f(ms - M);
    L += ml[2 * s + 1] * sf;
    A += p.part_acc[(row * S + s) * D + d] * sf;
  }
  p.o[row * D + d] = __float2half(L > 0.f ? A / L : 0.f);
}

constexpr int kDecodeStages = 4;
inline int decode_tile_tokens(int D) { return D == 64 ? DecodeTile<64>::TT : DecodeTile<128>::TT; }

template <int D, int G>
inline int decode_ctas_per_sm() {
  int n = 0;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, paged_decode_kernel<D, G, kDecodeStages>, 128, 0));
  return n;
}

// Split heuristic (v2): the largest split count whose B*Hkv*splits CTAs still fit in ONE wave of resident CTAs
// (SMs x CTAs/SM). Rounding up instead (e.g. 80 CTAs for 78 slots) leaves a tiny second wave that costs a whole
// CTA's runtime; measured in docs/memory_bound.md. A split never gets fewer than kMinSplitTokens tokens, so the
// partial-output write + combine stay negligible next to the K/V stream.
constexpr int kMinSplitTokens = 256;
inline int decode_auto_splits(int B, int Hkv, int max_len, int num_sms, int ctas_per_sm) {
  const int base = B * Hkv, wave = num_sms * ctas_per_sm;
  int s = std::max(1, wave / base);
  s = std::min(s, std::max(1, cdiv(max_len, kMinSplitTokens)));
  return std::max(1, s);
}
// Fill num_splits / tokens_per_split for a requested split count (rounded so every split is a whole number of tiles).
inline void decode_set_splits(DecodeParams& p, int D, int max_len, int splits) {
  const int TT = decode_tile_tokens(D);
  p.tokens_per_split = cdiv(cdiv(std::max(max_len, 1), splits), TT) * TT;
  p.num_splits = std::max(1, cdiv(std::max(max_len, 1), p.tokens_per_split));
}
inline size_t decode_workspace_floats(int B, int Hq, int splits, int D) { return (size_t)B * Hq * splits * (D + 2); }

template <int D, int G>
inline void launch_paged_decode_t(const DecodeParams& p, cudaStream_t s) {
  dim3 grid(p.Hkv, p.B, p.num_splits);
  paged_decode_kernel<D, G, kDecodeStages><<<grid, 128, 0, s>>>(p);
  if (p.num_splits > 1) decode_combine_kernel<D><<<dim3(p.Hq, p.B), D, 0, s>>>(p);
}

inline void launch_paged_decode(const DecodeParams& p, int D, cudaStream_t s = 0) {
  const int G = p.Hq / p.Hkv;
#define PD_CASE(DD)                                                                  \
  switch (G) {                                                                       \
    case 1: launch_paged_decode_t<DD, 1>(p, s); break;                               \
    case 2: launch_paged_decode_t<DD, 2>(p, s); break;                               \
    case 4: launch_paged_decode_t<DD, 4>(p, s); break;                               \
    case 8: launch_paged_decode_t<DD, 8>(p, s); break;                               \
    default: fprintf(stderr, "paged_decode: G=%d unsupported (1,2,4,8)\n", G); exit(2); \
  }
  if (D == 64) { PD_CASE(64) } else if (D == 128) { PD_CASE(128) }
  else { fprintf(stderr, "paged_decode: D=%d unsupported (64 or 128)\n", D); exit(2); }
#undef PD_CASE
  CUDA_CHECK(cudaGetLastError());
}

inline int decode_ctas_per_sm(int D, int G) {
#define PD_OCC(DD) switch (G) { case 1: return decode_ctas_per_sm<DD, 1>(); case 2: return decode_ctas_per_sm<DD, 2>(); \
                                case 4: return decode_ctas_per_sm<DD, 4>(); default: return decode_ctas_per_sm<DD, 8>(); }
  if (D == 64) { PD_OCC(64) } else { PD_OCC(128) }
#undef PD_OCC
}
