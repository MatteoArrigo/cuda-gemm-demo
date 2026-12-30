// wq_gemv.cuh — weight-only quantised GEMV/skinny-GEMM for LLM decode:  Y[M x N] = X[M x K] · W[N x K]^T,
// FP16 activations, M (tokens) = 1..16, weights either
//   * W4A16: signed INT4, symmetric, one FP16 scale per (row, group of 128 k)  -> 0.5 B/weight + 1/64 B of scales
//   * W8A16: FP8 E4M3, one FP32 scale per output row ("per-channel")          -> 1 B/weight
// At M <= 16 every weight byte is used M times at most: arithmetic intensity is ~4M (INT4) or ~2M (FP8) FLOP/byte,
// below the ~220 FLOP/B ridge for all M here, so time ~ weight bytes / DRAM bandwidth and fewer bits = faster.
//
// ---- why Tensor Cores even at M = 1 -------------------------------------------------------------------------------
// A CUDA-core GEMV would spend ~6 instructions per weight (extract, convert, FFMA) per token: on this power-capped part
// that instruction stream, not DRAM, becomes the limit (measured on the decode kernels, docs/memory_bound.md). Here
//   Y^T [N x M] = W [N x K] · X^T [K x M]     with mma.m16n8k16:  A = 16 rows of W (dequantised in registers),
//                                                                 B = X^T (k16 x n8: up to 8 tokens per MMA, zero-padded)
// so one MMA consumes 256 weights; per lane that is 8 weights = 4 B (INT4) dequantised with ~11 integer/half2 ops.
//
// ---- pre-shuffled weight layout (done once, offline, by pack_w4 / pack_fp8 below) ----------------------------------
// The A fragment of m16n8k16 gives lane l (g = l/4, t = l%4) the elements
//   a0 = W[g][2t, 2t+1]   a1 = W[g+8][2t, 2t+1]   a2 = W[g][2t+8, 2t+9]   a3 = W[g+8][2t+8, 2t+9]    (16x16 tile)
// The packed buffer stores, for every 16-row tile and every K block, the 32 lanes' fragments contiguously, so ONE
// 128-bit load per lane = that lane's fragments for 4 consecutive k16 tiles (INT4) or 2 (FP8), and a warp's load is
// 512 contiguous bytes (perfectly coalesced, no shuffles, no shared memory):
//   INT4: uint32 index ((rt*(K/64) + kb)*32 + lane)*4 + i  holds k16 tile 4*kb+i; nibble j   = a_j.lo,
//                                                                                nibble j+4 = a_j.hi   (j = 0..3)
//         so  ((v >> 4j) & 0x000F000F) | 0x64006400  is the half2 {1024 + u_lo, 1024 + u_hi}   (FP16 "magic number":
//         0x6400 = 1024.0, and the 4-bit u lands in the low mantissa bits), and  (h - 1032) = u - 8 = q  exactly.
//         Then one hmul2 by the group scale: the dequantised weight is fp16(q * s), the kernel's exact contract.
//   FP8 : byte index ((rt*(K/32) + kb)*32 + lane)*16 + 8i + 2j + e  = element e of a_j in k16 tile 2*kb+i;
//         cvt.rn.f16x2.e4m3x2 turns each 16-bit pair into a_j exactly (every E4M3 value is an FP16 value).
// Scales: INT4 group scales are stored [K/128][N] (16 consecutive rows of one group = 32 contiguous bytes);
//         FP8 per-row scales [N] are applied in FP32 in the epilogue (exact: they do not depend on k).
//
// ---- work decomposition -------------------------------------------------------------------------------------------
// Block = 4 warps = one 16-row tile of W; warp w takes a quarter of K (split-K inside the block), keeps U = 4 independent
// 128-bit weight loads in flight per lane, and the 4 partial 16 x 8MT tiles are summed through shared memory.
// X fragments are read straight from global memory (X is at most 16 x 11008 halves = 352 KB, L2/L1-resident, and
// re-read by every block). Requirements: N % 16 == 0, K % 256 == 0 (INT4) or K % 128 == 0 (FP8), 1 <= M <= 16.
#pragma once
#include <cuda_fp8.h>

#include "common.cuh"
#include "ptx.cuh"

enum WqFormat { kW4G128 = 0, kFp8PerChannel = 1 };

__device__ __forceinline__ uint32_t hsub_hmul2(uint32_t h, uint32_t sub, uint32_t mul) {
  __half2 r = __hmul2(__hsub2(*reinterpret_cast<__half2*>(&h), *reinterpret_cast<__half2*>(&sub)),
                      *reinterpret_cast<__half2*>(&mul));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t fp8x2_to_half2(uint16_t v) { // sm_89+: exact E4M3 -> FP16 conversion of 2 values
  uint32_t r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
  return r;
}

template <int FMT, int MT>
__global__ void __launch_bounds__(128)
    wq_gemm_kernel(const uint4* __restrict__ w, const void* __restrict__ scales, const __half* __restrict__ x,
                   __half* __restrict__ y, int M, int N, int K) {
  constexpr int KPU = FMT == kW4G128 ? 64 : 32; // k covered by one 128-bit load per lane
  constexpr int U = 4;                          // independent 128-bit loads in flight per lane
  __shared__ float red[4][16][8 * MT];          // red[w][r][m] := warp w's partial of Y^T[row r of the tile][token m]
  // rt := 16-row tile of W, g := fragment row (and g+8), t4 := fragment column pair
  const int rt = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  // kq := K per warp, nU := loads per lane, k_begin := my first k
  const int kq = K / 4, nU = kq / KPU, k_begin = warp * kq;
  const uint4* wp = w + ((size_t)rt * (K / KPU) + (size_t)warp * nU) * 32 + lane; // wp := my first packed 16 B load

  float acc[MT][4] = {}; // acc[mt] := C fragment of Y^T for tokens mt*8 .. mt*8+7
  // B fragment of tokens m = mt*8 + g: b0 = X[m][k+2t, k+2t+1], b1 = X[m][k+2t+8, +9]; rows m >= M are zero.
  auto mma_tile = [&](const uint32_t (&a)[4], int k) {
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int m = mt * 8 + g; // m := token whose B fragment this lane loads
      uint32_t b[2] = {0u, 0u}; // b := X^T fragment (zero for padded tokens)
      if (m < M) {
        const __half* xr = x + (size_t)m * K + k + 2 * t4; // xr := X[m][k + 2t]
        b[0] = __ldg(reinterpret_cast<const unsigned int*>(xr));
        b[1] = __ldg(reinterpret_cast<const unsigned int*>(xr + 8));
      }
      mma_m16n8k16_f16(acc[mt], a, b);
    }
  };

  for (int u0 = 0; u0 < nU; u0 += U) {
    uint4 wv[U]; // wv[i] := i-th in-flight 16 B of packed weights
    #pragma unroll
    for (int i = 0; i < U; ++i)
      if (u0 + i < nU) wv[i] = __ldg(wp + (size_t)(u0 + i) * 32);
    #pragma unroll
    for (int i = 0; i < U; ++i) {
      if (u0 + i >= nU) break;
      const int k0 = k_begin + (u0 + i) * KPU;                        // k0 := first k covered by wv[i]
      const uint32_t words[4] = {wv[i].x, wv[i].y, wv[i].z, wv[i].w}; // words := wv[i] as 4 x 32 bits
      if constexpr (FMT == kW4G128) {
        // sc := scales of the 16 rows of this tile for group k0 / 128
        const __half* sc = reinterpret_cast<const __half*>(scales) + (size_t)(k0 / 128) * N + rt * 16;
        const __half s_lo = sc[g], s_hi = sc[g + 8]; // rows g and g+8 of this group
        // s0 / s1 := scale broadcast to half2
        const __half2 s0 = __halves2half2(s_lo, s_lo), s1 = __halves2half2(s_hi, s_hi);
        // sl / sh := the same as raw 32-bit registers
        const uint32_t sl = *reinterpret_cast<const uint32_t*>(&s0), sh = *reinterpret_cast<const uint32_t*>(&s1);
        const uint32_t magic_sub = 0x64086408u; // half2 {1032, 1032}
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
          const uint32_t v = words[kt]; // v := 8 nibbles = this lane's a0..a3 of k16 tile kt
          uint32_t a[4];
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            const uint32_t h = ((v >> (4 * j)) & 0x000F000Fu) | 0x64006400u; // h := half2 {1024 + u_lo, 1024 + u_hi}
            a[j] = hsub_hmul2(h, magic_sub, (j & 1) ? sh : sl);
          }
          mma_tile(a, k0 + kt * 16);
        }
      } else {
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
          const uint32_t lo = words[2 * kt], hi = words[2 * kt + 1]; // lo, hi := 8 fp8 = a0..a3 of k16 tile kt
          const uint32_t a[4] = {fp8x2_to_half2((uint16_t)(lo & 0xffff)), fp8x2_to_half2((uint16_t)(lo >> 16)),
                                 fp8x2_to_half2((uint16_t)(hi & 0xffff)), fp8x2_to_half2((uint16_t)(hi >> 16))};
          mma_tile(a, k0 + kt * 16);
        }
      }
    }
  }
  // ---- split-K reduction over the 4 warps; c0,c1: row g, tokens mt*8+2t+{0,1}; c2,c3: row g+8 ----
  #pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    red[warp][g][mt * 8 + 2 * t4] = acc[mt][0];
    red[warp][g][mt * 8 + 2 * t4 + 1] = acc[mt][1];
    red[warp][g + 8][mt * 8 + 2 * t4] = acc[mt][2];
    red[warp][g + 8][mt * 8 + 2 * t4 + 1] = acc[mt][3];
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < 16 * 8 * MT; idx += 128) {
    const int r = idx / (8 * MT), m = idx % (8 * MT); // r := row in the tile, m := token
    if (m >= M) continue;
    float v = red[0][r][m] + red[1][r][m] + red[2][r][m] + red[3][r][m]; // v := full K sum (4 warps)
    const int n = rt * 16 + r;                                           // n := output column (row of W)
    if constexpr (FMT == kFp8PerChannel) v *= reinterpret_cast<const float*>(scales)[n];
    y[(size_t)m * N + n] = __float2half(v);
  }
}

inline bool wq_shape_ok(int fmt, int M, int N, int K) {
  return M >= 1 && M <= 16 && N % 16 == 0 && K % (fmt == kW4G128 ? 256 : 128) == 0;
}
inline void launch_wq_gemm(int fmt, const void* w, const void* scales, const __half* x, __half* y, int M, int N, int K,
                           cudaStream_t s = 0) {
  const dim3 grid(N / 16), block(128);
  const uint4* wp = reinterpret_cast<const uint4*>(w);
  if (fmt == kW4G128) {
    if (M <= 8) wq_gemm_kernel<kW4G128, 1><<<grid, block, 0, s>>>(wp, scales, x, y, M, N, K);
    else wq_gemm_kernel<kW4G128, 2><<<grid, block, 0, s>>>(wp, scales, x, y, M, N, K);
  } else {
    if (M <= 8) wq_gemm_kernel<kFp8PerChannel, 1><<<grid, block, 0, s>>>(wp, scales, x, y, M, N, K);
    else wq_gemm_kernel<kFp8PerChannel, 2><<<grid, block, 0, s>>>(wp, scales, x, y, M, N, K);
  }
  CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------------------------------------------------
// Offline quantisation + packing (host). W is [N][K] row-major FP32 (already FP16-representable in the runner).
// Both packers run in parallel over 16-row tiles with OpenMP (serial, same result, if built without it).
// Each packer also returns the dequantised weights deq[N][K] exactly as the kernel reconstructs them, for the FP64 check.
// ---------------------------------------------------------------------------------------------------------------------
// INT4: s = fp16(max|w_group| / 7), q = clamp(rint(w / s), -8, 7), deq = fp16(q * s).
inline void pack_w4(const std::vector<float>& W, int N, int K, std::vector<uint32_t>& packed,
                    std::vector<__half>& scales, std::vector<float>& deq) {
  const int NG = K / 128; // NG := scale groups per row
  scales.assign((size_t)NG * N, __float2half(1.f));
  deq.assign((size_t)N * K, 0.f);
  std::vector<uint8_t> u((size_t)N * K); // u[i] := q + 8, the unsigned 4-bit code of weight i
  packed.assign((size_t)N * K / 8, 0u);
  // One iteration = one 16-row tile: quantise its rows, then pack them. Tiles share no output element, so no locking.
  #pragma omp parallel for schedule(static)
  for (int rt = 0; rt < N / 16; ++rt) {
    for (int n = rt * 16; n < (rt + 1) * 16; ++n)
      for (int gi = 0; gi < NG; ++gi) {
        float mx = 0;
        for (int k = 0; k < 128; ++k) mx = std::max(mx, std::fabs(W[(size_t)n * K + gi * 128 + k]));
        const __half sh = __float2half(mx > 0 ? mx / 7.f : 1.f); // sh := group scale (FP16, as stored)
        const float s = __half2float(sh);
        scales[(size_t)gi * N + n] = sh;
        for (int k = 0; k < 128; ++k) {
          const size_t i = (size_t)n * K + gi * 128 + k;
          const int q = std::min(7, std::max(-8, (int)std::nearbyint(W[i] / s)));
          u[i] = (uint8_t)(q + 8);
          deq[i] = __half2float(__float2half((float)q * s));
        }
      }
    for (int kb = 0; kb < K / 64; ++kb)
      for (int l = 0; l < 32; ++l)
        for (int i = 0; i < 4; ++i) {
          const int g = l / 4, t = l % 4, kbase = (kb * 4 + i) * 16; // kbase := first k of k16 tile 4*kb+i
          // (rows[j], cols[j]) := origin of a_j
          const int rows[4] = {g, g + 8, g, g + 8}, cols[4] = {2 * t, 2 * t, 2 * t + 8, 2 * t + 8};
          uint32_t v = 0; // v := packed word: 4 fragments x 2 nibbles
          for (int j = 0; j < 4; ++j) {
            const size_t e = (size_t)(rt * 16 + rows[j]) * K + kbase + cols[j];
            v |= (uint32_t)u[e] << (4 * j);           // a_j.lo -> nibble j
            v |= (uint32_t)u[e + 1] << (4 * (j + 4)); // a_j.hi -> nibble j+4
          }
          packed[(((size_t)rt * (K / 64) + kb) * 32 + l) * 4 + i] = v;
        }
  }
}

// FP8 E4M3: s = max|w_row| / 448 (E4M3 max finite), q = e4m3(w / s) (round to nearest, saturating).
// Returns q_val[N][K] = the E4M3 values as floats (exact); the dequantised weight is q_val * scales[n], applied in FP64
// by the reference (the kernel applies scales[n] in FP32 after the K sum).
inline void pack_fp8(const std::vector<float>& W, int N, int K, std::vector<uint8_t>& packed,
                     std::vector<float>& scales, std::vector<float>& q_val) {
  scales.assign(N, 1.f);
  q_val.assign((size_t)N * K, 0.f);
  std::vector<uint8_t> q((size_t)N * K);
  packed.assign((size_t)N * K, 0);
  // One iteration = one 16-row tile: quantise its rows, then pack them. Tiles share no output element, so no locking.
  #pragma omp parallel for schedule(static)
  for (int rt = 0; rt < N / 16; ++rt) {
    for (int n = rt * 16; n < (rt + 1) * 16; ++n) {
      float mx = 0;
      for (int k = 0; k < K; ++k) mx = std::max(mx, std::fabs(W[(size_t)n * K + k]));
      const float s = mx > 0 ? mx / 448.f : 1.f; // s := per-row scale
      scales[n] = s;
      for (int k = 0; k < K; ++k) {
        const size_t i = (size_t)n * K + k;
        const __nv_fp8_e4m3 f(W[i] / s);
        q[i] = f.__x;
        q_val[i] = (float)f;
      }
    }
    for (int kb = 0; kb < K / 32; ++kb)
      for (int l = 0; l < 32; ++l)
        for (int i = 0; i < 2; ++i) {
          const int g = l / 4, t = l % 4, kbase = (kb * 2 + i) * 16; // kbase := first k of k16 tile 2*kb+i
          // (rows[j], cols[j]) := origin of a_j
          const int rows[4] = {g, g + 8, g, g + 8}, cols[4] = {2 * t, 2 * t, 2 * t + 8, 2 * t + 8};
          for (int j = 0; j < 4; ++j)
            for (int e = 0; e < 2; ++e)
              packed[(((size_t)rt * (K / 32) + kb) * 32 + l) * 16 + 8 * i + 2 * j + e] =
                  q[(size_t)(rt * 16 + rows[j]) * K + kbase + cols[j] + e];
        }
  }
}
