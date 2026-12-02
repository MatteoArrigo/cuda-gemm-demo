// 10_mma_ptx.cuh — Tensor Cores with inline PTX: cp.async + ldmatrix + mma.sync.m16n8k16.
//
// Template tiles (defaults 128x128x32, warp tile 64x32, 4 stages, 256 threads):
//   MI = WM/16 row-fragments (m16), NI = WN/8 column-fragments (n8) per warp  -> MI*NI mma per k16.
//
// ---- shared-memory layout & swizzle (the part that matters) --------------------------------
// Both tiles are stored as 16-byte "chunks" (8 halves). ldmatrix makes each group of 8 lanes read
// 8 rows x 16 B; the 8 chunks must fall in 8 DIFFERENT 16-byte slots of the 128-byte bank line
// (32 banks x 4 B) or the access is split in several wavefronts.
//   As[BM][BK] (row-major, k contiguous), row = BK*2 bytes = CA chunks (CA = BK/8 = 4 for BK=32).
//     rows are 64 B apart, so rows r and r+2 hit the same banks -> 4-way conflict when unswizzled.
//     Physical chunk = c ^ ((r / RPL) % CA), RPL = rows per 128B line = max(1, 8/CA)   (=2 here).
//     For 8 consecutive rows the pair ((r%RPL), swizzled chunk) is a bijection onto 8 slots.
//   Bs[BK][BN] (row-major, n contiguous), row = BN*2 bytes = CB chunks (CB = 16): every row starts
//     on the same bank -> 8-way conflict unswizzled.  Physical chunk = c ^ (r & 7): 8 consecutive
//     rows land in 8 different (chunk mod 8) slots.
// cp.async writes whole 16 B chunks, so the swizzle is applied to the *destination* address only;
// global reads stay perfectly coalesced.
//
// ---- fragment mapping used by ldmatrix (see ptx.cuh) ---------------------------------------
// A fragment (16 x 16, row-major) with ldmatrix.x4, lane l -> matrix q = l/8, row-in-matrix l%8:
//     q=0: rows 0-7,  k 0-7     q=1: rows 8-15, k 0-7     q=2: rows 0-7, k 8-15   q=3: rows 8-15, k 8-15
//   => row = (l%8) + 8*(q&1),  k-chunk = kk/8 + (q>>1).   The 4 output regs are exactly a0..a3 of mma.
// B fragment: B tile is [k][n]; mma wants, per lane, B[k = 2*(l%4)+{0,1} (+8)][n = l/4]. ldmatrix
//   .trans of an 8(k) x 8(n) block delivers exactly that. x4 covers two n8 tiles:
//     q=0: k 0-7, n 0-7   q=1: k 8-15, n 0-7   q=2: k 0-7, n 8-15   q=3: k 8-15, n 8-15
//   => krow = kk + (l%8) + 8*(q&1),  n-chunk = (warp_n*WN)/8 + 2*nj + (q>>1).
// Accumulator layout of m16n8: c0,c1 -> row l/4, cols 2*(l%4)+{0,1};  c2,c3 -> row l/4+8.
#pragma once
#include "common.cuh"
#include "ptx.cuh"

template <int BM, int BN, int BK, int WM, int WN, int STAGES>
__global__ void __launch_bounds__((BM / WM) * (BN / WN) * 32)
k10_mma(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C,
        int M, int N, int K, float alpha, float beta) {
  constexpr int WARPS_N = BN / WN, NT = (BM / WM) * WARPS_N * 32;
  constexpr int MI = WM / 16, NI = WN / 8;
  constexpr int CA = BK / 8, CB = BN / 8;                       // 16-byte chunks per smem row
  constexpr int RPL = (8 / CA) > 1 ? (8 / CA) : 1;
  constexpr int A_STAGE = BM * BK, B_STAGE = BK * BN;           // halves per stage
  constexpr int A_CP = BM * BK / 8 / NT, B_CP = BK * BN / 8 / NT;
  static_assert(BM * BK / 8 % NT == 0 && BK * BN / 8 % NT == 0, "tile copies must divide evenly");
  static_assert(NI % 2 == 0 && BK % 16 == 0 && CB >= 8, "ldmatrix.x4.trans covers two n8 tiles");
  extern __shared__ __align__(128) __half smem_h[];
  __half* As = smem_h;                        // [STAGES][BM][BK] (swizzled)
  __half* Bs = smem_h + STAGES * A_STAGE;       // [STAGES][BK][BN] (swizzled)

  const int tid = threadIdx.x, w = tid / 32, l = tid % 32;
  const int warp_m = w / WARPS_N, warp_n = w % WARPS_N;
  const __half* Ablk = A + (size_t)blockIdx.y * BM * K;
  const __half* Bblk = B + (size_t)blockIdx.x * BN;

  auto swzA = [](int r, int c) { return (c ^ ((r / RPL) % CA)) * 8; };   // -> half offset in row
  auto swzB = [](int r, int c) { return (c ^ (r & 7)) * 8; };

  auto load_tile = [&](int slot, int kt) {
#pragma unroll
    for (int i = 0; i < A_CP; ++i) {
      int idx = tid + i * NT, r = idx / CA, c = idx % CA;
      cp_async16(&As[slot * A_STAGE + r * BK + swzA(r, c)], &Ablk[(size_t)r * K + kt * BK + c * 8]);
    }
#pragma unroll
    for (int i = 0; i < B_CP; ++i) {
      int idx = tid + i * NT, r = idx / CB, c = idx % CB;
      cp_async16(&Bs[slot * B_STAGE + r * BN + swzB(r, c)], &Bblk[(size_t)(kt * BK + r) * N + c * 8]);
    }
  };

  const int numK = K / BK;
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < numK) load_tile(s, s);
    cp_async_commit();
  }

  float acc[MI][NI][4] = {};
  const int q = l >> 3;                       // which of the 4 ldmatrix matrices this lane addresses
  for (int kt = 0; kt < numK; ++kt) {
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    if (kt + STAGES - 1 < numK) load_tile((kt + STAGES - 1) % STAGES, kt + STAGES - 1);
    cp_async_commit();

    const __half* a = As + (kt % STAGES) * A_STAGE;
    const __half* b = Bs + (kt % STAGES) * B_STAGE;
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      uint32_t fa[MI][4], fb[NI][2];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        int r = warp_m * WM + mi * 16 + (l & 7) + 8 * (q & 1);
        int c = kk / 8 + (q >> 1);
        ldmatrix_x4(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], &a[r * BK + swzA(r, c)]);
      }
#pragma unroll
      for (int nj = 0; nj < NI / 2; ++nj) {
        int r = kk + (l & 7) + 8 * (q & 1);
        int c = (warp_n * WN) / 8 + 2 * nj + (q >> 1);
        ldmatrix_x4_trans(fb[2 * nj][0], fb[2 * nj][1], fb[2 * nj + 1][0], fb[2 * nj + 1][1],
                          &b[r * BN + swzB(r, c)]);
      }
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) mma_m16n8k16_f16(acc[mi][ni], fa[mi], fb[ni]);
    }
  }

  // Epilogue: each lane owns 2 adjacent columns of two rows per (mi, ni) -> float2 accesses.
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = blockIdx.y * BM + warp_m * WM + mi * 16 + (l >> 2) + 8 * h;
        const int c = blockIdx.x * BN + warp_n * WN + ni * 8 + (l & 3) * 2;
        float2* cp = reinterpret_cast<float2*>(&C[(size_t)r * N + c]);
        float2 o = (beta != 0.f) ? *cp : make_float2(0.f, 0.f);
        o.x = alpha * acc[mi][ni][2 * h + 0] + beta * o.x;
        o.y = alpha * acc[mi][ni][2 * h + 1] + beta * o.y;
        *cp = o;
      }
}

template <int BM = 256, int BN = 128, int BK = 32, int WM = 64, int WN = 64, int STAGES = 3>   // defaults = tuned winner
inline void launch_k10(const __half* A, const __half* B, float* C, int M, int N, int K,
                       float alpha, float beta, cudaStream_t s) {
  constexpr size_t smem = (size_t)STAGES * (BM * BK + BK * BN) * sizeof(__half);
  auto kern = k10_mma<BM, BN, BK, WM, WN, STAGES>;
  if (smem > 48 * 1024) CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  dim3 grid(cdiv(N, BN), cdiv(M, BM));
  kern<<<grid, (BM / WM) * (BN / WN) * 32, smem, s>>>(A, B, C, M, N, K, alpha, beta);
}
