// 13_fp8_mma.cuh — FP8 (E4M3) Tensor Core GEMM: C[M][N] (fp32) = alpha * A[M][K] * Bt[N][K]^T
//
// Same architecture as kernel 10 (cp.async ring + XOR swizzle + ldmatrix + mma.sync) with the FP8 instruction
// mma.m16n8k32 (twice the K per instruction of the FP16 m16n8k16). Differences from kernel 10:
//  * B is supplied as Bt [N][K] (K contiguous, "TN" layout -- the standard FP8 GEMM layout). ldmatrix.trans moves
//    16-bit elements, which would scramble 8-bit pairs, so B must already be k-contiguous; then both operand tiles
//    use the SAME swizzle and the plain ldmatrix path (like K in the attention kernel).
//  * A tile = BM rows x BK bytes, B tile = BN rows x BK bytes, BK = 64 bytes = 4 x 16-byte chunks per row, which is
//    geometrically identical to kernel 10's A tile (BK = 32 halves) -> same swizzle  chunk ^ ((row/2) % 4).
//  * alpha carries the dequantisation scale (per-tensor scaling: alpha = scaleA * scaleB).
// Requires M % BM == 0, N % BN == 0, K % BK == 0 (no ragged-edge path in this kernel).
#pragma once
#include "common.cuh"
#include "ptx.cuh"

template <int BM, int BN, int BK, int WM, int WN, int STAGES>
__global__ void __launch_bounds__((BM / WM) * (BN / WN) * 32)
    k13_fp8(const uint8_t* __restrict__ A, const uint8_t* __restrict__ Bt, float* __restrict__ C, int M, int N, int K,
            float alpha) {
  constexpr int WARPS_N = BN / WN, NT = (BM / WM) * WARPS_N * 32; // WARPS_N := warps along N, NT := threads per block
  constexpr int MI = WM / 16, NI = WN / 8, KS = BK / 32;          // KS = k32 steps per tile
  constexpr int CA = BK / 16;                                     // 16-byte chunks per smem row (= 4 for BK = 64)
  constexpr int RPL = (8 / CA) > 1 ? (8 / CA) : 1;                // RPL := rows per 128-byte bank line
  constexpr int A_STAGE = BM * BK, B_STAGE = BN * BK;             // bytes per stage
  constexpr int A_CP = BM * CA / NT, B_CP = BN * CA / NT;         // A_CP / B_CP := 16 B cp.async per thread per tile
  static_assert(BM * CA % NT == 0 && BN * CA % NT == 0 && BK % 32 == 0 && NI % 2 == 0, "tile shape");
  extern __shared__ __align__(128) uint8_t smem_b[];
  uint8_t* As = smem_b;                    // As := [STAGES][BM][BK] fp8 (swizzled)
  uint8_t* Bs = smem_b + STAGES * A_STAGE; // Bs := [STAGES][BN][BK] fp8 (swizzled, k contiguous)

  const int tid = threadIdx.x, w = tid / 32, l = tid % 32, q = l >> 3; // q := which ldmatrix matrix this lane addresses
  const int warp_m = w / WARPS_N, warp_n = w % WARPS_N; // (warp_m, warp_n) := warp position in the block tile
  const int bm = blockIdx.y, bn = blockIdx.x;           // (bm, bn) := tile-row / tile-column of C
  const uint8_t* Ablk = A + (size_t)bm * BM * K;
  const uint8_t* Bblk = Bt + (size_t)bn * BN * K;                      // Bblk := first of this block's BN rows of Bt
  auto swz = [](int r, int c) { return (c ^ ((r / RPL) % CA)) * 16; }; // byte offset of chunk c in row r

  auto load_tile = [&](int slot, int kt) {
    #pragma unroll
    for (int i = 0; i < A_CP; ++i) {
      int idx = tid + i * NT, r = idx / CA, c = idx % CA;
      cp_async16(&As[slot * A_STAGE + r * BK + swz(r, c)], &Ablk[(size_t)r * K + kt * BK + c * 16]);
    }
    #pragma unroll
    for (int i = 0; i < B_CP; ++i) {
      int idx = tid + i * NT, r = idx / CA, c = idx % CA;
      cp_async16(&Bs[slot * B_STAGE + r * BK + swz(r, c)], &Bblk[(size_t)r * K + kt * BK + c * 16]);
    }
  };

  const int numK = K / BK; // numK := number of K-tiles
  #pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < numK) load_tile(s, s);
    cp_async_commit();
  }

  float acc[MI][NI][4] = {}; // acc[mi][ni][0..3] := c0..c3 of m16n8 tile (mi, ni), FP32
  for (int kt = 0; kt < numK; ++kt) {
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    if (kt + STAGES - 1 < numK) load_tile((kt + STAGES - 1) % STAGES, kt + STAGES - 1);
    cp_async_commit();
    const uint8_t* a = As + (kt % STAGES) * A_STAGE; // a := ring slot holding A tile kt
    const uint8_t* b = Bs + (kt % STAGES) * B_STAGE; // b := ring slot holding B tile kt
    #pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      uint32_t fa[MI][4], fb[NI][2]; // fa[mi] := A regs a0..a3, fb[ni] := B regs b0..b1 (4 fp8 each)
      #pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        // r := A tile row this lane addresses, c := its 16 B chunk
        int r = warp_m * WM + mi * 16 + (l & 7) + 8 * (q & 1), c = 2 * ks + (q >> 1);
        ldmatrix_x4(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], &a[r * BK + swz(r, c)]);
      }
      #pragma unroll
      for (int nj = 0; nj < NI / 2; ++nj) {
        // r := Bt tile row (n) this lane addresses, c := its 16 B chunk
        int r = warp_n * WN + nj * 16 + (l & 7) + 8 * (q >> 1), c = 2 * ks + (q & 1);
        ldmatrix_x4(fb[2 * nj][0], fb[2 * nj][1], fb[2 * nj + 1][0], fb[2 * nj + 1][1], &b[r * BK + swz(r, c)]);
      }
      #pragma unroll
      for (int mi = 0; mi < MI; ++mi)
        #pragma unroll
        for (int ni = 0; ni < NI; ++ni) mma_m16n8k32_e4m3(acc[mi][ni], fa[mi], fb[ni]);
    }
  }
  #pragma unroll
  for (int mi = 0; mi < MI; ++mi)
    #pragma unroll
    for (int ni = 0; ni < NI; ++ni)
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = bm * BM + warp_m * WM + mi * 16 + (l >> 2) + 8 * h; // r := global row of c[2h], c[2h+1]
        const int c = bn * BN + warp_n * WN + ni * 8 + (l & 3) * 2;       // c := global col of c[2h]
        *reinterpret_cast<float2*>(&C[(size_t)r * N + c]) =
            make_float2(alpha * acc[mi][ni][2 * h], alpha * acc[mi][ni][2 * h + 1]);
      }
}

template <int BM = 256, int BN = 128, int BK = 64, int WM = 64, int WN = 64, int STAGES = 3>
inline void launch_k13(const uint8_t* A, const uint8_t* Bt, float* C, int M, int N, int K, float alpha,
                       cudaStream_t s = 0) {
  constexpr size_t smem = (size_t)STAGES * (BM * BK + BN * BK); // smem := bytes (fp8 = 1 byte/element)
  auto kern = k13_fp8<BM, BN, BK, WM, WN, STAGES>;
  static const bool smem_ok = opt_in_smem(kern, smem);
  (void)smem_ok;
  kern<<<dim3(N / BN, M / BM), (BM / WM) * (BN / WN) * 32, smem, s>>>(A, Bt, C, M, N, K, alpha);
}
