// 07_warptile.cuh — explicit block -> warp -> thread tiling (FP32).
//
//   block tile  BM x BN         (128 x 128)         grid over C
//   warp tile   WM x WN         ( 32 x  64)         WARPS_M x WARPS_N = 4 x 2 = 8 warps
//   thread tile 2x2 sub-tiles of 4x4 = 8x8 outputs   32 lanes laid out LANES_M x LANES_N = 4 x 8
//
// Index math (warp w = tid/32, lane l = tid%32):
//   warp_m = w / WARPS_N,  warp_n = w % WARPS_N          -> warp origin (warp_m*WM, warp_n*WN)
//   lane_m = l / LANES_N,  lane_n = l % LANES_N
//   sub-tile (wm, wn), wm<WMITER, wn<WNITER, each 4x4:
//     rows = warp_m*WM + wm*(LANES_M*4) + lane_m*4 + [0,4)
//     cols = warp_n*WN + wn*(LANES_N*4) + lane_n*4 + [0,4)
// i.e. inside one sub-tile, the warp's 32 lanes tile a (LANES_M*4) x (LANES_N*4) = 16 x 32 block
// of C. For a given k:
//   A: 4 distinct float4 (lane_m) -> 4 x 16 B contiguous, 8 lanes share each (broadcast)
//   B: 8 distinct float4 (lane_n) -> 128 B contiguous, conflict-free
// Compared with kernel 6 a warp's smem footprint is now a compact 32-row x 64-col window, so
// each warp reuses the same A/B registers across WMITER x WNITER sub-tiles, and the
// structure is exactly what the Tensor Core kernels (WMMA / mma.sync) use at warp level.
// Global->smem loads and the transposed padded A tile are as in kernel 6 (BK=8 so the
// transposing stores stay conflict-free).
#pragma once
#include "common.cuh"

template <int BM, int BN, int BK, int WM, int WN>
__global__ void __launch_bounds__((BM / WM) * (BN / WN) * 32)
    k07_warptile(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int M, int N, int K,
                 float alpha, float beta) {
  constexpr int WARPS_N = BN / WN, NT = (BM / WM) * WARPS_N * 32; // WARPS_N := warps along N, NT := threads per block
  constexpr int LANES_N = 8, LANES_M = 4; // lane grid inside a warp: 4 rows x 8 cols of 4x4 sub-tiles
  // WMITER / WNITER := 16x32 warp passes along M / N
  constexpr int WMITER = WM / (LANES_M * 4), WNITER = WN / (LANES_N * 4);
  constexpr int LDA = BM + 4; // LDA := padded row stride of the transposed A tile
  static_assert(BM * BK / 4 == NT && BK * BN / 4 == NT, "one float4 per thread per tile");
  static_assert(BK == 8, "A-store bank-conflict analysis assumes BK/4 == 2 (see kernel 6)");
  __shared__ __align__(16) float As[BK * LDA];
  __shared__ __align__(16) float Bs[BK * BN];

  const int tid = threadIdx.x, w = tid / 32, l = tid % 32; // w := warp id, l := lane id
  const int warp_m = w / WARPS_N, warp_n = w % WARPS_N;    // (warp_m, warp_n) := warp position in the block tile
  const int lane_m = l / LANES_N, lane_n = l % LANES_N;    // (lane_m, lane_n) := lane position in the 4 x 8 lane grid
  const float* Ablk = A + (size_t)blockIdx.y * BM * K;
  const float* Bblk = B + (size_t)blockIdx.x * BN;
  const int a_row = tid / (BK / 4), a_c4 = tid % (BK / 4);
  const int b_row = tid / (BN / 4), b_c4 = tid % (BN / 4);

  float acc[WMITER][WNITER][4][4] = {}; // acc[wm][wn][i][j] := output (i, j) of sub-tile (wm, wn)
  // ra[wm] := 4 A values of sub-tile row wm, rb[wn] := 4 B values of sub-tile col wn
  float ra[WMITER][4], rb[WNITER][4];
  for (int t = 0; t < K; t += BK) {
    float4 va = *reinterpret_cast<const float4*>(&Ablk[(size_t)a_row * K + t + 4 * a_c4]);
    As[(4 * a_c4 + 0) * LDA + a_row] = va.x;
    As[(4 * a_c4 + 1) * LDA + a_row] = va.y;
    As[(4 * a_c4 + 2) * LDA + a_row] = va.z;
    As[(4 * a_c4 + 3) * LDA + a_row] = va.w;
    *reinterpret_cast<float4*>(&Bs[b_row * BN + 4 * b_c4]) =
        *reinterpret_cast<const float4*>(&Bblk[(size_t)(t + b_row) * N + 4 * b_c4]);
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < BK; ++k) {
      #pragma unroll
      for (int wm = 0; wm < WMITER; ++wm)
        *reinterpret_cast<float4*>(ra[wm]) =
            *reinterpret_cast<const float4*>(&As[k * LDA + warp_m * WM + wm * (LANES_M * 4) + lane_m * 4]);
      #pragma unroll
      for (int wn = 0; wn < WNITER; ++wn)
        *reinterpret_cast<float4*>(rb[wn]) =
            *reinterpret_cast<const float4*>(&Bs[k * BN + warp_n * WN + wn * (LANES_N * 4) + lane_n * 4]);
      #pragma unroll
      for (int wm = 0; wm < WMITER; ++wm)
        #pragma unroll
        for (int wn = 0; wn < WNITER; ++wn)
          #pragma unroll
          for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc[wm][wn][i][j] += ra[wm][i] * rb[wn][j];
    }
    __syncthreads();
  }
  #pragma unroll
  for (int wm = 0; wm < WMITER; ++wm)
    #pragma unroll
    for (int wn = 0; wn < WNITER; ++wn)
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = blockIdx.y * BM + warp_m * WM + wm * (LANES_M * 4) + lane_m * 4 + i;
        const int c = blockIdx.x * BN + warp_n * WN + wn * (LANES_N * 4) + lane_n * 4;
        float4* cp = reinterpret_cast<float4*>(&C[(size_t)r * N + c]);
        float4 o = (beta != 0.f) ? *cp : make_float4(0, 0, 0, 0);
        o.x = alpha * acc[wm][wn][i][0] + beta * o.x;
        o.y = alpha * acc[wm][wn][i][1] + beta * o.y;
        o.z = alpha * acc[wm][wn][i][2] + beta * o.z;
        o.w = alpha * acc[wm][wn][i][3] + beta * o.w;
        *cp = o;
      }
}

inline void launch_k07(const float* A, const float* B, float* C, int M, int N, int K, float alpha, float beta,
                       cudaStream_t s) {
  constexpr int BM = 128, BN = 128, BK = 8, WM = 32, WN = 64;
  dim3 grid(cdiv(N, BN), cdiv(M, BM));
  k07_warptile<BM, BN, BK, WM, WN><<<grid, (BM / WM) * (BN / WN) * 32, 0, s>>>(A, B, C, M, N, K, alpha, beta);
}
