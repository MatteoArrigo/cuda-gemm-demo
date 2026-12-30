// 05_regblock_2d.cuh — 2D register blocking: each thread computes a TM x TN outer product.
//
// Block tile BM x BN, K-step BK, threads = (BM/TM)*(BN/TN) = 256 for 128x128 / 8x8.
//   tid -> tx = tid % (BN/TN), ty = tid / (BN/TN)
//   thread owns C[ty*TM .. +TM) x [tx*TN .. +TN) of the block tile (64 accumulators in registers).
//
// Cooperative tile loads. BM*BK = 1024 floats but only 256 threads, so each thread loads
// LOADS = 4 elements, strided by the thread count so that consecutive threads read
// consecutive addresses:
//     idx = tid + i*NT;   As[idx / BK][idx % BK] = A[(by*BM + idx/BK)*K + t + idx%BK]
//                         Bs[idx / BN][idx % BN] = B[(t + idx/BN)*N + bx*BN + idx%BN]
// Inner loop for each k:
//     ra[i] = As[ty*TM + i][k]  (TM loads, warp reads 2 distinct addresses -> broadcast-ish)
//     rb[j] = Bs[k][tx*TN + j]  (TN loads, stride TN=8 across 16 lanes -> banks 8*tx mod 32 -> 4-way conflict; the 2 ty halves read
//                                the same addresses (broadcast). ra: the 2 ty values are 64 floats apart -> 2-way. See kernel 6)
//     acc[i][j] += ra[i] * rb[j]       <- TM*TN = 64 FFMAs per (TM+TN) = 16 loads (0.25 loads/FFMA)
#pragma once
#include "common.cuh"

template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM / TM) * (BN / TN))
    k05_regblock2d(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int M, int N, int K,
                   float alpha, float beta) {
  constexpr int NT = (BM / TM) * (BN / TN); // NT := threads per block (one per TM x TN outputs)
  // A_LOADS / B_LOADS := elements each thread copies per tile
  constexpr int A_LOADS = BM * BK / NT, B_LOADS = BK * BN / NT;
  static_assert(BM * BK % NT == 0 && BK * BN % NT == 0, "tile loads must divide evenly");
  __shared__ float As[BM][BK];
  __shared__ float Bs[BK][BN];

  const int tid = threadIdx.x;
  // (ty, tx) := position of this thread's TM x TN patch in the tile
  const int tx = tid % (BN / TN), ty = tid / (BN / TN);
  const float* Ablk = A + (size_t)blockIdx.y * BM * K;
  const float* Bblk = B + (size_t)blockIdx.x * BN;

  float acc[TM][TN] = {};           // acc[i][j] := C[ty*TM + i][tx*TN + j] of the tile
  float ra[TM], rb[TN];             // ra := column k of my A rows, rb := row k of my B cols (outer-product operands)
  for (int t = 0; t < K; t += BK) { // t := first k of the current BK-wide k-slice
    #pragma unroll
    for (int i = 0; i < A_LOADS; ++i) {
      int idx = tid + i * NT;
      As[idx / BK][idx % BK] = Ablk[(size_t)(idx / BK) * K + t + idx % BK];
    }
    #pragma unroll
    for (int i = 0; i < B_LOADS; ++i) {
      int idx = tid + i * NT;
      Bs[idx / BN][idx % BN] = Bblk[(size_t)(t + idx / BN) * N + idx % BN];
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < BK; ++k) {
      #pragma unroll
      for (int i = 0; i < TM; ++i) ra[i] = As[ty * TM + i][k];
      #pragma unroll
      for (int j = 0; j < TN; ++j) rb[j] = Bs[k][tx * TN + j];
      #pragma unroll
      for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] += ra[i] * rb[j];
    }
    __syncthreads();
  }
  float* Cblk = C + (size_t)blockIdx.y * BM * N + (size_t)blockIdx.x * BN;
  #pragma unroll
  for (int i = 0; i < TM; ++i)
    #pragma unroll
    for (int j = 0; j < TN; ++j) {
      float* c = &Cblk[(size_t)(ty * TM + i) * N + tx * TN + j];
      *c = alpha * acc[i][j] + beta * *c;
    }
}

inline void launch_k05(const float* A, const float* B, float* C, int M, int N, int K, float alpha, float beta,
                       cudaStream_t s) {
  constexpr int BM = 128, BN = 128, BK = 8, TM = 8, TN = 8;
  dim3 grid(cdiv(N, BN), cdiv(M, BM));
  k05_regblock2d<BM, BN, BK, TM, TN><<<grid, (BM / TM) * (BN / TN), 0, s>>>(A, B, C, M, N, K, alpha, beta);
}
