// 04_regblock_1d.cuh — 1D register blocking: each thread computes TM outputs of one column.
//
// Block tile BM x BN of C, K-step BK. Threads = BM*BN/TM (one thread per TM outputs).
//   thread id tid -> tx = tid % BN   (column inside the tile; consecutive lanes = consecutive cols)
//                    ty = tid / BN   (which group of TM rows)
//   thread computes C rows [ty*TM, ty*TM+TM) of the tile, column tx.
//
// Loading (one element per thread, since BM*BK == BN*BK == #threads for the defaults):
//   As[r][c] = A[(by*BM + r)*K + t + c],  r = tid / BK, c = tid % BK
//   Bs[r][c] = B[(t + r)*N + bx*BN + c],  r = tid / BN, c = tid % BN   (coalesced)
// Inner loop for each k in the BK slice:
//   b = Bs[k][tx]                       <- ONE smem load reused for TM FFMAs
//   acc[i] += As[ty*TM + i][k] * b      <- warp-uniform address (all lanes share ty): broadcast
// => loads per FFMA drop from 2 (kernel 3) to (TM+1)/TM.
#pragma once
#include "common.cuh"

template <int BM, int BN, int BK, int TM>
__global__ void __launch_bounds__(BM* BN / TM)
    k04_regblock1d(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int M, int N, int K,
                   float alpha, float beta) {
  constexpr int NT = BM * BN / TM; // NT := threads per block (one per TM outputs)
  static_assert(NT == BM * BK && NT == BK * BN, "one load per thread per tile in this version");
  __shared__ float As[BM][BK]; // As[m][k] := A tile, BM rows x BK k-values
  __shared__ float Bs[BK][BN]; // Bs[k][n] := B tile, BK k-values x BN cols

  const int tid = threadIdx.x;
  const int tx = tid % BN, ty = tid / BN;              // tx := column in the tile, ty := which group of TM rows
  const float* Ablk = A + (size_t)blockIdx.y * BM * K; // first row of this block's A panel
  const float* Bblk = B + (size_t)blockIdx.x * BN;     // first col of this block's B panel
  const int a_r = tid / BK, a_c = tid % BK;            // (a_r, a_c) := element of As this thread loads
  const int b_r = tid / BN, b_c = tid % BN;            // (b_r, b_c) := element of Bs this thread loads

  float acc[TM] = {0.f}; // acc[i] := C[ty*TM + i][tx] of the tile
  for (int t = 0; t < K; t += BK) {
    As[a_r][a_c] = Ablk[(size_t)a_r * K + t + a_c];
    Bs[b_r][b_c] = Bblk[(size_t)(t + b_r) * N + b_c];
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < BK; ++k) {
      const float b = Bs[k][tx];
      #pragma unroll
      for (int i = 0; i < TM; ++i) acc[i] += As[ty * TM + i][k] * b;
    }
    __syncthreads();
  }
  float* Cblk = C + (size_t)blockIdx.y * BM * N + (size_t)blockIdx.x * BN; // Cblk := top-left of this block's C tile
  #pragma unroll
  for (int i = 0; i < TM; ++i) {
    float* c = &Cblk[(size_t)(ty * TM + i) * N + tx];
    *c = alpha * acc[i] + beta * *c;
  }
}

inline void launch_k04(const float* A, const float* B, float* C, int M, int N, int K, float alpha, float beta,
                       cudaStream_t s) {
  constexpr int BM = 64, BN = 64, BK = 8, TM = 8;
  dim3 grid(cdiv(N, BN), cdiv(M, BM));
  k04_regblock1d<BM, BN, BK, TM><<<grid, BM * BN / TM, 0, s>>>(A, B, C, M, N, K, alpha, beta);
}
