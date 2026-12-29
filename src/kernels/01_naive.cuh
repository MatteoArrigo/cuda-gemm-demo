// 01_naive.cuh — one thread per element of C, straight from the definition.
//
//   C[row][col] = alpha * sum_k A[row][k] * B[k][col] + beta * C[row][col]
//
// Thread -> output mapping (deliberately the "obvious but bad" one):
//     row = blockIdx.x * BS + threadIdx.x      <- consecutive lanes = consecutive ROWS
//     col = blockIdx.y * BS + threadIdx.y
// A warp is 32 consecutive threadIdx.x (same threadIdx.y), so its 32 lanes touch rows
// r..r+31 of one column:
//   * A[row*K + k]  : addresses K floats apart  -> 32 separate 32-byte sectors per load
//   * B[k*N + col]  : same address for all lanes (broadcast)
//   * C[row*N + col]: addresses N floats apart  -> uncoalesced stores
// Kernel 2 changes only this mapping.
#pragma once
#include "common.cuh"

template <int BS>
__global__ void k01_naive(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int M, int N,
                          int K, float alpha, float beta) {
  const int row = blockIdx.x * BS + threadIdx.x; // row := output row; lanes of a warp differ in row (bad)
  const int col = blockIdx.y * BS + threadIdx.y; // col := output column, constant across the warp
  if (row < M && col < N) {
    float acc = 0.f; // acc := running dot product of row `row` of A and column `col` of B
    for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = alpha * acc + beta * C[row * N + col];
  }
}

inline void launch_k01(const float* A, const float* B, float* C, int M, int N, int K, float alpha, float beta,
                       cudaStream_t s) {
  constexpr int BS = 32; // 32x32 = 1024 threads per block
  dim3 block(BS, BS), grid(cdiv(M, BS), cdiv(N, BS));
  k01_naive<BS><<<grid, block, 0, s>>>(A, B, C, M, N, K, alpha, beta);
}
