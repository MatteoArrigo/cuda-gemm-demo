// 02_coalesced.cuh — same algorithm as kernel 1, threads remapped for coalescing.
//
//     col = blockIdx.x * BS + threadIdx.x      <- consecutive lanes = consecutive COLUMNS
//     row = blockIdx.y * BS + threadIdx.y
// A warp (32 lanes, fixed threadIdx.y) now handles one row, 32 adjacent columns:
//   * A[row*K + k]  : same address for all lanes -> broadcast, 1 transaction
//   * B[k*N + col]  : 32 consecutive floats = 128 B -> one coalesced transaction
//   * C[row*N + col]: 32 consecutive floats          -> coalesced store
#pragma once
#include "common.cuh"

template <int BS>
__global__ void k02_coalesced(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int M,
                              int N, int K, float alpha, float beta) {
  const int col = blockIdx.x * BS + threadIdx.x; // col := output column; lanes of a warp differ in col (coalesced)
  const int row = blockIdx.y * BS + threadIdx.y; // row := output row, constant across the warp
  if (row < M && col < N) {
    float acc = 0.f; // acc := running dot product of row `row` of A and column `col` of B
    for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = alpha * acc + beta * C[row * N + col];
  }
}

inline void launch_k02(const float* A, const float* B, float* C, int M, int N, int K, float alpha, float beta,
                       cudaStream_t s) {
  constexpr int BS = 32;
  dim3 block(BS, BS), grid(cdiv(N, BS), cdiv(M, BS));
  k02_coalesced<BS><<<grid, block, 0, s>>>(A, B, C, M, N, K, alpha, beta);
}
