// 03_smem_tiling.cuh — shared-memory tiling.
//
// Block (bx, by) owns the BS x BS tile of C at rows [by*BS, +BS), cols [bx*BS, +BS).
// It walks along K in steps of BS. At step t:
//     As[ty][tx] = A[(by*BS+ty) * K + (t*BS+tx)]     (tile of A: rows of the C tile, k-slice t)
//     Bs[ty][tx] = B[(t*BS+ty) * N + (bx*BS+tx)]     (tile of B: k-slice t, cols of the C tile)
// then every thread accumulates  sum_{kk<BS} As[ty][kk] * Bs[kk][tx].
// Each global element is loaded once per block instead of BS times -> BS-fold fewer global
// loads. Both global loads are coalesced (tx fastest). Reads As[ty][kk] are a smem
// broadcast; Bs[kk][tx] hit 32 different banks (conflict-free).
#pragma once
#include "common.cuh"

template <int BS>
__global__ void k03_smem(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int M, int N,
                         int K, float alpha, float beta) {
  __shared__ float As[BS][BS]; // As[r][c] := A[row r of the C tile][k = t + c] for the current k-slice t
  __shared__ float Bs[BS][BS]; // Bs[r][c] := B[k = t + r][col c of the C tile] for the current k-slice t
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int row = blockIdx.y * BS + ty; // row := global output row of this thread
  const int col = blockIdx.x * BS + tx; // col := global output column of this thread

  float acc = 0.f;
  for (int t = 0; t < K; t += BS) { // t := first k of the current BS-wide k-slice
    As[ty][tx] = A[row * K + (t + tx)];
    Bs[ty][tx] = B[(t + ty) * N + col];
    __syncthreads(); // tile fully loaded before anyone reads it
    #pragma unroll
    for (int kk = 0; kk < BS; ++kk) acc += As[ty][kk] * Bs[kk][tx];
    __syncthreads(); // everyone done reading before the next overwrite
  }
  C[row * N + col] = alpha * acc + beta * C[row * N + col];
}

inline void launch_k03(const float* A, const float* B, float* C, int M, int N, int K, float alpha, float beta,
                       cudaStream_t s) {
  constexpr int BS = 32;
  dim3 block(BS, BS), grid(cdiv(N, BS), cdiv(M, BS));
  k03_smem<BS><<<grid, block, 0, s>>>(A, B, C, M, N, K, alpha, beta);
}
