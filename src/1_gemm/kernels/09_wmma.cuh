// 09_wmma.cuh — Tensor Cores through the nvcuda::wmma API. FP16 inputs, FP32 accumulate.
//
// Block tile BM x BN = 128 x 128, K-step BK = 32, 256 threads = 8 warps arranged 2 (M) x 4 (N).
// Warp tile WM x WN = 64 x 32  ->  FM x FN = 4 x 2 accumulator fragments of 16x16 (8 floats/lane each).
//
// Shared memory (half):  As[BM][BK + PAD]   Bs[BK][BN + PAD]   with PAD = 8 halves (16 bytes).
//   * rows are 80 B (A) / 272 B (B) apart. Without padding a 16-row fragment load would have all
//     rows start on the same banks (64 B / 256 B strides) -> multi-way conflicts. With +16 B
//     per row, consecutive rows shift by 4 banks and spread over the bank space.
//   * WMMA needs 256-bit aligned fragment pointers and ld a multiple of 8 halves: 80 B and 272 B
//     row strides keep every 16x16 fragment origin 32 B aligned (checked: 16*40*2=1280, 16*136*2=4352).
//
// Per K-step (BK=32 -> 2 wmma k-slices of 16) each warp does
//   load FM A-fragments + FN B-fragments from smem, then FM*FN = 8 mma_sync.
// Global->smem: plain 16-byte (uint4) loads through registers, synchronous (kernel 10 adds cp.async).
//   A: BM*BK/8 = 512 uint4 (2 / thread):   row = idx / (BK/8),  c8 = idx % (BK/8)
//   B: BK*BN/8 = 512 uint4 (2 / thread):   row = idx / (BN/8),  c8 = idx % (BN/8)
#pragma once
#include <mma.h>

#include "common.cuh"
using namespace nvcuda;

template <int BM, int BN, int BK, int WM, int WN>
__global__ void __launch_bounds__((BM / WM) * (BN / WN) * 32)
    k09_wmma(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C, int M, int N, int K,
             float alpha, float beta) {
  constexpr int PAD = 8; // PAD := extra halves per smem row (16 B) to break bank conflicts
  constexpr int WARPS_N = BN / WN, NT = (BM / WM) * WARPS_N * 32; // WARPS_N := warps along N, NT := threads per block
  constexpr int FM = WM / 16, FN = WN / 16;                       // FM x FN := 16x16 accumulator fragments per warp
  constexpr int A_V = BM * BK / 8 / NT, B_V = BK * BN / 8 / NT;   // A_V / B_V := uint4 (8-half) copies per thread
  static_assert(BM * BK / 8 % NT == 0 && BK * BN / 8 % NT == 0, "tile copies must divide evenly");
  __shared__ __align__(128) __half As[BM][BK + PAD];
  __shared__ __align__(128) __half Bs[BK][BN + PAD];

  const int tid = threadIdx.x, w = tid / 32;            // w := warp id
  const int warp_m = w / WARPS_N, warp_n = w % WARPS_N; // (warp_m, warp_n) := warp position in the block tile
  const __half* Ablk = A + (size_t)blockIdx.y * BM * K;
  const __half* Bblk = B + (size_t)blockIdx.x * BN;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[FM][FN]; // acc[i][j] := 16x16 C fragment (i, j) of this warp
  #pragma unroll
  for (int i = 0; i < FM; ++i)
    #pragma unroll
    for (int j = 0; j < FN; ++j) wmma::fill_fragment(acc[i][j], 0.f);

  for (int t = 0; t < K; t += BK) {
    #pragma unroll
    for (int i = 0; i < A_V; ++i) {
      int idx = tid + i * NT, row = idx / (BK / 8), c8 = idx % (BK / 8); // row, c8 := A tile row / 8-half chunk
      *reinterpret_cast<uint4*>(&As[row][c8 * 8]) =
          *reinterpret_cast<const uint4*>(&Ablk[(size_t)row * K + t + c8 * 8]);
    }
    #pragma unroll
    for (int i = 0; i < B_V; ++i) {
      int idx = tid + i * NT, row = idx / (BN / 8), c8 = idx % (BN / 8); // row, c8 := B tile row / 8-half chunk
      *reinterpret_cast<uint4*>(&Bs[row][c8 * 8]) =
          *reinterpret_cast<const uint4*>(&Bblk[(size_t)(t + row) * N + c8 * 8]);
    }
    __syncthreads();
    #pragma unroll
    for (int kk = 0; kk < BK; kk += 16) { // kk := first k of the current 16-wide wmma slice
      // fa[i] := A fragment for C row-fragment i
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[FM];
      // fb[j] := B fragment for C col-fragment j
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb[FN];
      #pragma unroll
      for (int i = 0; i < FM; ++i) wmma::load_matrix_sync(fa[i], &As[warp_m * WM + i * 16][kk], BK + PAD);
      #pragma unroll
      for (int j = 0; j < FN; ++j) wmma::load_matrix_sync(fb[j], &Bs[kk][warp_n * WN + j * 16], BN + PAD);
      #pragma unroll
      for (int i = 0; i < FM; ++i)
        #pragma unroll
        for (int j = 0; j < FN; ++j) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
    }
    __syncthreads();
  }

  // Epilogue: C = alpha*acc + beta*C, element-wise on the fragment (load C with the same layout).
  #pragma unroll
  for (int i = 0; i < FM; ++i)
    #pragma unroll
    for (int j = 0; j < FN; ++j) {
      // cp := top-left of C fragment (i, j) in global memory
      float* cp = C + (size_t)(blockIdx.y * BM + warp_m * WM + i * 16) * N + blockIdx.x * BN + warp_n * WN + j * 16;
      if (beta != 0.f) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
        wmma::load_matrix_sync(fc, cp, N, wmma::mem_row_major);
        #pragma unroll
        for (int e = 0; e < fc.num_elements; ++e) acc[i][j].x[e] = alpha * acc[i][j].x[e] + beta * fc.x[e];
      } else {
        #pragma unroll
        for (int e = 0; e < acc[i][j].num_elements; ++e) acc[i][j].x[e] *= alpha;
      }
      wmma::store_matrix_sync(cp, acc[i][j], N, wmma::mem_row_major);
    }
}

inline void launch_k09(const __half* A, const __half* B, float* C, int M, int N, int K, float alpha, float beta,
                       cudaStream_t s) {
  constexpr int BM = 128, BN = 128, BK = 32, WM = 64, WN = 32;
  dim3 grid(cdiv(N, BN), cdiv(M, BM));
  k09_wmma<BM, BN, BK, WM, WN><<<grid, (BM / WM) * (BN / WN) * 32, 0, s>>>(A, B, C, M, N, K, alpha, beta);
}
