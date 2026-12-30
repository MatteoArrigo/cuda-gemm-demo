// 06_vectorized.cuh — float4 global loads, A transposed in shared memory, conflict-free layout.
//
// Same block structure as kernel 5 (BM=BN=128, BK=8, 8x8 per thread, 256 threads) but:
//
// (1) Global -> shared with 128-bit loads (LDG.E.128).
//       A: BM*BK/4 = 256 float4 -> one per thread:  row = tid / (BK/4),  c4 = tid % (BK/4)
//          v = A[(by*BM+row)*K + t + 4*c4 .. +3]   (4 consecutive k of one row)
//       B: BK*BN/4 = 256 float4:                    brow = tid / (BN/4), bc4 = tid % (BN/4)
//
// (2) A is stored TRANSPOSED:  As[k][m]  (row stride LDA = BM + 4, i.e. padded).
//     Why: in the inner loop a thread needs 4 consecutive m for one k. With As[m][k] those are
//     BK floats apart (4 separate LDS, same bank). With As[k][m] they are contiguous -> one
//     LDS.128. The 4 scalar transposing stores As[(4*c4+j)*LDA + row] would be 2-way bank
//     conflicted with stride BM (BM*4 B = multiple of 128 B => bank = row % 32 for both c4);
//     the +4 pad moves k by 4 banks per row of As, so lanes (c4=0,1) land 16 banks apart.
//
// (3) Thread -> output mapping chosen so the LDS.128 are conflict-free. Thread (ty, tx),
//     ty = tid/16, tx = tid%16, owns two 4-row bands x two 4-col bands:
//         rows  ty*4 + {0..3}   and  BM/2 + ty*4 + {0..3}
//         cols  tx*4 + {0..3}   and  BN/2 + tx*4 + {0..3}
//     A 128-bit LDS is serviced per quarter-warp (8 lanes). For Bs[k][tx*4..+3], 8 lanes
//     (tx..tx+7) read 8 x 16 B = 128 contiguous bytes: all 32 banks once, no conflict.
//     For As the 8 lanes of a quarter-warp share ty -> same address -> broadcast.
#pragma once
#include "common.cuh"

template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM / TM) * (BN / TN))
    k06_vectorized(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int M, int N, int K,
                   float alpha, float beta) {
  static_assert(TM == 8 && TN == 8, "mapping below assumes two 4-wide bands per dimension");
  constexpr int NT = (BM / TM) * (BN / TN);
  constexpr int LDA = BM + 4;                           // padded row stride of transposed A tile
  constexpr int A_F4 = BM * BK / 4, B_F4 = BK * BN / 4; // A_F4 / B_F4 := float4 vectors in one A / B tile
  static_assert(A_F4 == NT && B_F4 == NT, "one float4 per thread per tile");
  __shared__ __align__(16) float As[BK * LDA]; // As[k*LDA + m]
  __shared__ __align__(16) float Bs[BK * BN];  // Bs[k*BN + n]

  const int tid = threadIdx.x;
  const int tx = tid % (BN / TN), ty = tid / (BN / TN); // ty := 4-row band index, tx := 4-col band index (see (3))
  const float* Ablk = A + (size_t)blockIdx.y * BM * K;
  const float* Bblk = B + (size_t)blockIdx.x * BN;
  const int a_row = tid / (BK / 4), a_c4 = tid % (BK / 4); // (a_row, a_c4) := row and float4 column of A I load
  const int b_row = tid / (BN / 4), b_c4 = tid % (BN / 4); // (b_row, b_c4) := row and float4 column of B I load

  float acc[TM][TN] = {}; // acc[i][j] := output (row band i/4, col band j/4), see mapping (3)
  float ra[TM], rb[TN];   // ra := 8 A values (two 4-row bands), rb := 8 B values (two 4-col bands)
  for (int t = 0; t < K; t += BK) {
    float4 va = *reinterpret_cast<const float4*>(&Ablk[(size_t)a_row * K + t + 4 * a_c4]);
    As[(4 * a_c4 + 0) * LDA + a_row] = va.x; // transpose while storing
    As[(4 * a_c4 + 1) * LDA + a_row] = va.y;
    As[(4 * a_c4 + 2) * LDA + a_row] = va.z;
    As[(4 * a_c4 + 3) * LDA + a_row] = va.w;
    *reinterpret_cast<float4*>(&Bs[b_row * BN + 4 * b_c4]) =
        *reinterpret_cast<const float4*>(&Bblk[(size_t)(t + b_row) * N + 4 * b_c4]);
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < BK; ++k) {
      *reinterpret_cast<float4*>(&ra[0]) = *reinterpret_cast<const float4*>(&As[k * LDA + ty * 4]);
      *reinterpret_cast<float4*>(&ra[4]) = *reinterpret_cast<const float4*>(&As[k * LDA + BM / 2 + ty * 4]);
      *reinterpret_cast<float4*>(&rb[0]) = *reinterpret_cast<const float4*>(&Bs[k * BN + tx * 4]);
      *reinterpret_cast<float4*>(&rb[4]) = *reinterpret_cast<const float4*>(&Bs[k * BN + BN / 2 + tx * 4]);
      #pragma unroll
      for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] += ra[i] * rb[j];
    }
    __syncthreads();
  }
  // Epilogue: each (i-band, j-band) is a 4-wide contiguous run -> float4 load/store of C.
  #pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int r = (i < 4) ? ty * 4 + i : BM / 2 + ty * 4 + (i - 4); // r := tile row of acc[i][*]
    #pragma unroll
    for (int jb = 0; jb < 2; ++jb) {
      const int c = jb * (BN / 2) + tx * 4; // c := first tile column of col band jb
      float4* cp = reinterpret_cast<float4*>(&C[((size_t)blockIdx.y * BM + r) * N + (size_t)blockIdx.x * BN + c]);
      float4 o = (beta != 0.f) ? *cp : make_float4(0, 0, 0, 0);
      o.x = alpha * acc[i][jb * 4 + 0] + beta * o.x;
      o.y = alpha * acc[i][jb * 4 + 1] + beta * o.y;
      o.z = alpha * acc[i][jb * 4 + 2] + beta * o.z;
      o.w = alpha * acc[i][jb * 4 + 3] + beta * o.w;
      *cp = o;
    }
  }
}

inline void launch_k06(const float* A, const float* B, float* C, int M, int N, int K, float alpha, float beta,
                       cudaStream_t s) {
  constexpr int BM = 128, BN = 128, BK = 8, TM = 8, TN = 8;
  dim3 grid(cdiv(N, BN), cdiv(M, BM));
  k06_vectorized<BM, BN, BK, TM, TN><<<grid, (BM / TM) * (BN / TN), 0, s>>>(A, B, C, M, N, K, alpha, beta);
}
