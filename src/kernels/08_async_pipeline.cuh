// 08_async_pipeline.cuh — cp.async multi-stage pipeline (FP32).
//
// Tiles: BM=BN=128, BK=16, 256 threads, warp tile 32x64, thread 8x8 (same hierarchy as kernel 7).
// Shared memory is a ring of STAGES buffers {As[BM][BK], Bs[BK][BN]} (16 KB each).
//
// A is NOT transposed here: cp.async copies bytes verbatim, so As keeps the global layout
// As[m][k] (k contiguous). Instead each thread reads float4 along k (4 consecutive k of one
// row) -> 8 rows x 1 LDS.128 serves 4 k-steps.
// Bank conflicts (found with ncu, l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld = 135 M
// without padding): lane groups lane_m and lane_m+1 read rows 4 apart. With a 16-float row
// (64 B) that is 256 B = 2 x 128 B, i.e. identical banks -> 2-way conflict. Padding the row to
// BK+4 floats (80 B, still 16 B aligned for cp.async) makes the row stride 320 B = 64 B mod 128:
// the two groups land on different halves of the 32 banks (PAD=4; PAD=0 is the unpadded version).
// Trade-off measured with ncu: padding removes the conflicts but grows the stage by 4 KB, so a
// 3-stage block needs 55 KB instead of 49 KB and only ONE block fits in the 100 KB of an SM
// (occupancy limit 2 -> 1). See docs/ncu_findings.md.
//
// Pipeline (S = STAGES, tiles numbered kt = 0 .. K/BK-1):
//   prologue: issue tiles 0..S-2, one commit group each
//   loop kt:  wait_group<S-2>   -> my copies of tile kt have landed
//             __syncthreads()   -> everyone's copies of tile kt visible; also everyone is done
//                                  computing tile kt-1, whose buffer ((kt-1)%S == (kt+S-1)%S) is
//                                  about to be overwritten
//             issue tile kt+S-1 (always commit a group, even an empty one, to keep counting right)
//             compute tile kt   (overlaps with the S-1 copies in flight)
// S=2 is classic double buffering; S=3,4 keep more loads in flight.
#pragma once
#include "common.cuh"
#include "ptx.cuh"

template <int BM, int BN, int BK, int WM, int WN, int STAGES, int PAD>
__global__ void __launch_bounds__((BM / WM) * (BN / WN) * 32)
    k08_async(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int M, int N, int K,
              float alpha, float beta) {
  constexpr int WARPS_N = BN / WN, NT = (BM / WM) * WARPS_N * 32; // WARPS_N := warps along N, NT := threads per block
  constexpr int LANES_N = 8, LANES_M = 4;
  // WMITER / WNITER := 16x32 warp passes along M / N
  constexpr int WMITER = WM / (LANES_M * 4), WNITER = WN / (LANES_N * 4);
  constexpr int BKP = BK + PAD;                        // padded row stride of the A tile (floats), see header
  constexpr int A_STAGE = BM * BKP, B_STAGE = BK * BN; // A_STAGE / B_STAGE := floats per ring slot
  constexpr int A_F4 = BM * BK / 4 / NT, B_F4 = BK * BN / 4 / NT; // float4 copies per thread
  static_assert(BM * BK / 4 % NT == 0 && BK * BN / 4 % NT == 0, "tile copies must divide evenly");
  static_assert(BK % 4 == 0, "k is consumed 4 at a time");
  extern __shared__ __align__(16) float smem[];
  float* As = smem;                    // [STAGES][BM][BK]
  float* Bs = smem + STAGES * A_STAGE; // [STAGES][BK][BN]

  const int tid = threadIdx.x, w = tid / 32, l = tid % 32; // w := warp id, l := lane id
  const int warp_m = w / WARPS_N, warp_n = w % WARPS_N;    // (warp_m, warp_n) := warp position in the block tile
  const int lane_m = l / LANES_N, lane_n = l % LANES_N;    // (lane_m, lane_n) := lane position in the 4 x 8 lane grid
  const float* Ablk = A + (size_t)blockIdx.y * BM * K;
  const float* Bblk = B + (size_t)blockIdx.x * BN;

  // Issue the async copies of K-tile `kt` into ring slot `slot`.
  auto load_tile = [&](int slot, int kt) {
    #pragma unroll
    for (int i = 0; i < A_F4; ++i) {
      int idx = tid + i * NT, row = idx / (BK / 4), c4 = idx % (BK / 4); // row, c4 := A tile row / float4 col
      cp_async16(&As[slot * A_STAGE + row * BKP + c4 * 4], &Ablk[(size_t)row * K + kt * BK + c4 * 4]);
    }
    #pragma unroll
    for (int i = 0; i < B_F4; ++i) {
      int idx = tid + i * NT, row = idx / (BN / 4), c4 = idx % (BN / 4); // row, c4 := B tile row / float4 col
      cp_async16(&Bs[slot * B_STAGE + row * BN + c4 * 4], &Bblk[(size_t)(kt * BK + row) * N + c4 * 4]);
    }
  };

  const int numK = K / BK; // numK := number of K-tiles
  #pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < numK) load_tile(s, s);
    cp_async_commit();
  }

  float acc[WMITER][WNITER][4][4] = {}; // acc[wm][wn][i][j] := output (i, j) of sub-tile (wm, wn)
  for (int kt = 0; kt < numK; ++kt) {
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    if (kt + STAGES - 1 < numK) load_tile((kt + STAGES - 1) % STAGES, kt + STAGES - 1);
    cp_async_commit();

    const float* a = As + (kt % STAGES) * A_STAGE; // a := ring slot holding A tile kt
    const float* b = Bs + (kt % STAGES) * B_STAGE; // b := ring slot holding B tile kt
    #pragma unroll
    for (int kk = 0; kk < BK; kk += 4) {
      float ra[WMITER * 4][4]; // [row][k offset 0..3]
      #pragma unroll
      for (int wm = 0; wm < WMITER; ++wm)
        #pragma unroll
        for (int i = 0; i < 4; ++i)
          *reinterpret_cast<float4*>(ra[wm * 4 + i]) =
              *reinterpret_cast<const float4*>(&a[(warp_m * WM + wm * (LANES_M * 4) + lane_m * 4 + i) * BKP + kk]);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float rb[WNITER][4]; // rb[wn] := B row kk + j, 4 cols of sub-tile col wn
        #pragma unroll
        for (int wn = 0; wn < WNITER; ++wn)
          *reinterpret_cast<float4*>(rb[wn]) =
              *reinterpret_cast<const float4*>(&b[(kk + j) * BN + warp_n * WN + wn * (LANES_N * 4) + lane_n * 4]);
        #pragma unroll
        for (int wm = 0; wm < WMITER; ++wm)
          #pragma unroll
          for (int wn = 0; wn < WNITER; ++wn)
            #pragma unroll
            for (int i = 0; i < 4; ++i)
              #pragma unroll
              for (int c = 0; c < 4; ++c) acc[wm][wn][i][c] += ra[wm * 4 + i][j] * rb[wn][c];
      }
    }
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

template <int STAGES, int PAD = 0>
inline void launch_k08(const float* A, const float* B, float* C, int M, int N, int K, float alpha, float beta,
                       cudaStream_t s) {
  constexpr int BM = 128, BN = 128, BK = 16, WM = 32, WN = 64;
  constexpr size_t smem = (size_t)STAGES * (BM * (BK + PAD) + BK * BN) * sizeof(float);
  auto kern = k08_async<BM, BN, BK, WM, WN, STAGES, PAD>;
  static const bool smem_ok = opt_in_smem(kern, smem);
  (void)smem_ok;
  dim3 grid(cdiv(N, BN), cdiv(M, BM));
  kern<<<grid, (BM / WM) * (BN / WN) * 32, smem, s>>>(A, B, C, M, N, K, alpha, beta);
}
