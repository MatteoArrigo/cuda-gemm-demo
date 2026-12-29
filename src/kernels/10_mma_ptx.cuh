// 10_mma_ptx.cuh — Tensor Cores with inline PTX: cp.async + ldmatrix + mma.sync.m16n8k16.
//
// Template tiles (defaults 128x128x32, warp tile 64x32, 4 stages, 256 threads):
//   MI = WM/16 row-fragments (m16), NI = WN/8 column-fragments (n8) per warp  -> MI*NI mma per k16.
//
// ---- shared-memory layout & swizzle (the part that matters) --------------------------------
// Both tiles are stored as 16-byte "chunks" (8 halves). ldmatrix makes each group of 8 lanes read
// 8 rows x 16 B; the 8 chunks must fall in 8 DIFFERENT 16-byte slots of the 128-byte bank line
// (32 banks x 4 B) or the access is split in several wavefronts.
//   As[BM][BK] (row-major, k contiguous), row = BK*2 bytes = CA chunks (CA = BK/8 = 4 for BK=32).
//     rows are 64 B apart, so rows r and r+2 hit the same banks -> 4-way conflict when unswizzled.
//     Physical chunk = c ^ ((r / RPL) % CA), RPL = rows per 128B line = max(1, 8/CA)   (=2 here).
//     For 8 consecutive rows the pair ((r%RPL), swizzled chunk) is a bijection onto 8 slots.
//   Bs[BK][BN] (row-major, n contiguous), row = BN*2 bytes = CB chunks (CB = 16): every row starts
//     on the same bank -> 8-way conflict unswizzled.  Physical chunk = c ^ (r & 7): 8 consecutive
//     rows land in 8 different (chunk mod 8) slots.
// cp.async writes whole 16 B chunks, so the swizzle is applied to the *destination* address only;
// global reads stay perfectly coalesced.
//
// ---- fragment mapping used by ldmatrix (see ptx.cuh) ---------------------------------------
// A fragment (16 x 16, row-major) with ldmatrix.x4, lane l -> matrix q = l/8, row-in-matrix l%8:
//     q=0: rows 0-7,  k 0-7     q=1: rows 8-15, k 0-7     q=2: rows 0-7, k 8-15   q=3: rows 8-15, k 8-15
//   => row = (l%8) + 8*(q&1),  k-chunk = kk/8 + (q>>1).   The 4 output regs are exactly a0..a3 of mma.
// B fragment: B tile is [k][n]; mma wants, per lane, B[k = 2*(l%4)+{0,1} (+8)][n = l/4]. ldmatrix
//   .trans of an 8(k) x 8(n) block delivers exactly that. x4 covers two n8 tiles:
//     q=0: k 0-7, n 0-7   q=1: k 8-15, n 0-7   q=2: k 0-7, n 8-15   q=3: k 8-15, n 8-15
//   => krow = kk + (l%8) + 8*(q&1),  n-chunk = (warp_n*WN)/8 + 2*nj + (q>>1).
// Accumulator layout of m16n8: c0,c1 -> row l/4, cols 2*(l%4)+{0,1};  c2,c3 -> row l/4+8.
#pragma once
#include "common.cuh"
#include "ptx.cuh"

// tanh-approximation GELU (GPT-2 / PyTorch approximate="tanh").
__device__ __forceinline__ float gelu_tanh(float x) {
  return 0.5f * x * (1.f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
}

// Template extras (all default to the original behaviour):
//   EDGE  : handle M not a multiple of BM, N of BN, K of BK. Out-of-range 16 B chunks are zero-filled
//           (cp.async src-size 0) so they add 0 to the accumulators; epilogue stores are guarded.
//           Requires N % 8 == 0 and K % 8 == 0 (16-byte aligned rows for cp.async / vector stores);
//           M can be anything. This is the same alignment rule cuBLAS imposes for tensor-op paths.
//   GROUP : 0 = row-major block order. >0 = "grouped" order: a 1-D grid is decoded so that consecutive
//           block ids walk GROUP tile-rows down a tile-column before moving right. Concurrently running
//           blocks then share a small set of A row-panels and B column-panels -> better L2 reuse.
//   EPI   : 0 = C = alpha*AB + beta*C ;  1 = C = relu(alpha*AB + beta*C + bias[col])  (fused epilogue).
//           FP16-output epilogues for chaining GEMMs in a transformer layer (write Ch, ignore C/beta):
//           2 = Ch = alpha*AB + bias[col] ;  3 = Ch = gelu_tanh(alpha*AB + bias[col]) ;
//           4 = Ch = alpha*AB + bias[col] + Res[row][col]   (residual connection, Res is FP16 [M][N]).
template <int BM, int BN, int BK, int WM, int WN, int STAGES, bool EDGE = false, int GROUP = 0, int EPI = 0>
__global__ void __launch_bounds__((BM / WM) * (BN / WN) * 32)
    k10_mma(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C,
            const float* __restrict__ bias, int M, int N, int K, float alpha, float beta,
            __half* __restrict__ Ch = nullptr, const __half* __restrict__ biash = nullptr,
            const __half* __restrict__ Res = nullptr) {
  constexpr int WARPS_N = BN / WN, NT = (BM / WM) * WARPS_N * 32; // WARPS_N := warps along N, NT := threads per block
  constexpr int MI = WM / 16, NI = WN / 8;                        // MI x NI := m16n8 mma tiles per warp
  constexpr int CA = BK / 8, CB = BN / 8;                         // 16-byte chunks per smem row
  constexpr int RPL = (8 / CA) > 1 ? (8 / CA) : 1;                // RPL := A rows per 128-byte bank line
  constexpr int A_STAGE = BM * BK, B_STAGE = BK * BN;             // halves per stage
  constexpr int A_CP = BM * BK / 8 / NT, B_CP = BK * BN / 8 / NT; // A_CP / B_CP := 16 B cp.async per thread per tile
  static_assert(BM * BK / 8 % NT == 0 && BK * BN / 8 % NT == 0, "tile copies must divide evenly");
  static_assert(NI % 2 == 0 && BK % 16 == 0 && CB >= 8, "ldmatrix.x4.trans covers two n8 tiles");
  extern __shared__ __align__(128) __half smem_h[];
  __half* As = smem_h;                    // [STAGES][BM][BK] (swizzled)
  __half* Bs = smem_h + STAGES * A_STAGE; // [STAGES][BK][BN] (swizzled)

  const int tid = threadIdx.x, w = tid / 32, l = tid % 32; // w := warp id, l := lane id
  const int warp_m = w / WARPS_N, warp_n = w % WARPS_N;    // (warp_m, warp_n) := warp position in the block tile
  // Which C tile does this block own?
  int bm_idx = blockIdx.y, bn_idx = blockIdx.x; // (bm_idx, bn_idx) := tile-row / tile-column of C
  if constexpr (GROUP > 0) {
    const int gm = cdiv(M, BM), gn = cdiv(N, BN);
    // width := blocks per group, grp := group id, first := its first tile-row
    const int width = GROUP * gn, grp = blockIdx.x / width, first = grp * GROUP;
    // gsz := tile-rows in this group (last may be short), r := id inside it
    const int gsz = min(gm - first, GROUP), r = blockIdx.x % width;
    bm_idx = first + r % gsz; // walk down GROUP tile-rows ...
    bn_idx = r / gsz;         // ... then step to the next tile-column
  }
  const __half* Ablk = A + (size_t)bm_idx * BM * K; // Ablk := first row of this block's A row-panel
  const __half* Bblk = B + (size_t)bn_idx * BN;     // Bblk := first column of this block's B column-panel

  auto swzA = [](int r, int c) { return (c ^ ((r / RPL) % CA)) * 8; }; // -> half offset in row
  auto swzB = [](int r, int c) { return (c ^ (r & 7)) * 8; };          // -> half offset in row

  auto load_tile = [&](int slot, int kt) {
    #pragma unroll
    for (int i = 0; i < A_CP; ++i) {
      int idx = tid + i * NT, r = idx / CA, c = idx % CA; // (r, c) := A tile row / logical 16 B chunk
      if constexpr (EDGE) {
        const bool ok = (bm_idx * BM + r < M) && (kt * BK + c * 8 < K); // ok := chunk lies inside A (else zero-fill)
        cp_async16_zfill(&As[slot * A_STAGE + r * BK + swzA(r, c)], ok ? &Ablk[(size_t)r * K + kt * BK + c * 8] : A,
                         ok);
      } else {
        cp_async16(&As[slot * A_STAGE + r * BK + swzA(r, c)], &Ablk[(size_t)r * K + kt * BK + c * 8]);
      }
    }
    #pragma unroll
    for (int i = 0; i < B_CP; ++i) {
      int idx = tid + i * NT, r = idx / CB, c = idx % CB; // (r, c) := B tile row / logical 16 B chunk
      if constexpr (EDGE) {
        const bool ok = (kt * BK + r < K) && (bn_idx * BN + c * 8 < N); // ok := chunk lies inside B (else zero-fill)
        cp_async16_zfill(&Bs[slot * B_STAGE + r * BN + swzB(r, c)], ok ? &Bblk[(size_t)(kt * BK + r) * N + c * 8] : B,
                         ok);
      } else {
        cp_async16(&Bs[slot * B_STAGE + r * BN + swzB(r, c)], &Bblk[(size_t)(kt * BK + r) * N + c * 8]);
      }
    }
  };

  const int numK = cdiv(K, BK); // numK := number of K-tiles (last one may be partial with EDGE)
  #pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < numK) load_tile(s, s);
    cp_async_commit();
  }

  float acc[MI][NI][4] = {}; // acc[mi][ni][0..3] := c0..c3 of m16n8 tile (mi, ni), FP32
  const int q = l >> 3;      // which of the 4 ldmatrix matrices this lane addresses
  for (int kt = 0; kt < numK; ++kt) {
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    if (kt + STAGES - 1 < numK) load_tile((kt + STAGES - 1) % STAGES, kt + STAGES - 1);
    cp_async_commit();

    const __half* a = As + (kt % STAGES) * A_STAGE; // a := ring slot holding A tile kt
    const __half* b = Bs + (kt % STAGES) * B_STAGE; // b := ring slot holding B tile kt
    #pragma unroll
    for (int kk = 0; kk < BK; kk += 16) { // kk := first k of the current k16 mma step
      uint32_t fa[MI][4], fb[NI][2];      // fa[mi] := A regs a0..a3, fb[ni] := B regs b0..b1 (2 halves each)
      #pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        int r = warp_m * WM + mi * 16 + (l & 7) + 8 * (q & 1); // r := A tile row whose address this lane supplies
        int c = kk / 8 + (q >> 1);                             // c := logical k-chunk of that row
        ldmatrix_x4(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], &a[r * BK + swzA(r, c)]);
      }
      #pragma unroll
      for (int nj = 0; nj < NI / 2; ++nj) {
        int r = kk + (l & 7) + 8 * (q & 1);            // r := B tile row (k) whose address this lane supplies
        int c = (warp_n * WN) / 8 + 2 * nj + (q >> 1); // c := logical n-chunk of that row
        ldmatrix_x4_trans(fb[2 * nj][0], fb[2 * nj][1], fb[2 * nj + 1][0], fb[2 * nj + 1][1], &b[r * BN + swzB(r, c)]);
      }
      #pragma unroll
      for (int mi = 0; mi < MI; ++mi)
        #pragma unroll
        for (int ni = 0; ni < NI; ++ni) mma_m16n8k16_f16(acc[mi][ni], fa[mi], fb[ni]);
    }
  }

  // Epilogue: each lane owns 2 adjacent columns of two rows per (mi, ni) -> float2 accesses.
  #pragma unroll
  for (int mi = 0; mi < MI; ++mi)
    #pragma unroll
    for (int ni = 0; ni < NI; ++ni)
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = bm_idx * BM + warp_m * WM + mi * 16 + (l >> 2) + 8 * h; // r := global row of c[2h], c[2h+1]
        const int c = bn_idx * BN + warp_n * WN + ni * 8 + (l & 3) * 2; // c := global col of c[2h] (c+1 for c[2h+1])
        if (EDGE && (r >= M || c >= N)) continue;
        if constexpr (EPI >= 2) { // FP16-output epilogues (fused bias / GELU / residual)
          float x = alpha * acc[mi][ni][2 * h + 0] + __half2float(biash[c]);
          float y = alpha * acc[mi][ni][2 * h + 1] + __half2float(biash[c + 1]);
          if constexpr (EPI == 3) {
            x = gelu_tanh(x);
            y = gelu_tanh(y);
          }
          if constexpr (EPI == 4) {
            float2 rr = __half22float2(*reinterpret_cast<const __half2*>(&Res[(size_t)r * N + c]));
            x += rr.x;
            y += rr.y;
          }
          *reinterpret_cast<__half2*>(&Ch[(size_t)r * N + c]) = __floats2half2_rn(x, y);
          continue;
        }
        float2* cp = reinterpret_cast<float2*>(&C[(size_t)r * N + c]);
        float2 o = (beta != 0.f) ? *cp : make_float2(0.f, 0.f);
        o.x = alpha * acc[mi][ni][2 * h + 0] + beta * o.x;
        o.y = alpha * acc[mi][ni][2 * h + 1] + beta * o.y;
        if constexpr (EPI == 1) { // fused bias + ReLU: no extra pass over C
          o.x = fmaxf(o.x + bias[c], 0.f);
          o.y = fmaxf(o.y + bias[c + 1], 0.f);
        }
        *cp = o;
      }
}

// Separate bias+ReLU pass, used only as the UNFUSED comparison: reads and writes all of C again.
__global__ void bias_relu_kernel(float* C, const float* __restrict__ bias, int M, int N) {
  size_t i = (blockIdx.x * (size_t)blockDim.x + threadIdx.x) * 4; // N % 4 == 0
  if (i >= (size_t)M * N) return;
  float4 v = *reinterpret_cast<float4*>(&C[i]);
  const int c = (int)(i % N); // c := column of v.x (bias index)
  v.x = fmaxf(v.x + bias[c], 0.f);
  v.y = fmaxf(v.y + bias[c + 1], 0.f);
  v.z = fmaxf(v.z + bias[c + 2], 0.f);
  v.w = fmaxf(v.w + bias[c + 3], 0.f);
  *reinterpret_cast<float4*>(&C[i]) = v;
}

template <int BM = 256, int BN = 128, int BK = 32, int WM = 64, int WN = 64, int STAGES = 3, // defaults = tuned winner
          int GROUP = 0, int EPI = 0>
inline void launch_k10(const __half* A, const __half* B, float* C, int M, int N, int K, float alpha, float beta,
                       cudaStream_t s, const float* bias = nullptr, __half* Ch = nullptr, const __half* biash = nullptr,
                       const __half* Res = nullptr) {
  constexpr size_t smem = (size_t)STAGES * (BM * BK + BK * BN) * sizeof(__half); // smem := bytes for the whole ring
  auto fast = k10_mma<BM, BN, BK, WM, WN, STAGES, false, GROUP, EPI>;            // tile-aligned shapes: no predication
  auto edge = k10_mma<BM, BN, BK, WM, WN, STAGES, true, GROUP, EPI>;
  static const bool smem_ok = opt_in_smem(fast, smem) && opt_in_smem(edge, smem);
  (void)smem_ok;
  const bool aligned = (M % BM == 0) && (N % BN == 0) && (K % BK == 0); // aligned := no partial tiles -> fast kernel
  const int gm = cdiv(M, BM), gn = cdiv(N, BN);
  const dim3 grid = GROUP > 0 ? dim3(gm * gn) : dim3(gn, gm); // grid := 1-D (decoded in-kernel) or 2-D
  (aligned ? fast : edge)<<<grid, (BM / WM) * (BN / WN) * 32, smem, s>>>(A, B, C, bias, M, N, K, alpha, beta, Ch, biash,
                                                                         Res);
}

// Unfused reference for the fusion experiment: GEMM, then a second kernel for bias + ReLU.
inline void launch_k10_unfused_bias_relu(const __half* A, const __half* B, float* C, int M, int N, int K, float alpha,
                                         float beta, cudaStream_t s, const float* bias) {
  launch_k10<>(A, B, C, M, N, K, alpha, beta, s);
  bias_relu_kernel<<<(unsigned)(((size_t)M * N / 4 + 255) / 256), 256, 0, s>>>(C, bias, M, N);
}

// FP16-in / FP16-out GEMM with a fused epilogue, for chaining GEMMs (Y = epi(X W + bias [, residual])).
//   epi: 2 = bias, 3 = bias + GELU, 4 = bias + residual.  X [M,K], W [K,N] row-major, bias [N] FP16.
inline void gemm_f16_out(const __half* X, const __half* W, __half* Y, int M, int N, int K, int epi, const __half* bias,
                         const __half* residual, cudaStream_t s) {
  switch (epi) {
    case 2:
      launch_k10<256, 128, 32, 64, 64, 3, 0, 2>(X, W, nullptr, M, N, K, 1.f, 0.f, s, nullptr, Y, bias, nullptr);
      break;
    case 3:
      launch_k10<256, 128, 32, 64, 64, 3, 0, 3>(X, W, nullptr, M, N, K, 1.f, 0.f, s, nullptr, Y, bias, nullptr);
      break;
    case 4:
      launch_k10<256, 128, 32, 64, 64, 3, 0, 4>(X, W, nullptr, M, N, K, 1.f, 0.f, s, nullptr, Y, bias, residual);
      break;
    default: fprintf(stderr, "gemm_f16_out: unknown epilogue %d (2, 3 or 4)\n", epi); exit(2);
  }
}
