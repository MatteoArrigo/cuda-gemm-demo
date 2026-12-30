// 15_tma_ws.cuh — kernel 10's math with a Hopper-style mainloop: TMA loads + mbarrier ring + warp specialisation.
// The closest thing to a Hopper TMA/wgmma pipeline that this sm_120 part can run: it has TMA (cp.async.bulk.tensor) and
// transaction-count mbarriers (verified by scripts/tma_probe.cu) but no wgmma, so consumers still use ldmatrix + mma.sync.
//
//   warp 8 (producer, one elected lane):  for each k-tile: wait empty[s] -> expect_tx(full[s], 24 KB) -> 3 TMA boxes
//   warps 0..7 (consumers, 4 x 2 grid of contiguous 64 x 64 warp tiles, exactly kernel 10's):
//                                          wait full[s] -> ldmatrix + mma.sync over the stage -> arrive empty[s]
// What changes vs kernel 10 (cp.async):
//   * address generation + issue of the global->shared copy: 1 thread issues 3 TMA instructions per k-tile instead of
//     256 threads issuing 6 LDGSTS each (plus their address arithmetic), so the consumer warps' issue slots are free for
//     ldmatrix/mma;
//   * synchronisation: per-stage full/empty mbarriers instead of one __syncthreads per k-tile, so a consumer warp that
//     finishes a stage early does not wait for the slowest warp (it only waits for the data);
//   * swizzle in hardware: A box = 256 rows x 32 halves (64 B rows) with CU_TENSOR_MAP_SWIZZLE_64B, which is exactly
//     kernel 10's  chunk ^ ((r / 2) % 4);  B = two boxes of 32 k-rows x 64 n (128 B rows) with SWIZZLE_128B, i.e.
//     chunk ^ (k & 7) inside each 64-column half (128B swizzle spans at most 128-byte rows, so the 256-byte B rows of
//     kernel 10 are split in two). Both patterns are confirmed on this GPU by tma_probe.
// Requirements: M % 256 == 0, N % 128 == 0, K % 32 == 0 (TMA would zero-fill ragged tiles; not exercised here).
#pragma once
#include <cuda.h>

#include "common.cuh"
#include "ptx.cuh"

namespace k15 {
constexpr int BM = 256, BN = 128, BK = 32, WM = 64, WN = 64, STAGES = 4;
// CONSUMERS := mma warps, NT := + 1 producer warp
constexpr int CONSUMERS = (BM / WM) * (BN / WN), NT = (CONSUMERS + 1) * 32;
// B_BOX_N := columns per B box: 64 halves = 128 bytes, the widest row SWIZZLE_128B can cover
constexpr int B_BOX_N = 64, B_BOXES = BN / B_BOX_N;                            // B_BOXES := TMA boxes per B tile
constexpr int A_STAGE = BM * BK, B_BOX = BK * B_BOX_N, B_STAGE = B_BOXES * B_BOX; // halves
constexpr int STAGE_BYTES = (A_STAGE + B_STAGE) * 2;                           // 24 KB
constexpr size_t kSmem = (size_t)STAGES * STAGE_BYTES + 2 * STAGES * 8 + 1024; // + barriers + alignment slack

// A's swizzle is fixed for 64-byte rows (32 halves), both in the tensor map (SWIZZLE_64B) and in the ldmatrix address.
static_assert(BK == 32, "BK is tied to A's 64B swizzle");
// The B tile is loaded as whole boxes; a remainder would never be copied, and the consumers would read stale data.
static_assert(BN % B_BOX_N == 0, "BN must be a multiple of the B box width");
// A is loaded as one box per stage, and a TMA box has at most 256 elements per dimension.
static_assert(BM <= 256, "the A tile must fit in one TMA box");
// The consumer warps must cover the C tile exactly, or part of C would never be computed.
static_assert(BM % WM == 0 && BN % WN == 0, "warp tiles must divide the block tile");
// One mma covers 16 rows; one ldmatrix.x4.trans loads B for two n8 tiles.
static_assert(WM % 16 == 0 && WN % 16 == 0, "warp tile must be a multiple of 16 x 16");

__device__ __forceinline__ uint32_t saddr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(saddr(b)), "r"(n));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(saddr(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(saddr(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t phase) {
  asm volatile(
      "{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n" ::"r"(
          saddr(b)),
      "r"(phase)
      : "memory");
}
// Destination state space .shared::cta (PTX ISA 8.6+), not .shared::cluster: this kernel is launched without a cluster,
// and with ::cluster ptxas guards every TMA issue with a CTA-id check plus a cold-path call (30 extra CALL/STL SASS
// instructions, found by scripts/sass_report.py). With ::cta the producer path is just UTMALDG.
__device__ __forceinline__ void tma_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(
          saddr(dst)),
      "l"(map), "r"(c0), "r"(c1), "r"(saddr(bar))
      : "memory");
}

__global__ void __launch_bounds__(NT)
    k15_tma_ws(const __grid_constant__ CUtensorMap mapA, const __grid_constant__ CUtensorMap mapB,
               float* __restrict__ C, int M, int N, int K, float alpha, float beta) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  extern __shared__ uint8_t smem_raw[];
  // 1024-byte alignment: the 128B swizzle pattern is a function of address bits [4,10), so each box must start on a
  // 1024-byte boundary for "row" in the formula to be the row inside the box.
  uint8_t* base = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  __half* As = reinterpret_cast<__half*>(base);                        // [STAGES][BM][BK]  (TMA 64B swizzle)
  __half* Bs = As + STAGES * A_STAGE;                                  // [STAGES][B_BOXES][BK][B_BOX_N] (128B swizzle)
  uint64_t* full = reinterpret_cast<uint64_t*>(Bs + STAGES * B_STAGE); // full[s] := "slot s holds data" (TMA tx count)
  uint64_t* empty = full + STAGES;                                     // empty[s] := "all consumers done with slot s"

  const int tid = threadIdx.x, w = tid / 32, l = tid % 32;   // w := warp id, l := lane id
  const int bm = blockIdx.y, bn = blockIdx.x, numK = K / BK; // (bm, bn) := C tile, numK := number of K-tiles
  if (tid == 0) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(&full[s], 1);
      mbar_init(&empty[s], CONSUMERS);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); // visible to the async (TMA) proxy
  }
  __syncthreads();

  if (w == CONSUMERS) { // ---------------- producer warp
    if (l == 0) {
      for (int kt = 0; kt < numK; ++kt) {
        const int s = kt % STAGES;
        if (kt >= STAGES) mbar_wait(&empty[s], ((kt / STAGES) - 1) & 1); // all 8 consumers released slot s
        mbar_expect_tx(&full[s], STAGE_BYTES);
        tma_2d(As + s * A_STAGE, &mapA, kt * BK, bm * BM, &full[s]); // A box: {k, row}
        #pragma unroll
        for (int i = 0; i < B_BOXES; ++i) // B boxes: {n, k}, B_BOX_N columns each
          tma_2d(Bs + s * B_STAGE + i * B_BOX, &mapB, bn * BN + i * B_BOX_N, kt * BK, &full[s]);
      }
    }
    return;
  }
  // -------------------------------------------------------------------------------------- consumer warps (0..7)
  constexpr int MI = WM / 16, NI = WN / 8;
  // q := which ldmatrix matrix this lane addresses
  const int warp_m = w / (BN / WN), warp_n = w % (BN / WN), q = l >> 3;
  float acc[MI][NI][4] = {}; // acc[mi][ni][0..3] := c0..c3 of m16n8 tile (mi, ni), FP32
  for (int kt = 0; kt < numK; ++kt) {
    const int s = kt % STAGES;
    mbar_wait(&full[s], (kt / STAGES) & 1); // parity := how many times slot s has been filled, mod 2
    const __half* a = As + s * A_STAGE;
    const __half* b = Bs + s * B_STAGE;
    #pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      uint32_t fa[MI][4], fb[NI][2];
      #pragma unroll
      for (int mi = 0; mi < MI; ++mi) { // A: same fragment walk as kernel 10
        const int r = warp_m * WM + mi * 16 + (l & 7) + 8 * (q & 1), c = kk / 8 + (q >> 1);
        ldmatrix_x4(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], &a[r * BK + ((c ^ ((r >> 1) & 3)) * 8)]);
      }
      #pragma unroll
      for (int nj = 0; nj < NI / 2; ++nj) { // B: chunk c of the tile row -> box c/8, slot c%8 ^ k%8
        const int r = kk + (l & 7) + 8 * (q & 1), c = (warp_n * WN) / 8 + 2 * nj + (q >> 1);
        ldmatrix_x4_trans(fb[2 * nj][0], fb[2 * nj][1], fb[2 * nj + 1][0], fb[2 * nj + 1][1],
                          &b[(c >> 3) * B_BOX + r * B_BOX_N + (((c & 7) ^ (r & 7)) * 8)]);
      }
      #pragma unroll
      for (int mi = 0; mi < MI; ++mi)
        #pragma unroll
        for (int ni = 0; ni < NI; ++ni) mma_m16n8k16_f16(acc[mi][ni], fa[mi], fb[ni]);
    }
    __syncwarp();
    if (l == 0) mbar_arrive(&empty[s]); // this warp is done reading slot s
  }
  // Epilogue identical to kernel 10: float2 per (row, 2 columns), C = alpha*acc + beta*C.
  #pragma unroll
  for (int mi = 0; mi < MI; ++mi)
    #pragma unroll
    for (int ni = 0; ni < NI; ++ni)
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int row = bm * BM + warp_m * WM + mi * 16 + (l >> 2) + 8 * h; // row := global row of c[2h], c[2h+1]
        const int col = bn * BN + warp_n * WN + ni * 8 + 2 * (l & 3);       // col := global col of c[2h]
        float2* cp = reinterpret_cast<float2*>(&C[(size_t)row * N + col]);
        float2 v = make_float2(alpha * acc[mi][ni][2 * h], alpha * acc[mi][ni][2 * h + 1]);
        if (beta != 0.f) {
          const float2 o = *cp;
          v.x += beta * o.x;
          v.y += beta * o.y;
        }
        *cp = v;
      }
#endif
}

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                              const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                              CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
inline EncodeFn encoder() {
  static EncodeFn fn = [] {
    void* f = nullptr;
    cudaDriverEntryPointQueryResult q;
    CUDA_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &f, cudaEnableDefault, &q));
    if (!f) {
      fprintf(stderr, "cuTensorMapEncodeTiled unavailable\n");
      exit(1);
    }
    return reinterpret_cast<EncodeFn>(f);
  }();
  return fn;
}
// Row-major [rows][cols] FP16 tensor, box (box_rows x box_cols).
inline CUtensorMap make_map(const __half* p, int rows, int cols, int box_rows, int box_cols, CUtensorMapSwizzle sw) {
  CUtensorMap m;
  // dims := {innermost, outer} extents; strides := bytes between rows (innermost stride is implicit)
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows}, strides[1] = {(cuuint64_t)cols * 2};
  // box := TMA tile size, es := element strides
  cuuint32_t box[2] = {(cuuint32_t)box_cols, (cuuint32_t)box_rows}, es[2] = {1, 1};
  CUresult r = encoder()(&m, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, const_cast<__half*>(p), dims, strides, box, es,
                         CU_TENSOR_MAP_INTERLEAVE_NONE, sw, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                         CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) {
    fprintf(stderr, "cuTensorMapEncodeTiled failed: %d\n", (int)r);
    exit(1);
  }
  return m;
}

inline void launch(const __half* A, const __half* B, float* C, int M, int N, int K, float alpha, float beta,
                   cudaStream_t s) {
  // Tensor maps are encoded on the host; cache them so no host work lands between the timing events.
  struct Key {
    const void *a, *b;
    int m, n, k;
  };
  static Key key{nullptr, nullptr, 0, 0, 0};
  static CUtensorMap ma, mb;
  if (key.a != A || key.b != B || key.m != M || key.n != N || key.k != K) {
    ma = make_map(A, M, K, BM, BK, CU_TENSOR_MAP_SWIZZLE_64B);  // A [M][K], box 256 x 32 (64-byte rows)
    mb = make_map(B, K, N, BK, B_BOX_N, CU_TENSOR_MAP_SWIZZLE_128B); // B [K][N], box 32 x 64 (128-byte rows)
    key = {A, B, M, N, K};
  }
  static const bool ok = opt_in_smem(k15_tma_ws, kSmem);
  (void)ok;
  k15_tma_ws<<<dim3(N / BN, M / BM), NT, kSmem, s>>>(ma, mb, C, M, N, K, alpha, beta);
}
} // namespace k15
