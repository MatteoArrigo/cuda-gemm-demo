// 14_cute_mma.cuh — kernel 10's algorithm, re-expressed with CuTe (CUTLASS 3.x): layouts, tensors, TiledCopy, TiledMMA.
//
// Same algorithm, same instructions: cp.async 16 B global->shared into a STAGES-deep ring, XOR-swizzled shared memory,
// ldmatrix (.trans for B) shared->registers, mma.sync.m16n8k16 FP16 x FP16 -> FP32, alpha/beta epilogue in FP32.
// What CuTe changes is *how it is written*: every index formula of 10_mma_ptx.cuh becomes a Layout, and the
// partitioning of a tile among threads is derived from the copy/MMA atoms instead of being computed by hand.
//
// ---- the swizzles, mapped exactly onto kernel 10 (verified exhaustively by scripts/cute_swizzle_check.cu) ---------
// CuTe's Swizzle<B, M, S> acts on a linear offset o (in elements): o ^ (((o >> (M + S)) & (2^B - 1)) << M), i.e. it
// XORs B bits taken from position M+S into position M. With M = 3 the low 3 bits (8 halves = one 16-byte chunk) are
// never touched, so the swizzle permutes whole chunks, exactly like kernel 10:
//   A tile [BM][BK = 32], o = 32 r + k. Kernel 10: chunk' = chunk ^ ((r / 2) % 4)       (RPL = 2 rows per 128 B line)
//      chunk = bits [3,5) of o, (r/2) % 4 = bits [6,8) of o            -> Swizzle<2, 3, 3>
//   A tile [BM][BK = 64], o = 64 r + k. Kernel 10: chunk' = chunk ^ (r % 8)              -> Swizzle<3, 3, 3>
//   B tile [BK][BN = 128] (n contiguous), o = 128 k + n. Kernel 10: chunk' = chunk ^ (k & 7)
//      chunk = bits [3,7) of o, k & 7 = bits [7,10) of o; only the low 3 chunk bits change -> Swizzle<3, 3, 4>
//      (general BN: Swizzle<3, 3, log2(BN) - 3>)
// ---- warp tiling, mapped onto kernel 10 ---------------------------------------------------------------------------
// A plain TiledMMA with a (WARPS_M x WARPS_N) atom layout interleaves warps at 16-row / 8-column granularity. Kernel 10
// gives each warp one contiguous WM x WN tile; the M and N *permutations* below reproduce that: the TiledMMA's natural
// row index (r in atom, warp wm, repeat i) = r + 16 wm + 16 WARPS_M i is sent to r + WM wm + 16 i.
#pragma once
#include "common.cuh"
#include <cute/tensor.hpp>

namespace k14 {
using namespace cute;

constexpr int ilog2(int x) { return x <= 1 ? 0 : 1 + ilog2(x / 2); }

template <int BM_, int BN_, int BK_, int WM_, int WN_, int STAGES_> struct Cfg {
  static constexpr int WARPS_M = BM_ / WM_, WARPS_N = BN_ / WN_, NT = WARPS_M * WARPS_N * 32, STAGES = STAGES_;
  static_assert(BK_ == 32 || BK_ == 64, "A swizzle derived for BK = 32 or 64");
  static_assert(BN_ >= 64 && (BN_ & (BN_ - 1)) == 0, "B swizzle needs a power-of-two BN >= 64");
  using BM = Int<BM_>;
  using BN = Int<BN_>;
  using BK = Int<BK_>;

  // ---- shared memory: swizzled atoms tiled to (tile, STAGES) ----
  using SwA = std::conditional_t<BK_ == 32, Swizzle<2, 3, 3>, Swizzle<3, 3, 3>>;
  using SmemLayoutA = decltype(tile_to_shape(composition(SwA{}, Layout<Shape<_8, BK>, Stride<BK, _1>>{}),
                                             make_shape(BM{}, BK{}, Int<STAGES_>{}))); // (BM,BK,S) K-major
  using SmemLayoutB =
      decltype(tile_to_shape(composition(Swizzle<3, 3, ilog2(BN_) - 3>{}, Layout<Shape<BN, _8>, Stride<_1, BN>>{}),
                             make_shape(BN{}, BK{}, Int<STAGES_>{}))); // (BN,BK,S) N-major

  // ---- global -> shared: cp.async.cg 16 B (8 halves) per thread per copy ----
  using G2S = Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL<uint128_t>, half_t>;
  static constexpr int CA = BK_ / 8, CB = BN_ / 8; // 16-byte chunks per smem row
  using G2SCopyA = decltype(make_tiled_copy(G2S{}, Layout<Shape<Int<NT / CA>, Int<CA>>, Stride<Int<CA>, _1>>{},
                                            Layout<Shape<_1, _8>>{})); // threads walk k fastest (coalesced rows of A)
  using G2SCopyB = decltype(make_tiled_copy(G2S{}, Layout<Shape<Int<CB>, Int<NT / CB>>, Stride<_1, Int<CB>>>{},
                                            Layout<Shape<_8, _1>>{})); // threads walk n fastest (coalesced rows of B)

  // ---- MMA: m16n8k16 F32 += F16 x F16, WARPS_M x WARPS_N warps, contiguous WM x WN warp tiles (see header) ----
  using PermM = Layout<Shape<_16, Int<WARPS_M>, Int<WM_ / 16>>, Stride<_1, Int<WM_>, _16>>;
  using PermN = Layout<Shape<_8, Int<WARPS_N>, Int<WN_ / 8>>, Stride<_1, Int<WN_>, _8>>;
  using TiledMma = decltype(make_tiled_mma(SM80_16x8x16_F32F16F16F32_TN{},
                                           Layout<Shape<Int<WARPS_M>, Int<WARPS_N>, _1>>{}, Tile<PermM, PermN, _16>{}));
  // ---- shared -> registers: ldmatrix.x4 for A, ldmatrix.x4.trans for B (B is N-major in smem) ----
  using S2RA = Copy_Atom<SM75_U32x4_LDSM_N, half_t>;
  using S2RB = Copy_Atom<SM75_U16x8_LDSM_T, half_t>;

  static constexpr size_t kSmemBytes = (cosize(SmemLayoutA{}) + cosize(SmemLayoutB{})) * sizeof(half_t);
};

template <class C>
__global__ void __launch_bounds__(C::NT)
    k14_cute_gemm(const half_t* __restrict__ A, const half_t* __restrict__ B, float* __restrict__ Cm, int M, int N,
                  int K, float alpha, float beta) {
  // Global tensors, all row-major as in the rest of the repo. B[k][n] is viewed as an (N, K) tensor with stride (1, N).
  Tensor mA = make_tensor(make_gmem_ptr(A), make_shape(M, K), make_stride(K, Int<1>{}));
  Tensor mB = make_tensor(make_gmem_ptr(B), make_shape(N, K), make_stride(Int<1>{}, N));
  Tensor mC = make_tensor(make_gmem_ptr(Cm), make_shape(M, N), make_stride(N, Int<1>{}));
  auto tiler = make_shape(typename C::BM{}, typename C::BN{}, typename C::BK{});
  auto coord = make_coord(blockIdx.y, blockIdx.x, _); // coord := (tile-row, tile-col, all k-tiles) of this block
  Tensor gA = local_tile(mA, tiler, coord, Step<_1, X, _1>{}); // (BM, BK, k_tiles)
  Tensor gB = local_tile(mB, tiler, coord, Step<X, _1, _1>{}); // (BN, BK, k_tiles)
  Tensor gC = local_tile(mC, tiler, coord, Step<_1, _1, X>{}); // (BM, BN)

  extern __shared__ __align__(128) char smem_raw[];
  half_t* smem = reinterpret_cast<half_t*>(smem_raw);
  Tensor sA = make_tensor(make_smem_ptr(smem), typename C::SmemLayoutA{}); // (BM,BK,S)
  Tensor sB =
      make_tensor(make_smem_ptr(smem + cosize(typename C::SmemLayoutA{})), typename C::SmemLayoutB{}); // (BN,BK,S)

  typename C::G2SCopyA g2s_a;
  typename C::G2SCopyB g2s_b;
  auto ta = g2s_a.get_slice(threadIdx.x); // ta := this thread's share of the A global->shared copy
  auto tb = g2s_b.get_slice(threadIdx.x); // tb := this thread's share of the B global->shared copy
  Tensor tAgA = ta.partition_S(gA);       // (CPY, CPY_M, CPY_K, k)
  Tensor tAsA = ta.partition_D(sA);       // (CPY, CPY_M, CPY_K, S)
  Tensor tBgB = tb.partition_S(gB);       // (CPY, CPY_N, CPY_K, k)
  Tensor tBsB = tb.partition_D(sB);       // (CPY, CPY_N, CPY_K, S)

  typename C::TiledMma mma;
  auto thr = mma.get_slice(threadIdx.x);               // thr := this thread's share of the TiledMMA
  Tensor tCrA = thr.partition_fragment_A(sA(_, _, 0)); // (MMA, MMA_M, MMA_K) registers
  Tensor tCrB = thr.partition_fragment_B(sB(_, _, 0)); // (MMA, MMA_N, MMA_K) registers
  Tensor tCgC = thr.partition_C(gC);                   // tCgC := the C elements this thread writes (global)
  Tensor acc = thr.partition_fragment_C(gC);           // acc := FP32 accumulators, same shape as tCgC
  clear(acc);

  auto s2r_a = make_tiled_copy_A(typename C::S2RA{}, mma);
  auto sa = s2r_a.get_slice(threadIdx.x);
  auto s2r_b = make_tiled_copy_B(typename C::S2RB{}, mma);
  auto sb = s2r_b.get_slice(threadIdx.x);
  Tensor tXsA = sa.partition_S(sA); // tXsA := smem source of the ldmatrix copies for A
  Tensor tXrA = sa.retile_D(tCrA);  // tXrA := tCrA viewed with the ldmatrix copy's layout
  Tensor tXsB = sb.partition_S(sB); // tXsB := smem source of the ldmatrix.trans copies for B
  Tensor tXrB = sb.retile_D(tCrB);  // tXrB := tCrB viewed with the ldmatrix copy's layout

  constexpr int S = C::STAGES;
  const int k_tiles = size<3>(tAgA); // k_tiles := number of K-tiles
  CUTE_UNROLL
  for (int s = 0; s < S - 1; ++s) {
    if (s < k_tiles) {
      copy(g2s_a, tAgA(_, _, _, s), tAsA(_, _, _, s));
      copy(g2s_b, tBgB(_, _, _, s), tBsB(_, _, _, s));
    }
    cute::cp_async_fence();
  }
  for (int kt = 0; kt < k_tiles; ++kt) {
    cute::cp_async_wait<S - 2>();
    __syncthreads();           // tile kt visible to all warps; slot (kt-1)%S free for reuse
    const int nx = kt + S - 1; // nx := K-tile to prefetch now
    if (nx < k_tiles) {
      copy(g2s_a, tAgA(_, _, _, nx), tAsA(_, _, _, nx % S));
      copy(g2s_b, tBgB(_, _, _, nx), tBsB(_, _, _, nx % S));
    }
    cute::cp_async_fence();
    const int st = kt % S; // st := ring slot holding tile kt
    CUTE_UNROLL
    for (int kb = 0; kb < size<2>(tCrA); ++kb) { // BK / 16 k-steps
      copy(s2r_a, tXsA(_, _, kb, st), tXrA(_, _, kb));
      copy(s2r_b, tXsB(_, _, kb, st), tXrB(_, _, kb));
      gemm(mma, tCrA(_, _, kb), tCrB(_, _, kb), acc);
    }
  }
  // Epilogue: C = alpha * acc + beta * C (FP32), same contract as kernel 10.
  CUTE_UNROLL
  for (int i = 0; i < size(acc); ++i) tCgC(i) = beta == 0.f ? alpha * acc(i) : alpha * acc(i) + beta * tCgC(i);
}

template <int BM, int BN, int BK, int WM, int WN, int STAGES>
inline void launch(const __half* A, const __half* B, float* C, int M, int N, int K, float alpha, float beta,
                   cudaStream_t s) {
  using Cf = Cfg<BM, BN, BK, WM, WN, STAGES>;
  auto kern = k14_cute_gemm<Cf>;
  static const bool ok = opt_in_smem(kern, Cf::kSmemBytes);
  (void)ok;
  dim3 grid(N / BN, M / BM);
  kern<<<grid, Cf::NT, Cf::kSmemBytes, s>>>(reinterpret_cast<const half_t*>(A), reinterpret_cast<const half_t*>(B), C,
                                            M, N, K, alpha, beta);
}
} // namespace k14
