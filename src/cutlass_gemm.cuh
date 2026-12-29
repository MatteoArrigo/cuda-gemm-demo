// cutlass_gemm.cuh — CUTLASS device-level GEMM baseline for Part 2 (FP16 in, FP32 out/accumulate).
// Uses the classic (2.x-style) cutlass::gemm::device::Gemm with an SM80 tensor-op configuration,
// which runs unchanged on newer GPUs because it only needs mma.sync.m16n8k16 + cp.async.
// All matrices are row-major, matching the rest of the repo, so no transposition trick is needed.
// Tile shapes (128x128x32, warp 64x64x32, 3 stages) are CUTLASS's stock SM80 f16 choice.
#pragma once
#include "common.cuh"
#include <cutlass/gemm/device/gemm.h>

using CutlassGemm = cutlass::gemm::device::Gemm<cutlass::half_t, cutlass::layout::RowMajor, // A
                                                cutlass::half_t, cutlass::layout::RowMajor, // B
                                                float, cutlass::layout::RowMajor,           // C / D
                                                float,                                      // accumulator
                                                cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
                                                cutlass::gemm::GemmShape<128, 128, 32>, // threadblock tile
                                                cutlass::gemm::GemmShape<64, 64, 32>,   // warp tile
                                                cutlass::gemm::GemmShape<16, 8, 16>,    // mma instruction
                                                cutlass::epilogue::thread::LinearCombination<float, 1, float, float>,
                                                cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 3>;

inline void cutlass_gemm_f16(const __half* A, const __half* B, float* C, int M, int N, int K, float alpha, float beta,
                             cudaStream_t s) {
  static CutlassGemm op;     // op := the CUTLASS operator (stateless, reused across calls)
  static void* ws = nullptr; // no split-K -> no workspace needed
  typename CutlassGemm::Arguments args({M, N, K}, {reinterpret_cast<const cutlass::half_t*>(A), K},
                                       {reinterpret_cast<const cutlass::half_t*>(B), N}, {C, N}, {C, N}, {alpha, beta});
  cutlass::Status st = op(args, ws, s);
  if (st != cutlass::Status::kSuccess) {
    fprintf(stderr, "CUTLASS failed: %d\n", (int)st);
    exit(1);
  }
}
