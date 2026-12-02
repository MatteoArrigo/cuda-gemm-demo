// baselines.cuh — cuBLAS reference implementations (row-major wrappers).
#pragma once
#include "common.cuh"

// ---------------------------------------------------------------------------------------
// Row-major with a column-major library: the  C^T = B^T * A^T  trick.
//
// cuBLAS assumes column-major storage. A row-major M x K matrix A, read as column-major,
// is the K x M matrix A^T (same bytes, leading dimension K). Likewise row-major B (K x N)
// reads as B^T (N x K, ld = N) and row-major C (M x N) reads as C^T (N x M, ld = N).
// We want C = A*B, i.e. C^T = B^T * A^T, so we ask cuBLAS for an (N x M) result with
// operands swapped:  gemm(m=N, n=M, k=K, first = B (ld N), second = A (ld K), out ld N).
// No data is transposed or copied.
// ---------------------------------------------------------------------------------------

// Part 1 baseline. CUBLAS_DEFAULT_MATH never uses TF32 for SGEMM (TF32 must be opted in via
// CUBLAS_TF32_TENSOR_OP_MATH or the NVIDIA_TF32_OVERRIDE env var), so this is a true FP32
// FFMA baseline. We set the mode explicitly to make that visible.
inline void cublas_sgemm_rowmajor(cublasHandle_t h, const float* A, const float* B, float* C,
                                  int M, int N, int K, float alpha, float beta) {
  CUBLAS_CHECK(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH));
  CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, N, A, K, &beta, C, N));
}

// Part 2 baseline: FP16 inputs, FP32 output and accumulation, Tensor Cores allowed.
inline void cublas_gemmex_f16_rowmajor(cublasHandle_t h, const __half* A, const __half* B, float* C,
                                       int M, int N, int K, float alpha, float beta) {
  CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
                            B, CUDA_R_16F, N, A, CUDA_R_16F, K, &beta,
                            C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}
