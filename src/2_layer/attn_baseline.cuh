// attn_baseline.cuh — the "standard" 3-step attention that FlashAttention replaces, built from cuBLAS:
//   1) S = Q K^T   (batched GEMM, FP16 scores written to HBM: B*H*S*S*2 bytes)
//   2) P = softmax(S * scale [+ causal mask])  (row-wise kernel, reads and rewrites S)
//   3) O = P V     (batched GEMM, reads P back)
// This is what PyTorch's "math" SDPA path does. It is also the independent reference for the fused kernel.
#pragma once
#include "common.cuh"
#include "2_layer/flash_attn.cuh"

// One block per row. 3 passes over the row (max, sum, write) -- the row stays in L1/L2 so the kernel is
// close to a pure read+write of S, i.e. a fair, not a strawman, baseline. Requires Skv % 2 == 0.
__global__ void softmax_rows_kernel(__half* __restrict__ P, int rows_per_head, int Skv, float scale, bool causal) {
  const size_t row = blockIdx.x;                                 // global row over (head, query)
  const int qi = (int)(row % rows_per_head);                     // qi := query index inside the head (causal limit)
  __half2* r2 = reinterpret_cast<__half2*>(P + row * Skv);       // r2 := this row of scores, viewed as half2 pairs
  const int n2 = Skv / 2, lim = causal ? min(qi + 1, Skv) : Skv; // valid keys: j < lim
  float m = -INFINITY; // m := running max of the scaled valid scores (this thread, then the whole block)
  for (int i = threadIdx.x; i < n2; i += blockDim.x) {
    float2 v = __half22float2(r2[i]);
    if (2 * i < lim) m = fmaxf(m, v.x * scale);
    if (2 * i + 1 < lim) m = fmaxf(m, v.y * scale);
  }
  __shared__ float red[33]; // [0..31] per-warp partials, [32] broadcast slot
  auto bmax = [&](float x) {
    for (int o = 16; o; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = x;
    __syncthreads();
    if (threadIdx.x < 32) {
      x = (threadIdx.x < blockDim.x / 32) ? red[threadIdx.x] : -INFINITY;
      for (int o = 16; o; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
      if (threadIdx.x == 0) red[32] = x;
    }
    __syncthreads();
    x = red[32];
    __syncthreads();
    return x;
  };
  auto bsum = [&](float x) {
    for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = x;
    __syncthreads();
    if (threadIdx.x < 32) {
      x = (threadIdx.x < blockDim.x / 32) ? red[threadIdx.x] : 0.f;
      for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
      if (threadIdx.x == 0) red[32] = x;
    }
    __syncthreads();
    x = red[32];
    __syncthreads();
    return x;
  };
  m = bmax(m);
  float sum = 0.f; // sum := sum of exp(x - m) over valid keys
  for (int i = threadIdx.x; i < n2; i += blockDim.x) {
    float2 v = __half22float2(r2[i]);
    if (2 * i < lim) sum += __expf(v.x * scale - m);
    if (2 * i + 1 < lim) sum += __expf(v.y * scale - m);
  }
  const float inv = 1.f / bsum(sum); // inv := 1 / softmax denominator
  for (int i = threadIdx.x; i < n2; i += blockDim.x) {
    float2 v = __half22float2(r2[i]);
    float a = (2 * i < lim) ? __expf(v.x * scale - m) * inv : 0.f;
    float c = (2 * i + 1 < lim) ? __expf(v.y * scale - m) * inv : 0.f;
    r2[i] = __floats2half2_rn(a, c);
  }
}

// Workspace needed: H * S * S halves (one batch element at a time).
inline size_t attn_unfused_workspace_bytes(int H, int S) { return (size_t)H * S * S * sizeof(__half); }

// cuBLAS rejects strided-batched GEMMs whose batch matrices overlap (heads interleaved inside a packed QKV or
// [T, H*D] buffer), so for those layouts the per-head pointers are built on the device and cublasGemmBatchedEx is used.
__global__ void fill_ptrs_kernel(const void** pa, const void** pb, void** pc, const char* A, long long sa,
                                 const char* B, long long sb, char* C, long long sc, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    pa[i] = A + i * sa;
    pb[i] = B + i * sb;
    pc[i] = C + i * sc;
  }
}
struct PtrArrays {
  const void** a = nullptr;
  const void** b = nullptr;
  void** c = nullptr;
  int cap = 0;
};
inline PtrArrays& ptr_arrays(int n, int slot) {
  static PtrArrays pa[2]; // pa[slot] := device pointer arrays, one per GEMM (0 = QK^T, 1 = PV)
  PtrArrays& p = pa[slot];
  if (p.cap < n) {
    if (p.a) {
      cudaFree(p.a);
      cudaFree(p.b);
      cudaFree(p.c);
    }
    CUDA_CHECK(cudaMalloc(&p.a, n * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&p.b, n * sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&p.c, n * sizeof(void*)));
    p.cap = n;
  }
  return p;
}
// C[h] = op(A[h]) * op(B[h]) for h in [0,H): A/B/C advance by sa/sb/sc elements (halves) per head.
inline void batched_f16_gemm(cublasHandle_t cb, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                             const __half* A, int lda, long long sa, const __half* B, int ldb, long long sb, __half* C,
                             int ldc, long long sc, int H, int slot, bool strided, cudaStream_t st) {
  const float one = 1.f, zero = 0.f;
  if (strided) {
    CUBLAS_CHECK(cublasGemmStridedBatchedEx(cb, ta, tb, m, n, k, &one, A, CUDA_R_16F, lda, sa, B, CUDA_R_16F, ldb, sb,
                                            &zero, C, CUDA_R_16F, ldc, sc, H, CUBLAS_COMPUTE_32F,
                                            CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  } else {
    PtrArrays& p = ptr_arrays(H, slot);
    fill_ptrs_kernel<<<(H + 127) / 128, 128, 0, st>>>(p.a, p.b, p.c, (const char*)A, sa * 2, (const char*)B, sb * 2,
                                                      (char*)C, sc * 2, H);
    CUBLAS_CHECK(cublasGemmBatchedEx(cb, ta, tb, m, n, k, &one, p.a, CUDA_R_16F, lda, p.b, CUDA_R_16F, ldb, &zero, p.c,
                                     CUDA_R_16F, ldc, H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }
}

// Works for any strides of the AttnParams (loops over the batch, cuBLAS-batches over heads). S % 8 == 0.
inline void attention_unfused(cublasHandle_t cb, const AttnParams& p, int D, bool causal, __half* ws,
                              cudaStream_t st = 0) {
  CUBLAS_CHECK(cublasSetStream(cb, st));
  const int S = p.S;
  const bool contiguous = p.qs_s == D && p.ks_s == D && p.vs_s == D && p.os_s == D; // [B,H,S,D]: non-overlapping heads
  for (int b = 0; b < p.B; ++b) {
    const __half* Q = p.q + b * p.qs_b; // Q, K, V, O := batch element b
    const __half* K = p.k + b * p.ks_b;
    const __half* V = p.v + b * p.vs_b;
    __half* O = p.o + b * p.os_b;
    // Row-major S[i][j] = sum_d Q[i][d] K[j][d]  <=>  column-major S^T(Sk x Sq) = K_cm^T * Q_cm
    batched_f16_gemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, S, S, D, K, (int)p.ks_s, p.ks_h, Q, (int)p.qs_s, p.qs_h, ws, S,
                     (long long)S * S, p.H, 0, contiguous, st);
    softmax_rows_kernel<<<(unsigned)((size_t)p.H * S), 256, 0, st>>>(ws, S, S, p.scale, causal);
    // O_rm (Sq x D) = P_rm (Sq x Sk) V_rm (Sk x D)  <=>  O^T = V_cm * P_cm
    batched_f16_gemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, D, S, S, V, (int)p.vs_s, p.vs_h, ws, S, (long long)S * S, O,
                     (int)p.os_s, p.os_h, p.H, 1, contiguous, st);
  }
  CUDA_CHECK(cudaGetLastError());
}
