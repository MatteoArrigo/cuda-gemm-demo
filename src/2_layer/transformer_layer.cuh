// transformer_layer.cuh — one GPT-style pre-LN decoder layer, FP16, built from the project's own kernels.
//
//   h1  = LN1(x)
//   qkv = h1 Wqkv + bqkv                         (GEMM, fused bias, FP16 out, packed [T, 3*dm])
//   a   = causal_attention(q, k, v)              (fused flash kernel reads q/k/v straight out of the packed qkv
//                                                 buffer through strides: no split / transpose / copy)
//   x2  = a Wo + bo + x                          (GEMM, fused bias + residual)
//   h2  = LN2(x2)
//   f   = gelu(h2 W1 + b1)                       (GEMM, fused bias + GELU)
//   y   = f W2 + b2 + x2                         (GEMM, fused bias + residual)
//
// Two implementations of the same layer share weights and LayerNorm:
//   * layer_fused   : kernel 10 GEMMs with fused epilogues + fused flash attention.        5 GEMM/attn kernels + 2 LN
//   * layer_library : cuBLAS GEMMs + separate bias/GELU/residual kernels + unfused cuBLAS attention
//                     (what you get by composing library calls; materialises the S x S scores).
#pragma once
#include "2_layer/attn_baseline.cuh"
#include "2_layer/flash_attn.cuh"
#include "common.cuh"
#include "1_gemm/kernels/10_mma_ptx.cuh"

struct LayerDims {
  int B, S, H, D;
  int dm() const { return H * D; }
  int dff() const { return 4 * H * D; }
  int T() const { return B * S; }
};

struct LayerWeights { // all FP16, row-major [in][out]
  __half *ln1_g, *ln1_b, *ln2_g, *ln2_b;
  __half *wqkv, *bqkv, *wo, *bo, *w1, *b1, *w2, *b2;
};

struct LayerBuffers {
  __half *h, *qkv, *attn, *x2, *ff; // scratch
  __half* attn_ws;                  // unfused-attention score workspace (library path only)
};

// ---- LayerNorm: one block per row, dm/8 threads, 8 halves (one 16-byte vector) per thread, FP32 statistics ----
__global__ void layernorm_kernel(const __half* __restrict__ x, const __half* __restrict__ g,
                                 const __half* __restrict__ b, __half* __restrict__ y, int dm) {
  const size_t row = blockIdx.x;                   // row := token handled by this block
  const int t = threadIdx.x, nw = blockDim.x / 32; // t := 8-element group of the row, nw := warps per block
  __shared__ float red[32]; // red[i] := per-warp sum of 8*32=256 elements independently processed by each warp
  uint4 raw = reinterpret_cast<const uint4*>(x + row * dm)[t]; // raw := x[row][8t .. 8t+7], one 16 B load
  const __half* hv = reinterpret_cast<const __half*>(&raw);    // hv := raw seen as 8 halves (no copy)
  float v[8];                                                  // v := the same 8 values in FP32, kept for both passes
  float sum = 0.f;                                             // sum := this thread's partial sum of x
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    v[i] = __half2float(hv[i]);
    sum += v[i];
  }
  auto bsum = [&](float a) {
    for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if ((t & 31) == 0) red[t >> 5] = a;
    __syncthreads();
    float r = 0.f;
    for (int i = 0; i < nw; ++i) r += red[i];
    __syncthreads();
    return r;
  };
  const float mean = bsum(sum) / dm;
  float sq = 0.f; // sq := this thread's partial sum of (x - mean)^2
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float d = v[i] - mean;
    sq += d * d;
  }
  const float rstd = rsqrtf(bsum(sq) / dm + 1e-5f); // rstd := 1 / sqrt(var + eps)
  // gr, br := 8 gains / biases
  uint4 gr = reinterpret_cast<const uint4*>(g)[t], br = reinterpret_cast<const uint4*>(b)[t];
  const __half* gv = reinterpret_cast<const __half*>(&gr);
  const __half* bv = reinterpret_cast<const __half*>(&br);
  uint4 out; // out := 8 normalised halves, stored with one 16 B write
  __half* ov = reinterpret_cast<__half*>(&out);
  #pragma unroll
  for (int i = 0; i < 8; ++i) ov[i] = __float2half((v[i] - mean) * rstd * __half2float(gv[i]) + __half2float(bv[i]));
  reinterpret_cast<uint4*>(y + row * dm)[t] = out;
}
inline void layernorm(const __half* x, const __half* g, const __half* b, __half* y, int T, int dm, cudaStream_t s) {
  layernorm_kernel<<<T, dm / 8, 0, s>>>(x, g, b, y, dm);
}

// ---- separate epilogue kernels, used only by the library-composition baseline ----
// y = [gelu](y + bias) [+ residual]   (in place on y; FP16)
__global__ void bias_act_res_kernel(__half* __restrict__ y, const __half* __restrict__ bias,
                                    const __half* __restrict__ res, int N, size_t total8, bool gelu) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; // i := index of this thread's 8-element group
  if (i >= total8) return;
  uint4 yr = reinterpret_cast<uint4*>(y)[i]; // yr := y[8i .. 8i+7]
  __half* yv = reinterpret_cast<__half*>(&yr);
  const int c0 = (int)((i * 8) % N); // c0 := column of the first of the 8 elements (N % 8 == 0)
  uint4 rr;                          // rr := residual[8i .. 8i+7] (only if res)
  const __half* rv = nullptr;
  if (res) {
    rr = reinterpret_cast<const uint4*>(res)[i];
    rv = reinterpret_cast<const __half*>(&rr);
  }
  #pragma unroll
  for (int e = 0; e < 8; ++e) {
    float x = __half2float(yv[e]) + __half2float(bias[c0 + e]);
    if (gelu) x = gelu_tanh(x);
    if (res) x += __half2float(rv[e]);
    yv[e] = __float2half(x);
  }
  reinterpret_cast<uint4*>(y)[i] = yr;
}

inline void cublas_gemm_f16out(cublasHandle_t cb, const __half* X, const __half* W, __half* Y, int M, int N, int K,
                               cudaStream_t s) {
  CUBLAS_CHECK(cublasSetStream(cb, s));
  const float one = 1.f, zero = 0.f; // row-major Y = X W  <=>  col-major Y^T = W^T X^T
  CUBLAS_CHECK(cublasGemmEx(cb, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, W, CUDA_R_16F, N, X, CUDA_R_16F, K, &zero, Y,
                            CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

inline AttnParams packed_qkv_params(const LayerDims& d, const LayerBuffers& bf) {
  AttnParams p{};
  const int dm = d.dm();
  p.q = bf.qkv;
  p.k = bf.qkv + dm;
  p.v = bf.qkv + 2 * dm;
  p.o = bf.attn;
  p.B = d.B;
  p.H = d.H;
  p.S = d.S;
  p.qs_b = p.ks_b = p.vs_b = (long long)d.S * 3 * dm;
  p.qs_h = p.ks_h = p.vs_h = d.D;
  p.qs_s = p.ks_s = p.vs_s = 3 * dm;
  p.os_b = (long long)d.S * dm;
  p.os_h = d.D;
  p.os_s = dm;
  p.scale = 1.0f / sqrtf((float)d.D);
  return p;
}

// attn_variant: tile variant of the flash kernel (see launch_flash)
inline void layer_fused(const LayerDims& d, const LayerWeights& w, const LayerBuffers& bf, const __half* x, __half* y,
                        int attn_variant, cudaStream_t s) {
  const int T = d.T(), dm = d.dm(), dff = d.dff();
  layernorm(x, w.ln1_g, w.ln1_b, bf.h, T, dm, s);
  gemm_f16_out(bf.h, w.wqkv, bf.qkv, T, 3 * dm, dm, 2, w.bqkv, nullptr, s);
  launch_flash(packed_qkv_params(d, bf), d.D, /*causal=*/true, attn_variant, s);
  gemm_f16_out(bf.attn, w.wo, bf.x2, T, dm, dm, 4, w.bo, x, s);
  layernorm(bf.x2, w.ln2_g, w.ln2_b, bf.h, T, dm, s);
  gemm_f16_out(bf.h, w.w1, bf.ff, T, dff, dm, 3, w.b1, nullptr, s);
  gemm_f16_out(bf.ff, w.w2, y, T, dm, dff, 4, w.b2, bf.x2, s);
}

inline void layer_library(cublasHandle_t cb, const LayerDims& d, const LayerWeights& w, const LayerBuffers& bf,
                          const __half* x, __half* y, cudaStream_t s) {
  const int T = d.T(), dm = d.dm(), dff = d.dff();
  // epi := separate in-place epilogue pass over buf [T, N]
  auto epi = [&](__half* buf, const __half* bias, const __half* res, int N, bool gelu) {
    size_t total8 = (size_t)T * N / 8; // total8 := 8-element groups in buf
    bias_act_res_kernel<<<(unsigned)((total8 + 255) / 256), 256, 0, s>>>(buf, bias, res, N, total8, gelu);
  };
  layernorm(x, w.ln1_g, w.ln1_b, bf.h, T, dm, s);
  cublas_gemm_f16out(cb, bf.h, w.wqkv, bf.qkv, T, 3 * dm, dm, s);
  epi(bf.qkv, w.bqkv, nullptr, 3 * dm, false);
  attention_unfused(cb, packed_qkv_params(d, bf), d.D, true, bf.attn_ws, s);
  cublas_gemm_f16out(cb, bf.attn, w.wo, bf.x2, T, dm, dm, s);
  epi(bf.x2, w.bo, x, dm, false);
  layernorm(bf.x2, w.ln2_g, w.ln2_b, bf.h, T, dm, s);
  cublas_gemm_f16out(cb, bf.h, w.w1, bf.ff, T, dff, dm, s);
  epi(bf.ff, w.b1, nullptr, dff, true);
  cublas_gemm_f16out(cb, bf.ff, w.w2, y, T, dm, dff, s);
  epi(y, w.b2, bf.x2, dm, false);
}
