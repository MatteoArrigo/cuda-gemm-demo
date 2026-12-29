// fused_norm.cuh — residual add + RMSNorm + per-token FP8 quantisation, fused vs unfused.
//
//   h      = fp16(x + residual)                           (written: it is the next layer's residual)
//   y      = h * rsqrt(mean(h^2) + eps) * gamma           (FP32, never stored by the fused kernel)
//   scale  = max|y| / 448        y_fp8 = e4m3(y / scale)  (per token; 448 = largest finite E4M3)
//
// Every element is touched once and the work per byte is a handful of FLOPs: purely DRAM-bound. The only lever is
// the number of bytes, so fusion is the optimisation:
//   fused   : read x, residual (2H + 2H)  write h, y_fp8 (2H + H)  + 4 B scale            =  7H bytes / token
//   unfused : add  (read 2H+2H, write 2H) + rmsnorm (read 2H, write y 2H) + quant (read 2H, write H)  = 13H bytes / token
// (gamma is H*2 bytes once, L2-resident; ignored per token). Predicted fused speed-up at equal bandwidth: 13/7 = 1.86x.
//
// Mapping: one CTA of 256 threads per token, each thread owns CPT 16-byte chunks (8 elements) of the row and keeps them
// in registers between the two block reductions (sum of squares, then max|y|), so the fused kernel reads each input
// exactly once. 128-bit loads/stores for x, residual, h, gamma; 64-bit stores for the 8 FP8 values of a chunk.
#pragma once
#include <cuda_fp8.h>

#include "common.cuh"

constexpr int kNormThreads = 256;

__device__ __forceinline__ float block_reduce(float v, bool is_max, float* sm) { // sm: >= 8 floats
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float u = __shfl_xor_sync(0xffffffffu, v, o);
    v = is_max ? fmaxf(v, u) : v + u;
  }
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31; // w := warp id, l := lane id
  __syncthreads();                                      // sm may still be read from the previous reduction
  if (l == 0) sm[w] = v;
  __syncthreads();
  v = sm[0];
  #pragma unroll
  for (int i = 1; i < kNormThreads / 32; ++i) v = is_max ? fmaxf(v, sm[i]) : v + sm[i];
  return v;
}

__device__ __forceinline__ void h8_to_f8(const uint4& u, float (&f)[8]) {
  const __half2* h = reinterpret_cast<const __half2*>(&u);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 t = __half22float2(h[i]);
    f[2 * i] = t.x;
    f[2 * i + 1] = t.y;
  }
}
__device__ __forceinline__ uint4 f8_to_h8(const float (&f)[8]) {
  uint4 u;
  __half2* h = reinterpret_cast<__half2*>(&u);
  #pragma unroll
  for (int i = 0; i < 4; ++i) h[i] = __floats2half2_rn(f[2 * i], f[2 * i + 1]);
  return u;
}
// 8 floats -> 8 E4M3 bytes (round to nearest even, saturate to +-448)
__device__ __forceinline__ uint2 f8_to_e4m3x8(const float (&f)[8]) {
  uint32_t w[2]; // w := 8 E4M3 bytes packed in two words
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(f[4 * i], f[4 * i + 1]), __NV_SATFINITE, __NV_E4M3);
    const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(f[4 * i + 2], f[4 * i + 3]), __NV_SATFINITE, __NV_E4M3);
    w[i] = (lo & 0xffffu) | (hi << 16);
  }
  return make_uint2(w[0], w[1]);
}

// ---------------------------------------------------------------- fused --------------------------------------------
template <int CPT>
__global__ void __launch_bounds__(kNormThreads)
    fused_add_rmsnorm_fp8_kernel(const __half* __restrict__ x, const __half* __restrict__ res,
                                 const __half* __restrict__ gamma, __half* __restrict__ h_out,
                                 uint8_t* __restrict__ y_out, float* __restrict__ scale_out, int H, float eps) {
  __shared__ float sm[kNormThreads / 32]; // sm[w] := warp w's partial of the current block reduction
  const size_t row = blockIdx.x;          // row := token handled by this block
  const int nchunk = H / 8;               // nchunk := 16-byte chunks per row
  const uint4* xr = reinterpret_cast<const uint4*>(x + row * H); // xr / rr := row of x / residual as 16 B chunks
  const uint4* rr = reinterpret_cast<const uint4*>(res + row * H);
  float v[CPT][8]; // v[c] := my c-th chunk: h, then y, then y / scale (registers only)
  float ss = 0.f;  // ss := this thread's partial sum of h^2
  #pragma unroll
  for (int c = 0; c < CPT; ++c) {
    const int ch = threadIdx.x + c * kNormThreads; // ch := chunk index in the row
    if (ch < nchunk) {
      float a[8], b[8];
      h8_to_f8(xr[ch], a);
      h8_to_f8(rr[ch], b);
      #pragma unroll
      for (int e = 0; e < 8; ++e) a[e] += b[e];
      const uint4 hv = f8_to_h8(a); // h is rounded to FP16 once; the norm uses that value
      reinterpret_cast<uint4*>(h_out + row * H)[ch] = hv;
      h8_to_f8(hv, v[c]);
      #pragma unroll
      for (int e = 0; e < 8; ++e) ss = fmaf(v[c][e], v[c][e], ss);
    } else {
      #pragma unroll
      for (int e = 0; e < 8; ++e) v[c][e] = 0.f;
    }
  }
  const float rstd = rsqrtf(block_reduce(ss, false, sm) / H + eps); // rstd := 1 / RMS(h)
  float amax = 0.f;                                                 // amax := max |y| (thread, then block)
  #pragma unroll
  for (int c = 0; c < CPT; ++c) {
    const int ch = threadIdx.x + c * kNormThreads;
    if (ch < nchunk) {
      float gm[8];
      h8_to_f8(reinterpret_cast<const uint4*>(gamma)[ch], gm);
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        v[c][e] = v[c][e] * rstd * gm[e];
        amax = fmaxf(amax, fabsf(v[c][e]));
      }
    }
  }
  amax = block_reduce(amax, true, sm);
  const float scale = amax > 0.f ? amax / 448.f : 1.f, inv = 1.f / scale; // scale := per-token FP8 scale
  if (threadIdx.x == 0) scale_out[row] = scale;
  #pragma unroll
  for (int c = 0; c < CPT; ++c) {
    const int ch = threadIdx.x + c * kNormThreads;
    if (ch < nchunk) {
      #pragma unroll
      for (int e = 0; e < 8; ++e) v[c][e] *= inv;
      reinterpret_cast<uint2*>(y_out + row * H)[ch] = f8_to_e4m3x8(v[c]);
    }
  }
}

// ---------------------------------------------------------------- unfused (3 kernels) ------------------------------
__global__ void add_kernel(const __half* __restrict__ x, const __half* __restrict__ res, __half* __restrict__ h,
                           size_t nchunk) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < nchunk; i += (size_t)gridDim.x * blockDim.x) {
    float a[8], b[8];
    h8_to_f8(reinterpret_cast<const uint4*>(x)[i], a);
    h8_to_f8(reinterpret_cast<const uint4*>(res)[i], b);
    #pragma unroll
    for (int e = 0; e < 8; ++e) a[e] += b[e];
    reinterpret_cast<uint4*>(h)[i] = f8_to_h8(a);
  }
}
template <int CPT>
__global__ void __launch_bounds__(kNormThreads)
    rmsnorm_kernel(const __half* __restrict__ h, const __half* __restrict__ gamma, __half* __restrict__ y, int H,
                   float eps) {
  __shared__ float sm[kNormThreads / 32]; // sm[w] := warp w's partial of the block reduction
  const size_t row = blockIdx.x;
  const int nchunk = H / 8;
  float v[CPT][8]; // v[c] := my c-th chunk of h, then y
  float ss = 0.f;
  #pragma unroll
  for (int c = 0; c < CPT; ++c) {
    const int ch = threadIdx.x + c * kNormThreads;
    if (ch < nchunk) {
      h8_to_f8(reinterpret_cast<const uint4*>(h + row * H)[ch], v[c]);
      #pragma unroll
      for (int e = 0; e < 8; ++e) ss = fmaf(v[c][e], v[c][e], ss);
    }
  }
  const float rstd = rsqrtf(block_reduce(ss, false, sm) / H + eps);
  #pragma unroll
  for (int c = 0; c < CPT; ++c) {
    const int ch = threadIdx.x + c * kNormThreads;
    if (ch < nchunk) {
      float gm[8];
      h8_to_f8(reinterpret_cast<const uint4*>(gamma)[ch], gm);
      #pragma unroll
      for (int e = 0; e < 8; ++e) v[c][e] = v[c][e] * rstd * gm[e];
      reinterpret_cast<uint4*>(y + row * H)[ch] = f8_to_h8(v[c]);
    }
  }
}
template <int CPT>
__global__ void __launch_bounds__(kNormThreads)
    quant_fp8_kernel(const __half* __restrict__ y, uint8_t* __restrict__ q, float* __restrict__ scale_out, int H) {
  __shared__ float sm[kNormThreads / 32]; // sm[w] := warp w's partial of the block reduction
  const size_t row = blockIdx.x;
  const int nchunk = H / 8;
  float v[CPT][8]; // v[c] := my c-th chunk of y
  float amax = 0.f;
  #pragma unroll
  for (int c = 0; c < CPT; ++c) {
    const int ch = threadIdx.x + c * kNormThreads;
    if (ch < nchunk) {
      h8_to_f8(reinterpret_cast<const uint4*>(y + row * H)[ch], v[c]);
      #pragma unroll
      for (int e = 0; e < 8; ++e) amax = fmaxf(amax, fabsf(v[c][e]));
    }
  }
  amax = block_reduce(amax, true, sm);
  const float scale = amax > 0.f ? amax / 448.f : 1.f, inv = 1.f / scale;
  if (threadIdx.x == 0) scale_out[row] = scale;
  #pragma unroll
  for (int c = 0; c < CPT; ++c) {
    const int ch = threadIdx.x + c * kNormThreads;
    if (ch < nchunk) {
      #pragma unroll
      for (int e = 0; e < 8; ++e) v[c][e] *= inv;
      reinterpret_cast<uint2*>(q + row * H)[ch] = f8_to_e4m3x8(v[c]);
    }
  }
}

// CPT = chunks per thread; H must be a multiple of 8 and <= 8 * 256 * 8 = 16384.
#define NORM_DISPATCH(KERNEL, H, ...)                                                                                  \
  do {                                                                                                                 \
    const int cpt_ = cdiv((H) / 8, kNormThreads);                                                                      \
    if (cpt_ <= 1) KERNEL<1> __VA_ARGS__;                                                                              \
    else if (cpt_ <= 2) KERNEL<2> __VA_ARGS__;                                                                         \
    else if (cpt_ <= 4) KERNEL<4> __VA_ARGS__;                                                                         \
    else if (cpt_ <= 8) KERNEL<8> __VA_ARGS__;                                                                         \
    else {                                                                                                             \
      fprintf(stderr, "H=%d too large\n", (H));                                                                        \
      exit(2);                                                                                                         \
    }                                                                                                                  \
  } while (0)

inline void launch_fused_norm(const __half* x, const __half* res, const __half* gamma, __half* h, uint8_t* y,
                              float* scale, int T, int H, float eps, cudaStream_t s = 0) {
  NORM_DISPATCH(fused_add_rmsnorm_fp8_kernel, H, <<<T, kNormThreads, 0, s>>>(x, res, gamma, h, y, scale, H, eps));
  CUDA_CHECK(cudaGetLastError());
}
inline void launch_unfused_norm(const __half* x, const __half* res, const __half* gamma, __half* h, __half* ytmp,
                                uint8_t* y, float* scale, int T, int H, float eps, int num_sms, cudaStream_t s = 0) {
  const size_t nchunk = (size_t)T * H / 8; // nchunk := 16-byte chunks in the whole [T, H] tensor
  add_kernel<<<(unsigned)std::min<size_t>(cdiv((int)std::min<size_t>(nchunk, 1u << 30), 256), (size_t)num_sms * 16),
               256, 0, s>>>(x, res, h, nchunk);
  NORM_DISPATCH(rmsnorm_kernel, H, <<<T, kNormThreads, 0, s>>>(h, gamma, ytmp, H, eps));
  NORM_DISPATCH(quant_fp8_kernel, H, <<<T, kNormThreads, 0, s>>>(ytmp, y, scale, H));
  CUDA_CHECK(cudaGetLastError());
}
