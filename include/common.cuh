// common.cuh — error checking, timing, random init and comparison helpers shared by all kernels.
#pragma once
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call)                                                                                               \
  do {                                                                                                                 \
    cudaError_t err_ = (call);                                                                                         \
    if (err_ != cudaSuccess) {                                                                                         \
      fprintf(stderr, "CUDA error %s:%d: %s (%s)\n", __FILE__, __LINE__, cudaGetErrorString(err_), #call);             \
      exit(1);                                                                                                         \
    }                                                                                                                  \
  } while (0)

#define CUBLAS_CHECK(call)                                                                                             \
  do {                                                                                                                 \
    cublasStatus_t st_ = (call);                                                                                       \
    if (st_ != CUBLAS_STATUS_SUCCESS) {                                                                                \
      fprintf(stderr, "cuBLAS error %s:%d: status %d (%s)\n", __FILE__, __LINE__, (int)st_, #call);                    \
      exit(1);                                                                                                         \
    }                                                                                                                  \
  } while (0)

// Integer ceil-division, used for grid sizes.
__host__ __device__ constexpr int cdiv(int a, int b) { return (a + b - 1) / b; }

// Opt a kernel in to more than 48 KB of dynamic shared memory. Launchers call it from a function-local
// `static const bool` initialiser, so it runs once per kernel instantiation instead of on every (timed) launch.
template <typename Kernel> inline bool opt_in_smem(Kernel kern, size_t bytes) {
  if (bytes > 48 * 1024)
    CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes));
  return true;
}

// ---------------------------------------------------------------------------------------
// Deterministic data: a tiny xorshift32 generator, values uniform in [-1, 1].
// Fixed seed => identical inputs on every run, so numbers are reproducible.
// ---------------------------------------------------------------------------------------
inline void fill_random(std::vector<float>& v, uint32_t seed) {
  uint32_t s = seed ? seed : 1u; // s := xorshift state (must be non-zero, else it stays 0 forever)
  for (auto& x : v) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;                                       // xorshift32
    x = (float)(s >> 8) * (2.0f / 16777216.0f) - 1.0f; // 24 random bits -> [-1, 1)
  }
}

// FP32 -> FP16 conversion on the device (used to build the FP16 inputs of Part 2).
__global__ void f32_to_f16_kernel(const float* in, __half* out, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; // i := global element index, one thread per element
  if (i < n) out[i] = __float2half(in[i]);
}

// ---------------------------------------------------------------------------------------
// Timing: cudaEvent pair around one launch. Optional L2 flush happens *outside* the timed
// region by writing a buffer bigger than L2.
// ---------------------------------------------------------------------------------------
struct EventTimer {
  cudaEvent_t a, b; // a := start event, b := stop event
  EventTimer() {
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
  }
  ~EventTimer() {
    cudaEventDestroy(a);
    cudaEventDestroy(b);
  }
  void start(cudaStream_t s = 0) { CUDA_CHECK(cudaEventRecord(a, s)); }
  float stop(cudaStream_t s = 0) {
    CUDA_CHECK(cudaEventRecord(b, s));
    CUDA_CHECK(cudaEventSynchronize(b));
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    return ms;
  }
};

inline double median(std::vector<float> v) {
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// ---------------------------------------------------------------------------------------
// Comparison: max-norm error relative to max|ref|.   err = max_i |x_i - ref_i| / max_i |ref_i|
// Element-wise relative error is useless here: C entries are sums of random signs, so some
// are ~0 and would blow up any ratio.
// ---------------------------------------------------------------------------------------
// Running max that never loses a NaN: once e is NaN it stays NaN, and a NaN d replaces any finite e.
// (std::max(e, NaN) silently ignores the NaN; `if (!(d <= e)) e = d` forgets it on the next finite d.)
// Callers compute rel = e / m and gate with `rel <= tol`, which is false for NaN.
inline void track_max(double& e, double d) {
  if (std::isnan(e)) return;
  if (std::isnan(d) || d > e) e = d;
}

struct CompareResult {
  double max_abs_err;
  double max_ref;
  double rel_err;
};

inline CompareResult compare(const std::vector<float>& x, const std::vector<float>& ref) {
  double e = 0, m = 0; // e := max |x - ref| so far, m := max |ref| so far
  for (size_t i = 0; i < x.size(); ++i) {
    double d = std::fabs((double)x[i] - (double)ref[i]);
    track_max(e, d); // sticky NaN: a NaN anywhere makes the result NaN (-> FAIL)
    m = std::max(m, (double)std::fabs(ref[i]));
  }
  return {e, m, m > 0 ? e / m : e};
}
