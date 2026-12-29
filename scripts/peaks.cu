// peaks.cu — measure the *sustained* ceilings of this GPU: FP32 FFMA, FP16 Tensor Core
// (mma.sync, FP32 accumulate) and DRAM bandwidth. These are the roofline ceilings: on a
// power-capped laptop part the spec-sheet peak (cores x boost clock) is not reachable, so we
// report what a register-only loop (no memory traffic) really sustains.
#include <cstdio>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "ptx.cuh"

#define CK(x)                                                                                                          \
  do {                                                                                                                 \
    cudaError_t e = (x);                                                                                               \
    if (e != cudaSuccess) {                                                                                            \
      printf("err %s line %d\n", cudaGetErrorString(e), __LINE__);                                                     \
      return 1;                                                                                                        \
    }                                                                                                                  \
  } while (0)

// 16 independent FMA chains per thread hide the 4-cycle FFMA latency.
__global__ void ffma_kernel(float* out, int iters, float a, float b) {
  float x[16]; // x[i] := i-th independent FMA chain
  for (int i = 0; i < 16; ++i) x[i] = threadIdx.x * 0.001f + i;
  for (int it = 0; it < iters; ++it)
    #pragma unroll
    for (int i = 0; i < 16; ++i) x[i] = fmaf(x[i], a, b);
  float s = 0;
  for (int i = 0; i < 16; ++i) s += x[i];
  if (s == 123.456f) out[0] = s; // keep the loop alive
}

// 8 independent accumulator tiles per warp, operands stay in registers: pure Tensor Core issue.
__global__ void mma_kernel(float* out, int iters) {
  uint32_t a[4], b[2]; // a, b := dummy fp16 operands (never change: pure MMA throughput)
  float c[8][4] = {};  // c := 8 independent accumulators, to fill the MMA pipeline
  for (int i = 0; i < 4; ++i) a[i] = 0x3c003c00u + threadIdx.x;
  for (int i = 0; i < 2; ++i) b[i] = 0x3c003c00u;
  for (int it = 0; it < iters; ++it)
    #pragma unroll
    for (int i = 0; i < 8; ++i) mma_m16n8k16_f16(c[i], a, b);
  float s = 0;
  for (int i = 0; i < 8; ++i) s += c[i][0] + c[i][1] + c[i][2] + c[i][3];
  if (s == 123.456f) out[0] = s;
}

__global__ void copy_kernel(const float4* __restrict__ src, float4* __restrict__ dst, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    dst[i] = src[i];
}

template <typename F> float time_ms(F f, int reps) {
  cudaEvent_t a, b;
  cudaEventCreate(&a);
  cudaEventCreate(&b);
  f();
  cudaDeviceSynchronize();
  cudaEventRecord(a);
  for (int i = 0; i < reps; ++i) f();
  cudaEventRecord(b);
  cudaEventSynchronize(b);
  float ms;
  cudaEventElapsedTime(&ms, a, b);
  return ms / reps;
}

int main() {
  cudaDeviceProp p;
  cudaGetDeviceProperties(&p, 0);
  const int sms = p.multiProcessorCount;
  float* d;
  CK(cudaMalloc(&d, 4096));
  // ---- FP32 FFMA ceiling: 8 blocks/SM x 192 threads = 1536 threads/SM (max resident)
  {
    int iters = 20000, threads = 192, blocks = sms * 8;
    float ms = time_ms([&] { ffma_kernel<<<blocks, threads>>>(d, iters, 1.0001f, 0.0001f); }, 5);
    double flops = 2.0 * 16 * iters * (double)threads * blocks;
    printf("PEAK fp32_ffma_tflops=%.3f\n", flops / (ms * 1e-3) / 1e12);
  }
  // ---- Tensor Core ceiling: 4 blocks/SM x 256 threads = 8 warps/SM x 4 = 32 warps/SM
  {
    int iters = 20000, threads = 256, blocks = sms * 4;
    float ms = time_ms([&] { mma_kernel<<<blocks, threads>>>(d, iters); }, 5);
    double flops = 4096.0 * 8 * iters * (threads / 32.0) * blocks; // m16n8k16 = 4096 flop per mma
    printf("PEAK fp16_mma_f32acc_tflops=%.3f\n", flops / (ms * 1e-3) / 1e12);
  }
  // ---- DRAM bandwidth: copy 1 GiB -> 1 GiB (reads + writes counted)
  {
    size_t bytes = 1ull << 30;
    float4 *s, *t;
    CK(cudaMalloc(&s, bytes));
    CK(cudaMalloc(&t, bytes));
    cudaMemset(s, 1, bytes);
    cudaMemset(t, 0, bytes);
    size_t n = bytes / 16; // n := float4 elements copied
    float ms = time_ms([&] { copy_kernel<<<sms * 16, 256>>>(s, t, n); }, 10);
    printf("PEAK dram_copy_GBps=%.1f\n", 2.0 * bytes / (ms * 1e-3) / 1e9);
  }
  return 0;
}
