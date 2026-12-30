// fp8_main.cu — FP8 E4M3 GEMM check + benchmark, same process / same shapes as the FP16 kernel 10 and cuBLAS FP16.
//   ./gemm_fp8 --m 4096 --n 4096 --k 4096 [--size S] [--reps 20]
// Reference: the FP8 inputs are exactly representable in FP16, so dequantising and running cuBLAS GemmEx (FP16 in,
// FP32 accumulate) computes the same products; plus an FP64 CPU recheck of 512 samples.
#include <cuda_fp8.h>
#include <cstring>
#include "1_gemm/baselines.cuh"
#include "common.cuh"
#include "1_gemm/kernels/10_mma_ptx.cuh"
#include "1_gemm/kernels/13_fp8_mma.cuh"

__global__ void f32_to_e4m3(const float* in, uint8_t* out, size_t n, float scale) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) out[i] = (uint8_t)__nv_cvt_float_to_fp8(in[i] * scale, __NV_SATFINITE, __NV_E4M3);
}
// dequantise A [M][K] -> half [M][K]; Bt [N][K] -> half B [K][N] (transposed, for the row-major cuBLAS reference)
__global__ void e4m3_to_half(const uint8_t* in, __half* out, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) {
    __half_raw h = __nv_cvt_fp8_to_halfraw(in[i], __NV_E4M3);
    out[i] = *reinterpret_cast<__half*>(&h);
  }
}
__global__ void e4m3_to_half_T(const uint8_t* bt, __half* b, int N, int K) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < (size_t)N * K) {
    int n = i / K, k = i % K; // (n, k) := position of element i in Bt [N][K]
    __half_raw h = __nv_cvt_fp8_to_halfraw(bt[i], __NV_E4M3);
    b[(size_t)k * N + n] = *reinterpret_cast<__half*>(&h);
  }
}
// FP8 mma ceiling: register-only loop, same method as scripts/peaks.cu
__global__ void mma8_kernel(float* out, int iters) {
  uint32_t a[4], b[2]; // a, b := dummy fp8 operands (never change: pure MMA throughput)
  float c[8][4] = {};  // c := 8 independent accumulators, to fill the MMA pipeline
  for (int i = 0; i < 4; ++i) a[i] = 0x38383838u + threadIdx.x;
  for (int i = 0; i < 2; ++i) b[i] = 0x38383838u;
  for (int it = 0; it < iters; ++it)
    #pragma unroll
    for (int i = 0; i < 8; ++i) mma_m16n8k32_e4m3(c[i], a, b);
  float s = 0;
  for (int i = 0; i < 8; ++i) s += c[i][0] + c[i][1] + c[i][2] + c[i][3];
  if (s == 123.456f) out[0] = s;
}

int main(int argc, char** argv) {
  int M = 4096, N = 4096, K = 4096, reps = 20;
  for (int i = 1; i < argc; ++i) {
    auto is = [&](const char* s) { return !strcmp(argv[i], s); };
    auto nxt = [&]() {
      if (i + 1 >= argc) {
        fprintf(stderr, "missing value for %s\n", argv[i]);
        exit(2);
      }
      return argv[++i];
    };
    if (is("--m")) M = atoi(nxt());
    else if (is("--n")) N = atoi(nxt());
    else if (is("--k")) K = atoi(nxt());
    else if (is("--size")) M = N = K = atoi(nxt());
    else if (is("--reps")) reps = atoi(nxt());
    else {
      fprintf(stderr, "unknown arg %s\n", argv[i]);
      return 2;
    }
  }
  if (M % 256 || N % 128 || K % 64) {
    printf("RESULT status=SKIP (needs M%%256 N%%128 K%%64)\n");
    return 0;
  }
  const size_t nA = (size_t)M * K, nB = (size_t)N * K, nC = (size_t)M * N; // element counts of A, Bt, C
  std::vector<float> hA(nA), hB(nB);
  fill_random(hA, 21);
  fill_random(hB, 22);
  float* d32; // d32 := FP32 staging buffer for the uploads
  CUDA_CHECK(cudaMalloc(&d32, std::max(nA, nB) * 4));
  uint8_t *dA8, *dB8;
  __half *dA16, *dB16;
  float *dC8, *dC16; // dC8 := FP8 kernel output, dC16 := FP16 reference / kernel-10 output
  CUDA_CHECK(cudaMalloc(&dA8, nA));
  CUDA_CHECK(cudaMalloc(&dB8, nB));
  CUDA_CHECK(cudaMalloc(&dA16, nA * 2));
  CUDA_CHECK(cudaMalloc(&dB16, nB * 2));
  CUDA_CHECK(cudaMalloc(&dC8, nC * 4));
  CUDA_CHECK(cudaMalloc(&dC16, nC * 4));
  CUDA_CHECK(cudaMemcpy(d32, hA.data(), nA * 4, cudaMemcpyHostToDevice));
  f32_to_e4m3<<<(unsigned)((nA + 255) / 256), 256>>>(d32, dA8, nA, 4.f); // scale 4: use more of the E4M3 range
  CUDA_CHECK(cudaMemcpy(d32, hB.data(), nB * 4, cudaMemcpyHostToDevice));
  f32_to_e4m3<<<(unsigned)((nB + 255) / 256), 256>>>(d32, dB8, nB, 4.f);
  e4m3_to_half<<<(unsigned)((nA + 255) / 256), 256>>>(dA8, dA16, nA);
  e4m3_to_half_T<<<(unsigned)((nB + 255) / 256), 256>>>(dB8, dB16, N, K);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  cublasHandle_t cb;
  CUBLAS_CHECK(cublasCreate(&cb));

  const float alpha = 1.f / 16.f; // undo the two scale-4 quantisations
  launch_k13(dA8, dB8, dC8, M, N, K, alpha);
  cublas_gemmex_f16_rowmajor(cb, dA16, dB16, dC16, M, N, K, alpha, 0.f);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<float> g(nC), r(nC);
  CUDA_CHECK(cudaMemcpy(g.data(), dC8, nC * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(r.data(), dC16, nC * 4, cudaMemcpyDeviceToHost));
  auto cr = compare(g, r);
  // FP64 CPU recheck of 512 samples using the *quantised* inputs (decode E4M3 on the host through the device-dequantised halves)
  std::vector<__half> a16(nA), b16(nB);
  CUDA_CHECK(cudaMemcpy(a16.data(), dA16, nA * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(b16.data(), dB16, nB * 2, cudaMemcpyDeviceToHost));
  uint32_t st = 5u; // st := xorshift state picking the sampled (i, j)
  double e = 0, m = 0;
  for (int s = 0; s < 512; ++s) {
    st ^= st << 13;
    st ^= st >> 17;
    st ^= st << 5;
    int i = st % M;
    st ^= st << 13;
    st ^= st >> 17;
    st ^= st << 5;
    int j = st % N;
    double acc = 0;
    for (int k = 0; k < K; ++k)
      acc += (double)__half2float(a16[(size_t)i * K + k]) * __half2float(b16[(size_t)k * N + j]);
    acc *= alpha;
    track_max(e, std::fabs(acc - g[(size_t)i * N + j]));
    m = std::max(m, std::fabs(acc));
  }
  const double tol = 16.0 * std::sqrt((double)K) * std::ldexp(1.0, -24);
  const bool pass = cr.rel_err <= tol && e / m <= tol;

  // timing (interleaved, same process): FP8 kernel 13, FP16 kernel 10, cuBLAS FP16
  EventTimer t;
  std::vector<float> t8, t16, tb; // t8 / t16 / tb := times of FP8 k13, FP16 k10, cuBLAS FP16
  for (int i = 0; i < 5 + reps; ++i) {
    t.start();
    launch_k13(dA8, dB8, dC8, M, N, K, alpha);
    float a = t.stop();
    t.start();
    launch_k10<>(dA16, dB16, dC16, M, N, K, 1.f, 0.f, 0);
    float b = t.stop();
    t.start();
    cublas_gemmex_f16_rowmajor(cb, dA16, dB16, dC16, M, N, K, 1.f, 0.f);
    float c = t.stop();
    if (i >= 5) {
      t8.push_back(a);
      t16.push_back(b);
      tb.push_back(c);
    }
  }
  const double fl = 2.0 * M * N * K;
  float* d;
  CUDA_CHECK(cudaMalloc(&d, 4096));
  int iters = 20000, sms; // iters := MMA loop trips, sms := SM count
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
  mma8_kernel<<<sms * 4, 256>>>(d, 100);
  CUDA_CHECK(cudaDeviceSynchronize());
  t.start();
  mma8_kernel<<<sms * 4, 256>>>(d, iters);
  float pm = t.stop();                                                    // pm := time of the MMA-ceiling kernel (ms)
  double peak8 = 8192.0 * 8 * iters * 8.0 * sms * 4 / (pm * 1e-3) / 1e12; // m16n8k32 = 16*8*32*2 = 8192 flop per mma
  printf("RESULT M=%d N=%d K=%d status=%s rel_err_vs_cublas_fp16=%.3e cpu_rel_err=%.3e tol=%.3e fp8_tflops=%.3f "
         "fp16_k10_tflops=%.3f cublas_fp16_tflops=%.3f fp8_vs_fp16_k10=%.2f fp8_mma_ceiling_tflops=%.1f\n",
         M, N, K, pass ? "PASS" : "FAIL", cr.rel_err, e / m, tol, fl / (median(t8) * 1e-3) / 1e12,
         fl / (median(t16) * 1e-3) / 1e12, fl / (median(tb) * 1e-3) / 1e12, median(t16) / median(t8), peak8);
  return pass ? 0 : 1;
}
