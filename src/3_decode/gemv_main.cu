// gemv_main.cu — weight-only quantised GEMV / skinny GEMM for decode:  Y[M x N] = X[M x K] · W[N x K]^T
//   ./gemv --impl w4|fp8|cublas --m 1 --n 4096 --k 4096 [--check] [--reps 50] [--warmup 10] [--no-flush]
//   w4     = INT4 weights, FP16 group scales (g = 128), this repo's kernel   (src/3_decode/wq_gemv.cuh)
//   fp8    = FP8 E4M3 weights, FP32 per-channel scales, this repo's kernel
//   cublas = cublasGemmEx with the original FP16 weights (FP32 accumulate, FP16 out): the baseline
// Prints one "RESULT ..." line. Two errors are reported and never mixed:
//   rel_err   : kernel vs an FP64 CPU product with the *dequantised* weights it is supposed to use (checks the kernel;
//               gated by --check). For cuBLAS: vs FP64 with the FP16 weights.
//   quant_err : FP64 product with the dequantised weights vs FP64 product with the original FP16 weights
//               (the error of the quantisation scheme itself; reported, not gated).
// Tolerance (max-norm, relative to max|ref|): FP16 output rounding 2^-11 + the FP32-accumulation term 16*sqrt(K)*2^-24
// of docs/correctness.md. Timing flushes the L2 (untimed write of 4x L2) before every launch: a 4096x4096 INT4 matrix
// is only 8 MB and would otherwise be served from the 32 MB L2.
#include <cstring>
#include <string>

#include "common.cuh"
#include "3_decode/wq_gemv.cuh"

int main(int argc, char** argv) {
  int M = 1, N = 4096, K = 4096, reps = 50, warmup = 10;
  bool check = false, flush = true;
  std::string impl = "w4";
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
    else if (is("--reps")) reps = atoi(nxt());
    else if (is("--warmup")) warmup = atoi(nxt());
    else if (is("--impl")) impl = nxt();
    else if (is("--check")) check = true;
    else if (is("--no-flush")) flush = false;
    else {
      fprintf(stderr, "unknown arg %s\n", argv[i]);
      return 2;
    }
  }
  const int fmt = impl == "w4" ? kW4G128 : impl == "fp8" ? kFp8PerChannel : -1; // fmt := weight format, -1 = cuBLAS
  if (fmt < 0 && impl != "cublas") {
    fprintf(stderr, "--impl must be w4, fp8 or cublas\n");
    return 2;
  }
  if (fmt >= 0 && !wq_shape_ok(fmt, M, N, K)) {
    printf("RESULT impl=%s M=%d N=%d K=%d status=SKIP_SHAPE (M<=16, N%%16, K%%%d)\n", impl.c_str(), M, N, K,
           fmt == kW4G128 ? 256 : 128);
    return 0;
  }

  // Inputs: W and X uniform in [-1, 1), rounded to FP16 (the "original" FP16 model weights / activations).
  std::vector<float> W((size_t)N * K), X((size_t)M * K);
  fill_random(W, 7);
  fill_random(X, 8);
  for (auto& v : W) v = __half2float(__float2half(v));
  for (auto& v : X) v = __half2float(__float2half(v));
  std::vector<__half> X16(X.size()), W16;
  for (size_t i = 0; i < X.size(); ++i) X16[i] = __float2half(X[i]);

  // Quantise + pack (offline in a real system: not timed).
  std::vector<uint32_t> pw4;   // pw4 := packed INT4 weights
  std::vector<uint8_t> pf8;    // pf8 := packed FP8 weights
  std::vector<__half> s4;      // s4 := INT4 group scales [K/128][N]
  std::vector<float> s8, wref; // s8 := FP8 row scales, wref := weights as the kernel sees them
  void *dW = nullptr, *dS = nullptr;
  size_t wbytes = 0, sbytes = 0; // wbytes / sbytes := device bytes of weights / scales
  if (fmt == kW4G128) {
    pack_w4(W, N, K, pw4, s4, wref);
    wbytes = pw4.size() * 4;
    sbytes = s4.size() * 2;
  } else if (fmt == kFp8PerChannel) {
    pack_fp8(W, N, K, pf8, s8, wref);
    wbytes = pf8.size();
    sbytes = s8.size() * 4;
  } else {
    W16.resize(W.size());
    for (size_t i = 0; i < W.size(); ++i) W16[i] = __float2half(W[i]);
    wbytes = W16.size() * 2;
  }
  CUDA_CHECK(cudaMalloc(&dW, wbytes));
  CUDA_CHECK(cudaMemcpy(dW,
                        fmt == kW4G128          ? (void*)pw4.data()
                        : fmt == kFp8PerChannel ? (void*)pf8.data()
                                                : (void*)W16.data(),
                        wbytes, cudaMemcpyHostToDevice));
  if (sbytes) {
    CUDA_CHECK(cudaMalloc(&dS, sbytes));
    CUDA_CHECK(cudaMemcpy(dS, fmt == kW4G128 ? (void*)s4.data() : (void*)s8.data(), sbytes, cudaMemcpyHostToDevice));
  }
  __half *dX, *dY;
  CUDA_CHECK(cudaMalloc(&dX, X16.size() * 2));
  CUDA_CHECK(cudaMalloc(&dY, (size_t)M * N * 2));
  CUDA_CHECK(cudaMemcpy(dX, X16.data(), X16.size() * 2, cudaMemcpyHostToDevice));
  cublasHandle_t cb;
  CUBLAS_CHECK(cublasCreate(&cb));
  const float one = 1.f, zero = 0.f;
  auto run = [&]() {
    if (fmt >= 0) launch_wq_gemm(fmt, dW, dS, dX, dY, M, N, K);
    else // row-major Y[M][N] = X W^T  <=>  column-major Y^T[N][M] = (W^T)^T X^T, with W^T col-major = W row-major
      CUBLAS_CHECK(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, dW, CUDA_R_16F, K, dX, CUDA_R_16F, K,
                                &zero, dY, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  };

  const char* status = "NOCHECK";
  double rel = -1, qerr = -1; // rel := kernel error, qerr := quantisation error
  const double tol = std::ldexp(1.0, -11) + 16.0 * std::sqrt((double)K) * std::ldexp(1.0, -24);
  if (check) {
    CUDA_CHECK(cudaMemset(dY, 0xff, (size_t)M * N * 2)); // NaN pattern: unwritten outputs fail
    run();
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__half> got((size_t)M * N);
    CUDA_CHECK(cudaMemcpy(got.data(), dY, got.size() * 2, cudaMemcpyDeviceToHost));
    double e = 0, m = 0, qe = 0, qm = 0; // (e, m) / (qe, qm) := max |err| / max |ref| for rel / qerr
    for (int n = 0; n < N; ++n) {
      const float* wq = fmt >= 0 ? &wref[(size_t)n * K] : nullptr;   // wq := dequantised row n (null for cuBLAS)
      const float* wo = &W[(size_t)n * K];                           // wo := original FP16 row n
      const double sc = fmt == kFp8PerChannel ? (double)s8[n] : 1.0; // sc := row scale still to apply (FP8 only)
      for (int mm = 0; mm < M; ++mm) {
        const float* xr = &X[(size_t)mm * K];
        double yq = 0, yo = 0; // yq := Y with dequantised W, yo := Y with original W (FP64)
        for (int k = 0; k < K; ++k) {
          yo += (double)wo[k] * xr[k];
          if (wq) yq += (double)wq[k] * xr[k];
        }
        yq *= sc;
        const double ref = fmt >= 0 ? yq : yo;
        track_max(e, std::fabs((double)__half2float(got[(size_t)mm * N + n]) - ref));
        m = std::max(m, std::fabs(ref));
        if (fmt >= 0) {
          track_max(qe, std::fabs(yq - yo));
          qm = std::max(qm, std::fabs(yo));
        }
      }
    }
    rel = e / m;
    qerr = fmt >= 0 ? qe / qm : 0.0;
    status = rel <= tol ? "PASS" : "FAIL";
  }

  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  const size_t flush_bytes = std::max<size_t>(4 * (size_t)prop.l2CacheSize, 64u << 20); // flush_bytes := 4 x L2
  char* dF = nullptr;
  if (flush) CUDA_CHECK(cudaMalloc(&dF, flush_bytes));
  EventTimer timer;
  std::vector<float> ms;
  for (int i = 0; i < warmup + reps; ++i) {
    if (flush) CUDA_CHECK(cudaMemsetAsync(dF, i & 0xff, flush_bytes));
    timer.start();
    run();
    float t = timer.stop();
    CUDA_CHECK(cudaGetLastError());
    if (i >= warmup) ms.push_back(t);
  }
  const double med = median(ms), mn = *std::min_element(ms.begin(), ms.end());
  const double bytes = (double)wbytes + sbytes + 2.0 * M * K + 2.0 * M * N; // weights + scales + X + Y
  printf("RESULT impl=%s M=%d N=%d K=%d status=%s rel_err=%.3e quant_err=%.3e tol=%.3e median_ms=%.4f min_ms=%.4f "
         "bytes=%.0f gbps=%.1f tflops=%.3f reps=%d flush=%d\n",
         impl.c_str(), M, N, K, status, rel, qerr, tol, med, mn, bytes, bytes / (med * 1e-3) / 1e9,
         2.0 * M * N * K / (med * 1e-3) / 1e12, reps, (int)flush);
  return strcmp(status, "FAIL") ? 0 : 1;
}
