// main.cu — benchmark / correctness runner.
//   ./gemm --kernel N --m M --n N --k K [--check] [--reps 20] [--warmup 5] [--flush]
// Prints one machine-readable "RESULT ..." line (parsed by bench/run_all.py).
#include <cstring>
#include <functional>
#include <string>

#include "1_gemm/baselines.cuh"
#include "common.cuh"
#ifdef WITH_CUTLASS
#include "1_gemm/cutlass_gemm.cuh"
#endif
// ---- kernels are registered below; each step of the project adds one include + one entry ----
#include "1_gemm/kernels/01_naive.cuh"
#include "1_gemm/kernels/02_coalesced.cuh"
#include "1_gemm/kernels/03_smem_tiling.cuh"
#include "1_gemm/kernels/04_regblock_1d.cuh"
#include "1_gemm/kernels/05_regblock_2d.cuh"
#include "1_gemm/kernels/06_vectorized.cuh"
#include "1_gemm/kernels/07_warptile.cuh"
#include "1_gemm/kernels/08_async_pipeline.cuh"
#include "1_gemm/kernels/09_wmma.cuh"
#include "1_gemm/kernels/10_mma_ptx.cuh"
#include "1_gemm/kernels/15_tma_ws.cuh"
#ifdef WITH_CUTLASS
#include "1_gemm/kernels/14_cute_mma.cuh"
#endif
//@@KERNEL_INCLUDES@@

// Everything a launcher needs. A/B point to float (Part 1) or __half (Part 2) data.
struct GemmArgs {
  const void* A;
  const void* B;
  float* C;
  const float* bias;
  int M, N, K;
  float alpha, beta;
  cudaStream_t stream;
};

struct KernelInfo {
  int id;
  const char* name;
  bool fp16;      // true: A,B are __half, C is float (Part 2)
  int tm, tn, tk; // sizes must be multiples of these (0 = no constraint)
  std::function<void(const GemmArgs&)> run;
  bool bias_relu = false; // epilogue is relu(alpha*AB + beta*C + bias[col]); reference must match
};

static cublasHandle_t g_cublas; // g_cublas := shared cuBLAS handle (baselines and reference)

static std::vector<KernelInfo> registry() {
  std::vector<KernelInfo> r;
  r.push_back({0, "cublas_sgemm", false, 0, 0, 0, [](const GemmArgs& a) {
                 cublas_sgemm_rowmajor(g_cublas, (const float*)a.A, (const float*)a.B, a.C, a.M, a.N, a.K, a.alpha,
                                       a.beta);
               }});
  r.push_back({100, "cublas_gemmex_f16", true, 0, 0, 0, [](const GemmArgs& a) {
                 cublas_gemmex_f16_rowmajor(g_cublas, (const __half*)a.A, (const __half*)a.B, a.C, a.M, a.N, a.K,
                                            a.alpha, a.beta);
               }});
  r.push_back({1, "naive", false, 0, 0, 0, [](const GemmArgs& a) {
                 launch_k01((const float*)a.A, (const float*)a.B, a.C, a.M, a.N, a.K, a.alpha, a.beta, a.stream);
               }});
  r.push_back({2, "coalesced", false, 0, 0, 0, [](const GemmArgs& a) {
                 launch_k02((const float*)a.A, (const float*)a.B, a.C, a.M, a.N, a.K, a.alpha, a.beta, a.stream);
               }});
  r.push_back({3, "smem_tiling", false, 32, 32, 32, [](const GemmArgs& a) {
                 launch_k03((const float*)a.A, (const float*)a.B, a.C, a.M, a.N, a.K, a.alpha, a.beta, a.stream);
               }});
  r.push_back({4, "regblock_1d", false, 64, 64, 8, [](const GemmArgs& a) {
                 launch_k04((const float*)a.A, (const float*)a.B, a.C, a.M, a.N, a.K, a.alpha, a.beta, a.stream);
               }});
  r.push_back({5, "regblock_2d", false, 128, 128, 8, [](const GemmArgs& a) {
                 launch_k05((const float*)a.A, (const float*)a.B, a.C, a.M, a.N, a.K, a.alpha, a.beta, a.stream);
               }});
  r.push_back({6, "vectorized", false, 128, 128, 8, [](const GemmArgs& a) {
                 launch_k06((const float*)a.A, (const float*)a.B, a.C, a.M, a.N, a.K, a.alpha, a.beta, a.stream);
               }});
  r.push_back({7, "warptile", false, 128, 128, 8, [](const GemmArgs& a) {
                 launch_k07((const float*)a.A, (const float*)a.B, a.C, a.M, a.N, a.K, a.alpha, a.beta, a.stream);
               }});
  r.push_back({8, "async_3stage", false, 128, 128, 16, [](const GemmArgs& a) {
                 launch_k08<3>((const float*)a.A, (const float*)a.B, a.C, a.M, a.N, a.K, a.alpha, a.beta, a.stream);
               }});
  r.push_back({82, "async_2stage", false, 128, 128, 16, [](const GemmArgs& a) {
                 launch_k08<2>((const float*)a.A, (const float*)a.B, a.C, a.M, a.N, a.K, a.alpha, a.beta, a.stream);
               }});
  r.push_back({84, "async_4stage", false, 128, 128, 16, [](const GemmArgs& a) {
                 launch_k08<4>((const float*)a.A, (const float*)a.B, a.C, a.M, a.N, a.K, a.alpha, a.beta, a.stream);
               }});
  r.push_back({9, "wmma", true, 128, 128, 32, [](const GemmArgs& a) {
                 launch_k09((const __half*)a.A, (const __half*)a.B, a.C, a.M, a.N, a.K, a.alpha, a.beta, a.stream);
               }});
  // id 10 = tuned default (winner of the sweep in results/tuning_mma_ptx.csv); 1002-1004 = stage ablation at 128x128x32/w64x32
  r.push_back({10, "mma_ptx", true, 1, 8, 8,
               [](const GemmArgs& a) { // any M; N, K multiples of 8 (EDGE path handles ragged tiles)
                 launch_k10<256, 128, 32, 64, 64, 3>((const __half*)a.A, (const __half*)a.B, a.C, a.M, a.N, a.K,
                                                     a.alpha, a.beta, a.stream);
               }});
  r.push_back({1004, "mma_ptx_4stage", true, 128, 128, 32, [](const GemmArgs& a) {
                 launch_k10<128, 128, 32, 64, 32, 4>((const __half*)a.A, (const __half*)a.B, a.C, a.M, a.N, a.K,
                                                     a.alpha, a.beta, a.stream);
               }});
  r.push_back({1002, "mma_ptx_2stage", true, 128, 128, 32, [](const GemmArgs& a) {
                 launch_k10<128, 128, 32, 64, 32, 2>((const __half*)a.A, (const __half*)a.B, a.C, a.M, a.N, a.K,
                                                     a.alpha, a.beta, a.stream);
               }});
  r.push_back({1003, "mma_ptx_3stage", true, 128, 128, 32, [](const GemmArgs& a) {
                 launch_k10<128, 128, 32, 64, 32, 3>((const __half*)a.A, (const __half*)a.B, a.C, a.M, a.N, a.K,
                                                     a.alpha, a.beta, a.stream);
               }});
#ifdef WITH_CUTLASS
  r.push_back({101, "cutlass_f16", true, 0, 0, 0, [](const GemmArgs& a) {
                 cutlass_gemm_f16((const __half*)a.A, (const __half*)a.B, a.C, a.M, a.N, a.K, a.alpha, a.beta,
                                  a.stream);
               }});
#endif
  // ---- autotuning variants of kernel 10 (tile / warp / stage sweep, see README) ----
  r.push_back({1101, "mma_128x128x32_w64x64_s3", true, 128, 128, 32, [](const GemmArgs& a) {
                 launch_k10<128, 128, 32, 64, 64, 3>((const __half*)a.A, (const __half*)a.B, a.C, a.M, a.N, a.K,
                                                     a.alpha, a.beta, a.stream);
               }});
  r.push_back({1102, "mma_128x256x32_w64x64_s3", true, 128, 256, 32, [](const GemmArgs& a) {
                 launch_k10<128, 256, 32, 64, 64, 3>((const __half*)a.A, (const __half*)a.B, a.C, a.M, a.N, a.K,
                                                     a.alpha, a.beta, a.stream);
               }});
  r.push_back({1103, "mma_256x128x32_w64x64_s3", true, 256, 128, 32, [](const GemmArgs& a) {
                 launch_k10<256, 128, 32, 64, 64, 3>((const __half*)a.A, (const __half*)a.B, a.C, a.M, a.N, a.K,
                                                     a.alpha, a.beta, a.stream);
               }});
  r.push_back({1104, "mma_128x128x64_w64x32_s3", true, 128, 128, 64, [](const GemmArgs& a) {
                 launch_k10<128, 128, 64, 64, 32, 3>((const __half*)a.A, (const __half*)a.B, a.C, a.M, a.N, a.K,
                                                     a.alpha, a.beta, a.stream);
               }});
  r.push_back({1105, "mma_128x128x32_w32x64_s4", true, 128, 128, 32, [](const GemmArgs& a) {
                 launch_k10<128, 128, 32, 32, 64, 4>((const __half*)a.A, (const __half*)a.B, a.C, a.M, a.N, a.K,
                                                     a.alpha, a.beta, a.stream);
               }});
  r.push_back({1106, "mma_64x128x32_w32x32_s4", true, 64, 128, 32, [](const GemmArgs& a) {
                 launch_k10<64, 128, 32, 32, 32, 4>((const __half*)a.A, (const __half*)a.B, a.C, a.M, a.N, a.K, a.alpha,
                                                    a.beta, a.stream);
               }});
  r.push_back({1107, "mma_128x64x32_w32x32_s4", true, 128, 64, 32, [](const GemmArgs& a) {
                 launch_k10<128, 64, 32, 32, 32, 4>((const __half*)a.A, (const __half*)a.B, a.C, a.M, a.N, a.K, a.alpha,
                                                    a.beta, a.stream);
               }});
  r.push_back({1108, "mma_128x128x32_w64x32_s5", true, 128, 128, 32, [](const GemmArgs& a) {
                 launch_k10<128, 128, 32, 64, 32, 5>((const __half*)a.A, (const __half*)a.B, a.C, a.M, a.N, a.K,
                                                     a.alpha, a.beta, a.stream);
               }});
  // A-tile padding ablation of kernel 8 (PAD=4 removes smem load conflicts, costs smem)
  r.push_back({1082, "async_2stage_pad4", false, 128, 128, 16, [](const GemmArgs& a) {
                 launch_k08<2, 4>((const float*)a.A, (const float*)a.B, a.C, a.M, a.N, a.K, a.alpha, a.beta, a.stream);
               }});
  r.push_back({1083, "async_3stage_pad4", false, 128, 128, 16, [](const GemmArgs& a) {
                 launch_k08<3, 4>((const float*)a.A, (const float*)a.B, a.C, a.M, a.N, a.K, a.alpha, a.beta, a.stream);
               }});
  r.push_back({1084, "async_4stage_pad4", false, 128, 128, 16, [](const GemmArgs& a) {
                 launch_k08<4, 4>((const float*)a.A, (const float*)a.B, a.C, a.M, a.N, a.K, a.alpha, a.beta, a.stream);
               }});
  // ---- stretch features of kernel 10: grouped (L2-friendly) block order, fused vs unfused bias+ReLU epilogue ----
  r.push_back({1031, "mma_ptx_group4", true, 1, 8, 8, [](const GemmArgs& a) {
                 launch_k10<256, 128, 32, 64, 64, 3, 4>((const __half*)a.A, (const __half*)a.B, a.C, a.M, a.N, a.K,
                                                        a.alpha, a.beta, a.stream);
               }});
  r.push_back({1032, "mma_ptx_group8", true, 1, 8, 8, [](const GemmArgs& a) {
                 launch_k10<256, 128, 32, 64, 64, 3, 8>((const __half*)a.A, (const __half*)a.B, a.C, a.M, a.N, a.K,
                                                        a.alpha, a.beta, a.stream);
               }});
  r.push_back({11, "mma_ptx_fused_bias_relu", true, 1, 8, 8,
               [](const GemmArgs& a) {
                 launch_k10<256, 128, 32, 64, 64, 3, 0, 1>((const __half*)a.A, (const __half*)a.B, a.C, a.M, a.N, a.K,
                                                           a.alpha, a.beta, a.stream, a.bias);
               },
               true});
  r.push_back({12, "mma_ptx_unfused_bias_relu", true, 1, 8, 8,
               [](const GemmArgs& a) {
                 launch_k10_unfused_bias_relu((const __half*)a.A, (const __half*)a.B, a.C, a.M, a.N, a.K, a.alpha,
                                              a.beta, a.stream, a.bias);
               },
               true});
#ifdef WITH_CUTLASS
  // ---- kernel 14: kernel 10 re-written with CuTe (same tile configs as 10 / 1101 / 1104 / 1105 for a 1:1 comparison) ----
  r.push_back({14, "cute_mma", true, 256, 128, 32, [](const GemmArgs& a) {
                 k14::launch<256, 128, 32, 64, 64, 3>((const __half*)a.A, (const __half*)a.B, a.C, a.M, a.N, a.K,
                                                      a.alpha, a.beta, a.stream);
               }});
  r.push_back({1401, "cute_128x128x32_w64x64_s3", true, 128, 128, 32, [](const GemmArgs& a) {
                 k14::launch<128, 128, 32, 64, 64, 3>((const __half*)a.A, (const __half*)a.B, a.C, a.M, a.N, a.K,
                                                      a.alpha, a.beta, a.stream);
               }});
  r.push_back({1404, "cute_128x128x64_w64x32_s3", true, 128, 128, 64, [](const GemmArgs& a) {
                 k14::launch<128, 128, 64, 64, 32, 3>((const __half*)a.A, (const __half*)a.B, a.C, a.M, a.N, a.K,
                                                      a.alpha, a.beta, a.stream);
               }});
  r.push_back({1405, "cute_128x128x32_w32x64_s4", true, 128, 128, 32, [](const GemmArgs& a) {
                 k14::launch<128, 128, 32, 32, 64, 4>((const __half*)a.A, (const __half*)a.B, a.C, a.M, a.N, a.K,
                                                      a.alpha, a.beta, a.stream);
               }});
#endif
  // ---- kernel 15: kernel 10's math, TMA + mbarrier ring + warp-specialised producer (sm_90+ copy engine, no wgmma) ----
  r.push_back({15, "tma_ws", true, 256, 128, 32, [](const GemmArgs& a) {
                 k15::launch((const __half*)a.A, (const __half*)a.B, a.C, a.M, a.N, a.K, a.alpha, a.beta, a.stream);
               }});
  //@@KERNEL_ENTRIES@@
  return r;
}

// FP16 tolerance: see docs/correctness.md. rel_err <= kFp16TolC * sqrt(K) * 2^-24.
static constexpr double kFp16TolC = 16.0;
static constexpr double kFp32Tol = 1e-4;

int main(int argc, char** argv) {
  int kid = 0, M = 1024, N = 1024, K = 1024, reps = 20, warmup = 5;
  bool check = false, flush = false, list = false;
  float alpha = 1.f, beta = 0.f;
  uint32_t seed = 1234;
  for (int i = 1; i < argc; ++i) {
    auto is = [&](const char* s) { return !strcmp(argv[i], s); };
    auto nxt = [&]() {
      if (i + 1 >= argc) {
        fprintf(stderr, "missing value for %s\n", argv[i]);
        exit(2);
      }
      return argv[++i];
    };
    if (is("--kernel")) kid = atoi(nxt());
    else if (is("--m")) M = atoi(nxt());
    else if (is("--n")) N = atoi(nxt());
    else if (is("--k")) K = atoi(nxt());
    else if (is("--size")) M = N = K = atoi(nxt());
    else if (is("--reps")) reps = atoi(nxt());
    else if (is("--warmup")) warmup = atoi(nxt());
    else if (is("--alpha")) alpha = (float)atof(nxt());
    else if (is("--beta")) beta = (float)atof(nxt());
    else if (is("--seed")) seed = (uint32_t)atoi(nxt());
    else if (is("--check")) check = true;
    else if (is("--flush")) flush = true;
    else if (is("--list")) list = true;
    else {
      fprintf(stderr, "unknown arg %s\n", argv[i]);
      return 2;
    }
  }
  auto reg = registry();
  if (list) {
    for (auto& k : reg) printf("%d %s\n", k.id, k.name);
    return 0;
  }
  const KernelInfo* ki = nullptr; // ki := the kernel selected with --kernel
  for (auto& k : reg)
    if (k.id == kid) ki = &k;
  if (!ki) {
    fprintf(stderr, "unknown kernel %d (use --list)\n", kid);
    return 2;
  }
  if ((ki->tm && M % ki->tm) || (ki->tn && N % ki->tn) || (ki->tk && K % ki->tk)) {
    printf("RESULT kernel=%d name=%s dtype=%s M=%d N=%d K=%d status=SKIP_TILE (needs M%%%d N%%%d K%%%d)\n", ki->id,
           ki->name, ki->fp16 ? "fp16" : "fp32", M, N, K, ki->tm, ki->tn, ki->tk);
    return 0;
  }

  CUBLAS_CHECK(cublasCreate(&g_cublas));
  const size_t nA = (size_t)M * K, nB = (size_t)K * N, nC = (size_t)M * N; // element counts of A, B, C

  // Host data (fixed seed). A, B, and the initial C are all in [-1, 1].
  std::vector<float> hA(nA), hB(nB), hC(nC), hBias(N);
  fill_random(hA, seed);
  fill_random(hB, seed + 1);
  fill_random(hC, seed + 2);
  fill_random(hBias, seed + 3);
  float* dBias;
  CUDA_CHECK(cudaMalloc(&dBias, N * 4));
  CUDA_CHECK(cudaMemcpy(dBias, hBias.data(), N * 4, cudaMemcpyHostToDevice));

  float *dA32, *dB32, *dC, *dC0; // dC0 := pristine initial C, copied into dC before each check
  CUDA_CHECK(cudaMalloc(&dA32, nA * 4));
  CUDA_CHECK(cudaMalloc(&dB32, nB * 4));
  CUDA_CHECK(cudaMalloc(&dC, nC * 4));
  CUDA_CHECK(cudaMalloc(&dC0, nC * 4));
  CUDA_CHECK(cudaMemcpy(dA32, hA.data(), nA * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dB32, hB.data(), nB * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dC0, hC.data(), nC * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dC, hC.data(), nC * 4, cudaMemcpyHostToDevice));

  __half *dA16 = nullptr, *dB16 = nullptr;
  if (ki->fp16) {
    CUDA_CHECK(cudaMalloc(&dA16, nA * 2));
    CUDA_CHECK(cudaMalloc(&dB16, nB * 2));
    f32_to_f16_kernel<<<(unsigned)((nA + 255) / 256), 256>>>(dA32, dA16, nA);
    f32_to_f16_kernel<<<(unsigned)((nB + 255) / 256), 256>>>(dB32, dB16, nB);
    CUDA_CHECK(cudaGetLastError());
  }
  GemmArgs args{ki->fp16 ? (const void*)dA16 : (const void*)dA32,
                ki->fp16 ? (const void*)dB16 : (const void*)dB32,
                dC,
                dBias,
                M,
                N,
                K,
                alpha,
                beta,
                0};
  auto run = [&]() { ki->run(args); };

  // ---------------- correctness (against the cuBLAS result of the same precision) -------
  const char* status = "NOCHECK";
  double rel = -1, tol = 0, cpu_rel = -1; // rel := vs cuBLAS, cpu_rel := vs FP64 CPU samples, tol := gate
  if (check) {
    float* dRef;
    CUDA_CHECK(cudaMalloc(&dRef, nC * 4));
    CUDA_CHECK(cudaMemcpy(dRef, dC0, nC * 4, cudaMemcpyDeviceToDevice));
    if (ki->fp16) cublas_gemmex_f16_rowmajor(g_cublas, dA16, dB16, dRef, M, N, K, alpha, beta);
    else cublas_sgemm_rowmajor(g_cublas, dA32, dB32, dRef, M, N, K, alpha, beta);
    if (ki->bias_relu) { // reference of the fused epilogue: cuBLAS GEMM, then bias + ReLU
      bias_relu_kernel<<<(unsigned)(((size_t)M * N / 4 + 255) / 256), 256>>>(dRef, dBias, M, N);
      CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaMemcpy(dC, dC0, nC * 4, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());
    run();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> got(nC), ref(nC);
    CUDA_CHECK(cudaMemcpy(got.data(), dC, nC * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref.data(), dRef, nC * 4, cudaMemcpyDeviceToHost));
    auto cr = compare(got, ref);
    rel = cr.rel_err;
    // Independent sanity check of BOTH the kernel and the cuBLAS reference: recompute 512
    // randomly chosen C entries on the CPU in double precision (FP16 kernels use the
    // FP16-rounded inputs). Reported as cpu_rel_err (max error / max |ref| over the samples).
    {
      uint32_t st = 99u; // st := xorshift state picking the sampled (i, j)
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
        for (int k = 0; k < K; ++k) {
          double a = hA[(size_t)i * K + k], b = hB[(size_t)k * N + j];
          if (ki->fp16) {
            a = __half2float(__float2half((float)a));
            b = __half2float(__float2half((float)b));
          }
          acc += a * b;
        }
        double expect = alpha * acc + beta * hC[(size_t)i * N + j]; // expect := FP64 reference of C[i][j]
        if (ki->bias_relu) expect = std::max(0.0, expect + hBias[j]);
        track_max(e, std::fabs(got[(size_t)i * N + j] - expect));
        m = std::max(m, std::fabs(expect));
      }
      cpu_rel = e / m;
    }
    tol = ki->fp16 ? kFp16TolC * std::sqrt((double)K) * std::ldexp(1.0, -24) : kFp32Tol;
    status = (rel <= tol && cpu_rel <= tol) ? "PASS" : "FAIL";
    cudaFree(dRef);
  }

  // ---------------- timing -----------------------------------------------------------
  char* dFlush = nullptr;
  const size_t flushBytes = 128u << 20; // 4x the 32 MB L2
  if (flush) CUDA_CHECK(cudaMalloc(&dFlush, flushBytes));
  EventTimer timer;
  std::vector<float> ms;
  for (int i = 0; i < warmup + reps; ++i) {
    if (flush) CUDA_CHECK(cudaMemsetAsync(dFlush, i & 0xff, flushBytes)); // evict L2 (untimed)
    timer.start();
    run();
    float t = timer.stop();
    CUDA_CHECK(cudaGetLastError());
    if (i >= warmup) ms.push_back(t);
  }
  double med = median(ms), mn = *std::min_element(ms.begin(), ms.end()); // med / mn := median / best time (ms)
  double tflops = 2.0 * M * N * K / (med * 1e-3) / 1e12;
  printf("RESULT kernel=%d name=%s dtype=%s M=%d N=%d K=%d status=%s rel_err=%.3e cpu_rel_err=%.3e tol=%.3e "
         "median_ms=%.4f min_ms=%.4f tflops=%.3f reps=%d warmup=%d flush=%d\n",
         ki->id, ki->name, ki->fp16 ? "fp16" : "fp32", M, N, K, status, rel, cpu_rel, tol, med, mn, tflops, reps,
         warmup, (int)flush);
  return strcmp(status, "FAIL") ? 0 : 1;
}
