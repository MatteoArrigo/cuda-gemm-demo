// attn_main.cu — correctness + benchmark driver for the fused attention kernel.
//   ./attn --impl flash|unfused --b 2 --h 16 --s 4096 --d 64 [--causal] [--variant 0..3, default: tuned winner] [--check] [--reps 20]
// Prints one "RESULT ..." line. --check compares against (a) an independent double-precision CPU recomputation of
// sampled output rows (uses the FP16-rounded inputs) and (b) the unfused cuBLAS pipeline over the whole tensor.
#include <cstring>
#include <string>

#include "attention/attn_baseline.cuh"
#include "attention/flash_attn.cuh"
#include "common.cuh"

int main(int argc, char** argv) {
  int B = 2, H = 16, S = 2048, D = 64, reps = 20, warmup = 5, variant = kFlashAuto;
  bool causal = false, check = false;
  std::string impl = "flash";
  float qk_scale = 3.f; // |q|,|k| ~ U(-3,3): logits std ~3 -> peaked softmax (a real test)
  for (int i = 1; i < argc; ++i) {
    auto is = [&](const char* s) { return !strcmp(argv[i], s); };
    auto nxt = [&]() {
      if (i + 1 >= argc) {
        fprintf(stderr, "missing value\n");
        exit(2);
      }
      return argv[++i];
    };
    if (is("--b")) B = atoi(nxt());
    else if (is("--h")) H = atoi(nxt());
    else if (is("--s")) S = atoi(nxt());
    else if (is("--d")) D = atoi(nxt());
    else if (is("--reps")) reps = atoi(nxt());
    else if (is("--warmup")) warmup = atoi(nxt());
    else if (is("--variant")) variant = atoi(nxt());
    else if (is("--impl")) impl = nxt();
    else if (is("--qk-scale")) qk_scale = (float)atof(nxt());
    else if (is("--causal")) causal = true;
    else if (is("--check")) check = true;
    else {
      fprintf(stderr, "unknown arg %s\n", argv[i]);
      return 2;
    }
  }
  const bool unfused = impl == "unfused";
  if (variant == kFlashAuto) variant = flash_auto_variant(causal);
  if (unfused && S % 8) {
    printf("RESULT impl=%s status=SKIP (unfused needs S%%8==0)\n", impl.c_str());
    return 0;
  }
  const size_t n = (size_t)B * H * S * D;                                      // n := elements per Q / K / V / O tensor
  const double flops = 4.0 * B * H * (double)S * S * D * (causal ? 0.5 : 1.0); // 2 GEMMs x 2 flop; causal: half

  std::vector<float> hq(n), hk(n), hv(n);
  fill_random(hq, 11);
  fill_random(hk, 12);
  fill_random(hv, 13);
  for (auto& x : hq) x *= qk_scale;
  for (auto& x : hk) x *= qk_scale;
  float* d32; // d32 := FP32 staging buffer for the host -> FP16 upload
  CUDA_CHECK(cudaMalloc(&d32, n * 4));
  __half *dq, *dk, *dv, *dout, *dref = nullptr;
  for (__half** p : {&dq, &dk, &dv, &dout}) CUDA_CHECK(cudaMalloc(p, n * 2));
  auto up = [&](const std::vector<float>& h, __half* d) {
    CUDA_CHECK(cudaMemcpy(d32, h.data(), n * 4, cudaMemcpyHostToDevice));
    f32_to_f16_kernel<<<(unsigned)((n + 255) / 256), 256>>>(d32, d, n);
  };
  up(hq, dq);
  up(hk, dk);
  up(hv, dv);
  cublasHandle_t cb;
  CUBLAS_CHECK(cublasCreate(&cb));
  __half* ws = nullptr;
  if (unfused || check) CUDA_CHECK(cudaMalloc(&ws, attn_unfused_workspace_bytes(H, S)));
  AttnParams p = make_attn_params(dq, dk, dv, dout, B, H, S, D);
  auto run = [&]() {
    if (unfused) attention_unfused(cb, p, D, causal, ws);
    else launch_flash(p, D, causal, variant);
  };

  const char* status = "NOCHECK";
  double cpu_err = -1, ref_err = -1; // cpu_err := vs FP64 CPU rows, ref_err := vs unfused pipeline
  // Gate = independent double-precision CPU reference. Output is FP16 (rounding 2^-11 = 4.9e-4) and P is rounded to
  // FP16 before P*V, so the fused kernel lands at ~3e-4; the unfused pipeline also rounds S to FP16 in HBM and is
  // ~5x less accurate (looser gate). The whole-tensor cross-check against the unfused pipeline is a sanity bound.
  const double kTol = unfused ? 5e-3 : 1e-3, kCrossTol = 1e-2;
  if (check) {
    CUDA_CHECK(cudaMemset(dout, 0, n * 2));
    run();
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__half> got(n);
    CUDA_CHECK(cudaMemcpy(got.data(), dout, n * 2, cudaMemcpyDeviceToHost));
    // (a) independent double-precision CPU reference on sampled rows
    uint32_t st = 77u; // st := xorshift state picking the sampled rows
    double e = 0, m = 0;
    auto r16 = [](float x) { return (double)__half2float(__float2half(x)); };
    for (int t = 0; t < 48; ++t) {
      auto rnd = [&](int mod) {
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        return (int)(st % mod);
      };
      int b = rnd(B), h = rnd(H),
          i = (t < 4) ? (t == 0 ? 0 : S - 1 - (t - 1)) : rnd(S); // include first/last rows
      const size_t base = ((size_t)b * H + h) * S * D;           // base := offset of head (b, h)
      int lim = causal ? i + 1 : S;                              // lim := keys visible to query i
      std::vector<double> sc(lim);                               // sc[j] := score, then unnormalised softmax weight
      double mx = -1e300;
      for (int j = 0; j < lim; ++j) {
        double a = 0;
        for (int d = 0; d < D; ++d) a += r16(hq[base + (size_t)i * D + d]) * r16(hk[base + (size_t)j * D + d]);
        sc[j] = a / std::sqrt((double)D);
        mx = std::max(mx, sc[j]);
      }
      double sum = 0;
      for (int j = 0; j < lim; ++j) {
        sc[j] = std::exp(sc[j] - mx);
        sum += sc[j];
      }
      for (int d = 0; d < D; ++d) {
        double a = 0;
        for (int j = 0; j < lim; ++j) a += sc[j] * r16(hv[base + (size_t)j * D + d]);
        a /= sum;
        track_max(e, std::fabs(a - (double)__half2float(got[base + (size_t)i * D + d])));
        m = std::max(m, std::fabs(a));
      }
    }
    cpu_err = e / m;
    // (b) whole-tensor comparison against the unfused cuBLAS pipeline
    if (!unfused && S % 8 == 0) {
      CUDA_CHECK(cudaMalloc(&dref, n * 2));
      AttnParams pr = p;
      pr.o = dref;
      attention_unfused(cb, pr, D, causal, ws);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<__half> ref(n);
      CUDA_CHECK(cudaMemcpy(ref.data(), dref, n * 2, cudaMemcpyDeviceToHost));
      double e2 = 0, m2 = 0;
      for (size_t i = 0; i < n; ++i) {
        double a = __half2float(ref[i]), g = __half2float(got[i]);
        track_max(e2, std::fabs(a - g));
        m2 = std::max(m2, std::fabs(a));
      }
      ref_err = e2 / m2;
    }
    status = (cpu_err <= kTol && (ref_err < 0 || ref_err <= kCrossTol)) ? "PASS" : "FAIL";
  }

  EventTimer timer;
  std::vector<float> ms;
  for (int i = 0; i < warmup + reps; ++i) {
    timer.start();
    run();
    float t = timer.stop();
    if (i >= warmup) ms.push_back(t);
  }
  double med = median(ms), mn = *std::min_element(ms.begin(), ms.end()); // med / mn := median / best time (ms)
  printf("RESULT impl=%s variant=%d B=%d H=%d S=%d D=%d causal=%d status=%s cpu_rel_err=%.3e vs_unfused_rel_err=%.3e "
         "tol=%.1e median_ms=%.4f min_ms=%.4f tflops=%.3f reps=%d\n",
         impl.c_str(), variant, B, H, S, D, (int)causal, status, cpu_err, ref_err, kTol, med, mn,
         flops / (med * 1e-3) / 1e12, reps);
  return strcmp(status, "FAIL") ? 0 : 1;
}
