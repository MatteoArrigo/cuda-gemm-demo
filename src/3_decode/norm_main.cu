// norm_main.cu — fused residual-add + RMSNorm + per-token FP8 quantisation vs the same three steps as separate kernels.
//   ./norm --impl fused|unfused --t 4096 --h 4096 [--check] [--reps 50] [--warmup 10] [--no-flush]
// Prints one "RESULT ..." line. --check against an FP64 CPU reference over every token:
//   * h must be bit-exact (fp16(x + r) is exactly representable work: one rounding);
//   * the per-token scale must match the FP64 one to 1e-5 relative;
//   * every FP8 code must be the correctly rounded value of y_ref / scale_ref: max error <= 0.5 ulp (+0.05 ulp slack for
//     FP32 vs FP64 arithmetic), measured in units of the E4M3 ulp at that magnitude ("fp8_ulp_err").
//     For the unfused path, y is stored in FP16 between kernels: its FP16 y is read back and checked to be the correctly
//     rounded FP64 y (<= 0.52 FP16 ulp: 0.5 + FP32-vs-FP64 slack, "y16_ulp_err"), and the scale and FP8 codes are then
//     checked against that FP16 y. (Rounding the FP64 y to FP16 in the reference instead is wrong: when y lies next to an
//     FP16 rounding boundary, FP32 and FP64 round to neighbouring FP16 values, and if that element is the token's max the
//     scale differs by one FP16 ulp, 2^-11..2^-10 relative. It showed up as a false FAIL at T = 16384.)
// quant_err = max|dequantised y - y_ref| / max|y_ref|: the FP8 format's error, reported separately, never gated.
// Bandwidth: own_bytes = what this implementation moves (fused 7H, unfused 13H per token); gbps = own_bytes / time.
#include <cuda_fp8.h>
#include <cstring>
#include <string>

#include "common.cuh"
#include "3_decode/fused_norm.cuh"

static double fp16_ulp(double a) { // spacing of FP16 values around |a| (10 mantissa bits, min exp -14)
  a = std::fabs(a);
  int e = a > 0 ? (int)std::floor(std::log2(a)) : -14;
  return std::ldexp(1.0, std::max(e, -14) - 10);
}
static double e4m3_ulp(double a) { // spacing of E4M3 values around |a| (3 mantissa bits, min exp -6)
  a = std::fabs(a);
  int e = a > 0 ? (int)std::floor(std::log2(a)) : -6;
  e = std::max(e, -6);
  return std::ldexp(1.0, e - 3);
}

int main(int argc, char** argv) {
  int T = 4096, H = 4096, reps = 50, warmup = 10;
  bool check = false, flush = true;
  std::string impl = "fused";
  const float eps = 1e-6f;
  for (int i = 1; i < argc; ++i) {
    auto is = [&](const char* s) { return !strcmp(argv[i], s); };
    auto nxt = [&]() {
      if (i + 1 >= argc) {
        fprintf(stderr, "missing value for %s\n", argv[i]);
        exit(2);
      }
      return argv[++i];
    };
    if (is("--t")) T = atoi(nxt());
    else if (is("--h")) H = atoi(nxt());
    else if (is("--impl")) impl = nxt();
    else if (is("--reps")) reps = atoi(nxt());
    else if (is("--warmup")) warmup = atoi(nxt());
    else if (is("--check")) check = true;
    else if (is("--no-flush")) flush = false;
    else {
      fprintf(stderr, "unknown arg %s\n", argv[i]);
      return 2;
    }
  }
  const bool fused = impl == "fused";
  if (!fused && impl != "unfused") {
    fprintf(stderr, "--impl must be fused or unfused\n");
    return 2;
  }
  if (H % 8 || H > 16384 || T < 1) {
    fprintf(stderr, "need H %% 8 == 0, H <= 16384\n");
    return 2;
  }
  const size_t n = (size_t)T * H; // n := elements per [T, H] tensor

  std::vector<float> hx(n), hr(n), hg(H);
  fill_random(hx, 31);
  fill_random(hr, 32);
  fill_random(hg, 33);
  for (auto& g : hg) g = 1.f + 0.5f * g; // gamma in [0.5, 1.5)
  std::vector<__half> x16(n), r16(n), g16(H);
  for (size_t i = 0; i < n; ++i) {
    x16[i] = __float2half(hx[i]);
    r16[i] = __float2half(hr[i]);
  }
  for (int i = 0; i < H; ++i) g16[i] = __float2half(hg[i]);
  __half *dx, *dr, *dg, *dh, *dyt = nullptr; // dyt := FP16 y between kernels (unfused only)
  uint8_t* dy;
  float* ds; // ds := per-token scales [T]
  CUDA_CHECK(cudaMalloc(&dx, n * 2));
  CUDA_CHECK(cudaMalloc(&dr, n * 2));
  CUDA_CHECK(cudaMalloc(&dg, H * 2));
  CUDA_CHECK(cudaMalloc(&dh, n * 2));
  CUDA_CHECK(cudaMalloc(&dy, n));
  CUDA_CHECK(cudaMalloc(&ds, T * 4));
  if (!fused) CUDA_CHECK(cudaMalloc(&dyt, n * 2));
  CUDA_CHECK(cudaMemcpy(dx, x16.data(), n * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dr, r16.data(), n * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dg, g16.data(), H * 2, cudaMemcpyHostToDevice));
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  auto run = [&]() {
    if (fused) launch_fused_norm(dx, dr, dg, dh, dy, ds, T, H, eps);
    else launch_unfused_norm(dx, dr, dg, dh, dyt, dy, ds, T, H, eps, prop.multiProcessorCount);
  };

  const char* status = "NOCHECK";
  double h_err = -1, s_err = -1, ulp_err = -1, qerr = -1, y16_err = -1; // see the header for each metric
  if (check) {
    CUDA_CHECK(cudaMemset(dh, 0xff, n * 2));
    CUDA_CHECK(cudaMemset(dy, 0xff, n));
    CUDA_CHECK(cudaMemset(ds, 0xff, T * 4));
    run();
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__half> gh(n);
    std::vector<uint8_t> gy(n);
    std::vector<float> gs(T);
    CUDA_CHECK(cudaMemcpy(gh.data(), dh, n * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gy.data(), dy, n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gs.data(), ds, T * 4, cudaMemcpyDeviceToHost));
    std::vector<__half> gyt;
    if (!fused) {
      gyt.resize(n);
      CUDA_CHECK(cudaMemcpy(gyt.data(), dyt, n * 2, cudaMemcpyDeviceToHost));
    }
    h_err = 0;
    s_err = 0;
    ulp_err = 0;
    y16_err = fused ? -1 : 0;
    double qe = 0, qm = 0;
    std::vector<double> y(H); // y := FP64 reference row: h, then y
    for (int t = 0; t < T; ++t) {
      double ss = 0; // ss := sum of h^2 of token t
      for (int k = 0; k < H; ++k) {
        const size_t i = (size_t)t * H + k;
        const float hv = // hv := reference h = fp16(x + r)
            __half2float(__float2half((float)((double)__half2float(x16[i]) + (double)__half2float(r16[i]))));
        track_max(h_err, std::fabs((double)__half2float(gh[i]) - hv));
        y[k] = hv;
        ss += (double)hv * hv;
      }
      const double rstd = 1.0 / std::sqrt(ss / H + eps); // rstd := 1 / RMS(h)
      double amax = 0;                                   // amax := max |y| of token t
      for (int k = 0; k < H; ++k) {
        y[k] = y[k] * rstd * (double)__half2float(g16[k]);
        if (!fused) { // the unfused path stores y in FP16: check it, then use it
          const double g = __half2float(gyt[(size_t)t * H + k]);
          track_max(y16_err, std::fabs(g - y[k]) / fp16_ulp(y[k]));
          y[k] = g;
        }
        amax = std::max(amax, std::fabs(y[k]));
      }
      const double sc = amax > 0 ? amax / 448.0 : 1.0; // sc := reference FP8 scale
      track_max(s_err, std::fabs(gs[t] - sc) / sc);
      for (int k = 0; k < H; ++k) {
        const size_t i = (size_t)t * H + k;
        __nv_fp8_e4m3 f;
        f.__x = gy[i];
        const double q = (double)(float)f, target = y[k] / sc; // q := kernel's FP8 value, target := exact y / scale
        track_max(ulp_err, std::fabs(q - target) / e4m3_ulp(target));
        track_max(qe, std::fabs(q * gs[t] - y[k]));
        qm = std::max(qm, std::fabs(y[k]));
      }
    }
    qerr = qe / qm;
    status = (h_err == 0 && s_err <= 1e-5 && ulp_err <= 0.55 && (fused || y16_err <= 0.52)) ? "PASS" : "FAIL";
  }

  const size_t flush_bytes = std::max<size_t>(4 * (size_t)prop.l2CacheSize, 64u << 20);
  char* dF = nullptr;
  if (flush) CUDA_CHECK(cudaMalloc(&dF, flush_bytes));
  EventTimer timer;
  std::vector<float> ms;
  for (int i = 0; i < warmup + reps; ++i) {
    if (flush) CUDA_CHECK(cudaMemsetAsync(dF, i & 0xff, flush_bytes));
    timer.start();
    run();
    float tt = timer.stop();
    CUDA_CHECK(cudaGetLastError());
    if (i >= warmup) ms.push_back(tt);
  }
  const double med = median(ms), mn = *std::min_element(ms.begin(), ms.end());
  const double fused_bytes = 7.0 * n + 4.0 * T + 2.0 * H;                // minimum traffic (fused)
  const double own = fused ? fused_bytes : 13.0 * n + 4.0 * T + 4.0 * H; // own := traffic of this implementation
  printf("RESULT impl=%s T=%d H=%d status=%s h_err=%.3e scale_rel_err=%.3e fp8_ulp_err=%.3f y16_ulp_err=%.3f "
         "quant_err=%.3e "
         "median_ms=%.4f min_ms=%.4f own_bytes=%.0f min_bytes=%.0f gbps=%.1f reps=%d flush=%d\n",
         impl.c_str(), T, H, status, h_err, s_err, ulp_err, y16_err, qerr, med, mn, own, fused_bytes,
         own / (med * 1e-3) / 1e9, reps, (int)flush);
  return strcmp(status, "FAIL") ? 0 : 1;
}
