// layer_main.cu — end-to-end GPT-style decoder layer: fused (this project's kernels) vs library composition.
//   ./layer --b 4 --s 2048 --h 16 --d 64 [--impl fused|library] [--check] [--cpu-check] [--reps 20]
#include <cstring>
#include <string>

#include "2_layer/transformer_layer.cuh"

static __half* upload(const std::vector<float>& h) { // upload(h) := new device FP16 copy of h
  __half* d;
  CUDA_CHECK(cudaMalloc(&d, h.size() * 2));
  std::vector<__half> t(h.size());
  for (size_t i = 0; i < h.size(); ++i) t[i] = __float2half(h[i]);
  CUDA_CHECK(cudaMemcpy(d, t.data(), h.size() * 2, cudaMemcpyHostToDevice));
  return d;
}
// rnd := n values uniform in [offset - scale, offset + scale), already FP16-exact
static std::vector<float> rnd(size_t n, uint32_t seed, float scale, float offset = 0.f) {
  std::vector<float> v(n);
  fill_random(v, seed);
  for (auto& x : v) x = __half2float(__float2half(x * scale + offset)); // pre-round to FP16 (host copy == device copy)
  return v;
}

// ---- independent FP64 CPU forward pass (small configs only) ----
using Vd = std::vector<double>;
static Vd ln_cpu(const Vd& x, const std::vector<float>& g, const std::vector<float>& b, int T, int dm) {
  Vd y(x.size());
  for (int t = 0; t < T; ++t) {
    double m = 0, v = 0; // m := mean, v := variance of row t
    for (int i = 0; i < dm; ++i) m += x[(size_t)t * dm + i];
    m /= dm;
    for (int i = 0; i < dm; ++i) {
      double d = x[(size_t)t * dm + i] - m;
      v += d * d;
    }
    v /= dm;
    for (int i = 0; i < dm; ++i)
      y[(size_t)t * dm + i] = (x[(size_t)t * dm + i] - m) / std::sqrt(v + 1e-5) * g[i] + b[i];
  }
  return y;
}
static Vd gemm_cpu(const Vd& X, const std::vector<float>& W, const std::vector<float>& bias, int T, int K, int N) {
  Vd Y((size_t)T * N);
  for (int t = 0; t < T; ++t)
    for (int n = 0; n < N; ++n) {
      double a = bias[n]; // a := Y[t][n], accumulated in FP64
      for (int k = 0; k < K; ++k) a += X[(size_t)t * K + k] * (double)W[(size_t)k * N + n];
      Y[(size_t)t * N + n] = a;
    }
  return Y;
}

int main(int argc, char** argv) {
  LayerDims d{2, 1024, 16, 64}; // d := {B, S, H, D} defaults
  int reps = 20, warmup = 5, variant = kFlashAuto;
  bool check = false, cpu_check = false;
  std::string impl = "fused";
  for (int i = 1; i < argc; ++i) {
    auto is = [&](const char* s) { return !strcmp(argv[i], s); };
    auto nxt = [&]() {
      if (i + 1 >= argc) {
        fprintf(stderr, "missing value\n");
        exit(2);
      }
      return argv[++i];
    };
    if (is("--b")) d.B = atoi(nxt());
    else if (is("--s")) d.S = atoi(nxt());
    else if (is("--h")) d.H = atoi(nxt());
    else if (is("--d")) d.D = atoi(nxt());
    else if (is("--reps")) reps = atoi(nxt());
    else if (is("--impl")) impl = nxt();
    else if (is("--variant")) variant = atoi(nxt());
    else if (is("--check")) check = true;
    else if (is("--cpu-check")) cpu_check = true;
    else {
      fprintf(stderr, "unknown arg %s\n", argv[i]);
      return 2;
    }
  }
  const int T = d.T(), dm = d.dm(), dff = d.dff(); // T := tokens, dm := model width, dff := MLP width
  // LayerNorm runs dm/8 threads per row (whole warps, <= 1024); the unfused attention baseline needs S % 8 == 0.
  if (dm % 256 || dm > 8192 || d.S % 8) {
    fprintf(stderr, "need H*D %% 256 == 0, H*D <= 8192 and S %% 8 == 0\n");
    return 2;
  }

  auto wscale = [](int fan_in) { return std::sqrt(3.f / fan_in); }; // U(-1,1) * wscale has variance 1/fan_in
  std::vector<float> hx = rnd((size_t)T * dm, 1, 2.f), hg1 = rnd(dm, 2, 0.1f, 1.f), hb1 = rnd(dm, 3, 0.1f),
                     hg2 = rnd(dm, 4, 0.1f, 1.f), hb2 = rnd(dm, 5, 0.1f),
                     hwqkv = rnd((size_t)dm * 3 * dm, 6, wscale(dm)), hbqkv = rnd(3 * dm, 7, 0.02f),
                     hwo = rnd((size_t)dm * dm, 8, wscale(dm)), hbo = rnd(dm, 9, 0.02f),
                     hw1 = rnd((size_t)dm * dff, 10, wscale(dm)), hb1_ = rnd(dff, 11, 0.02f),
                     hw2 = rnd((size_t)dff * dm, 12, wscale(dff)), hb2_ = rnd(dm, 13, 0.02f);
  LayerWeights w{upload(hg1), upload(hb1), upload(hg2), upload(hb2),  upload(hwqkv), upload(hbqkv),
                 upload(hwo), upload(hbo), upload(hw1), upload(hb1_), upload(hw2),   upload(hb2_)};
  __half* dx = upload(hx);
  LayerBuffers bf{};
  for (__half** p : {&bf.h, &bf.attn, &bf.x2}) CUDA_CHECK(cudaMalloc(p, (size_t)T * dm * 2));
  CUDA_CHECK(cudaMalloc(&bf.qkv, (size_t)T * 3 * dm * 2));
  CUDA_CHECK(cudaMalloc(&bf.ff, (size_t)T * dff * 2));
  const bool need_ws = impl == "library" || check || cpu_check; // need_ws := the unfused attention will run
  if (need_ws) CUDA_CHECK(cudaMalloc(&bf.attn_ws, attn_unfused_workspace_bytes(d.H, d.S)));
  __half *dy, *dy2; // dy := fused output, dy2 := library output
  CUDA_CHECK(cudaMalloc(&dy, (size_t)T * dm * 2));
  CUDA_CHECK(cudaMalloc(&dy2, (size_t)T * dm * 2));
  cublasHandle_t cb;
  CUBLAS_CHECK(cublasCreate(&cb));
  auto run_fused = [&]() { layer_fused(d, w, bf, dx, dy, variant, 0); };
  auto run_lib = [&]() { layer_library(cb, d, w, bf, dx, dy2, 0); };

  const char* status = "NOCHECK";
  double cpu_err = -1, cross_err = -1; // cpu_err := fused vs FP64 CPU, cross_err := fused vs library
  if (check || cpu_check) {
    run_fused();
    run_lib();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());
    std::vector<__half> gf((size_t)T * dm), gl((size_t)T * dm); // gf / gl := fused / library output on the host
    CUDA_CHECK(cudaMemcpy(gf.data(), dy, gf.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gl.data(), dy2, gl.size() * 2, cudaMemcpyDeviceToHost));
    double e = 0, m = 0;
    for (size_t i = 0; i < gf.size(); ++i) {
      double a = __half2float(gl[i]), g = __half2float(gf[i]);
      track_max(e, std::fabs(a - g));
      m = std::max(m, std::fabs(a));
    }
    cross_err = e / m;
    bool ok = cross_err <= 2e-2;
    if (cpu_check) { // FP64 reference of the whole layer
      Vd x(hx.begin(), hx.end());
      Vd h1 = ln_cpu(x, hg1, hb1, T, dm), qkv = gemm_cpu(h1, hwqkv, hbqkv, T, dm, 3 * dm);
      Vd att((size_t)T * dm); // att := attention output [T, dm]
      for (int b = 0; b < d.B; ++b)
        for (int hh = 0; hh < d.H; ++hh)
          for (int i = 0; i < d.S; ++i) {
            std::vector<double> sc(i + 1); // sc[j] := score of query i vs key j <= i, then softmax weight
            double mx = -1e300;            // mx := max score (stable softmax)
            for (int j = 0; j <= i; ++j) {
              double a = 0;
              for (int c = 0; c < d.D; ++c)
                a += qkv[((size_t)b * d.S + i) * 3 * dm + hh * d.D + c] *
                     qkv[((size_t)b * d.S + j) * 3 * dm + dm + hh * d.D + c];
              sc[j] = a / std::sqrt((double)d.D);
              mx = std::max(mx, sc[j]);
            }
            double sum = 0;
            for (int j = 0; j <= i; ++j) {
              sc[j] = std::exp(sc[j] - mx);
              sum += sc[j];
            }
            for (int c = 0; c < d.D; ++c) {
              double a = 0;
              for (int j = 0; j <= i; ++j) a += sc[j] * qkv[((size_t)b * d.S + j) * 3 * dm + 2 * dm + hh * d.D + c];
              att[((size_t)b * d.S + i) * dm + hh * d.D + c] = a / sum;
            }
          }
      Vd x2 = gemm_cpu(att, hwo, hbo, T, dm, dm);
      for (size_t i = 0; i < x2.size(); ++i) x2[i] += x[i];
      Vd h2 = ln_cpu(x2, hg2, hb2, T, dm), f = gemm_cpu(h2, hw1, hb1_, T, dm, dff);
      for (auto& v : f) v = 0.5 * v * (1 + std::tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)));
      Vd yy = gemm_cpu(f, hw2, hb2_, T, dff, dm);
      for (size_t i = 0; i < yy.size(); ++i) yy[i] += x2[i];
      double e2 = 0, m2 = 0; // e2 := max |err|, m2 := max |ref|
      for (size_t i = 0; i < yy.size(); ++i) {
        track_max(e2, std::fabs(yy[i] - __half2float(gf[i])));
        m2 = std::max(m2, std::fabs(yy[i]));
      }
      cpu_err = e2 / m2;
      ok = ok && cpu_err <= 1.5e-2;
    }
    status = ok ? "PASS" : "FAIL";
  }

  EventTimer timer;
  std::vector<float> ms;
  for (int i = 0; i < warmup + reps; ++i) {
    timer.start();
    if (impl == "fused") run_fused();
    else run_lib();
    float t = timer.stop();
    CUDA_CHECK(cudaGetLastError());
    if (i >= warmup) ms.push_back(t);
  }
  const double flops = 24.0 * T * (double)dm * dm +
                       2.0 * d.B * (double)d.S * d.S * dm; // 4 GEMMs (QKV, out, MLP up, MLP down) + causal attention
  double med = median(ms);                                 // med := median time (ms)
  printf("RESULT impl=%s B=%d S=%d H=%d D=%d dm=%d tokens=%d status=%s cpu_rel_err=%.3e "
         "fused_vs_library_rel_err=%.3e median_ms=%.4f tflops=%.3f tokens_per_s=%.0f\n",
         impl.c_str(), d.B, d.S, d.H, d.D, dm, T, status, cpu_err, cross_err, med, flops / (med * 1e-3) / 1e12,
         T / (med * 1e-3));
  return strcmp(status, "FAIL") ? 0 : 1;
}
