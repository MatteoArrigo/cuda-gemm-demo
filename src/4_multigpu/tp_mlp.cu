// tp_mlp.cu — Megatron-style tensor-parallel MLP  Y = GELU(X W1) W2  over all visible GPUs (single process, NCCL).
//   ./tp_mlp [--ngpus N] [--m 4096] [--h 4096] [--f 16384] [--chunks 1,2,4,8,16] [--iters 10] [--warmup 3]
//            [--no-check] [--timeline file.csv]
// Shapes: X [M][H] (replicated on every rank), W1 [H][F], W2 [F][H], all FP16, FP32 accumulation (cuBLAS GemmEx).
// Tensor parallelism over p ranks:
//   W1 split by COLUMNS: rank r owns W1[:, r F/p : (r+1) F/p]  ->  Z_r = GELU(X W1_r)            [M][F/p], no communication
//   W2 split by ROWS   : rank r owns W2[r F/p : (r+1) F/p, :]  ->  Y_r = Z_r W2_r (partial sum)  [M][H]
//   Y = sum_r Y_r       : one all-reduce of M*H FP16 values (in place)
// GELU is elementwise, so it commutes with the column split: that is why the column-then-row order needs one
// all-reduce per MLP instead of two.
// Modes (each timed with cudaEvents, max over ranks, median of `iters`). The modes are INTERLEAVED: every round runs
// each mode once, in a fixed order (printed as INFO order=...), so a drift in GPU clocks during the run hits every
// mode alike (the first 2x T4 run timed the modes one after another and its totals could not rank them). Each RESULT
// line also carries the median over rounds of same-round ratios: vs_single_paired = single / this, and for chunked
// overlap modes vs_serial_paired = serial_C / this.
//   single   : the whole MLP on GPU 0 (reference + 1-GPU time)
//   tp       : chunks = 1, breakdown  gemm1+gelu | gemm2 | allreduce  on one stream
//   serial_C : the row-parallel GEMM and the all-reduce split into C chunks along M, all on ONE stream (no overlap):
//              isolates the cost of chunking (smaller GEMMs, more all-reduce launches)
//   overlap_C: same C chunks, GEMM chunk on a compute stream, all-reduce chunk on a comm stream, cudaEvent edges:
//              GEMM(i+1) runs while all-reduce(i) is in flight
//   overlap_hp_C: as overlap_C, but the comm stream has the device's highest stream priority. In the first run's nsys
//              trace each chunk's NCCL kernel started only when the NEXT GEMM chunk ended; with a higher-priority
//              stream the block scheduler should prefer the NCCL kernel's CTAs over the queued GEMM's.
// --check: TP result vs the single-GPU result (whole tensor) and vs an FP64 CPU reference on 16 sampled rows
// (Z is rounded to FP16 on the GPU, as in any FP16 inference stack; the tolerance accounts for that).
// --timeline: per-chunk start/end of every GEMM and all-reduce of the best overlap run, per rank and stream, from
// cudaEvent timestamps (works where Nsight Systems is unavailable).
#include <cstring>
#include <sstream>

#include "4_multigpu/mg_common.cuh"

__global__ void gelu_kernel(__half* z, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const float x = __half2float(z[i]);
    z[i] = __float2half(0.5f * x * (1.f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x))));
  }
}
// Row-major C[M][N] = A[M][K] B[K][N] (lda = K, ldb = N, ldc = N) via the column-major C^T = B^T A^T identity.
static void gemm(cublasHandle_t h, cudaStream_t s, const __half* A, const __half* B, __half* C, int M, int N, int K,
                 int ldb) {
  const float one = 1.f, zero = 0.f;
  CUBLAS_CHECK(cublasSetStream(h, s));
  CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, B, CUDA_R_16F, ldb, A, CUDA_R_16F, K, &zero, C,
                            CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}
static double gelu_d(double x) { return 0.5 * x * (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x))); }

struct Rank {
  cudaStream_t cs, ms, hs; // compute stream, comm stream, high-priority comm stream
  cublasHandle_t cb;
  __half *X, *W1, *W2, *Z, *Y; // X [M][H], W1 slice [H][F/p], W2 slice [F/p][H], Z [M][F/p], Y [M][H]
  std::vector<cudaEvent_t> ev; // generic pool
};

int main(int argc, char** argv) {
  int ngpus = 0, M = 4096, H = 4096, F = 16384, iters = 10, warmup = 3;
  bool check = true;
  std::string chunks_s = "1,2,4,8,16", timeline;
  for (int i = 1; i < argc; ++i) {
    auto is = [&](const char* s) { return !strcmp(argv[i], s); };
    auto nxt = [&]() {
      if (i + 1 >= argc) {
        fprintf(stderr, "missing value for %s\n", argv[i]);
        exit(2);
      }
      return argv[++i];
    };
    if (is("--ngpus")) ngpus = atoi(nxt());
    else if (is("--m")) M = atoi(nxt());
    else if (is("--h")) H = atoi(nxt());
    else if (is("--f")) F = atoi(nxt());
    else if (is("--iters")) iters = atoi(nxt());
    else if (is("--warmup")) warmup = atoi(nxt());
    else if (is("--chunks")) chunks_s = nxt();
    else if (is("--timeline")) timeline = nxt();
    else if (is("--no-check")) check = false;
    else {
      fprintf(stderr, "unknown arg %s\n", argv[i]);
      return 2;
    }
  }
  std::vector<int> chunk_list;
  {
    std::stringstream ss(chunks_s);
    std::string t;
    while (std::getline(ss, t, ',')) chunk_list.push_back(atoi(t.c_str()));
  }
  MultiGpu mg(ngpus);
  const int p = mg.n, Fp = F / p; // p := ranks, Fp := hidden columns per rank
  if (F % p || M % 64) {
    fprintf(stderr, "need F %% ngpus == 0 and M %% 64 == 0\n");
    return 2;
  }
  printf("INFO nccl=%s ngpus=%d devices=[%s] p2p=[%s] M=%d H=%d F=%d\n", nccl_version().c_str(), p,
         mg.describe().c_str(), mg.p2p().c_str(), M, H, F);

  // ---- host data: X in [-1,1), W1 ~ U/sqrt(H), W2 ~ U/sqrt(F) (keeps activations O(1)); rounded to FP16 ----
  std::vector<float> hX((size_t)M * H), hW1((size_t)H * F), hW2((size_t)F * H);
  fill_random(hX, 101);
  fill_random(hW1, 102);
  fill_random(hW2, 103);
  for (auto& v : hW1) v /= std::sqrt((float)H);
  for (auto& v : hW2) v /= std::sqrt((float)F);
  auto to16 = [](const std::vector<float>& a) {
    std::vector<__half> b(a.size());
    for (size_t i = 0; i < a.size(); ++i) b[i] = __float2half(a[i]);
    return b;
  };
  std::vector<__half> X16 = to16(hX), W1_16 = to16(hW1), W2_16 = to16(hW2);

  std::vector<Rank> R(p);
  for (int r = 0; r < p; ++r) {
    mg.set(r);
    Rank& k = R[r];
    CUDA_CHECK(cudaStreamCreateWithFlags(&k.cs, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&k.ms, cudaStreamNonBlocking));
    int prio_lo, prio_hi;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi)); // hi = numerically lowest
    CUDA_CHECK(cudaStreamCreateWithPriority(&k.hs, cudaStreamNonBlocking, prio_hi));
    if (r == 0)
      printf("INFO stream priority range: least=%d greatest=%d (overlap_hp uses %d)\n", prio_lo, prio_hi, prio_hi);
    CUBLAS_CHECK(cublasCreate(&k.cb));
    CUDA_CHECK(cudaMalloc(&k.X, (size_t)M * H * 2));
    CUDA_CHECK(cudaMalloc(&k.W1, (size_t)H * Fp * 2));
    CUDA_CHECK(cudaMalloc(&k.W2, (size_t)Fp * H * 2));
    CUDA_CHECK(cudaMalloc(&k.Z, (size_t)M * Fp * 2));
    CUDA_CHECK(cudaMalloc(&k.Y, (size_t)M * H * 2));
    CUDA_CHECK(cudaMemcpy(k.X, X16.data(), (size_t)M * H * 2, cudaMemcpyHostToDevice));
    // column slice of W1: H rows, Fp columns starting at r*Fp (strided copy); row slice of W2: contiguous
    CUDA_CHECK(cudaMemcpy2D(k.W1, (size_t)Fp * 2, W1_16.data() + (size_t)r * Fp, (size_t)F * 2, (size_t)Fp * 2, H,
                            cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(k.W2, W2_16.data() + (size_t)r * Fp * H, (size_t)Fp * H * 2, cudaMemcpyHostToDevice));
    k.ev.resize(4 + 4 * 64);
    for (auto& e : k.ev) CUDA_CHECK(cudaEventCreate(&e));
  }
  auto sync_all = [&] {
    for (int r = 0; r < p; ++r) {
      mg.set(r);
      CUDA_CHECK(cudaDeviceSynchronize());
    }
  };

  // ---- single-GPU reference on GPU 0 (full weights) ----
  mg.set(0);
  __half *sW1, *sW2, *sZ, *sY; // full-size buffers of the single-GPU reference
  CUDA_CHECK(cudaMalloc(&sW1, (size_t)H * F * 2));
  CUDA_CHECK(cudaMalloc(&sW2, (size_t)F * H * 2));
  CUDA_CHECK(cudaMalloc(&sZ, (size_t)M * F * 2));
  CUDA_CHECK(cudaMalloc(&sY, (size_t)M * H * 2));
  CUDA_CHECK(cudaMemcpy(sW1, W1_16.data(), (size_t)H * F * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(sW2, W2_16.data(), (size_t)F * H * 2, cudaMemcpyHostToDevice));
  auto single = [&] {
    mg.set(0);
    Rank& k = R[0];
    gemm(k.cb, k.cs, k.X, sW1, sZ, M, F, H, F);
    gelu_kernel<<<1024, 256, 0, k.cs>>>(sZ, (size_t)M * F);
    gemm(k.cb, k.cs, sZ, sW2, sY, M, H, F, H);
  };

  // ---- the TP step; C chunks along M for the row-parallel GEMM + all-reduce; overlap or not ----
  // events per rank: ev[0] start, ev[1] after gemm1+gelu, ev[2] end; chunk c: ev[4+4c..] = gemm start/end, ar start/end
  auto tp = [&](int C, int ovmode) {  // 0 serial, 1 overlap, 2 overlap_hp
    const bool overlap = ovmode != 0; // overlap := all-reduce on a separate stream
    const int mc = M / C;             // mc := rows per chunk
    for (int r = 0; r < p; ++r) {
      mg.set(r);
      Rank& k = R[r];
      CUDA_CHECK(cudaEventRecord(k.ev[0], k.cs));
      gemm(k.cb, k.cs, k.X, k.W1, k.Z, M, Fp, H, Fp); // column-parallel: no communication
      gelu_kernel<<<1024, 256, 0, k.cs>>>(k.Z, (size_t)M * Fp);
      CUDA_CHECK(cudaEventRecord(k.ev[1], k.cs));
    }
    for (int c = 0; c < C; ++c) {
      for (int r = 0; r < p; ++r) { // row-parallel GEMM, chunk c
        mg.set(r);
        Rank& k = R[r];
        CUDA_CHECK(cudaEventRecord(k.ev[4 + 4 * c], k.cs));
        gemm(k.cb, k.cs, k.Z + (size_t)c * mc * Fp, k.W2, k.Y + (size_t)c * mc * H, mc, H, Fp, H);
        CUDA_CHECK(cudaEventRecord(k.ev[5 + 4 * c], k.cs));
        if (overlap) CUDA_CHECK(cudaStreamWaitEvent(ovmode == 2 ? k.hs : k.ms, k.ev[5 + 4 * c], 0));
      }
      NCCL_CHECK(ncclGroupStart()); // all-reduce chunk c (in place)
      for (int r = 0; r < p; ++r) {
        mg.set(r);
        Rank& k = R[r];
        cudaStream_t s = !overlap ? k.cs : ovmode == 2 ? k.hs : k.ms; // s := stream of the all-reduce
        CUDA_CHECK(cudaEventRecord(k.ev[6 + 4 * c], s));
        NCCL_CHECK(ncclAllReduce(k.Y + (size_t)c * mc * H, k.Y + (size_t)c * mc * H, (size_t)mc * H, ncclHalf, ncclSum,
                                 mg.comm[r], s));
      }
      NCCL_CHECK(ncclGroupEnd());
      for (int r = 0; r < p; ++r) {
        mg.set(r);
        Rank& k = R[r];
        CUDA_CHECK(cudaEventRecord(k.ev[7 + 4 * c], !overlap ? k.cs : ovmode == 2 ? k.hs : k.ms));
      }
    }
    for (int r = 0; r < p; ++r) {
      mg.set(r);
      Rank& k = R[r];
      if (overlap) {
        CUDA_CHECK(cudaEventRecord(k.ev[3], ovmode == 2 ? k.hs : k.ms));
        CUDA_CHECK(cudaStreamWaitEvent(k.cs, k.ev[3], 0));
      }
      CUDA_CHECK(cudaEventRecord(k.ev[2], k.cs));
    }
  };
  auto el = [](cudaEvent_t a, cudaEvent_t b) {
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    return (double)ms;
  };

  // ---- correctness ----
  const char* status = "NOCHECK";
  double err_single = -1, err_cpu = -1; // err_single := TP vs 1 GPU, err_cpu := TP vs FP64 CPU
  if (check) {
    single();
    tp(1, 0);
    sync_all();
    std::vector<__half> ys((size_t)M * H), yt((size_t)M * H); // ys := single-GPU Y, yt := a rank's TP Y
    mg.set(0);
    CUDA_CHECK(cudaMemcpy(ys.data(), sY, ys.size() * 2, cudaMemcpyDeviceToHost));
    double e = 0, m = 0;
    for (int r = 0; r < p; ++r) { // every rank must hold the same full Y
      mg.set(r);
      CUDA_CHECK(cudaMemcpy(yt.data(), R[r].Y, yt.size() * 2, cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < yt.size(); ++i) {
        track_max(e, std::fabs((double)__half2float(yt[i]) - __half2float(ys[i])));
        m = std::max(m, (double)std::fabs(__half2float(ys[i])));
      }
    }
    err_single = e / m;
    mg.set(0);
    CUDA_CHECK(cudaMemcpy(yt.data(), R[0].Y, yt.size() * 2, cudaMemcpyDeviceToHost));
    double e2 = 0, m2 = 0;    // e2 := max |err|, m2 := max |ref|
    std::vector<double> z(F); // z := FP64 GELU(X W1) row i
    for (int t = 0; t < 16; ++t) {
      const int i = (int)((uint64_t)t * 2654435761u % (uint64_t)M); // i := sampled row (Knuth hash)
      for (int f = 0; f < F; ++f) {
        double a = 0;
        for (int h = 0; h < H; ++h)
          a += (double)__half2float(X16[(size_t)i * H + h]) * __half2float(W1_16[(size_t)h * F + f]);
        z[f] = gelu_d(a);
      }
      for (int h = 0; h < H; ++h) {
        double a = 0;
        for (int f = 0; f < F; ++f) a += z[f] * __half2float(W2_16[(size_t)f * H + h]);
        track_max(e2, std::fabs(a - __half2float(yt[(size_t)i * H + h])));
        m2 = std::max(m2, std::fabs(a));
      }
    }
    err_cpu = e2 / m2;
    // FP16 rounding of Z (2^-11) and of each partial Y before the all-reduce (2^-11 each) + FP32 accumulation:
    status = (err_single <= 5e-3 && err_cpu <= 1e-2) ? "PASS" : "FAIL";
  }
  printf("CHECK status=%s rel_err_vs_single_gpu=%.3e rel_err_vs_fp64_cpu=%.3e\n", status, err_single, err_cpu);

  // ---- timing ----
  auto med = [](std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
  };
  const double flops = 4.0 * M * H * F; // two GEMMs, 2*M*H*F each
  // configurations, in the order every round runs them
  struct Cfg {
    int C, ov;
    const char* name;
    std::vector<double> tt, t1, t2, tar, t1n, t2n, tarn; // per-round times: total, gemm1, gemm2, allreduce (max / min)
  };
  std::vector<Cfg> cfgs;
  cfgs.push_back({0, 0, "single"});
  for (int C : chunk_list) {
    if (M % C || (M / C) % 8) continue;
    if (C == 1) {
      cfgs.push_back({1, 0, "tp"});
      continue;
    }
    cfgs.push_back({C, 0, "serial"});
    cfgs.push_back({C, 1, "overlap"});
    cfgs.push_back({C, 2, "overlap_hp"});
  }
  printf("INFO order=");
  for (size_t q = 0; q < cfgs.size(); ++q) printf("%s%s%d", q ? "," : "", cfgs[q].name, cfgs[q].C);
  printf(" rounds=%d warmup_rounds=%d (each round runs every configuration once, in this order)\n", iters, warmup);
  for (int it = 0; it < warmup + iters; ++it) {
    for (Cfg& g : cfgs) {
      if (g.C == 0) {
        mg.set(0);
        CUDA_CHECK(cudaEventRecord(R[0].ev[0], R[0].cs));
        single();
        CUDA_CHECK(cudaEventRecord(R[0].ev[2], R[0].cs));
        sync_all();
        if (it >= warmup) g.tt.push_back(el(R[0].ev[0], R[0].ev[2]));
        continue;
      }
      tp(g.C, g.ov);
      sync_all();
      if (it < warmup) continue;
      double tot = 0, g1 = 0, g2 = 0, ar = 0, g1n = 1e30, g2n = 1e30, arn = 1e30; // maxima / minima over ranks
      for (int r = 0; r < p; ++r) {
        Rank& k = R[r];
        tot = std::max(tot, el(k.ev[0], k.ev[2]));
        g1 = std::max(g1, el(k.ev[0], k.ev[1]));
        double gs = 0, as = 0; // gs / as := sum of this rank's gemm2 / all-reduce chunk spans
        for (int c = 0; c < g.C; ++c) {
          gs += el(k.ev[4 + 4 * c], k.ev[5 + 4 * c]);
          as += el(k.ev[6 + 4 * c], k.ev[7 + 4 * c]);
        }
        g2 = std::max(g2, gs);
        ar = std::max(ar, as);
        g1n = std::min(g1n, el(k.ev[0], k.ev[1]));
        g2n = std::min(g2n, gs);
        arn = std::min(arn, as);
      }
      g.tt.push_back(tot);
      g.t1.push_back(g1);
      g.t2.push_back(g2);
      g.tar.push_back(ar);
      g.t1n.push_back(g1n);
      g.t2n.push_back(g2n);
      g.tarn.push_back(arn);
    }
  }
  // same-round ratio, median over rounds
  auto paired = [&](const std::vector<double>& num, const std::vector<double>& den) {
    std::vector<double> q;
    for (size_t i = 0; i < num.size() && i < den.size(); ++i) q.push_back(num[i] / den[i]);
    return med(q);
  };
  const Cfg& sg = cfgs[0]; // sg := the single-GPU configuration
  printf("RESULT mode=single ngpus=1 M=%d H=%d F=%d chunks=1 total_ms=%.3f tflops=%.2f\n", M, H, F, med(sg.tt),
         flops / (med(sg.tt) * 1e-3) / 1e12);
  double best_ms = 1e30; // best_ms := fastest overlap configuration
  int best_c = 1, best_ov = 1;
  for (const Cfg& g : cfgs) {
    if (g.C == 0) continue;
    const double T = med(g.tt);
    double vs_serial = 0; // vs_serial := paired ratio serial_C / this (overlap modes only)
    if (g.ov)
      for (const Cfg& h : cfgs)
        if (h.C == g.C && h.ov == 0) vs_serial = paired(h.tt, g.tt);
    // Component columns, each the median over rounds of a per-round max (or min) over ranks:
    //   gemm1_gelu_ms / gemm2_ms     : the slower rank;  *_min_ms: the faster rank (shows GPU-speed asymmetry)
    //   allreduce_ms                 : sum of per-chunk all-reduce spans, max over ranks. A span starts when that rank
    //                                  reaches the collective, so the rank that arrives first also counts the time it
    //                                  waits for the other one: this is NOT the transfer time, and the columns do not
    //                                  add up to total_ms (first Kaggle 2x T4 run, docs/multi_gpu.md).
    //   allreduce_min_ms             : the same, min over ranks: the last rank to arrive waits least, so this is the
    //                                  closer measure of the communication itself (in overlap mode it still includes
    //                                  slowdown from sharing the SMs with the GEMM).
    printf("RESULT mode=%s ngpus=%d M=%d H=%d F=%d chunks=%d total_ms=%.3f gemm1_gelu_ms=%.3f gemm2_ms=%.3f "
           "allreduce_ms=%.3f "
           "gemm1_gelu_min_ms=%.3f gemm2_min_ms=%.3f allreduce_min_ms=%.3f allreduce_bytes=%zu tflops=%.2f "
           "vs_single_paired=%.4f vs_serial_paired=%.4f\n",
           g.name, p, M, H, F, g.C, T, med(g.t1), med(g.t2), med(g.tar), med(g.t1n), med(g.t2n), med(g.tarn),
           (size_t)M * H * 2, flops / (T * 1e-3) / 1e12, paired(sg.tt, g.tt), vs_serial);
    fflush(stdout);
    if (g.ov && T < best_ms) {
      best_ms = T;
      best_c = g.C;
      best_ov = g.ov;
    }
  }
  if (!timeline.empty() && best_ms < 1e30) { // timeline of the best overlap configuration
    tp(best_c, best_ov);
    sync_all();
    FILE* f = fopen(timeline.c_str(), "w");
    fprintf(f, "rank,stream,op,chunk,start_ms,end_ms\n");
    for (int r = 0; r < p; ++r) {
      Rank& k = R[r];
      fprintf(f, "%d,compute,gemm1_gelu,-1,0,%.4f\n", r, el(k.ev[0], k.ev[1]));
      for (int c = 0; c < best_c; ++c) {
        fprintf(f, "%d,compute,gemm2,%d,%.4f,%.4f\n", r, c, el(k.ev[0], k.ev[4 + 4 * c]), el(k.ev[0], k.ev[5 + 4 * c]));
        fprintf(f, "%d,comm,allreduce,%d,%.4f,%.4f\n", r, c, el(k.ev[0], k.ev[6 + 4 * c]),
                el(k.ev[0], k.ev[7 + 4 * c]));
      }
    }
    fclose(f);
    printf("INFO timeline (chunks=%d mode=%s) -> %s\n", best_c, best_ov == 2 ? "overlap_hp" : "overlap",
           timeline.c_str());
  }
  return strcmp(status, "FAIL") ? 0 : 1;
}
