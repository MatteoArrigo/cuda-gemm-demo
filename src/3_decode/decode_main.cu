// decode_main.cu — correctness + benchmark driver for paged-KV decode attention (GQA, flash-decoding).
//   ./decode --impl v1|v2|v3 --b 8 --hq 32 --hkv 8 --d 128 --ctx 4096 [--page 16] [--ragged] [--splits N] [--check]
//            [--reps 20] [--warmup 5] [--no-flush]
// v1 = one CTA per (batch, kv-head); v2 = split over the sequence + log-sum-exp combine (splits from SM count unless --splits);
// v3 = v2 with QK^T and PV on Tensor Cores (mma.m16n8k16, the G heads of a group as the M dimension).
// Prints one "RESULT ..." line. Bandwidth = bytes that must move (K+V of every valid token once, q, o, block table) / time.
// Timing: the L2 is flushed (untimed memset of 4x the L2 size) before every timed launch, so small caches do not
// sit in the 32 MB L2 and every config is measured from DRAM; --no-flush shows the L2-resident number instead.
// --check: independent double-precision CPU reference that reads the KV pages back through the same block table,
// for every query head of up to 4 sampled sequences (always the first and the last).
#include <cstring>
#include <numeric>
#include <random>
#include <string>

#include "common.cuh"
#include "3_decode/paged_decode.cuh"

// Deterministic device-side fill: value = U[-1,1) * scale from a hash of (seed, index). Avoids staging GBs on the host.
__host__ __device__ inline float hash_uniform(uint64_t seed, uint64_t i) {
  uint64_t z = i + 0x9E3779B97F4A7C15ull * (seed + 1); // z := splitmix64 state for element i
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  z ^= z >> 31;
  return (float)(z >> 40) * (2.0f / 16777216.0f) - 1.0f;
}
__global__ void fill_hash_half(__half* p, size_t n, uint64_t seed, float scale) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    p[i] = __float2half(hash_uniform(seed, i) * scale);
}

int main(int argc, char** argv) {
  int B = 8, Hq = 32, Hkv = 8, D = 128, ctx = 4096, page = 16, reps = 20, warmup = 5, splits_req = 0;
  bool check = false, ragged = false, flush = true;
  std::string impl = "v2";
  float qk_scale = 3.f; // |q|,|k| ~ U(-3,3): logit std ~3 -> peaked softmax (as in attn_main)
  for (int i = 1; i < argc; ++i) {
    auto is = [&](const char* s) { return !strcmp(argv[i], s); };
    auto nxt = [&]() {
      if (i + 1 >= argc) {
        fprintf(stderr, "missing value for %s\n", argv[i]);
        exit(2);
      }
      return argv[++i];
    };
    if (is("--b")) B = atoi(nxt());
    else if (is("--hq")) Hq = atoi(nxt());
    else if (is("--hkv")) Hkv = atoi(nxt());
    else if (is("--d")) D = atoi(nxt());
    else if (is("--ctx")) ctx = atoi(nxt());
    else if (is("--page")) page = atoi(nxt());
    else if (is("--reps")) reps = atoi(nxt());
    else if (is("--warmup")) warmup = atoi(nxt());
    else if (is("--splits")) splits_req = atoi(nxt());
    else if (is("--impl")) impl = nxt();
    else if (is("--qk-scale")) qk_scale = (float)atof(nxt());
    else if (is("--ragged")) ragged = true;
    else if (is("--check")) check = true;
    else if (is("--no-flush")) flush = false;
    else {
      fprintf(stderr, "unknown arg %s\n", argv[i]);
      return 2;
    }
  }
  if (impl != "v1" && impl != "v2" && impl != "v3") {
    fprintf(stderr, "--impl must be v1, v2 or v3\n");
    return 2;
  }
  const bool tc = impl == "v3";
  if (Hq % Hkv || (D != 64 && D != 128) || page < 1 || ctx < 1 || B < 1) {
    fprintf(stderr, "bad shape\n");
    return 2;
  }
  const int G = Hq / Hkv; // G := query heads per kv-head

  // ---- sequence lengths and a shuffled page allocation ----
  std::vector<int> lens(B, ctx); // lens[b] := tokens of sequence b
  std::mt19937 rng(4321);
  if (ragged) { // lengths in [ctx/2, ctx], mostly not page multiples; entry 1 is a single token (if B > 2)
    for (int b = 0; b < B; ++b) lens[b] = ctx - (int)(rng() % (unsigned)(ctx / 2 + 1));
    if (B > 2) lens[1] = 1;
  }
  const int max_len = *std::max_element(lens.begin(), lens.end());
  const int max_pages = cdiv(max_len, page); // max_pages := block-table row length
  int num_pages = 0;                         // num_pages := pages actually used by all sequences
  for (int L : lens) num_pages += cdiv(L, page);
  std::vector<int> perm(num_pages); // perm := random page order, so pages of a sequence are scattered
  std::iota(perm.begin(), perm.end(), 0);
  std::shuffle(perm.begin(), perm.end(), rng);
  std::vector<int> table((size_t)B * max_pages, -1); // unused slots = -1: a kernel that reads them would fault
  {
    int k = 0;
    for (int b = 0; b < B; ++b)
      for (int pg = 0; pg < cdiv(lens[b], page); ++pg) table[(size_t)b * max_pages + pg] = perm[k++];
  }

  // pool_elems := halves per K (or V) pool, q_elems := halves of q (and o)
  const size_t pool_elems = (size_t)num_pages * Hkv * page * D, q_elems = (size_t)B * Hq * D;
  size_t free_b, total_b; // free / total device memory
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  const size_t flush_bytes = flush ? std::max<size_t>(4 * (size_t)prop.l2CacheSize, 64u << 20) : 0;
  if (2 * pool_elems * 2 + flush_bytes + (256u << 20) > free_b) {
    printf("RESULT impl=%s B=%d Hq=%d Hkv=%d D=%d ctx=%d page=%d status=SKIP_MEM (needs %.2f GB)\n", impl.c_str(), B,
           Hq, Hkv, D, ctx, page, 4.0 * pool_elems / 1e9);
    return 0;
  }
  __half *dk, *dv, *dq, *dout;
  int *dtable, *dlens;
  CUDA_CHECK(cudaMalloc(&dk, pool_elems * 2));
  CUDA_CHECK(cudaMalloc(&dv, pool_elems * 2));
  CUDA_CHECK(cudaMalloc(&dq, q_elems * 2));
  CUDA_CHECK(cudaMalloc(&dout, q_elems * 2));
  CUDA_CHECK(cudaMalloc(&dtable, table.size() * 4));
  CUDA_CHECK(cudaMalloc(&dlens, B * 4));
  CUDA_CHECK(cudaMemcpy(dtable, table.data(), table.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dlens, lens.data(), B * 4, cudaMemcpyHostToDevice));
  fill_hash_half<<<1024, 256>>>(dk, pool_elems, 21, qk_scale);
  fill_hash_half<<<1024, 256>>>(dv, pool_elems, 22, 1.f);
  fill_hash_half<<<64, 256>>>(dq, q_elems, 23, qk_scale);
  CUDA_CHECK(cudaGetLastError());

  DecodeParams p{};
  p.q = dq;
  p.o = dout;
  p.k_pool = dk;
  p.v_pool = dv;
  p.block_table = dtable;
  p.seq_lens = dlens;
  p.B = B;
  p.Hq = Hq;
  p.Hkv = Hkv;
  p.page_size = page;
  p.max_pages = max_pages;
  p.scale_log2 = 1.4426950408889634f / std::sqrt((float)D);
  const int ctas_per_sm = decode_ctas_per_sm(D, G, tc); // ctas_per_sm := occupancy of the chosen kernel
  const int splits =
      impl == "v1"
          ? 1
          : (splits_req > 0 ? splits_req : decode_auto_splits(B, Hkv, max_len, prop.multiProcessorCount, ctas_per_sm));
  decode_set_splits(p, D, tc, max_len, splits);
  float* ws = nullptr; // ws := split partials (acc, then (m, l)), only if num_splits > 1
  if (p.num_splits > 1) {
    CUDA_CHECK(cudaMalloc(&ws, decode_workspace_floats(B, Hq, p.num_splits, D) * 4));
    p.part_acc = ws;
    p.part_ml = ws + (size_t)B * Hq * p.num_splits * D;
  }
  auto run = [&]() { launch_paged_decode(p, D, tc); };

  // ---- correctness: FP64 CPU reference reading the pages back through the same block table ----
  const char* status = "NOCHECK";
  double cpu_err = -1;      // cpu_err := max-norm error vs the FP64 reference
  const double kTol = 1e-3; // FP16 output rounding = 4.9e-4
  if (check) {
    CUDA_CHECK(cudaMemset(dout, 0xff, q_elems * 2)); // NaN pattern: unwritten outputs fail the check
    run();
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__half> got(q_elems), hq16(q_elems);
    CUDA_CHECK(cudaMemcpy(got.data(), dout, q_elems * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hq16.data(), dq, q_elems * 2, cudaMemcpyDeviceToHost));
    std::vector<int> bs = {0}; // bs := sampled sequences to check
    if (B > 1) bs.push_back(B - 1);
    if (B > 2) bs.push_back(1); // the 1-token sequence when --ragged
    if (B > 3) bs.push_back(2 + (int)(rng() % (unsigned)(B - 3)));
    double e = 0, mx = 0;                             // e := max |err|, mx := max |ref|
    const size_t page_elems = (size_t)Hkv * page * D; // page_elems := halves per page
    for (int b : bs) {
      const int L = lens[b], np = cdiv(L, page);                    // L := tokens, np := pages of sequence b
      std::vector<__half> hk(np * page_elems), hv(np * page_elems); // hk / hv := this sequence's pages, gathered
      for (int pg = 0; pg < np; ++pg) {                             // gather this sequence's pages via the table
        const size_t src = (size_t)table[(size_t)b * max_pages + pg] * page_elems;
        CUDA_CHECK(cudaMemcpy(&hk[pg * page_elems], dk + src, page_elems * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&hv[pg * page_elems], dv + src, page_elems * 2, cudaMemcpyDeviceToHost));
      }
      // at(x, h, t, d) := element d of token t, kv-head h
      auto at = [&](const std::vector<__half>& x, int h, int t, int d) {
        return (double)__half2float(x[(size_t)(t / page) * page_elems + ((size_t)h * page + t % page) * D + d]);
      };
      std::vector<double> sc(L); // sc[t] := score, then unnormalised softmax weight
      for (int hq = 0; hq < Hq; ++hq) {
        const int h = hq / G;                                // h := kv-head serving query head hq
        const __half* qq = &hq16[((size_t)b * Hq + hq) * D]; // qq := q of (b, hq)
        double m = -1e300;
        for (int t = 0; t < L; ++t) {
          double a = 0;
          for (int d = 0; d < D; ++d) a += (double)__half2float(qq[d]) * at(hk, h, t, d);
          sc[t] = a / std::sqrt((double)D);
          m = std::max(m, sc[t]);
        }
        double sum = 0;
        for (int t = 0; t < L; ++t) {
          sc[t] = std::exp(sc[t] - m);
          sum += sc[t];
        }
        for (int d = 0; d < D; ++d) {
          double a = 0;
          for (int t = 0; t < L; ++t) a += sc[t] * at(hv, h, t, d);
          a /= sum;
          track_max(e, std::fabs(a - (double)__half2float(got[((size_t)b * Hq + hq) * D + d])));
          mx = std::max(mx, std::fabs(a));
        }
      }
    }
    cpu_err = e / mx;
    status = cpu_err <= kTol ? "PASS" : "FAIL";
  }

  // ---- timing (L2 flushed before every launch, untimed) ----
  char* dflush = nullptr;
  if (flush) CUDA_CHECK(cudaMalloc(&dflush, flush_bytes));
  EventTimer timer;
  std::vector<float> ms;
  for (int i = 0; i < warmup + reps; ++i) {
    if (flush) CUDA_CHECK(cudaMemsetAsync(dflush, i & 0xff, flush_bytes));
    timer.start();
    run();
    float t = timer.stop();
    CUDA_CHECK(cudaGetLastError());
    if (i >= warmup) ms.push_back(t);
  }
  double med = median(ms), mn = *std::min_element(ms.begin(), ms.end());
  double kv_bytes = 0;                                  // kv_bytes := K + V bytes of all valid tokens
  for (int L : lens) kv_bytes += 2.0 * L * Hkv * D * 2; // K + V, FP16
  const double bytes = kv_bytes + 2.0 * q_elems * 2 + (double)table.size() * 4 + B * 4; // + q, o, block table, lengths
  printf("RESULT impl=%s B=%d Hq=%d Hkv=%d G=%d D=%d ctx=%d max_len=%d page=%d ragged=%d splits=%d ctas=%d "
         "ctas_per_sm=%d "
         "status=%s cpu_rel_err=%.3e tol=%.1e median_ms=%.4f min_ms=%.4f bytes=%.0f gbps=%.1f gbps_best=%.1f reps=%d "
         "flush=%d\n",
         impl.c_str(), B, Hq, Hkv, G, D, ctx, max_len, page, (int)ragged, p.num_splits, Hkv * B * p.num_splits,
         ctas_per_sm, status, cpu_err, kTol, med, mn, bytes, bytes / (med * 1e-3) / 1e9, bytes / (mn * 1e-3) / 1e9,
         reps, (int)flush);
  return strcmp(status, "FAIL") ? 0 : 1;
}
