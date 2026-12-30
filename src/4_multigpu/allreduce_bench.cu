// allreduce_bench.cu — NCCL all-reduce bandwidth, one process driving every visible GPU (ncclCommInitAll).
//   ./nccl_allreduce [--ngpus N] [--dtype half|float|both] [--min-bytes 4096] [--max-bytes 536870912] [--iters 20]
//                    [--warmup 5] [--no-check]
// For each message size (powers of two) prints one RESULT line:
//   time_us : per all-reduce, the max over GPUs of (event-timed loop of `iters` back-to-back all-reduces) / iters
//   algbw   = bytes / time                       ("algorithm bandwidth": how fast the user's buffer was reduced)
//   busbw   = algbw * 2 (n - 1) / n               (nccl-tests' "bus bandwidth" for all-reduce)
// Why 2(n-1)/n: a ring all-reduce is a reduce-scatter (n-1 steps) followed by an all-gather (n-1 steps), each step
// moving bytes/n per rank, so every rank sends (and receives) 2 (n-1)/n * bytes. busbw normalises that away and is
// directly comparable with the link bandwidth, whatever the number of GPUs. With n = 1 the factor is 0: there is no
// communication (NCCL performs a local copy), so busbw is reported as 0 and only algbw is meaningful.
// Check (default on): every element of every rank is compared with the exact expected sum (small integers, exact in
// FP16 and FP32), on the device, once per size before timing.
#include <cstring>

#include "4_multigpu/mg_common.cuh"

template <typename T> __global__ void fill_kernel(T* p, size_t n, int rank) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    p[i] = (T)(float)((i % 7) + rank);
}
template <typename T> __global__ void verify_kernel(const T* p, size_t n, int nranks, unsigned long long* bad) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    // want := sum over ranks of (i % 7) + rank
    const float want = (float)(nranks * (i % 7) + nranks * (nranks - 1) / 2);
    if ((float)p[i] != want) atomicAdd(bad, 1ull);
  }
}

template <typename T>
static void run(MultiGpu& mg, ncclDataType_t dt, const char* dname, size_t min_b, size_t max_b, int iters, int warmup,
                bool check) {
  const int n = mg.n;
  std::vector<T*> sbuf(n), rbuf(n);        // sbuf[r] / rbuf[r] := send / receive buffer of rank r
  std::vector<cudaStream_t> st(n);         // st[r] := stream of rank r
  std::vector<unsigned long long*> bad(n); // bad[r] := device counter of wrong elements
  std::vector<cudaEvent_t> e0(n), e1(n);   // e0 / e1 := start / end of the timed loop, per rank
  for (int r = 0; r < n; ++r) {
    mg.set(r);
    CUDA_CHECK(cudaMalloc(&sbuf[r], max_b));
    CUDA_CHECK(cudaMalloc(&rbuf[r], max_b));
    CUDA_CHECK(cudaMalloc(&bad[r], 8));
    CUDA_CHECK(cudaStreamCreateWithFlags(&st[r], cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreate(&e0[r]));
    CUDA_CHECK(cudaEventCreate(&e1[r]));
    fill_kernel<T><<<1024, 256, 0, st[r]>>>(sbuf[r], max_b / sizeof(T), r);
  }
  auto allreduce = [&](size_t count) {
    NCCL_CHECK(ncclGroupStart());
    for (int r = 0; r < n; ++r) NCCL_CHECK(ncclAllReduce(sbuf[r], rbuf[r], count, dt, ncclSum, mg.comm[r], st[r]));
    NCCL_CHECK(ncclGroupEnd());
  };
  auto sync = [&] {
    for (int r = 0; r < n; ++r) {
      mg.set(r);
      CUDA_CHECK(cudaStreamSynchronize(st[r]));
    }
  };
  sync();
  for (size_t bytes = min_b; bytes <= max_b; bytes *= 2) {
    const size_t count = bytes / sizeof(T); // count := elements per all-reduce
    unsigned long long errors = 0;          // errors := wrong elements over all ranks
    if (check) {
      for (int r = 0; r < n; ++r) {
        mg.set(r);
        CUDA_CHECK(cudaMemsetAsync(rbuf[r], 0, bytes, st[r]));
        CUDA_CHECK(cudaMemsetAsync(bad[r], 0, 8, st[r]));
      }
      allreduce(count);
      for (int r = 0; r < n; ++r) {
        mg.set(r);
        verify_kernel<T><<<256, 256, 0, st[r]>>>(rbuf[r], count, n, bad[r]);
      }
      sync();
      for (int r = 0; r < n; ++r) {
        unsigned long long b;
        mg.set(r);
        CUDA_CHECK(cudaMemcpy(&b, bad[r], 8, cudaMemcpyDeviceToHost));
        errors += b;
      }
    }
    for (int i = 0; i < warmup; ++i) allreduce(count);
    for (int r = 0; r < n; ++r) {
      mg.set(r);
      CUDA_CHECK(cudaEventRecord(e0[r], st[r]));
    }
    for (int i = 0; i < iters; ++i) allreduce(count);
    for (int r = 0; r < n; ++r) {
      mg.set(r);
      CUDA_CHECK(cudaEventRecord(e1[r], st[r]));
    }
    sync();
    float worst = 0; // worst := slowest rank's loop time (ms)
    for (int r = 0; r < n; ++r) {
      float ms;
      CUDA_CHECK(cudaEventElapsedTime(&ms, e0[r], e1[r]));
      worst = std::max(worst, ms);
    }
    const double us = 1e3 * worst / iters, algbw = bytes / (us * 1e-6) / 1e9, busbw = algbw * 2.0 * (n - 1) / n;
    printf("RESULT op=allreduce dtype=%s ngpus=%d bytes=%zu count=%zu time_us=%.2f algbw_GBps=%.3f busbw_GBps=%.3f "
           "errors=%llu "
           "status=%s iters=%d\n",
           dname, n, bytes, count, us, algbw, busbw, errors,
           !check   ? "NOCHECK"
           : errors ? "FAIL"
                    : "PASS",
           iters);
    fflush(stdout);
  }
  for (int r = 0; r < n; ++r) {
    mg.set(r);
    cudaFree(sbuf[r]);
    cudaFree(rbuf[r]);
    cudaFree(bad[r]);
    cudaStreamDestroy(st[r]);
  }
}

int main(int argc, char** argv) {
  int ngpus = 0, iters = 20, warmup = 5;
  size_t min_b = 4096, max_b = 512ull << 20;
  bool check = true;
  std::string dtype = "both";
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
    else if (is("--iters")) iters = atoi(nxt());
    else if (is("--warmup")) warmup = atoi(nxt());
    else if (is("--min-bytes")) min_b = strtoull(nxt(), nullptr, 10);
    else if (is("--max-bytes")) max_b = strtoull(nxt(), nullptr, 10);
    else if (is("--dtype")) dtype = nxt();
    else if (is("--no-check")) check = false;
    else {
      fprintf(stderr, "unknown arg %s\n", argv[i]);
      return 2;
    }
  }
  MultiGpu mg(ngpus);
  printf("INFO nccl=%s ngpus=%d devices=[%s] p2p=[%s]\n", nccl_version().c_str(), mg.n, mg.describe().c_str(),
         mg.p2p().c_str());
  if (dtype == "half" || dtype == "both") run<__half>(mg, ncclHalf, "half", min_b, max_b, iters, warmup, check);
  if (dtype == "float" || dtype == "both") run<float>(mg, ncclFloat, "float", min_b, max_b, iters, warmup, check);
  return 0;
}
