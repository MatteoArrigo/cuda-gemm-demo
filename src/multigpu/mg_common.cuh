// mg_common.cuh — helpers shared by the multi-GPU programs (NCCL, single process driving every GPU).
#pragma once
#include <nccl.h>

#include <string>
#include <vector>

#include "common.cuh"

#define NCCL_CHECK(call)                                                                                               \
  do {                                                                                                                 \
    ncclResult_t r_ = (call);                                                                                          \
    if (r_ != ncclSuccess) {                                                                                           \
      fprintf(stderr, "NCCL error %s:%d: %s (%s)\n", __FILE__, __LINE__, ncclGetErrorString(r_), #call);               \
      exit(1);                                                                                                         \
    }                                                                                                                  \
  } while (0)

// One communicator per visible GPU, created by a single process (ncclCommInitAll). Every collective is then issued for
// all ranks by the same host thread inside ncclGroupStart/End, which NCCL requires so that the per-GPU calls do not
// block each other.
struct MultiGpu {
  int n = 0;                    // n := number of GPUs (= ranks)
  std::vector<int> dev;         // dev[r] := CUDA device of rank r
  std::vector<ncclComm_t> comm; // comm[r] := NCCL communicator of rank r
  explicit MultiGpu(int want) {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    n = want > 0 ? std::min(want, count) : count;
    dev.resize(n);
    comm.resize(n);
    for (int i = 0; i < n; ++i) dev[i] = i;
    NCCL_CHECK(ncclCommInitAll(comm.data(), n, dev.data()));
  }
  ~MultiGpu() {
    for (auto c : comm) ncclCommDestroy(c);
  }
  void set(int r) const { CUDA_CHECK(cudaSetDevice(dev[r])); }
  std::string describe() const {
    std::string s;
    for (int i = 0; i < n; ++i) {
      cudaDeviceProp p;
      cudaGetDeviceProperties(&p, dev[i]);
      s += (i ? "; " : "") + std::to_string(i) + ":" + p.name + " sm_" + std::to_string(p.major) +
           std::to_string(p.minor);
    }
    return s;
  }
  // Peer access matrix (can GPU i read GPU j's memory directly? false on PCIe systems without P2P).
  std::string p2p() const {
    std::string s;
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j)
        if (i != j) {
          int ok = 0;
          cudaDeviceCanAccessPeer(&ok, dev[i], dev[j]);
          s += std::to_string(i) + "->" + std::to_string(j) + "=" + std::to_string(ok) + " ";
        }
    return s.empty() ? "n/a(1 GPU)" : s;
  }
};

inline std::string nccl_version() {
  int v = 0;
  ncclGetVersion(&v);
  return std::to_string(v / 10000) + "." + std::to_string(v / 100 % 100) + "." + std::to_string(v % 100);
}
