// tma_probe.cu — what Hopper-style asynchronous-copy features does THIS GPU (sm_120) actually execute?
// Each test runs a minimal kernel and checks the data, so "supported" means "ran and produced the right bytes here",
// not "compiles". Results feed docs/hopper_blackwell_port.md and docs/cute_gemm.md.
//   1. mbarrier: init, arrive.expect_tx, try_wait.parity (transaction-count barrier)
//   2. cp.async.bulk (1-D bulk copy global -> shared) completing through mbarrier complete_tx
//   3. cp.async.bulk.tensor.2d (TMA with a CUtensorMap) in SWIZZLE_NONE / 64B / 128B; the observed position of every
//      16-byte chunk is compared with  chunk ^ ((row >> s) & m)  i.e. the hand-written swizzles of kernel 10
//   4. thread-block clusters: max cluster size reported by the driver, and a launch with cluster size 2
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <vector>

#define CK(x)                                                                                                          \
  do {                                                                                                                 \
    cudaError_t e_ = (x);                                                                                              \
    if (e_ != cudaSuccess) {                                                                                           \
      printf("  CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__);                                        \
      return false;                                                                                                    \
    }                                                                                                                  \
  } while (0)

__device__ __forceinline__ uint32_t sa(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(sa(b)), "r"(count));
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); // make the init visible to the async proxy
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(sa(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t phase) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n"
               " mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
               " @!p bra WAIT_%=;\n}\n" ::"r"(sa(b)),
               "r"(phase)
               : "memory");
}

// ---- 1 + 2: bulk 1-D copy completing on an mbarrier ----
__global__ void bulk_probe(const int4* src, int4* dst, int bytes) {
  __shared__ __align__(128) int4 buf[256]; // buf := destination of the bulk copy (4 KB)
  __shared__ __align__(8) uint64_t bar;    // bar := mbarrier completed by the copy's tx bytes
  if (threadIdx.x == 0) {
    mbar_init(&bar, 1);
    mbar_expect_tx(&bar, bytes);
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(sa(buf)),
        "l"(src), "r"(bytes), "r"(sa(&bar))
        : "memory");
  }
  __syncthreads();
  mbar_wait(&bar, 0);
  for (int i = threadIdx.x; i < bytes / 16; i += blockDim.x) dst[i] = buf[i];
}

// ---- 3: TMA 2-D tile load ----
__global__ void tma_probe(const __grid_constant__ CUtensorMap map, uint16_t* dst, int box_elems, int c0, int c1) {
  __shared__ __align__(1024) uint16_t buf[64 * 64]; // buf := TMA box destination (1024-B aligned for swizzle)
  __shared__ __align__(8) uint64_t bar;             // bar := mbarrier completed by the TMA's tx bytes
  if (threadIdx.x == 0) {
    mbar_init(&bar, 1);
    mbar_expect_tx(&bar, box_elems * 2);
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(
            sa(buf)),
        "l"(&map), "r"(c0), "r"(c1), "r"(sa(&bar))
        : "memory");
  }
  __syncthreads();
  mbar_wait(&bar, 0);
  for (int i = threadIdx.x; i < box_elems; i += blockDim.x) dst[i] = buf[i];
}

// ---- 4: cluster launch ----
__global__ void cluster_probe(int* out) {
  unsigned r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  if (threadIdx.x == 0) out[blockIdx.x] = (int)r;
}

static bool test_bulk() {
  const int bytes = 4096;
  std::vector<int4> h(bytes / 16);
  for (int i = 0; i < bytes / 16; ++i) h[i] = make_int4(i, i * 3, -i, 7);
  int4 *s, *d;
  CK(cudaMalloc(&s, bytes));
  CK(cudaMalloc(&d, bytes));
  CK(cudaMemset(d, 0, bytes));
  CK(cudaMemcpy(s, h.data(), bytes, cudaMemcpyHostToDevice));
  bulk_probe<<<1, 128>>>(s, d, bytes);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  std::vector<int4> g(bytes / 16);
  CK(cudaMemcpy(g.data(), d, bytes, cudaMemcpyDeviceToHost));
  for (int i = 0; i < bytes / 16; ++i)
    if (g[i].x != h[i].x || g[i].y != h[i].y || g[i].z != h[i].z) {
      printf("  data mismatch at %d\n", i);
      return false;
    }
  return true;
}

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                              const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                              CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

// Load a (box_rows x box_cols) FP16 box at (row 8, col 0) of a 64 x 64 matrix whose element (r, c) = 64r + c.
// Returns, for every smem chunk slot, which (row, chunk) landed there; checks it against chunk ^ ((row >> sh) & mask).
static bool test_tma(EncodeFn enc, CUtensorMapSwizzle sw, int box_cols, int sh, int mask, const char* label) {
  const int R = 64, Cn = 64, box_rows = 16; // R x Cn := global matrix, box_rows := rows per box
  std::vector<uint16_t> h(R * Cn);
  for (int i = 0; i < R * Cn; ++i) h[i] = (uint16_t)i;
  uint16_t *g, *d;
  CK(cudaMalloc(&g, R * Cn * 2));
  CK(cudaMalloc(&d, box_rows * box_cols * 2));
  CK(cudaMemcpy(g, h.data(), R * Cn * 2, cudaMemcpyHostToDevice));
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)Cn, (cuuint64_t)R}, strides[1] = {(cuuint64_t)Cn * 2};
  cuuint32_t box[2] = {(cuuint32_t)box_cols, (cuuint32_t)box_rows}, estr[2] = {1, 1};
  CUresult cr =
      enc(&map, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, g, dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE, sw,
          CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (cr != CUDA_SUCCESS) {
    printf("  cuTensorMapEncodeTiled failed (%d)\n", (int)cr);
    return false;
  }
  tma_probe<<<1, 128>>>(map, d, box_rows * box_cols, 0, 8);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  std::vector<uint16_t> o(box_rows * box_cols);
  CK(cudaMemcpy(o.data(), d, o.size() * 2, cudaMemcpyDeviceToHost));
  const int cpr = box_cols / 8; // 16-byte chunks per box row
  int bad = 0;
  for (int r = 0; r < box_rows; ++r)
    for (int c = 0; c < cpr; ++c)
      for (int e = 0; e < 8; ++e) {
        const int slot = c ^ ((r >> sh) & mask); // predicted physical chunk of logical chunk c in row r
        const uint16_t want = (uint16_t)((8 + r) * Cn + c * 8 + e), got = o[r * box_cols + slot * 8 + e];
        if (got != want) ++bad;
      }
  printf("  %-34s %s (%d of %d elements off the predicted position)\n", label, bad ? "MISMATCH" : "matches", bad,
         box_rows * box_cols);
  return bad == 0;
}

static bool test_cluster() {
  int maxc = 0; // maxc := largest cluster size the driver allows
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(2);
  cfg.blockDim = dim3(32);
  cudaLaunchAttribute attr;
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = 2;
  attr.val.clusterDim.y = 1;
  attr.val.clusterDim.z = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  CK(cudaOccupancyMaxPotentialClusterSize(&maxc, cluster_probe, &cfg));
  printf("  max potential cluster size (driver)  %d\n", maxc);
  int* d;
  CK(cudaMalloc(&d, 8));
  CK(cudaMemset(d, 0xff, 8));
  CK(cudaLaunchKernelEx(&cfg, cluster_probe, d));
  CK(cudaDeviceSynchronize());
  int h[2];
  CK(cudaMemcpy(h, d, 8, cudaMemcpyDeviceToHost));
  printf("  cluster of 2 launched: cluster_ctarank = {%d, %d}\n", h[0], h[1]);
  return h[0] == 0 && h[1] == 1;
}

int main() {
  cudaDeviceProp p;
  cudaGetDeviceProperties(&p, 0);
  printf("device: %s, cc %d.%d\n", p.name, p.major, p.minor);
  bool ok1 = test_bulk();
  printf("[%s] mbarrier expect_tx + cp.async.bulk (1-D, 4 KB) global->shared\n", ok1 ? "PASS" : "FAIL");
  void* fn = nullptr;
  cudaDriverEntryPointQueryResult q;
  cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q);
  bool ok2 = false;
  if (fn) {
    auto enc = reinterpret_cast<EncodeFn>(fn);
    // 64-byte rows (32 halves, like kernel 10's A tile with BK = 32) and 128-byte rows (64 halves).
    bool a = test_tma(enc, CU_TENSOR_MAP_SWIZZLE_NONE, 32, 0, 0, "SWIZZLE_NONE, 64 B rows");
    bool b = test_tma(enc, CU_TENSOR_MAP_SWIZZLE_64B, 32, 1, 3, "SWIZZLE_64B,  64 B rows: c^((r/2)%4)");
    bool c = test_tma(enc, CU_TENSOR_MAP_SWIZZLE_128B, 64, 0, 7, "SWIZZLE_128B, 128 B rows: c^(r%8)");
    ok2 = a && b && c;
  } else {
    printf("  cuTensorMapEncodeTiled not available from the driver\n");
  }
  printf("[%s] cp.async.bulk.tensor.2d (TMA) + CUtensorMap, swizzle modes as predicted\n", ok2 ? "PASS" : "FAIL");
  bool ok3 = test_cluster();
  printf("[%s] thread-block cluster launch (size 2)\n", ok3 ? "PASS" : "FAIL");
  return (ok1 && ok2 && ok3) ? 0 : 1;
}
