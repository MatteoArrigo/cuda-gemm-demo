// Prints the device properties that define the roofline of this GPU.
#include <cstdio>
#include <cuda_runtime.h>
int main() {
  int n = 0;
  cudaGetDeviceCount(&n);
  int drv = 0, rt = 0;
  cudaDriverGetVersion(&drv);
  cudaRuntimeGetVersion(&rt);
  printf("devices=%d driver_cuda=%d runtime_cuda=%d\n", n, drv, rt);
  cudaDeviceProp p;
  cudaGetDeviceProperties(&p, 0);
  int clk = 0, mclk = 0, bus = 0; // SM clock (kHz), memory clock (kHz), bus width (bits)
  cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, 0);
  cudaDeviceGetAttribute(&mclk, cudaDevAttrMemoryClockRate, 0);
  cudaDeviceGetAttribute(&bus, cudaDevAttrGlobalMemoryBusWidth, 0);
  printf("name=%s\ncc=%d.%d\nSMs=%d\nsm_clock_MHz=%d\nmem_clock_MHz=%d\nbus_bits=%d\n", p.name, p.major, p.minor,
         p.multiProcessorCount, clk / 1000, mclk / 1000, bus);
  printf("smem_per_SM=%zu\nsmem_per_block=%zu\nsmem_per_block_optin=%zu\nregs_per_SM=%d\n",
         p.sharedMemPerMultiprocessor, p.sharedMemPerBlock, p.sharedMemPerBlockOptin, p.regsPerMultiprocessor);
  printf("L2_bytes=%d\nmax_threads_per_SM=%d\nglobal_mem=%zu\nwarp=%d\n", p.l2CacheSize, p.maxThreadsPerMultiProcessor,
         p.totalGlobalMem, p.warpSize);
}
