// ptx.cuh — thin wrappers over the PTX instructions used by kernels 8-10.
#pragma once
#include <cstdint>

// cp.async (sm_80+): asynchronous global->shared copy that bypasses the register file.
// ".cg" = cache at L2 only (skip L1), legal for 16-byte copies. Completion is tracked per
// thread in "groups": commit closes the current group, wait_group<N> blocks until at most N
// groups are still in flight.
__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src) {
  uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem_src));
}
// Predicated variant: copies 16 bytes if `valid`, otherwise writes 16 zero bytes to shared memory
// (src-size operand = 0 -> the source is not read). Used for the ragged edges of M, N, K.
__device__ __forceinline__ void cp_async16_zfill(void* smem_dst, const void* gmem_src, bool valid) {
  uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  int sz = valid ? 16 : 0; // sz := bytes actually read from global (0 => pure zero-fill)
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem_src), "r"(sz));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// ldmatrix (sm_75+): a warp loads 1/2/4 8x8 b16 matrices from shared memory straight into
// MMA fragment registers. Lane l supplies the 16-byte row address of row (l%8) of matrix (l/8).
__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                            const void* smem_ptr) {
  uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(s));
}
// .trans: each 8x8 matrix is transposed while loading (used for B stored [k][n]).
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                                  const void* smem_ptr) {
  uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(s));
}

// mma.sync m16n8k16, A row-major, B "col" (i.e. k-contiguous per column), FP16 in, FP32 accumulate.
//   d = a*b + c ; a: 4 regs (8 halves), b: 2 regs (4 halves), c/d: 4 floats
__device__ __forceinline__ void mma_m16n8k16_f16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// FP8 (sm_89+ / sm_120): mma.sync m16n8k32, E4M3 inputs, FP32 accumulate. Registers hold 4 packed fp8 each.
// Fragment layout (PTX ISA): a0: row l/4, k 4*(l%4)+[0..3]; a1: row l/4+8; a2: row l/4, k 16+4*(l%4)+[0..3]; a3: row l/4+8.
//   b0: k 4*(l%4)+[0..3], n l/4;  b1: k 16+4*(l%4)+[0..3].  A 16x32-byte tile loaded with ldmatrix.x4 (b16 view) gives
//   exactly a0..a3, and a [n][k] tile with ldmatrix (no .trans) gives b0/b1 -- the same code as the FP16 kernels.
__device__ __forceinline__ void mma_m16n8k32_e4m3(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
