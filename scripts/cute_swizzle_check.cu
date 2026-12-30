// cute_swizzle_check.cu — proves that the CuTe shared-memory layouts of kernel 14 place every element at exactly the
// address kernel 10 computes by hand (10_mma_ptx.cuh: swzA / swzB). Host-only, exhaustive over every (row, col, stage)
// of the tile configs used in the repo. Prints one line per layout and exits non-zero on the first mismatch.
#include <cstdio>
#include "1_gemm/kernels/14_cute_mma.cuh"

using namespace cute;

template <int BM, int BN, int BK, int WM, int WN, int S> static bool check() {
  using C = k14::Cfg<BM, BN, BK, WM, WN, S>;
  constexpr int CA = BK / 8, RPL = (8 / CA) > 1 ? (8 / CA) : 1;
  auto sA = typename C::SmemLayoutA{};
  auto sB = typename C::SmemLayoutB{};
  long bad = 0, n = 0; // bad := mismatching A offsets, n := offsets checked
  for (int s = 0; s < S; ++s)
    for (int r = 0; r < BM; ++r)
      for (int k = 0; k < BK; ++k, ++n) { // kernel 10: As[s*BM*BK + r*BK + (c ^ ((r/RPL) % CA))*8 + k%8]
        const int c = k / 8, ref = s * BM * BK + r * BK + ((c ^ ((r / RPL) % CA)) * 8) + k % 8;
        if ((int)sA(r, k, s) != ref) ++bad;
      }
  printf("A %dx%d x%d stages, %-16s: %ld / %ld offsets differ from kernel 10\n", BM, BK, S,
         BK == 32 ? "Swizzle<2,3,3>" : "Swizzle<3,3,3>", bad, n);
  long badB = 0, nB = 0; // badB := mismatching B offsets, nB := offsets checked
  for (int s = 0; s < S; ++s)
    for (int k = 0; k < BK; ++k)
      for (int col = 0; col < BN; ++col, ++nB) { // kernel 10: Bs[s*BK*BN + k*BN + ((col/8) ^ (k & 7))*8 + col%8]
        const int ref = s * BK * BN + k * BN + (((col / 8) ^ (k & 7)) * 8) + col % 8;
        if ((int)sB(col, k, s) != ref) ++badB;
      }
  printf("B %dx%d x%d stages, Swizzle<3,3,%d>  : %ld / %ld offsets differ from kernel 10\n", BK, BN, S,
         k14::ilog2(BN) - 3, badB, nB);
  return bad == 0 && badB == 0;
}

int main() {
  bool ok = check<256, 128, 32, 64, 64, 3>() && check<128, 128, 64, 64, 32, 3>() && check<128, 128, 32, 32, 64, 4>();
  printf(ok ? "OK: CuTe layouts == kernel 10 hand-written swizzle, element for element\n" : "MISMATCH\n");
  return ok ? 0 : 1;
}
