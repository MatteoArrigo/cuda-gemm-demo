// flash_attn.cuh — fused attention forward (FlashAttention-2 style) on Tensor Cores, written from scratch
// with the same toolkit as kernel 10: cp.async + XOR-swizzled shared memory + ldmatrix + mma.sync.m16n8k16.
//
//   O = softmax(Q K^T / sqrt(D) [+ causal mask]) V           FP16 in / FP16 out, FP32 accumulate and statistics
//
// The S x S score matrix is never written to global memory: it lives in registers, one 16 x BN slab per warp.
// This turns attention from "3 kernels, O(S^2) HBM traffic" into one kernel with O(S*D) traffic.
//
// ---- mapping onto Tensor Core fragments ----------------------------------------------------------
// * Block = BM query rows (BM/16 warps, warp w owns rows 16w..16w+15). Loop over KV tiles of BN keys.
// * Q fragments (A operand of m16n8k16, row-major) are loaded once from smem with ldmatrix.x4 and stay in
//   registers for the whole loop: qa[D/16][4].
// * S = Q K^T.  The B operand of mma is "col" = k-contiguous per n. K is stored [key][d] with d contiguous,
//   which already IS that layout, so K is read with a plain (non-transposed) ldmatrix.x4: matrix q of the
//   x4 is (keys 8*(q>>1)..+7, d chunk 2*kk + (q&1)) and delivers b0/b1 of two adjacent n8 tiles.
// * The accumulator layout of m16n8 (c0,c1: row l/4, cols 2*(l%4)+{0,1}; c2,c3: row l/4+8) is, for two
//   adjacent n8 tiles, exactly the A-fragment layout of an m16k16 operand. So P = exp(S - m) is packed to
//   half2 in registers and fed straight into the second mma: P never goes through shared memory.
// * O += P V.  V is [key][d] = [k][n] (n contiguous): same situation as the B matrix of a row-major GEMM,
//   so it uses ldmatrix.x4.trans, identical to kernel 10.
// * Online softmax in the log2 domain: x = s * (log2(e)/sqrt(D)); m = running max; p = 2^(x - m);
//   when m grows, O and l are rescaled by 2^(m_old - m_new). Row max is reduced over the 4 lanes of a quad
//   (shfl_xor 1, 2); the row sum is kept per-thread and reduced once at the very end.
// * Shared memory: K and V tiles double-buffered with cp.async (one __syncthreads per KV tile); the 128-byte
//   rows of 8 x 16 B chunks use the swizzle  phys_chunk = chunk ^ (row & 7)  so ldmatrix is conflict-free.
// * Causal: KV tiles entirely above the diagonal are skipped (about 2x less work) and the block schedule is
//   reversed so the longest-running blocks start first (shorter tail).
// * Ragged S: out-of-range K/V/Q rows are zero-filled by cp.async (src-size 0), out-of-range keys are masked
//   to -inf, out-of-range query rows are not stored.
//
// Layout: Q/K/V/O are addressed as base + b*stride_b + h*stride_h + s*stride_s + d (d contiguous, strides in
// elements). Contiguous [B,H,S,D] and "packed QKV" [B,S,3,H,D] layouts therefore both work without copies.
#pragma once
#include "common.cuh"
#include "ptx.cuh"

struct AttnParams {
  const __half* q; const __half* k; const __half* v; __half* o;
  float* lse;                         // optional [B,H,S] natural-log logsumexp (nullptr = skip)
  int B, H, S;                        // self-attention: Sq == Skv == S
  long long qs_b, qs_h, qs_s;         // element strides of Q, K, V, O
  long long ks_b, ks_h, ks_s;
  long long vs_b, vs_h, vs_s;
  long long os_b, os_h, os_s;
  float scale;                        // 1/sqrt(D) by default
};

// Contiguous [B,H,S,D] layout for all four tensors.
inline AttnParams make_attn_params(const __half* q, const __half* k, const __half* v, __half* o,
                                   int B, int H, int S, int D, float* lse = nullptr) {
  AttnParams p{};
  p.q = q; p.k = k; p.v = v; p.o = o; p.lse = lse; p.B = B; p.H = H; p.S = S;
  const long long sh = (long long)S * D, sb = (long long)H * sh;
  p.qs_b = p.ks_b = p.vs_b = p.os_b = sb;
  p.qs_h = p.ks_h = p.vs_h = p.os_h = sh;
  p.qs_s = p.ks_s = p.vs_s = p.os_s = D;
  p.scale = 1.0f / sqrtf((float)D);
  return p;
}

__device__ __forceinline__ float fast_exp2(float x) {       // ex2.approx: 2^x, 2^-inf = 0
  float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
}
__device__ __forceinline__ uint32_t pack_half2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}

template <int D, int BM, int BN, bool CAUSAL>
__global__ void __launch_bounds__(BM * 2)
flash_attn_fwd(const AttnParams p) {
  static_assert(BM % 16 == 0 && BN % 16 == 0 && (D == 64 || D == 128), "tile shape");
  constexpr int NW = BM / 16, NT = NW * 32;
  constexpr int CD = D / 8;                                    // 16-byte chunks per row
  constexpr int KT = D / 16;                                   // k16 steps over the head dim
  constexpr int NS = BN / 8;                                   // n8 tiles of S per warp
  constexpr int NO = D / 8;                                    // n8 tiles of O per warp
  constexpr int KV_CP = BN * CD / NT, Q_CP = BM * CD / NT;
  static_assert(BN * CD % NT == 0 && BM * CD % NT == 0, "copies must divide evenly");

  extern __shared__ __align__(128) __half smem[];
  __half* Qs = smem;                                           // [BM][D]
  __half* Ks = Qs + BM * D;                                    // [2][BN][D]
  __half* Vs = Ks + 2 * BN * D;                                // [2][BN][D]

  const int tid = threadIdx.x, w = tid / 32, lane = tid % 32, qd = lane >> 3;
  const int qblk = CAUSAL ? (int)(gridDim.x - 1 - blockIdx.x) : (int)blockIdx.x;   // heavy blocks first
  const int h = blockIdx.y, b = blockIdx.z, S = p.S;
  const __half* Q = p.q + b * p.qs_b + h * p.qs_h + (size_t)qblk * BM * p.qs_s;
  const __half* K = p.k + b * p.ks_b + h * p.ks_h;
  const __half* V = p.v + b * p.vs_b + h * p.vs_h;
  const float scale_log2 = p.scale * 1.4426950408889634f;

  auto swz = [](int r, int c) { return (c ^ (r & 7)) * 8; };

  // ---- prologue: Q tile + KV tile 0 ----
#pragma unroll
  for (int i = 0; i < Q_CP; ++i) {
    int idx = tid + i * NT, r = idx / CD, c = idx % CD;
    bool ok = qblk * BM + r < S;
    cp_async16_zfill(&Qs[r * D + swz(r, c)], ok ? Q + (size_t)r * p.qs_s + c * 8 : p.q, ok);
  }
  auto load_kv = [&](int stage, int j) {
#pragma unroll
    for (int i = 0; i < KV_CP; ++i) {
      int idx = tid + i * NT, r = idx / CD, c = idx % CD;
      int key = j * BN + r; bool ok = key < S;
      cp_async16_zfill(&Ks[stage * BN * D + r * D + swz(r, c)], ok ? K + (size_t)key * p.ks_s + c * 8 : p.k, ok);
      cp_async16_zfill(&Vs[stage * BN * D + r * D + swz(r, c)], ok ? V + (size_t)key * p.vs_s + c * 8 : p.v, ok);
    }
  };
  load_kv(0, 0);
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  uint32_t qa[KT][4];                                          // Q stays in registers for the whole loop
#pragma unroll
  for (int kk = 0; kk < KT; ++kk) {
    int r = w * 16 + (lane & 7) + 8 * (qd & 1), c = 2 * kk + (qd >> 1);
    ldmatrix_x4(qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], &Qs[r * D + swz(r, c)]);
  }

  float o[NO][4] = {};
  float mrow[2] = {-INFINITY, -INFINITY}, lrow[2] = {0.f, 0.f};
  const int row0 = qblk * BM + w * 16 + (lane >> 2);           // global query row of c0/c1 (c2/c3: +8)

  int nkv = cdiv(S, BN);
  if (CAUSAL) nkv = min(nkv, cdiv(min((qblk + 1) * BM, S), BN));   // skip tiles fully above the diagonal

  for (int j = 0; j < nkv; ++j) {
    cp_async_wait<0>();                                        // tile j has landed (issued one iteration ago)
    __syncthreads();                                           // ... and everyone finished reading tile j-1
    if (j + 1 < nkv) load_kv((j + 1) & 1, j + 1);              // prefetch next tile; overlaps with the math below
    cp_async_commit();

    const __half* k_s = Ks + (j & 1) * BN * D;
    const __half* v_s = Vs + (j & 1) * BN * D;

    // ---- S = Q K^T (per warp: 16 x BN) ----
    float s[NS][4] = {};
#pragma unroll
    for (int kk = 0; kk < KT; ++kk) {
#pragma unroll
      for (int nj = 0; nj < BN / 16; ++nj) {
        uint32_t b0[2], b1[2];
        int r = nj * 16 + (lane & 7) + 8 * (qd >> 1), c = 2 * kk + (qd & 1);
        ldmatrix_x4(b0[0], b0[1], b1[0], b1[1], &k_s[r * D + swz(r, c)]);
        mma_m16n8k16_f16(s[2 * nj], qa[kk], b0);
        mma_m16n8k16_f16(s[2 * nj + 1], qa[kk], b1);
      }
    }

    // ---- scale to log2 domain, mask ----
    const bool need_mask = ((j + 1) * BN > S) || (CAUSAL && (j * BN + BN - 1 > qblk * BM));
#pragma unroll
    for (int nt = 0; nt < NS; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        float x = s[nt][e] * scale_log2;
        if (need_mask) {
          int col = j * BN + nt * 8 + 2 * (lane & 3) + (e & 1);
          int row = row0 + 8 * (e >> 1);
          if (col >= S || (CAUSAL && col > row)) x = -INFINITY;
        }
        s[nt][e] = x;
      }

    // ---- online softmax ----
    float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int nt = 0; nt < NS; ++nt) {
      mx[0] = fmaxf(mx[0], fmaxf(s[nt][0], s[nt][1]));
      mx[1] = fmaxf(mx[1], fmaxf(s[nt][2], s[nt][3]));
    }
    float msafe[2], alpha[2];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 1));
      mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 2));
      const float mnew = fmaxf(mrow[hh], mx[hh]);
      msafe[hh] = (mnew == -INFINITY) ? 0.f : mnew;            // fully-masked row: avoid (-inf) - (-inf)
      alpha[hh] = fast_exp2(mrow[hh] - msafe[hh]);
      mrow[hh] = mnew;
      lrow[hh] *= alpha[hh];
    }
#pragma unroll
    for (int nt = 0; nt < NS; ++nt) {
      s[nt][0] = fast_exp2(s[nt][0] - msafe[0]); s[nt][1] = fast_exp2(s[nt][1] - msafe[0]);
      s[nt][2] = fast_exp2(s[nt][2] - msafe[1]); s[nt][3] = fast_exp2(s[nt][3] - msafe[1]);
      lrow[0] += s[nt][0] + s[nt][1];
      lrow[1] += s[nt][2] + s[nt][3];
    }
#pragma unroll
    for (int dt = 0; dt < NO; ++dt) {
      o[dt][0] *= alpha[0]; o[dt][1] *= alpha[0];
      o[dt][2] *= alpha[1]; o[dt][3] *= alpha[1];
    }

    // ---- O += P V : P is repacked from S accumulators (no smem round trip) ----
#pragma unroll
    for (int kc = 0; kc < BN / 16; ++kc) {
      uint32_t pa[4] = {pack_half2(s[2 * kc][0], s[2 * kc][1]), pack_half2(s[2 * kc][2], s[2 * kc][3]),
                        pack_half2(s[2 * kc + 1][0], s[2 * kc + 1][1]), pack_half2(s[2 * kc + 1][2], s[2 * kc + 1][3])};
#pragma unroll
      for (int dj = 0; dj < D / 16; ++dj) {
        uint32_t v0[2], v1[2];
        int r = kc * 16 + (lane & 7) + 8 * (qd & 1), c = 2 * dj + (qd >> 1);
        ldmatrix_x4_trans(v0[0], v0[1], v1[0], v1[1], &v_s[r * D + swz(r, c)]);
        mma_m16n8k16_f16(o[2 * dj], pa, v0);
        mma_m16n8k16_f16(o[2 * dj + 1], pa, v1);
      }
    }
  }

  // ---- epilogue: normalise, store FP16 O (and optional logsumexp) ----
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    float l = lrow[hh];
    l += __shfl_xor_sync(0xffffffffu, l, 1);
    l += __shfl_xor_sync(0xffffffffu, l, 2);
    const float inv = l > 0.f ? 1.f / l : 0.f;
    const int row = row0 + 8 * hh;
    if (row < S) {
      __half* orow = p.o + b * p.os_b + h * p.os_h + (size_t)row * p.os_s;
#pragma unroll
      for (int dt = 0; dt < NO; ++dt)
        *reinterpret_cast<uint32_t*>(orow + dt * 8 + 2 * (lane & 3)) =
            pack_half2(o[dt][2 * hh] * inv, o[dt][2 * hh + 1] * inv);
      if (p.lse && (lane & 3) == 0)
        p.lse[((size_t)b * p.H + h) * S + row] = (mrow[hh] + log2f(l)) * 0.6931471805599453f;
    }
  }
}

template <int D, int BM, int BN, bool CAUSAL>
inline void launch_flash_t(const AttnParams& p, cudaStream_t s) {
  constexpr size_t smem = (size_t)(BM * D + 4 * BN * D) * sizeof(__half);
  auto kern = flash_attn_fwd<D, BM, BN, CAUSAL>;
  static const bool smem_ok = opt_in_smem(kern, smem); (void)smem_ok;
  dim3 grid(cdiv(p.S, BM), p.H, p.B);
  kern<<<grid, BM * 2, smem, s>>>(p);
}

// Tile variants (explored in results/attn_tuning.csv): 0 = BM64/BN64, 1 = BM64/BN32, 2 = BM128/BN64, 3 = BM128/BN32.
// kFlashAuto picks the measured winner: BM64/BN32 for causal, BM128/BN64 for full attention (both head dims).
constexpr int kFlashAuto = -1;
inline int flash_auto_variant(bool causal) { return causal ? 1 : 2; }
inline void launch_flash(const AttnParams& p, int D, bool causal, int variant = kFlashAuto, cudaStream_t s = 0) {
  if (variant == kFlashAuto) variant = flash_auto_variant(causal);
#define FA_CASE(DD, BMv, BNv)                                                      \
  (causal ? launch_flash_t<DD, BMv, BNv, true>(p, s) : launch_flash_t<DD, BMv, BNv, false>(p, s))
  if (D == 64) {
    switch (variant) { case 0: FA_CASE(64, 64, 64); break; case 1: FA_CASE(64, 64, 32); break;
                       case 2: FA_CASE(64, 128, 64); break; case 3: FA_CASE(64, 128, 32); break;
                       default: fprintf(stderr, "flash_attn: unknown variant %d\n", variant); exit(2); }
  } else if (D == 128) {
    switch (variant) { case 0: FA_CASE(128, 64, 64); break; case 1: FA_CASE(128, 64, 32); break;
                       case 2: FA_CASE(128, 128, 64); break; case 3: FA_CASE(128, 128, 32); break;
                       default: fprintf(stderr, "flash_attn: unknown variant %d\n", variant); exit(2); }
  } else { fprintf(stderr, "flash_attn: head dim %d unsupported (64 or 128)\n", D); exit(2); }
#undef FA_CASE
  CUDA_CHECK(cudaGetLastError());
}
