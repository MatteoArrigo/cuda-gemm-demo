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
  const __half* q;
  const __half* k;
  const __half* v;
  __half* o;
  float* lse;                 // optional [B,H,S] natural-log logsumexp (nullptr = skip)
  int B, H, S;                // self-attention: Sq == Skv == S
  long long qs_b, qs_h, qs_s; // element strides of Q, K, V, O
  long long ks_b, ks_h, ks_s;
  long long vs_b, vs_h, vs_s;
  long long os_b, os_h, os_s;
  float scale; // 1/sqrt(D) by default
};

// Contiguous [B,H,S,D] layout for all four tensors.
inline AttnParams make_attn_params(const __half* q, const __half* k, const __half* v, __half* o, int B, int H, int S,
                                   int D, float* lse = nullptr) {
  AttnParams p{};
  p.q = q;
  p.k = k;
  p.v = v;
  p.o = o;
  p.lse = lse;
  p.B = B;
  p.H = H;
  p.S = S;
  const long long sh = (long long)S * D, sb = (long long)H * sh; // sh := head stride, sb := batch stride (elements)
  p.qs_b = p.ks_b = p.vs_b = p.os_b = sb;
  p.qs_h = p.ks_h = p.vs_h = p.os_h = sh;
  p.qs_s = p.ks_s = p.vs_s = p.os_s = D;
  p.scale = 1.0f / sqrtf((float)D);
  return p;
}

constexpr float kLog2e = 1.4426950408889634f; // log2(e): exp(x) = 2^(x * kLog2e)
constexpr float kLn2 = 0.6931471805599453f;   // ln(2):   ln(y) = log2(y) * kLn2

__device__ __forceinline__ float fast_exp2(float x) { // ex2.approx: 2^x, 2^-inf = 0
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint32_t pack_half2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}

// Dynamic shared memory of one block: Qs [BM][D] + Ks [2][BN][D] + Vs [2][BN][D] halves (shared by kernel and launcher).
template <int D, int BM, int BN> constexpr size_t flash_smem_bytes() {
  return (size_t)(BM * D + 4 * BN * D) * sizeof(__half);
}

// Recurring literals (kept inline):
//   16 = rows per warp = M of mma.m16n8k16 (BM/16 warps, warp w owns query rows 16w..16w+15); also its K (k16 steps)
//    8 = halves per 16-byte chunk (one cp.async, one ldmatrix row) = N of mma.m16n8k16 (n8 tiles)
// Naming of the MMA counts: <output>_KT = k16 steps to produce that output, <output>_NT = its n8 tiles per warp.
template <int D, int BM, int BN, bool CAUSAL>
__global__ void __launch_bounds__(BM * 2) // BM * 2 = NTH threads per block (BM/16 warps x 32)
    flash_attn_fwd(const AttnParams p) {
  static_assert(BM % 16 == 0 && BN % 16 == 0 && (D == 64 || D == 128), "tile shape");
  constexpr int NW = BM / 16, NTH = NW * 32; // warps, threads per block
  constexpr int CD = D / 8;                  // 16-byte chunks per D-long row (in Q, K, V)
  constexpr int S_KT = D / 16;               // k16 steps of GEMM 1, S = Q K^T (reduction over D)
  constexpr int S_NT = BN / 8;               // n8 tiles of S per warp (S slab = 16 x BN)
  constexpr int O_KT = BN / 16;              // k16 steps of GEMM 2, O += P V (reduction over the BN keys)
  constexpr int O_NT = D / 8;                // n8 tiles of O per warp (O tile = 16 x D)
  constexpr int KV_CP = BN * CD / NTH,
                Q_CP = BM * CD / NTH; // 16-byte cp.async per thread for one K (and V) tile / Q tile
  constexpr int KV_TILE = BN * D;     // halves in one K or V tile (one smem stage)
  static_assert(BN * CD % NTH == 0 && BM * CD % NTH == 0, "copies must divide evenly");
  static_assert(O_KT * 2 == S_NT, "P trick: each k16 step of GEMM 2 consumes two n8 tiles of S");

  extern __shared__ __align__(128) __half smem[];
  __half* Qs = smem;             // [BM][D]
  __half* Ks = Qs + BM * D;      // [2][BN][D]
  __half* Vs = Ks + 2 * KV_TILE; // [2][BN][D]

  // qd := which ldmatrix matrix this lane addresses
  const int tid = threadIdx.x, w = tid / 32, lane = tid % 32, qd = lane >> 3;
  const int g = lane >> 2; // accumulator fragment row: c0,c1 -> row g, c2,c3 -> row g+8
  // t = lane & 3 (column pair 2t, 2t+1 of the fragment) is declared locally where it is used: hoisting it here is
  // equivalent but changes nvcc's instruction schedule (measured: -4% on D=64 full), so the SASS is kept identical.
  const int qblk = CAUSAL ? (int)(gridDim.x - 1 - blockIdx.x) : (int)blockIdx.x; // heavy blocks first
  const int h = blockIdx.y, b = blockIdx.z, S = p.S;                             // (b, h) := batch / head of this block
  const __half* Q = p.q + b * p.qs_b + h * p.qs_h + (size_t)qblk * BM * p.qs_s;  // Q := first query row of this block
  const __half* K = p.k + b * p.ks_b + h * p.ks_h;                               // K := key 0 of head (b, h)
  const __half* V = p.v + b * p.vs_b + h * p.vs_h;                               // V := value 0 of head (b, h)
  const float scale_log2 = p.scale * kLog2e; // scale_log2 := softmax scale folded into the log2 domain

  auto swz = [](int r, int c) { return (c ^ (r & 7)) * 8; };

  // ---- prologue: Q tile + KV tile 0 ----
  #pragma unroll
  for (int i = 0; i < Q_CP; ++i) {
    int idx = tid + i * NTH, r = idx / CD, c = idx % CD;
    bool ok = qblk * BM + r < S; // ok := query row exists (else zero-fill)
    cp_async16_zfill(&Qs[r * D + swz(r, c)], ok ? Q + (size_t)r * p.qs_s + c * 8 : p.q, ok);
  }
  cp_async_commit();

  auto load_kv = [&](int stage, int j) {
    #pragma unroll
    for (int i = 0; i < KV_CP; ++i) {
      int idx = tid + i * NTH, r = idx / CD, c = idx % CD;
      int key = j * BN + r; // key := global key index of tile row r
      bool ok = key < S;    // ok := key exists (else zero-fill, masked later)
      cp_async16_zfill(&Ks[stage * KV_TILE + r * D + swz(r, c)], ok ? K + (size_t)key * p.ks_s + c * 8 : p.k, ok);
      cp_async16_zfill(&Vs[stage * KV_TILE + r * D + swz(r, c)], ok ? V + (size_t)key * p.vs_s + c * 8 : p.v, ok);
    }
  };
  load_kv(0, 0);
  cp_async_commit();
  cp_async_wait<1>();
  __syncthreads();

  uint32_t qa[S_KT][4]; // Q stays in registers for the whole loop
  #pragma unroll
  for (int kk = 0; kk < S_KT; ++kk) {
    // r := Q tile row this lane addresses, c := its d chunk
    int r = w * 16 + (lane & 7) + 8 * (qd & 1), c = 2 * kk + (qd >> 1);
    ldmatrix_x4(qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], &Qs[r * D + swz(r, c)]);
  }

  float o[O_NT][4] = {}; // o[dt][0..3] := unnormalised O for n8 tile dt of d (rows g, g+8)
  // mrow/lrow[hh] := running max / partial sum of row g+8*hh
  float mrow[2] = {-INFINITY, -INFINITY}, lrow[2] = {0.f, 0.f};
  const int row0 = qblk * BM + w * 16 + g; // global query row of c0/c1 (c2/c3: +8)

  int nkv = cdiv(S, BN);                                         // nkv := KV tiles this block visits
  if (CAUSAL) nkv = min(nkv, cdiv(min((qblk + 1) * BM, S), BN)); // skip tiles fully above the diagonal

  for (int j = 0; j < nkv; ++j) {
    cp_async_wait<0>();                           // tile j has landed (issued one iteration ago)
    __syncthreads();                              // ... and everyone finished reading tile j-1
    if (j + 1 < nkv) load_kv((j + 1) & 1, j + 1); // prefetch next tile; overlaps with the math below
    cp_async_commit();

    const __half* k_s = Ks + (j & 1) * KV_TILE; // j & 1 = smem stage holding tile j
    const __half* v_s = Vs + (j & 1) * KV_TILE;

    // ---- S = Q K^T (per warp: 16 x BN) ----
    float s[S_NT][4] = {}; // s[nt][0..3] := scores of n8 key tile nt (rows g, g+8; cols 2t, 2t+1)
    #pragma unroll
    for (int kk = 0; kk < S_KT; ++kk) {
      #pragma unroll
      for (int nj = 0; nj < S_NT / 2; ++nj) { // pairs of n8 tiles: one ldmatrix.x4 of K feeds two mma
        uint32_t b0[2], b1[2];                // b0 / b1 := K fragments of n8 tiles 2nj / 2nj+1
        int r = nj * 16 + (lane & 7) + 8 * (qd >> 1), c = 2 * kk + (qd & 1); // r := K tile row (key), c := d chunk
        ldmatrix_x4(b0[0], b0[1], b1[0], b1[1], &k_s[r * D + swz(r, c)]);
        mma_m16n8k16_f16(s[2 * nj], qa[kk], b0);
        mma_m16n8k16_f16(s[2 * nj + 1], qa[kk], b1);
      }
    }

    // ---- scale to log2 domain, mask ----
    // need_mask := tile crosses the end of S or the causal diagonal (otherwise no masking work)
    const bool need_mask = ((j + 1) * BN > S) || (CAUSAL && (j * BN + BN - 1 > qblk * BM));
    #pragma unroll
    for (int nt = 0; nt < S_NT; ++nt)
      #pragma unroll
      for (int e = 0; e < 4; ++e) {
        float x = s[nt][e] * scale_log2;
        if (need_mask) {
          const int t = lane & 3;                      // accumulator column pair: cols 2t, 2t+1
          int col = j * BN + nt * 8 + 2 * t + (e & 1); // e & 1: column 2t or 2t+1
          int row = row0 + 8 * (e >> 1);               // e >> 1: row g or g+8
          if (col >= S || (CAUSAL && col > row)) x = -INFINITY;
        }
        s[nt][e] = x;
      }

    // ---- online softmax ----
    float mx[2] = {-INFINITY, -INFINITY}; // mx[hh] := max of row g+8*hh in this tile
    #pragma unroll
    for (int nt = 0; nt < S_NT; ++nt) {
      mx[0] = fmaxf(mx[0], fmaxf(s[nt][0], s[nt][1]));
      mx[1] = fmaxf(mx[1], fmaxf(s[nt][2], s[nt][3]));
    }
    float msafe[2], alpha[2]; // msafe := max used in exp2 (0 if row fully masked), alpha := rescale factor of old O, l
    #pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      // 0xffffffffu: all 32 lanes take part; xor 1, 2 stays inside the quad of 4 lanes sharing rows g, g+8
      mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 1));
      mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 2));
      const float mnew = fmaxf(mrow[hh], mx[hh]);   // mnew := running max after this tile
      msafe[hh] = (mnew == -INFINITY) ? 0.f : mnew; // fully-masked row: avoid (-inf) - (-inf)
      alpha[hh] = fast_exp2(mrow[hh] - msafe[hh]);
      mrow[hh] = mnew;
      lrow[hh] *= alpha[hh];
    }
    #pragma unroll
    for (int nt = 0; nt < S_NT; ++nt) {
      s[nt][0] = fast_exp2(s[nt][0] - msafe[0]);
      s[nt][1] = fast_exp2(s[nt][1] - msafe[0]);
      s[nt][2] = fast_exp2(s[nt][2] - msafe[1]);
      s[nt][3] = fast_exp2(s[nt][3] - msafe[1]);
      lrow[0] += s[nt][0] + s[nt][1];
      lrow[1] += s[nt][2] + s[nt][3];
    }
    #pragma unroll
    for (int dt = 0; dt < O_NT; ++dt) {
      o[dt][0] *= alpha[0];
      o[dt][1] *= alpha[0];
      o[dt][2] *= alpha[1];
      o[dt][3] *= alpha[1];
    }

    // ---- O += P V : P is repacked from S accumulators (no smem round trip) ----
    #pragma unroll
    for (int kc = 0; kc < O_KT; ++kc) {
      // pa := P as the A operand of k16 step kc (two adjacent n8 tiles of S)
      uint32_t pa[4] = {pack_half2(s[2 * kc][0], s[2 * kc][1]), pack_half2(s[2 * kc][2], s[2 * kc][3]),
                        pack_half2(s[2 * kc + 1][0], s[2 * kc + 1][1]), pack_half2(s[2 * kc + 1][2], s[2 * kc + 1][3])};
      #pragma unroll
      for (int dj = 0; dj < O_NT / 2; ++dj) { // pairs of n8 tiles: one ldmatrix.x4.trans of V feeds two mma
        uint32_t v0[2], v1[2];                // v0 / v1 := V fragments of d tiles 2dj / 2dj+1
        int r = kc * 16 + (lane & 7) + 8 * (qd & 1), c = 2 * dj + (qd >> 1); // r := V tile row (key), c := d chunk
        ldmatrix_x4_trans(v0[0], v0[1], v1[0], v1[1], &v_s[r * D + swz(r, c)]);
        mma_m16n8k16_f16(o[2 * dj], pa, v0);
        mma_m16n8k16_f16(o[2 * dj + 1], pa, v1);
      }
    }
  }

  // ---- epilogue: normalise, store FP16 O (and optional logsumexp) ----
  #pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    float l = lrow[hh];                      // l := this lane's partial row sum, reduced over the quad below
    l += __shfl_xor_sync(0xffffffffu, l, 1); // all lanes; quad reduction of the row sum
    l += __shfl_xor_sync(0xffffffffu, l, 2);
    const float inv = l > 0.f ? 1.f / l : 0.f; // inv := 1 / softmax denominator (0 for empty rows)
    const int row = row0 + 8 * hh;             // row := global query row
    if (row < S) {
      const int t = lane & 3;                                              // accumulator column pair: cols 2t, 2t+1
      __half* orow = p.o + b * p.os_b + h * p.os_h + (size_t)row * p.os_s; // orow := output row in global memory
      #pragma unroll
      for (int dt = 0; dt < O_NT; ++dt)
        *reinterpret_cast<uint32_t*>(orow + dt * 8 + 2 * t) = pack_half2(o[dt][2 * hh] * inv, o[dt][2 * hh + 1] * inv);
      if (p.lse && t == 0) p.lse[((size_t)b * p.H + h) * S + row] = (mrow[hh] + log2f(l)) * kLn2;
    }
  }
}

template <int D, int BM, int BN, bool CAUSAL> inline void launch_flash_t(const AttnParams& p, cudaStream_t s) {
  constexpr size_t smem = flash_smem_bytes<D, BM, BN>();
  auto kern = flash_attn_fwd<D, BM, BN, CAUSAL>;
  static const bool smem_ok = opt_in_smem(kern, smem);
  (void)smem_ok;
  dim3 grid(cdiv(p.S, BM), p.H, p.B); // grid := (query blocks, heads, batch)
  kern<<<grid, BM * 2, smem, s>>>(p); // BM * 2 = NTH threads (BM/16 warps)
}

// Tile variants (explored in results/attn_tuning.csv): 0 = BM64/BN64, 1 = BM64/BN32, 2 = BM128/BN64, 3 = BM128/BN32.
// kFlashAuto picks the measured winner: BM64/BN32 for causal, BM128/BN64 for full attention (both head dims).
constexpr int kFlashAuto = -1;
inline int flash_auto_variant(bool causal) { return causal ? 1 : 2; }
inline void launch_flash(const AttnParams& p, int D, bool causal, int variant = kFlashAuto, cudaStream_t s = 0) {
  if (variant == kFlashAuto) variant = flash_auto_variant(causal);
#define FA_CASE(DD, BMv, BNv)                                                                                          \
  (causal ? launch_flash_t<DD, BMv, BNv, true>(p, s) : launch_flash_t<DD, BMv, BNv, false>(p, s))
  if (D == 64) {
    switch (variant) {
      case 0: FA_CASE(64, 64, 64); break;
      case 1: FA_CASE(64, 64, 32); break;
      case 2: FA_CASE(64, 128, 64); break;
      case 3: FA_CASE(64, 128, 32); break;
      default: fprintf(stderr, "flash_attn: unknown variant %d\n", variant); exit(2);
    }
  } else if (D == 128) {
    switch (variant) {
      case 0: FA_CASE(128, 64, 64); break;
      case 1: FA_CASE(128, 64, 32); break;
      case 2: FA_CASE(128, 128, 64); break;
      case 3: FA_CASE(128, 128, 32); break;
      default: fprintf(stderr, "flash_attn: unknown variant %d\n", variant); exit(2);
    }
  } else {
    fprintf(stderr, "flash_attn: head dim %d unsupported (64 or 128)\n", D);
    exit(2);
  }
#undef FA_CASE
  CUDA_CHECK(cudaGetLastError());
}
