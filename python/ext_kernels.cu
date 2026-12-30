// ext_kernels.cu — C launchers over the project's kernels (compiled by nvcc, called from ext.cpp).
#include "2_layer/flash_attn.cuh"
#include "1_gemm/kernels/10_mma_ptx.cuh"

// epi: 2 = bias, 3 = bias+GELU, 4 = bias+residual. All FP16, row-major. Y[M,N] = epi(X[M,K] W[K,N]).
void ext_gemm_f16(const void* X, const void* W, void* Y, int M, int N, int K, int epi, const void* bias,
                  const void* res, cudaStream_t s) {
  gemm_f16_out((const __half*)X, (const __half*)W, (__half*)Y, M, N, K, epi, (const __half*)bias, (const __half*)res,
               s);
}

// Strides in elements (batch, head, seq) for each tensor; the head dim d is contiguous.
void ext_flash_attn(const void* q, const void* k, const void* v, void* o, int B, int H, int S, int D, bool causal,
                    const long long* qs, const long long* ks, const long long* vs, const long long* os,
                    cudaStream_t s) {
  AttnParams p{}; // p := kernel parameters filled from the torch strides
  p.q = (const __half*)q;
  p.k = (const __half*)k;
  p.v = (const __half*)v;
  p.o = (__half*)o;
  p.B = B;
  p.H = H;
  p.S = S;
  p.qs_b = qs[0];
  p.qs_h = qs[1];
  p.qs_s = qs[2];
  p.ks_b = ks[0];
  p.ks_h = ks[1];
  p.ks_s = ks[2];
  p.vs_b = vs[0];
  p.vs_h = vs[1];
  p.vs_s = vs[2];
  p.os_b = os[0];
  p.os_h = os[1];
  p.os_s = os[2];
  p.scale = 1.0f / sqrtf((float)D);
  launch_flash(p, D, causal, kFlashAuto, s);
}
