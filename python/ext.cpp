// ext.cpp — PyTorch bindings: gemm_fused (FP16 GEMM + bias/GELU/residual epilogue) and flash_attn.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

void ext_gemm_f16(const void*, const void*, void*, int, int, int, int, const void*, const void*, cudaStream_t);
void ext_flash_attn(const void*, const void*, const void*, void*, int, int, int, int, bool, const long long*,
                    const long long*, const long long*, const long long*, cudaStream_t);

static void check_f16_cuda(const torch::Tensor& t, const torch::Tensor& ref, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.device() == ref.device(), name, " must be on the same CUDA device as the first input");
  TORCH_CHECK(t.scalar_type() == torch::kHalf, name, " must be float16");
}

torch::Tensor gemm_fused(torch::Tensor x, torch::Tensor w, torch::Tensor bias, bool gelu,
                         c10::optional<torch::Tensor> residual) {
  TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
  check_f16_cuda(x, x, "x");
  check_f16_cuda(w, x, "w");
  check_f16_cuda(bias, x, "bias");
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && x.size(1) == w.size(0), "x[M,K] @ w[K,N]");
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && bias.is_contiguous(), "contiguous tensors expected");
  const int M = x.size(0), K = x.size(1), N = w.size(1); // y[M,N] = x[M,K] @ w[K,N]
  TORCH_CHECK(bias.dim() == 1 && bias.size(0) == N, "bias must have shape [N]");
  TORCH_CHECK(K % 8 == 0 && N % 8 == 0, "K and N must be multiples of 8");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
              "x and w must be 16-byte aligned (cp.async)");
  TORCH_CHECK(!(gelu && residual.has_value()), "gelu and residual epilogues cannot be combined");
  const c10::cuda::CUDAGuard guard(x.device());
  auto y = torch::empty({M, N}, x.options()); // y := output, from PyTorch's caching allocator
  const void* res = nullptr;                  // res := residual pointer, or nullptr if none
  if (residual.has_value()) {
    check_f16_cuda(*residual, x, "residual");
    TORCH_CHECK(residual->is_contiguous() && residual->sizes() == y.sizes(),
                "residual must be a contiguous [M,N] tensor");
    res = residual->data_ptr();
  }
  const int epi = gelu ? 3 : (residual.has_value() ? 4 : 2); // epi := kernel-10 epilogue id
  ext_gemm_f16(x.data_ptr(), w.data_ptr(), y.data_ptr(), M, N, K, epi, bias.data_ptr(), res,
               at::cuda::getCurrentCUDAStream());
  return y;
}

// q, k, v: [B,H,S,D] FP16 (any strides as long as the last dim is contiguous and 16-byte aligned). Returns [B,H,S,D] (or [B,S,H,D] with out_bshd).
torch::Tensor flash_attn(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal, bool out_bshd) {
  TORCH_CHECK(q.is_cuda(), "q must be a CUDA tensor");
  check_f16_cuda(q, q, "q");
  check_f16_cuda(k, q, "k");
  check_f16_cuda(v, q, "v");
  TORCH_CHECK(q.dim() == 4 && q.sizes() == k.sizes() && q.sizes() == v.sizes(), "[B,H,S,D], equal shapes");
  const int B = q.size(0), H = q.size(1), S = q.size(2), D = q.size(3); // shape [B,H,S,D] (strides may differ)
  TORCH_CHECK(D == 64 || D == 128, "head dim must be 64 or 128");
  for (auto* t : {&q, &k, &v}) {
    TORCH_CHECK(t->stride(3) == 1 && t->stride(2) % 8 == 0 && t->stride(1) % 8 == 0 && t->stride(0) % 8 == 0 &&
                    reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0,
                "last dim contiguous, strides/pointers 16-byte aligned");
  }
  const c10::cuda::CUDAGuard guard(q.device());
  // out_bshd: write O as [B,S,H,D] (= [B*S, H*D], ready for the output projection) instead of [B,H,S,D]: no transpose copy.
  auto o = out_bshd ? torch::empty({B, S, H, D}, q.options()) : torch::empty({B, H, S, D}, q.options());
  const long long sD = D, sSD = (long long)S * D, sHD = (long long)H * D; // candidate output strides (elements)
  const long long os[3] = {(long long)S * H * D, out_bshd ? sD : sSD, out_bshd ? sHD : sD}; // (batch, head, seq)
  // qs/ks/vs := (batch, head, seq) strides read from the tensors: views work without copies
  const long long qs[3] = {q.stride(0), q.stride(1), q.stride(2)}, ks[3] = {k.stride(0), k.stride(1), k.stride(2)},
                  vs[3] = {v.stride(0), v.stride(1), v.stride(2)};
  ext_flash_attn(q.data_ptr(), k.data_ptr(), v.data_ptr(), o.data_ptr(), B, H, S, D, causal, qs, ks, vs, os,
                 at::cuda::getCurrentCUDAStream());
  return o;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gemm_fused", &gemm_fused, "FP16 GEMM with fused bias [+GELU | +residual] epilogue (tensor-core PTX kernel)",
        py::arg("x"), py::arg("w"), py::arg("bias"), py::arg("gelu") = false, py::arg("residual") = py::none());
  m.def("flash_attn", &flash_attn, "Fused FlashAttention-style forward (FP16, D=64/128)", py::arg("q"), py::arg("k"),
        py::arg("v"), py::arg("causal") = true, py::arg("out_bshd") = false);
}
