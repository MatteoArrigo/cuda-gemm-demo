"""Builds the extension in-place (JIT, cached). usage: from build_ext import load; ops = load()"""
import os
from torch.utils.cpp_extension import load as _load
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
def load(verbose=False):
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-12.8")
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")
    return _load("cuda_gemm_ops", sources=[os.path.join(HERE, "ext.cpp"), os.path.join(HERE, "ext_kernels.cu")],
                 extra_include_paths=[os.path.join(ROOT, "include"), os.path.join(ROOT, "src")],
                 extra_cuda_cflags=["-O3", "-lineinfo", "-gencode=arch=compute_120,code=sm_120"], verbose=verbose,
                 build_directory=os.path.join(os.path.expanduser("~"), ".cache", "cuda_gemm_ext") if os.makedirs(os.path.join(os.path.expanduser("~"), ".cache", "cuda_gemm_ext"), exist_ok=True) is None else None)
