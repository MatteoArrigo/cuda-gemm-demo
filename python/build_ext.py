"""Builds the extension in-place (JIT, cached). usage: from build_ext import load; ops = load()

The target architecture comes from TORCH_CUDA_ARCH_LIST (default 12.0 = sm_120, the GPU this repo was tuned on).
"""
import os
from torch.utils.cpp_extension import load as _load

HERE = os.path.dirname(os.path.abspath(__file__))  # HERE := python/, ROOT := repo root
ROOT = os.path.dirname(HERE)
# BUILD_DIR := JIT build cache (reused across runs)
BUILD_DIR = os.path.join(os.path.expanduser("~"), ".cache", "cuda_gemm_ext")


def load(verbose=False):
    if "CUDA_HOME" not in os.environ and os.path.isdir("/usr/local/cuda-12.8"):
        os.environ["CUDA_HOME"] = "/usr/local/cuda-12.8"         # first toolkit with sm_120 support
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")
    os.makedirs(BUILD_DIR, exist_ok=True)
    return _load("cuda_gemm_ops", sources=[os.path.join(HERE, "ext.cpp"), os.path.join(HERE, "ext_kernels.cu")],
                 extra_include_paths=[os.path.join(ROOT, "include"), os.path.join(ROOT, "src")],
                 extra_cuda_cflags=["-O3", "-lineinfo"], build_directory=BUILD_DIR, verbose=verbose)
