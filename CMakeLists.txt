cmake_minimum_required(VERSION 3.24)
# Architectures: default to the GPU found at configure time ("native"); override with
#   cmake -DCMAKE_CUDA_ARCHITECTURES=120 ..
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()
project(cuda_gemm LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
# -O3 on host+device, -lineinfo so ncu can map SASS back to source lines.
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 -lineinfo")
set(CMAKE_CUDA_FLAGS_RELEASE "-O3")

find_package(CUDAToolkit REQUIRED)

# MULTIGPU_ONLY=ON builds only the NCCL programs (used on Kaggle's sm_75 T4s, where the sm_80+ kernels and CUTLASS
# are not needed and would not compile).
option(MULTIGPU_ONLY "Build only the multi-GPU (NCCL) programs" OFF)
if(NOT MULTIGPU_ONLY)

# CUTLASS (header-only) baseline for the FP16 part. Fetched at configure time; disable with
#   -DWITH_CUTLASS=OFF   or point to a local checkout with -DCUTLASS_DIR=/path/to/cutlass
option(WITH_CUTLASS "Build the CUTLASS FP16 baseline" ON)
set(CUTLASS_DIR "" CACHE PATH "Local CUTLASS checkout (optional)")

add_executable(gemm src/1_gemm/main.cu)
target_include_directories(gemm PRIVATE include src)
target_link_libraries(gemm PRIVATE CUDA::cublas)

if(WITH_CUTLASS)
  if(NOT CUTLASS_DIR)
    include(FetchContent)
    FetchContent_Declare(cutlass GIT_REPOSITORY https://github.com/NVIDIA/cutlass.git
                         GIT_TAG v3.9.2 GIT_SHALLOW TRUE)
    FetchContent_GetProperties(cutlass)
    if(NOT cutlass_POPULATED)
      FetchContent_Populate(cutlass)
    endif()
    set(CUTLASS_DIR ${cutlass_SOURCE_DIR})
  endif()
  target_include_directories(gemm PRIVATE ${CUTLASS_DIR}/include ${CUTLASS_DIR}/tools/util/include)
  target_compile_definitions(gemm PRIVATE WITH_CUTLASS=1)
endif()

add_executable(devquery scripts/devquery.cu)

add_executable(peaks scripts/peaks.cu)
target_include_directories(peaks PRIVATE include)

# Fused attention (FlashAttention-style) benchmark + unfused cuBLAS baseline
add_executable(attn src/2_layer/attn_main.cu)
target_include_directories(attn PRIVATE include src)
target_link_libraries(attn PRIVATE CUDA::cublas)

# End-to-end transformer layer: fused (this project's kernels) vs library composition
add_executable(layer src/2_layer/layer_main.cu)
target_include_directories(layer PRIVATE include src)
target_link_libraries(layer PRIVATE CUDA::cublas)

# FP8 (E4M3) Tensor Core GEMM check + benchmark
add_executable(gemm_fp8 src/1_gemm/fp8_main.cu)
target_include_directories(gemm_fp8 PRIVATE include src)
target_link_libraries(gemm_fp8 PRIVATE CUDA::cublas)

# Decode attention over a paged KV cache (GQA, flash-decoding split-K) — memory-bound
add_executable(decode src/3_decode/decode_main.cu)
target_include_directories(decode PRIVATE include src)

# Weight-only quantised GEMV / skinny GEMM (W4A16 group-128, W8A16 FP8 per-channel) vs cuBLAS FP16 — memory-bound
add_executable(gemv src/3_decode/gemv_main.cu)
target_include_directories(gemv PRIVATE include src)
target_link_libraries(gemv PRIVATE CUDA::cublas)
# Optional: OpenMP parallelises the offline weight packing on the host. OpenMP::OpenMP_CXX only adds its flag to .cpp
# files, so it is passed to the host compiler of the .cu file by hand.
find_package(OpenMP COMPONENTS CXX)
if(OpenMP_CXX_FOUND)
  target_compile_options(gemv PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${OpenMP_CXX_FLAGS}>)
  target_link_libraries(gemv PRIVATE OpenMP::OpenMP_CXX)
endif()

# Fused residual-add + RMSNorm + per-token FP8 quantisation vs three separate kernels — memory-bound
add_executable(norm src/3_decode/norm_main.cu)
target_include_directories(norm PRIVATE include src)

# Exhaustive host-side proof that kernel 14's CuTe smem layouts equal kernel 10's hand-written XOR swizzle
if(WITH_CUTLASS)
  add_executable(cute_swizzle_check scripts/cute_swizzle_check.cu)
  target_include_directories(cute_swizzle_check PRIVATE include src ${CUTLASS_DIR}/include)
endif()

# Probe: which Hopper-style async-copy features (mbarrier tx, bulk copy, TMA, clusters) run on this GPU
add_executable(tma_probe scripts/tma_probe.cu)
endif()  # NOT MULTIGPU_ONLY

# ---- Multi-GPU programs (NCCL). NCCL is found in NCCL_HOME, or in the nvidia-nccl-cu12 pip wheel of the active Python.
find_package(Python3 COMPONENTS Interpreter QUIET)
set(NCCL_PIP_DIR "")
if(Python3_Interpreter_FOUND)
  execute_process(COMMAND ${Python3_EXECUTABLE} -c "import nvidia.nccl, os; print(list(nvidia.nccl.__path__)[0])"
                  OUTPUT_VARIABLE NCCL_PIP_DIR OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
endif()
find_path(NCCL_INCLUDE_DIR nccl.h HINTS $ENV{NCCL_HOME}/include ${NCCL_PIP_DIR}/include /usr/include /usr/local/include)
find_library(NCCL_LIBRARY NAMES nccl libnccl.so.2 HINTS $ENV{NCCL_HOME}/lib ${NCCL_PIP_DIR}/lib /usr/lib/x86_64-linux-gnu)
if(NCCL_INCLUDE_DIR AND NCCL_LIBRARY)
  message(STATUS "NCCL: ${NCCL_INCLUDE_DIR} ${NCCL_LIBRARY}")
  get_filename_component(NCCL_LIB_DIR ${NCCL_LIBRARY} DIRECTORY)
  foreach(t nccl_allreduce tp_mlp)
    if(t STREQUAL nccl_allreduce)
      add_executable(${t} src/4_multigpu/allreduce_bench.cu)
    else()
      add_executable(${t} src/4_multigpu/tp_mlp.cu)
    endif()
    target_include_directories(${t} PRIVATE include src ${NCCL_INCLUDE_DIR})
    target_link_libraries(${t} PRIVATE ${NCCL_LIBRARY} CUDA::cublas)
    set_target_properties(${t} PROPERTIES BUILD_RPATH ${NCCL_LIB_DIR})
  endforeach()
else()
  message(STATUS "NCCL not found: multi-GPU programs skipped (pip install nvidia-nccl-cu12, or set NCCL_HOME)")
endif()
