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

# CUTLASS (header-only) baseline for the FP16 part. Fetched at configure time; disable with
#   -DWITH_CUTLASS=OFF   or point to a local checkout with -DCUTLASS_DIR=/path/to/cutlass
option(WITH_CUTLASS "Build the CUTLASS FP16 baseline" ON)
set(CUTLASS_DIR "" CACHE PATH "Local CUTLASS checkout (optional)")

add_executable(gemm src/main.cu)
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
add_executable(attn src/attn_main.cu)
target_include_directories(attn PRIVATE include src)
target_link_libraries(attn PRIVATE CUDA::cublas)

# End-to-end transformer layer: fused (this project's kernels) vs library composition
add_executable(layer src/layer_main.cu)
target_include_directories(layer PRIVATE include src)
target_link_libraries(layer PRIVATE CUDA::cublas)

# FP8 (E4M3) Tensor Core GEMM check + benchmark
add_executable(gemm_fp8 src/fp8_main.cu)
target_include_directories(gemm_fp8 PRIVATE include src)
target_link_libraries(gemm_fp8 PRIVATE CUDA::cublas)

# Decode attention over a paged KV cache (GQA, flash-decoding split-K) — memory-bound
add_executable(decode src/decode_main.cu)
target_include_directories(decode PRIVATE include src)
