#!/usr/bin/env python3
"""Dev helper: register a kernel in src/1_gemm/main.cu (inserts include + registry entry).
usage: scripts/add_kernel.py 11_new.cuh '  r.push_back({...});'"""
import sys
hdr, entry = sys.argv[1], sys.argv[2]
p = "src/1_gemm/main.cu"; s = open(p).read()
inc = f'#include "1_gemm/kernels/{hdr}"'
if inc not in s:
    s = s.replace("//@@KERNEL_INCLUDES@@", f"{inc}\n//@@KERNEL_INCLUDES@@")
s = s.replace("//@@KERNEL_ENTRIES@@", entry + "\n//@@KERNEL_ENTRIES@@")
open(p, "w").write(s)
