#!/usr/bin/env python3
"""Dev helper: register a kernel in src/main.cu (inserts include + registry entry)."""
import sys
hdr, entry = sys.argv[1], sys.argv[2]
p = "src/main.cu"; s = open(p).read()
s = s.replace("//@@KERNEL_INCLUDES@@", f'#include "kernels/{hdr}"\n//@@KERNEL_INCLUDES@@')
s = s.replace("//@@KERNEL_ENTRIES@@", entry + "\n//@@KERNEL_ENTRIES@@")
open(p, "w").write(s)
