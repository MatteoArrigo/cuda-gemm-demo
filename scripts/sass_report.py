#!/usr/bin/env python3
"""Disassemble the gemm binary (cuobjdump -sass), count the instructions that prove each optimization
and save a short snippet per key kernel to docs/sass/.   usage: scripts/sass_report.py build-sm120/gemm"""
import re, subprocess, sys, os, collections
exe = sys.argv[1] if len(sys.argv) > 1 else "build-sm120/gemm"
cu = "/usr/local/cuda-12.8/bin/cuobjdump"
sass = subprocess.run([cu, "-sass", exe], capture_output=True, text=True).stdout
funcs = {}
for chunk in re.split(r"\n\s+Function : ", sass)[1:]:
    mangled, body = chunk.split("\n", 1)
    funcs[subprocess.run(["c++filt", mangled.strip()], capture_output=True, text=True).stdout.strip()] = body
WANT = [  # (label, substring of the demangled name)
 ("k01_naive", "k01_naive<32>"), ("k03_smem_tiling", "k03_smem<32>"), ("k05_regblock_2d", "k05_regblock2d"),
 ("k06_vectorized", "k06_vectorized"), ("k07_warptile", "k07_warptile"),
 ("k08_async_3stage", "k08_async<128, 128, 16, 32, 64, 3>"), ("k09_wmma", "k09_wmma"),
 ("k10_mma_ptx", "k10_mma<256, 128, 32, 64, 64, 3>")]
KEY = ["LDG.E.128", "LDG.E", "STG.E.128", "LDS.128", "LDS", "STS.128", "STS", "LDGSTS", "LDSM", "HMMA", "FFMA", "BAR.SYNC", "LDL", "STL"]
os.makedirs("docs/sass", exist_ok=True)
rows = []
for label, sub in WANT:
    name = next(n for n in funcs if sub in n)
    ins = re.findall(r"/\*[0-9a-f]{4}\*/\s+(?:@!?U?P\w\s+)?([A-Z0-9_.]+)", funcs[name])
    cnt = collections.Counter()
    for i in ins:
        for k in KEY:
            if i == k or (k in ("LDG.E","LDS","STS","LDGSTS","LDSM","HMMA","FFMA","LDL","STL") and i.startswith(k) and k not in ("LDG.E",)):
                pass
        cnt[i] += 1
    def n(prefix): return sum(v for k, v in cnt.items() if k.startswith(prefix))
    row = dict(kernel=label, instrs=len(ins), LDG_128=n("LDG.E.128"), LDG_other=n("LDG") - n("LDG.E.128"),
               LDS_128=n("LDS.128"), LDS_other=n("LDS") - n("LDS.128"), STS=n("STS"), LDGSTS=n("LDGSTS"),
               LDSM=n("LDSM"), HMMA=n("HMMA"), FFMA=n("FFMA"), LDL_STL=n("LDL") + n("STL"))
    rows.append(row)
    # snippet: the lines around the first occurrence of the headline instruction
    head = {"k01_naive":"FFMA","k03_smem_tiling":"LDS","k05_regblock_2d":"LDS","k06_vectorized":"LDG.E.128","k07_warptile":"LDS.128",
            "k08_async_3stage":"LDGSTS","k09_wmma":"HMMA","k10_mma_ptx":"LDSM"}[label]
    lines = [l for l in funcs[name].splitlines() if re.search(r"/\*[0-9a-f]{4}\*/", l)]
    idx = next((i for i, l in enumerate(lines) if head in l), 0)
    snip = "\n".join(re.sub(r"\s*/\* 0x[0-9a-f]+ \*/", "", l).strip() for l in lines[max(0, idx - 4): idx + 16])
    open(f"docs/sass/{label}.txt", "w").write(f"# {name}\n# headline instruction: {head}\n{snip}\n")
cols = list(rows[0].keys())
md = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n" + "\n".join("| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows)
open("docs/sass_summary.md", "w").write("# SASS instruction counts per kernel (static, from `cuobjdump -sass`)\n\n" + md + "\n")
print(md)
