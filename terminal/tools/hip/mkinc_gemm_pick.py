"""mkinc_gemm_pick.py TABLE.txt OUT.inc: the tuner's table as the engine's gemm_pick_gfx908.inc"""
import sys
ver = None; rows = []
for l in open(sys.argv[1]):
    if l.startswith("# strata gfx908 rocBLAS solution table: rocBLAS "): ver = l.split("rocBLAS ", 2)[2].strip()
    elif l.strip() and not l.startswith("#"):
        t, m, k, lo, hi, s = l.split(); rows.append((1 if t == "bf16" else 0, int(m), int(k), int(lo), int(hi), int(s)))
assert ver and rows
with open(sys.argv[2], "w") as f:
    f.write("// Made by terminal/tools/hip/tune_rocblas_gfx908.cpp on one Instinct MI100 (gfx908), ROCm 7.2; see gemm_pick.hpp.\n")
    f.write("// {bf16, M, K, N_lo, N_hi, rocBLAS solution index}: C (f32, M x N) = A^T B, N prompt tokens in [N_lo, N_hi).\n")
    f.write(f'inline constexpr const char* kVersion = "{ver}";\ninline constexpr Row kRows[] = {{\n')
    for r in rows: f.write("    {%d, %d, %d, %d, %d, %d},\n" % r)
    f.write("};\n")
print(len(rows), "rows, rocBLAS", ver)
