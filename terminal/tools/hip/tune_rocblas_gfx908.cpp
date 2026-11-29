// tune_rocblas_gfx908 OUT.txt — build: hipcc -O2 --offload-arch=gfx908 tune_rocblas_gfx908.cpp -lrocblas -o tune_rocblas_gfx908
// Then: python3 -I terminal/tools/hip/mkinc_gemm_pick.py OUT.txt engine/include/strata/platform/hip_compat/gemm_pick_gfx908.inc
// WARNING: it runs full-power GEMMs without pause for a long time. On one MI100 host (290 W card cap) the host lost
// power twice a few minutes after starting it; the shipped table holds only the 2 shapes finished before that.
// for each prompt GEMM shape of Qwen3.8-Flash-Next (C f32 = A^T B, A KxM, B KxN, N = prompt tokens), times rocBLAS's
// default and every solution at N points 32 * 2^(i/4) up to 16384, and writes one row per N interval [p_i, p_{i+1}): the solution
// whose worst ratio to the best at the two ends is smallest, only when it beats the default at both ends by 3% or more.
#define ROCBLAS_BETA_FEATURES_API
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <map>
#include <algorithm>
struct Shape { const char* t; int M, K; };
int main(int argc, char** argv) {
    std::vector<Shape> shapes = {{"f16", 10240, 2560}, {"f16", 12288, 2560}, {"f16", 6144, 2560}, {"f16", 2560, 6144}, {"f16", 640, 2560},
        {"f16", 2560, 640}, {"f16", 512, 2560}, {"f16", 2560, 2560}, {"bf16", 320, 10240}, {"bf16", 10240, 320}, {"bf16", 4, 10240},
        {"bf16", 48, 2560}, {"bf16", 512, 2560}, {"bf16", 1, 2560}, {"bf16", 128, 2560}, {"bf16", 10240, 2560}, {"bf16", 2560, 2560}};
    std::vector<int> pts; for (int i = 0;; ++i) { int p = (int) std::lround(32 * std::pow(2.0, i / 2.0)); if (p > 16384) break; pts.push_back(p); }
    rocblas_handle h; rocblas_create_handle(&h);
    const size_t maxe = (size_t) 12288 * 16384;
    void *A, *B, *C; hipMalloc(&A, (size_t) 12288 * 10240 * 2); hipMalloc(&B, (size_t) 16384 * 10240 * 2); hipMalloc(&C, maxe * 4);
    hipMemset(A, 0x31, (size_t) 12288 * 10240 * 2); hipMemset(B, 0x31, (size_t) 16384 * 10240 * 2);
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    char ver[128]; rocblas_get_version_string(ver, sizeof ver);
    FILE* out = fopen(argv[1], "w");
    fprintf(out, "# strata gfx908 rocBLAS solution table: rocBLAS %s\n# type M K N_lo N_hi solution (N in [N_lo, N_hi))\n", ver);
    for (auto& s : shapes) {
        rocblas_datatype at = s.t[0] == 'b' ? rocblas_datatype_bf16_r : rocblas_datatype_f16_r;
        float one = 1, zero = 0;
        auto run = [&](int N, rocblas_gemm_algo algo, int sol) {
            return rocblas_gemm_ex(h, rocblas_operation_transpose, rocblas_operation_none, s.M, N, s.K, &one, A, at, s.K, B, at, s.K, &zero,
                                   C, rocblas_datatype_f32_r, s.M, C, rocblas_datatype_f32_r, s.M, rocblas_datatype_f32_r, algo, sol, 0); };
        auto timeit = [&](int N, rocblas_gemm_algo algo, int sol) -> double {
            if (run(N, algo, sol) != rocblas_status_success) return 1e30;
            hipEventRecord(e0); run(N, algo, sol); hipEventRecord(e1); hipEventSynchronize(e1);
            float ms; hipEventElapsedTime(&ms, e0, e1);
            int it = std::max(3, std::min(10, (int) (4.0 / std::max(ms, 0.001f))));
            hipEventRecord(e0); for (int i = 0; i < it; ++i) run(N, algo, sol); hipEventRecord(e1); hipEventSynchronize(e1);
            hipEventElapsedTime(&ms, e0, e1); return ms / it; };
        rocblas_int n = 0;
        rocblas_gemm_ex_get_solutions(h, rocblas_operation_transpose, rocblas_operation_none, s.M, 1024, s.K, &one, A, at, s.K, B, at, s.K,
            &zero, C, rocblas_datatype_f32_r, s.M, C, rocblas_datatype_f32_r, s.M, rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, 0, nullptr, &n);
        std::vector<rocblas_int> sols(n);
        rocblas_gemm_ex_get_solutions(h, rocblas_operation_transpose, rocblas_operation_none, s.M, 1024, s.K, &one, A, at, s.K, B, at, s.K,
            &zero, C, rocblas_datatype_f32_r, s.M, C, rocblas_datatype_f32_r, s.M, rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, 0, sols.data(), &n);
        {   // keep the solutions that are among the 6 fastest at one of five probe points (2 timed runs each)
            std::vector<int> keep;
            for (int probe : {64, 256, 1024, 4096, 16384}) {
                std::vector<std::pair<double, int>> v;
                for (int x : sols) {
                    if (run(probe, rocblas_gemm_algo_solution_index, x) != rocblas_status_success) continue;
                    hipEventRecord(e0); run(probe, rocblas_gemm_algo_solution_index, x); run(probe, rocblas_gemm_algo_solution_index, x);
                    hipEventRecord(e1); hipEventSynchronize(e1); float ms; hipEventElapsedTime(&ms, e0, e1); v.push_back({ms, x});
                }
                std::sort(v.begin(), v.end());
                for (size_t i = 0; i < v.size() && i < 6; ++i) if (std::find(keep.begin(), keep.end(), v[i].second) == keep.end()) keep.push_back(v[i].second);
            }
            printf("%s %d %d: %zu of %zu solutions kept\n", s.t, s.M, s.K, keep.size(), sols.size()); fflush(stdout);
            sols.assign(keep.begin(), keep.end());
        }
        std::vector<double> def(pts.size()), best(pts.size(), 1e30);
        std::vector<std::vector<double>> t(pts.size(), std::vector<double>(sols.size()));
        for (size_t p = 0; p < pts.size(); ++p) {
            def[p] = timeit(pts[p], rocblas_gemm_algo_standard, 0);
            for (size_t j = 0; j < sols.size(); ++j) { t[p][j] = timeit(pts[p], rocblas_gemm_algo_solution_index, sols[j]); best[p] = std::min(best[p], t[p][j]); }
        }
        for (size_t p = 0; p + 1 < pts.size(); ++p) {
            int bj = -1; double bw = 1e30;
            for (size_t j = 0; j < sols.size(); ++j) { double w = std::max(t[p][j] / best[p], t[p + 1][j] / best[p + 1]); if (w < bw) { bw = w; bj = (int) j; } }
            bool ok = bj >= 0 && t[p][bj] < 0.97 * def[p] && t[p + 1][bj] < 0.97 * def[p + 1];
            printf("%s %5d %5d N %5d-%5d: default %.3f/%.3f ms, pick %.3f/%.3f ms (worst %.2fx of best)%s\n", s.t, s.M, s.K, pts[p], pts[p + 1],
                   def[p], def[p + 1], bj >= 0 ? t[p][bj] : 0, bj >= 0 ? t[p + 1][bj] : 0, bw, ok ? "" : "  -> default");
            fflush(stdout);
            if (ok) fprintf(out, "%s %d %d %d %d %d\n", s.t, s.M, s.K, pts[p], pts[p + 1], sols[bj]);
        }
        fflush(out);
    }
    fclose(out);
}
