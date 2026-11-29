// gemm_pick.hpp - the prompt GEMMs' rocBLAS solutions on the Instinct MI100 (gfx908, wave64 compat build).
//
// rocBLAS's own choice for the prompt products of Qwen3.8-Flash-Next is poor on gfx908: C (f32) = A^T B with M = 10240,
// K = 2560 (f16) and N = 322 prompt tokens takes 0.625 ms with the default kernel (27 TF/s) and 0.155 ms (109 TF/s) with
// its best solution.  The best solution changes with N, so the table (gemm_pick_gfx908.inc, made by
// terminal/tools/hip/tune_rocblas_gfx908.cpp on the card) has one row per N interval, holding the solution that is
// within a few percent of the best at both ends of the interval and beats the default at both by 3% or more.
//
// On only when STRATA_GEMM_PICK=1 (a gfx908 engine default, src/core/arch_defaults.cpp), the device is gfx908 and the
// rocBLAS version is the table's.  A product outside the table, or a solution rocBLAS refuses, runs hipblasGemmEx as
// before.  hipBLAS on ROCm keeps a rocblas_handle behind its handle; that is checked once (rocblas_get_stream) before use.
#pragma once
#include <hipblas/hipblas.h>
#include <rocblas/rocblas.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <tuple>
#include <vector>

namespace strata_gemm_pick {

struct Row { int bf16, m, k, n_lo, n_hi, solution; };
#include "gemm_pick_gfx908.inc"   // kVersion, kRows

struct Table {
    bool on = false;
    std::map<std::tuple<int, int, int>, std::vector<Row>> rows;   // (bf16, M, K) -> rows sorted by n_lo
};

inline const Table& table() {
    static const Table t = [] {
        Table x;
        const char* e = std::getenv("STRATA_GEMM_PICK");
        if (e == nullptr || std::strcmp(e, "1") != 0) return x;
        int dev = 0;
        hipDeviceProp_t prop{};
        if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&prop, dev) != hipSuccess ||
            std::strncmp(prop.gcnArchName, "gfx908", 6) != 0)
            return x;
        char ver[128] = {0};
        if (rocblas_get_version_string(ver, sizeof ver) != rocblas_status_success) return x;
        if (std::strcmp(ver, kVersion) != 0) {
            std::fprintf(stderr, "strata: the gfx908 prompt-GEMM table is for rocBLAS %s, this is %s: rocBLAS's own kernels run\n",
                         kVersion, ver);
            return x;
        }
        for (const Row& r : kRows) x.rows[std::make_tuple(r.bf16, r.m, r.k)].push_back(r);
        for (auto& kv : x.rows)
            std::sort(kv.second.begin(), kv.second.end(), [](const Row& a, const Row& b) { return a.n_lo < b.n_lo; });
        x.on = true;
        std::fprintf(stderr, "strata: gfx908 prompt-GEMM table on (%zu rows, rocBLAS %s; STRATA_GEMM_PICK=0 turns it off)\n",
                     sizeof(kRows) / sizeof(kRows[0]), ver);
        return x;
    }();
    return t;
}

inline int solution_for(int bf16, int m, int k, int n) {
    const Table& t = table();
    if (!t.on) return 0;
    auto it = t.rows.find(std::make_tuple(bf16, m, k));
    if (it == t.rows.end()) return 0;
    const auto& v = it->second;
    auto r = std::upper_bound(v.begin(), v.end(), n, [](int x, const Row& row) { return x < row.n_lo; });
    if (r == v.begin()) return 0;
    --r;
    return n < r->n_hi ? r->solution : 0;
}

inline bool handle_ok(hipblasHandle_t h) {   // hipBLAS's handle is a rocblas_handle (checked once per handle)
    static thread_local hipblasHandle_t last_ok = nullptr;
    if (h == last_ok) return true;
    hipStream_t s = nullptr;
    if (rocblas_get_stream((rocblas_handle) h, &s) != rocblas_status_success) return false;
    hipStream_t hs = nullptr;
    if (hipblasGetStream(h, &hs) != HIPBLAS_STATUS_SUCCESS || hs != s) return false;
    last_ok = h;
    return true;
}

inline hipblasStatus_t gemm_ex(hipblasHandle_t h, hipblasOperation_t ta, hipblasOperation_t tb, int m, int n, int k,
                               const void* alpha, const void* a, hipDataType at, int lda, const void* b, hipDataType bt,
                               int ldb, const void* beta, void* c, hipDataType ct, int ldc, hipblasComputeType_t comp,
                               hipblasGemmAlgo_t algo) {
    if (ta == HIPBLAS_OP_T && tb == HIPBLAS_OP_N && at == bt && (at == HIP_R_16F || at == HIP_R_16BF) && ct == HIP_R_32F &&
        comp == HIPBLAS_COMPUTE_32F) {
        const int sol = solution_for(at == HIP_R_16BF ? 1 : 0, m, k, n);
        if (sol != 0 && handle_ok(h)) {
            const rocblas_datatype rt = at == HIP_R_16BF ? rocblas_datatype_bf16_r : rocblas_datatype_f16_r;
            const rocblas_status s = rocblas_gemm_ex((rocblas_handle) h, rocblas_operation_transpose, rocblas_operation_none, m, n,
                                                     k, alpha, a, rt, lda, b, rt, ldb, beta, c, rocblas_datatype_f32_r, ldc, c,
                                                     rocblas_datatype_f32_r, ldc, rocblas_datatype_f32_r,
                                                     rocblas_gemm_algo_solution_index, sol, 0);
            if (s == rocblas_status_success) return HIPBLAS_STATUS_SUCCESS;
        }
    }
    return hipblasGemmEx(h, ta, tb, m, n, k, alpha, a, at, lda, b, bt, ldb, beta, c, ct, ldc, comp, algo);
}

}  // namespace strata_gemm_pick
