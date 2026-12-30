#include "dflash2/cuda/kernels.cuh"
#include "models/inkling/cuda/dspark.hpp"
#include "models/muse_glimmer/config.hpp"
#include "models/muse_glimmer/cuda/kernels.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK_CUDA(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
        std::exit(1); \
    } \
} while (0)

#define REQUIRE(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s at %s:%d\n", #cond, __FILE__, __LINE__); \
        std::exit(1); \
    } \
} while (0)

namespace {

std::vector<__nv_bfloat16> rand_bf16(size_t n, std::mt19937& rng, float scale = 0.5f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<__nv_bfloat16> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = __float2bfloat16(dist(rng));
    return v;
}

void rand_nvfp4(int N, int K, std::mt19937& rng, std::vector<uint8_t>& fp4, std::vector<uint8_t>& sc) {
    std::uniform_int_distribution<int> byte_d(0, 255);
    // Avoid NaN/Inf UE4M3 scale encodings (0x7F/0xFF); keep realistic exponents [0x20..0x48]
    std::uniform_int_distribution<int> sc_d(0x20, 0x48);
    fp4.resize((size_t)N * (size_t)(K / 2));
    sc.resize((size_t)N * (size_t)(K / 16));
    for (auto& b : fp4) b = static_cast<uint8_t>(byte_d(rng));
    for (auto& s : sc) s = static_cast<uint8_t>(sc_d(rng));
}

template <typename T>
T* dev_alloc_copy(const std::vector<T>& h) {
    T* d = nullptr;
    CHECK_CUDA(cudaMalloc(&d, h.size() * sizeof(T)));
    CHECK_CUDA(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

size_t count_bf16_bit_diffs(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    REQUIRE(a.size() == b.size());
    size_t diffs = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint16_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 2);
        std::memcpy(&ub, &b[i], 2);
        if (ua != ub) ++diffs;
    }
    return diffs;
}

size_t count_f32_bit_diffs(const std::vector<float>& a, const std::vector<float>& b) {
    REQUIRE(a.size() == b.size());
    size_t diffs = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) ++diffs;
    }
    return diffs;
}

double bf16_cosine_sim(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b, float* max_abs_out = nullptr) {
    REQUIRE(a.size() == b.size());
    double dot = 0.0, na = 0.0, nb = 0.0;
    float ma = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float fa = __bfloat162float(a[i]);
        const float fb = __bfloat162float(b[i]);
        dot += (double)fa * (double)fb;
        na += (double)fa * (double)fa;
        nb += (double)fb * (double)fb;
        ma = std::max(ma, std::fabs(fa - fb));
    }
    if (max_abs_out) *max_abs_out = ma;
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
}

void test_coal256_pipe(cudaStream_t st, std::mt19937& rng) {
    const int M = 16;
    const int D = 512;
    // Non-multiples of BN=16/24/32/48 to thoroughly exercise boundary guards
    const int N_edge = 520; // 520 % 24 = 16, 520 % 48 = 40, 520 % 16 = 8
    const int I_edge = 1000; // 1000 % 32 = 8, 1000 % 16 = 8
    const int Qdim = 520;
    const int KVdim = 264; // 264 % 48 = 24, 264 % 16 = 8
    const int V = 1024;
    const int K_sk = 4096;
    const int K_fc = 25600; // > 20480 (DF2 fc M=1 fast-commit path)

    auto hx = rand_bf16((size_t)M * D, rng);
    auto hx_sk = rand_bf16((size_t)M * K_sk, rng);
    auto hx_fc = rand_bf16((size_t)K_fc, rng, 0.25f);
    std::vector<uint8_t> wq_f, wq_s, wk_f, wk_s, wv_f, wv_s, wgt_f, wgt_s;
    std::vector<uint8_t> wg_f, wg_s, wu_f, wu_s, wdn_f, wdn_s, wsk1_f, wsk1_s, wfc_f, wfc_s, wlm_f, wlm_s;
    rand_nvfp4(Qdim, D, rng, wq_f, wq_s);
    rand_nvfp4(KVdim, D, rng, wk_f, wk_s);
    rand_nvfp4(KVdim, D, rng, wv_f, wv_s);
    rand_nvfp4(Qdim, D, rng, wgt_f, wgt_s);
    rand_nvfp4(I_edge, D, rng, wg_f, wg_s);
    rand_nvfp4(I_edge, D, rng, wu_f, wu_s);
    rand_nvfp4(N_edge, K_sk, rng, wdn_f, wdn_s);
    rand_nvfp4(N_edge, D, rng, wsk1_f, wsk1_s);
    rand_nvfp4(N_edge, K_fc, rng, wfc_f, wfc_s);
    rand_nvfp4(V, D, rng, wlm_f, wlm_s);

    auto* dx = dev_alloc_copy(hx);
    auto* dx_sk = dev_alloc_copy(hx_sk);
    auto* dx_fc = dev_alloc_copy(hx_fc);
    auto* dwq_f = dev_alloc_copy(wq_f); auto* dwq_s = dev_alloc_copy(wq_s);
    auto* dwk_f = dev_alloc_copy(wk_f); auto* dwk_s = dev_alloc_copy(wk_s);
    auto* dwv_f = dev_alloc_copy(wv_f); auto* dwv_s = dev_alloc_copy(wv_s);
    auto* dwgt_f = dev_alloc_copy(wgt_f); auto* dwgt_s = dev_alloc_copy(wgt_s);
    auto* dwg_f = dev_alloc_copy(wg_f); auto* dwg_s = dev_alloc_copy(wg_s);
    auto* dwu_f = dev_alloc_copy(wu_f); auto* dwu_s = dev_alloc_copy(wu_s);
    auto* dwdn_f = dev_alloc_copy(wdn_f); auto* dwdn_s = dev_alloc_copy(wdn_s);
    auto* dwsk1_f = dev_alloc_copy(wsk1_f); auto* dwsk1_s = dev_alloc_copy(wsk1_s);
    auto* dwfc_f = dev_alloc_copy(wfc_f); auto* dwfc_s = dev_alloc_copy(wfc_s);
    auto* dwlm_f = dev_alloc_copy(wlm_f); auto* dwlm_s = dev_alloc_copy(wlm_s);

    __nv_bfloat16 *dq0, *dq1, *dq2, *dk0, *dk1, *dk2, *dv0, *dv1, *dv2, *dg0, *dg1, *dg2;
    __nv_bfloat16 *dgu0, *dgu1, *dgu2, *dgu3, *ddn0, *ddn1, *ddn2, *dsk1_0, *dsk1_1, *dsk1_2;
    __nv_bfloat16 *dfc_ref, *dfc_p1, *dfc_p2;
    float *dlm0, *dlm1, *dlm2, *d_sk_buf;
    CHECK_CUDA(cudaMalloc(&dq0, (size_t)M * Qdim * 2)); CHECK_CUDA(cudaMalloc(&dq1, (size_t)M * Qdim * 2)); CHECK_CUDA(cudaMalloc(&dq2, (size_t)M * Qdim * 2));
    CHECK_CUDA(cudaMalloc(&dk0, (size_t)M * KVdim * 2)); CHECK_CUDA(cudaMalloc(&dk1, (size_t)M * KVdim * 2)); CHECK_CUDA(cudaMalloc(&dk2, (size_t)M * KVdim * 2));
    CHECK_CUDA(cudaMalloc(&dv0, (size_t)M * KVdim * 2)); CHECK_CUDA(cudaMalloc(&dv1, (size_t)M * KVdim * 2)); CHECK_CUDA(cudaMalloc(&dv2, (size_t)M * KVdim * 2));
    CHECK_CUDA(cudaMalloc(&dg0, (size_t)M * Qdim * 2)); CHECK_CUDA(cudaMalloc(&dg1, (size_t)M * Qdim * 2)); CHECK_CUDA(cudaMalloc(&dg2, (size_t)M * Qdim * 2));
    CHECK_CUDA(cudaMalloc(&dgu0, (size_t)M * I_edge * 2)); CHECK_CUDA(cudaMalloc(&dgu1, (size_t)M * I_edge * 2));
    CHECK_CUDA(cudaMalloc(&dgu2, (size_t)M * I_edge * 2)); CHECK_CUDA(cudaMalloc(&dgu3, (size_t)M * I_edge * 2));
    CHECK_CUDA(cudaMalloc(&ddn0, (size_t)M * N_edge * 2)); CHECK_CUDA(cudaMalloc(&ddn1, (size_t)M * N_edge * 2)); CHECK_CUDA(cudaMalloc(&ddn2, (size_t)M * N_edge * 2));
    CHECK_CUDA(cudaMalloc(&dsk1_0, (size_t)M * N_edge * 2)); CHECK_CUDA(cudaMalloc(&dsk1_1, (size_t)M * N_edge * 2)); CHECK_CUDA(cudaMalloc(&dsk1_2, (size_t)M * N_edge * 2));
    CHECK_CUDA(cudaMalloc(&dfc_ref, (size_t)N_edge * 2)); CHECK_CUDA(cudaMalloc(&dfc_p1, (size_t)N_edge * 2)); CHECK_CUDA(cudaMalloc(&dfc_p2, (size_t)N_edge * 2));
    CHECK_CUDA(cudaMalloc(&dlm0, (size_t)M * V * 4)); CHECK_CUDA(cudaMalloc(&dlm1, (size_t)M * V * 4)); CHECK_CUDA(cudaMalloc(&dlm2, (size_t)M * V * 4));
    CHECK_CUDA(cudaMalloc(&d_sk_buf, 2u * 16u * 8192u * sizeof(float)));

    // 1a. qkvg: mode=0 vs mode=1 vs mode=2 across ALL FOUR outputs (dq, dk, dv, dg)
    ink::launch_mg_nvfp4_gemv_qkvg(dx, dwq_f, dwq_s, 0.25f, Qdim, dq0, dwk_f, dwk_s, 0.20f, KVdim, dk0,
                                   dwv_f, dwv_s, 0.30f, KVdim, dv0, dwgt_f, dwgt_s, 0.15f, Qdim, dg0, M, D, st, 0);
    ink::launch_mg_nvfp4_gemv_qkvg(dx, dwq_f, dwq_s, 0.25f, Qdim, dq1, dwk_f, dwk_s, 0.20f, KVdim, dk1,
                                   dwv_f, dwv_s, 0.30f, KVdim, dv1, dwgt_f, dwgt_s, 0.15f, Qdim, dg1, M, D, st, 1);
    ink::launch_mg_nvfp4_gemv_qkvg(dx, dwq_f, dwq_s, 0.25f, Qdim, dq2, dwk_f, dwk_s, 0.20f, KVdim, dk2,
                                   dwv_f, dwv_s, 0.30f, KVdim, dv2, dwgt_f, dwgt_s, 0.15f, Qdim, dg2, M, D, st, 2);

    // 1b. gate_up_swiglu: mode=0 vs mode=1 vs mode=2 (BN_WARPS=2, sh_A[1], vec scale) vs mode=3 (BN_WARPS=4, sh_A[1], vec scale)
    ink::launch_mg_nvfp4_gate_up_swiglu(dx, dwg_f, dwg_s, 0.25f, dwu_f, dwu_s, 0.25f, dgu0, M, I_edge, D, st, 0);
    ink::launch_mg_nvfp4_gate_up_swiglu(dx, dwg_f, dwg_s, 0.25f, dwu_f, dwu_s, 0.25f, dgu1, M, I_edge, D, st, 1);
    ink::launch_mg_nvfp4_gate_up_swiglu(dx, dwg_f, dwg_s, 0.25f, dwu_f, dwu_s, 0.25f, dgu2, M, I_edge, D, st, 2);
    ink::launch_mg_nvfp4_gate_up_swiglu(dx, dwg_f, dwg_s, 0.25f, dwu_f, dwu_s, 0.25f, dgu3, M, I_edge, D, st, 3);

    // 1c. bf16_tc_gemm SK=2 (mode=0 vs 1 vs 2 with BN_WARPS=3, N=520 % 24 != 0) and SK=1 (splitk_buf=nullptr)
    ink::launch_mg_nvfp4_bf16_tc_gemm(dx_sk, dwdn_f, dwdn_s, 0.25f, ddn0, M, N_edge, K_sk, st, d_sk_buf, 0);
    ink::launch_mg_nvfp4_bf16_tc_gemm(dx_sk, dwdn_f, dwdn_s, 0.25f, ddn1, M, N_edge, K_sk, st, d_sk_buf, 1);
    ink::launch_mg_nvfp4_bf16_tc_gemm(dx_sk, dwdn_f, dwdn_s, 0.25f, ddn2, M, N_edge, K_sk, st, d_sk_buf, 2);
    ink::launch_mg_nvfp4_bf16_tc_gemm(dx, dwsk1_f, dwsk1_s, 0.25f, dsk1_0, M, N_edge, D, st, nullptr, 0);
    ink::launch_mg_nvfp4_bf16_tc_gemm(dx, dwsk1_f, dwsk1_s, 0.25f, dsk1_1, M, N_edge, D, st, nullptr, 1);
    ink::launch_mg_nvfp4_bf16_tc_gemm(dx, dwsk1_f, dwsk1_s, 0.25f, dsk1_2, M, N_edge, D, st, nullptr, 2);

    // 1d. DF2 fc M=1 K=25600 (> 20480) fast-commit TC path vs T=1 GEMV reference
    ink::launch_mg_nvfp4_gemv(dx_fc, dwfc_f, dwfc_s, 0.25f, dfc_ref, 1, N_edge, K_fc, st);
    ink::launch_mg_nvfp4_bf16_tc_gemm(dx_fc, dwfc_f, dwfc_s, 0.25f, dfc_p1, 1, N_edge, K_fc, st, d_sk_buf, 1);
    ink::launch_mg_nvfp4_bf16_tc_gemm(dx_fc, dwfc_f, dwfc_s, 0.25f, dfc_p2, 1, N_edge, K_fc, st, d_sk_buf, 2);

    // 1e. lm_head_softcap: mode=0 vs 1 vs 2
    ink::launch_mg_nvfp4_lm_head_softcap(dx, dwlm_f, dwlm_s, 0.25f, 0.196116f, 20.0f, dlm0, M, V, D, st, 0);
    ink::launch_mg_nvfp4_lm_head_softcap(dx, dwlm_f, dwlm_s, 0.25f, 0.196116f, 20.0f, dlm1, M, V, D, st, 1);
    ink::launch_mg_nvfp4_lm_head_softcap(dx, dwlm_f, dwlm_s, 0.25f, 0.196116f, 20.0f, dlm2, M, V, D, st, 2);
    CHECK_CUDA(cudaStreamSynchronize(st));

    auto copy_bf16 = [](const __nv_bfloat16* d, size_t n) {
        std::vector<__nv_bfloat16> h(n);
        CHECK_CUDA(cudaMemcpy(h.data(), d, n * 2, cudaMemcpyDeviceToHost));
        return h;
    };
    auto copy_f32 = [](const float* d, size_t n) {
        std::vector<float> h(n);
        CHECK_CUDA(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost));
        return h;
    };

    auto hq0 = copy_bf16(dq0, (size_t)M * Qdim), hq1 = copy_bf16(dq1, (size_t)M * Qdim), hq2 = copy_bf16(dq2, (size_t)M * Qdim);
    auto hk0 = copy_bf16(dk0, (size_t)M * KVdim), hk1 = copy_bf16(dk1, (size_t)M * KVdim), hk2 = copy_bf16(dk2, (size_t)M * KVdim);
    auto hv0 = copy_bf16(dv0, (size_t)M * KVdim), hv1 = copy_bf16(dv1, (size_t)M * KVdim), hv2 = copy_bf16(dv2, (size_t)M * KVdim);
    auto hg0 = copy_bf16(dg0, (size_t)M * Qdim), hg1 = copy_bf16(dg1, (size_t)M * Qdim), hg2 = copy_bf16(dg2, (size_t)M * Qdim);
    REQUIRE(count_bf16_bit_diffs(hq0, hq1) == 0 && count_bf16_bit_diffs(hq0, hq2) == 0);
    REQUIRE(count_bf16_bit_diffs(hk0, hk1) == 0 && count_bf16_bit_diffs(hk0, hk2) == 0);
    REQUIRE(count_bf16_bit_diffs(hv0, hv1) == 0 && count_bf16_bit_diffs(hv0, hv2) == 0);
    REQUIRE(count_bf16_bit_diffs(hg0, hg1) == 0 && count_bf16_bit_diffs(hg0, hg2) == 0);

    // 1a-df2. DF2 kv_proj (Nq=0, Ng=0) mode=0 vs mode=2
    ink::launch_mg_nvfp4_gemv_qkvg(dx, nullptr, nullptr, 1.0f, 0, nullptr,
                                   dwk_f, dwk_s, 0.20f, KVdim, dk0,
                                   dwv_f, dwv_s, 0.30f, KVdim, dv0,
                                   nullptr, nullptr, 1.0f, 0, nullptr, M, D, st, 0);
    ink::launch_mg_nvfp4_gemv_qkvg(dx, nullptr, nullptr, 1.0f, 0, nullptr,
                                   dwk_f, dwk_s, 0.20f, KVdim, dk2,
                                   dwv_f, dwv_s, 0.30f, KVdim, dv2,
                                   nullptr, nullptr, 1.0f, 0, nullptr, M, D, st, 2);
    CHECK_CUDA(cudaStreamSynchronize(st));
    REQUIRE(count_bf16_bit_diffs(copy_bf16(dk0, (size_t)M * KVdim), copy_bf16(dk2, (size_t)M * KVdim)) == 0);
    REQUIRE(count_bf16_bit_diffs(copy_bf16(dv0, (size_t)M * KVdim), copy_bf16(dv2, (size_t)M * KVdim)) == 0);

    auto hgu0 = copy_bf16(dgu0, (size_t)M * I_edge), hgu1 = copy_bf16(dgu1, (size_t)M * I_edge);
    auto hgu2 = copy_bf16(dgu2, (size_t)M * I_edge), hgu3 = copy_bf16(dgu3, (size_t)M * I_edge);
    REQUIRE(count_bf16_bit_diffs(hgu0, hgu1) == 0);
    REQUIRE(count_bf16_bit_diffs(hgu0, hgu2) == 0);
    REQUIRE(count_bf16_bit_diffs(hgu0, hgu3) == 0);

    auto hdn0 = copy_bf16(ddn0, (size_t)M * N_edge), hdn1 = copy_bf16(ddn1, (size_t)M * N_edge), hdn2 = copy_bf16(ddn2, (size_t)M * N_edge);
    REQUIRE(count_bf16_bit_diffs(hdn0, hdn1) == 0 && count_bf16_bit_diffs(hdn0, hdn2) == 0);

    auto hsk1_0 = copy_bf16(dsk1_0, (size_t)M * N_edge), hsk1_1 = copy_bf16(dsk1_1, (size_t)M * N_edge), hsk1_2 = copy_bf16(dsk1_2, (size_t)M * N_edge);
    REQUIRE(count_bf16_bit_diffs(hsk1_0, hsk1_1) == 0 && count_bf16_bit_diffs(hsk1_0, hsk1_2) == 0);

    auto hfc_ref = copy_bf16(dfc_ref, N_edge), hfc_p1 = copy_bf16(dfc_p1, N_edge), hfc_p2 = copy_bf16(dfc_p2, N_edge);
    REQUIRE(count_bf16_bit_diffs(hfc_p1, hfc_p2) == 0);
    float ma_fc = 0.0f;
    const double cos_fc = bf16_cosine_sim(hfc_ref, hfc_p2, &ma_fc);
    REQUIRE(cos_fc > 0.99999);

    auto hlm0 = copy_f32(dlm0, (size_t)M * V), hlm1 = copy_f32(dlm1, (size_t)M * V), hlm2 = copy_f32(dlm2, (size_t)M * V);
    REQUIRE(count_f32_bit_diffs(hlm0, hlm1) == 0 && count_f32_bit_diffs(hlm0, hlm2) == 0);

    printf("[PASS] COAL256_PIPE modes {1,2,3}: 0 bit_diff across qkvg(q/k/v/g + kv_proj), gate_up_swiglu(1/2/3), "
           "bf16_tc_gemm(SK=2 & SK=1, N%%24!=0), lm_head; M=1 K=25600 TC vs GEMV cos=%.7f (p1==p2 0 bit_diff)\n", cos_fc);

    cudaFree(dx); cudaFree(dx_sk); cudaFree(dx_fc);
    cudaFree(dwq_f); cudaFree(dwq_s); cudaFree(dwk_f); cudaFree(dwk_s); cudaFree(dwv_f); cudaFree(dwv_s);
    cudaFree(dwgt_f); cudaFree(dwgt_s);
    cudaFree(dwg_f); cudaFree(dwg_s); cudaFree(dwu_f); cudaFree(dwu_s);
    cudaFree(dwdn_f); cudaFree(dwdn_s); cudaFree(dwsk1_f); cudaFree(dwsk1_s);
    cudaFree(dwfc_f); cudaFree(dwfc_s); cudaFree(dwlm_f); cudaFree(dwlm_s);
    cudaFree(dq0); cudaFree(dq1); cudaFree(dq2); cudaFree(dk0); cudaFree(dk1); cudaFree(dk2);
    cudaFree(dv0); cudaFree(dv1); cudaFree(dv2); cudaFree(dg0); cudaFree(dg1); cudaFree(dg2);
    cudaFree(dgu0); cudaFree(dgu1); cudaFree(dgu2); cudaFree(dgu3);
    cudaFree(ddn0); cudaFree(ddn1); cudaFree(ddn2);
    cudaFree(dsk1_0); cudaFree(dsk1_1); cudaFree(dsk1_2);
    cudaFree(dfc_ref); cudaFree(dfc_p1); cudaFree(dfc_p2);
    cudaFree(dlm0); cudaFree(dlm1); cudaFree(dlm2); cudaFree(d_sk_buf);
}

void test_splitk_tc_attn(cudaStream_t st, std::mt19937& rng) {
    // Target verify Split-K TC: Full attention AND SWA (sliding_window=2048 + ring wrap)
    const int T = 16, Hq = 32, Hkv = 2, HD = 128, kv_cap = 2048, start_pos = 1024;
    auto hq = rand_bf16((size_t)T * Hq * HD, rng, 0.25f);
    auto hg = rand_bf16((size_t)T * Hq * HD, rng, 0.25f);
    auto hkc = rand_bf16((size_t)kv_cap * Hkv * HD, rng, 0.25f);
    auto hvc = rand_bf16((size_t)kv_cap * Hkv * HD, rng, 0.25f);

    auto* dq = dev_alloc_copy(hq);
    auto* dg = dev_alloc_copy(hg);
    auto* dkc = dev_alloc_copy(hkc);
    auto* dvc = dev_alloc_copy(hvc);
    __nv_bfloat16 *dout_ref, *dout_s4, *dout_s32;
    CHECK_CUDA(cudaMalloc(&dout_ref, hq.size() * 2));
    CHECK_CUDA(cudaMalloc(&dout_s4, hq.size() * 2));
    CHECK_CUDA(cudaMalloc(&dout_s32, hq.size() * 2));
    int32_t* d_pos = nullptr;
    CHECK_CUDA(cudaMalloc(&d_pos, sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(d_pos, &start_pos, sizeof(int32_t), cudaMemcpyHostToDevice));

    ink::MuseGlimmerCudaAttnSplitkScratch sk{};
    sk.max_rows = 16; sk.max_Hq = Hq; sk.max_splits = 32;
    const size_t ml_elems = (size_t)sk.max_rows * sk.max_Hq * sk.max_splits;
    CHECK_CUDA(cudaMalloc(&sk.m, ml_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&sk.l, ml_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&sk.o, ml_elems * HD * sizeof(float)));

    ink::launch_mg_attn_gated(dq, dg, dkc, dvc, dout_ref, d_pos, start_pos, T, Hq, Hkv, HD, kv_cap, 0, st, &sk, 0);
    ink::launch_mg_attn_gated_verify_splitk_tc(dq, dg, dkc, dvc, dout_s4, &sk, d_pos, start_pos, T, Hq, Hkv, HD, kv_cap, 0, 4, st);
    ink::launch_mg_attn_gated_verify_splitk_tc(dq, dg, dkc, dvc, dout_s32, &sk, d_pos, start_pos, T, Hq, Hkv, HD, kv_cap, 0, 32, st);
    CHECK_CUDA(cudaStreamSynchronize(st));

    std::vector<__nv_bfloat16> href(hq.size()), hs4(hq.size()), hs32(hq.size());
    CHECK_CUDA(cudaMemcpy(href.data(), dout_ref, href.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hs4.data(), dout_s4, hs4.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hs32.data(), dout_s32, hs32.size() * 2, cudaMemcpyDeviceToHost));

    const size_t diffs_s4 = count_bf16_bit_diffs(href, hs4);
    float ma32 = 0.0f;
    const double cos32 = bf16_cosine_sim(href, hs32, &ma32);
    REQUIRE(diffs_s4 == 0);
    REQUIRE(cos32 > 0.99999 && ma32 < 2e-2f);

    // SWA sliding_window=2048 + ring wrap (start_pos=2500 > kv_cap=2048)
    const int swa_pos = 2500;
    CHECK_CUDA(cudaMemcpy(d_pos, &swa_pos, sizeof(int32_t), cudaMemcpyHostToDevice));
    ink::launch_mg_attn_gated(dq, dg, dkc, dvc, dout_ref, d_pos, swa_pos, T, Hq, Hkv, HD, kv_cap, 2048, st, &sk, 0);
    ink::launch_mg_attn_gated_verify_splitk_tc(dq, dg, dkc, dvc, dout_s4, &sk, d_pos, swa_pos, T, Hq, Hkv, HD, kv_cap, 2048, 4, st);
    ink::launch_mg_attn_gated_verify_splitk_tc(dq, dg, dkc, dvc, dout_s32, &sk, d_pos, swa_pos, T, Hq, Hkv, HD, kv_cap, 2048, 32, st);
    CHECK_CUDA(cudaStreamSynchronize(st));
    CHECK_CUDA(cudaMemcpy(href.data(), dout_ref, href.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hs4.data(), dout_s4, hs4.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hs32.data(), dout_s32, hs32.size() * 2, cudaMemcpyDeviceToHost));
    const size_t swa_diffs_s4 = count_bf16_bit_diffs(href, hs4);
    float swa_ma32 = 0.0f;
    const double swa_cos32 = bf16_cosine_sim(href, hs32, &swa_ma32);
    REQUIRE(swa_diffs_s4 == 0);
    REQUIRE(swa_cos32 > 0.99999 && swa_ma32 < 2e-2f);
    printf("[PASS] VERIFY_SPLITK_TC: Full(S=4 bit_diff=%zu, S=32 cos=%.7f), SWA+wrap(S=4 bit_diff=%zu, S=32 cos=%.7f)\n",
           diffs_s4, cos32, swa_diffs_s4, swa_cos32);

    // DF2 GQA-4 Split-K BF16 TC block_attn (both SWA win=2048 and Full win=0)
    const int B = 16, n_heads = 32, n_kv = 8, cap = 2048, win = 2048, anchor = 1024;
    auto hdq = rand_bf16((size_t)B * n_heads * HD, rng, 0.25f);
    auto hdk = rand_bf16((size_t)B * n_kv * HD, rng, 0.25f);
    auto hdv = rand_bf16((size_t)B * n_kv * HD, rng, 0.25f);
    auto hdkc = rand_bf16((size_t)cap * n_kv * HD, rng, 0.25f);
    auto hdvc = rand_bf16((size_t)cap * n_kv * HD, rng, 0.25f);
    auto* df_q = dev_alloc_copy(hdq);
    auto* df_k = dev_alloc_copy(hdk);
    auto* df_v = dev_alloc_copy(hdv);
    auto* df_kc = dev_alloc_copy(hdkc);
    auto* df_vc = dev_alloc_copy(hdvc);
    __nv_bfloat16 *df_o_ref, *df_o_tc;
    float *df_part_o, *df_part_ml;
    int32_t* d_ap = nullptr;
    CHECK_CUDA(cudaMalloc(&df_o_ref, hdq.size() * 2));
    CHECK_CUDA(cudaMalloc(&df_o_tc, hdq.size() * 2));
    CHECK_CUDA(cudaMalloc(&df_part_o, (size_t)B * n_heads * 16u * HD * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&df_part_ml, (size_t)B * n_heads * 16u * 2u * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ap, sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(d_ap, &anchor, sizeof(int32_t), cudaMemcpyHostToDevice));

    ink::launch_dflash2_block_attn(df_q, df_k, df_v, df_kc, df_vc, df_o_ref, 0, d_ap, B, cap, win, n_heads, n_kv, HD, st);
    ink::launch_mg_df2_block_attn_splitk_tc(df_q, df_k, df_v, df_kc, df_vc, df_part_o, df_part_ml, df_o_tc, d_ap, B, cap, win, n_heads, n_kv, HD, st);
    CHECK_CUDA(cudaStreamSynchronize(st));

    std::vector<__nv_bfloat16> h_df_ref(hdq.size()), h_df_tc(hdq.size());
    CHECK_CUDA(cudaMemcpy(h_df_ref.data(), df_o_ref, h_df_ref.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_df_tc.data(), df_o_tc, h_df_tc.size() * 2, cudaMemcpyDeviceToHost));
    float ma_df = 0.0f;
    const double cos_df = bf16_cosine_sim(h_df_ref, h_df_tc, &ma_df);
    REQUIRE(cos_df > 0.9999 && ma_df < 2e-2f);

    ink::dflash2_cuda::launch_block_attn(df_q, df_k, df_v, df_kc, df_vc, df_o_ref, d_ap, B, cap, 0, n_heads, n_kv, HD, st);
    ink::launch_mg_df2_block_attn_splitk_tc(df_q, df_k, df_v, df_kc, df_vc, df_part_o, df_part_ml, df_o_tc, d_ap, B, cap, 0, n_heads, n_kv, HD, st);
    CHECK_CUDA(cudaStreamSynchronize(st));
    CHECK_CUDA(cudaMemcpy(h_df_ref.data(), df_o_ref, h_df_ref.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_df_tc.data(), df_o_tc, h_df_tc.size() * 2, cudaMemcpyDeviceToHost));
    float ma_df_full = 0.0f;
    const double cos_df_full = bf16_cosine_sim(h_df_ref, h_df_tc, &ma_df_full);
    REQUIRE(cos_df_full > 0.9999 && ma_df_full < 2e-2f);
    printf("[PASS] DF2_TC_ATTN: GQA-4 B=16 SWA cos=%.7f max_abs=%.5f, Full(win=0) cos=%.7f max_abs=%.5f\n",
           cos_df, ma_df, cos_df_full, ma_df_full);

    cudaFree(dq); cudaFree(dg); cudaFree(dkc); cudaFree(dvc);
    cudaFree(dout_ref); cudaFree(dout_s4); cudaFree(dout_s32); cudaFree(d_pos);
    cudaFree(sk.m); cudaFree(sk.l); cudaFree(sk.o);
    cudaFree(df_q); cudaFree(df_k); cudaFree(df_v); cudaFree(df_kc); cudaFree(df_vc);
    cudaFree(df_o_ref); cudaFree(df_o_tc); cudaFree(df_part_o); cudaFree(df_part_ml); cudaFree(d_ap);
}

void test_df2_splitv_topk16_and_select_par(cudaStream_t st, std::mt19937& rng) {
    const int M = 15;
    const int V = 202048;
    std::uniform_real_distribution<float> dist(-15.0f, 15.0f);
    std::vector<float> hlog((size_t)M * V);
    for (auto& v : hlog) v = dist(rng);
    // Inject deliberate ties to verify lowest-index tie-breaking bit-exactness
    for (int m = 0; m < M; ++m) {
        hlog[(size_t)m * V + 17] = 19.5f;
        hlog[(size_t)m * V + 123456] = 19.5f;
        hlog[(size_t)m * V + 201999] = 19.5f;
    }

    auto* dlog = dev_alloc_copy(hlog);
    float *dtv0, *dtv1, *d_pv;
    int32_t *dti0, *dti1, *d_pi;
    CHECK_CUDA(cudaMalloc(&dtv0, (size_t)M * 16 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dtv1, (size_t)M * 16 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dti0, (size_t)M * 16 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&dti1, (size_t)M * 16 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pv, (size_t)M * 12 * 16 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pi, (size_t)M * 12 * 16 * sizeof(int32_t)));

    // 1. Null draft_to_target (launch_dflash2_topk16 mutates dlog in-place, run non-mutating splitv first)
    ink::launch_mg_topk16_splitv_f32(dlog, dtv1, dti1, nullptr, d_pv, d_pi, M, V, st);
    ink::launch_dflash2_topk16(dlog, dtv0, dti0, nullptr, M, V, st);
    CHECK_CUDA(cudaStreamSynchronize(st));

    std::vector<float> htv0(M * 16), htv1(M * 16);
    std::vector<int32_t> hti0(M * 16), hti1(M * 16);
    CHECK_CUDA(cudaMemcpy(htv0.data(), dtv0, htv0.size() * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(htv1.data(), dtv1, htv1.size() * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hti0.data(), dti0, hti0.size() * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hti1.data(), dti1, hti1.size() * 4, cudaMemcpyDeviceToHost));
    REQUIRE(count_f32_bit_diffs(htv0, htv1) == 0);
    REQUIRE(hti0 == hti1);

    // 2. Non-null draft_to_target (pruned hot vocab V_hot=65536)
    const int V_hot = 65536;
    std::vector<float> hlog_hot((size_t)M * V_hot);
    for (auto& v : hlog_hot) v = dist(rng);
    for (int m = 0; m < M; ++m) {
        hlog_hot[(size_t)m * V_hot + 11] = 20.25f;
        hlog_hot[(size_t)m * V_hot + 44444] = 20.25f;
    }
    std::vector<int32_t> h_d2t(V_hot);
    for (int i = 0; i < V_hot; ++i) h_d2t[i] = (i * 3 + 7) % V;
    auto* dlog_hot = dev_alloc_copy(hlog_hot);
    auto* d_d2t = dev_alloc_copy(h_d2t);
    ink::launch_mg_topk16_splitv_f32(dlog_hot, dtv1, dti1, d_d2t, d_pv, d_pi, M, V_hot, st);
    ink::launch_dflash2_topk16(dlog_hot, dtv0, dti0, d_d2t, M, V_hot, st);
    CHECK_CUDA(cudaStreamSynchronize(st));
    CHECK_CUDA(cudaMemcpy(htv0.data(), dtv0, htv0.size() * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(htv1.data(), dtv1, htv1.size() * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hti0.data(), dti0, hti0.size() * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hti1.data(), dti1, hti1.size() * 4, cudaMemcpyDeviceToHost));
    REQUIRE(count_f32_bit_diffs(htv0, htv1) == 0);
    REQUIRE(hti0 == hti1);
    REQUIRE(hti1[0] == h_d2t[11]); // lowest draft index wins tie and maps via draft_to_target
    printf("[PASS] DF2_SPLITV_TOPK16: null & non-null draft_to_target -> 0 bit_diff\n");

    // Parallel select_path bit-exactness
    const int rank = 256, cb_v = 256;
    std::vector<int32_t> h_cids(M * 16);
    for (int i = 0; i < M * 16; ++i) h_cids[i] = i % cb_v;
    auto h_hsel = rand_bf16((size_t)M * rank, rng, 0.5f);
    auto h_pcb = rand_bf16((size_t)cb_v * rank, rng, 0.5f);
    auto h_scb = rand_bf16((size_t)cb_v * rank, rng, 0.5f);
    int32_t h_anc = 7;
    auto* d_anc = dev_alloc_copy(std::vector<int32_t>{h_anc});
    auto* d_cids = dev_alloc_copy(h_cids);
    auto* d_hsel = dev_alloc_copy(h_hsel);
    auto* d_pcb = dev_alloc_copy(h_pcb);
    auto* d_scb = dev_alloc_copy(h_scb);
    int32_t *d_out0, *d_out1;
    CHECK_CUDA(cudaMalloc(&d_out0, (size_t)M * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_out1, (size_t)M * sizeof(int32_t)));

    ink::launch_dflash2_select_path(d_anc, dtv0, d_cids, d_hsel, d_pcb, d_scb, d_out0, M, rank, st, nullptr, nullptr, false);
    ink::launch_dflash2_select_path(d_anc, dtv0, d_cids, d_hsel, d_pcb, d_scb, d_out1, M, rank, st, nullptr, nullptr, true);
    CHECK_CUDA(cudaStreamSynchronize(st));
    std::vector<int32_t> ho0(M), ho1(M);
    CHECK_CUDA(cudaMemcpy(ho0.data(), d_out0, M * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ho1.data(), d_out1, M * 4, cudaMemcpyDeviceToHost));
    REQUIRE(ho0 == ho1);
    printf("[PASS] DF2_SELECT_PAR: M=%d rank=%d -> 0 bit_diff\n", M, rank);

    cudaFree(dlog); cudaFree(dlog_hot); cudaFree(d_d2t);
    cudaFree(dtv0); cudaFree(dtv1); cudaFree(dti0); cudaFree(dti1); cudaFree(d_pv); cudaFree(d_pi);
    cudaFree(d_anc); cudaFree(d_cids); cudaFree(d_hsel); cudaFree(d_pcb); cudaFree(d_scb); cudaFree(d_out0); cudaFree(d_out1);
}

void test_t1_exact_and_verify_argmax(cudaStream_t st, std::mt19937& rng) {
    // T=1 GEMV_FAST bit-exactness across linear, gate_up_swiglu, qkvg, and lm_head
    const int D = 6656, I = 19968, Qdim = 4096, KVdim = 256, V_lm = 8192, V = 202048;
    auto hx = rand_bf16(D, rng);
    std::vector<uint8_t> wg_f, wg_s, wu_f, wu_s, wq_f, wq_s, wk_f, wk_s, wv_f, wv_s, wgt_f, wgt_s, wlm_f, wlm_s;
    rand_nvfp4(I, D, rng, wg_f, wg_s);
    rand_nvfp4(I, D, rng, wu_f, wu_s);
    rand_nvfp4(Qdim, D, rng, wq_f, wq_s);
    rand_nvfp4(KVdim, D, rng, wk_f, wk_s);
    rand_nvfp4(KVdim, D, rng, wv_f, wv_s);
    rand_nvfp4(Qdim, D, rng, wgt_f, wgt_s);
    rand_nvfp4(V_lm, D, rng, wlm_f, wlm_s);

    auto* dx = dev_alloc_copy(hx);
    auto* dwg_f = dev_alloc_copy(wg_f); auto* dwg_s = dev_alloc_copy(wg_s);
    auto* dwu_f = dev_alloc_copy(wu_f); auto* dwu_s = dev_alloc_copy(wu_s);
    auto* dwq_f = dev_alloc_copy(wq_f); auto* dwq_s = dev_alloc_copy(wq_s);
    auto* dwk_f = dev_alloc_copy(wk_f); auto* dwk_s = dev_alloc_copy(wk_s);
    auto* dwv_f = dev_alloc_copy(wv_f); auto* dwv_s = dev_alloc_copy(wv_s);
    auto* dwgt_f = dev_alloc_copy(wgt_f); auto* dwgt_s = dev_alloc_copy(wgt_s);
    auto* dwlm_f = dev_alloc_copy(wlm_f); auto* dwlm_s = dev_alloc_copy(wlm_s);

    __nv_bfloat16 *dy0, *dy1, *dq0, *dq1, *dk0, *dk1, *dv0, *dv1, *dg0, *dg1;
    float *dlm0, *dlm1;
    CHECK_CUDA(cudaMalloc(&dy0, (size_t)I * 2)); CHECK_CUDA(cudaMalloc(&dy1, (size_t)I * 2));
    CHECK_CUDA(cudaMalloc(&dq0, (size_t)Qdim * 2)); CHECK_CUDA(cudaMalloc(&dq1, (size_t)Qdim * 2));
    CHECK_CUDA(cudaMalloc(&dk0, (size_t)KVdim * 2)); CHECK_CUDA(cudaMalloc(&dk1, (size_t)KVdim * 2));
    CHECK_CUDA(cudaMalloc(&dv0, (size_t)KVdim * 2)); CHECK_CUDA(cudaMalloc(&dv1, (size_t)KVdim * 2));
    CHECK_CUDA(cudaMalloc(&dg0, (size_t)Qdim * 2)); CHECK_CUDA(cudaMalloc(&dg1, (size_t)Qdim * 2));
    CHECK_CUDA(cudaMalloc(&dlm0, (size_t)V_lm * 4)); CHECK_CUDA(cudaMalloc(&dlm1, (size_t)V_lm * 4));

    // T=1 linear
    ink::launch_mg_nvfp4_gemv(dx, dwg_f, dwg_s, 0.25f, dy0, 1, I, D, st, 0, 188);
    ink::launch_mg_nvfp4_gemv(dx, dwg_f, dwg_s, 0.25f, dy1, 1, I, D, st, 1, 188);
    CHECK_CUDA(cudaStreamSynchronize(st));
    std::vector<__nv_bfloat16> hy0(I), hy1(I);
    CHECK_CUDA(cudaMemcpy(hy0.data(), dy0, I * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hy1.data(), dy1, I * 2, cudaMemcpyDeviceToHost));
    REQUIRE(count_bf16_bit_diffs(hy0, hy1) == 0);

    // T=1 gate_up_swiglu
    ink::launch_mg_nvfp4_gate_up_swiglu(dx, dwg_f, dwg_s, 0.25f, dwu_f, dwu_s, 0.25f, dy0, 1, I, D, st, 0, 0, 188);
    ink::launch_mg_nvfp4_gate_up_swiglu(dx, dwg_f, dwg_s, 0.25f, dwu_f, dwu_s, 0.25f, dy1, 1, I, D, st, 0, 1, 188);
    CHECK_CUDA(cudaStreamSynchronize(st));
    CHECK_CUDA(cudaMemcpy(hy0.data(), dy0, I * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hy1.data(), dy1, I * 2, cudaMemcpyDeviceToHost));
    REQUIRE(count_bf16_bit_diffs(hy0, hy1) == 0);

    // T=1 qkvg (all 4 outputs q, k, v, gate)
    ink::launch_mg_nvfp4_gemv_qkvg(dx, dwq_f, dwq_s, 0.25f, Qdim, dq0, dwk_f, dwk_s, 0.20f, KVdim, dk0,
                                   dwv_f, dwv_s, 0.30f, KVdim, dv0, dwgt_f, dwgt_s, 0.15f, Qdim, dg0, 1, D, st, 0, 0, 188);
    ink::launch_mg_nvfp4_gemv_qkvg(dx, dwq_f, dwq_s, 0.25f, Qdim, dq1, dwk_f, dwk_s, 0.20f, KVdim, dk1,
                                   dwv_f, dwv_s, 0.30f, KVdim, dv1, dwgt_f, dwgt_s, 0.15f, Qdim, dg1, 1, D, st, 0, 1, 188);
    // T=1 lm_head
    ink::launch_mg_nvfp4_lm_head_softcap(dx, dwlm_f, dwlm_s, 0.25f, 0.196116f, 20.0f, dlm0, 1, V_lm, D, st, 0, 0, 188);
    ink::launch_mg_nvfp4_lm_head_softcap(dx, dwlm_f, dwlm_s, 0.25f, 0.196116f, 20.0f, dlm1, 1, V_lm, D, st, 0, 1, 188);
    CHECK_CUDA(cudaStreamSynchronize(st));

    std::vector<__nv_bfloat16> hq0(Qdim), hq1(Qdim), hk0(KVdim), hk1(KVdim), hv0(KVdim), hv1(KVdim), hgt0(Qdim), hgt1(Qdim);
    std::vector<float> hlm0(V_lm), hlm1(V_lm);
    CHECK_CUDA(cudaMemcpy(hq0.data(), dq0, Qdim * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hq1.data(), dq1, Qdim * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hk0.data(), dk0, KVdim * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hk1.data(), dk1, KVdim * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hv0.data(), dv0, KVdim * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hv1.data(), dv1, KVdim * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hgt0.data(), dg0, Qdim * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hgt1.data(), dg1, Qdim * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hlm0.data(), dlm0, V_lm * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hlm1.data(), dlm1, V_lm * 4, cudaMemcpyDeviceToHost));
    REQUIRE(count_bf16_bit_diffs(hq0, hq1) == 0);
    REQUIRE(count_bf16_bit_diffs(hk0, hk1) == 0);
    REQUIRE(count_bf16_bit_diffs(hv0, hv1) == 0);
    REQUIRE(count_bf16_bit_diffs(hgt0, hgt1) == 0);
    REQUIRE(count_f32_bit_diffs(hlm0, hlm1) == 0);

    // T=1 ATTN_FAST=1 (0 bit_diff) and ATTN_FAST=2 SWA (tight parity)
    const int Hq = 32, Hkv = 2, HD = 128, kv_cap = 2048, pos = 1500;
    auto hq = rand_bf16((size_t)Hq * HD, rng, 0.25f);
    auto hg = rand_bf16((size_t)Hq * HD, rng, 0.25f);
    auto hkc = rand_bf16((size_t)kv_cap * Hkv * HD, rng, 0.25f);
    auto hvc = rand_bf16((size_t)kv_cap * Hkv * HD, rng, 0.25f);
    auto* dq = dev_alloc_copy(hq); auto* dg = dev_alloc_copy(hg);
    auto* dkc = dev_alloc_copy(hkc); auto* dvc = dev_alloc_copy(hvc);
    __nv_bfloat16 *do0, *do1, *do2;
    CHECK_CUDA(cudaMalloc(&do0, hq.size() * 2));
    CHECK_CUDA(cudaMalloc(&do1, hq.size() * 2));
    CHECK_CUDA(cudaMalloc(&do2, hq.size() * 2));
    ink::MuseGlimmerCudaAttnSplitkScratch sk{};
    sk.max_rows = 16; sk.max_Hq = Hq; sk.max_splits = 32;
    const size_t ml_elems = (size_t)sk.max_rows * sk.max_Hq * sk.max_splits;
    CHECK_CUDA(cudaMalloc(&sk.m, ml_elems * 4));
    CHECK_CUDA(cudaMalloc(&sk.l, ml_elems * 4));
    CHECK_CUDA(cudaMalloc(&sk.o, ml_elems * HD * 4));

    ink::launch_mg_attn_gated(dq, dg, dkc, dvc, do0, nullptr, pos, 1, Hq, Hkv, HD, kv_cap, 2048, st, &sk, 0);
    ink::launch_mg_attn_gated(dq, dg, dkc, dvc, do1, nullptr, pos, 1, Hq, Hkv, HD, kv_cap, 2048, st, &sk, 1);
    ink::launch_mg_attn_gated(dq, dg, dkc, dvc, do2, nullptr, pos, 1, Hq, Hkv, HD, kv_cap, 2048, st, &sk, 2);
    CHECK_CUDA(cudaStreamSynchronize(st));
    std::vector<__nv_bfloat16> ho0(hq.size()), ho1(hq.size()), ho2(hq.size());
    CHECK_CUDA(cudaMemcpy(ho0.data(), do0, ho0.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ho1.data(), do1, ho1.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ho2.data(), do2, ho2.size() * 2, cudaMemcpyDeviceToHost));
    REQUIRE(count_bf16_bit_diffs(ho0, ho1) == 0);
    float ma_swa = 0.0f;
    const double cos_swa = bf16_cosine_sim(ho0, ho2, &ma_swa);
    REQUIRE(cos_swa > 0.99999 && ma_swa < 2e-2f);

    // T=1 ARGMAX_PAR + Verify B=16 ARGMAX_PAR
    const int B = 16;
    std::uniform_real_distribution<float> ldist(-10.0f, 10.0f);
    std::vector<float> hlog((size_t)B * V);
    for (auto& v : hlog) v = ldist(rng);
    for (int b = 0; b < B; ++b) {
        hlog[(size_t)b * V + 1000 + b * 7] = 25.0f;
        hlog[(size_t)b * V + 150000 + b * 7] = 25.0f; // tie: lower index MUST win
    }
    auto* dlog = dev_alloc_copy(hlog);
    float *dp_t1_v, *dp_b_v;
    int32_t *dp_t1_i, *dp_b_i, *did0, *did1;
    CHECK_CUDA(cudaMalloc(&dp_t1_v, ink::kMgT1ArgmaxSplits * 4));
    CHECK_CUDA(cudaMalloc(&dp_t1_i, ink::kMgT1ArgmaxSplits * 4));
    CHECK_CUDA(cudaMalloc(&dp_b_v, (size_t)B * ink::kMgVerifyArgmaxSplits * 4));
    CHECK_CUDA(cudaMalloc(&dp_b_i, (size_t)B * ink::kMgVerifyArgmaxSplits * 4));
    CHECK_CUDA(cudaMalloc(&did0, (size_t)B * 4));
    CHECK_CUDA(cudaMalloc(&did1, (size_t)B * 4));

    ink::launch_mg_argmax_f32(dlog, 1, V, did0, st);
    ink::launch_mg_argmax_f32_t1_par(dlog, V, dp_t1_v, dp_t1_i, did1, st);
    CHECK_CUDA(cudaStreamSynchronize(st));
    int32_t t1_id0 = -1, t1_id1 = -2;
    CHECK_CUDA(cudaMemcpy(&t1_id0, did0, 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&t1_id1, did1, 4, cudaMemcpyDeviceToHost));
    REQUIRE(t1_id0 == 1000 && t1_id1 == 1000);

    ink::launch_mg_argmax_f32(dlog, B, V, did0, st);
    ink::launch_mg_argmax_f32_batch_par(dlog, B, V, dp_b_v, dp_b_i, did1, st);
    CHECK_CUDA(cudaStreamSynchronize(st));
    std::vector<int32_t> hb0(B), hb1(B);
    CHECK_CUDA(cudaMemcpy(hb0.data(), did0, B * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hb1.data(), did1, B * 4, cudaMemcpyDeviceToHost));
    REQUIRE(hb0 == hb1);
    for (int b = 0; b < B; ++b) REQUIRE(hb1[b] == 1000 + b * 7);
    printf("[PASS] T1_EXACT + VERIFY_ARGMAX_PAR: GEMV_FAST(lin/gu/qkvg/lm_head)=0 bit_diff, ATTN_FAST=1 0 bit_diff, "
           "ATTN_FAST=2 cos=%.7f, T1/Verify ARGMAX_PAR=0 bit_diff\n", cos_swa);

    cudaFree(dx); cudaFree(dwg_f); cudaFree(dwg_s); cudaFree(dwu_f); cudaFree(dwu_s);
    cudaFree(dwq_f); cudaFree(dwq_s); cudaFree(dwk_f); cudaFree(dwk_s); cudaFree(dwv_f); cudaFree(dwv_s);
    cudaFree(dwgt_f); cudaFree(dwgt_s); cudaFree(dwlm_f); cudaFree(dwlm_s);
    cudaFree(dy0); cudaFree(dy1); cudaFree(dq0); cudaFree(dq1); cudaFree(dk0); cudaFree(dk1);
    cudaFree(dv0); cudaFree(dv1); cudaFree(dg0); cudaFree(dg1); cudaFree(dlm0); cudaFree(dlm1);
    cudaFree(dq); cudaFree(dg); cudaFree(dkc); cudaFree(dvc); cudaFree(do0); cudaFree(do1); cudaFree(do2);
    cudaFree(sk.m); cudaFree(sk.l); cudaFree(sk.o);
    cudaFree(dlog); cudaFree(dp_t1_v); cudaFree(dp_t1_i); cudaFree(dp_b_v); cudaFree(dp_b_i); cudaFree(did0); cudaFree(did1);
}

void test_df2_fast_commit_devpos_graph(cudaStream_t st, std::mt19937& rng) {
    // Verify launch_head_norm_rope(d_start_pos) + launch_store_ring_kv_devpos inside a CUDA Graph
    // replayed across two different start positions (including ring-buffer wraparound) produces 0 bit_diff
    // vs the eager host-pos path.
    const int T = 7, Hkv = 8, HD = 128, kv_dim = Hkv * HD, cap = 64;
    auto hk_in = rand_bf16((size_t)T * kv_dim, rng, 0.5f);
    auto hv_in = rand_bf16((size_t)T * kv_dim, rng, 0.5f);
    auto hk_norm = rand_bf16(HD, rng, 1.0f);

    auto* d_knorm = dev_alloc_copy(hk_norm);
    auto* d_vin = dev_alloc_copy(hv_in);
    __nv_bfloat16 *d_k_eager, *d_k_graph, *d_kc_eager, *d_vc_eager, *d_kc_graph, *d_vc_graph;
    CHECK_CUDA(cudaMalloc(&d_k_eager, hk_in.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_k_graph, hk_in.size() * 2));
    const size_t cache_bytes = (size_t)cap * (size_t)kv_dim * 2;
    CHECK_CUDA(cudaMalloc(&d_kc_eager, cache_bytes));
    CHECK_CUDA(cudaMalloc(&d_vc_eager, cache_bytes));
    CHECK_CUDA(cudaMalloc(&d_kc_graph, cache_bytes));
    CHECK_CUDA(cudaMalloc(&d_vc_graph, cache_bytes));
    CHECK_CUDA(cudaMemsetAsync(d_kc_eager, 0, cache_bytes, st));
    CHECK_CUDA(cudaMemsetAsync(d_vc_eager, 0, cache_bytes, st));
    CHECK_CUDA(cudaMemsetAsync(d_kc_graph, 0, cache_bytes, st));
    CHECK_CUDA(cudaMemsetAsync(d_vc_graph, 0, cache_bytes, st));

    int32_t* d_cpos = nullptr;
    int32_t* h_cpos_pin = nullptr;
    CHECK_CUDA(cudaMalloc(&d_cpos, sizeof(int32_t)));
    CHECK_CUDA(cudaHostAlloc(&h_cpos_pin, sizeof(int32_t), cudaHostAllocDefault));

    // Capture commit tail graph using device-side d_cpos (NO host start_pos baked into graph!)
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
    ink::dflash2_cuda::launch_head_norm_rope(
        d_k_graph, d_knorm, T, Hkv, HD, 0, d_cpos, 500000.0f, 1e-5f, 1, st);
    ink::dflash2_cuda::launch_store_ring_kv_devpos(
        d_k_graph, d_vin, d_kc_graph, d_vc_graph, T, d_cpos, cap, kv_dim, st);
    CHECK_CUDA(cudaStreamEndCapture(st, &graph));
    REQUIRE(graph != nullptr);
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CHECK_CUDA(cudaGraphDestroy(graph));

    // Replay at TWO distinct start positions: pos=13 (no wrap) and pos=61 (wraps past cap=64!)
    const int test_positions[2] = {13, 61};
    for (int sp : test_positions) {
        CHECK_CUDA(cudaMemcpyAsync(d_k_eager, hk_in.data(), hk_in.size() * 2, cudaMemcpyHostToDevice, st));
        ink::dflash2_cuda::launch_head_norm_rope(
            d_k_eager, d_knorm, T, Hkv, HD, sp, nullptr, 500000.0f, 1e-5f, 1, st);
        ink::dflash2_cuda::launch_store_ring_kv(
            d_k_eager, d_vin, d_kc_eager, d_vc_eager, T, sp, cap, kv_dim, st);

        CHECK_CUDA(cudaMemcpyAsync(d_k_graph, hk_in.data(), hk_in.size() * 2, cudaMemcpyHostToDevice, st));
        *h_cpos_pin = sp;
        CHECK_CUDA(cudaMemcpyAsync(d_cpos, h_cpos_pin, sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaGraphLaunch(exec, st));
        CHECK_CUDA(cudaStreamSynchronize(st));

        std::vector<__nv_bfloat16> hkc0(cap * kv_dim), hkc1(cap * kv_dim), hvc0(cap * kv_dim), hvc1(cap * kv_dim);
        CHECK_CUDA(cudaMemcpy(hkc0.data(), d_kc_eager, cache_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hkc1.data(), d_kc_graph, cache_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hvc0.data(), d_vc_eager, cache_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hvc1.data(), d_vc_graph, cache_bytes, cudaMemcpyDeviceToHost));
        REQUIRE(count_bf16_bit_diffs(hkc0, hkc1) == 0);
        REQUIRE(count_bf16_bit_diffs(hvc0, hvc1) == 0);
    }
    printf("[PASS] DF2_FAST_COMMIT devpos CUDA Graph: 0 bit_diff across dynamic start_pos={13, 61(ring wrap)}\n");

    CHECK_CUDA(cudaGraphExecDestroy(exec));
    CHECK_CUDA(cudaFreeHost(h_cpos_pin));
    cudaFree(d_cpos); cudaFree(d_knorm); cudaFree(d_vin);
    cudaFree(d_k_eager); cudaFree(d_k_graph);
    cudaFree(d_kc_eager); cudaFree(d_vc_eager); cudaFree(d_kc_graph); cudaFree(d_vc_graph);
}

} // namespace

int main() {
    cudaStream_t st = nullptr;
    CHECK_CUDA(cudaStreamCreate(&st));
    std::mt19937 rng(20261230u);

    test_coal256_pipe(st, rng);
    test_splitk_tc_attn(st, rng);
    test_df2_splitv_topk16_and_select_par(st, rng);
    test_t1_exact_and_verify_argmax(st, rng);
    test_df2_fast_commit_devpos_graph(st, rng);

    CHECK_CUDA(cudaStreamDestroy(st));
    printf("ALL C1 WAVE 2 CUDA VERIFY TESTS PASSED!\n");
    return 0;
}
