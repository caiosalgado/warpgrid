#include "dflash2/cuda/kernels.cuh"
#include "models/inkling/cuda/dspark.hpp"
#include "models/muse_glimmer/config.hpp"
#include "models/muse_glimmer/cuda/kernels.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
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

size_t count_half_bit_diffs(const std::vector<__half>& a, const std::vector<__half>& b) {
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
    __nv_bfloat16 *dgu0, *dgu1, *dgu_v2, *ddn0, *ddn1, *ddn_v2, *dsk1_0, *dsk1_1, *dsk1_v2;
    __nv_bfloat16 *dfc_ref, *dfc_p1, *dfc_v2;
    float *dlm0, *dlm1, *dlm_v2, *d_sk_buf;
    __half *dx_half, *dx_sk_half, *dx_fc_half, *dgu_half_inline, *dgu_half_ref;
    const size_t sk_floats = 4u * 16u * 8704u;
    CHECK_CUDA(cudaMalloc(&dq0, (size_t)M * Qdim * 2)); CHECK_CUDA(cudaMalloc(&dq1, (size_t)M * Qdim * 2)); CHECK_CUDA(cudaMalloc(&dq2, (size_t)M * Qdim * 2));
    CHECK_CUDA(cudaMalloc(&dk0, (size_t)M * KVdim * 2)); CHECK_CUDA(cudaMalloc(&dk1, (size_t)M * KVdim * 2)); CHECK_CUDA(cudaMalloc(&dk2, (size_t)M * KVdim * 2));
    CHECK_CUDA(cudaMalloc(&dv0, (size_t)M * KVdim * 2)); CHECK_CUDA(cudaMalloc(&dv1, (size_t)M * KVdim * 2)); CHECK_CUDA(cudaMalloc(&dv2, (size_t)M * KVdim * 2));
    CHECK_CUDA(cudaMalloc(&dg0, (size_t)M * Qdim * 2)); CHECK_CUDA(cudaMalloc(&dg1, (size_t)M * Qdim * 2)); CHECK_CUDA(cudaMalloc(&dg2, (size_t)M * Qdim * 2));
    CHECK_CUDA(cudaMalloc(&dgu0, (size_t)M * I_edge * 2)); CHECK_CUDA(cudaMalloc(&dgu1, (size_t)M * I_edge * 2));
    CHECK_CUDA(cudaMalloc(&dgu_v2, (size_t)M * I_edge * 2));
    CHECK_CUDA(cudaMalloc(&ddn0, (size_t)M * N_edge * 2)); CHECK_CUDA(cudaMalloc(&ddn1, (size_t)M * N_edge * 2)); CHECK_CUDA(cudaMalloc(&ddn_v2, (size_t)M * N_edge * 2));
    CHECK_CUDA(cudaMalloc(&dsk1_0, (size_t)M * N_edge * 2)); CHECK_CUDA(cudaMalloc(&dsk1_1, (size_t)M * N_edge * 2)); CHECK_CUDA(cudaMalloc(&dsk1_v2, (size_t)M * N_edge * 2));
    CHECK_CUDA(cudaMalloc(&dfc_ref, (size_t)N_edge * 2)); CHECK_CUDA(cudaMalloc(&dfc_p1, (size_t)N_edge * 2)); CHECK_CUDA(cudaMalloc(&dfc_v2, (size_t)N_edge * 2));
    CHECK_CUDA(cudaMalloc(&dlm0, (size_t)M * V * 4)); CHECK_CUDA(cudaMalloc(&dlm1, (size_t)M * V * 4)); CHECK_CUDA(cudaMalloc(&dlm_v2, (size_t)M * V * 4));
    CHECK_CUDA(cudaMalloc(&d_sk_buf, sk_floats * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dx_half, (size_t)M * D * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&dx_sk_half, (size_t)M * K_sk * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&dx_fc_half, (size_t)K_fc * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&dgu_half_inline, (size_t)M * I_edge * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&dgu_half_ref, (size_t)M * I_edge * sizeof(__half)));

    ink::launch_mg_bf16_to_scaled_half(dx, dx_half, M, D, st);
    ink::launch_mg_bf16_to_scaled_half(dx_sk, dx_sk_half, M, K_sk, st);
    ink::launch_mg_bf16_to_scaled_half(dx_fc, dx_fc_half, 1, K_fc, st);

    // 1a. qkvg: mode=0 vs mode=1 (0 bit_diff) vs W3A COAL256_V2 SK=1 (0 bit_diff)
    ink::launch_mg_nvfp4_gemv_qkvg(dx, dwq_f, dwq_s, 0.25f, Qdim, dq0, dwk_f, dwk_s, 0.20f, KVdim, dk0,
                                   dwv_f, dwv_s, 0.30f, KVdim, dv0, dwgt_f, dwgt_s, 0.15f, Qdim, dg0, M, D, st, 0);
    ink::launch_mg_nvfp4_gemv_qkvg(dx, dwq_f, dwq_s, 0.25f, Qdim, dq1, dwk_f, dwk_s, 0.20f, KVdim, dk1,
                                   dwv_f, dwv_s, 0.30f, KVdim, dv1, dwgt_f, dwgt_s, 0.15f, Qdim, dg1, M, D, st, 1);
    ink::launch_mg_nvfp4_gemv_qkvg(dx, dwq_f, dwq_s, 0.25f, Qdim, dq2, dwk_f, dwk_s, 0.20f, KVdim, dk2,
                                   dwv_f, dwv_s, 0.30f, KVdim, dv2, dwgt_f, dwgt_s, 0.15f, Qdim, dg2, M, D, st, 1, 0, 188,
                                   nullptr, 0, dx_half, true);

    // 1b. gate_up_swiglu: mode=0 vs mode=1 vs W3A COAL256_V2 (+ inline out_half_scaled) -> 0 bit_diff
    ink::launch_mg_nvfp4_gate_up_swiglu(dx, dwg_f, dwg_s, 0.25f, dwu_f, dwu_s, 0.25f, dgu0, M, I_edge, D, st, 0);
    ink::launch_mg_nvfp4_gate_up_swiglu(dx, dwg_f, dwg_s, 0.25f, dwu_f, dwu_s, 0.25f, dgu1, M, I_edge, D, st, 1);
    ink::launch_mg_nvfp4_gate_up_swiglu(dx, dwg_f, dwg_s, 0.25f, dwu_f, dwu_s, 0.25f, dgu_v2, M, I_edge, D, st, 1, 0, 188,
                                        dx_half, dgu_half_inline, true);
    ink::launch_mg_bf16_to_scaled_half(dgu_v2, dgu_half_ref, M, I_edge, st);

    // 1c. bf16_tc_gemm: SK=2 (mode=0 vs 1, 0 bit_diff) vs W3A COAL256_V2 SK=4; and SK=1 (0 bit_diff)
    ink::launch_mg_nvfp4_bf16_tc_gemm(dx_sk, dwdn_f, dwdn_s, 0.25f, ddn0, M, N_edge, K_sk, st, d_sk_buf, 0, sk_floats);
    ink::launch_mg_nvfp4_bf16_tc_gemm(dx_sk, dwdn_f, dwdn_s, 0.25f, ddn1, M, N_edge, K_sk, st, d_sk_buf, 1, sk_floats);
    ink::launch_mg_nvfp4_bf16_tc_gemm(dx_sk, dwdn_f, dwdn_s, 0.25f, ddn_v2, M, N_edge, K_sk, st, d_sk_buf, 1, sk_floats, dx_sk_half, true);
    ink::launch_mg_nvfp4_bf16_tc_gemm(dx, dwsk1_f, dwsk1_s, 0.25f, dsk1_0, M, N_edge, D, st, nullptr, 0);
    ink::launch_mg_nvfp4_bf16_tc_gemm(dx, dwsk1_f, dwsk1_s, 0.25f, dsk1_1, M, N_edge, D, st, nullptr, 1);
    ink::launch_mg_nvfp4_bf16_tc_gemm(dx, dwsk1_f, dwsk1_s, 0.25f, dsk1_v2, M, N_edge, D, st, nullptr, 1, 0, dx_half, true);

    // 1d. DF2 fc M=1 K=25600 (> 20480) fast-commit TC path vs T=1 GEMV reference & W3A V2 SK=4
    ink::launch_mg_nvfp4_gemv(dx_fc, dwfc_f, dwfc_s, 0.25f, dfc_ref, 1, N_edge, K_fc, st);
    ink::launch_mg_nvfp4_bf16_tc_gemm(dx_fc, dwfc_f, dwfc_s, 0.25f, dfc_p1, 1, N_edge, K_fc, st, d_sk_buf, 1, sk_floats);
    ink::launch_mg_nvfp4_bf16_tc_gemm(dx_fc, dwfc_f, dwfc_s, 0.25f, dfc_v2, 1, N_edge, K_fc, st, d_sk_buf, 1, sk_floats, dx_fc_half, true);

    // 1e. lm_head_softcap: mode=0 vs mode=1 vs W3A COAL256_V2 (0 bit_diff)
    ink::launch_mg_nvfp4_lm_head_softcap(dx, dwlm_f, dwlm_s, 0.25f, 0.196116f, 20.0f, dlm0, M, V, D, st, 0);
    ink::launch_mg_nvfp4_lm_head_softcap(dx, dwlm_f, dwlm_s, 0.25f, 0.196116f, 20.0f, dlm1, M, V, D, st, 1);
    ink::launch_mg_nvfp4_lm_head_softcap(dx, dwlm_f, dwlm_s, 0.25f, 0.196116f, 20.0f, dlm_v2, M, V, D, st, 1, 0, 188, dx_half, true);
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

    // 1a-sk. W3A COAL256_V2 qkvg SK=2 (target-like K=4096) & DF2 kv_proj SK=4 (Nq=0, Ng=0, total_blocks <= 64)
    {
        std::vector<uint8_t> wk2_f, wk2_s, wv2_f, wv2_s;
        rand_nvfp4(KVdim, K_sk, rng, wk2_f, wk2_s);
        rand_nvfp4(KVdim, K_sk, rng, wv2_f, wv2_s);
        auto* dwk2_f = dev_alloc_copy(wk2_f); auto* dwk2_s = dev_alloc_copy(wk2_s);
        auto* dwv2_f = dev_alloc_copy(wv2_f); auto* dwv2_s = dev_alloc_copy(wv2_s);
        ink::launch_mg_nvfp4_gemv_qkvg(dx_sk, nullptr, nullptr, 1.0f, 0, nullptr,
                                       dwk2_f, dwk2_s, 0.20f, KVdim, dk0,
                                       dwv2_f, dwv2_s, 0.30f, KVdim, dv0,
                                       nullptr, nullptr, 1.0f, 0, nullptr, M, K_sk, st, 1);
        ink::launch_mg_nvfp4_gemv_qkvg(dx_sk, nullptr, nullptr, 1.0f, 0, nullptr,
                                       dwk2_f, dwk2_s, 0.20f, KVdim, dk2,
                                       dwv2_f, dwv2_s, 0.30f, KVdim, dv2,
                                       nullptr, nullptr, 1.0f, 0, nullptr, M, K_sk, st, 1, 0, 188,
                                       d_sk_buf, sk_floats, dx_sk_half, true);
        CHECK_CUDA(cudaStreamSynchronize(st));
        REQUIRE(bf16_cosine_sim(copy_bf16(dk0, (size_t)M * KVdim), copy_bf16(dk2, (size_t)M * KVdim)) > 0.99999);
        REQUIRE(bf16_cosine_sim(copy_bf16(dv0, (size_t)M * KVdim), copy_bf16(dv2, (size_t)M * KVdim)) > 0.99999);
        cudaFree(dwk2_f); cudaFree(dwk2_s); cudaFree(dwv2_f); cudaFree(dwv2_s);
    }

    auto hgu0 = copy_bf16(dgu0, (size_t)M * I_edge), hgu1 = copy_bf16(dgu1, (size_t)M * I_edge);
    auto hgu_v2 = copy_bf16(dgu_v2, (size_t)M * I_edge);
    REQUIRE(count_bf16_bit_diffs(hgu0, hgu1) == 0);
    REQUIRE(count_bf16_bit_diffs(hgu0, hgu_v2) == 0);
    {
        std::vector<uint16_t> hh0((size_t)M * I_edge), hh1((size_t)M * I_edge);
        CHECK_CUDA(cudaMemcpy(hh0.data(), dgu_half_inline, hh0.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hh1.data(), dgu_half_ref, hh1.size() * 2, cudaMemcpyDeviceToHost));
        REQUIRE(hh0 == hh1);
    }

    auto hdn0 = copy_bf16(ddn0, (size_t)M * N_edge), hdn1 = copy_bf16(ddn1, (size_t)M * N_edge), hdn_v2 = copy_bf16(ddn_v2, (size_t)M * N_edge);
    REQUIRE(count_bf16_bit_diffs(hdn0, hdn1) == 0);
    REQUIRE(bf16_cosine_sim(hdn0, hdn_v2) > 0.99999);

    auto hsk1_0 = copy_bf16(dsk1_0, (size_t)M * N_edge), hsk1_1 = copy_bf16(dsk1_1, (size_t)M * N_edge), hsk1_v2 = copy_bf16(dsk1_v2, (size_t)M * N_edge);
    REQUIRE(count_bf16_bit_diffs(hsk1_0, hsk1_1) == 0 && count_bf16_bit_diffs(hsk1_0, hsk1_v2) == 0);

    auto hfc_ref = copy_bf16(dfc_ref, N_edge), hfc_p1 = copy_bf16(dfc_p1, N_edge), hfc_v2 = copy_bf16(dfc_v2, N_edge);
    float ma_fc = 0.0f;
    const double cos_fc = bf16_cosine_sim(hfc_ref, hfc_p1, &ma_fc);
    const double cos_fc_v2 = bf16_cosine_sim(hfc_ref, hfc_v2);
    REQUIRE(cos_fc > 0.99999 && cos_fc_v2 > 0.99999);

    auto hlm0 = copy_f32(dlm0, (size_t)M * V), hlm1 = copy_f32(dlm1, (size_t)M * V), hlm_v2 = copy_f32(dlm_v2, (size_t)M * V);
    REQUIRE(count_f32_bit_diffs(hlm0, hlm1) == 0 && count_f32_bit_diffs(hlm0, hlm_v2) == 0);

    printf("[PASS] COAL256_PIPE=1 & W3A COAL256_V2: 0 bit_diff across SK=1 qkvg/gate_up(+half)/linear/lm_head, "
           "SK=4 linear & kv_proj cos>0.99999, M=1 K=25600 cos=%.7f/%.7f\n", cos_fc, cos_fc_v2);

    cudaFree(dx); cudaFree(dx_sk); cudaFree(dx_fc);
    cudaFree(dx_half); cudaFree(dx_sk_half); cudaFree(dx_fc_half);
    cudaFree(dgu_half_inline); cudaFree(dgu_half_ref);
    cudaFree(dwq_f); cudaFree(dwq_s); cudaFree(dwk_f); cudaFree(dwk_s); cudaFree(dwv_f); cudaFree(dwv_s);
    cudaFree(dwgt_f); cudaFree(dwgt_s);
    cudaFree(dwg_f); cudaFree(dwg_s); cudaFree(dwu_f); cudaFree(dwu_s);
    cudaFree(dwdn_f); cudaFree(dwdn_s); cudaFree(dwsk1_f); cudaFree(dwsk1_s);
    cudaFree(dwfc_f); cudaFree(dwfc_s); cudaFree(dwlm_f); cudaFree(dwlm_s);
    cudaFree(dq0); cudaFree(dq1); cudaFree(dq2); cudaFree(dk0); cudaFree(dk1); cudaFree(dk2);
    cudaFree(dv0); cudaFree(dv1); cudaFree(dv2); cudaFree(dg0); cudaFree(dg1); cudaFree(dg2);
    cudaFree(dgu0); cudaFree(dgu1); cudaFree(dgu_v2);
    cudaFree(ddn0); cudaFree(ddn1); cudaFree(ddn_v2);
    cudaFree(dsk1_0); cudaFree(dsk1_1); cudaFree(dsk1_v2);
    cudaFree(dfc_ref); cudaFree(dfc_p1); cudaFree(dfc_v2);
    cudaFree(dlm0); cudaFree(dlm1); cudaFree(dlm_v2); cudaFree(d_sk_buf);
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

    // T=1 ATTN_FAST=1 (0 bit_diff), ATTN_FAST=2 SWA (S<=32), and W4D ATTN_FAST=3 SWA/Full (S<=48)
    const int Hq = 32, Hkv = 2, HD = 128, kv_cap = 2048, pos = 1500;
    auto hq = rand_bf16((size_t)Hq * HD, rng, 0.25f);
    auto hg = rand_bf16((size_t)Hq * HD, rng, 0.25f);
    auto hkc = rand_bf16((size_t)kv_cap * Hkv * HD, rng, 0.25f);
    auto hvc = rand_bf16((size_t)kv_cap * Hkv * HD, rng, 0.25f);
    auto* dq = dev_alloc_copy(hq); auto* dg = dev_alloc_copy(hg);
    auto* dkc = dev_alloc_copy(hkc); auto* dvc = dev_alloc_copy(hvc);
    __nv_bfloat16 *do0, *do1, *do2, *do3_swa, *do0_full, *do3_full;
    CHECK_CUDA(cudaMalloc(&do0, hq.size() * 2));
    CHECK_CUDA(cudaMalloc(&do1, hq.size() * 2));
    CHECK_CUDA(cudaMalloc(&do2, hq.size() * 2));
    CHECK_CUDA(cudaMalloc(&do3_swa, hq.size() * 2));
    CHECK_CUDA(cudaMalloc(&do0_full, hq.size() * 2));
    CHECK_CUDA(cudaMalloc(&do3_full, hq.size() * 2));
    ink::MuseGlimmerCudaAttnSplitkScratch sk{};
    sk.max_rows = 16; sk.max_Hq = Hq; sk.max_splits = ink::kMgAttnT1FastMaxSplits; // 48
    const size_t ml_elems = (size_t)sk.max_rows * sk.max_Hq * sk.max_splits;
    CHECK_CUDA(cudaMalloc(&sk.m, ml_elems * 4));
    CHECK_CUDA(cudaMalloc(&sk.l, ml_elems * 4));
    CHECK_CUDA(cudaMalloc(&sk.o, ml_elems * HD * 4));
    int32_t* d_pos_t1 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_pos_t1, sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpyAsync(d_pos_t1, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, st));

    ink::launch_mg_attn_gated(dq, dg, dkc, dvc, do0, nullptr, pos, 1, Hq, Hkv, HD, kv_cap, 2048, st, &sk, 0);
    ink::launch_mg_attn_gated(dq, dg, dkc, dvc, do1, nullptr, pos, 1, Hq, Hkv, HD, kv_cap, 2048, st, &sk, 1);
    ink::launch_mg_attn_gated(dq, dg, dkc, dvc, do2, nullptr, pos, 1, Hq, Hkv, HD, kv_cap, 2048, st, &sk, 2);
    ink::launch_mg_attn_gated(dq, dg, dkc, dvc, do3_swa, d_pos_t1, pos, 1, Hq, Hkv, HD, kv_cap, 2048, st, &sk, 3);
    ink::launch_mg_attn_gated(dq, dg, dkc, dvc, do0_full, d_pos_t1, pos, 1, Hq, Hkv, HD, kv_cap, 0, st, &sk, 0);
    ink::launch_mg_attn_gated(dq, dg, dkc, dvc, do3_full, d_pos_t1, pos, 1, Hq, Hkv, HD, kv_cap, 0, st, &sk, 3);
    CHECK_CUDA(cudaStreamSynchronize(st));
    std::vector<__nv_bfloat16> ho0(hq.size()), ho1(hq.size()), ho2(hq.size());
    std::vector<__nv_bfloat16> ho3_swa(hq.size()), ho0_full(hq.size()), ho3_full(hq.size());
    CHECK_CUDA(cudaMemcpy(ho0.data(), do0, ho0.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ho1.data(), do1, ho1.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ho2.data(), do2, ho2.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ho3_swa.data(), do3_swa, ho3_swa.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ho0_full.data(), do0_full, ho0_full.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ho3_full.data(), do3_full, ho3_full.size() * 2, cudaMemcpyDeviceToHost));
    REQUIRE(count_bf16_bit_diffs(ho0, ho1) == 0);
    float ma_swa = 0.0f, ma_swa3 = 0.0f, ma_full3 = 0.0f;
    const double cos_swa = bf16_cosine_sim(ho0, ho2, &ma_swa);
    const double cos_swa3 = bf16_cosine_sim(ho0, ho3_swa, &ma_swa3);
    const double cos_full3 = bf16_cosine_sim(ho0_full, ho3_full, &ma_full3);
    REQUIRE(cos_swa > 0.99999 && ma_swa < 2e-2f);
    REQUIRE(cos_swa3 > 0.99999 && ma_swa3 < 2e-2f);
    REQUIRE(cos_full3 > 0.99999 && ma_full3 < 2e-2f);

    // T=1 ATTN_FAST=5 (Q16 1-warp/head + sh_fac merge, S=8/32 -> 0 bit_diff vs 0 & 1)
    // and ATTN_FAST=6 (Q16 1-warp/head + sh_fac merge, S=48 -> 0 bit_diff vs 3)
    // Tested across short (num_splits=1), SWA, SWA ring wrap (pos > kv_cap), and Full, eager & d_positions.
    __nv_bfloat16 *do_q16_ref = nullptr, *do_q16_test = nullptr;
    CHECK_CUDA(cudaMalloc(&do_q16_ref, hq.size() * 2));
    CHECK_CUDA(cudaMalloc(&do_q16_test, hq.size() * 2));
    std::vector<__nv_bfloat16> hq16_ref(hq.size()), hq16_test(hq.size());
    struct Q16Case { int pos; int swa; bool use_dev_pos; };
    const Q16Case q16_cases[] = {
        {5, 2048, true},     // tiny pos with many empty splits (graph S=8 / S=48)
        {127, 2048, false},  // num_splits == 1 direct epilogue
        {1500, 2048, false}, // SWA eager
        {1500, 2048, true},  // SWA graph (S=8 / S=48)
        {3100, 2048, true},  // SWA ring wrap (pos >= kv_cap=2048)
        {2047, 0, false},    // Full eager
        {2047, 0, true},     // Full graph (S=32 / S=48)
    };
    // Poison sk.o with NaN so any unguarded read from an empty split immediately fails.
    CHECK_CUDA(cudaMemsetAsync(sk.o, 0xFF, ml_elems * HD * sizeof(float), st));
    for (const auto& tc : q16_cases) {
        CHECK_CUDA(cudaMemcpyAsync(d_pos_t1, &tc.pos, sizeof(int32_t), cudaMemcpyHostToDevice, st));
        const int32_t* dp = tc.use_dev_pos ? d_pos_t1 : nullptr;
        // Mode 5 vs Mode 0 (0 bit_diff)
        ink::launch_mg_attn_gated(dq, dg, dkc, dvc, do_q16_ref, dp, tc.pos, 1, Hq, Hkv, HD, kv_cap, tc.swa, st, &sk, 0);
        ink::launch_mg_attn_gated(dq, dg, dkc, dvc, do_q16_test, dp, tc.pos, 1, Hq, Hkv, HD, kv_cap, tc.swa, st, &sk, 5);
        CHECK_CUDA(cudaStreamSynchronize(st));
        CHECK_CUDA(cudaMemcpy(hq16_ref.data(), do_q16_ref, hq16_ref.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hq16_test.data(), do_q16_test, hq16_test.size() * 2, cudaMemcpyDeviceToHost));
        REQUIRE(count_bf16_bit_diffs(hq16_ref, hq16_test) == 0);

        // Mode 6 vs Mode 3 (0 bit_diff)
        ink::launch_mg_attn_gated(dq, dg, dkc, dvc, do_q16_ref, dp, tc.pos, 1, Hq, Hkv, HD, kv_cap, tc.swa, st, &sk, 3);
        ink::launch_mg_attn_gated(dq, dg, dkc, dvc, do_q16_test, dp, tc.pos, 1, Hq, Hkv, HD, kv_cap, tc.swa, st, &sk, 6);
        CHECK_CUDA(cudaStreamSynchronize(st));
        CHECK_CUDA(cudaMemcpy(hq16_ref.data(), do_q16_ref, hq16_ref.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hq16_test.data(), do_q16_test, hq16_test.size() * 2, cudaMemcpyDeviceToHost));
        REQUIRE(count_bf16_bit_diffs(hq16_ref, hq16_test) == 0);
    }
    cudaFree(do_q16_ref);
    cudaFree(do_q16_test);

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
    printf("[PASS] T1_EXACT + VERIFY_ARGMAX_PAR + W4D T1_ATTN_FAST=3 + Q16 ATTN_FAST=5/6: GEMV_FAST(lin/gu/qkvg/lm_head)=0 bit_diff, "
           "ATTN_FAST=1 0 bit_diff, ATTN_FAST=2 cos=%.7f, ATTN_FAST=3 S=48 SWA/Full cos=%.7f/%.7f, "
           "ATTN_FAST=5(Q16 S=8/32 vs 0)=0 bit_diff, ATTN_FAST=6(Q16 S=48 vs 3)=0 bit_diff, "
           "T1/Verify ARGMAX_PAR=0 bit_diff\n", cos_swa, cos_swa3, cos_full3);

    cudaFree(dx); cudaFree(dwg_f); cudaFree(dwg_s); cudaFree(dwu_f); cudaFree(dwu_s);
    cudaFree(dwq_f); cudaFree(dwq_s); cudaFree(dwk_f); cudaFree(dwk_s); cudaFree(dwv_f); cudaFree(dwv_s);
    cudaFree(dwgt_f); cudaFree(dwgt_s); cudaFree(dwlm_f); cudaFree(dwlm_s);
    cudaFree(dy0); cudaFree(dy1); cudaFree(dq0); cudaFree(dq1); cudaFree(dk0); cudaFree(dk1);
    cudaFree(dv0); cudaFree(dv1); cudaFree(dg0); cudaFree(dg1); cudaFree(dlm0); cudaFree(dlm1);
    cudaFree(dq); cudaFree(dg); cudaFree(dkc); cudaFree(dvc);
    cudaFree(do0); cudaFree(do1); cudaFree(do2); cudaFree(do3_swa); cudaFree(do0_full); cudaFree(do3_full);
    cudaFree(d_pos_t1);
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

static float host_e2m1(uint8_t nib) {
    static constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0xFu];
}

static std::vector<float> cpu_nvfp4_gemm_f32(
    const std::vector<__nv_bfloat16>& hx,
    const std::vector<uint8_t>& w_fp4,
    const std::vector<uint8_t>& w_sc,
    float global_scale,
    int M, int N, int K) {
    std::vector<float> out((size_t)M * (size_t)N, 0.0f);
    const int n_blks = K >> 4;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int b = 0; b < n_blks; ++b) {
                const float sc = ink::muse_glimmer_e4m3_branchless(w_sc[(size_t)n * n_blks + b]);
                double blk_acc = 0.0;
                for (int i = 0; i < 8; ++i) {
                    const uint8_t byte = w_fp4[(size_t)n * (K >> 1) + b * 8 + i];
                    const float x0 = __bfloat162float(hx[(size_t)m * K + b * 16 + 2 * i + 0]);
                    const float x1 = __bfloat162float(hx[(size_t)m * K + b * 16 + 2 * i + 1]);
                    blk_acc += (double)x0 * (double)host_e2m1(byte & 0xFu) +
                               (double)x1 * (double)host_e2m1((byte >> 4) & 0xFu);
                }
                acc += blk_acc * (double)sc;
            }
            out[(size_t)m * N + n] = static_cast<float>(acc * (double)global_scale);
        }
    }
    return out;
}

void test_w4b_gate_up_sk2(cudaStream_t st, std::mt19937& rng) {
    // Test W4B GATE_UP_SK2 (exact W4A16 COAL256_V2 SK=2 + fused SwiGLU reduce + inline out_half_scaled)
    // across D={1024 (even 4 steps -> 2+2), 768 (odd 3 steps -> 2+1)}, inter={1024, odd 521}, and M={16, 5}!
    const float gsg = 0.25f, gsu = 0.22f;
    for (int D : {1024, 768}) {
        for (int inter : {1024, 521}) {
            std::vector<uint8_t> wg_f, wg_s, wu_f, wu_s;
            rand_nvfp4(inter, D, rng, wg_f, wg_s);
            rand_nvfp4(inter, D, rng, wu_f, wu_s);
            auto* dwg_f = dev_alloc_copy(wg_f); auto* dwg_s = dev_alloc_copy(wg_s);
            auto* dwu_f = dev_alloc_copy(wu_f); auto* dwu_s = dev_alloc_copy(wu_s);

            for (int M : {16, 5}) {
                auto hx = rand_bf16((size_t)M * D, rng, 0.4f);
                auto ref_g = cpu_nvfp4_gemm_f32(hx, wg_f, wg_s, gsg, M, inter, D);
                auto ref_u = cpu_nvfp4_gemm_f32(hx, wu_f, wu_s, gsu, M, inter, D);
                std::vector<__nv_bfloat16> ref_bf16((size_t)M * inter);
                for (size_t i = 0; i < ref_bf16.size(); ++i) {
                    const float g = ref_g[i];
                    ref_bf16[i] = __float2bfloat16((g / (1.0f + std::exp(-g))) * ref_u[i]);
                }

                auto* dx = dev_alloc_copy(hx);
                __half *dx_half, *dh_sk2, *dh_ref;
                __nv_bfloat16 *dout_sk1, *dout_sk2, *dout_graph;
                float* d_gu_sk;
                const size_t gu_sk_floats = 4u * (size_t)M * (size_t)inter;
                CHECK_CUDA(cudaMalloc(&dx_half, (size_t)M * D * sizeof(__half)));
                CHECK_CUDA(cudaMalloc(&dh_sk2, (size_t)M * inter * sizeof(__half)));
                CHECK_CUDA(cudaMalloc(&dh_ref, (size_t)M * inter * sizeof(__half)));
                CHECK_CUDA(cudaMalloc(&dout_sk1, (size_t)M * inter * 2));
                CHECK_CUDA(cudaMalloc(&dout_sk2, (size_t)M * inter * 2));
                CHECK_CUDA(cudaMalloc(&dout_graph, (size_t)M * inter * 2));
                CHECK_CUDA(cudaMalloc(&d_gu_sk, gu_sk_floats * sizeof(float)));
                // Poison dh_sk2 & dh_ref so any uninitialized tail element is caught immediately!
                CHECK_CUDA(cudaMemsetAsync(dh_sk2, 0xA5, (size_t)M * inter * sizeof(__half), st));
                CHECK_CUDA(cudaMemsetAsync(dh_ref, 0x5A, (size_t)M * inter * sizeof(__half), st));

                ink::launch_mg_bf16_to_scaled_half(dx, dx_half, M, D, st);
                ink::launch_mg_nvfp4_gate_up_swiglu(
                    dx, dwg_f, dwg_s, gsg, dwu_f, dwu_s, gsu,
                    dout_sk1, M, inter, D, st, 1, 0, 188, dx_half, nullptr, true, nullptr, 0);
                ink::launch_mg_nvfp4_gate_up_swiglu(
                    dx, dwg_f, dwg_s, gsg, dwu_f, dwu_s, gsu,
                    dout_sk2, M, inter, D, st, 1, 0, 188, dx_half, dh_sk2, true, d_gu_sk, gu_sk_floats);
                ink::launch_mg_bf16_to_scaled_half(dout_sk2, dh_ref, M, inter, st);
                CHECK_CUDA(cudaStreamSynchronize(st));

                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
                ink::launch_mg_nvfp4_gate_up_swiglu(
                    dx, dwg_f, dwg_s, gsg, dwu_f, dwu_s, gsu,
                    dout_graph, M, inter, D, st, 1, 0, 188, dx_half, dh_sk2, true, d_gu_sk, gu_sk_floats);
                CHECK_CUDA(cudaStreamEndCapture(st, &graph));
                REQUIRE(graph != nullptr);
                CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                CHECK_CUDA(cudaGraphDestroy(graph));
                CHECK_CUDA(cudaGraphLaunch(exec, st));
                CHECK_CUDA(cudaStreamSynchronize(st));

                std::vector<__nv_bfloat16> h_sk1((size_t)M * inter), h_sk2((size_t)M * inter), h_gr((size_t)M * inter);
                std::vector<uint16_t> hh_sk2((size_t)M * inter), hh_ref((size_t)M * inter), hh_cpu((size_t)M * inter);
                CHECK_CUDA(cudaMemcpy(h_sk1.data(), dout_sk1, h_sk1.size() * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_sk2.data(), dout_sk2, h_sk2.size() * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_gr.data(), dout_graph, h_gr.size() * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hh_sk2.data(), dh_sk2, hh_sk2.size() * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hh_ref.data(), dh_ref, hh_ref.size() * 2, cudaMemcpyDeviceToHost));

                for (size_t i = 0; i < hh_cpu.size(); ++i) {
                    const __half h = __float2half_rn(__bfloat162float(h_sk2[i]) * 0.0625f);
                    std::memcpy(&hh_cpu[i], &h, sizeof(uint16_t));
                }

                const double cos_vs_sk1 = bf16_cosine_sim(h_sk1, h_sk2);
                const double cos_vs_ref = bf16_cosine_sim(ref_bf16, h_sk2);
                REQUIRE(cos_vs_sk1 > 0.99999);
                REQUIRE(cos_vs_ref > 0.99999);
                REQUIRE(hh_sk2 == hh_cpu);
                REQUIRE(hh_ref == hh_cpu);
                REQUIRE(count_bf16_bit_diffs(h_sk2, h_gr) == 0);

                CHECK_CUDA(cudaGraphExecDestroy(exec));
                cudaFree(dx); cudaFree(dx_half); cudaFree(dh_sk2); cudaFree(dh_ref);
                cudaFree(dout_sk1); cudaFree(dout_sk2); cudaFree(dout_graph); cudaFree(d_gu_sk);
            }
            cudaFree(dwg_f); cudaFree(dwg_s); cudaFree(dwu_f); cudaFree(dwu_s);
        }
    }
    printf("[PASS] W4B GATE_UP_SK2 (D=1024 & odd-step 768, M=16 & M=5, inter=1024 & odd 521): cos>0.99999 vs SK=1 & FP32 ref, "
           "inline & standalone out_half_scaled=0 bit_diff vs CPU, CUDA Graph replay=0 bit_diff\n");
}

void test_w4c_ffn_w4a4_tc_multiwarp(cudaStream_t st, std::mt19937& rng) {
    int dev = 0;
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDevice(&dev));
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    if (prop.major < 12) {
        printf("[SKIP] W4C FFN_W4A4_TC multi-warp requires sm_120+ (found sm_%d%d)\n", prop.major, prop.minor);
        return;
    }

    const int D = 512;
    const int I = 1024;
    const int N_down = 516; // non-multiple of 48 (BN_WARPS=6) AND non-multiple of 8 -> partial warp + OOB warp tail!
    const float gsg = 0.25f, gsu = 0.22f, gsd = 0.18f;

    std::vector<uint8_t> wg_f, wg_s, wu_f, wu_s, wd_f, wd_s;
    rand_nvfp4(I, D, rng, wg_f, wg_s);
    rand_nvfp4(I, D, rng, wu_f, wu_s);
    rand_nvfp4(N_down, I, rng, wd_f, wd_s);
    auto* dwg_f = dev_alloc_copy(wg_f); auto* dwg_s = dev_alloc_copy(wg_s);
    auto* dwu_f = dev_alloc_copy(wu_f); auto* dwu_s = dev_alloc_copy(wu_s);
    auto* dwd_f = dev_alloc_copy(wd_f); auto* dwd_s = dev_alloc_copy(wd_s);

    // Exercise both full tile (M=16) and partial tile (M=5 < 8: r < M padding & g + 8 < M epilogue guards)
    for (int M : {16, 5}) {
        auto hx = rand_bf16((size_t)M * D, rng, 0.5f);

        // Exact FP32 reference for gate_up_swiglu and standalone down_proj
        auto ref_g = cpu_nvfp4_gemm_f32(hx, wg_f, wg_s, gsg, M, I, D);
        auto ref_u = cpu_nvfp4_gemm_f32(hx, wu_f, wu_s, gsu, M, I, D);
        std::vector<__nv_bfloat16> ref_swiglu_bf16((size_t)M * I);
        for (size_t i = 0; i < ref_swiglu_bf16.size(); ++i) {
            const float g = ref_g[i];
            const float y = (g / (1.0f + std::exp(-g))) * ref_u[i];
            ref_swiglu_bf16[i] = __float2bfloat16(y);
        }
        auto ref_down_f32 = cpu_nvfp4_gemm_f32(ref_swiglu_bf16, wd_f, wd_s, gsd, M, N_down, I);
        std::vector<__nv_bfloat16> ref_down_bf16((size_t)M * N_down);
        for (size_t i = 0; i < ref_down_bf16.size(); ++i) ref_down_bf16[i] = __float2bfloat16(ref_down_f32[i]);

        auto* dx = dev_alloc_copy(hx);
        auto* d_ref_swiglu = dev_alloc_copy(ref_swiglu_bf16);

        uint8_t *dx_fp4, *dx_sc, *dact_fp4, *dact_sc, *dact_sk2_fp4, *dact_sk2_sc, *d_ref_act_fp4, *d_ref_act_sc;
        __nv_bfloat16 *dact_bf16, *dact_sk2_bf16, *ddn_sk1, *ddn_sk4, *ddn_e2e_eager, *ddn_e2e_sk2, *ddn_e2e_graph;
        float *d_sk_buf, *d_gu_sk_buf;
        const size_t sk_floats = 4u * (size_t)M * (size_t)N_down;
        const size_t gu_sk_floats = 4u * (size_t)M * (size_t)I;
        CHECK_CUDA(cudaMalloc(&dx_fp4, (size_t)M * (D / 2)));
        CHECK_CUDA(cudaMalloc(&dx_sc, (size_t)M * (D / 16)));
        CHECK_CUDA(cudaMalloc(&dact_fp4, (size_t)M * (I / 2)));
        CHECK_CUDA(cudaMalloc(&dact_sc, (size_t)M * (I / 16)));
        CHECK_CUDA(cudaMalloc(&dact_sk2_fp4, (size_t)M * (I / 2)));
        CHECK_CUDA(cudaMalloc(&dact_sk2_sc, (size_t)M * (I / 16)));
        CHECK_CUDA(cudaMalloc(&d_ref_act_fp4, (size_t)M * (I / 2)));
        CHECK_CUDA(cudaMalloc(&d_ref_act_sc, (size_t)M * (I / 16)));
        CHECK_CUDA(cudaMalloc(&dact_bf16, (size_t)M * I * 2));
        CHECK_CUDA(cudaMalloc(&dact_sk2_bf16, (size_t)M * I * 2));
        CHECK_CUDA(cudaMalloc(&ddn_sk1, (size_t)M * N_down * 2));
        CHECK_CUDA(cudaMalloc(&ddn_sk4, (size_t)M * N_down * 2));
        CHECK_CUDA(cudaMalloc(&ddn_e2e_eager, (size_t)M * N_down * 2));
        CHECK_CUDA(cudaMalloc(&ddn_e2e_sk2, (size_t)M * N_down * 2));
        CHECK_CUDA(cudaMalloc(&ddn_e2e_graph, (size_t)M * N_down * 2));
        CHECK_CUDA(cudaMalloc(&d_sk_buf, sk_floats * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_gu_sk_buf, gu_sk_floats * sizeof(float)));

        // 1. Standalone down_proj multi-warp (BN_WARPS=6, SK=1 and SK=4) vs FP32 reference -> cos > 0.985
        ink::launch_mg_quant_bf16_to_nvfp4_rowwise(d_ref_swiglu, d_ref_act_fp4, d_ref_act_sc, M, I, st);
        ink::launch_mg_nvfp4_w4a4_tc_gemm(
            d_ref_act_fp4, d_ref_act_sc, dwd_f, dwd_s, gsd, ddn_sk1, nullptr, 0, M, N_down, I, st);
        ink::launch_mg_nvfp4_w4a4_tc_gemm(
            d_ref_act_fp4, d_ref_act_sc, dwd_f, dwd_s, gsd, ddn_sk4, d_sk_buf, sk_floats, M, N_down, I, st);

        // 2. Full fused FFN multi-warp: gate_up_swiglu (SK=1 inline SMEM quant & SK=2) -> down_proj (SK=4)
        ink::launch_mg_nvfp4_gate_up_swiglu_w4a4_tc(
            dx, dx_fp4, dx_sc, dwg_f, dwg_s, gsg, dwu_f, dwu_s, gsu,
            dact_fp4, dact_sc, dact_bf16, M, I, D, st, nullptr, 0);
        ink::launch_mg_nvfp4_w4a4_tc_gemm(
            dact_fp4, dact_sc, dwd_f, dwd_s, gsd, ddn_e2e_eager, d_sk_buf, sk_floats, M, N_down, I, st);

        ink::launch_mg_nvfp4_gate_up_swiglu_w4a4_tc(
            dx, dx_fp4, dx_sc, dwg_f, dwg_s, gsg, dwu_f, dwu_s, gsu,
            dact_sk2_fp4, dact_sk2_sc, dact_sk2_bf16, M, I, D, st, d_gu_sk_buf, gu_sk_floats);
        ink::launch_mg_nvfp4_w4a4_tc_gemm(
            dact_sk2_fp4, dact_sk2_sc, dwd_f, dwd_s, gsd, ddn_e2e_sk2, d_sk_buf, sk_floats, M, N_down, I, st);
        CHECK_CUDA(cudaStreamSynchronize(st));

        // 3. CUDA Graph capture & replay (0 bit_diff vs eager)
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
        ink::launch_mg_nvfp4_gate_up_swiglu_w4a4_tc(
            dx, dx_fp4, dx_sc, dwg_f, dwg_s, gsg, dwu_f, dwu_s, gsu,
            dact_fp4, dact_sc, nullptr, M, I, D, st, nullptr, 0);
        ink::launch_mg_nvfp4_w4a4_tc_gemm(
            dact_fp4, dact_sc, dwd_f, dwd_s, gsd, ddn_e2e_graph, d_sk_buf, sk_floats, M, N_down, I, st);
        CHECK_CUDA(cudaStreamEndCapture(st, &graph));
        REQUIRE(graph != nullptr);
        CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CHECK_CUDA(cudaGraphDestroy(graph));
        CHECK_CUDA(cudaGraphLaunch(exec, st));
        CHECK_CUDA(cudaStreamSynchronize(st));

        std::vector<__nv_bfloat16> h_act((size_t)M * I), h_act_sk2((size_t)M * I);
        std::vector<__nv_bfloat16> h_dn_sk1((size_t)M * N_down), h_dn_sk4((size_t)M * N_down);
        std::vector<__nv_bfloat16> h_dn_eager((size_t)M * N_down), h_dn_sk2((size_t)M * N_down), h_dn_graph((size_t)M * N_down);
        CHECK_CUDA(cudaMemcpy(h_act.data(), dact_bf16, h_act.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_act_sk2.data(), dact_sk2_bf16, h_act_sk2.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_dn_sk1.data(), ddn_sk1, h_dn_sk1.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_dn_sk4.data(), ddn_sk4, h_dn_sk4.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_dn_eager.data(), ddn_e2e_eager, h_dn_eager.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_dn_sk2.data(), ddn_e2e_sk2, h_dn_sk2.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_dn_graph.data(), ddn_e2e_graph, h_dn_graph.size() * 2, cudaMemcpyDeviceToHost));

        const double cos_swiglu = bf16_cosine_sim(ref_swiglu_bf16, h_act);
        const double cos_swiglu_sk2 = bf16_cosine_sim(h_act, h_act_sk2);
        const double cos_down_sk1 = bf16_cosine_sim(ref_down_bf16, h_dn_sk1);
        const double cos_down_sk4 = bf16_cosine_sim(ref_down_bf16, h_dn_sk4);
        const double cos_ffn_e2e = bf16_cosine_sim(ref_down_bf16, h_dn_eager);
        const double cos_ffn_e2e_sk2 = bf16_cosine_sim(h_dn_eager, h_dn_sk2);
        const size_t graph_diffs = count_bf16_bit_diffs(h_dn_eager, h_dn_graph);
        REQUIRE(cos_swiglu > 0.96);
        REQUIRE(cos_swiglu_sk2 > 0.99999);
        REQUIRE(cos_down_sk1 > 0.985);
        REQUIRE(cos_down_sk4 > 0.985);
        REQUIRE(cos_ffn_e2e > 0.95);
        REQUIRE(cos_ffn_e2e_sk2 > 0.9999);
        REQUIRE(graph_diffs == 0);

        // 4. Verify fused SK=4 unreduced_sk_out + launch_mg_post_norm_res_pre_norm_splitk == 0 bit_diff vs unfused
        //    (using 8-aligned N_al = D = 512 so the test always executes) AND inline NVFP4 quant == 0 bit_diff
        {
            const int N_al = D; // 512 (multiple of 16 -> exercises both SK=4 fused PostNorm and inline NVFP4 quant)
            std::vector<uint8_t> wal_f, wal_s;
            rand_nvfp4(N_al, I, rng, wal_f, wal_s);
            auto* dwal_f = dev_alloc_copy(wal_f);
            auto* dwal_s = dev_alloc_copy(wal_s);
            auto h_pw = rand_bf16(N_al, rng, 0.25f);
            auto h_nw = rand_bf16(N_al, rng, 0.25f);
            auto h_res = rand_bf16((size_t)M * N_al, rng, 0.35f);
            auto* d_pw = dev_alloc_copy(h_pw);
            auto* d_nw = dev_alloc_copy(h_nw);
            auto* d_res_ref = dev_alloc_copy(h_res);
            auto* d_res_fus = dev_alloc_copy(h_res);
            __nv_bfloat16 *d_al_bf16 = nullptr, *d_nr_ref = nullptr, *d_nr_fus = nullptr;
            uint8_t *d_fp4_ref = nullptr, *d_sc_ref = nullptr, *d_fp4_fus = nullptr, *d_sc_fus = nullptr;
            CHECK_CUDA(cudaMalloc(&d_al_bf16, (size_t)M * N_al * 2));
            CHECK_CUDA(cudaMalloc(&d_nr_ref, (size_t)M * N_al * 2));
            CHECK_CUDA(cudaMalloc(&d_nr_fus, (size_t)M * N_al * 2));
            CHECK_CUDA(cudaMalloc(&d_fp4_ref, (size_t)M * (N_al / 2)));
            CHECK_CUDA(cudaMalloc(&d_sc_ref, (size_t)M * (N_al / 16)));
            CHECK_CUDA(cudaMalloc(&d_fp4_fus, (size_t)M * (N_al / 2)));
            CHECK_CUDA(cudaMalloc(&d_sc_fus, (size_t)M * (N_al / 16)));

            // Unfused reference: SK=4 reduce into d_al_bf16 -> post_norm_res_pre_norm -> standalone quant
            ink::launch_mg_nvfp4_w4a4_tc_gemm(
                dact_fp4, dact_sc, dwal_f, dwal_s, gsd, d_al_bf16, d_sk_buf, sk_floats, M, N_al, I, st);
            ink::launch_mg_post_norm_res_pre_norm(
                d_al_bf16, d_pw, d_res_ref, d_nw, d_nr_ref, M, N_al, 1e-8f, 1e-5f, true, st);
            ink::launch_mg_quant_bf16_to_nvfp4_rowwise(d_nr_ref, d_fp4_ref, d_sc_ref, M, N_al, st);

            // Fused path: unreduced SK=4 -> post_norm_res_pre_norm_splitk with out_scale=gsd AND inline NVFP4 quant
            int unred_sk = 0;
            ink::launch_mg_nvfp4_w4a4_tc_gemm(
                dact_fp4, dact_sc, dwal_f, dwal_s, gsd, nullptr, d_sk_buf, sk_floats, M, N_al, I, st, &unred_sk);
            REQUIRE(unred_sk == 4);
            ink::launch_mg_post_norm_res_pre_norm_splitk(
                d_sk_buf, unred_sk, gsd, d_pw, d_res_fus, d_nw, d_nr_fus, M, N_al, 1e-8f, 1e-5f, true, st,
                nullptr, nullptr, d_fp4_fus, d_sc_fus);
            CHECK_CUDA(cudaStreamSynchronize(st));

            std::vector<__nv_bfloat16> h_r0((size_t)M * N_al), h_r1((size_t)M * N_al);
            std::vector<__nv_bfloat16> h_n0((size_t)M * N_al), h_n1((size_t)M * N_al);
            std::vector<uint8_t> hf0((size_t)M * (N_al / 2)), hf1((size_t)M * (N_al / 2));
            std::vector<uint8_t> hs0((size_t)M * (N_al / 16)), hs1((size_t)M * (N_al / 16));
            CHECK_CUDA(cudaMemcpy(h_r0.data(), d_res_ref, h_r0.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_r1.data(), d_res_fus, h_r1.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_n0.data(), d_nr_ref, h_n0.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_n1.data(), d_nr_fus, h_n1.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hf0.data(), d_fp4_ref, hf0.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hf1.data(), d_fp4_fus, hf1.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hs0.data(), d_sc_ref, hs0.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hs1.data(), d_sc_fus, hs1.size(), cudaMemcpyDeviceToHost));
            REQUIRE(count_bf16_bit_diffs(h_r0, h_r1) == 0);
            REQUIRE(count_bf16_bit_diffs(h_n0, h_n1) == 0);
            REQUIRE(hf0 == hf1);
            REQUIRE(hs0 == hs1);

            // Also verify non-splitk launch_mg_post_norm_res_pre_norm inline NVFP4 quant with nullptr next_norm_out
            // AND verify two-level act_pre_scale=64.0f bit-exact parity (fused vs standalone) + small-act precision!
            CHECK_CUDA(cudaMemcpy(d_res_fus, h_res.data(), h_res.size() * 2, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemsetAsync(d_fp4_fus, 0, hf1.size(), st));
            CHECK_CUDA(cudaMemsetAsync(d_sc_fus, 0, hs1.size(), st));
            ink::launch_mg_post_norm_res_pre_norm(
                d_al_bf16, d_pw, d_res_fus, d_nw, nullptr, M, N_al, 1e-8f, 1e-5f, true, st,
                nullptr, nullptr,
                false, nullptr, nullptr, 0, 0, nullptr, false, false,
                d_fp4_fus, d_sc_fus);
            CHECK_CUDA(cudaStreamSynchronize(st));
            CHECK_CUDA(cudaMemcpy(hf1.data(), d_fp4_fus, hf1.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hs1.data(), d_sc_fus, hs1.size(), cudaMemcpyDeviceToHost));
            REQUIRE(hf0 == hf1);
            REQUIRE(hs0 == hs1);

            // Two-level act_pre_scale=64.0f bit-exact parity: fused post_norm_res_pre_norm_splitk vs standalone quant
            constexpr float kAlpha = 64.0f;
            CHECK_CUDA(cudaMemcpy(d_res_fus, h_res.data(), h_res.size() * 2, cudaMemcpyHostToDevice));
            ink::launch_mg_quant_bf16_to_nvfp4_rowwise(d_nr_ref, d_fp4_ref, d_sc_ref, M, N_al, st, kAlpha);
            ink::launch_mg_post_norm_res_pre_norm_splitk(
                d_sk_buf, unred_sk, gsd, d_pw, d_res_fus, d_nw, nullptr, M, N_al, 1e-8f, 1e-5f, true, st,
                nullptr, nullptr, d_fp4_fus, d_sc_fus, kAlpha);
            CHECK_CUDA(cudaStreamSynchronize(st));
            CHECK_CUDA(cudaMemcpy(hf0.data(), d_fp4_ref, hf0.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hf1.data(), d_fp4_fus, hf1.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hs0.data(), d_sc_ref, hs0.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hs1.data(), d_sc_fus, hs1.size(), cudaMemcpyDeviceToHost));
            REQUIRE(hf0 == hf1);
            REQUIRE(hs0 == hs1);

            // Verify small-magnitude gated-attention activation (0.015 scale -> E4M3 subnormal at alpha=1.0)
            // recovers >0.992 cosine under alpha=64.0f with global_scale/alpha epilogue!
            {
                auto h_small = rand_bf16((size_t)M * I, rng, 0.015f);
                auto ref_small = cpu_nvfp4_gemm_f32(h_small, wal_f, wal_s, gsd, M, N_al, I);
                std::vector<__nv_bfloat16> ref_small_bf(ref_small.size());
                for (size_t idx = 0; idx < ref_small.size(); ++idx) ref_small_bf[idx] = __float2bfloat16(ref_small[idx]);
                auto* d_sm = dev_alloc_copy(h_small);
                uint8_t *d_sm_fp4 = nullptr, *d_sm_sc = nullptr;
                __nv_bfloat16 *d_sm_o1 = nullptr, *d_sm_o64 = nullptr;
                CHECK_CUDA(cudaMalloc(&d_sm_fp4, (size_t)M * (I / 2)));
                CHECK_CUDA(cudaMalloc(&d_sm_sc, (size_t)M * (I / 16)));
                CHECK_CUDA(cudaMalloc(&d_sm_o1, (size_t)M * N_al * 2));
                CHECK_CUDA(cudaMalloc(&d_sm_o64, (size_t)M * N_al * 2));
                ink::launch_mg_quant_bf16_to_nvfp4_rowwise(d_sm, d_sm_fp4, d_sm_sc, M, I, st, 1.0f);
                ink::launch_mg_nvfp4_w4a4_tc_gemm(
                    d_sm_fp4, d_sm_sc, dwal_f, dwal_s, gsd, d_sm_o1, d_sk_buf, sk_floats, M, N_al, I, st);
                ink::launch_mg_quant_bf16_to_nvfp4_rowwise(d_sm, d_sm_fp4, d_sm_sc, M, I, st, kAlpha);
                ink::launch_mg_nvfp4_w4a4_tc_gemm(
                    d_sm_fp4, d_sm_sc, dwal_f, dwal_s, gsd / kAlpha, d_sm_o64, d_sk_buf, sk_floats, M, N_al, I, st);
                CHECK_CUDA(cudaStreamSynchronize(st));
                std::vector<__nv_bfloat16> ho1((size_t)M * N_al), ho64((size_t)M * N_al);
                CHECK_CUDA(cudaMemcpy(ho1.data(), d_sm_o1, ho1.size() * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(ho64.data(), d_sm_o64, ho64.size() * 2, cudaMemcpyDeviceToHost));
                const double cos_a1 = bf16_cosine_sim(ref_small_bf, ho1);
                const double cos_a64 = bf16_cosine_sim(ref_small_bf, ho64);
                REQUIRE(cos_a64 > 0.990 && cos_a64 > cos_a1);
                cudaFree(d_sm); cudaFree(d_sm_fp4); cudaFree(d_sm_sc); cudaFree(d_sm_o1); cudaFree(d_sm_o64);
            }

            // Dynamic per-row two-level NVFP4 (act_scale=2): mixed magnitudes across rows
            // (row 0 = 0.004 tiny O_proj scale, row 1 = 400.0 huge outlier scale, row 2 = exact 0.0,
            //  row 3..M-1 = 1.0 normal) -> zero underflow, zero clipping, zero NaN, and exact fused
            // Split-K -> PostNorm+PreNorm -> dynamic next_norm_inv_alpha non-aliasing handoff!
            {
                auto h_mix = rand_bf16((size_t)M * I, rng, 1.0f);
                for (int k = 0; k < I; ++k) {
                    h_mix[(size_t)0 * I + k] = __float2bfloat16(__bfloat162float(h_mix[(size_t)0 * I + k]) * 0.004f);
                    if (M > 1) h_mix[(size_t)1 * I + k] = __float2bfloat16(__bfloat162float(h_mix[(size_t)1 * I + k]) * 400.0f);
                    if (M > 2) h_mix[(size_t)2 * I + k] = __float2bfloat16(0.0f);
                }
                auto ref_mix = cpu_nvfp4_gemm_f32(h_mix, wal_f, wal_s, gsd, M, N_al, I);
                std::vector<__nv_bfloat16> ref_mix_bf(ref_mix.size());
                for (size_t idx = 0; idx < ref_mix.size(); ++idx) ref_mix_bf[idx] = __float2bfloat16(ref_mix[idx]);

                auto* d_mix = dev_alloc_copy(h_mix);
                uint8_t *d_m_fp4 = nullptr, *d_m_sc = nullptr;
                __nv_bfloat16 *d_m_sk4 = nullptr, *d_m_sk1 = nullptr;
                float *d_inv_a = nullptr, *d_inv_b = nullptr, *d_inv_ref = nullptr;
                CHECK_CUDA(cudaMalloc(&d_m_fp4, (size_t)M * (I / 2)));
                CHECK_CUDA(cudaMalloc(&d_m_sc, (size_t)M * (I / 16)));
                CHECK_CUDA(cudaMalloc(&d_m_sk4, (size_t)M * N_al * 2));
                CHECK_CUDA(cudaMalloc(&d_m_sk1, (size_t)M * N_al * 2));
                CHECK_CUDA(cudaMalloc(&d_inv_a, 16u * sizeof(float)));
                CHECK_CUDA(cudaMalloc(&d_inv_b, 16u * sizeof(float)));
                CHECK_CUDA(cudaMalloc(&d_inv_ref, 16u * sizeof(float)));

                ink::launch_mg_quant_bf16_to_nvfp4_rowwise(d_mix, d_m_fp4, d_m_sc, M, I, st, 1.0f, d_inv_a);
                // Test standalone SK=4 reduce with row_scale
                ink::launch_mg_nvfp4_w4a4_tc_gemm(
                    d_m_fp4, d_m_sc, dwal_f, dwal_s, gsd, d_m_sk4, d_sk_buf, sk_floats, M, N_al, I, st, nullptr, d_inv_a);
                // Test SK=1 direct epilogue with row_scale
                ink::launch_mg_nvfp4_w4a4_tc_gemm(
                    d_m_fp4, d_m_sc, dwal_f, dwal_s, gsd, d_m_sk1, nullptr, 0, M, N_al, I, st, nullptr, d_inv_a);
                // Test fused SK=4 -> post_norm_res_pre_norm_splitk (sk_row_scale = d_inv_a, next_norm_inv_alpha = d_inv_b)
                int dyn_unred_sk = 0;
                ink::launch_mg_nvfp4_w4a4_tc_gemm(
                    d_m_fp4, d_m_sc, dwal_f, dwal_s, gsd, d_m_sk4, d_sk_buf, sk_floats, M, N_al, I, st, &dyn_unred_sk, d_inv_a);
                REQUIRE(dyn_unred_sk == 4);
                CHECK_CUDA(cudaMemcpy(d_res_ref, h_res.data(), h_res.size() * 2, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_res_fus, h_res.data(), h_res.size() * 2, cudaMemcpyHostToDevice));
                ink::launch_mg_post_norm_res_pre_norm(
                    d_m_sk4, d_pw, d_res_ref, d_nw, d_nr_ref, M, N_al, 1e-8f, 1e-5f, true, st);
                ink::launch_mg_quant_bf16_to_nvfp4_rowwise(d_nr_ref, d_fp4_ref, d_sc_ref, M, N_al, st, 1.0f, d_inv_ref);
                ink::launch_mg_post_norm_res_pre_norm_splitk(
                    d_sk_buf, dyn_unred_sk, gsd, d_pw, d_res_fus, d_nw, nullptr, M, N_al, 1e-8f, 1e-5f, true, st,
                    nullptr, nullptr, d_fp4_fus, d_sc_fus, 1.0f, d_inv_a, d_inv_b);
                CHECK_CUDA(cudaStreamSynchronize(st));

                std::vector<__nv_bfloat16> hsk4((size_t)M * N_al), hsk1((size_t)M * N_al);
                CHECK_CUDA(cudaMemcpy(hsk4.data(), d_m_sk4, hsk4.size() * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hsk1.data(), d_m_sk1, hsk1.size() * 2, cudaMemcpyDeviceToHost));
                for (int r = 0; r < M; ++r) {
                    std::vector<__nv_bfloat16> rr(ref_mix_bf.begin() + (size_t)r * N_al, ref_mix_bf.begin() + (size_t)(r + 1) * N_al);
                    std::vector<__nv_bfloat16> o4(hsk4.begin() + (size_t)r * N_al, hsk4.begin() + (size_t)(r + 1) * N_al);
                    std::vector<__nv_bfloat16> o1(hsk1.begin() + (size_t)r * N_al, hsk1.begin() + (size_t)(r + 1) * N_al);
                    if (r == 2) {
                        for (int j = 0; j < N_al; ++j) {
                            REQUIRE(__bfloat162float(o4[j]) == 0.0f);
                            REQUIRE(__bfloat162float(o1[j]) == 0.0f);
                        }
                    } else {
                        const double c4 = bf16_cosine_sim(rr, o4);
                        const double c1 = bf16_cosine_sim(rr, o1);
                        REQUIRE(c4 > 0.990 && c1 > 0.990);
                    }
                }
                // Fused PostNorm+PreNorm dynamic quant must match standalone dynamic quant bit-for-bit!
                CHECK_CUDA(cudaMemcpy(hf0.data(), d_fp4_ref, hf0.size(), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hf1.data(), d_fp4_fus, hf1.size(), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hs0.data(), d_sc_ref, hs0.size(), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hs1.data(), d_sc_fus, hs1.size(), cudaMemcpyDeviceToHost));
                std::vector<float> h_inv_b(M), h_inv_ref(M);
                CHECK_CUDA(cudaMemcpy(h_inv_b.data(), d_inv_b, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_inv_ref.data(), d_inv_ref, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost));
                REQUIRE(hf0 == hf1);
                REQUIRE(hs0 == hs1);
                for (int r = 0; r < M; ++r) {
                    REQUIRE(h_inv_b[r] == h_inv_ref[r]);
                }
                // Also verify non-splitk launch_mg_post_norm_res_pre_norm with next_norm_inv_alpha != nullptr
                CHECK_CUDA(cudaMemcpy(d_res_fus, h_res.data(), h_res.size() * 2, cudaMemcpyHostToDevice));
                ink::launch_mg_post_norm_res_pre_norm(
                    d_m_sk4, d_pw, d_res_fus, d_nw, nullptr, M, N_al, 1e-8f, 1e-5f, true, st,
                    nullptr, nullptr,
                    false, nullptr, nullptr, 0, 0, nullptr, false, false,
                    d_fp4_fus, d_sc_fus, 1.0f, d_inv_b);
                CHECK_CUDA(cudaStreamSynchronize(st));
                std::vector<float> h_inv_ns(M);
                CHECK_CUDA(cudaMemcpy(h_inv_ns.data(), d_inv_b, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost));
                for (int r = 0; r < M; ++r) {
                    REQUIRE(std::isfinite(h_inv_ns[r]) && h_inv_ns[r] > 0.0f);
                    REQUIRE(std::fabs(h_inv_ns[r] - h_inv_ref[r]) <= 0.01f * std::max(h_inv_ref[r], 1e-6f));
                }

                // Also verify two-pass dynamic quantizer (K=6656 > 4096) + QKVG + lm_head + GateUp BN32 (SK1 & SK2) with row_scale!
                const int K_big = 6656;
                auto h_big = rand_bf16((size_t)M * K_big, rng, 1.0f);
                for (int k = 0; k < K_big; ++k) {
                    h_big[(size_t)0 * K_big + k] = __float2bfloat16(__bfloat162float(h_big[(size_t)0 * K_big + k]) * 0.005f);
                    if (M > 1) h_big[(size_t)1 * K_big + k] = __float2bfloat16(__bfloat162float(h_big[(size_t)1 * K_big + k]) * 300.0f);
                }
                auto* d_big = dev_alloc_copy(h_big);
                uint8_t *d_bfp4 = nullptr, *d_bsc = nullptr;
                CHECK_CUDA(cudaMalloc(&d_bfp4, (size_t)M * (K_big / 2)));
                CHECK_CUDA(cudaMalloc(&d_bsc, (size_t)M * (K_big / 16)));
                ink::launch_mg_quant_bf16_to_nvfp4_rowwise(d_big, d_bfp4, d_bsc, M, K_big, st, 1.0f, d_inv_a);
                std::vector<uint8_t> wlm_f, wlm_s, wu2_f, wu2_s;
                const float gslm = 0.02f;
                const float gsu2 = 0.015f;
                const int V_t = 192;
                rand_nvfp4(V_t, K_big, rng, wlm_f, wlm_s);
                rand_nvfp4(V_t, K_big, rng, wu2_f, wu2_s);
                auto ref_lm = cpu_nvfp4_gemm_f32(h_big, wlm_f, wlm_s, gslm, M, V_t, K_big);
                auto ref_u2 = cpu_nvfp4_gemm_f32(h_big, wu2_f, wu2_s, gsu2, M, V_t, K_big);
                auto *dwlm_f = dev_alloc_copy(wlm_f), *dwlm_s = dev_alloc_copy(wlm_s);
                auto *dwu2_f = dev_alloc_copy(wu2_f), *dwu2_s = dev_alloc_copy(wu2_s);
                float* d_lm_out = nullptr;
                CHECK_CUDA(cudaMalloc(&d_lm_out, (size_t)M * V_t * sizeof(float)));
                ink::launch_mg_nvfp4_lm_head_softcap_w4a4_tc(
                    d_bfp4, d_bsc, dwlm_f, dwlm_s, gslm, 1.0f, 0.0f, d_lm_out, M, V_t, K_big, st, d_inv_a);
                CHECK_CUDA(cudaStreamSynchronize(st));
                std::vector<float> h_lm_out((size_t)M * V_t);
                CHECK_CUDA(cudaMemcpy(h_lm_out.data(), d_lm_out, h_lm_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
                for (int r = 0; r < M; ++r) {
                    double dot = 0.0, na = 0.0, nb = 0.0;
                    for (int v = 0; v < V_t; ++v) {
                        const double a = ref_lm[(size_t)r * V_t + v];
                        const double b = h_lm_out[(size_t)r * V_t + v];
                        dot += a * b; na += a * a; nb += b * b;
                    }
                    const double cos_lm = dot / std::sqrt(std::max(1e-30, na * nb));
                    REQUIRE(cos_lm > 0.990);
                }

                // Also verify QKVG and GateUp BN32 (SK1 & SK2) with dynamic row_scale (d_inv_a)
                __nv_bfloat16 *d_q_t = nullptr, *d_k_t = nullptr, *d_v_t = nullptr, *d_g_t = nullptr;
                CHECK_CUDA(cudaMalloc(&d_q_t, (size_t)M * V_t * 2));
                CHECK_CUDA(cudaMalloc(&d_k_t, (size_t)M * V_t * 2));
                CHECK_CUDA(cudaMalloc(&d_v_t, (size_t)M * V_t * 2));
                CHECK_CUDA(cudaMalloc(&d_g_t, (size_t)M * V_t * 2));
                ink::launch_mg_nvfp4_qkvg_w4a4_tc(
                    d_bfp4, d_bsc,
                    dwlm_f, dwlm_s, gslm, V_t, d_q_t,
                    dwu2_f, dwu2_s, gsu2, V_t, d_k_t,
                    dwlm_f, dwlm_s, gslm, V_t, d_v_t,
                    dwu2_f, dwu2_s, gsu2, V_t, d_g_t,
                    nullptr, 0, M, K_big, st, d_inv_a);
                __nv_bfloat16 *d_gu1 = nullptr, *d_gu2 = nullptr;
                float* d_gusk = nullptr;
                const size_t gu_sk_floats = 4u * (size_t)M * (size_t)V_t;
                CHECK_CUDA(cudaMalloc(&d_gu1, (size_t)M * V_t * 2));
                CHECK_CUDA(cudaMalloc(&d_gu2, (size_t)M * V_t * 2));
                CHECK_CUDA(cudaMalloc(&d_gusk, gu_sk_floats * sizeof(float)));
                ink::launch_mg_nvfp4_gate_up_swiglu_w4a4_tc(
                    nullptr, d_bfp4, d_bsc,
                    dwlm_f, dwlm_s, gslm, dwu2_f, dwu2_s, gsu2,
                    nullptr, nullptr, d_gu1, M, V_t, K_big, st, nullptr, 0, 1.0f, 1.0f, d_inv_a);
                ink::launch_mg_nvfp4_gate_up_swiglu_w4a4_tc(
                    nullptr, d_bfp4, d_bsc,
                    dwlm_f, dwlm_s, gslm, dwu2_f, dwu2_s, gsu2,
                    nullptr, nullptr, d_gu2, M, V_t, K_big, st, d_gusk, gu_sk_floats, 1.0f, 1.0f, d_inv_a);
                CHECK_CUDA(cudaStreamSynchronize(st));
                std::vector<__nv_bfloat16> hq_t((size_t)M * V_t), hk_t((size_t)M * V_t), hv_t((size_t)M * V_t), hg_t((size_t)M * V_t);
                std::vector<__nv_bfloat16> hgu1((size_t)M * V_t), hgu2((size_t)M * V_t);
                CHECK_CUDA(cudaMemcpy(hq_t.data(), d_q_t, hq_t.size() * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hk_t.data(), d_k_t, hk_t.size() * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hv_t.data(), d_v_t, hv_t.size() * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hg_t.data(), d_g_t, hg_t.size() * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hgu1.data(), d_gu1, hgu1.size() * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hgu2.data(), d_gu2, hgu2.size() * 2, cudaMemcpyDeviceToHost));
                std::vector<__nv_bfloat16> ref_lm_bf(ref_lm.size()), ref_u2_bf(ref_u2.size()), ref_sw_bf(ref_lm.size());
                for (size_t idx = 0; idx < ref_lm.size(); ++idx) {
                    const float g = ref_lm[idx];
                    const float u = ref_u2[idx];
                    ref_lm_bf[idx] = __float2bfloat16(g);
                    ref_u2_bf[idx] = __float2bfloat16(u);
                    ref_sw_bf[idx] = __float2bfloat16((g / (1.0f + std::exp(-g))) * u);
                }
                for (int r = 0; r < M; ++r) {
                    std::vector<__nv_bfloat16> rq(ref_lm_bf.begin() + (size_t)r * V_t, ref_lm_bf.begin() + (size_t)(r + 1) * V_t);
                    std::vector<__nv_bfloat16> ru(ref_u2_bf.begin() + (size_t)r * V_t, ref_u2_bf.begin() + (size_t)(r + 1) * V_t);
                    std::vector<__nv_bfloat16> oq(hq_t.begin() + (size_t)r * V_t, hq_t.begin() + (size_t)(r + 1) * V_t);
                    std::vector<__nv_bfloat16> ok(hk_t.begin() + (size_t)r * V_t, hk_t.begin() + (size_t)(r + 1) * V_t);
                    std::vector<__nv_bfloat16> ov(hv_t.begin() + (size_t)r * V_t, hv_t.begin() + (size_t)(r + 1) * V_t);
                    std::vector<__nv_bfloat16> og(hg_t.begin() + (size_t)r * V_t, hg_t.begin() + (size_t)(r + 1) * V_t);
                    REQUIRE(bf16_cosine_sim(rq, oq) > 0.990);
                    REQUIRE(bf16_cosine_sim(ru, ok) > 0.990);
                    REQUIRE(bf16_cosine_sim(rq, ov) > 0.990);
                    REQUIRE(bf16_cosine_sim(ru, og) > 0.990);
                    std::vector<__nv_bfloat16> rsw(ref_sw_bf.begin() + (size_t)r * V_t, ref_sw_bf.begin() + (size_t)(r + 1) * V_t);
                    std::vector<__nv_bfloat16> og1(hgu1.begin() + (size_t)r * V_t, hgu1.begin() + (size_t)(r + 1) * V_t);
                    std::vector<__nv_bfloat16> og2(hgu2.begin() + (size_t)r * V_t, hgu2.begin() + (size_t)(r + 1) * V_t);
                    REQUIRE(bf16_cosine_sim(rsw, og1) > 0.980);
                    REQUIRE(bf16_cosine_sim(og1, og2) > 0.9999);
                }
                cudaFree(d_q_t); cudaFree(d_k_t); cudaFree(d_v_t); cudaFree(d_g_t);
                cudaFree(d_gu1); cudaFree(d_gu2); cudaFree(d_gusk);
                cudaFree(dwu2_f); cudaFree(dwu2_s);

                cudaFree(d_big); cudaFree(d_bfp4); cudaFree(d_bsc);
                cudaFree(dwlm_f); cudaFree(dwlm_s); cudaFree(d_lm_out);
                cudaFree(d_mix); cudaFree(d_m_fp4); cudaFree(d_m_sc);
                cudaFree(d_m_sk4); cudaFree(d_m_sk1);
                cudaFree(d_inv_a); cudaFree(d_inv_b); cudaFree(d_inv_ref);
            }

            cudaFree(dwal_f); cudaFree(dwal_s);
            cudaFree(d_pw); cudaFree(d_nw);
            cudaFree(d_res_ref); cudaFree(d_res_fus);
            cudaFree(d_al_bf16); cudaFree(d_nr_ref); cudaFree(d_nr_fus);
            cudaFree(d_fp4_ref); cudaFree(d_sc_ref); cudaFree(d_fp4_fus); cudaFree(d_sc_fus);
        }

        // 5. Verify fused QKVG COAL256 (0 bit_diff vs 4x SK=1 gemm) and fused lm_head+softcap COAL256 vs FP32 ref
        {
            const int Qdim = 256;
            const int KVdim = 140; // non-multiple of 32 (BN=32) -> exercises partial/OOB warp tails
            const int V_lm = 516;  // non-multiple of 48 (BN=48) -> exercises partial/OOB warp tails
            std::vector<uint8_t> wq_f, wq_s, wk_f, wk_s, wv_f, wv_s, wgt_f, wgt_s, wlm_f, wlm_s;
            rand_nvfp4(Qdim, D, rng, wq_f, wq_s);
            rand_nvfp4(KVdim, D, rng, wk_f, wk_s);
            rand_nvfp4(KVdim, D, rng, wv_f, wv_s);
            rand_nvfp4(Qdim, D, rng, wgt_f, wgt_s);
            rand_nvfp4(V_lm, D, rng, wlm_f, wlm_s);
            auto* dwq_f = dev_alloc_copy(wq_f); auto* dwq_s = dev_alloc_copy(wq_s);
            auto* dwk_f = dev_alloc_copy(wk_f); auto* dwk_s = dev_alloc_copy(wk_s);
            auto* dwv_f = dev_alloc_copy(wv_f); auto* dwv_s = dev_alloc_copy(wv_s);
            auto* dwgt_f = dev_alloc_copy(wgt_f); auto* dwgt_s = dev_alloc_copy(wgt_s);
            auto* dwlm_f = dev_alloc_copy(wlm_f); auto* dwlm_s = dev_alloc_copy(wlm_s);

            __nv_bfloat16 *dq_ref = nullptr, *dk_ref = nullptr, *dv_ref = nullptr, *dgt_ref = nullptr;
            __nv_bfloat16 *dq_fus = nullptr, *dk_fus = nullptr, *dv_fus = nullptr, *dgt_fus = nullptr;
            float* d_logits = nullptr;
            CHECK_CUDA(cudaMalloc(&dq_ref, (size_t)M * Qdim * 2));
            CHECK_CUDA(cudaMalloc(&dk_ref, (size_t)M * KVdim * 2));
            CHECK_CUDA(cudaMalloc(&dv_ref, (size_t)M * KVdim * 2));
            CHECK_CUDA(cudaMalloc(&dgt_ref, (size_t)M * Qdim * 2));
            CHECK_CUDA(cudaMalloc(&dq_fus, (size_t)M * Qdim * 2));
            CHECK_CUDA(cudaMalloc(&dk_fus, (size_t)M * KVdim * 2));
            CHECK_CUDA(cudaMalloc(&dv_fus, (size_t)M * KVdim * 2));
            CHECK_CUDA(cudaMalloc(&dgt_fus, (size_t)M * Qdim * 2));
            CHECK_CUDA(cudaMalloc(&d_logits, (size_t)M * V_lm * sizeof(float)));

            ink::launch_mg_quant_bf16_to_nvfp4_rowwise(dx, dx_fp4, dx_sc, M, D, st);
            ink::launch_mg_nvfp4_w4a4_tc_gemm(dx_fp4, dx_sc, dwq_f, dwq_s, 0.21f, dq_ref, nullptr, 0, M, Qdim, D, st);
            ink::launch_mg_nvfp4_w4a4_tc_gemm(dx_fp4, dx_sc, dwk_f, dwk_s, 0.19f, dk_ref, nullptr, 0, M, KVdim, D, st);
            ink::launch_mg_nvfp4_w4a4_tc_gemm(dx_fp4, dx_sc, dwv_f, dwv_s, 0.23f, dv_ref, nullptr, 0, M, KVdim, D, st);
            ink::launch_mg_nvfp4_w4a4_tc_gemm(dx_fp4, dx_sc, dwgt_f, dwgt_s, 0.17f, dgt_ref, nullptr, 0, M, Qdim, D, st);

            ink::launch_mg_nvfp4_qkvg_w4a4_tc(
                dx_fp4, dx_sc,
                dwq_f, dwq_s, 0.21f, Qdim, dq_fus,
                dwk_f, dwk_s, 0.19f, KVdim, dk_fus,
                dwv_f, dwv_s, 0.23f, KVdim, dv_fus,
                dwgt_f, dwgt_s, 0.17f, Qdim, dgt_fus,
                nullptr, 0, M, D, st);

            const float lm_gs = 0.20f;
            const float out_mult = 0.5f;
            const float softcap = 30.0f;
            ink::launch_mg_nvfp4_lm_head_softcap_w4a4_tc(
                dx_fp4, dx_sc, dwlm_f, dwlm_s, lm_gs, out_mult, softcap, d_logits, M, V_lm, D, st);
            CHECK_CUDA(cudaStreamSynchronize(st));

            auto check_eq_bf16 = [](const __nv_bfloat16* da, const __nv_bfloat16* db, size_t n) {
                std::vector<__nv_bfloat16> ha(n), hb(n);
                CHECK_CUDA(cudaMemcpy(ha.data(), da, n * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hb.data(), db, n * 2, cudaMemcpyDeviceToHost));
                REQUIRE(count_bf16_bit_diffs(ha, hb) == 0);
            };
            check_eq_bf16(dq_ref, dq_fus, (size_t)M * Qdim);
            check_eq_bf16(dk_ref, dk_fus, (size_t)M * KVdim);
            check_eq_bf16(dv_ref, dv_fus, (size_t)M * KVdim);
            check_eq_bf16(dgt_ref, dgt_fus, (size_t)M * Qdim);

            auto ref_lm_raw = cpu_nvfp4_gemm_f32(hx, wlm_f, wlm_s, lm_gs, M, V_lm, D);
            std::vector<float> ref_lm(ref_lm_raw.size()), got_lm(ref_lm_raw.size());
            for (size_t i = 0; i < ref_lm.size(); ++i) {
                ref_lm[i] = softcap * std::tanh(ref_lm_raw[i] * (out_mult / softcap));
            }
            CHECK_CUDA(cudaMemcpy(got_lm.data(), d_logits, got_lm.size() * sizeof(float), cudaMemcpyDeviceToHost));
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < ref_lm.size(); ++i) {
                dot += (double)ref_lm[i] * (double)got_lm[i];
                na += (double)ref_lm[i] * (double)ref_lm[i];
                nb += (double)got_lm[i] * (double)got_lm[i];
            }
            const double cos_lm = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
            REQUIRE(cos_lm > 0.985);

            cudaFree(dwq_f); cudaFree(dwq_s); cudaFree(dwk_f); cudaFree(dwk_s);
            cudaFree(dwv_f); cudaFree(dwv_s); cudaFree(dwgt_f); cudaFree(dwgt_s);
            cudaFree(dwlm_f); cudaFree(dwlm_s);
            cudaFree(dq_ref); cudaFree(dk_ref); cudaFree(dv_ref); cudaFree(dgt_ref);
            cudaFree(dq_fus); cudaFree(dk_fus); cudaFree(dv_fus); cudaFree(dgt_fus);
            cudaFree(d_logits);
        }

        printf("[PASS] W4C FFN_W4A4_TC multi-warp (M=%d, COAL256 K=256 sm_120a m16n8k64): gate_up cos=%.5f (SK2=%.6f), "
               "down SK1/SK4 cos=%.5f/%.5f, FFN e2e cos=%.5f (SK2=%.5f), CUDA Graph=0 bit_diff, fused SK4 PostNorm=0 bit_diff, QKVG=0 bit_diff, lm_head OK\n",
               M, cos_swiglu, cos_swiglu_sk2, cos_down_sk1, cos_down_sk4, cos_ffn_e2e, cos_ffn_e2e_sk2);

        CHECK_CUDA(cudaGraphExecDestroy(exec));
        cudaFree(dx); cudaFree(d_ref_swiglu);
        cudaFree(dx_fp4); cudaFree(dx_sc);
        cudaFree(dact_fp4); cudaFree(dact_sc); cudaFree(dact_sk2_fp4); cudaFree(dact_sk2_sc);
        cudaFree(d_ref_act_fp4); cudaFree(d_ref_act_sc);
        cudaFree(dact_bf16); cudaFree(dact_sk2_bf16);
        cudaFree(ddn_sk1); cudaFree(ddn_sk4);
        cudaFree(ddn_e2e_eager); cudaFree(ddn_e2e_sk2); cudaFree(ddn_e2e_graph);
        cudaFree(d_sk_buf); cudaFree(d_gu_sk_buf);
    }

    cudaFree(dwg_f); cudaFree(dwg_s); cudaFree(dwu_f); cudaFree(dwu_s); cudaFree(dwd_f); cudaFree(dwd_s);

    // Also exercise half-CTA tail (I_tail = 528, 528 % 32 == 16 -> warps 2..3 & qb=1 OOB!) for both SK=1 & SK=2
    {
        const int I_tail = 528;
        std::vector<uint8_t> tg_f, tg_s, tu_f, tu_s;
        rand_nvfp4(I_tail, D, rng, tg_f, tg_s);
        rand_nvfp4(I_tail, D, rng, tu_f, tu_s);
        auto* dtg_f = dev_alloc_copy(tg_f); auto* dtg_s = dev_alloc_copy(tg_s);
        auto* dtu_f = dev_alloc_copy(tu_f); auto* dtu_s = dev_alloc_copy(tu_s);

        auto dequant_nvfp4_to_bf16 = [](const std::vector<uint8_t>& fp4, const std::vector<uint8_t>& sc, int M_r, int N_c) {
            std::vector<__nv_bfloat16> out((size_t)M_r * (size_t)N_c);
            const int n_blks = N_c >> 4;
            for (int m = 0; m < M_r; ++m) {
                for (int b = 0; b < n_blks; ++b) {
                    const float s = ink::muse_glimmer_e4m3_branchless(sc[(size_t)m * n_blks + b]);
                    for (int i = 0; i < 8; ++i) {
                        const uint8_t byte = fp4[(size_t)m * (N_c >> 1) + b * 8 + i];
                        out[(size_t)m * N_c + b * 16 + 2 * i + 0] = __float2bfloat16(host_e2m1(byte & 0xFu) * s);
                        out[(size_t)m * N_c + b * 16 + 2 * i + 1] = __float2bfloat16(host_e2m1((byte >> 4) & 0xFu) * s);
                    }
                }
            }
            return out;
        };

        for (int M : {16, 5}) {
            auto hx = rand_bf16((size_t)M * D, rng, 0.5f);
            auto ref_g = cpu_nvfp4_gemm_f32(hx, tg_f, tg_s, gsg, M, I_tail, D);
            auto ref_u = cpu_nvfp4_gemm_f32(hx, tu_f, tu_s, gsu, M, I_tail, D);
            std::vector<__nv_bfloat16> ref_bf16((size_t)M * I_tail);
            for (size_t i = 0; i < ref_bf16.size(); ++i) {
                const float g = ref_g[i];
                ref_bf16[i] = __float2bfloat16((g / (1.0f + std::exp(-g))) * ref_u[i]);
            }
            auto* dx = dev_alloc_copy(hx);
            uint8_t *dx_fp4, *dx_sc, *da1_fp4, *da1_sc, *da2_fp4, *da2_sc;
            __nv_bfloat16 *da1_bf16, *da2_bf16;
            float* d_gu_sk;
            const size_t gu_sk_floats = 4u * (size_t)M * (size_t)I_tail;
            CHECK_CUDA(cudaMalloc(&dx_fp4, (size_t)M * (D / 2)));
            CHECK_CUDA(cudaMalloc(&dx_sc, (size_t)M * (D / 16)));
            CHECK_CUDA(cudaMalloc(&da1_fp4, (size_t)M * (I_tail / 2)));
            CHECK_CUDA(cudaMalloc(&da1_sc, (size_t)M * (I_tail / 16)));
            CHECK_CUDA(cudaMalloc(&da2_fp4, (size_t)M * (I_tail / 2)));
            CHECK_CUDA(cudaMalloc(&da2_sc, (size_t)M * (I_tail / 16)));
            CHECK_CUDA(cudaMalloc(&da1_bf16, (size_t)M * I_tail * 2));
            CHECK_CUDA(cudaMalloc(&da2_bf16, (size_t)M * I_tail * 2));
            CHECK_CUDA(cudaMalloc(&d_gu_sk, gu_sk_floats * sizeof(float)));

            ink::launch_mg_nvfp4_gate_up_swiglu_w4a4_tc(
                dx, dx_fp4, dx_sc, dtg_f, dtg_s, gsg, dtu_f, dtu_s, gsu,
                da1_fp4, da1_sc, da1_bf16, M, I_tail, D, st, nullptr, 0);
            ink::launch_mg_nvfp4_gate_up_swiglu_w4a4_tc(
                dx, dx_fp4, dx_sc, dtg_f, dtg_s, gsg, dtu_f, dtu_s, gsu,
                da2_fp4, da2_sc, da2_bf16, M, I_tail, D, st, d_gu_sk, gu_sk_floats);
            CHECK_CUDA(cudaStreamSynchronize(st));

            std::vector<__nv_bfloat16> hb1((size_t)M * I_tail), hb2((size_t)M * I_tail);
            std::vector<uint8_t> hf1((size_t)M * (I_tail / 2)), hs1((size_t)M * (I_tail / 16));
            std::vector<uint8_t> hf2((size_t)M * (I_tail / 2)), hs2((size_t)M * (I_tail / 16));
            CHECK_CUDA(cudaMemcpy(hb1.data(), da1_bf16, hb1.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hb2.data(), da2_bf16, hb2.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hf1.data(), da1_fp4, hf1.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hs1.data(), da1_sc, hs1.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hf2.data(), da2_fp4, hf2.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hs2.data(), da2_sc, hs2.size(), cudaMemcpyDeviceToHost));

            auto dq1 = dequant_nvfp4_to_bf16(hf1, hs1, M, I_tail);
            auto dq2 = dequant_nvfp4_to_bf16(hf2, hs2, M, I_tail);
            REQUIRE(bf16_cosine_sim(ref_bf16, hb1) > 0.96);
            REQUIRE(bf16_cosine_sim(hb1, hb2) > 0.99999);
            REQUIRE(bf16_cosine_sim(ref_bf16, dq1) > 0.95);
            REQUIRE(bf16_cosine_sim(dq1, dq2) > 0.9999);

            cudaFree(dx); cudaFree(dx_fp4); cudaFree(dx_sc);
            cudaFree(da1_fp4); cudaFree(da1_sc); cudaFree(da2_fp4); cudaFree(da2_sc);
            cudaFree(da1_bf16); cudaFree(da2_bf16); cudaFree(d_gu_sk);
        }
        printf("[PASS] W4C FFN_W4A4_TC half-CTA tail (I=528, M=16 & M=5, SK=1 & SK=2): BF16 & NVFP4 dequant verified\n");
        cudaFree(dtg_f); cudaFree(dtg_s); cudaFree(dtu_f); cudaFree(dtu_s);
    }
}

void test_w3c_fast_epilogue(cudaStream_t st, std::mt19937& rng) {
    // 1. Fused Greedy lm_head -> Argmax (BF16 and COAL256_V2 half paths) vs softcap + argmax_f32
    //    Test both M=16 (full tile) and M=5 (<8 partial tile) + deterministic winning tie-break!
    for (int M : {16, 5}) {
        const int V = 4100, K = 512; // 4100 % 48 != 0 to test tail CTA!
        auto hx = rand_bf16((size_t)M * K, rng, 0.25f);
        std::vector<uint8_t> w_f, w_s;
        rand_nvfp4(V, K, rng, w_f, w_s);
        // Deterministically plant an identical winning pair at rows 123 and 3000 for row 0
        // (sign-aligned to hx[0] with max E2M1 +/-6 and scale 0x48 -> strict global max, 123 MUST win!)
        const int tie_lo = 123, tie_hi = 3000;
        for (int b = 0; b < K / 2; ++b) {
            const float x0 = __bfloat162float(hx[2 * b + 0]);
            const float x1 = __bfloat162float(hx[2 * b + 1]);
            const uint8_t n0 = (x0 >= 0.0f) ? 0x7u : 0xFu; // +6.0 or -6.0
            const uint8_t n1 = (x1 >= 0.0f) ? 0x7u : 0xFu;
            const uint8_t packed = static_cast<uint8_t>(n0 | (n1 << 4));
            w_f[(size_t)tie_lo * (K / 2) + b] = packed;
            w_f[(size_t)tie_hi * (K / 2) + b] = packed;
        }
        for (int s = 0; s < K / 16; ++s) {
            w_s[(size_t)tie_lo * (K / 16) + s] = 0x48u;
            w_s[(size_t)tie_hi * (K / 16) + s] = 0x48u;
        }

        auto* dx = dev_alloc_copy(hx);
        auto* dw_f = dev_alloc_copy(w_f);
        auto* dw_s = dev_alloc_copy(w_s);
        __half* dx_half;
        float *dlog, *dpv;
        int32_t *dpi, *did_ref, *did_bf16, *did_half;
        const int nb_v = (V + 47) / 48;
        CHECK_CUDA(cudaMalloc(&dx_half, (size_t)M * K * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&dlog, (size_t)M * V * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&dpv, (size_t)M * nb_v * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&dpi, (size_t)M * nb_v * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&did_ref, (size_t)M * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&did_bf16, (size_t)M * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&did_half, (size_t)M * sizeof(int32_t)));

        ink::launch_mg_bf16_to_scaled_half(dx, dx_half, M, K, st);
        ink::launch_mg_nvfp4_lm_head_softcap(dx, dw_f, dw_s, 0.25f, 0.196116f, 20.0f, dlog, M, V, K, st, 1);
        ink::launch_mg_argmax_f32(dlog, M, V, did_ref, st);
        ink::launch_mg_nvfp4_lm_head_argmax(dx, nullptr, dw_f, dw_s, dpv, dpi, did_bf16, M, V, K, st);
        ink::launch_mg_nvfp4_lm_head_argmax(nullptr, dx_half, dw_f, dw_s, dpv, dpi, did_half, M, V, K, st);
        CHECK_CUDA(cudaStreamSynchronize(st));

        std::vector<int32_t> hr(M), hb(M), hh(M);
        CHECK_CUDA(cudaMemcpy(hr.data(), did_ref, M * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hb.data(), did_bf16, M * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hh.data(), did_half, M * 4, cudaMemcpyDeviceToHost));
        REQUIRE(hr[0] == tie_lo && hb[0] == tie_lo && hh[0] == tie_lo);
        REQUIRE(hr == hb && hr == hh);

        cudaFree(dx); cudaFree(dw_f); cudaFree(dw_s); cudaFree(dx_half);
        cudaFree(dlog); cudaFree(dpv); cudaFree(dpi);
        cudaFree(did_ref); cudaFree(did_bf16); cudaFree(did_half);
    }

    // 2. Pipelined VERIFY_SPLITK_TC (pipe_kv=true, S=16 SWA & S=32 Full, T=16 & T=5): 0 bit_diff vs pipe_kv=false
    for (int T : {16, 5}) {
        const int Hq = 32, Hkv = 2, HD = 128, kv_cap = 2048, start_pos = 1024;
        auto hq = rand_bf16((size_t)T * Hq * HD, rng, 0.25f);
        auto hg = rand_bf16((size_t)T * Hq * HD, rng, 0.25f);
        auto hkc = rand_bf16((size_t)kv_cap * Hkv * HD, rng, 0.25f);
        auto hvc = rand_bf16((size_t)kv_cap * Hkv * HD, rng, 0.25f);
        auto* dq = dev_alloc_copy(hq); auto* dg = dev_alloc_copy(hg);
        auto* dkc = dev_alloc_copy(hkc); auto* dvc = dev_alloc_copy(hvc);
        __nv_bfloat16 *do0, *do1;
        CHECK_CUDA(cudaMalloc(&do0, hq.size() * 2));
        CHECK_CUDA(cudaMalloc(&do1, hq.size() * 2));
        ink::MuseGlimmerCudaAttnSplitkScratch sk{};
        sk.max_rows = 16; sk.max_Hq = Hq; sk.max_splits = 32;
        const size_t ml = (size_t)sk.max_rows * sk.max_Hq * sk.max_splits;
        CHECK_CUDA(cudaMalloc(&sk.m, ml * 4));
        CHECK_CUDA(cudaMalloc(&sk.l, ml * 4));
        CHECK_CUDA(cudaMalloc(&sk.o, ml * HD * 4));

        for (int swa : {0, 512}) {
            const int S = (swa > 0) ? 16 : 32;
            ink::launch_mg_attn_gated_verify_splitk_tc(dq, dg, dkc, dvc, do0, &sk, nullptr, start_pos, T, Hq, Hkv, HD, kv_cap, swa, S, st, false);
            ink::launch_mg_attn_gated_verify_splitk_tc(dq, dg, dkc, dvc, do1, &sk, nullptr, start_pos, T, Hq, Hkv, HD, kv_cap, swa, S, st, true);
            CHECK_CUDA(cudaStreamSynchronize(st));
            std::vector<__nv_bfloat16> h0(hq.size()), h1(hq.size());
            CHECK_CUDA(cudaMemcpy(h0.data(), do0, h0.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h1.data(), do1, h1.size() * 2, cudaMemcpyDeviceToHost));
            REQUIRE(count_bf16_bit_diffs(h0, h1) == 0);
        }
        cudaFree(dq); cudaFree(dg); cudaFree(dkc); cudaFree(dvc);
        cudaFree(do0); cudaFree(do1); cudaFree(sk.m); cudaFree(sk.l); cudaFree(sk.o);
    }

    // 3. RoPE inv_freq LUT (target + DF2) & inline d_aux_taps + half_scaled in post_norm_res_pre_norm
    {
        const int T = 16, Hq = 32, Hkv = 2, HD = 128, kv_cap = 256, start_pos = 123;
        const float theta = 500000.0f;
        std::vector<float> h_lut(HD / 2);
        for (int d = 0; d < HD / 2; ++d) {
            h_lut[d] = static_cast<float>(1.0 / std::pow((double)theta, (double)(2 * d) / (double)HD));
        }
        auto* d_lut = dev_alloc_copy(h_lut);
        auto hq = rand_bf16((size_t)T * Hq * HD, rng, 0.5f);
        auto hk = rand_bf16((size_t)T * Hkv * HD, rng, 0.5f);
        auto hv = rand_bf16((size_t)T * Hkv * HD, rng, 0.5f);
        auto* dq0 = dev_alloc_copy(hq); auto* dq1 = dev_alloc_copy(hq);
        auto* dk = dev_alloc_copy(hk); auto* dv = dev_alloc_copy(hv);
        __nv_bfloat16 *kc0, *vc0, *kc1, *vc1;
        const size_t kb = (size_t)kv_cap * Hkv * HD * 2;
        CHECK_CUDA(cudaMalloc(&kc0, kb)); CHECK_CUDA(cudaMalloc(&vc0, kb));
        CHECK_CUDA(cudaMalloc(&kc1, kb)); CHECK_CUDA(cudaMalloc(&vc1, kb));
        CHECK_CUDA(cudaMemsetAsync(kc0, 0, kb, st)); CHECK_CUDA(cudaMemsetAsync(vc0, 0, kb, st));
        CHECK_CUDA(cudaMemsetAsync(kc1, 0, kb, st)); CHECK_CUDA(cudaMemsetAsync(vc1, 0, kb, st));

        ink::launch_mg_qk_norm_rope_kv_write(dq0, dk, dv, kc0, vc0, nullptr, start_pos, T, Hq, Hkv, HD, kv_cap, theta, 1e-5f, 3.87f, st, nullptr);
        ink::launch_mg_qk_norm_rope_kv_write(dq1, dk, dv, kc1, vc1, nullptr, start_pos, T, Hq, Hkv, HD, kv_cap, theta, 1e-5f, 3.87f, st, d_lut);
        CHECK_CUDA(cudaStreamSynchronize(st));
        std::vector<__nv_bfloat16> oq0(hq.size()), oq1(hq.size());
        CHECK_CUDA(cudaMemcpy(oq0.data(), dq0, oq0.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(oq1.data(), dq1, oq1.size() * 2, cudaMemcpyDeviceToHost));
        REQUIRE(bf16_cosine_sim(oq0, oq1) > 0.999999);

        // Inline d_aux_taps + next_norm_half_scaled
        const int D = 512;
        auto hsub = rand_bf16((size_t)T * D, rng, 0.5f);
        auto hres = rand_bf16((size_t)T * D, rng, 0.5f);
        auto hpw = rand_bf16(D, rng, 0.5f);
        auto hnw = rand_bf16(D, rng, 0.5f);
        auto* dsub = dev_alloc_copy(hsub); auto* dres = dev_alloc_copy(hres);
        auto* dpw = dev_alloc_copy(hpw); auto* dnw = dev_alloc_copy(hnw);
        __nv_bfloat16 *dnorm, *dtap;
        __half *dh_in, *dh_ref;
        CHECK_CUDA(cudaMalloc(&dnorm, hsub.size() * 2));
        CHECK_CUDA(cudaMalloc(&dtap, hsub.size() * 2));
        CHECK_CUDA(cudaMalloc(&dh_in, hsub.size() * 2));
        CHECK_CUDA(cudaMalloc(&dh_ref, hsub.size() * 2));
        ink::launch_mg_post_norm_res_pre_norm(dsub, dpw, dres, dnw, dnorm, T, D, 1e-8f, 1e-5f, true, st, dtap, dh_in);
        ink::launch_mg_bf16_to_scaled_half(dnorm, dh_ref, T, D, st);
        CHECK_CUDA(cudaStreamSynchronize(st));
        std::vector<__nv_bfloat16> hres_out(hsub.size()), htap_out(hsub.size());
        std::vector<uint16_t> hh0(hsub.size()), hh1(hsub.size());
        CHECK_CUDA(cudaMemcpy(hres_out.data(), dres, hres_out.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(htap_out.data(), dtap, htap_out.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hh0.data(), dh_in, hh0.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hh1.data(), dh_ref, hh1.size() * 2, cudaMemcpyDeviceToHost));
        REQUIRE(count_bf16_bit_diffs(hres_out, htap_out) == 0);
        REQUIRE(hh0 == hh1);

        cudaFree(d_lut); cudaFree(dq0); cudaFree(dq1); cudaFree(dk); cudaFree(dv);
        cudaFree(kc0); cudaFree(vc0); cudaFree(kc1); cudaFree(vc1);
        cudaFree(dsub); cudaFree(dres); cudaFree(dpw); cudaFree(dnw);
        cudaFree(dnorm); cudaFree(dtap); cudaFree(dh_in); cudaFree(dh_ref);
    }
    printf("[PASS] W3C VERIFY_FAST_EPILOGUE: fused lm_head->argmax=0 bit_diff (BF16 & half), "
           "pipelined SPLITK_TC (S=16 SWA & S=32 Full)=0 bit_diff, RoPE LUT cos>0.999999, inline aux_tap+half=0 bit_diff\n");
}

void test_c16_batch_fused_swiglu_nvfp4(cudaStream_t st, std::mt19937& rng) {
    // Verify fused mg_gate_up_splitk_swiglu_quant_nvfp4_swiz_kernel<2> matches
    // mg_gate_up_splitk_swiglu_reduce_kernel<2> + mg_quant_bf16_to_nvfp4_swiz_kernel
    // with 0 bit_diff on BOTH d_act_fp4 (including zero-padded M..M_pad-1) AND
    // d_act_sc_swiz (including zero-padded M..M_s_pad-1), plus CUDA Graph capture/replay 0 bit_diff!
    const int D = 3584;
    const int I = 2048; // multiple of 64 (swizzle K_s % 4 == 0) & 32 (BN=32)
    std::vector<uint8_t> wg_f, wg_s, wu_f, wu_s;
    rand_nvfp4(I, D, rng, wg_f, wg_s);
    rand_nvfp4(I, D, rng, wu_f, wu_s);
    auto* dwg_f = dev_alloc_copy(wg_f); auto* dwg_s = dev_alloc_copy(wg_s);
    auto* dwu_f = dev_alloc_copy(wu_f); auto* dwu_s = dev_alloc_copy(wu_s);

    const size_t sk_floats = 4u * 16u * (size_t)I;
    float* d_sk = nullptr;
    CHECK_CUDA(cudaMalloc(&d_sk, sk_floats * sizeof(float)));

    auto nvfp4_swizzle_idx = [](int row, int col, int K_s_pad) -> size_t {
        const int tm = row >> 7;
        const int tk = col >> 2;
        const int m_in = row & 127;
        const int k_in = col & 3;
        return ((size_t)tm * (size_t)(K_s_pad >> 2) + (size_t)tk) * 512u
             + (size_t)(m_in & 31) * 16u + (size_t)(m_in >> 5) * 4u + (size_t)k_in;
    };

    for (int M : {7, 8, 16}) {
        const int M_pad = ((M + 15) / 16) * 16;
        const int M_s_pad = ((M_pad + 127) / 128) * 128;
        auto hx = rand_bf16((size_t)M * D, rng, 0.35f);
        auto* dx = dev_alloc_copy(hx);
        __half* dx_half = nullptr;
        __nv_bfloat16* d_mlp_bf16 = nullptr;
        const size_t fp4_bytes = (size_t)M_pad * (size_t)(I >> 1);
        const size_t sc_bytes = (size_t)M_s_pad * (size_t)(I >> 4);
        uint8_t *dfp4_ref = nullptr, *dsc_ref = nullptr;
        uint8_t *dfp4_fused = nullptr, *dsc_fused = nullptr;
        uint8_t *dfp4_graph = nullptr, *dsc_graph = nullptr;
        CHECK_CUDA(cudaMalloc(&dx_half, (size_t)M * D * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_mlp_bf16, (size_t)M * I * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&dfp4_ref, fp4_bytes));
        CHECK_CUDA(cudaMalloc(&dsc_ref, sc_bytes));
        CHECK_CUDA(cudaMalloc(&dfp4_fused, fp4_bytes));
        CHECK_CUDA(cudaMalloc(&dsc_fused, sc_bytes));
        CHECK_CUDA(cudaMalloc(&dfp4_graph, fp4_bytes));
        CHECK_CUDA(cudaMalloc(&dsc_graph, sc_bytes));

        // Poison outputs with 0xAA to prove padded rows M..M_pad-1 / M..M_s_pad-1 are cleanly zeroed
        CHECK_CUDA(cudaMemsetAsync(dfp4_ref, 0xAA, fp4_bytes, st));
        CHECK_CUDA(cudaMemsetAsync(dsc_ref, 0xAA, sc_bytes, st));
        CHECK_CUDA(cudaMemsetAsync(dfp4_fused, 0xAA, fp4_bytes, st));
        CHECK_CUDA(cudaMemsetAsync(dsc_fused, 0xAA, sc_bytes, st));
        CHECK_CUDA(cudaMemsetAsync(dfp4_graph, 0xAA, fp4_bytes, st));
        CHECK_CUDA(cudaMemsetAsync(dsc_graph, 0xAA, sc_bytes, st));

        ink::launch_mg_bf16_to_scaled_half(dx, dx_half, M, D, st);

        // Reference: COAL256_V2 GATE_UP_SK2 -> BF16 -> mg_quant_bf16_to_nvfp4_swiz
        ink::launch_mg_nvfp4_gate_up_swiglu(
            dx, dwg_f, dwg_s, 0.25f, dwu_f, dwu_s, 0.22f,
            d_mlp_bf16, M, I, D, st, 0, 0, 188,
            dx_half, nullptr, true, d_sk, sk_floats);
        ink::launch_mg_quant_bf16_to_nvfp4_swiz(
            d_mlp_bf16, dfp4_ref, dsc_ref, M, M_pad, M_s_pad, I, st);

        // Fused: COAL256_V2 GATE_UP_SK2 -> fused SwiGLU + NVFP4 swiz
        ink::launch_mg_nvfp4_gate_up_swiglu_quant_nvfp4_swiz(
            dx_half, dwg_f, dwg_s, 0.25f, dwu_f, dwu_s, 0.22f,
            d_sk, sk_floats, dfp4_fused, dsc_fused, M, M_pad, M_s_pad, I, D, st);

        // CUDA Graph capture + replay verification
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        ink::launch_mg_nvfp4_gate_up_swiglu_quant_nvfp4_swiz(
            dx_half, dwg_f, dwg_s, 0.25f, dwu_f, dwu_s, 0.22f,
            d_sk, sk_floats, dfp4_graph, dsc_graph, M, M_pad, M_s_pad, I, D, st);
        CHECK_CUDA(cudaStreamEndCapture(st, &graph));
        CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CHECK_CUDA(cudaGraphDestroy(graph));
        CHECK_CUDA(cudaGraphLaunch(exec, st));
        CHECK_CUDA(cudaStreamSynchronize(st));
        CHECK_CUDA(cudaGraphExecDestroy(exec));

        std::vector<uint8_t> hfp4_ref(fp4_bytes), hsc_ref(sc_bytes);
        std::vector<uint8_t> hfp4_fused(fp4_bytes), hsc_fused(sc_bytes);
        std::vector<uint8_t> hfp4_graph(fp4_bytes), hsc_graph(sc_bytes);
        CHECK_CUDA(cudaMemcpy(hfp4_ref.data(), dfp4_ref, fp4_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hsc_ref.data(), dsc_ref, sc_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hfp4_fused.data(), dfp4_fused, fp4_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hsc_fused.data(), dsc_fused, sc_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hfp4_graph.data(), dfp4_graph, fp4_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hsc_graph.data(), dsc_graph, sc_bytes, cudaMemcpyDeviceToHost));

        REQUIRE(hfp4_ref == hfp4_fused);
        REQUIRE(hsc_ref == hsc_fused);
        REQUIRE(hfp4_ref == hfp4_graph);
        REQUIRE(hsc_ref == hsc_graph);
        // Verify padded fp4 tail rows are strictly zero when M < M_pad
        for (int m = M; m < M_pad; ++m) {
            for (int c = 0; c < (I >> 1); ++c) {
                REQUIRE(hfp4_fused[(size_t)m * (size_t)(I >> 1) + (size_t)c] == 0u);
            }
        }
        // Verify padded swizzled scale rows m in [M, M_s_pad) are strictly zero
        const int K_s = I >> 4;
        for (int m = M; m < M_s_pad; ++m) {
            for (int blk = 0; blk < K_s; ++blk) {
                REQUIRE(hsc_fused[nvfp4_swizzle_idx(m, blk, K_s)] == 0u);
            }
        }

        cudaFree(dx); cudaFree(dx_half); cudaFree(d_mlp_bf16);
        cudaFree(dfp4_ref); cudaFree(dsc_ref);
        cudaFree(dfp4_fused); cudaFree(dsc_fused);
        cudaFree(dfp4_graph); cudaFree(dsc_graph);
    }

    cudaFree(dwg_f); cudaFree(dwg_s); cudaFree(dwu_f); cudaFree(dwu_s); cudaFree(d_sk);
    printf("[PASS] C16 BATCH FUSED SWIGLU->NVFP4_SWIZ: M={7,8,16} eager & CUDA Graph replay = 0 bit_diff (fp4 + swiz scales + zero-pad)\n");
}

void test_gqa16_splitk_tc_attn(cudaStream_t st, std::mt19937& rng) {
    const int Hq = 32, Hkv = 2, HD = 128;
    const int max_B = 16;
    const int max_splits = ink::kMgAttnT1FastMaxSplits; // 48
    ink::MuseGlimmerCudaAttnSplitkScratch sk{};
    sk.max_rows = max_B;
    sk.max_Hq = Hq;
    sk.max_splits = max_splits;
    const size_t sk_elems = (size_t)sk.max_rows * (size_t)sk.max_Hq * (size_t)sk.max_splits;
    CHECK_CUDA(cudaMalloc(&sk.m, sk_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&sk.l, sk_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&sk.o, sk_elems * (size_t)HD * sizeof(float)));

    double worst_cos = 1.0;
    float worst_ma = 0.0f;

    // 1. IS_BATCH=true: B={8, 16}, L_ctx={189, 2048}, SWA+ring-wrap & Full, mixed per-slot positions!
    {
        const int kv_cap_full = 2560;
        const int kv_cap_swa = 2048;
        const size_t slot_elems_full = (size_t)kv_cap_full * (size_t)Hkv * (size_t)HD;

        std::vector<__nv_bfloat16*> h_k_full(max_B), h_v_full(max_B);
        for (int b = 0; b < max_B; ++b) {
            auto hk = rand_bf16(slot_elems_full, rng, 0.45f);
            auto hv = rand_bf16(slot_elems_full, rng, 0.45f);
            h_k_full[b] = dev_alloc_copy(hk);
            h_v_full[b] = dev_alloc_copy(hv);
        }
        __nv_bfloat16** d_k_ptrs = dev_alloc_copy(h_k_full);
        __nv_bfloat16** d_v_ptrs = dev_alloc_copy(h_v_full);

        auto hq = rand_bf16((size_t)max_B * (size_t)Hq * (size_t)HD, rng, 0.45f);
        auto hg = rand_bf16((size_t)max_B * (size_t)Hq * (size_t)HD, rng, 1.0f);
        auto* dq = dev_alloc_copy(hq);
        auto* dg = dev_alloc_copy(hg);
        __nv_bfloat16 *dout_ref = nullptr, *dout_tc = nullptr, *dout_gr = nullptr;
        CHECK_CUDA(cudaMalloc(&dout_ref, hq.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&dout_tc, hq.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&dout_gr, hq.size() * sizeof(__nv_bfloat16)));

        int32_t* d_pos = nullptr;
        CHECK_CUDA(cudaMalloc(&d_pos, (size_t)max_B * sizeof(int32_t)));

        struct BatchCase {
            int B;
            int kv_cap;
            int sw;
            std::vector<int32_t> positions;
        };
        std::vector<BatchCase> cases;
        for (int B : {8, 16}) {
            // L_ctx=189 Full (mixed per-slot lengths, exercises empty splits + partial warp tails)
            {
                std::vector<int32_t> pos(B);
                for (int b = 0; b < B; ++b) {
                    pos[b] = (b == 0) ? 188 : std::max(1, 188 - (b % 7) * 23);
                }
                cases.push_back({B, kv_cap_full, 0, pos});
            }
            // L_ctx=2048 Full (mixed per-slot lengths up to 2047)
            {
                std::vector<int32_t> pos(B);
                for (int b = 0; b < B; ++b) {
                    pos[b] = (b == 0) ? 2047 : (2047 - (b % 5) * 197);
                }
                cases.push_back({B, kv_cap_full, 0, pos});
            }
            // L_ctx=2048 SWA + ring wrap (kv_cap=2048, positions > 2048 so every slot wraps at a distinct offset!)
            {
                std::vector<int32_t> pos(B);
                for (int b = 0; b < B; ++b) {
                    pos[b] = 2051 + b * 173;
                }
                cases.push_back({B, kv_cap_swa, 2048, pos});
            }
        }

        for (const auto& c : cases) {
            CHECK_CUDA(cudaMemcpyAsync(d_pos, c.positions.data(), (size_t)c.B * sizeof(int32_t), cudaMemcpyHostToDevice, st));
            ink::launch_mg_attn_gated_batch(
                dq, dg, d_k_ptrs, d_v_ptrs, dout_ref, d_pos,
                c.B, Hq, Hkv, HD, c.kv_cap, c.sw, st, &sk, 0, 188);
            ink::launch_mg_attn_gated_batch(
                dq, dg, d_k_ptrs, d_v_ptrs, dout_tc, d_pos,
                c.B, Hq, Hkv, HD, c.kv_cap, c.sw, st, &sk, 2, 188);
            CHECK_CUDA(cudaStreamSynchronize(st));

            const size_t n_elems = (size_t)c.B * (size_t)Hq * (size_t)HD;
            std::vector<__nv_bfloat16> h_ref(n_elems), h_tc(n_elems);
            CHECK_CUDA(cudaMemcpy(h_ref.data(), dout_ref, n_elems * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_tc.data(), dout_tc, n_elems * 2, cudaMemcpyDeviceToHost));
            float ma = 0.0f;
            const double cos = bf16_cosine_sim(h_ref, h_tc, &ma);
            worst_cos = std::min(worst_cos, cos);
            worst_ma = std::max(worst_ma, ma);
            REQUIRE(cos > 0.99999 && ma < 0.002f);
        }

        // Batch CUDA Graph capture & replay with B=16 across two distinct d_positions vectors (SWA ring wrap)
        {
            const int B = 16;
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
            ink::launch_mg_attn_gated_batch(
                dq, dg, d_k_ptrs, d_v_ptrs, dout_gr, d_pos,
                B, Hq, Hkv, HD, kv_cap_swa, 2048, st, &sk, 2, 188);
            CHECK_CUDA(cudaStreamEndCapture(st, &graph));
            REQUIRE(graph != nullptr);
            CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            CHECK_CUDA(cudaGraphDestroy(graph));

            for (int phase = 0; phase < 2; ++phase) {
                std::vector<int32_t> pos(B);
                for (int b = 0; b < B; ++b) {
                    pos[b] = (phase == 0) ? (189 + b * 11) : (2117 + b * 131);
                }
                CHECK_CUDA(cudaMemcpyAsync(d_pos, pos.data(), (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, st));
                ink::launch_mg_attn_gated_batch(
                    dq, dg, d_k_ptrs, d_v_ptrs, dout_tc, d_pos,
                    B, Hq, Hkv, HD, kv_cap_swa, 2048, st, &sk, 2, 188);
                CHECK_CUDA(cudaGraphLaunch(exec, st));
                CHECK_CUDA(cudaStreamSynchronize(st));

                const size_t n_elems = (size_t)B * (size_t)Hq * (size_t)HD;
                std::vector<__nv_bfloat16> h_eager(n_elems), h_gr(n_elems);
                CHECK_CUDA(cudaMemcpy(h_eager.data(), dout_tc, n_elems * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_gr.data(), dout_gr, n_elems * 2, cudaMemcpyDeviceToHost));
                REQUIRE(count_bf16_bit_diffs(h_eager, h_gr) == 0);
            }
            CHECK_CUDA(cudaGraphExecDestroy(exec));

            // Verify inline NVFP4 quant inside mg_attn_gated_splitk_merge_kernel is bit-identical to standalone quant (sm_120+)
            int dev = 0;
            cudaDeviceProp prop{};
            CHECK_CUDA(cudaGetDevice(&dev));
            CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
            if (prop.major >= 12) {
                const int Qdim = Hq * HD;
                uint8_t *d_fp4_ref = nullptr, *d_sc_ref = nullptr, *d_fp4_fus = nullptr, *d_sc_fus = nullptr;
                CHECK_CUDA(cudaMalloc(&d_fp4_ref, (size_t)B * (size_t)(Qdim / 2)));
                CHECK_CUDA(cudaMalloc(&d_sc_ref, (size_t)B * (size_t)(Qdim / 16)));
                CHECK_CUDA(cudaMalloc(&d_fp4_fus, (size_t)B * (size_t)(Qdim / 2)));
                CHECK_CUDA(cudaMalloc(&d_sc_fus, (size_t)B * (size_t)(Qdim / 16)));
                ink::launch_mg_quant_bf16_to_nvfp4_rowwise(dout_tc, d_fp4_ref, d_sc_ref, B, Qdim, st);
                bool wrote_fp4 = false;
                ink::launch_mg_attn_gated_batch(
                    dq, dg, d_k_ptrs, d_v_ptrs, dout_gr, d_pos,
                    B, Hq, Hkv, HD, kv_cap_swa, 2048, st, &sk, 2, 188,
                    nullptr, d_fp4_fus, d_sc_fus, &wrote_fp4);
                CHECK_CUDA(cudaStreamSynchronize(st));
                REQUIRE(wrote_fp4);
                std::vector<uint8_t> hf0((size_t)B * (size_t)(Qdim / 2)), hf1((size_t)B * (size_t)(Qdim / 2));
                std::vector<uint8_t> hs0((size_t)B * (size_t)(Qdim / 16)), hs1((size_t)B * (size_t)(Qdim / 16));
                CHECK_CUDA(cudaMemcpy(hf0.data(), d_fp4_ref, hf0.size(), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hf1.data(), d_fp4_fus, hf1.size(), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hs0.data(), d_sc_ref, hs0.size(), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hs1.data(), d_sc_fus, hs1.size(), cudaMemcpyDeviceToHost));
                REQUIRE(hf0 == hf1);
                REQUIRE(hs0 == hs1);
                cudaFree(d_fp4_ref); cudaFree(d_sc_ref); cudaFree(d_fp4_fus); cudaFree(d_sc_fus);
            }
        }

        for (int b = 0; b < max_B; ++b) {
            cudaFree(h_k_full[b]);
            cudaFree(h_v_full[b]);
        }
        cudaFree(d_k_ptrs); cudaFree(d_v_ptrs);
        cudaFree(dq); cudaFree(dg);
        cudaFree(dout_ref); cudaFree(dout_tc); cudaFree(dout_gr);
        cudaFree(d_pos);
    }

    // 2. IS_BATCH=false (B=1 C1 no-spec): L_ctx={512, 2048, 4096}, SWA+ring-wrap & Full, d_pos_dev CUDA Graph replay (0 bit_diff)!
    {
        const int kv_cap_full = 4096;
        const int kv_cap_swa = 2048;
        const size_t kv_elems = (size_t)kv_cap_full * (size_t)Hkv * (size_t)HD;
        auto hk = rand_bf16(kv_elems, rng, 0.45f);
        auto hv = rand_bf16(kv_elems, rng, 0.45f);
        auto hq = rand_bf16((size_t)Hq * (size_t)HD, rng, 0.45f);
        auto hg = rand_bf16((size_t)Hq * (size_t)HD, rng, 1.0f);
        auto* dkc = dev_alloc_copy(hk);
        auto* dvc = dev_alloc_copy(hv);
        auto* dq = dev_alloc_copy(hq);
        auto* dg = dev_alloc_copy(hg);
        __nv_bfloat16 *dout_ref = nullptr, *dout_tc = nullptr, *dout_gr = nullptr;
        CHECK_CUDA(cudaMalloc(&dout_ref, hq.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&dout_tc, hq.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&dout_gr, hq.size() * sizeof(__nv_bfloat16)));
        int32_t* d_pos_dev = nullptr;
        CHECK_CUDA(cudaMalloc(&d_pos_dev, sizeof(int32_t)));

        // Also verify num_splits == 1 direct gated epilogue path (d_pos_dev == nullptr, pos = 255 -> eff_k=256 < 512 -> S=1)
        {
            ink::launch_mg_attn_gated(dq, dg, dkc, dvc, dout_ref, nullptr, 255, 1, Hq, Hkv, HD, kv_cap_full, 0, st, &sk, 0);
            ink::launch_mg_attn_gated(dq, dg, dkc, dvc, dout_tc, nullptr, 255, 1, Hq, Hkv, HD, kv_cap_full, 0, st, &sk, 4);
            CHECK_CUDA(cudaStreamSynchronize(st));
            std::vector<__nv_bfloat16> h_ref(hq.size()), h_tc(hq.size());
            CHECK_CUDA(cudaMemcpy(h_ref.data(), dout_ref, hq.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_tc.data(), dout_tc, hq.size() * 2, cudaMemcpyDeviceToHost));
            float ma = 0.0f;
            const double cos = bf16_cosine_sim(h_ref, h_tc, &ma);
            worst_cos = std::min(worst_cos, cos);
            worst_ma = std::max(worst_ma, ma);
            REQUIRE(cos > 0.99999 && ma < 0.002f);
        }

        // Capture ONCE per layer type (Full & SWA), replay dynamically across L_ctx={512, 2048, 4096} via d_pos_dev!
        for (int sw : {0, 2048}) {
            const int kv_cap = (sw > 0) ? kv_cap_swa : kv_cap_full;
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
            ink::launch_mg_attn_gated(
                dq, dg, dkc, dvc, dout_gr, d_pos_dev, 0, 1, Hq, Hkv, HD, kv_cap, sw, st, &sk, 4);
            CHECK_CUDA(cudaStreamEndCapture(st, &graph));
            REQUIRE(graph != nullptr);
            CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            CHECK_CUDA(cudaGraphDestroy(graph));

            for (int L_ctx : {512, 2048, 4096}) {
                const int32_t pos = L_ctx - 1; // pos=4095 wraps kv_cap_swa=2048!
                CHECK_CUDA(cudaMemcpyAsync(d_pos_dev, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, st));
                ink::launch_mg_attn_gated(
                    dq, dg, dkc, dvc, dout_ref, d_pos_dev, pos, 1, Hq, Hkv, HD, kv_cap, sw, st, &sk, 0);
                ink::launch_mg_attn_gated(
                    dq, dg, dkc, dvc, dout_tc, d_pos_dev, pos, 1, Hq, Hkv, HD, kv_cap, sw, st, &sk, 4);
                CHECK_CUDA(cudaGraphLaunch(exec, st));
                CHECK_CUDA(cudaStreamSynchronize(st));

                std::vector<__nv_bfloat16> h_ref(hq.size()), h_tc(hq.size()), h_gr(hq.size());
                CHECK_CUDA(cudaMemcpy(h_ref.data(), dout_ref, hq.size() * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_tc.data(), dout_tc, hq.size() * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_gr.data(), dout_gr, hq.size() * 2, cudaMemcpyDeviceToHost));
                float ma = 0.0f;
                const double cos = bf16_cosine_sim(h_ref, h_tc, &ma);
                worst_cos = std::min(worst_cos, cos);
                worst_ma = std::max(worst_ma, ma);
                REQUIRE(cos > 0.99999 && ma < 0.002f);
                REQUIRE(count_bf16_bit_diffs(h_tc, h_gr) == 0);
            }
            CHECK_CUDA(cudaGraphExecDestroy(exec));
        }

        cudaFree(dkc); cudaFree(dvc); cudaFree(dq); cudaFree(dg);
        cudaFree(dout_ref); cudaFree(dout_tc); cudaFree(dout_gr); cudaFree(d_pos_dev);
    }

    cudaFree(sk.m); cudaFree(sk.l); cudaFree(sk.o);
    printf("[PASS] GQA16_SPLITK_TC_ATTN (BATCH B={8,16} L={189,2048} + T1 B=1 L={256,512,2048,4096} SWA+wrap & Full): "
           "worst_cos=%.7f (>0.99999), worst_max_abs=%.6f (<0.002), CUDA Graph replay=0 bit_diff\n",
           worst_cos, worst_ma);
}

void test_unified_v2_micro_opts(cudaStream_t st, std::mt19937& rng) {
    // 1. Fused out_half_scaled in mg_attn_gated_splitk_merge_kernel (S > 1) and
    //    mg_attn_gated_gqa16_splitk_tc_kernel (S == 1 epilogue): 0 bit_diff vs launch_mg_bf16_to_scaled_half!
    {
        const int Hq = 32, Hkv = 2, HD = 128, Qdim = Hq * HD;
        const int max_B = 16, kv_cap = 2048, max_splits = 32;
        ink::MuseGlimmerCudaAttnSplitkScratch sk{};
        sk.max_rows = max_B; sk.max_Hq = Hq; sk.max_splits = max_splits;
        CHECK_CUDA(cudaMalloc(&sk.m, (size_t)max_B * Hq * max_splits * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&sk.l, (size_t)max_B * Hq * max_splits * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&sk.o, (size_t)max_B * Hq * max_splits * HD * sizeof(float)));

        std::vector<__nv_bfloat16*> h_k(max_B), h_v(max_B);
        for (int b = 0; b < max_B; ++b) {
            auto hk = rand_bf16((size_t)kv_cap * Hkv * HD, rng, 0.45f);
            auto hv = rand_bf16((size_t)kv_cap * Hkv * HD, rng, 0.45f);
            h_k[b] = dev_alloc_copy(hk);
            h_v[b] = dev_alloc_copy(hv);
        }
        __nv_bfloat16 **d_k_ptrs = dev_alloc_copy(h_k), **d_v_ptrs = dev_alloc_copy(h_v);
        auto hq = rand_bf16((size_t)max_B * Qdim, rng, 0.45f);
        auto hg = rand_bf16((size_t)max_B * Qdim, rng, 1.0f);
        auto* dq = dev_alloc_copy(hq);
        auto* dg = dev_alloc_copy(hg);
        __nv_bfloat16* dout = nullptr;
        __half *dh_ref = nullptr, *dh_fused = nullptr;
        int32_t* d_pos = nullptr;
        CHECK_CUDA(cudaMalloc(&dout, (size_t)max_B * Qdim * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&dh_ref, (size_t)max_B * Qdim * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&dh_fused, (size_t)max_B * Qdim * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_pos, (size_t)max_B * sizeof(int32_t)));

        std::vector<int32_t> pos(max_B);
        for (int b = 0; b < max_B; ++b) pos[b] = 189 + b * 17;
        CHECK_CUDA(cudaMemcpyAsync(d_pos, pos.data(), (size_t)max_B * sizeof(int32_t), cudaMemcpyHostToDevice, st));

        // Case A: multi-split merge kernel (batch_attn_fast=2, B=16, sm_count=188 -> num_splits=6 > 1)
        // Case B: single-split direct epilogue in gqa16_splitk_tc (batch_attn_fast=2, B=16, sm_count=32 -> num_splits=1)
        // Case C: single-split direct epilogue in gqa_splitk (batch_attn_fast=0, B=16, sw=2048 -> num_splits=1)
        // Case D: multi-split merge kernel in gqa_splitk (batch_attn_fast=0, B=16, sw=0 -> num_splits=8)
        struct AttnHalfCase { int fast_mode; int sw; int sm_count; int max_sp; };
        const AttnHalfCase cases[] = {
            {2, 2048, 188, 32},
            {2, 2048, 32, 1},
            {0, 2048, 188, 32},
            {0, 0, 188, 32},
        };
        for (const auto& c : cases) {
            ink::MuseGlimmerCudaAttnSplitkScratch sk_cur = sk;
            sk_cur.max_splits = c.max_sp;
            CHECK_CUDA(cudaMemsetAsync(dh_ref, 0xA5, (size_t)max_B * Qdim * sizeof(__half), st));
            CHECK_CUDA(cudaMemsetAsync(dh_fused, 0x5A, (size_t)max_B * Qdim * sizeof(__half), st));
            ink::launch_mg_attn_gated_batch(
                dq, dg, d_k_ptrs, d_v_ptrs, dout, d_pos,
                max_B, Hq, Hkv, HD, kv_cap, c.sw, st, &sk_cur, c.fast_mode, c.sm_count, dh_fused);
            ink::launch_mg_bf16_to_scaled_half(dout, dh_ref, max_B, Qdim, st);
            CHECK_CUDA(cudaStreamSynchronize(st));

            std::vector<__half> h_ref((size_t)max_B * Qdim), h_fused((size_t)max_B * Qdim);
            CHECK_CUDA(cudaMemcpy(h_ref.data(), dh_ref, h_ref.size() * sizeof(__half), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_fused.data(), dh_fused, h_fused.size() * sizeof(__half), cudaMemcpyDeviceToHost));
            REQUIRE(count_half_bit_diffs(h_ref, h_fused) == 0);
        }

        for (int b = 0; b < max_B; ++b) { cudaFree(h_k[b]); cudaFree(h_v[b]); }
        cudaFree(d_k_ptrs); cudaFree(d_v_ptrs); cudaFree(dq); cudaFree(dg);
        cudaFree(dout); cudaFree(dh_ref); cudaFree(dh_fused); cudaFree(d_pos);
        cudaFree(sk.m); cudaFree(sk.l); cudaFree(sk.o);
    }

    // 2. Packed mg_e4m3x2_to_h2_pair across coal256_v2 (linear SK=2/SK=4, qkvg, gate_up_swiglu,
    //    lm_head_softcap_v2 with float2 stores on even V AND scalar guard on odd V) = 0 bit_diff vs coal256!
    {
        const int M = 16;
        const int K = 4096;
        const int N = 520;
        const int I = 1000;
        const int V_even = 1024;
        const int V_odd = 1023;
        auto hx = rand_bf16((size_t)M * K, rng, 0.35f);
        auto* dx = dev_alloc_copy(hx);
        __half* dx_h = nullptr;
        CHECK_CUDA(cudaMalloc(&dx_h, (size_t)M * K * sizeof(__half)));
        ink::launch_mg_bf16_to_scaled_half(dx, dx_h, M, K, st);

        // 2a. lm_head_softcap_v2 (even V float2 stores + odd V scalar guard) = 0 bit_diff vs coal256!
        for (int V : {V_even, V_odd}) {
            std::vector<uint8_t> wf, ws;
            rand_nvfp4(V, K, rng, wf, ws);
            auto *dwf = dev_alloc_copy(wf), *dws = dev_alloc_copy(ws);
            float *d_ref = nullptr, *d_v2 = nullptr;
            CHECK_CUDA(cudaMalloc(&d_ref, (size_t)M * V * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_v2, (size_t)M * V * sizeof(float)));
            ink::launch_mg_nvfp4_lm_head_softcap(
                dx, dwf, dws, 0.25f, 0.196f, 20.0f, d_ref, M, V, K, st, 0, 0, 188, nullptr, false);
            ink::launch_mg_nvfp4_lm_head_softcap(
                dx, dwf, dws, 0.25f, 0.196f, 20.0f, d_v2, M, V, K, st, 0, 0, 188, dx_h, true);
            CHECK_CUDA(cudaStreamSynchronize(st));
            std::vector<float> h_ref((size_t)M * V), h_v2((size_t)M * V);
            CHECK_CUDA(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_v2.data(), d_v2, h_v2.size() * sizeof(float), cudaMemcpyDeviceToHost));
            REQUIRE(count_f32_bit_diffs(h_ref, h_v2) == 0);
            cudaFree(dwf); cudaFree(dws); cudaFree(d_ref); cudaFree(d_v2);
        }

        // 2b. linear coal256_v2 with max_split_k=2 vs coal256 SK=2 = 0 bit_diff!
        {
            std::vector<uint8_t> wf, ws;
            rand_nvfp4(N, K, rng, wf, ws);
            auto *dwf = dev_alloc_copy(wf), *dws = dev_alloc_copy(ws);
            __nv_bfloat16 *dy_ref = nullptr, *dy_v2 = nullptr;
            float* d_sk = nullptr;
            const size_t sk_floats = 4u * (size_t)M * (size_t)N;
            CHECK_CUDA(cudaMalloc(&dy_ref, (size_t)M * N * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&dy_v2, (size_t)M * N * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_sk, sk_floats * sizeof(float)));
            ink::launch_mg_nvfp4_bf16_tc_gemm(
                dx, dwf, dws, 0.3f, dy_ref, M, N, K, st, d_sk, 0, sk_floats, nullptr, false, 2);
            ink::launch_mg_nvfp4_bf16_tc_gemm(
                dx, dwf, dws, 0.3f, dy_v2, M, N, K, st, d_sk, 0, sk_floats, dx_h, true, 2);
            CHECK_CUDA(cudaStreamSynchronize(st));
            std::vector<__nv_bfloat16> h_ref((size_t)M * N), h_v2((size_t)M * N);
            CHECK_CUDA(cudaMemcpy(h_ref.data(), dy_ref, h_ref.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_v2.data(), dy_v2, h_v2.size() * 2, cudaMemcpyDeviceToHost));
            REQUIRE(count_bf16_bit_diffs(h_ref, h_v2) == 0);
            cudaFree(dwf); cudaFree(dws); cudaFree(dy_ref); cudaFree(dy_v2); cudaFree(d_sk);
        }

        // 2c. gate_up_swiglu coal256_v2 SK=1 = 0 bit_diff vs coal256 SK=1!
        {
            std::vector<uint8_t> wgf, wgs, wuf, wus;
            rand_nvfp4(I, K, rng, wgf, wgs);
            rand_nvfp4(I, K, rng, wuf, wus);
            auto *dwgf = dev_alloc_copy(wgf), *dwgs = dev_alloc_copy(wgs);
            auto *dwuf = dev_alloc_copy(wuf), *dwus = dev_alloc_copy(wus);
            __nv_bfloat16 *dy_ref = nullptr, *dy_v2 = nullptr;
            CHECK_CUDA(cudaMalloc(&dy_ref, (size_t)M * I * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&dy_v2, (size_t)M * I * sizeof(__nv_bfloat16)));
            ink::launch_mg_nvfp4_gate_up_swiglu(
                dx, dwgf, dwgs, 0.25f, dwuf, dwus, 0.35f, dy_ref, M, I, K, st, 0, 0, 188, nullptr, nullptr, false);
            ink::launch_mg_nvfp4_gate_up_swiglu(
                dx, dwgf, dwgs, 0.25f, dwuf, dwus, 0.35f, dy_v2, M, I, K, st, 0, 0, 188, dx_h, nullptr, true, nullptr, 0u);
            CHECK_CUDA(cudaStreamSynchronize(st));
            std::vector<__nv_bfloat16> h_ref((size_t)M * I), h_v2((size_t)M * I);
            CHECK_CUDA(cudaMemcpy(h_ref.data(), dy_ref, h_ref.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_v2.data(), dy_v2, h_v2.size() * 2, cudaMemcpyDeviceToHost));
            REQUIRE(count_bf16_bit_diffs(h_ref, h_v2) == 0);
            cudaFree(dwgf); cudaFree(dwgs); cudaFree(dwuf); cudaFree(dwus);
            cudaFree(dy_ref); cudaFree(dy_v2);
        }

        cudaFree(dx); cudaFree(dx_h);
    }

    printf("[PASS] UNIFIED_V2_MICRO_OPTS (fused attn out_half_scaled S>1 & S=1, mg_e4m3x2_to_h2_pair coal256_v2 + float2 lm_head even/odd V): 0 bit_diff!\n");
}

void test_unified_v3_stack(cudaStream_t st, std::mt19937& rng) {
    // 1. COAL256_V3 (linear SK=1/2/3, qkvg SK=2, gate_up SK=1/2 + skip BF16 out, lm_head_softcap_v3, lm_head_argmax_v3)
    for (int M : {5, 8, 16}) {
        const int K = 4096;
        const int N = 6656; // exact 104 * 64
        const int I = 1024;
        auto hx = rand_bf16((size_t)M * K, rng, 0.35f);
        auto* dx = dev_alloc_copy(hx);
        __half* dx_h = nullptr;
        CHECK_CUDA(cudaMalloc(&dx_h, (size_t)M * K * sizeof(__half)));
        ink::launch_mg_bf16_to_scaled_half(dx, dx_h, M, K, st);

        // 1a. Linear SK=2 (o_proj) & SK=1: 0 bit_diff vs COAL256_V2!
        {
            std::vector<uint8_t> wf, ws;
            rand_nvfp4(N, K, rng, wf, ws);
            auto *dwf = dev_alloc_copy(wf), *dws = dev_alloc_copy(ws);
            __nv_bfloat16 *dy_v2 = nullptr, *dy_v3 = nullptr;
            float* d_sk = nullptr;
            const size_t sk_floats = 4u * (size_t)M * (size_t)N;
            CHECK_CUDA(cudaMalloc(&dy_v2, (size_t)M * N * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&dy_v3, (size_t)M * N * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_sk, sk_floats * sizeof(float)));
            for (int max_sk : {1, 2}) {
                ink::launch_mg_nvfp4_bf16_tc_gemm(
                    dx, dwf, dws, 0.3f, dy_v2, M, N, K, st, d_sk, 0, sk_floats, dx_h, true, max_sk, false);
                ink::launch_mg_nvfp4_bf16_tc_gemm(
                    dx, dwf, dws, 0.3f, dy_v3, M, N, K, st, d_sk, 0, sk_floats, dx_h, true, max_sk, true);
                CHECK_CUDA(cudaStreamSynchronize(st));
                std::vector<__nv_bfloat16> h_v2((size_t)M * N), h_v3((size_t)M * N);
                CHECK_CUDA(cudaMemcpy(h_v2.data(), dy_v2, h_v2.size() * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_v3.data(), dy_v3, h_v3.size() * 2, cudaMemcpyDeviceToHost));
                REQUIRE(count_bf16_bit_diffs(h_v2, h_v3) == 0);
            }
            // SK=3 (down_proj shape, K=4096 -> 16 tiles split across 3 = 6,6,4): cos > 0.999999 vs SK=2
            ink::launch_mg_nvfp4_bf16_tc_gemm(
                dx, dwf, dws, 0.3f, dy_v2, M, N, K, st, d_sk, 0, sk_floats, dx_h, true, 2, false);
            ink::launch_mg_nvfp4_bf16_tc_gemm(
                dx, dwf, dws, 0.3f, dy_v3, M, N, K, st, d_sk, 0, sk_floats, dx_h, true, 3, true);
            CHECK_CUDA(cudaStreamSynchronize(st));
            std::vector<__nv_bfloat16> h_v2((size_t)M * N), h_v3((size_t)M * N);
            CHECK_CUDA(cudaMemcpy(h_v2.data(), dy_v2, h_v2.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_v3.data(), dy_v3, h_v3.size() * 2, cudaMemcpyDeviceToHost));
            float ma = 0.0f;
            const double cos = bf16_cosine_sim(h_v2, h_v3, &ma);
            REQUIRE(cos > 0.99999);
            cudaFree(dwf); cudaFree(dws); cudaFree(dy_v2); cudaFree(dy_v3); cudaFree(d_sk);
        }

        // 1b. QKVG V3 SK=2: 0 bit_diff vs COAL256_V2 SK=2!
        {
            const int Nq = 512, Nk = 128, Nv = 128, Ng = 512;
            std::vector<uint8_t> wqf, wqs, wkf, wks, wvf, wvs, wgf, wgs;
            rand_nvfp4(Nq, K, rng, wqf, wqs);
            rand_nvfp4(Nk, K, rng, wkf, wks);
            rand_nvfp4(Nv, K, rng, wvf, wvs);
            rand_nvfp4(Ng, K, rng, wgf, wgs);
            auto *dwqf = dev_alloc_copy(wqf), *dwqs = dev_alloc_copy(wqs);
            auto *dwkf = dev_alloc_copy(wkf), *dwks = dev_alloc_copy(wks);
            auto *dwvf = dev_alloc_copy(wvf), *dwvs = dev_alloc_copy(wvs);
            auto *dwgf = dev_alloc_copy(wgf), *dwgs = dev_alloc_copy(wgs);
            __nv_bfloat16 *yq2, *yk2, *yv2, *yg2, *yq3, *yk3, *yv3, *yg3;
            CHECK_CUDA(cudaMalloc(&yq2, (size_t)M * Nq * 2)); CHECK_CUDA(cudaMalloc(&yq3, (size_t)M * Nq * 2));
            CHECK_CUDA(cudaMalloc(&yk2, (size_t)M * Nk * 2)); CHECK_CUDA(cudaMalloc(&yk3, (size_t)M * Nk * 2));
            CHECK_CUDA(cudaMalloc(&yv2, (size_t)M * Nv * 2)); CHECK_CUDA(cudaMalloc(&yv3, (size_t)M * Nv * 2));
            CHECK_CUDA(cudaMalloc(&yg2, (size_t)M * Ng * 2)); CHECK_CUDA(cudaMalloc(&yg3, (size_t)M * Ng * 2));
            const size_t sk_f = 2u * (size_t)M * (size_t)(Nq + Nk + Nv + Ng);
            float* d_sk = nullptr;
            CHECK_CUDA(cudaMalloc(&d_sk, sk_f * sizeof(float)));
            ink::launch_mg_nvfp4_gemv_qkvg(
                dx, dwqf, dwqs, 0.25f, Nq, yq2, dwkf, dwks, 0.3f, Nk, yk2,
                dwvf, dwvs, 0.2f, Nv, yv2, dwgf, dwgs, 0.35f, Ng, yg2,
                M, K, st, 0, 0, 188, d_sk, sk_f, dx_h, true, false);
            ink::launch_mg_nvfp4_gemv_qkvg(
                dx, dwqf, dwqs, 0.25f, Nq, yq3, dwkf, dwks, 0.3f, Nk, yk3,
                dwvf, dwvs, 0.2f, Nv, yv3, dwgf, dwgs, 0.35f, Ng, yg3,
                M, K, st, 0, 0, 188, d_sk, sk_f, dx_h, true, true);
            CHECK_CUDA(cudaStreamSynchronize(st));
            auto check_eq = [&](__nv_bfloat16* a, __nv_bfloat16* b, int n) {
                std::vector<__nv_bfloat16> ha((size_t)M * n), hb((size_t)M * n);
                CHECK_CUDA(cudaMemcpy(ha.data(), a, ha.size() * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hb.data(), b, hb.size() * 2, cudaMemcpyDeviceToHost));
                REQUIRE(count_bf16_bit_diffs(ha, hb) == 0);
            };
            check_eq(yq2, yq3, Nq); check_eq(yk2, yk3, Nk); check_eq(yv2, yv3, Nv); check_eq(yg2, yg3, Ng);
            cudaFree(dwqf); cudaFree(dwqs); cudaFree(dwkf); cudaFree(dwks);
            cudaFree(dwvf); cudaFree(dwvs); cudaFree(dwgf); cudaFree(dwgs);
            cudaFree(yq2); cudaFree(yq3); cudaFree(yk2); cudaFree(yk3);
            cudaFree(yv2); cudaFree(yv3); cudaFree(yg2); cudaFree(yg3); cudaFree(d_sk);
        }

        // 1c. gate_up_swiglu V3 (SK=1 & SK=2, including skip BF16 out==nullptr): 0 bit_diff vs V2!
        {
            std::vector<uint8_t> wgf, wgs, wuf, wus;
            rand_nvfp4(I, K, rng, wgf, wgs);
            rand_nvfp4(I, K, rng, wuf, wus);
            auto *dwgf = dev_alloc_copy(wgf), *dwgs = dev_alloc_copy(wgs);
            auto *dwuf = dev_alloc_copy(wuf), *dwus = dev_alloc_copy(wus);
            __nv_bfloat16 *dy2 = nullptr, *dy3 = nullptr;
            __half *dh2 = nullptr, *dh3 = nullptr, *dh3_skip = nullptr;
            float* d_gusk = nullptr;
            const size_t gusk_f = 4u * (size_t)M * (size_t)I;
            CHECK_CUDA(cudaMalloc(&dy2, (size_t)M * I * 2));
            CHECK_CUDA(cudaMalloc(&dy3, (size_t)M * I * 2));
            CHECK_CUDA(cudaMalloc(&dh2, (size_t)M * I * 2));
            CHECK_CUDA(cudaMalloc(&dh3, (size_t)M * I * 2));
            CHECK_CUDA(cudaMalloc(&dh3_skip, (size_t)M * I * 2));
            CHECK_CUDA(cudaMalloc(&d_gusk, gusk_f * sizeof(float)));
            for (bool use_sk2 : {false, true}) {
                ink::launch_mg_nvfp4_gate_up_swiglu(
                    dx, dwgf, dwgs, 0.25f, dwuf, dwus, 0.35f, dy2, M, I, K, st, 0, 0, 188,
                    dx_h, dh2, true, use_sk2 ? d_gusk : nullptr, use_sk2 ? gusk_f : 0u, false);
                ink::launch_mg_nvfp4_gate_up_swiglu(
                    dx, dwgf, dwgs, 0.25f, dwuf, dwus, 0.35f, dy3, M, I, K, st, 0, 0, 188,
                    dx_h, dh3, true, use_sk2 ? d_gusk : nullptr, use_sk2 ? gusk_f : 0u, true);
                ink::launch_mg_nvfp4_gate_up_swiglu(
                    dx, dwgf, dwgs, 0.25f, dwuf, dwus, 0.35f, nullptr, M, I, K, st, 0, 0, 188,
                    dx_h, dh3_skip, true, use_sk2 ? d_gusk : nullptr, use_sk2 ? gusk_f : 0u, true);
                CHECK_CUDA(cudaStreamSynchronize(st));
                std::vector<__nv_bfloat16> hy2((size_t)M * I), hy3((size_t)M * I);
                std::vector<__half> hh2((size_t)M * I), hh3((size_t)M * I), hh3s((size_t)M * I);
                CHECK_CUDA(cudaMemcpy(hy2.data(), dy2, hy2.size() * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hy3.data(), dy3, hy3.size() * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hh2.data(), dh2, hh2.size() * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hh3.data(), dh3, hh3.size() * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hh3s.data(), dh3_skip, hh3s.size() * 2, cudaMemcpyDeviceToHost));
                REQUIRE(count_bf16_bit_diffs(hy2, hy3) == 0);
                REQUIRE(count_half_bit_diffs(hh2, hh3) == 0);
                REQUIRE(count_half_bit_diffs(hh2, hh3s) == 0);
            }
            cudaFree(dwgf); cudaFree(dwgs); cudaFree(dwuf); cudaFree(dwus);
            cudaFree(dy2); cudaFree(dy3); cudaFree(dh2); cudaFree(dh3); cudaFree(dh3_skip); cudaFree(d_gusk);
        }

        // 1d. lm_head_softcap_v3 & lm_head_argmax_v3 (even V=1056 & odd V=1055): 0 bit_diff vs V2!
        for (int V : {1056, 1055}) {
            std::vector<uint8_t> wf, ws;
            rand_nvfp4(V, K, rng, wf, ws);
            auto *dwf = dev_alloc_copy(wf), *dws = dev_alloc_copy(ws);
            float *d_ref = nullptr, *d_v3 = nullptr;
            CHECK_CUDA(cudaMalloc(&d_ref, (size_t)M * V * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_v3, (size_t)M * V * sizeof(float)));
            ink::launch_mg_nvfp4_lm_head_softcap(
                dx, dwf, dws, 0.25f, 0.196f, 20.0f, d_ref, M, V, K, st, 0, 0, 188, dx_h, true, false);
            ink::launch_mg_nvfp4_lm_head_softcap(
                dx, dwf, dws, 0.25f, 0.196f, 20.0f, d_v3, M, V, K, st, 0, 0, 188, dx_h, true, true);
            const int nb = (V + 47) / 48;
            float* dpv = nullptr;
            int32_t *dpi = nullptr, *do2 = nullptr, *do3 = nullptr;
            CHECK_CUDA(cudaMalloc(&dpv, (size_t)M * nb * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&dpi, (size_t)M * nb * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&do2, (size_t)M * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&do3, (size_t)M * sizeof(int32_t)));
            ink::launch_mg_nvfp4_lm_head_argmax(dx, dx_h, dwf, dws, dpv, dpi, do2, M, V, K, st, false);
            ink::launch_mg_nvfp4_lm_head_argmax(dx, dx_h, dwf, dws, dpv, dpi, do3, M, V, K, st, true);
            CHECK_CUDA(cudaStreamSynchronize(st));
            std::vector<float> h_ref((size_t)M * V), h_v3((size_t)M * V);
            std::vector<int32_t> ho2(M), ho3(M);
            CHECK_CUDA(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_v3.data(), d_v3, h_v3.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ho2.data(), do2, ho2.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ho3.data(), do3, ho3.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            REQUIRE(count_f32_bit_diffs(h_ref, h_v3) == 0);
            REQUIRE(ho2 == ho3);
            cudaFree(dwf); cudaFree(dws); cudaFree(d_ref); cudaFree(d_v3);
            cudaFree(dpv); cudaFree(dpi); cudaFree(do2); cudaFree(do3);
        }
        cudaFree(dx); cudaFree(dx_h);
    }

    // 2. Fused post_norm_res_pre_norm_splitk (SK=2, 3, D=2048 exact 0 bit_diff + D=6656 bdim=832 register-cached)
    for (int D : {2048, 6656}) {
        const int M = 16;
        const int K = 4096;
        auto hx = rand_bf16((size_t)M * K, rng, 0.35f);
        auto hres = rand_bf16((size_t)M * D, rng, 0.5f);
        auto hpw = rand_bf16((size_t)D, rng, 0.25f);
        auto hnw = rand_bf16((size_t)D, rng, 0.25f);
        std::vector<uint8_t> wf, ws;
        rand_nvfp4(D, K, rng, wf, ws);
        auto *dx = dev_alloc_copy(hx), *dpw = dev_alloc_copy(hpw), *dnw = dev_alloc_copy(hnw);
        auto *dwf = dev_alloc_copy(wf), *dws = dev_alloc_copy(ws);
        __half* dx_h = nullptr;
        CHECK_CUDA(cudaMalloc(&dx_h, (size_t)M * K * sizeof(__half)));
        ink::launch_mg_bf16_to_scaled_half(dx, dx_h, M, K, st);
        const size_t sk_f = 4u * (size_t)M * (size_t)D;
        float* d_sk = nullptr;
        CHECK_CUDA(cudaMalloc(&d_sk, sk_f * sizeof(float)));
        __nv_bfloat16 *d_sub = nullptr, *d_res_ref = nullptr, *d_res_fus = nullptr, *d_res_skip = nullptr;
        __nv_bfloat16 *d_nrm_ref = nullptr, *d_nrm_fus = nullptr;
        __half *d_nh_ref = nullptr, *d_nh_fus = nullptr, *d_nh_skip = nullptr;
        CHECK_CUDA(cudaMalloc(&d_sub, (size_t)M * D * 2));
        CHECK_CUDA(cudaMalloc(&d_res_ref, (size_t)M * D * 2));
        CHECK_CUDA(cudaMalloc(&d_res_fus, (size_t)M * D * 2));
        CHECK_CUDA(cudaMalloc(&d_res_skip, (size_t)M * D * 2));
        CHECK_CUDA(cudaMalloc(&d_nrm_ref, (size_t)M * D * 2));
        CHECK_CUDA(cudaMalloc(&d_nrm_fus, (size_t)M * D * 2));
        CHECK_CUDA(cudaMalloc(&d_nh_ref, (size_t)M * D * 2));
        CHECK_CUDA(cudaMalloc(&d_nh_fus, (size_t)M * D * 2));
        CHECK_CUDA(cudaMalloc(&d_nh_skip, (size_t)M * D * 2));

        for (int max_sk : {2, 3}) {
            CHECK_CUDA(cudaMemcpyAsync(d_res_ref, hres.data(), hres.size() * 2, cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(d_res_fus, hres.data(), hres.size() * 2, cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(d_res_skip, hres.data(), hres.size() * 2, cudaMemcpyHostToDevice, st));

            // Reference: reduced splitk -> d_sub -> post_norm_res_pre_norm
            ink::launch_mg_nvfp4_bf16_tc_gemm(
                dx, dwf, dws, 0.28f, d_sub, M, D, K, st, d_sk, 0, sk_f, dx_h, true, max_sk, true, nullptr);
            ink::launch_mg_post_norm_res_pre_norm(
                d_sub, dpw, d_res_ref, dnw, d_nrm_ref, M, D, 1e-6f, 1e-6f, true, st, nullptr, d_nh_ref);

            // Fused: unreduced splitk -> post_norm_res_pre_norm_splitk
            int unred_sk = 0;
            ink::launch_mg_nvfp4_bf16_tc_gemm(
                dx, dwf, dws, 0.28f, d_sub, M, D, K, st, d_sk, 0, sk_f, dx_h, true, max_sk, true, &unred_sk);
            REQUIRE(unred_sk == max_sk);
            ink::launch_mg_post_norm_res_pre_norm_splitk(
                d_sk, unred_sk, 0.28f * 16.0f, dpw, d_res_fus, dnw, d_nrm_fus,
                M, D, 1e-6f, 1e-6f, true, st, nullptr, d_nh_fus);
            ink::launch_mg_post_norm_res_pre_norm_splitk(
                d_sk, unred_sk, 0.28f * 16.0f, dpw, d_res_skip, dnw, nullptr,
                M, D, 1e-6f, 1e-6f, true, st, nullptr, d_nh_skip);
            CHECK_CUDA(cudaStreamSynchronize(st));

            std::vector<__nv_bfloat16> hrr((size_t)M * D), hrf((size_t)M * D), hrs((size_t)M * D);
            std::vector<__nv_bfloat16> hnr((size_t)M * D), hnf((size_t)M * D);
            std::vector<__half> hhr((size_t)M * D), hhf((size_t)M * D), hhs((size_t)M * D);
            CHECK_CUDA(cudaMemcpy(hrr.data(), d_res_ref, hrr.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hrf.data(), d_res_fus, hrf.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hrs.data(), d_res_skip, hrs.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hnr.data(), d_nrm_ref, hnr.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hnf.data(), d_nrm_fus, hnf.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hhr.data(), d_nh_ref, hhr.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hhf.data(), d_nh_fus, hhf.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hhs.data(), d_nh_skip, hhs.size() * 2, cudaMemcpyDeviceToHost));

            REQUIRE(count_bf16_bit_diffs(hrf, hrs) == 0);
            REQUIRE(count_half_bit_diffs(hhf, hhs) == 0);
            if (D == 2048) {
                REQUIRE(count_bf16_bit_diffs(hrr, hrf) == 0);
                REQUIRE(count_bf16_bit_diffs(hnr, hnf) == 0);
                REQUIRE(count_half_bit_diffs(hhr, hhf) == 0);
            } else {
                float ma_r = 0.0f, ma_n = 0.0f;
                REQUIRE(bf16_cosine_sim(hrr, hrf, &ma_r) > 0.99999);
                REQUIRE(bf16_cosine_sim(hnr, hnf, &ma_n) > 0.99999);
            }
        }
        cudaFree(dx); cudaFree(dx_h); cudaFree(dpw); cudaFree(dnw); cudaFree(dwf); cudaFree(dws);
        cudaFree(d_sk); cudaFree(d_sub); cudaFree(d_res_ref); cudaFree(d_res_fus); cudaFree(d_res_skip);
        cudaFree(d_nrm_ref); cudaFree(d_nrm_fus); cudaFree(d_nh_ref); cudaFree(d_nh_fus); cudaFree(d_nh_skip);
    }

    // 3. RADIX_SPLITV (192-CTA Split-V vs 16-CTA radix): 0 bit_diff across B=16 diverse rows!
    {
        const int B = 16, V = 65536;
        std::vector<float> hlogits((size_t)B * V);
        std::vector<ink::MgSampleRowParams> hp(B);
        std::uniform_real_distribution<double> udist(0.0, 1.0);
        for (int b = 0; b < B; ++b) {
            float* row = hlogits.data() + (size_t)b * V;
            for (int i = 0; i < V; ++i) row[i] = -15.0f - 0.0001f * (float)((i + b * 17) % 8192);
            const int active = (b % 4 == 0) ? 5 : ((b % 4 == 1) ? 40 : ((b % 4 == 2) ? 150 : 3000));
            for (int j = 0; j < active; ++j) {
                row[(j * 997 + b * 131 + 7) % V] = 6.0f - 0.04f * (float)(j % 120);
            }
            hp[b] = {};
            hp[b].temp = (b == 0) ? 0.0f : ((b % 3 == 0) ? 0.6f : 1.0f);
            hp[b].top_p = (b % 5 == 0) ? 1.0f : 0.95f;
            hp[b].min_p = (b % 4 == 3) ? 0.05f : 0.0f;
            hp[b].top_k = (b == 1) ? 0 : ((b % 3 == 1) ? 20 : 64);
            hp[b].bias_tok = (b == 2) ? 1234 : -1;
            hp[b].bias_val = (b == 2) ? 2.5f : 0.0f;
            hp[b].uniform_u = udist(rng);
        }
        auto* d_log = dev_alloc_copy(hlogits);
        auto* d_p = dev_alloc_copy(hp);
        int32_t *d_o1 = nullptr, *d_o2 = nullptr, *d_dt = nullptr;
        float* d_dv = nullptr;
        CHECK_CUDA(cudaMalloc(&d_o1, B * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_o2, B * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_dt, sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_dv, sizeof(float)));
        ink::MgSampleSplitvScratch sv{};
        sv.max_B = B;
        const size_t ce = (size_t)B * ink::MgSampleSplitvScratch::kSplits * ink::MgSampleSplitvScratch::kPerSplitK;
        CHECK_CUDA(cudaMalloc(&sv.cand_v, ce * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&sv.cand_i, ce * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&sv.meta, (size_t)B * ink::MgSampleSplitvScratch::kSplits * sizeof(ink::MgSampleSplitvMeta)));

        ink::launch_mg_sample_f32_batch(d_log, B, V, d_p, d_dt, d_dv, d_o1, st, true, nullptr);
        ink::launch_mg_sample_f32_batch(d_log, B, V, d_p, d_dt, d_dv, d_o2, st, true, &sv);
        CHECK_CUDA(cudaStreamSynchronize(st));
        std::vector<int32_t> ho1(B), ho2(B);
        CHECK_CUDA(cudaMemcpy(ho1.data(), d_o1, B * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ho2.data(), d_o2, B * sizeof(int32_t), cudaMemcpyDeviceToHost));
        REQUIRE(ho1 == ho2);
        cudaFree(d_log); cudaFree(d_p); cudaFree(d_o1); cudaFree(d_o2); cudaFree(d_dt); cudaFree(d_dv);
        cudaFree(sv.cand_v); cudaFree(sv.cand_i); cudaFree(sv.meta);
    }

    // 4. PREFILL_RAGGED (QK-norm/RoPE w/ LUT + bank-conflict-free ragged TC attn) vs serial for(i<K)
    {
        const int K = 16, Hq = 32, Hkv = 2, HD = 128, Qdim = Hq * HD, KVdim = Hkv * HD;
        const int lens[K] = {1, 17, 63, 64, 65, 96, 128, 189, 200, 33, 71, 129, 190, 48, 15, 111};
        const int starts_swa[K] = {0, 100, 1990, 2000, 2040, 0, 500, 1950, 0, 2030, 128, 1995, 1900, 0, 2045, 512};
        const int starts_full[K] = {0, 32, 64, 128, 16, 0, 200, 100, 0, 44, 88, 12, 50, 0, 99, 256};
        int offs[K];
        int T_total = 0;
        std::vector<int2> tile_meta;
        for (int i = 0; i < K; ++i) {
            offs[i] = T_total;
            T_total += lens[i];
            for (int qb = 0; qb < lens[i]; qb += 64) {
                tile_meta.push_back(make_int2(i, qb));
            }
        }
        std::vector<float> h_inv(HD / 2);
        for (int d = 0; d < HD / 2; ++d) {
            h_inv[d] = (float)(1.0 / std::pow(500000.0, (double)(2 * d) / (double)HD));
        }
        auto* d_inv = dev_alloc_copy(h_inv);

        auto hq_init = rand_bf16((size_t)T_total * Qdim, rng, 0.45f);
        auto hk_in = rand_bf16((size_t)T_total * KVdim, rng, 0.45f);
        auto hv_in = rand_bf16((size_t)T_total * KVdim, rng, 0.45f);
        auto hgate = rand_bf16((size_t)T_total * Qdim, rng, 1.0f);

        for (int sw : {2048, 0}) {
            const int kv_cap = 2048;
            const int* starts = (sw > 0) ? starts_swa : starts_full;
            std::vector<__nv_bfloat16*> kc_ref(K), vc_ref(K), kc_rag(K), vc_rag(K);
            for (int i = 0; i < K; ++i) {
                auto hk0 = rand_bf16((size_t)kv_cap * KVdim, rng, 0.35f);
                auto hv0 = rand_bf16((size_t)kv_cap * KVdim, rng, 0.35f);
                kc_ref[i] = dev_alloc_copy(hk0);
                vc_ref[i] = dev_alloc_copy(hv0);
                kc_rag[i] = dev_alloc_copy(hk0);
                vc_rag[i] = dev_alloc_copy(hv0);
            }
            auto *dq_ref = dev_alloc_copy(hq_init), *dq_rag = dev_alloc_copy(hq_init);
            auto *dk_in = dev_alloc_copy(hk_in), *dv_in = dev_alloc_copy(hv_in), *dg = dev_alloc_copy(hgate);
            __nv_bfloat16 *dout_ref = nullptr, *dout_rag = nullptr;
            CHECK_CUDA(cudaMalloc(&dout_ref, (size_t)T_total * Qdim * 2));
            CHECK_CUDA(cudaMalloc(&dout_rag, (size_t)T_total * Qdim * 2));

            // Serial reference
            for (int i = 0; i < K; ++i) {
                const size_t off = (size_t)offs[i];
                ink::launch_mg_qk_norm_rope_kv_write(
                    dq_ref + off * Qdim, dk_in + off * KVdim, dv_in + off * KVdim,
                    kc_ref[i], vc_ref[i], nullptr, starts[i], lens[i], Hq, Hkv, HD, kv_cap,
                    (sw > 0) ? 500000.0f : 0.0f, 1e-6f, 1.0f, st, nullptr);
                ink::launch_mg_attn_gated(
                    dq_ref + off * Qdim, dg + off * Qdim, kc_ref[i], vc_ref[i],
                    dout_ref + off * Qdim, nullptr, starts[i], lens[i], Hq, Hkv, HD, kv_cap, sw, st, nullptr);
            }

            // Ragged batched
            auto *d_kc_ptrs = dev_alloc_copy(kc_rag), *d_vc_ptrs = dev_alloc_copy(vc_rag);
            std::vector<int32_t> v_off(offs, offs + K), v_len(lens, lens + K), v_sp(starts, starts + K);
            auto *d_off = dev_alloc_copy(v_off), *d_len = dev_alloc_copy(v_len), *d_sp = dev_alloc_copy(v_sp);
            auto *d_tm = dev_alloc_copy(tile_meta);
            ink::launch_mg_qk_norm_rope_kv_write_ragged(
                dq_rag, dk_in, dv_in, d_kc_ptrs, d_vc_ptrs, d_off, d_len, d_sp,
                K, T_total, Hq, Hkv, HD, kv_cap, (sw > 0) ? 500000.0f : 0.0f, 1e-6f, 1.0f, st,
                (sw > 0) ? d_inv : nullptr);
            ink::launch_mg_attn_gated_prefill_tc_ragged(
                dq_rag, dg, d_kc_ptrs, d_vc_ptrs, dout_rag, d_off, d_len, d_sp, d_tm,
                (int)tile_meta.size(), Hq, Hkv, kv_cap, sw, st);
            CHECK_CUDA(cudaStreamSynchronize(st));

            std::vector<__nv_bfloat16> href((size_t)T_total * Qdim), hrag((size_t)T_total * Qdim);
            CHECK_CUDA(cudaMemcpy(href.data(), dout_ref, href.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hrag.data(), dout_rag, hrag.size() * 2, cudaMemcpyDeviceToHost));
            float ma = 0.0f;
            const double cos = bf16_cosine_sim(href, hrag, &ma);
            REQUIRE(cos > 0.99999 && ma < 0.005f);

            for (int i = 0; i < K; ++i) {
                cudaFree(kc_ref[i]); cudaFree(vc_ref[i]); cudaFree(kc_rag[i]); cudaFree(vc_rag[i]);
            }
            cudaFree(dq_ref); cudaFree(dq_rag); cudaFree(dk_in); cudaFree(dv_in); cudaFree(dg);
            cudaFree(dout_ref); cudaFree(dout_rag); cudaFree(d_kc_ptrs); cudaFree(d_vc_ptrs);
            cudaFree(d_off); cudaFree(d_len); cudaFree(d_sp); cudaFree(d_tm);
        }
        cudaFree(d_inv);
    }

    // 5. launch_mg_split_qkvg_scale_bf16: 0 bit_diff vs host reference!
    {
        const int T = 67, Nq = 256, Nk = 64, Nv = 64, Ng = 256, Ntot = Nq + Nk + Nv + Ng;
        auto hin = rand_bf16((size_t)T * Ntot, rng, 0.7f);
        auto* din = dev_alloc_copy(hin);
        __nv_bfloat16 *dq, *dk, *dv, *dg;
        CHECK_CUDA(cudaMalloc(&dq, (size_t)T * Nq * 2));
        CHECK_CUDA(cudaMalloc(&dk, (size_t)T * Nk * 2));
        CHECK_CUDA(cudaMalloc(&dv, (size_t)T * Nv * 2));
        CHECK_CUDA(cudaMalloc(&dg, (size_t)T * Ng * 2));
        const float sq = 0.25f, sk = 0.5f, sv = 0.75f, sg = 0.125f;
        ink::launch_mg_split_qkvg_scale_bf16(din, dq, sq, Nq, dk, sk, Nk, dv, sv, Nv, dg, sg, Ng, T, st);
        CHECK_CUDA(cudaStreamSynchronize(st));
        auto check_part = [&](__nv_bfloat16* dptr, int col_off, int N, float sc) {
            std::vector<__nv_bfloat16> got((size_t)T * N), ref((size_t)T * N);
            CHECK_CUDA(cudaMemcpy(got.data(), dptr, got.size() * 2, cudaMemcpyDeviceToHost));
            for (int t = 0; t < T; ++t) {
                for (int c = 0; c < N; ++c) {
                    ref[(size_t)t * N + c] = __float2bfloat16(__bfloat162float(hin[(size_t)t * Ntot + col_off + c]) * sc);
                }
            }
            REQUIRE(count_bf16_bit_diffs(got, ref) == 0);
        };
        check_part(dq, 0, Nq, sq);
        check_part(dk, Nq, Nk, sk);
        check_part(dv, Nq + Nk, Nv, sv);
        check_part(dg, Nq + Nk + Nv, Ng, sg);
        cudaFree(din); cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dg);
    }

    // 6. C1 DFlash-2 Verify COAL256_V3 additions:
    //    (a) launch_mg_attn_gated_verify_splitk_tc fused out_half_scaled (0 bit_diff vs separate bf16_to_scaled_half)
    //    (b) 1-tile (K=256) and 2-tile (K=512) COAL256_V3 linear & gate_up edge cases + carveout idempotency
    {
        ink::launch_mg_init_v3_carveout();
        ink::launch_mg_init_v3_carveout();

        // 6a. Verify split-K TC attention fused out_half_scaled (S=16/32, SWA+wrap & Full, pipe_kv=false/true)
        const int T = 16, Hq = 32, Hkv = 2, HD = 128, kv_cap = 2048;
        auto hq = rand_bf16((size_t)T * Hq * HD, rng, 0.3f);
        auto hg = rand_bf16((size_t)T * Hq * HD, rng, 0.6f);
        auto hkc = rand_bf16((size_t)kv_cap * Hkv * HD, rng, 0.3f);
        auto hvc = rand_bf16((size_t)kv_cap * Hkv * HD, rng, 0.3f);
        auto *dq = dev_alloc_copy(hq), *dg = dev_alloc_copy(hg);
        auto *dkc = dev_alloc_copy(hkc), *dvc = dev_alloc_copy(hvc);
        __nv_bfloat16 *dout_ref = nullptr, *dout_f = nullptr;
        __half *dh_ref = nullptr, *dh_f = nullptr;
        CHECK_CUDA(cudaMalloc(&dout_ref, hq.size() * 2));
        CHECK_CUDA(cudaMalloc(&dout_f, hq.size() * 2));
        CHECK_CUDA(cudaMalloc(&dh_ref, hq.size() * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&dh_f, hq.size() * sizeof(__half)));
        ink::MuseGlimmerCudaAttnSplitkScratch sk{};
        sk.max_rows = 16; sk.max_Hq = Hq; sk.max_splits = 32;
        const size_t ml_elems = (size_t)sk.max_rows * sk.max_Hq * sk.max_splits;
        CHECK_CUDA(cudaMalloc(&sk.m, ml_elems * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&sk.l, ml_elems * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&sk.o, ml_elems * HD * sizeof(float)));
        int32_t* d_pos = nullptr;
        CHECK_CUDA(cudaMalloc(&d_pos, sizeof(int32_t)));
        for (int sw : {0, 2048}) {
            const int spos = (sw > 0) ? 2500 : 1200;
            CHECK_CUDA(cudaMemcpy(d_pos, &spos, sizeof(int32_t), cudaMemcpyHostToDevice));
            for (int splits : {16, 32}) {
                for (bool pipe_kv : {false, true}) {
                    ink::launch_mg_attn_gated_verify_splitk_tc(
                        dq, dg, dkc, dvc, dout_ref, &sk, d_pos, spos, T, Hq, Hkv, HD, kv_cap, sw, splits, st, pipe_kv, nullptr);
                    ink::launch_mg_bf16_to_scaled_half(dout_ref, dh_ref, T, Hq * HD, st);
                    ink::launch_mg_attn_gated_verify_splitk_tc(
                        dq, dg, dkc, dvc, dout_f, &sk, d_pos, spos, T, Hq, Hkv, HD, kv_cap, sw, splits, st, pipe_kv, dh_f);
                    CHECK_CUDA(cudaStreamSynchronize(st));
                    std::vector<__nv_bfloat16> ob_ref(hq.size()), ob_f(hq.size());
                    std::vector<uint16_t> oh_ref(hq.size()), oh_f(hq.size());
                    CHECK_CUDA(cudaMemcpy(ob_ref.data(), dout_ref, ob_ref.size() * 2, cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(ob_f.data(), dout_f, ob_f.size() * 2, cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(oh_ref.data(), dh_ref, oh_ref.size() * 2, cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(oh_f.data(), dh_f, oh_f.size() * 2, cudaMemcpyDeviceToHost));
                    REQUIRE(count_bf16_bit_diffs(ob_ref, ob_f) == 0);
                    REQUIRE(oh_ref == oh_f);
                }
            }
        }
        cudaFree(dq); cudaFree(dg); cudaFree(dkc); cudaFree(dvc);
        cudaFree(dout_ref); cudaFree(dout_f); cudaFree(dh_ref); cudaFree(dh_f);
        cudaFree(sk.m); cudaFree(sk.l); cudaFree(sk.o); cudaFree(d_pos);

        // 6b. 1-tile (K=256) and 2-tile (K=512) COAL256_V3 edge cases (linear + gate_up_swiglu)
        for (int K_small : {256, 512}) {
            const int M = 7, N = 192, I = 160;
            auto hx = rand_bf16((size_t)M * K_small, rng, 0.35f);
            auto* dx = dev_alloc_copy(hx);
            __half* dx_h = nullptr;
            CHECK_CUDA(cudaMalloc(&dx_h, (size_t)M * K_small * sizeof(__half)));
            ink::launch_mg_bf16_to_scaled_half(dx, dx_h, M, K_small, st);

            std::vector<uint8_t> wf, ws, wuf, wus;
            rand_nvfp4(N, K_small, rng, wf, ws);
            auto *dwf = dev_alloc_copy(wf), *dws = dev_alloc_copy(ws);
            __nv_bfloat16 *dy_v2 = nullptr, *dy_v3 = nullptr;
            CHECK_CUDA(cudaMalloc(&dy_v2, (size_t)M * N * 2));
            CHECK_CUDA(cudaMalloc(&dy_v3, (size_t)M * N * 2));
            ink::launch_mg_nvfp4_bf16_tc_gemm(dx, dwf, dws, 0.3f, dy_v2, M, N, K_small, st, nullptr, 0, 0, dx_h, true, 1, false);
            ink::launch_mg_nvfp4_bf16_tc_gemm(dx, dwf, dws, 0.3f, dy_v3, M, N, K_small, st, nullptr, 0, 0, dx_h, true, 1, true);
            CHECK_CUDA(cudaStreamSynchronize(st));
            std::vector<__nv_bfloat16> h_v2((size_t)M * N), h_v3((size_t)M * N);
            CHECK_CUDA(cudaMemcpy(h_v2.data(), dy_v2, h_v2.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_v3.data(), dy_v3, h_v3.size() * 2, cudaMemcpyDeviceToHost));
            REQUIRE(count_bf16_bit_diffs(h_v2, h_v3) == 0);
            cudaFree(dwf); cudaFree(dws); cudaFree(dy_v2); cudaFree(dy_v3);

            rand_nvfp4(I, K_small, rng, wf, ws);
            rand_nvfp4(I, K_small, rng, wuf, wus);
            auto *dwgf = dev_alloc_copy(wf), *dwgs = dev_alloc_copy(ws);
            auto *dwuf = dev_alloc_copy(wuf), *dwus = dev_alloc_copy(wus);
            __nv_bfloat16 *dg_v2 = nullptr, *dg_v3 = nullptr;
            __half *dgh_v2 = nullptr, *dgh_v3 = nullptr;
            CHECK_CUDA(cudaMalloc(&dg_v2, (size_t)M * I * 2));
            CHECK_CUDA(cudaMalloc(&dg_v3, (size_t)M * I * 2));
            CHECK_CUDA(cudaMalloc(&dgh_v2, (size_t)M * I * sizeof(__half)));
            CHECK_CUDA(cudaMalloc(&dgh_v3, (size_t)M * I * sizeof(__half)));
            ink::launch_mg_nvfp4_gate_up_swiglu(dx, dwgf, dwgs, 0.3f, dwuf, dwus, 0.25f, dg_v2, M, I, K_small, st, 0, 0, 188, dx_h, dgh_v2, true, nullptr, 0, false);
            ink::launch_mg_nvfp4_gate_up_swiglu(dx, dwgf, dwgs, 0.3f, dwuf, dwus, 0.25f, dg_v3, M, I, K_small, st, 0, 0, 188, dx_h, dgh_v3, true, nullptr, 0, true);
            CHECK_CUDA(cudaStreamSynchronize(st));
            std::vector<__nv_bfloat16> hg2((size_t)M * I), hg3((size_t)M * I);
            std::vector<uint16_t> hgh2((size_t)M * I), hgh3((size_t)M * I);
            CHECK_CUDA(cudaMemcpy(hg2.data(), dg_v2, hg2.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hg3.data(), dg_v3, hg3.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hgh2.data(), dgh_v2, hgh2.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hgh3.data(), dgh_v3, hgh3.size() * 2, cudaMemcpyDeviceToHost));
            REQUIRE(count_bf16_bit_diffs(hg2, hg3) == 0);
            REQUIRE(hgh2 == hgh3);
            cudaFree(dwgf); cudaFree(dwgs); cudaFree(dwuf); cudaFree(dwus);
            cudaFree(dg_v2); cudaFree(dg_v3); cudaFree(dgh_v2); cudaFree(dgh_v3);
            cudaFree(dx); cudaFree(dx_h);
        }
    }

    printf("[PASS] UNIFIED_V3_STACK (COAL256_V3 linear/qkvg/gate_up/lm_head_softcap/lm_head_argmax, "
           "fused post_norm_splitk SK=2/3 D={2048,6656}, 192-CTA RADIX_SPLITV=0 bit_diff, "
           "PREFILL_RAGGED K=16 SWA+wrap & Full cos>0.99999, split_qkvg_scale=0 bit_diff, "
           "C1 verify fused out_half_scaled & K={256,512} edge=0 bit_diff)!\n");
}

} // namespace

void test_prefill_fast_ttft_stack(cudaStream_t st, std::mt19937& rng) {
    // 1. Register-cached bdim=832 mg_post_norm_res_pre_norm vs bdim=256 (T=186, D=6656)
    {
        const int T = 186;
        const int D = 6656;
        auto h_sub = rand_bf16((size_t)T * D, rng, 0.4f);
        auto h_res = rand_bf16((size_t)T * D, rng, 0.4f);
        auto h_pw = rand_bf16(D, rng, 0.25f);
        auto h_nw = rand_bf16(D, rng, 0.25f);
        auto* d_sub = dev_alloc_copy(h_sub);
        auto* d_res0 = dev_alloc_copy(h_res);
        auto* d_res1 = dev_alloc_copy(h_res);
        auto* d_pw = dev_alloc_copy(h_pw);
        auto* d_nw = dev_alloc_copy(h_nw);
        __nv_bfloat16 *d_n0 = nullptr, *d_n1 = nullptr;
        __half *d_h0 = nullptr, *d_h1 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_n0, (size_t)T * D * 2));
        CHECK_CUDA(cudaMalloc(&d_n1, (size_t)T * D * 2));
        CHECK_CUDA(cudaMalloc(&d_h0, (size_t)T * D * 2));
        CHECK_CUDA(cudaMalloc(&d_h1, (size_t)T * D * 2));

        ink::launch_mg_post_norm_res_pre_norm(
            d_sub, d_pw, d_res0, d_nw, d_n0, T, D, 1e-8f, 1e-5f, true, st, nullptr, d_h0, false);
        ink::launch_mg_post_norm_res_pre_norm(
            d_sub, d_pw, d_res1, d_nw, d_n1, T, D, 1e-8f, 1e-5f, true, st, nullptr, d_h1, true);
        CHECK_CUDA(cudaStreamSynchronize(st));

        std::vector<__nv_bfloat16> hr0((size_t)T * D), hr1((size_t)T * D);
        std::vector<__nv_bfloat16> hn0((size_t)T * D), hn1((size_t)T * D);
        std::vector<__half> hh0((size_t)T * D), hh1((size_t)T * D);
        CHECK_CUDA(cudaMemcpy(hr0.data(), d_res0, hr0.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hr1.data(), d_res1, hr1.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hn0.data(), d_n0, hn0.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hn1.data(), d_n1, hn1.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hh0.data(), d_h0, hh0.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hh1.data(), d_h1, hh1.size() * 2, cudaMemcpyDeviceToHost));

        float ma_r = 0.0f, ma_n = 0.0f;
        const double cos_r = bf16_cosine_sim(hr0, hr1, &ma_r);
        const double cos_n = bf16_cosine_sim(hn0, hn1, &ma_n);
        // bdim=832 vs bdim=256 FP32 reduction order may flip 1 BF16 ULP (0.0078125 on [1, 2))
        REQUIRE(cos_r > 0.999999 && ma_r < 0.016f);
        REQUIRE(cos_n > 0.999999 && ma_n < 0.016f);
        double max_hd = 0.0;
        for (size_t i = 0; i < hh0.size(); ++i) {
            max_hd = std::max(max_hd, std::fabs((double)__half2float(hh0[i]) - (double)__half2float(hh1[i])));
        }
        REQUIRE(max_hd < 0.002);

        cudaFree(d_sub); cudaFree(d_res0); cudaFree(d_res1); cudaFree(d_pw); cudaFree(d_nw);
        cudaFree(d_n0); cudaFree(d_n1); cudaFree(d_h0); cudaFree(d_h1);
    }

    // 2. 1-warp-per-head QK-norm + RoPE + KV write (RoPE + LUT, RoPE no-LUT, NoPE, SWA ring wrap)
    {
        const int T = 186;
        const int Hq = 32;
        const int Hkv = 2;
        const int HD = 128;
        const int kv_cap = 2048;
        const int start_pos = 1980; // wraps across kv_cap=2048!
        std::vector<float> h_inv(HD / 2);
        for (int d = 0; d < HD / 2; ++d) {
            h_inv[d] = (float)(1.0 / std::pow(500000.0, (double)(2 * d) / (double)HD));
        }
        auto* d_inv = dev_alloc_copy(h_inv);

        for (int mode = 0; mode < 3; ++mode) {
            const float theta = (mode == 2) ? 0.0f : 500000.0f;
            const float* lut = (mode == 0) ? d_inv : nullptr;
            auto h_q = rand_bf16((size_t)T * Hq * HD, rng, 0.5f);
            auto h_k = rand_bf16((size_t)T * Hkv * HD, rng, 0.5f);
            auto h_v = rand_bf16((size_t)T * Hkv * HD, rng, 0.5f);
            auto* dq0 = dev_alloc_copy(h_q);
            auto* dq1 = dev_alloc_copy(h_q);
            auto* dk = dev_alloc_copy(h_k);
            auto* dv = dev_alloc_copy(h_v);
            __nv_bfloat16 *dkc0 = nullptr, *dvc0 = nullptr, *dkc1 = nullptr, *dvc1 = nullptr;
            const size_t kv_elems = (size_t)kv_cap * Hkv * HD;
            CHECK_CUDA(cudaMalloc(&dkc0, kv_elems * 2));
            CHECK_CUDA(cudaMalloc(&dvc0, kv_elems * 2));
            CHECK_CUDA(cudaMalloc(&dkc1, kv_elems * 2));
            CHECK_CUDA(cudaMalloc(&dvc1, kv_elems * 2));
            CHECK_CUDA(cudaMemsetAsync(dkc0, 0, kv_elems * 2, st));
            CHECK_CUDA(cudaMemsetAsync(dvc0, 0, kv_elems * 2, st));
            CHECK_CUDA(cudaMemsetAsync(dkc1, 0, kv_elems * 2, st));
            CHECK_CUDA(cudaMemsetAsync(dvc1, 0, kv_elems * 2, st));

            ink::launch_mg_qk_norm_rope_kv_write(
                dq0, dk, dv, dkc0, dvc0, nullptr, start_pos, T, Hq, Hkv, HD, kv_cap, theta, 1e-5f, 1.15f, st, lut, false);
            ink::launch_mg_qk_norm_rope_kv_write(
                dq1, dk, dv, dkc1, dvc1, nullptr, start_pos, T, Hq, Hkv, HD, kv_cap, theta, 1e-5f, 1.15f, st, lut, true);
            CHECK_CUDA(cudaStreamSynchronize(st));

            std::vector<__nv_bfloat16> q0(h_q.size()), q1(h_q.size());
            std::vector<__nv_bfloat16> kc0(kv_elems), kc1(kv_elems), vc0(kv_elems), vc1(kv_elems);
            CHECK_CUDA(cudaMemcpy(q0.data(), dq0, q0.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(q1.data(), dq1, q1.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(kc0.data(), dkc0, kv_elems * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(kc1.data(), dkc1, kv_elems * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(vc0.data(), dvc0, kv_elems * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(vc1.data(), dvc1, kv_elems * 2, cudaMemcpyDeviceToHost));

            float ma_q = 0.0f, ma_k = 0.0f;
            const double cos_q = bf16_cosine_sim(q0, q1, &ma_q);
            const double cos_k = bf16_cosine_sim(kc0, kc1, &ma_k);
            REQUIRE(cos_q > 0.999999 && ma_q < 0.016f);
            REQUIRE(cos_k > 0.999999 && ma_k < 0.016f);
            REQUIRE(count_bf16_bit_diffs(vc0, vc1) == 0);

            cudaFree(dq0); cudaFree(dq1); cudaFree(dk); cudaFree(dv);
            cudaFree(dkc0); cudaFree(dvc0); cudaFree(dkc1); cudaFree(dvc1);
        }
        cudaFree(d_inv);
    }

    // 3. Fast solo prefill TC attention (BQ=32 at T=186 & BQ=64 at T=416; SWA+wrap & Full) vs baseline
    {
        const int Hq = 32;
        const int Hkv = 2;
        const int HD = 128;
        const int kv_cap = 2048;
        auto h_kc = rand_bf16((size_t)kv_cap * Hkv * HD, rng, 0.35f);
        auto h_vc = rand_bf16((size_t)kv_cap * Hkv * HD, rng, 0.35f);
        auto* dkc = dev_alloc_copy(h_kc);
        auto* dvc = dev_alloc_copy(h_vc);

        double worst_cos = 1.0, worst_ma = 0.0;
        for (int T : {186, 416}) {
            auto h_q = rand_bf16((size_t)T * Hq * HD, rng, 0.35f);
            auto h_g = rand_bf16((size_t)T * Hq * HD, rng, 0.5f);
            auto* dq = dev_alloc_copy(h_q);
            auto* dg = dev_alloc_copy(h_g);
            __nv_bfloat16 *do0 = nullptr, *do1 = nullptr;
            const size_t n_out = (size_t)T * Hq * HD;
            CHECK_CUDA(cudaMalloc(&do0, n_out * 2));
            CHECK_CUDA(cudaMalloc(&do1, n_out * 2));

            for (int cfg_idx = 0; cfg_idx < 2; ++cfg_idx) {
                const int start_pos = (cfg_idx == 0) ? 1950 : 0;
                const int swa = (cfg_idx == 0) ? 2048 : 0;
                ink::launch_mg_attn_gated(
                    dq, dg, dkc, dvc, do0, nullptr, start_pos, T, Hq, Hkv, HD, kv_cap, swa, st, nullptr, 0, false);
                ink::launch_mg_attn_gated(
                    dq, dg, dkc, dvc, do1, nullptr, start_pos, T, Hq, Hkv, HD, kv_cap, swa, st, nullptr, 0, true);
                CHECK_CUDA(cudaStreamSynchronize(st));

                std::vector<__nv_bfloat16> o0(n_out), o1(n_out);
                CHECK_CUDA(cudaMemcpy(o0.data(), do0, n_out * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(o1.data(), do1, n_out * 2, cudaMemcpyDeviceToHost));
                float ma = 0.0f;
                const double cos = bf16_cosine_sim(o0, o1, &ma);
                worst_cos = std::min(worst_cos, cos);
                worst_ma = std::max(worst_ma, (double)ma);
                REQUIRE(cos > 0.99999 && ma < 0.002f);
            }
            cudaFree(dq); cudaFree(dg); cudaFree(do0); cudaFree(do1);
        }
        cudaFree(dkc); cudaFree(dvc);
        printf("[PASS] PREFILL_FAST_TTFT (reg-cached norm D=6656, 1-warp QK-RoPE SWA+wrap/NoPE, BQ=32/64 BK=32 solo prefill attn): "
               "worst_cos=%.7f (>0.99999), worst_max_abs=%.6f (<0.002)\n", worst_cos, worst_ma);
    }

    // 4. Phase 2: Inline norm -> nvfp4_swiz (rmsnorm + post_norm_res_pre_norm, 0 bit_diff incl. zero-padded rows)
    //    AND last_row_only dynamic d_real_rows
    {
        const int T_bucket = 256;
        const int T_real = 186;
        const int M_pad = 256;
        const int M_s_pad = 256;
        const int D = 6656;
        const size_t fp4_bytes = (size_t)M_pad * (size_t)(D / 2);
        const size_t sc_bytes = (size_t)M_s_pad * (size_t)(D / 16);

        auto h_x = rand_bf16((size_t)T_bucket * D, rng, 0.5f);
        auto h_sub = rand_bf16((size_t)T_bucket * D, rng, 0.5f);
        auto h_res = rand_bf16((size_t)T_bucket * D, rng, 0.5f);
        auto h_pw = rand_bf16(D, rng, 0.25f);
        auto h_nw = rand_bf16(D, rng, 0.25f);

        auto* dx = dev_alloc_copy(h_x);
        auto* dsub = dev_alloc_copy(h_sub);
        auto* dres_ref = dev_alloc_copy(h_res);
        auto* dres_fus = dev_alloc_copy(h_res);
        auto* dres_last0 = dev_alloc_copy(h_res);
        auto* dres_last1 = dev_alloc_copy(h_res);
        auto* dpw = dev_alloc_copy(h_pw);
        auto* dnw = dev_alloc_copy(h_nw);

        int32_t* d_real_T = nullptr;
        CHECK_CUDA(cudaMalloc(&d_real_T, sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpyAsync(d_real_T, &T_real, sizeof(int32_t), cudaMemcpyHostToDevice, st));

        __nv_bfloat16 *dnorm_ref = nullptr, *dlast0 = nullptr, *dlast1 = nullptr;
        uint8_t *dfp4_ref = nullptr, *dsc_ref = nullptr, *dfp4_fus = nullptr, *dsc_fus = nullptr;
        CHECK_CUDA(cudaMalloc(&dnorm_ref, (size_t)T_bucket * D * 2));
        CHECK_CUDA(cudaMalloc(&dlast0, (size_t)D * 2));
        CHECK_CUDA(cudaMalloc(&dlast1, (size_t)D * 2));
        CHECK_CUDA(cudaMalloc(&dfp4_ref, fp4_bytes));
        CHECK_CUDA(cudaMalloc(&dsc_ref, sc_bytes));
        CHECK_CUDA(cudaMalloc(&dfp4_fus, fp4_bytes));
        CHECK_CUDA(cudaMalloc(&dsc_fus, sc_bytes));

        // 4a. rmsnorm inline nvfp4_swiz (out=nullptr) vs rmsnorm(bdim=256 ref) & bdim=832 + quant
        //     Test both M_s_pad == M_pad (T_bucket=256) AND M_s_pad > M_pad (T_bucket=64, M_pad=64, M_s_pad=128)
        CHECK_CUDA(cudaMemsetAsync(dfp4_ref, 0xA5, fp4_bytes, st));
        CHECK_CUDA(cudaMemsetAsync(dsc_ref, 0x5A, sc_bytes, st));
        CHECK_CUDA(cudaMemsetAsync(dfp4_fus, 0xA5, fp4_bytes, st));
        CHECK_CUDA(cudaMemsetAsync(dsc_fus, 0x5A, sc_bytes, st));
        __nv_bfloat16* dnorm_b256 = nullptr;
        CHECK_CUDA(cudaMalloc(&dnorm_b256, (size_t)T_real * D * 2));
        ink::launch_mg_rmsnorm(dx, dnw, dnorm_b256, T_real, D, 1e-5f, true, st);
        ink::launch_mg_rmsnorm(dx, dnw, dnorm_ref, T_bucket, D, 1e-5f, true, st,
                               nullptr, dfp4_ref, dsc_ref, M_pad, M_s_pad, d_real_T);
        ink::launch_mg_quant_bf16_to_nvfp4_swiz(dnorm_ref, dfp4_ref, dsc_ref, T_bucket, M_pad, M_s_pad, D, st, d_real_T);
        ink::launch_mg_rmsnorm(dx, dnw, nullptr, T_bucket, D, 1e-5f, true, st,
                               nullptr, dfp4_fus, dsc_fus, M_pad, M_s_pad, d_real_T);
        CHECK_CUDA(cudaStreamSynchronize(st));
        std::vector<__nv_bfloat16> hn_b256((size_t)T_real * D), hn_b832((size_t)T_real * D);
        CHECK_CUDA(cudaMemcpy(hn_b256.data(), dnorm_b256, hn_b256.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hn_b832.data(), dnorm_ref, hn_b832.size() * 2, cudaMemcpyDeviceToHost));
        float ma_rms = 0.0f;
        REQUIRE(bf16_cosine_sim(hn_b256, hn_b832, &ma_rms) > 0.999999 && ma_rms < 0.016f);
        cudaFree(dnorm_b256);

        std::vector<uint8_t> hf0(fp4_bytes), hf1(fp4_bytes), hs0(sc_bytes), hs1(sc_bytes);
        CHECK_CUDA(cudaMemcpy(hf0.data(), dfp4_ref, fp4_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hf1.data(), dfp4_fus, fp4_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hs0.data(), dsc_ref, sc_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hs1.data(), dsc_fus, sc_bytes, cudaMemcpyDeviceToHost));
        REQUIRE(hf0 == hf1);
        REQUIRE(hs0 == hs1);

        // 4a-pad: M_s_pad > M_pad case (T_bucket=64, T_real=45, M_pad=64, M_s_pad=128)
        {
            const int T_b64 = 64, T_r45 = 45, Mp64 = 64, Msp128 = 128;
            const size_t fp4_b64 = (size_t)Mp64 * (size_t)(D / 2);
            const size_t sc_b128 = (size_t)Msp128 * (size_t)(D / 16);
            CHECK_CUDA(cudaMemcpyAsync(d_real_T, &T_r45, sizeof(int32_t), cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemsetAsync(dfp4_ref, 0xBB, fp4_bytes, st));
            CHECK_CUDA(cudaMemsetAsync(dsc_ref, 0x77, sc_b128, st));
            CHECK_CUDA(cudaMemsetAsync(dfp4_fus, 0xBB, fp4_bytes, st));
            CHECK_CUDA(cudaMemsetAsync(dsc_fus, 0x77, sc_b128, st));
            ink::launch_mg_rmsnorm(dx, dnw, dnorm_ref, T_b64, D, 1e-5f, true, st,
                                   nullptr, dfp4_ref, dsc_ref, Mp64, Msp128, d_real_T);
            ink::launch_mg_quant_bf16_to_nvfp4_swiz(dnorm_ref, dfp4_ref, dsc_ref, T_b64, Mp64, Msp128, D, st, d_real_T);
            ink::launch_mg_rmsnorm(dx, dnw, nullptr, T_b64, D, 1e-5f, true, st,
                                   nullptr, dfp4_fus, dsc_fus, Mp64, Msp128, d_real_T);
            CHECK_CUDA(cudaStreamSynchronize(st));
            std::vector<uint8_t> f0(fp4_bytes), f1(fp4_bytes), s0(sc_b128), s1(sc_b128);
            CHECK_CUDA(cudaMemcpy(f0.data(), dfp4_ref, fp4_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(f1.data(), dfp4_fus, fp4_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(s0.data(), dsc_ref, sc_b128, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(s1.data(), dsc_fus, sc_b128, cudaMemcpyDeviceToHost));
            REQUIRE(f0 == f1);
            REQUIRE(s0 == s1);
            // Verify rows >= Mp64 in dfp4_fus were NOT overwritten (sentinel 0xBB preserved!)
            for (size_t idx = fp4_b64; idx < fp4_bytes; ++idx) {
                REQUIRE(f1[idx] == 0xBBu);
            }
            CHECK_CUDA(cudaMemcpyAsync(d_real_T, &T_real, sizeof(int32_t), cudaMemcpyHostToDevice, st));
        }

        // 4b. post_norm_res_pre_norm inline nvfp4_swiz (next_norm_out=nullptr) vs unfused bdim=832 + quant (0 bit_diff!)
        CHECK_CUDA(cudaMemsetAsync(dfp4_ref, 0xCC, fp4_bytes, st));
        CHECK_CUDA(cudaMemsetAsync(dsc_ref, 0x33, sc_bytes, st));
        CHECK_CUDA(cudaMemsetAsync(dfp4_fus, 0xCC, fp4_bytes, st));
        CHECK_CUDA(cudaMemsetAsync(dsc_fus, 0x33, sc_bytes, st));
        ink::launch_mg_post_norm_res_pre_norm(
            dsub, dpw, dres_ref, dnw, dnorm_ref, T_real, D, 1e-5f, 1e-5f, true, st,
            nullptr, nullptr, true);
        ink::launch_mg_quant_bf16_to_nvfp4_swiz(dnorm_ref, dfp4_ref, dsc_ref, T_real, M_pad, M_s_pad, D, st);
        ink::launch_mg_post_norm_res_pre_norm(
            dsub, dpw, dres_fus, dnw, nullptr, T_bucket, D, 1e-5f, 1e-5f, true, st,
            nullptr, nullptr, true, dfp4_fus, dsc_fus, M_pad, M_s_pad, d_real_T, false);
        CHECK_CUDA(cudaStreamSynchronize(st));
        CHECK_CUDA(cudaMemcpy(hf0.data(), dfp4_ref, fp4_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hf1.data(), dfp4_fus, fp4_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hs0.data(), dsc_ref, sc_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hs1.data(), dsc_fus, sc_bytes, cudaMemcpyDeviceToHost));
        REQUIRE(hf0 == hf1);
        REQUIRE(hs0 == hs1);
        std::vector<__nv_bfloat16> rr0((size_t)T_bucket * D), rr1((size_t)T_bucket * D);
        CHECK_CUDA(cudaMemcpy(rr0.data(), dres_ref, rr0.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(rr1.data(), dres_fus, rr1.size() * 2, cudaMemcpyDeviceToHost));
        REQUIRE(count_bf16_bit_diffs(rr0, rr1) == 0);

        // 4c. last_row_only=true with d_real_T vs direct offset (T_real-1)*D (0 bit_diff!)
        const size_t last_off = (size_t)(T_real - 1) * (size_t)D;
        ink::launch_mg_post_norm_res_pre_norm(
            dsub + last_off, dpw, dres_last0 + last_off, dnw, dlast0, 1, D, 1e-5f, 1e-5f, false, st,
            nullptr, nullptr, true);
        ink::launch_mg_post_norm_res_pre_norm(
            dsub, dpw, dres_last1, dnw, dlast1, T_bucket, D, 1e-5f, 1e-5f, false, st,
            nullptr, nullptr, true, nullptr, nullptr, 0, 0, d_real_T, true);
        CHECK_CUDA(cudaStreamSynchronize(st));
        std::vector<__nv_bfloat16> l0(D), l1(D), lr0((size_t)T_bucket * D), lr1((size_t)T_bucket * D);
        CHECK_CUDA(cudaMemcpy(l0.data(), dlast0, (size_t)D * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(l1.data(), dlast1, (size_t)D * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(lr0.data(), dres_last0, lr0.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(lr1.data(), dres_last1, lr1.size() * 2, cudaMemcpyDeviceToHost));
        REQUIRE(count_bf16_bit_diffs(l0, l1) == 0);
        REQUIRE(count_bf16_bit_diffs(lr0, lr1) == 0);

        cudaFree(dx); cudaFree(dsub); cudaFree(dres_ref); cudaFree(dres_fus);
        cudaFree(dres_last0); cudaFree(dres_last1); cudaFree(dpw); cudaFree(dnw);
        cudaFree(d_real_T); cudaFree(dnorm_ref); cudaFree(dlast0); cudaFree(dlast1);
        cudaFree(dfp4_ref); cudaFree(dsc_ref); cudaFree(dfp4_fus); cudaFree(dsc_fus);
    }

    // 5. Phase 2: Bucketed CUDA Graph capture (T_bucket=256) replayed across two dynamic (T_real, start_pos) pairs
    //    Verifies 0 bit_diff vs eager PF1 AND zero KV cache corruption beyond start_pos + T_real!
    {
        const int T_bucket = 256;
        const int Hq = 32, Hkv = 2, HD = 128, kv_cap = 2048;
        const size_t q_elems = (size_t)T_bucket * Hq * HD;
        const size_t kv_in_elems = (size_t)T_bucket * Hkv * HD;
        const size_t kv_cache_elems = (size_t)kv_cap * Hkv * HD;

        std::vector<float> h_inv(HD / 2);
        for (int d = 0; d < HD / 2; ++d) {
            h_inv[d] = (float)(1.0 / std::pow(500000.0, (double)(2 * d) / (double)HD));
        }
        auto* d_inv = dev_alloc_copy(h_inv);
        auto h_q = rand_bf16(q_elems, rng, 0.35f);
        auto h_k = rand_bf16(kv_in_elems, rng, 0.35f);
        auto h_v = rand_bf16(kv_in_elems, rng, 0.35f);
        auto h_g = rand_bf16(q_elems, rng, 0.5f);
        auto h_kc_init = rand_bf16(kv_cache_elems, rng, 0.25f);
        auto h_vc_init = rand_bf16(kv_cache_elems, rng, 0.25f);

        __nv_bfloat16 *dq_g = nullptr, *dk_g = nullptr, *dv_g = nullptr, *dg_g = nullptr;
        __nv_bfloat16 *dkc_g = nullptr, *dvc_g = nullptr, *dout_g = nullptr;
        __nv_bfloat16 *dq_e = nullptr, *dkc_e = nullptr, *dvc_e = nullptr, *dout_e = nullptr;
        int32_t *d_pos = nullptr, *d_real_T = nullptr;
        CHECK_CUDA(cudaMalloc(&dq_g, q_elems * 2));
        CHECK_CUDA(cudaMalloc(&dk_g, kv_in_elems * 2));
        CHECK_CUDA(cudaMalloc(&dv_g, kv_in_elems * 2));
        CHECK_CUDA(cudaMalloc(&dg_g, q_elems * 2));
        CHECK_CUDA(cudaMalloc(&dkc_g, kv_cache_elems * 2));
        CHECK_CUDA(cudaMalloc(&dvc_g, kv_cache_elems * 2));
        CHECK_CUDA(cudaMalloc(&dout_g, q_elems * 2));
        CHECK_CUDA(cudaMalloc(&dq_e, q_elems * 2));
        CHECK_CUDA(cudaMalloc(&dkc_e, kv_cache_elems * 2));
        CHECK_CUDA(cudaMalloc(&dvc_e, kv_cache_elems * 2));
        CHECK_CUDA(cudaMalloc(&dout_e, q_elems * 2));
        CHECK_CUDA(cudaMalloc(&d_pos, sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_real_T, sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpyAsync(dk_g, h_k.data(), kv_in_elems * 2, cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(dv_g, h_v.data(), kv_in_elems * 2, cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(dg_g, h_g.data(), q_elems * 2, cudaMemcpyHostToDevice, st));

        // Capture ONCE at T_bucket=256
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
        ink::launch_mg_qk_norm_rope_kv_write(
            dq_g, dk_g, dv_g, dkc_g, dvc_g, d_pos, 0, T_bucket, Hq, Hkv, HD, kv_cap,
            500000.0f, 1e-5f, 1.15f, st, d_inv, true, d_real_T);
        ink::launch_mg_attn_gated(
            dq_g, dg_g, dkc_g, dvc_g, dout_g, d_pos, 0, T_bucket, Hq, Hkv, HD, kv_cap,
            2048, st, nullptr, 0, true, d_real_T);
        CHECK_CUDA(cudaStreamEndCapture(st, &graph));
        CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CHECK_CUDA(cudaGraphDestroy(graph));

        const int cases[2][2] = {{186, 0}, {193, 16}};
        for (int ci = 0; ci < 2; ++ci) {
            const int T_real = cases[ci][0];
            const int sp = cases[ci][1];
            CHECK_CUDA(cudaMemcpyAsync(dq_g, h_q.data(), q_elems * 2, cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(dq_e, h_q.data(), q_elems * 2, cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(dkc_g, h_kc_init.data(), kv_cache_elems * 2, cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(dvc_g, h_vc_init.data(), kv_cache_elems * 2, cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(dkc_e, h_kc_init.data(), kv_cache_elems * 2, cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(dvc_e, h_vc_init.data(), kv_cache_elems * 2, cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemsetAsync(dout_g, 0, q_elems * 2, st));
            CHECK_CUDA(cudaMemsetAsync(dout_e, 0, q_elems * 2, st));
            CHECK_CUDA(cudaMemcpyAsync(d_pos, &sp, sizeof(int32_t), cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(d_real_T, &T_real, sizeof(int32_t), cudaMemcpyHostToDevice, st));

            CHECK_CUDA(cudaGraphLaunch(exec, st));

            ink::launch_mg_qk_norm_rope_kv_write(
                dq_e, dk_g, dv_g, dkc_e, dvc_e, nullptr, sp, T_real, Hq, Hkv, HD, kv_cap,
                500000.0f, 1e-5f, 1.15f, st, d_inv, true);
            ink::launch_mg_attn_gated(
                dq_e, dg_g, dkc_e, dvc_e, dout_e, nullptr, sp, T_real, Hq, Hkv, HD, kv_cap,
                2048, st, nullptr, 0, true);
            CHECK_CUDA(cudaStreamSynchronize(st));

            const size_t active_out = (size_t)T_real * Hq * HD;
            std::vector<__nv_bfloat16> og(active_out), oe(active_out);
            std::vector<__nv_bfloat16> kcg(kv_cache_elems), kce(kv_cache_elems), vcg(kv_cache_elems), vce(kv_cache_elems);
            CHECK_CUDA(cudaMemcpy(og.data(), dout_g, active_out * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(oe.data(), dout_e, active_out * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(kcg.data(), dkc_g, kv_cache_elems * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(kce.data(), dkc_e, kv_cache_elems * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(vcg.data(), dvc_g, kv_cache_elems * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(vce.data(), dvc_e, kv_cache_elems * 2, cudaMemcpyDeviceToHost));
            REQUIRE(count_bf16_bit_diffs(og, oe) == 0);
            REQUIRE(count_bf16_bit_diffs(kcg, kce) == 0);
            REQUIRE(count_bf16_bit_diffs(vcg, vce) == 0);
        }

        CHECK_CUDA(cudaGraphExecDestroy(exec));
        cudaFree(d_inv); cudaFree(dq_g); cudaFree(dk_g); cudaFree(dv_g); cudaFree(dg_g);
        cudaFree(dkc_g); cudaFree(dvc_g); cudaFree(dout_g);
        cudaFree(dq_e); cudaFree(dkc_e); cudaFree(dvc_e); cudaFree(dout_e);
        cudaFree(d_pos); cudaFree(d_real_T);
        printf("[PASS] PREFILL_FAST_PHASE2 (inline rmsnorm/post_norm->nvfp4_swiz 0 bit_diff, last_row_only 0 bit_diff, "
               "bucketed T=256 CUDA Graph dynamic replay T=186/sp=0 & T=193/sp=16 0 bit_diff + 0 KV overwrite)\n");
    }
}

static double f32_cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    REQUIRE(a.size() == b.size());
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    if (na == 0.0 && nb == 0.0) return 1.0;
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

static std::vector<float> dequant_nvfp4_swiz_host(
    const std::vector<uint8_t>& fp4,
    const std::vector<uint8_t>& sc_swiz,
    int M, int K) {
    const int K_s = K >> 4;
    std::vector<float> out((size_t)M * (size_t)K, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int b = 0; b < K_s; ++b) {
            const uint8_t s_u8 = sc_swiz[ink::muse_glimmer_nvfp4_swizzle_idx_host(m, b, K_s)];
            const float sc = ink::muse_glimmer_e4m3_branchless(s_u8);
            const size_t fp4_off = (size_t)m * (size_t)(K >> 1) + (size_t)b * 8u;
            for (int i = 0; i < 8; ++i) {
                const uint8_t byte = fp4[fp4_off + (size_t)i];
                out[(size_t)m * (size_t)K + (size_t)b * 16u + (size_t)(2 * i + 0)] = host_e2m1(byte & 0xFu) * sc;
                out[(size_t)m * (size_t)K + (size_t)b * 16u + (size_t)(2 * i + 1)] = host_e2m1((byte >> 4) & 0xFu) * sc;
            }
        }
    }
    return out;
}

void test_long_prefill_l1235_stack(cudaStream_t st, std::mt19937& rng) {
    // 1. L1 (SWIZ_FAST): coalesced quant_bf16_to_nvfp4_swiz (0 byte diff) + bdim=416 norm->swiz (D=6656)
    {
        const int D = 6656;
        const int T = 186, M_pad = 192, M_s_pad = 256;
        const size_t fp4_bytes = (size_t)M_pad * (size_t)(D >> 1);
        const size_t fp4_alloc = (size_t)M_s_pad * (size_t)(D >> 1);
        const size_t sc_bytes = (size_t)M_s_pad * (size_t)(D >> 4);

        auto h_x = rand_bf16((size_t)M_pad * D, rng, 0.5f);
        auto h_sub = rand_bf16((size_t)M_pad * D, rng, 0.5f);
        auto h_res = rand_bf16((size_t)M_pad * D, rng, 0.5f);
        auto h_pw = rand_bf16(D, rng, 0.25f);
        auto h_nw = rand_bf16(D, rng, 0.25f);

        auto* dx = dev_alloc_copy(h_x);
        auto* dsub = dev_alloc_copy(h_sub);
        auto* dres0 = dev_alloc_copy(h_res);
        auto* dres1 = dev_alloc_copy(h_res);
        auto* dpw = dev_alloc_copy(h_pw);
        auto* dnw = dev_alloc_copy(h_nw);
        int32_t* d_real_M = nullptr;
        CHECK_CUDA(cudaMalloc(&d_real_M, sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpyAsync(d_real_M, &T, sizeof(int32_t), cudaMemcpyHostToDevice, st));

        uint8_t *df0 = nullptr, *ds0 = nullptr, *df1 = nullptr, *ds1 = nullptr;
        __nv_bfloat16 *dn0 = nullptr, *dn1 = nullptr;
        CHECK_CUDA(cudaMalloc(&df0, fp4_alloc));
        CHECK_CUDA(cudaMalloc(&ds0, sc_bytes));
        CHECK_CUDA(cudaMalloc(&df1, fp4_alloc));
        CHECK_CUDA(cudaMalloc(&ds1, sc_bytes));
        CHECK_CUDA(cudaMalloc(&dn0, (size_t)M_pad * D * 2));
        CHECK_CUDA(cudaMalloc(&dn1, (size_t)M_pad * D * 2));

        // 1a. quant_bf16_to_nvfp4_swiz swiz_fast=true vs false -> 0 byte diff + sentinel preserved beyond M_pad!
        CHECK_CUDA(cudaMemsetAsync(df0, 0xA5, fp4_alloc, st));
        CHECK_CUDA(cudaMemsetAsync(ds0, 0x5A, sc_bytes, st));
        CHECK_CUDA(cudaMemsetAsync(df1, 0xA5, fp4_alloc, st));
        CHECK_CUDA(cudaMemsetAsync(ds1, 0x5A, sc_bytes, st));
        ink::launch_mg_quant_bf16_to_nvfp4_swiz(dx, df0, ds0, M_pad, M_pad, M_s_pad, D, st, d_real_M, false);
        ink::launch_mg_quant_bf16_to_nvfp4_swiz(dx, df1, ds1, M_pad, M_pad, M_s_pad, D, st, d_real_M, true);
        CHECK_CUDA(cudaStreamSynchronize(st));
        std::vector<uint8_t> hf0(fp4_alloc), hf1(fp4_alloc), hs0(sc_bytes), hs1(sc_bytes);
        CHECK_CUDA(cudaMemcpy(hf0.data(), df0, fp4_alloc, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hf1.data(), df1, fp4_alloc, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hs0.data(), ds0, sc_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hs1.data(), ds1, sc_bytes, cudaMemcpyDeviceToHost));
        REQUIRE(hf0 == hf1);
        REQUIRE(hs0 == hs1);
        for (size_t i = fp4_bytes; i < fp4_alloc; ++i) REQUIRE(hf1[i] == 0xA5u);

        // 1b. rmsnorm bdim=416 (swiz_fast=true) vs bdim=832 (swiz_fast=false)
        CHECK_CUDA(cudaMemsetAsync(df0, 0xCC, fp4_alloc, st));
        CHECK_CUDA(cudaMemsetAsync(ds0, 0x33, sc_bytes, st));
        CHECK_CUDA(cudaMemsetAsync(df1, 0xCC, fp4_alloc, st));
        CHECK_CUDA(cudaMemsetAsync(ds1, 0x33, sc_bytes, st));
        ink::launch_mg_rmsnorm(dx, dnw, dn0, M_pad, D, 1e-5f, true, st, nullptr, df0, ds0, M_pad, M_s_pad, d_real_M, false);
        ink::launch_mg_rmsnorm(dx, dnw, dn1, M_pad, D, 1e-5f, true, st, nullptr, df1, ds1, M_pad, M_s_pad, d_real_M, true);
        CHECK_CUDA(cudaStreamSynchronize(st));
        std::vector<__nv_bfloat16> hn0((size_t)T * D), hn1((size_t)T * D);
        CHECK_CUDA(cudaMemcpy(hn0.data(), dn0, hn0.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hn1.data(), dn1, hn1.size() * 2, cudaMemcpyDeviceToHost));
        float ma_rms = 0.0f;
        REQUIRE(bf16_cosine_sim(hn0, hn1, &ma_rms) > 0.999999 && ma_rms < 0.016f);
        CHECK_CUDA(cudaMemcpy(hf0.data(), df0, fp4_alloc, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hf1.data(), df1, fp4_alloc, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hs0.data(), ds0, sc_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hs1.data(), ds1, sc_bytes, cudaMemcpyDeviceToHost));
        const auto dq0 = dequant_nvfp4_swiz_host(hf0, hs0, T, D);
        const auto dq1 = dequant_nvfp4_swiz_host(hf1, hs1, T, D);
        REQUIRE(f32_cosine_sim(dq0, dq1) > 0.99999);
        for (size_t i = fp4_bytes; i < fp4_alloc; ++i) REQUIRE(hf1[i] == 0xCCu);

        // 1c. post_norm_res_pre_norm bdim=416 (swiz_fast=true) vs bdim=832 (swiz_fast=false)
        ink::launch_mg_post_norm_res_pre_norm(
            dsub, dpw, dres0, dnw, dn0, M_pad, D, 1e-8f, 1e-5f, true, st,
            nullptr, nullptr, true, df0, ds0, M_pad, M_s_pad, d_real_M, false, false);
        ink::launch_mg_post_norm_res_pre_norm(
            dsub, dpw, dres1, dnw, dn1, M_pad, D, 1e-8f, 1e-5f, true, st,
            nullptr, nullptr, true, df1, ds1, M_pad, M_s_pad, d_real_M, false, true);
        CHECK_CUDA(cudaStreamSynchronize(st));
        CHECK_CUDA(cudaMemcpy(hn0.data(), dn0, hn0.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hn1.data(), dn1, hn1.size() * 2, cudaMemcpyDeviceToHost));
        float ma_pn = 0.0f;
        REQUIRE(bf16_cosine_sim(hn0, hn1, &ma_pn) > 0.999999 && ma_pn < 0.016f);
        std::vector<__nv_bfloat16> hr0((size_t)T * D), hr1((size_t)T * D);
        CHECK_CUDA(cudaMemcpy(hr0.data(), dres0, hr0.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hr1.data(), dres1, hr1.size() * 2, cudaMemcpyDeviceToHost));
        float ma_res = 0.0f;
        REQUIRE(bf16_cosine_sim(hr0, hr1, &ma_res) > 0.999999 && ma_res < 0.016f);

        cudaFree(dx); cudaFree(dsub); cudaFree(dres0); cudaFree(dres1); cudaFree(dpw); cudaFree(dnw);
        cudaFree(d_real_M); cudaFree(df0); cudaFree(ds0); cudaFree(df1); cudaFree(ds1); cudaFree(dn0); cudaFree(dn1);
        printf("[PASS] L1 SWIZ_FAST: coalesced quant 0 byte_diff, bdim=416 rmsnorm/post_norm cos>0.999999\n");
    }

    // 2. L2 (MLP_SLICE + coalesced swiglu_quant_nvfp4_swiz): bit-exact 6-slice parity + weight swiz slice parity
    {
        const int I = 19968, D = 6656, S = 6, I_slice = I / S;
        const int T = 186, M_pad = 192, M_s_pad = 256;
        const size_t fp4_bytes = (size_t)M_pad * (size_t)(I >> 1);
        const size_t fp4_alloc = (size_t)M_s_pad * (size_t)(I >> 1);
        const size_t sc_bytes = (size_t)M_s_pad * (size_t)(I >> 4);

        auto h_g = rand_bf16((size_t)M_pad * I, rng, 0.75f);
        auto h_u = rand_bf16((size_t)M_pad * I, rng, 0.75f);
        auto* dg = dev_alloc_copy(h_g);
        auto* du = dev_alloc_copy(h_u);
        int32_t* d_real_M = nullptr;
        CHECK_CUDA(cudaMalloc(&d_real_M, sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpyAsync(d_real_M, &T, sizeof(int32_t), cudaMemcpyHostToDevice, st));

        uint8_t *df_orig = nullptr, *ds_orig = nullptr;
        uint8_t *df_coal = nullptr, *ds_coal = nullptr;
        uint8_t *df_slic = nullptr, *ds_slic = nullptr;
        __nv_bfloat16 *dg_s = nullptr, *du_s = nullptr;
        CHECK_CUDA(cudaMalloc(&df_orig, fp4_alloc)); CHECK_CUDA(cudaMalloc(&ds_orig, sc_bytes));
        CHECK_CUDA(cudaMalloc(&df_coal, fp4_alloc)); CHECK_CUDA(cudaMalloc(&ds_coal, sc_bytes));
        CHECK_CUDA(cudaMalloc(&df_slic, fp4_alloc)); CHECK_CUDA(cudaMalloc(&ds_slic, sc_bytes));
        CHECK_CUDA(cudaMalloc(&dg_s, (size_t)M_pad * I_slice * 2));
        CHECK_CUDA(cudaMalloc(&du_s, (size_t)M_pad * I_slice * 2));
        CHECK_CUDA(cudaMemsetAsync(df_orig, 0xEE, fp4_alloc, st));
        CHECK_CUDA(cudaMemsetAsync(df_coal, 0xEE, fp4_alloc, st));
        CHECK_CUDA(cudaMemsetAsync(df_slic, 0xEE, fp4_alloc, st));
        CHECK_CUDA(cudaMemsetAsync(ds_orig, 0x11, sc_bytes, st));
        CHECK_CUDA(cudaMemsetAsync(ds_coal, 0x11, sc_bytes, st));
        CHECK_CUDA(cudaMemsetAsync(ds_slic, 0x11, sc_bytes, st));

        ink::launch_mg_swiglu_quant_nvfp4_swiz(dg, du, df_orig, ds_orig, M_pad, M_pad, M_s_pad, I, st, d_real_M, false);
        ink::launch_mg_swiglu_quant_nvfp4_swiz(dg, du, df_coal, ds_coal, M_pad, M_pad, M_s_pad, I, st, d_real_M, true);

        // Run 6 slices into df_slic/ds_slic
        for (int s = 0; s < S; ++s) {
            const int col_off = s * I_slice;
            std::vector<__nv_bfloat16> hgs((size_t)M_pad * I_slice), hus((size_t)M_pad * I_slice);
            for (int r = 0; r < M_pad; ++r) {
                std::memcpy(hgs.data() + (size_t)r * I_slice, h_g.data() + (size_t)r * I + col_off, (size_t)I_slice * 2);
                std::memcpy(hus.data() + (size_t)r * I_slice, h_u.data() + (size_t)r * I + col_off, (size_t)I_slice * 2);
            }
            CHECK_CUDA(cudaMemcpy(dg_s, hgs.data(), hgs.size() * 2, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(du_s, hus.data(), hus.size() * 2, cudaMemcpyHostToDevice));
            ink::launch_mg_swiglu_quant_nvfp4_swiz_slice(
                dg_s, du_s, df_slic, ds_slic, M_pad, M_pad, M_s_pad, I_slice, I, col_off, st, d_real_M);
        }
        CHECK_CUDA(cudaStreamSynchronize(st));

        std::vector<uint8_t> fo(fp4_alloc), fc(fp4_alloc), fs(fp4_alloc);
        std::vector<uint8_t> so(sc_bytes), sc(sc_bytes), ss(sc_bytes);
        CHECK_CUDA(cudaMemcpy(fo.data(), df_orig, fp4_alloc, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(fc.data(), df_coal, fp4_alloc, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(fs.data(), df_slic, fp4_alloc, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(so.data(), ds_orig, sc_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(sc.data(), ds_coal, sc_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ss.data(), ds_slic, sc_bytes, cudaMemcpyDeviceToHost));

        // 6-slice coalesced MUST be 0 byte diff vs full-I coalesced!
        REQUIRE(fc == fs);
        REQUIRE(sc == ss);
        for (size_t i = fp4_bytes; i < fp4_alloc; ++i) REQUIRE(fs[i] == 0xEEu);
        // Coalesced vs original dequantized parity (>0.999999 cosine)
        const auto dqo = dequant_nvfp4_swiz_host(fo, so, T, I);
        const auto dqc = dequant_nvfp4_swiz_host(fc, sc, T, I);
        REQUIRE(f32_cosine_sim(dqo, dqc) > 0.999999);

        // Verify weight sc_swiz slicing pointer arithmetic on GPU: full swizzle sub-pointer == independent slice swizzle
        const int K_s = D >> 4;
        std::vector<uint8_t> h_wsc((size_t)I * K_s);
        for (size_t i = 0; i < h_wsc.size(); ++i) h_wsc[i] = static_cast<uint8_t>((i * 37u + 13u) & 0x7Eu);
        auto* dwsc = dev_alloc_copy(h_wsc);
        uint8_t *dwsc_full_swiz = nullptr, *dwsc_slice_swiz = nullptr;
        CHECK_CUDA(cudaMalloc(&dwsc_full_swiz, h_wsc.size()));
        CHECK_CUDA(cudaMalloc(&dwsc_slice_swiz, (size_t)I_slice * K_s));
        ink::launch_mg_swizzle_nvfp4_scales(dwsc, dwsc_full_swiz, I, K_s, st);
        for (int s = 0; s < S; ++s) {
            const int row_start = s * I_slice;
            size_t fp4_off = 0u, sc_off = 0u;
            REQUIRE(ink::muse_glimmer_prefill_mlp_slice_offsets(row_start, I_slice, I, D, fp4_off, sc_off));
            ink::launch_mg_swizzle_nvfp4_scales(dwsc + sc_off, dwsc_slice_swiz, I_slice, K_s, st);
            CHECK_CUDA(cudaStreamSynchronize(st));
            std::vector<uint8_t> a((size_t)I_slice * K_s), b((size_t)I_slice * K_s);
            CHECK_CUDA(cudaMemcpy(a.data(), dwsc_full_swiz + sc_off, a.size(), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(b.data(), dwsc_slice_swiz, b.size(), cudaMemcpyDeviceToHost));
            REQUIRE(a == b);
        }

        cudaFree(dg); cudaFree(du); cudaFree(d_real_M);
        cudaFree(df_orig); cudaFree(ds_orig); cudaFree(df_coal); cudaFree(ds_coal);
        cudaFree(df_slic); cudaFree(ds_slic); cudaFree(dg_s); cudaFree(du_s);
        cudaFree(dwsc); cudaFree(dwsc_full_swiz); cudaFree(dwsc_slice_swiz);
        printf("[PASS] L2 MLP_SLICE + COALESCED SWIGLU: 6-slice vs full coalesced 0 byte_diff, weight slice swiz 0 byte_diff, cos>0.999999\n");
    }

    // 3. L3 (FUSED_QKVG): swizzle sub-pointer parity + fused qk_norm_rope_kv_write_qkvg (RoPE wrap, NoPE, non-unit scales, d_real_T)
    {
        const int Hq = 32, Hkv = 2, HD = 128, Qdim = Hq * HD, KVdim = Hkv * HD;
        const int N_qkvg = 2 * Qdim + 2 * KVdim; // 8704
        const int D = 6656, K_s = D >> 4;
        const int T_bucket = 256, T_real = 186, kv_cap = 2048;

        // 3a. Verify W_qkvg fused scale swizzle sub-pointers match independent swizzles (0 byte diff)
        const auto lay = ink::muse_glimmer_fused_qkvg_layout(Qdim, KVdim, D);
        std::vector<uint8_t> h_qkvg_sc(lay.total_sc_bytes);
        for (size_t i = 0; i < h_qkvg_sc.size(); ++i) h_qkvg_sc[i] = static_cast<uint8_t>((i * 53u + 7u) & 0x7Eu);
        auto* dqkvg_sc = dev_alloc_copy(h_qkvg_sc);
        uint8_t *dqkvg_swiz = nullptr, *dpart_swiz = nullptr;
        CHECK_CUDA(cudaMalloc(&dqkvg_swiz, lay.total_sc_bytes));
        CHECK_CUDA(cudaMalloc(&dpart_swiz, (size_t)Qdim * K_s));
        ink::launch_mg_swizzle_nvfp4_scales(dqkvg_sc, dqkvg_swiz, lay.N_total, K_s, st);
        const size_t sc_offs[4] = {lay.q_sc_off, lay.k_sc_off, lay.v_sc_off, lay.g_sc_off};
        const int dims[4] = {Qdim, KVdim, KVdim, Qdim};
        for (int p = 0; p < 4; ++p) {
            const size_t bytes = (size_t)dims[p] * K_s;
            ink::launch_mg_swizzle_nvfp4_scales(dqkvg_sc + sc_offs[p], dpart_swiz, dims[p], K_s, st);
            CHECK_CUDA(cudaStreamSynchronize(st));
            std::vector<uint8_t> a(bytes), b(bytes);
            CHECK_CUDA(cudaMemcpy(a.data(), dqkvg_swiz + sc_offs[p], bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(b.data(), dpart_swiz, bytes, cudaMemcpyDeviceToHost));
            REQUIRE(a == b);
        }
        cudaFree(dqkvg_sc); cudaFree(dqkvg_swiz); cudaFree(dpart_swiz);

        // 3b. Verify launch_mg_qk_norm_rope_kv_write_qkvg vs separate q/k/v/g + fast_1warp
        std::vector<float> h_inv(HD / 2);
        for (int d = 0; d < HD / 2; ++d) {
            h_inv[d] = (float)(1.0 / std::pow(500000.0, (double)(2 * d) / (double)HD));
        }
        auto* d_inv = dev_alloc_copy(h_inv);

        auto h_qkvg_raw = rand_bf16((size_t)T_bucket * N_qkvg, rng, 0.4f);
        auto h_kc_init = rand_bf16((size_t)kv_cap * KVdim, rng, 0.25f);
        auto h_vc_init = rand_bf16((size_t)kv_cap * KVdim, rng, 0.25f);

        const float scale_cases[2][4] = {
            {1.0f, 1.0f, 1.0f, 1.0f},
            {1.0f, 1.25f, 0.75f, 1.125f}
        };
        const float thetas[2] = {500000.0f, 0.0f};
        const int start_positions[2] = {1960, 128}; // 1960 wraps ring buffer kv_cap=2048!

        auto* dqkvg_in = dev_alloc_copy(h_qkvg_raw);
        __nv_bfloat16 *dq_ref = nullptr, *dk_ref = nullptr, *dv_ref = nullptr, *dg_ref = nullptr;
        __nv_bfloat16 *dq_fus = nullptr, *dg_fus = nullptr;
        __nv_bfloat16 *dkc_ref = nullptr, *dvc_ref = nullptr, *dkc_fus = nullptr, *dvc_fus = nullptr;
        int32_t *d_pos = nullptr, *d_real_T = nullptr;
        CHECK_CUDA(cudaMalloc(&dq_ref, (size_t)T_bucket * Qdim * 2));
        CHECK_CUDA(cudaMalloc(&dk_ref, (size_t)T_bucket * KVdim * 2));
        CHECK_CUDA(cudaMalloc(&dv_ref, (size_t)T_bucket * KVdim * 2));
        CHECK_CUDA(cudaMalloc(&dg_ref, (size_t)T_bucket * Qdim * 2));
        CHECK_CUDA(cudaMalloc(&dq_fus, (size_t)T_bucket * Qdim * 2));
        CHECK_CUDA(cudaMalloc(&dg_fus, (size_t)T_bucket * Qdim * 2));
        CHECK_CUDA(cudaMalloc(&dkc_ref, h_kc_init.size() * 2));
        CHECK_CUDA(cudaMalloc(&dvc_ref, h_vc_init.size() * 2));
        CHECK_CUDA(cudaMalloc(&dkc_fus, h_kc_init.size() * 2));
        CHECK_CUDA(cudaMalloc(&dvc_fus, h_vc_init.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_pos, sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_real_T, sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpyAsync(d_real_T, &T_real, sizeof(int32_t), cudaMemcpyHostToDevice, st));

        for (int ci = 0; ci < 2; ++ci) {
            const float sq = scale_cases[ci][0], sk = scale_cases[ci][1], sv = scale_cases[ci][2], sg = scale_cases[ci][3];
            const float theta = thetas[ci];
            const int sp = start_positions[ci];
            CHECK_CUDA(cudaMemcpyAsync(d_pos, &sp, sizeof(int32_t), cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(dkc_ref, h_kc_init.data(), h_kc_init.size() * 2, cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(dvc_ref, h_vc_init.data(), h_vc_init.size() * 2, cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(dkc_fus, h_kc_init.data(), h_kc_init.size() * 2, cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(dvc_fus, h_vc_init.data(), h_vc_init.size() * 2, cudaMemcpyHostToDevice, st));

            // Reference: split + scale into separate d_q/d_k/d_v/d_gate, then fast_1warp qk_norm_rope_kv_write
            ink::launch_mg_split_qkvg_scale_bf16(
                dqkvg_in, dq_ref, sq, Qdim, dk_ref, sk, KVdim, dv_ref, sv, KVdim, dg_ref, sg, Qdim, T_real, st);
            ink::launch_mg_qk_norm_rope_kv_write(
                dq_ref, dk_ref, dv_ref, dkc_ref, dvc_ref, d_pos, sp, T_bucket, Hq, Hkv, HD, kv_cap,
                theta, 1e-5f, 3.87f, st, (theta > 0.0f) ? d_inv : nullptr, true, d_real_T);

            // Fused L3 epilogue
            ink::launch_mg_qk_norm_rope_kv_write_qkvg(
                dqkvg_in, sq, sk, sv, sg, dq_fus, dg_fus, dkc_fus, dvc_fus,
                d_pos, sp, T_bucket, Hq, Hkv, HD, kv_cap,
                theta, 1e-5f, 3.87f, st, (theta > 0.0f) ? d_inv : nullptr, d_real_T);
            CHECK_CUDA(cudaStreamSynchronize(st));

            std::vector<__nv_bfloat16> q0((size_t)T_real * Qdim), q1((size_t)T_real * Qdim);
            std::vector<__nv_bfloat16> g0((size_t)T_real * Qdim), g1((size_t)T_real * Qdim);
            std::vector<__nv_bfloat16> kc0(h_kc_init.size()), kc1(h_kc_init.size());
            std::vector<__nv_bfloat16> vc0(h_vc_init.size()), vc1(h_vc_init.size());
            CHECK_CUDA(cudaMemcpy(q0.data(), dq_ref, q0.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(q1.data(), dq_fus, q1.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(g0.data(), dg_ref, g0.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(g1.data(), dg_fus, g1.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(kc0.data(), dkc_ref, kc0.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(kc1.data(), dkc_fus, kc1.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(vc0.data(), dvc_ref, vc0.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(vc1.data(), dvc_fus, vc1.size() * 2, cudaMemcpyDeviceToHost));

            if (ci == 0) {
                float ma_q = 0.0f, ma_k = 0.0f;
                REQUIRE(bf16_cosine_sim(q0, q1, &ma_q) > 0.999999 && ma_q < 0.065f);
                REQUIRE(count_bf16_bit_diffs(g0, g1) == 0);
                REQUIRE(bf16_cosine_sim(kc0, kc1, &ma_k) > 0.999999 && ma_k < 0.032f);
                REQUIRE(count_bf16_bit_diffs(vc0, vc1) == 0);
            } else {
                float ma_q = 0.0f, ma_k = 0.0f;
                REQUIRE(bf16_cosine_sim(q0, q1, &ma_q) > 0.99999 && ma_q < 0.065f);
                REQUIRE(count_bf16_bit_diffs(g0, g1) == 0);
                REQUIRE(bf16_cosine_sim(kc0, kc1, &ma_k) > 0.99999 && ma_k < 0.032f);
                REQUIRE(count_bf16_bit_diffs(vc0, vc1) == 0);
            }
        }

        cudaFree(d_inv); cudaFree(dqkvg_in);
        cudaFree(dq_ref); cudaFree(dk_ref); cudaFree(dv_ref); cudaFree(dg_ref);
        cudaFree(dq_fus); cudaFree(dg_fus);
        cudaFree(dkc_ref); cudaFree(dvc_ref); cudaFree(dkc_fus); cudaFree(dvc_fus);
        cudaFree(d_pos); cudaFree(d_real_T);
        printf("[PASS] L3 FUSED_QKVG: W_qkvg swiz sub-ptrs 0 byte_diff, fused QKVG epilogue (RoPE+wrap/NoPE/scaled/d_real_T) exact!\n");
    }

    // 4. L5 (LAST_LAYER_M1): fused KV-only (Hq=0) + M=1 Q-norm (Hkv=0) + M=1 attn vs full-T prefill row T-1
    {
        const int Hq = 32, Hkv = 2, HD = 128, Qdim = Hq * HD, KVdim = Hkv * HD;
        const int T = 256, start_pos = 128, kv_cap = 2048;
        const int last_pos = start_pos + T - 1;

        auto h_q = rand_bf16((size_t)T * Qdim, rng, 0.35f);
        auto h_g = rand_bf16((size_t)T * Qdim, rng, 0.5f);
        auto h_kv_fused = rand_bf16((size_t)T * (2 * KVdim), rng, 0.35f);
        auto h_kc_init = rand_bf16((size_t)kv_cap * KVdim, rng, 0.25f);
        auto h_vc_init = rand_bf16((size_t)kv_cap * KVdim, rng, 0.25f);

        // Extract separate K, V with scales (sk=1.0, sv=0.8) for full-T reference
        const float sk = 1.0f, sv = 0.8f;
        std::vector<__nv_bfloat16> h_k((size_t)T * KVdim), h_v((size_t)T * KVdim);
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < KVdim; ++c) {
                h_k[(size_t)t * KVdim + c] = h_kv_fused[(size_t)t * (2 * KVdim) + c];
                const float vv = __bfloat162float(h_kv_fused[(size_t)t * (2 * KVdim) + KVdim + c]) * sv;
                h_v[(size_t)t * KVdim + c] = __float2bfloat16(vv);
            }
        }

        auto* dq_full = dev_alloc_copy(h_q);
        auto* dg_full = dev_alloc_copy(h_g);
        auto* dk_full = dev_alloc_copy(h_k);
        auto* dv_full = dev_alloc_copy(h_v);
        auto* dkv_fus = dev_alloc_copy(h_kv_fused);
        auto* dkc_full = dev_alloc_copy(h_kc_init);
        auto* dvc_full = dev_alloc_copy(h_vc_init);
        auto* dkc_m1 = dev_alloc_copy(h_kc_init);
        auto* dvc_m1 = dev_alloc_copy(h_vc_init);

        __nv_bfloat16 *dq_m1 = nullptr, *dg_m1 = nullptr, *dout_full = nullptr, *dout_m1 = nullptr;
        CHECK_CUDA(cudaMalloc(&dq_m1, (size_t)Qdim * 2));
        CHECK_CUDA(cudaMalloc(&dg_m1, (size_t)Qdim * 2));
        CHECK_CUDA(cudaMalloc(&dout_full, (size_t)T * Qdim * 2));
        CHECK_CUDA(cudaMalloc(&dout_m1, (size_t)Qdim * 2));
        CHECK_CUDA(cudaMemcpyAsync(dq_m1, h_q.data() + (size_t)(T - 1) * Qdim, (size_t)Qdim * 2, cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(dg_m1, h_g.data() + (size_t)(T - 1) * Qdim, (size_t)Qdim * 2, cudaMemcpyHostToDevice, st));

        ink::MuseGlimmerCudaAttnSplitkScratch sk_buf{};
        sk_buf.max_rows = 16; sk_buf.max_Hq = Hq; sk_buf.max_splits = ink::kMgAttnMaxSplits;
        const size_t ml_elems = (size_t)sk_buf.max_rows * sk_buf.max_Hq * sk_buf.max_splits;
        CHECK_CUDA(cudaMalloc(&sk_buf.m, ml_elems * 4));
        CHECK_CUDA(cudaMalloc(&sk_buf.l, ml_elems * 4));
        CHECK_CUDA(cudaMalloc(&sk_buf.o, ml_elems * HD * 4));

        // Full-T reference (Layer 51 NoPE full attention)
        ink::launch_mg_qk_norm_rope_kv_write(
            dq_full, dk_full, dv_full, dkc_full, dvc_full, nullptr, start_pos, T, Hq, Hkv, HD, kv_cap,
            0.0f, 1e-5f, 3.87f, st, nullptr, true, nullptr);
        ink::launch_mg_attn_gated(
            dq_full, dg_full, dkc_full, dvc_full, dout_full, nullptr, start_pos, T, Hq, Hkv, HD, kv_cap,
            0, st, &sk_buf, 0, true, nullptr);

        // L5 M=1 path: fused KV-only (Hq=0) for all T + Q-only (Hkv=0) for row T-1 + M=1 attn at last_pos
        ink::launch_mg_qk_norm_rope_kv_write_qkvg(
            dkv_fus, 1.0f, sk, sv, 1.0f, nullptr, nullptr, dkc_m1, dvc_m1,
            nullptr, start_pos, T, 0, Hkv, HD, kv_cap, 0.0f, 1e-5f, 3.87f, st, nullptr, nullptr);
        ink::launch_mg_qk_norm_rope_kv_write(
            dq_m1, nullptr, nullptr, nullptr, nullptr, nullptr, last_pos, 1, Hq, 0, HD, kv_cap,
            0.0f, 1e-5f, 3.87f, st, nullptr, true, nullptr);
        ink::launch_mg_attn_gated(
            dq_m1, dg_m1, dkc_m1, dvc_m1, dout_m1, nullptr, last_pos, 1, Hq, Hkv, HD, kv_cap,
            0, st, &sk_buf, 0, false, nullptr);
        CHECK_CUDA(cudaStreamSynchronize(st));

        std::vector<__nv_bfloat16> kc0(h_kc_init.size()), kc1(h_kc_init.size());
        std::vector<__nv_bfloat16> vc0(h_vc_init.size()), vc1(h_vc_init.size());
        std::vector<__nv_bfloat16> o_full_last(Qdim), o_m1(Qdim);
        CHECK_CUDA(cudaMemcpy(kc0.data(), dkc_full, kc0.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(kc1.data(), dkc_m1, kc1.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(vc0.data(), dvc_full, vc0.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(vc1.data(), dvc_m1, vc1.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(o_full_last.data(), dout_full + (size_t)(T - 1) * Qdim, (size_t)Qdim * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(o_m1.data(), dout_m1, (size_t)Qdim * 2, cudaMemcpyDeviceToHost));

        float ma_k = 0.0f;
        REQUIRE(bf16_cosine_sim(kc0, kc1, &ma_k) > 0.999999 && ma_k < 0.032f);
        REQUIRE(count_bf16_bit_diffs(vc0, vc1) == 0);
        float ma_o = 0.0f;
        const double cos_o = bf16_cosine_sim(o_full_last, o_m1, &ma_o);
        REQUIRE(cos_o > 0.99999 && ma_o < 0.002f);

        cudaFree(dq_full); cudaFree(dg_full); cudaFree(dk_full); cudaFree(dv_full); cudaFree(dkv_fus);
        cudaFree(dkc_full); cudaFree(dvc_full); cudaFree(dkc_m1); cudaFree(dvc_m1);
        cudaFree(dq_m1); cudaFree(dg_m1); cudaFree(dout_full); cudaFree(dout_m1);
        cudaFree(sk_buf.m); cudaFree(sk_buf.l); cudaFree(sk_buf.o);
        printf("[PASS] L5 LAST_LAYER_M1: V cache 0 bit_diff, K cache cos>0.999999 across all T=%d tokens, row T-1 attn cos=%.7f max_abs=%.6f\n",
               T, cos_o, ma_o);
    }
}

void test_long_prefill_l4_attn_stack(cudaStream_t st, std::mt19937& rng) {
    const int Hq = 32, Hkv = 2, HD = 128;
    const int Qdim = Hq * HD;   // 4096
    const int KVdim = Hkv * HD; // 256
    const int K_s = Qdim >> 4;  // 256
    const int max_T = 2048;
    const int max_M_s_pad = ((max_T + 127) / 128) * 128;
    const int max_kv_cap = 4608; // covers start_pos=2100 + T=2048 = 4148 without overwrite for W=0

    auto h_q = rand_bf16((size_t)max_T * Qdim, rng, 2.0f);
    auto h_g = rand_bf16((size_t)max_T * Qdim, rng, 1.0f);
    auto h_kc = rand_bf16((size_t)max_kv_cap * KVdim, rng, 1.5f);
    auto h_vc = rand_bf16((size_t)max_kv_cap * KVdim, rng, 1.5f);

    auto* dq = dev_alloc_copy(h_q);
    auto* dg = dev_alloc_copy(h_g);
    auto* dkc = dev_alloc_copy(h_kc);
    auto* dvc = dev_alloc_copy(h_vc);

    __nv_bfloat16 *dout_ref = nullptr, *dout_v2 = nullptr;
    uint8_t *df_fus = nullptr, *ds_fus = nullptr, *df_ref = nullptr, *ds_ref = nullptr;
    int32_t *d_pos = nullptr, *d_real_T = nullptr;
    const size_t max_fp4_bytes = (size_t)max_M_s_pad * (size_t)(Qdim >> 1);
    const size_t max_sc_bytes = (size_t)max_M_s_pad * (size_t)K_s;
    CHECK_CUDA(cudaMalloc(&dout_ref, (size_t)max_T * Qdim * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&dout_v2, (size_t)max_T * Qdim * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&df_fus, max_fp4_bytes));
    CHECK_CUDA(cudaMalloc(&ds_fus, max_sc_bytes));
    CHECK_CUDA(cudaMalloc(&df_ref, max_fp4_bytes));
    CHECK_CUDA(cudaMalloc(&ds_ref, max_sc_bytes));
    CHECK_CUDA(cudaMalloc(&d_pos, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_real_T, sizeof(int32_t)));

    auto verify_tail_zero = [&](const std::vector<uint8_t>& fp4,
                                const std::vector<uint8_t>& sc_swiz,
                                int real_T, int M_pad, int M_s_pad) {
        const size_t row_fp4 = (size_t)(Qdim >> 1);
        for (int r = real_T; r < M_pad; ++r) {
            for (size_t c = 0; c < row_fp4; ++c) {
                REQUIRE(fp4[(size_t)r * row_fp4 + c] == 0u);
            }
        }
        // Bytes in [M_pad, M_s_pad) of fp4 MUST remain untouched sentinel 0xEE (d_act_fp4 only has M_pad rows).
        for (int r = M_pad; r < M_s_pad; ++r) {
            for (size_t c = 0; c < row_fp4; ++c) {
                REQUIRE(fp4[(size_t)r * row_fp4 + c] == 0xEEu);
            }
        }
        for (int r = real_T; r < M_s_pad; ++r) {
            for (int b = 0; b < K_s; ++b) {
                REQUIRE(sc_swiz[ink::muse_glimmer_nvfp4_swizzle_idx_host(r, b, K_s)] == 0u);
            }
        }
    };

    // 1. L4a on fast_tc (BQ=32 & BQ=64): fused attn->NVFP4_swiz vs fast_tc(BF16) -> quant_bf16_to_nvfp4_swiz
    {
        struct CaseL4a {
            int T_launch;
            int real_T;
            bool use_dev_real_T;
            int W;
            int start_pos;
            int kv_cap;
        };
        const CaseL4a cases[] = {
            {64,   50,   true,  0,    0,    4608}, // BQ=32, d_real_T<64 bucket, tail zeroing
            {64,   50,   true,  2048, 2100, 2560}, // BQ=32, d_real_T<64, SWA + kv_cap wrap
            {128,  128,  false, 0,    137,  4608}, // BQ=32, Full
            {384,  384,  false, 2048, 2100, 2560}, // BQ=32 boundary, SWA + wrap
            {512,  512,  false, 0,    0,    4608}, // BQ=64, Full
            {512,  512,  false, 2048, 2100, 2560}, // BQ=64, SWA + wrap
            {1450, 1450, false, 0,    137,  4608}, // BQ=64, non-multiple of 64/128, Full
            {1450, 1450, false, 2048, 2100, 2560}, // BQ=64, non-multiple, SWA + wrap
            {2048, 2048, false, 0,    0,    4608}, // BQ=64, Full
            {2048, 2048, false, 2048, 2100, 2560}, // BQ=64, SWA + wrap
        };
        double min_cos_ref = 1.0, min_cos_bf16 = 1.0;
        for (const auto& c : cases) {
            const int M_pad = ((c.T_launch + 15) / 16) * 16;
            const int M_s_pad = ((M_pad + 127) / 128) * 128;
            const size_t fp4_alloc = (size_t)M_s_pad * (size_t)(Qdim >> 1);
            const size_t sc_bytes = (size_t)M_s_pad * (size_t)K_s;
            CHECK_CUDA(cudaMemcpyAsync(d_pos, &c.start_pos, sizeof(int32_t), cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(d_real_T, &c.real_T, sizeof(int32_t), cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemsetAsync(df_fus, 0xEE, fp4_alloc, st));
            CHECK_CUDA(cudaMemsetAsync(ds_fus, 0x11, sc_bytes, st));
            CHECK_CUDA(cudaMemsetAsync(df_ref, 0xEE, fp4_alloc, st));
            CHECK_CUDA(cudaMemsetAsync(ds_ref, 0x11, sc_bytes, st));

            const int32_t* dev_pos = c.use_dev_real_T ? d_pos : nullptr;
            const int32_t* dev_rt = c.use_dev_real_T ? d_real_T : nullptr;

            // Reference: fast_tc (BF16) -> quant_bf16_to_nvfp4_swiz
            ink::launch_mg_attn_gated(
                dq, dg, dkc, dvc, dout_ref, dev_pos, c.start_pos, c.T_launch, Hq, Hkv, HD, c.kv_cap,
                c.W, st, nullptr, 0, true, dev_rt);
            ink::launch_mg_quant_bf16_to_nvfp4_swiz(
                dout_ref, df_ref, ds_ref, c.T_launch, M_pad, M_s_pad, Qdim, st, dev_rt, true);

            // L4a fused on fast_tc (fa2_v2_mode=0)
            ink::launch_mg_attn_gated(
                dq, dg, dkc, dvc, nullptr, dev_pos, c.start_pos, c.T_launch, Hq, Hkv, HD, c.kv_cap,
                c.W, st, nullptr, 0, true, dev_rt, df_fus, ds_fus, M_pad, M_s_pad, 0);
            CHECK_CUDA(cudaStreamSynchronize(st));

            std::vector<uint8_t> h_ff(fp4_alloc), h_sf(sc_bytes), h_fr(fp4_alloc), h_sr(sc_bytes);
            std::vector<__nv_bfloat16> h_ref_bf16((size_t)c.real_T * Qdim);
            CHECK_CUDA(cudaMemcpy(h_ff.data(), df_fus, fp4_alloc, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_sf.data(), ds_fus, sc_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_fr.data(), df_ref, fp4_alloc, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_sr.data(), ds_ref, sc_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_ref_bf16.data(), dout_ref, h_ref_bf16.size() * 2, cudaMemcpyDeviceToHost));

            verify_tail_zero(h_ff, h_sf, c.real_T, M_pad, M_s_pad);
            const auto dq_fus = dequant_nvfp4_swiz_host(h_ff, h_sf, c.real_T, Qdim);
            const auto dq_ref = dequant_nvfp4_swiz_host(h_fr, h_sr, c.real_T, Qdim);
            std::vector<float> f_bf16(h_ref_bf16.size());
            for (size_t i = 0; i < f_bf16.size(); ++i) f_bf16[i] = __bfloat162float(h_ref_bf16[i]);

            const double cos_ref = f32_cosine_sim(dq_fus, dq_ref);
            const double cos_bf16 = f32_cosine_sim(dq_fus, f_bf16);
            if (cos_ref < min_cos_ref) min_cos_ref = cos_ref;
            if (cos_bf16 < min_cos_bf16) min_cos_bf16 = cos_bf16;
            REQUIRE(cos_ref > 0.999);
            REQUIRE(cos_bf16 > 0.994);
        }
        printf("[PASS] L4a fast_tc fused NVFP4_swiz (BQ=32 & BQ=64, 10 cases, Full/SWA/wrap/d_real_T): min_cos_vs_ref=%.6f min_cos_vs_bf16=%.6f, exact tail zero!\n",
               min_cos_ref, min_cos_bf16);
    }

    // 2. L4b (FA2_V2=1, non-fused BF16) vs fast_tc across T in {400, 512, 1450, 2048}, Full/SWA, start_pos in {0, 137, 2100}
    {
        double min_cos = 1.0;
        float worst_max_abs = 0.0f;
        const int Ts[] = {400, 512, 1450, 2048};
        const int Ws[] = {0, 2048};
        const int sps[] = {0, 137, 2100};
        for (int T : Ts) {
            for (int W : Ws) {
                for (int sp : sps) {
                    const int kv_cap = (W > 0) ? 2560 : 4608; // W=2048 + sp=2100 wraps kv_cap=2560!
                    ink::launch_mg_attn_gated(
                        dq, dg, dkc, dvc, dout_ref, nullptr, sp, T, Hq, Hkv, HD, kv_cap,
                        W, st, nullptr, 0, true, nullptr, nullptr, nullptr, 0, 0, 0);
                    ink::launch_mg_attn_gated(
                        dq, dg, dkc, dvc, dout_v2, nullptr, sp, T, Hq, Hkv, HD, kv_cap,
                        W, st, nullptr, 0, true, nullptr, nullptr, nullptr, 0, 0, 1);
                    CHECK_CUDA(cudaStreamSynchronize(st));

                    std::vector<__nv_bfloat16> o_ref((size_t)T * Qdim), o_v2((size_t)T * Qdim);
                    CHECK_CUDA(cudaMemcpy(o_ref.data(), dout_ref, o_ref.size() * 2, cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(o_v2.data(), dout_v2, o_v2.size() * 2, cudaMemcpyDeviceToHost));

                    float ma = 0.0f;
                    const double cs = bf16_cosine_sim(o_ref, o_v2, &ma);
                    if (cs < min_cos) min_cos = cs;
                    if (ma > worst_max_abs) worst_max_abs = ma;
                    REQUIRE(ma < 3.2e-2f);
                    REQUIRE(cs > 0.99999);
                }
            }
        }
        printf("[PASS] L4b FA2_V2 BF16 (24 cases, T=400..2048, Full/SWA, sp=0/137/2100 wrap): min_cos=%.7f max_abs=%.6f\n",
               min_cos, worst_max_abs);
    }

    // 3. L4a + L4b combined (FA2_V2=1, FUSE_NVFP4_SWIZ=true) vs fast_tc BF16 reference + exact tail zeroing
    {
        struct CaseL4ab {
            int T_launch;
            int real_T;
            bool use_dev_real_T;
            int W;
            int start_pos;
            int kv_cap;
        };
        const CaseL4ab cases[] = {
            {400,  400,  false, 0,    0,    4608},
            {512,  400,  true,  2048, 2100, 2560}, // d_real_T<512 bucket + reverse active tiles + tail zero CTA + wrap!
            {512,  512,  false, 0,    137,  4608},
            {1450, 1450, false, 0,    0,    4608},
            {1450, 1450, false, 2048, 2100, 2560},
            {2048, 2048, false, 0,    137,  4608},
            {2048, 2048, false, 2048, 2100, 2560},
        };
        double min_cos = 1.0;
        for (const auto& c : cases) {
            const int M_pad = ((c.T_launch + 15) / 16) * 16;
            const int M_s_pad = ((M_pad + 127) / 128) * 128;
            const size_t fp4_alloc = (size_t)M_s_pad * (size_t)(Qdim >> 1);
            const size_t sc_bytes = (size_t)M_s_pad * (size_t)K_s;
            CHECK_CUDA(cudaMemcpyAsync(d_pos, &c.start_pos, sizeof(int32_t), cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(d_real_T, &c.real_T, sizeof(int32_t), cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemsetAsync(df_fus, 0xEE, fp4_alloc, st));
            CHECK_CUDA(cudaMemsetAsync(ds_fus, 0x11, sc_bytes, st));

            const int32_t* dev_pos = c.use_dev_real_T ? d_pos : nullptr;
            const int32_t* dev_rt = c.use_dev_real_T ? d_real_T : nullptr;

            // Reference: fast_tc BF16
            ink::launch_mg_attn_gated(
                dq, dg, dkc, dvc, dout_ref, dev_pos, c.start_pos, c.T_launch, Hq, Hkv, HD, c.kv_cap,
                c.W, st, nullptr, 0, true, dev_rt);

            // L4a + L4b combined
            ink::launch_mg_attn_gated(
                dq, dg, dkc, dvc, nullptr, dev_pos, c.start_pos, c.T_launch, Hq, Hkv, HD, c.kv_cap,
                c.W, st, nullptr, 0, true, dev_rt, df_fus, ds_fus, M_pad, M_s_pad, 1);
            CHECK_CUDA(cudaStreamSynchronize(st));

            std::vector<uint8_t> h_ff(fp4_alloc), h_sf(sc_bytes);
            std::vector<__nv_bfloat16> h_ref_bf16((size_t)c.real_T * Qdim);
            CHECK_CUDA(cudaMemcpy(h_ff.data(), df_fus, fp4_alloc, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_sf.data(), ds_fus, sc_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_ref_bf16.data(), dout_ref, h_ref_bf16.size() * 2, cudaMemcpyDeviceToHost));

            verify_tail_zero(h_ff, h_sf, c.real_T, M_pad, M_s_pad);
            const auto dq_fus = dequant_nvfp4_swiz_host(h_ff, h_sf, c.real_T, Qdim);
            std::vector<float> f_bf16(h_ref_bf16.size());
            for (size_t i = 0; i < f_bf16.size(); ++i) f_bf16[i] = __bfloat162float(h_ref_bf16[i]);

            const double cs = f32_cosine_sim(dq_fus, f_bf16);
            if (cs < min_cos) min_cos = cs;
            REQUIRE(cs > 0.994);
        }
        printf("[PASS] L4a+L4b FA2_V2 fused NVFP4_swiz (7 cases, T=400..2048, Full/SWA/wrap/d_real_T): min_cos=%.6f, exact tail zero!\n",
               min_cos);
    }

    cudaFree(dq); cudaFree(dg); cudaFree(dkc); cudaFree(dvc);
    cudaFree(dout_ref); cudaFree(dout_v2);
    cudaFree(df_fus); cudaFree(ds_fus); cudaFree(df_ref); cudaFree(ds_ref);
    cudaFree(d_pos); cudaFree(d_real_T);
}

void test_long_prefill_l6_stack(cudaStream_t st, std::mt19937& rng) {
    // 1. L6b: Zero-copy G in launch_mg_qk_norm_rope_kv_write_qkvg (gate_out=nullptr) + launch_mg_attn_gated
    //    across fast_tc (BQ=32, BQ=64) and fa2_v2 (BF16 & fused NVFP4 epilogues).
    {
        const int Hq = 32, Hkv = 2, HD = 128;
        const int Qdim = Hq * HD;            // 4096
        const int KVdim = Hkv * HD;          // 256
        const int N_qkvg = 2 * Qdim + 2 * KVdim; // 8704
        const int K_s = Qdim >> 4;           // 256
        const int max_T = 512;
        const int max_M_s_pad = 512;
        const int kv_cap = 2048;

        auto h_qkvg = rand_bf16((size_t)max_T * N_qkvg, rng, 1.5f);
        auto* dqkvg = dev_alloc_copy(h_qkvg);

        __nv_bfloat16 *dq_ref = nullptr, *dq_zc = nullptr, *dg_ref = nullptr;
        __nv_bfloat16 *dk_ref = nullptr, *dv_ref = nullptr, *dk_zc = nullptr, *dv_zc = nullptr;
        __nv_bfloat16 *do_ref = nullptr, *do_zc = nullptr;
        uint8_t *df_ref = nullptr, *ds_ref = nullptr, *df_zc = nullptr, *ds_zc = nullptr;
        CHECK_CUDA(cudaMalloc(&dq_ref, (size_t)max_T * Qdim * 2));
        CHECK_CUDA(cudaMalloc(&dq_zc, (size_t)max_T * Qdim * 2));
        CHECK_CUDA(cudaMalloc(&dg_ref, (size_t)max_T * Qdim * 2));
        CHECK_CUDA(cudaMalloc(&dk_ref, (size_t)kv_cap * KVdim * 2));
        CHECK_CUDA(cudaMalloc(&dv_ref, (size_t)kv_cap * KVdim * 2));
        CHECK_CUDA(cudaMalloc(&dk_zc, (size_t)kv_cap * KVdim * 2));
        CHECK_CUDA(cudaMalloc(&dv_zc, (size_t)kv_cap * KVdim * 2));
        CHECK_CUDA(cudaMalloc(&do_ref, (size_t)max_T * Qdim * 2));
        CHECK_CUDA(cudaMalloc(&do_zc, (size_t)max_T * Qdim * 2));
        const size_t max_fp4 = (size_t)max_M_s_pad * (size_t)(Qdim >> 1);
        const size_t max_sc = (size_t)max_M_s_pad * (size_t)K_s;
        CHECK_CUDA(cudaMalloc(&df_ref, max_fp4));
        CHECK_CUDA(cudaMalloc(&ds_ref, max_sc));
        CHECK_CUDA(cudaMalloc(&df_zc, max_fp4));
        CHECK_CUDA(cudaMalloc(&ds_zc, max_sc));

        struct CaseL6b {
            int T;
            int W;
            int fa2_v2;
            float scale_g;
        };
        const CaseL6b cases[] = {
            {186, 0,    0, 1.0f},   // fast_tc BQ=32, scale_g=1.0 (0 byte_diff!)
            {186, 0,    0, 0.5f},   // fast_tc BQ=32, scale_g=0.5 (exact pow2 non-unit -> 0 byte_diff!)
            {186, 2048, 0, 1.125f}, // fast_tc BQ=32, scale_g=1.125
            {512, 0,    0, 1.0f},   // fast_tc BQ=64, scale_g=1.0 (0 byte_diff!)
            {512, 2048, 0, 1.125f}, // fast_tc BQ=64, scale_g=1.125
            {512, 0,    1, 1.0f},   // fa2_v2 Full, scale_g=1.0 (0 byte_diff!)
            {512, 0,    1, 0.5f},   // fa2_v2 Full, scale_g=0.5 (exact pow2 non-unit -> 0 byte_diff!)
            {512, 2048, 1, 1.125f}, // fa2_v2 SWA, scale_g=1.125
        };

        double min_cos_bf16 = 1.0, min_cos_fp4 = 1.0;
        for (const auto& c : cases) {
            const int M_pad = ((c.T + 15) / 16) * 16;
            const int M_s_pad = ((M_pad + 127) / 128) * 128;
            const int sp = 64;
            CHECK_CUDA(cudaMemsetAsync(dk_ref, 0, (size_t)kv_cap * KVdim * 2, st));
            CHECK_CUDA(cudaMemsetAsync(dv_ref, 0, (size_t)kv_cap * KVdim * 2, st));
            CHECK_CUDA(cudaMemsetAsync(dk_zc, 0, (size_t)kv_cap * KVdim * 2, st));
            CHECK_CUDA(cudaMemsetAsync(dv_zc, 0, (size_t)kv_cap * KVdim * 2, st));

            // Reference: unpack Q, K, V, AND G into dg_ref
            ink::launch_mg_qk_norm_rope_kv_write_qkvg(
                dqkvg, 1.0f, 0.875f, 1.25f, c.scale_g,
                dq_ref, dg_ref, dk_ref, dv_ref,
                nullptr, sp, c.T, Hq, Hkv, HD, kv_cap, 500000.0f, 1e-5f, 3.87f, st);

            // L6b: skip G copy (gate_out = nullptr)
            ink::launch_mg_qk_norm_rope_kv_write_qkvg(
                dqkvg, 1.0f, 0.875f, 1.25f, c.scale_g,
                dq_zc, nullptr, dk_zc, dv_zc,
                nullptr, sp, c.T, Hq, Hkv, HD, kv_cap, 500000.0f, 1e-5f, 3.87f, st);
            CHECK_CUDA(cudaStreamSynchronize(st));

            // Q, K, V MUST be 0 bit_diff identical
            std::vector<uint16_t> q0((size_t)c.T * Qdim), q1((size_t)c.T * Qdim);
            std::vector<uint16_t> k0((size_t)kv_cap * KVdim), k1((size_t)kv_cap * KVdim);
            std::vector<uint16_t> v0((size_t)kv_cap * KVdim), v1((size_t)kv_cap * KVdim);
            CHECK_CUDA(cudaMemcpy(q0.data(), dq_ref, q0.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(q1.data(), dq_zc, q1.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(k0.data(), dk_ref, k0.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(k1.data(), dk_zc, k1.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(v0.data(), dv_ref, v0.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(v1.data(), dv_zc, v1.size() * 2, cudaMemcpyDeviceToHost));
            REQUIRE(q0 == q1);
            REQUIRE(k0 == k1);
            REQUIRE(v0 == v1);

            const __nv_bfloat16* g_strided = dqkvg + (size_t)(Qdim + 2 * KVdim);

            // (a) BF16 epilogue
            ink::launch_mg_attn_gated(
                dq_ref, dg_ref, dk_ref, dv_ref, do_ref,
                nullptr, sp, c.T, Hq, Hkv, HD, kv_cap, c.W, st,
                nullptr, 0, true, nullptr, nullptr, nullptr, 0, 0, c.fa2_v2, 0, 1.0f);
            ink::launch_mg_attn_gated(
                dq_zc, g_strided, dk_zc, dv_zc, do_zc,
                nullptr, sp, c.T, Hq, Hkv, HD, kv_cap, c.W, st,
                nullptr, 0, true, nullptr, nullptr, nullptr, 0, 0, c.fa2_v2, N_qkvg, c.scale_g);

            // (b) Fused NVFP4 epilogue (L4a)
            const size_t fp4_bytes = (size_t)M_s_pad * (size_t)(Qdim >> 1);
            const size_t sc_bytes = (size_t)M_s_pad * (size_t)K_s;
            CHECK_CUDA(cudaMemsetAsync(df_ref, 0xEE, fp4_bytes, st));
            CHECK_CUDA(cudaMemsetAsync(ds_ref, 0x11, sc_bytes, st));
            CHECK_CUDA(cudaMemsetAsync(df_zc, 0xEE, fp4_bytes, st));
            CHECK_CUDA(cudaMemsetAsync(ds_zc, 0x11, sc_bytes, st));
            ink::launch_mg_attn_gated(
                dq_ref, dg_ref, dk_ref, dv_ref, nullptr,
                nullptr, sp, c.T, Hq, Hkv, HD, kv_cap, c.W, st,
                nullptr, 0, true, nullptr, df_ref, ds_ref, M_pad, M_s_pad, c.fa2_v2, 0, 1.0f);
            ink::launch_mg_attn_gated(
                dq_zc, g_strided, dk_zc, dv_zc, nullptr,
                nullptr, sp, c.T, Hq, Hkv, HD, kv_cap, c.W, st,
                nullptr, 0, true, nullptr, df_zc, ds_zc, M_pad, M_s_pad, c.fa2_v2, N_qkvg, c.scale_g);
            CHECK_CUDA(cudaStreamSynchronize(st));

            std::vector<__nv_bfloat16> o_ref((size_t)c.T * Qdim), o_zc((size_t)c.T * Qdim);
            CHECK_CUDA(cudaMemcpy(o_ref.data(), do_ref, o_ref.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(o_zc.data(), do_zc, o_zc.size() * 2, cudaMemcpyDeviceToHost));
            std::vector<uint8_t> fr(fp4_bytes), sr(sc_bytes), fz(fp4_bytes), sz(sc_bytes);
            CHECK_CUDA(cudaMemcpy(fr.data(), df_ref, fp4_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(sr.data(), ds_ref, sc_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(fz.data(), df_zc, fp4_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(sz.data(), ds_zc, sc_bytes, cudaMemcpyDeviceToHost));

            if (c.scale_g == 1.0f || c.scale_g == 0.5f) {
                REQUIRE(std::memcmp(o_ref.data(), o_zc.data(), o_ref.size() * 2) == 0);
                REQUIRE(fr == fz);
                REQUIRE(sr == sz);
            } else {
                float ma = 0.0f;
                const double cos_b = bf16_cosine_sim(o_ref, o_zc, &ma);
                if (cos_b < min_cos_bf16) min_cos_bf16 = cos_b;
                REQUIRE(cos_b > 0.9999);
                REQUIRE(ma < 2e-2f);
                const auto dqr = dequant_nvfp4_swiz_host(fr, sr, c.T, Qdim);
                const auto dqz = dequant_nvfp4_swiz_host(fz, sz, c.T, Qdim);
                const double cos_f = f32_cosine_sim(dqr, dqz);
                if (cos_f < min_cos_fp4) min_cos_fp4 = cos_f;
                REQUIRE(cos_f > 0.999);
            }
        }

        cudaFree(dqkvg);
        cudaFree(dq_ref); cudaFree(dq_zc); cudaFree(dg_ref);
        cudaFree(dk_ref); cudaFree(dv_ref); cudaFree(dk_zc); cudaFree(dv_zc);
        cudaFree(do_ref); cudaFree(do_zc);
        cudaFree(df_ref); cudaFree(ds_ref); cudaFree(df_zc); cudaFree(ds_zc);
        printf("[PASS] L6b QKVG ZERO-COPY G (fast_tc BQ32/BQ64 + fa2_v2, BF16 & L4a NVFP4): scale=1.0/0.5 0 byte_diff, scale=1.125 min_cos_bf16=%.7f min_cos_fp4=%.6f\n",
               min_cos_bf16, min_cos_fp4);
    }

    // 2. L6c: Fused W_gate_up swizzled sub-pointer parity (0 byte_diff) + strided SwiGLU quant kernel
    {
        const int I = 19968, D = 6656, K_s = D >> 4;
        const auto lay = ink::muse_glimmer_fused_gate_up_layout(I, D);
        REQUIRE(lay.N_total == 2 * I);

        // (a) W_gate_up scale swizzle sub-pointer parity: 0 byte_diff vs independent swizzle
        std::vector<uint8_t> h_sc_all(lay.total_sc_bytes);
        for (size_t i = 0; i < h_sc_all.size(); ++i) {
            h_sc_all[i] = static_cast<uint8_t>((i * 41u + 7u) & 0x7Eu);
        }
        auto* d_sc_all = dev_alloc_copy(h_sc_all);
        uint8_t *d_swiz_all = nullptr, *d_swiz_gate = nullptr, *d_swiz_up = nullptr;
        CHECK_CUDA(cudaMalloc(&d_swiz_all, lay.total_sc_bytes));
        CHECK_CUDA(cudaMalloc(&d_swiz_gate, (size_t)I * K_s));
        CHECK_CUDA(cudaMalloc(&d_swiz_up, (size_t)I * K_s));
        ink::launch_mg_swizzle_nvfp4_scales(d_sc_all, d_swiz_all, lay.N_total, K_s, st);
        ink::launch_mg_swizzle_nvfp4_scales(d_sc_all + lay.gate_sc_off, d_swiz_gate, I, K_s, st);
        ink::launch_mg_swizzle_nvfp4_scales(d_sc_all + lay.up_sc_off, d_swiz_up, I, K_s, st);
        CHECK_CUDA(cudaStreamSynchronize(st));

        std::vector<uint8_t> h_all_g((size_t)I * K_s), h_ind_g((size_t)I * K_s);
        std::vector<uint8_t> h_all_u((size_t)I * K_s), h_ind_u((size_t)I * K_s);
        CHECK_CUDA(cudaMemcpy(h_all_g.data(), d_swiz_all + lay.gate_sc_off, h_all_g.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_ind_g.data(), d_swiz_gate, h_ind_g.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_all_u.data(), d_swiz_all + lay.up_sc_off, h_all_u.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_ind_u.data(), d_swiz_up, h_ind_u.size(), cudaMemcpyDeviceToHost));
        REQUIRE(h_all_g == h_ind_g);
        REQUIRE(h_all_u == h_ind_u);
        cudaFree(d_sc_all); cudaFree(d_swiz_all); cudaFree(d_swiz_gate); cudaFree(d_swiz_up);

        // (b) Strided launch_mg_swiglu_quant_nvfp4_swiz (row_stride=2*I, scale_gate, scale_up, d_real_M tail zeroing)
        const int T = 186, M_pad = 192, M_s_pad = 256;
        const size_t fp4_bytes = (size_t)M_pad * (size_t)(I >> 1);
        const size_t fp4_alloc = (size_t)M_s_pad * (size_t)(I >> 1);
        const size_t sc_bytes = (size_t)M_s_pad * (size_t)(I >> 4);

        auto h_g = rand_bf16((size_t)M_pad * I, rng, 0.75f);
        auto h_u = rand_bf16((size_t)M_pad * I, rng, 0.75f);
        std::vector<__nv_bfloat16> h_gu((size_t)M_pad * (size_t)(2 * I));
        for (int r = 0; r < M_pad; ++r) {
            std::memcpy(h_gu.data() + (size_t)r * (size_t)(2 * I),
                        h_g.data() + (size_t)r * I, (size_t)I * 2);
            std::memcpy(h_gu.data() + (size_t)r * (size_t)(2 * I) + I,
                        h_u.data() + (size_t)r * I, (size_t)I * 2);
        }
        auto* dg = dev_alloc_copy(h_g);
        auto* du = dev_alloc_copy(h_u);
        auto* dgu = dev_alloc_copy(h_gu);
        int32_t* d_real_M = nullptr;
        CHECK_CUDA(cudaMalloc(&d_real_M, sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpyAsync(d_real_M, &T, sizeof(int32_t), cudaMemcpyHostToDevice, st));

        uint8_t *df_ref = nullptr, *ds_ref = nullptr, *df_str = nullptr, *ds_str = nullptr;
        CHECK_CUDA(cudaMalloc(&df_ref, fp4_alloc));
        CHECK_CUDA(cudaMalloc(&ds_ref, sc_bytes));
        CHECK_CUDA(cudaMalloc(&df_str, fp4_alloc));
        CHECK_CUDA(cudaMalloc(&ds_str, sc_bytes));

        // Case 1: unit scales -> 0 byte_diff vs non-strided coalesced
        CHECK_CUDA(cudaMemsetAsync(df_ref, 0xEE, fp4_alloc, st));
        CHECK_CUDA(cudaMemsetAsync(ds_ref, 0x11, sc_bytes, st));
        CHECK_CUDA(cudaMemsetAsync(df_str, 0xEE, fp4_alloc, st));
        CHECK_CUDA(cudaMemsetAsync(ds_str, 0x11, sc_bytes, st));
        ink::launch_mg_swiglu_quant_nvfp4_swiz(dg, du, df_ref, ds_ref, M_pad, M_pad, M_s_pad, I, st, d_real_M, true);
        ink::launch_mg_swiglu_quant_nvfp4_swiz(
            dgu, dgu + (size_t)I, df_str, ds_str, M_pad, M_pad, M_s_pad, I, st, d_real_M, true, 2 * I, 1.0f, 1.0f);
        CHECK_CUDA(cudaStreamSynchronize(st));

        std::vector<uint8_t> fr(fp4_alloc), sr(sc_bytes), fs(fp4_alloc), ss(sc_bytes);
        CHECK_CUDA(cudaMemcpy(fr.data(), df_ref, fp4_alloc, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(sr.data(), ds_ref, sc_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(fs.data(), df_str, fp4_alloc, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ss.data(), ds_str, sc_bytes, cudaMemcpyDeviceToHost));
        REQUIRE(fr == fs);
        REQUIRE(sr == ss);
        for (size_t i = fp4_bytes; i < fp4_alloc; ++i) REQUIRE(fs[i] == 0xEEu);
        for (int r = T; r < M_pad; ++r) {
            for (int c = 0; c < (I >> 1); ++c) {
                REQUIRE(fs[(size_t)r * (size_t)(I >> 1) + (size_t)c] == 0u);
            }
        }
        for (int r = T; r < M_s_pad; ++r) {
            for (int b = 0; b < (I >> 4); ++b) {
                REQUIRE(ss[ink::muse_glimmer_nvfp4_swizzle_idx_host(r, b, I >> 4)] == 0u);
            }
        }

        // Case 2: exact power-of-2 non-unit scales (scale_gate=0.5f, scale_up=2.0f) -> 0 byte_diff
        {
            std::vector<__nv_bfloat16> h_g_half(h_g.size()), h_u_dbl(h_u.size());
            for (size_t i = 0; i < h_g.size(); ++i) {
                h_g_half[i] = __float2bfloat16(__bfloat162float(h_g[i]) * 0.5f);
                h_u_dbl[i] = __float2bfloat16(__bfloat162float(h_u[i]) * 2.0f);
            }
            auto* dg_half = dev_alloc_copy(h_g_half);
            auto* du_dbl = dev_alloc_copy(h_u_dbl);
            CHECK_CUDA(cudaMemsetAsync(df_ref, 0xEE, fp4_alloc, st));
            CHECK_CUDA(cudaMemsetAsync(ds_ref, 0x11, sc_bytes, st));
            CHECK_CUDA(cudaMemsetAsync(df_str, 0xEE, fp4_alloc, st));
            CHECK_CUDA(cudaMemsetAsync(ds_str, 0x11, sc_bytes, st));
            ink::launch_mg_swiglu_quant_nvfp4_swiz(dg_half, du_dbl, df_ref, ds_ref, M_pad, M_pad, M_s_pad, I, st, d_real_M, true);
            ink::launch_mg_swiglu_quant_nvfp4_swiz(
                dgu, dgu + (size_t)I, df_str, ds_str, M_pad, M_pad, M_s_pad, I, st, d_real_M, false, 2 * I, 0.5f, 2.0f);
            CHECK_CUDA(cudaStreamSynchronize(st));
            CHECK_CUDA(cudaMemcpy(fr.data(), df_ref, fp4_alloc, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(sr.data(), ds_ref, sc_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(fs.data(), df_str, fp4_alloc, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ss.data(), ds_str, sc_bytes, cudaMemcpyDeviceToHost));
            REQUIRE(fr == fs);
            REQUIRE(sr == ss);
            for (size_t i = fp4_bytes; i < fp4_alloc; ++i) REQUIRE(fs[i] == 0xEEu);
            cudaFree(dg_half); cudaFree(du_dbl);
        }

        // Case 3: non-power-of-2 scale (scale_gate=1.0f, scale_up=1.25f) vs BF16 pre-scaled reference
        std::vector<__nv_bfloat16> h_u_scaled(h_u.size());
        for (size_t i = 0; i < h_u.size(); ++i) {
            h_u_scaled[i] = __float2bfloat16(__bfloat162float(h_u[i]) * 1.25f);
        }
        auto* du_scaled = dev_alloc_copy(h_u_scaled);
        CHECK_CUDA(cudaMemsetAsync(df_ref, 0xEE, fp4_alloc, st));
        CHECK_CUDA(cudaMemsetAsync(ds_ref, 0x11, sc_bytes, st));
        CHECK_CUDA(cudaMemsetAsync(df_str, 0xEE, fp4_alloc, st));
        CHECK_CUDA(cudaMemsetAsync(ds_str, 0x11, sc_bytes, st));
        ink::launch_mg_swiglu_quant_nvfp4_swiz(dg, du_scaled, df_ref, ds_ref, M_pad, M_pad, M_s_pad, I, st, d_real_M, true);
        ink::launch_mg_swiglu_quant_nvfp4_swiz(
            dgu, dgu + (size_t)I, df_str, ds_str, M_pad, M_pad, M_s_pad, I, st, d_real_M, false, 2 * I, 1.0f, 1.25f);
        CHECK_CUDA(cudaStreamSynchronize(st));

        CHECK_CUDA(cudaMemcpy(fr.data(), df_ref, fp4_alloc, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(sr.data(), ds_ref, sc_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(fs.data(), df_str, fp4_alloc, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ss.data(), ds_str, sc_bytes, cudaMemcpyDeviceToHost));
        for (size_t i = fp4_bytes; i < fp4_alloc; ++i) REQUIRE(fs[i] == 0xEEu);
        const auto dqr = dequant_nvfp4_swiz_host(fr, sr, T, I);
        const auto dqs = dequant_nvfp4_swiz_host(fs, ss, T, I);
        const double cos_scaled = f32_cosine_sim(dqr, dqs);
        REQUIRE(cos_scaled > 0.999);

        cudaFree(dg); cudaFree(du); cudaFree(du_scaled); cudaFree(dgu); cudaFree(d_real_M);
        cudaFree(df_ref); cudaFree(ds_ref); cudaFree(df_str); cudaFree(ds_str);
        printf("[PASS] L6c FUSED W_GATE_UP: swiz sub-ptrs 0 byte_diff, strided SwiGLU unit & pow2-scale 0 byte_diff + exact tail zero, scaled(1.25x) cos=%.7f\n",
               cos_scaled);
    }

    // 3. L6d: In-place Q inside dqkvg (q_out=dqkvg, q_out_row_stride=N_qkvg, gate_out=nullptr) +
    //    launch_mg_attn_gated(q=dqkvg, q_row_stride=N_qkvg, gate=dqkvg+Qdim+2*KVdim, gate_row_stride=N_qkvg)
    //    across fast_tc (BQ=32, BQ=64) and fa2_v2, BF16 & L4a NVFP4 epilogues.
    {
        const int Hq = 32, Hkv = 2, HD = 128;
        const int Qdim = Hq * HD;                // 4096
        const int KVdim = Hkv * HD;              // 256
        const int N_qkvg = 2 * Qdim + 2 * KVdim; // 8704
        const int K_s = Qdim >> 4;               // 256
        const int max_T = 512;
        const int max_M_s_pad = 512;
        const int kv_cap = 2048;

        auto h_qkvg = rand_bf16((size_t)max_T * N_qkvg, rng, 1.5f);
        auto* dqkvg_ref = dev_alloc_copy(h_qkvg);
        __nv_bfloat16* dqkvg_ip = nullptr;
        CHECK_CUDA(cudaMalloc(&dqkvg_ip, h_qkvg.size() * 2));

        __nv_bfloat16 *dq_ref = nullptr, *dg_ref = nullptr;
        __nv_bfloat16 *dk_ref = nullptr, *dv_ref = nullptr, *dk_ip = nullptr, *dv_ip = nullptr;
        __nv_bfloat16 *do_ref = nullptr, *do_ip = nullptr;
        uint8_t *df_ref = nullptr, *ds_ref = nullptr, *df_ip = nullptr, *ds_ip = nullptr;
        CHECK_CUDA(cudaMalloc(&dq_ref, (size_t)max_T * Qdim * 2));
        CHECK_CUDA(cudaMalloc(&dg_ref, (size_t)max_T * Qdim * 2));
        CHECK_CUDA(cudaMalloc(&dk_ref, (size_t)kv_cap * KVdim * 2));
        CHECK_CUDA(cudaMalloc(&dv_ref, (size_t)kv_cap * KVdim * 2));
        CHECK_CUDA(cudaMalloc(&dk_ip, (size_t)kv_cap * KVdim * 2));
        CHECK_CUDA(cudaMalloc(&dv_ip, (size_t)kv_cap * KVdim * 2));
        CHECK_CUDA(cudaMalloc(&do_ref, (size_t)max_T * Qdim * 2));
        CHECK_CUDA(cudaMalloc(&do_ip, (size_t)max_T * Qdim * 2));
        const size_t max_fp4 = (size_t)max_M_s_pad * (size_t)(Qdim >> 1);
        const size_t max_sc = (size_t)max_M_s_pad * (size_t)K_s;
        CHECK_CUDA(cudaMalloc(&df_ref, max_fp4));
        CHECK_CUDA(cudaMalloc(&ds_ref, max_sc));
        CHECK_CUDA(cudaMalloc(&df_ip, max_fp4));
        CHECK_CUDA(cudaMalloc(&ds_ip, max_sc));

        struct CaseL6d {
            int T;
            int W;
            int fa2_v2;
            float scale_q;
            float scale_g;
        };
        const CaseL6d cases[] = {
            {186, 0,    0, 1.0f,   1.0f},   // fast_tc BQ=32, unit scale -> 0 byte_diff
            {186, 0,    0, 0.75f,  0.5f},   // fast_tc BQ=32, pow2 gate scale -> 0 byte_diff
            {186, 2048, 0, 1.125f, 1.125f}, // fast_tc BQ=32, non-pow2 gate scale
            {512, 0,    0, 1.0f,   1.0f},   // fast_tc BQ=64, unit scale -> 0 byte_diff
            {512, 2048, 0, 1.125f, 1.125f}, // fast_tc BQ=64, non-pow2 gate scale
            {512, 0,    1, 1.0f,   1.0f},   // fa2_v2 Full, unit scale -> 0 byte_diff
            {512, 0,    1, 0.75f,  0.5f},   // fa2_v2 Full, pow2 gate scale -> 0 byte_diff
            {512, 2048, 1, 1.125f, 1.125f}, // fa2_v2 SWA, non-pow2 gate scale
        };

        double min_cos_bf16 = 1.0, min_cos_fp4 = 1.0;
        for (const auto& c : cases) {
            const int M_pad = ((c.T + 15) / 16) * 16;
            const int M_s_pad = ((M_pad + 127) / 128) * 128;
            const int sp = 64;
            CHECK_CUDA(cudaMemcpyAsync(dqkvg_ip, h_qkvg.data(), (size_t)c.T * N_qkvg * 2, cudaMemcpyHostToDevice, st));
            CHECK_CUDA(cudaMemsetAsync(dk_ref, 0, (size_t)kv_cap * KVdim * 2, st));
            CHECK_CUDA(cudaMemsetAsync(dv_ref, 0, (size_t)kv_cap * KVdim * 2, st));
            CHECK_CUDA(cudaMemsetAsync(dk_ip, 0, (size_t)kv_cap * KVdim * 2, st));
            CHECK_CUDA(cudaMemsetAsync(dv_ip, 0, (size_t)kv_cap * KVdim * 2, st));

            // Reference: unpack Q -> dq_ref, G -> dg_ref, K/V -> dk_ref/dv_ref
            ink::launch_mg_qk_norm_rope_kv_write_qkvg(
                dqkvg_ref, c.scale_q, 0.875f, 1.25f, c.scale_g,
                dq_ref, dg_ref, dk_ref, dv_ref,
                nullptr, sp, c.T, Hq, Hkv, HD, kv_cap, 500000.0f, 1e-5f, 3.87f, st);

            // L6d: in-place Q inside dqkvg_ip (q_out_row_stride=N_qkvg), skip G copy (gate_out=nullptr)
            ink::launch_mg_qk_norm_rope_kv_write_qkvg(
                dqkvg_ip, c.scale_q, 0.875f, 1.25f, c.scale_g,
                dqkvg_ip, nullptr, dk_ip, dv_ip,
                nullptr, sp, c.T, Hq, Hkv, HD, kv_cap, 500000.0f, 1e-5f, 3.87f, st,
                nullptr, nullptr, N_qkvg);
            CHECK_CUDA(cudaStreamSynchronize(st));

            // Verify in-place Q == dq_ref (0 bit_diff), G slice untouched (0 byte_diff), K/V == 0 bit_diff
            std::vector<uint16_t> q_ref_h((size_t)c.T * Qdim);
            std::vector<uint16_t> qkvg_ip_h((size_t)c.T * N_qkvg);
            std::vector<uint16_t> k0((size_t)kv_cap * KVdim), k1((size_t)kv_cap * KVdim);
            std::vector<uint16_t> v0((size_t)kv_cap * KVdim), v1((size_t)kv_cap * KVdim);
            CHECK_CUDA(cudaMemcpy(q_ref_h.data(), dq_ref, q_ref_h.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(qkvg_ip_h.data(), dqkvg_ip, qkvg_ip_h.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(k0.data(), dk_ref, k0.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(k1.data(), dk_ip, k1.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(v0.data(), dv_ref, v0.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(v1.data(), dv_ip, v1.size() * 2, cudaMemcpyDeviceToHost));
            REQUIRE(k0 == k1);
            REQUIRE(v0 == v1);
            for (int t = 0; t < c.T; ++t) {
                REQUIRE(std::memcmp(
                            qkvg_ip_h.data() + (size_t)t * N_qkvg,
                            q_ref_h.data() + (size_t)t * Qdim,
                            (size_t)Qdim * 2) == 0);
                REQUIRE(std::memcmp(
                            qkvg_ip_h.data() + (size_t)t * N_qkvg + (size_t)(Qdim + 2 * KVdim),
                            h_qkvg.data() + (size_t)t * N_qkvg + (size_t)(Qdim + 2 * KVdim),
                            (size_t)Qdim * 2) == 0);
            }

            const __nv_bfloat16* g_strided = dqkvg_ip + (size_t)(Qdim + 2 * KVdim);

            // (a) BF16 epilogue with BOTH q_row_stride=N_qkvg AND gate_row_stride=N_qkvg
            ink::launch_mg_attn_gated(
                dq_ref, dg_ref, dk_ref, dv_ref, do_ref,
                nullptr, sp, c.T, Hq, Hkv, HD, kv_cap, c.W, st,
                nullptr, 0, true, nullptr, nullptr, nullptr, 0, 0, c.fa2_v2, 0, 1.0f, 0);
            ink::launch_mg_attn_gated(
                dqkvg_ip, g_strided, dk_ip, dv_ip, do_ip,
                nullptr, sp, c.T, Hq, Hkv, HD, kv_cap, c.W, st,
                nullptr, 0, true, nullptr, nullptr, nullptr, 0, 0, c.fa2_v2, N_qkvg, c.scale_g, N_qkvg);

            // (b) Fused NVFP4 epilogue (L4a) with BOTH q_row_stride=N_qkvg AND gate_row_stride=N_qkvg
            const size_t fp4_bytes = (size_t)M_s_pad * (size_t)(Qdim >> 1);
            const size_t sc_bytes = (size_t)M_s_pad * (size_t)K_s;
            CHECK_CUDA(cudaMemsetAsync(df_ref, 0xEE, fp4_bytes, st));
            CHECK_CUDA(cudaMemsetAsync(ds_ref, 0x11, sc_bytes, st));
            CHECK_CUDA(cudaMemsetAsync(df_ip, 0xEE, fp4_bytes, st));
            CHECK_CUDA(cudaMemsetAsync(ds_ip, 0x11, sc_bytes, st));
            ink::launch_mg_attn_gated(
                dq_ref, dg_ref, dk_ref, dv_ref, nullptr,
                nullptr, sp, c.T, Hq, Hkv, HD, kv_cap, c.W, st,
                nullptr, 0, true, nullptr, df_ref, ds_ref, M_pad, M_s_pad, c.fa2_v2, 0, 1.0f, 0);
            ink::launch_mg_attn_gated(
                dqkvg_ip, g_strided, dk_ip, dv_ip, nullptr,
                nullptr, sp, c.T, Hq, Hkv, HD, kv_cap, c.W, st,
                nullptr, 0, true, nullptr, df_ip, ds_ip, M_pad, M_s_pad, c.fa2_v2, N_qkvg, c.scale_g, N_qkvg);
            CHECK_CUDA(cudaStreamSynchronize(st));

            std::vector<__nv_bfloat16> o_ref((size_t)c.T * Qdim), o_ip((size_t)c.T * Qdim);
            CHECK_CUDA(cudaMemcpy(o_ref.data(), do_ref, o_ref.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(o_ip.data(), do_ip, o_ip.size() * 2, cudaMemcpyDeviceToHost));
            std::vector<uint8_t> fr(fp4_bytes), sr(sc_bytes), fi(fp4_bytes), si(sc_bytes);
            CHECK_CUDA(cudaMemcpy(fr.data(), df_ref, fp4_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(sr.data(), ds_ref, sc_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(fi.data(), df_ip, fp4_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(si.data(), ds_ip, sc_bytes, cudaMemcpyDeviceToHost));

            if (c.scale_g == 1.0f || c.scale_g == 0.5f) {
                REQUIRE(std::memcmp(o_ref.data(), o_ip.data(), o_ref.size() * 2) == 0);
                REQUIRE(fr == fi);
                REQUIRE(sr == si);
            } else {
                float ma = 0.0f;
                const double cos_b = bf16_cosine_sim(o_ref, o_ip, &ma);
                if (cos_b < min_cos_bf16) min_cos_bf16 = cos_b;
                REQUIRE(cos_b > 0.9999);
                REQUIRE(ma < 2e-2f);
                const auto dqr = dequant_nvfp4_swiz_host(fr, sr, c.T, Qdim);
                const auto dqi = dequant_nvfp4_swiz_host(fi, si, c.T, Qdim);
                const double cos_f = f32_cosine_sim(dqr, dqi);
                if (cos_f < min_cos_fp4) min_cos_fp4 = cos_f;
                REQUIRE(cos_f > 0.999);
            }
        }

        cudaFree(dqkvg_ref); cudaFree(dqkvg_ip);
        cudaFree(dq_ref); cudaFree(dg_ref);
        cudaFree(dk_ref); cudaFree(dv_ref); cudaFree(dk_ip); cudaFree(dv_ip);
        cudaFree(do_ref); cudaFree(do_ip);
        cudaFree(df_ref); cudaFree(ds_ref); cudaFree(df_ip); cudaFree(ds_ip);
        printf("[PASS] L6d QKVG IN-PLACE Q + ZERO-COPY G (fast_tc BQ32/BQ64 + fa2_v2, BF16 & L4a NVFP4): Q/K/V/G-intact 0 byte_diff, scale=1.0/0.5 0 byte_diff, scale=1.125 min_cos_bf16=%.7f min_cos_fp4=%.6f\n",
               min_cos_bf16, min_cos_fp4);
    }
}

void test_wave5_l1_sc4_and_solo_gpu_sample(cudaStream_t st, std::mt19937& rng) {
    // 1. L1 4-byte coalesced out_sc_swiz exactness + __ldcs loads on BOTH D=6656 (bdim=416)
    //    and D=576 (n_blk=36, bdim=64, exercising inactive tail lanes 36..63 for ITS safety).
    for (int D : {6656, 576}) {
        const int T = 186, M_pad = 192, M_s_pad = 256;
        const size_t fp4_bytes = (size_t)M_pad * (size_t)(D >> 1);
        const size_t fp4_alloc = (size_t)M_s_pad * (size_t)(D >> 1);
        const size_t sc_bytes = (size_t)M_s_pad * (size_t)(D >> 4);

        auto h_x = rand_bf16((size_t)M_pad * D, rng, 0.5f);
        auto h_sub = rand_bf16((size_t)M_pad * D, rng, 0.5f);
        auto h_res = rand_bf16((size_t)M_pad * D, rng, 0.5f);
        auto h_pw = rand_bf16(D, rng, 0.25f);
        auto h_nw = rand_bf16(D, rng, 0.25f);

        auto* dx = dev_alloc_copy(h_x);
        auto* dsub = dev_alloc_copy(h_sub);
        auto* dres0 = dev_alloc_copy(h_res);
        auto* dres1 = dev_alloc_copy(h_res);
        auto* dpw = dev_alloc_copy(h_pw);
        auto* dnw = dev_alloc_copy(h_nw);
        int32_t* d_real_M = nullptr;
        CHECK_CUDA(cudaMalloc(&d_real_M, sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpyAsync(d_real_M, &T, sizeof(int32_t), cudaMemcpyHostToDevice, st));

        uint8_t *df0 = nullptr, *ds0 = nullptr, *df1 = nullptr, *ds1 = nullptr;
        __nv_bfloat16 *dn0 = nullptr, *dn1 = nullptr;
        CHECK_CUDA(cudaMalloc(&df0, fp4_alloc));
        CHECK_CUDA(cudaMalloc(&ds0, sc_bytes));
        CHECK_CUDA(cudaMalloc(&df1, fp4_alloc));
        CHECK_CUDA(cudaMalloc(&ds1, sc_bytes));
        CHECK_CUDA(cudaMalloc(&dn0, (size_t)M_pad * D * 2));
        CHECK_CUDA(cudaMalloc(&dn1, (size_t)M_pad * D * 2));

        // 1a. rmsnorm inline quant: 4-byte coalesced out_sc_swiz vs legacy bdim=832 reference
        CHECK_CUDA(cudaMemsetAsync(df0, 0xCC, fp4_alloc, st));
        CHECK_CUDA(cudaMemsetAsync(ds0, 0x33, sc_bytes, st));
        CHECK_CUDA(cudaMemsetAsync(df1, 0xCC, fp4_alloc, st));
        CHECK_CUDA(cudaMemsetAsync(ds1, 0x33, sc_bytes, st));
        ink::launch_mg_rmsnorm(dx, dnw, dn0, M_pad, D, 1e-5f, true, st, nullptr, df0, ds0, M_pad, M_s_pad, d_real_M, false);
        ink::launch_mg_rmsnorm(dx, dnw, dn1, M_pad, D, 1e-5f, true, st, nullptr, df1, ds1, M_pad, M_s_pad, d_real_M, true);
        CHECK_CUDA(cudaStreamSynchronize(st));

        std::vector<uint8_t> hf0(fp4_alloc), hf1(fp4_alloc), hs0(sc_bytes), hs1(sc_bytes);
        CHECK_CUDA(cudaMemcpy(hf0.data(), df0, fp4_alloc, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hf1.data(), df1, fp4_alloc, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hs0.data(), ds0, sc_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hs1.data(), ds1, sc_bytes, cudaMemcpyDeviceToHost));
        const auto dq0 = dequant_nvfp4_swiz_host(hf0, hs0, T, D);
        const auto dq1 = dequant_nvfp4_swiz_host(hf1, hs1, T, D);
        REQUIRE(f32_cosine_sim(dq0, dq1) > 0.99999);
        // Padding rows [T..M_s_pad-1] must be exactly zeroed in out_sc_swiz
        const int K_s = D >> 4;
        for (int r = T; r < M_s_pad; ++r) {
            for (int blk = 0; blk < K_s; ++blk) {
                REQUIRE(hs1[ink::muse_glimmer_nvfp4_swizzle_idx_host(r, blk, K_s)] == 0u);
            }
        }
        for (size_t i = fp4_bytes; i < fp4_alloc; ++i) REQUIRE(hf1[i] == 0xCCu);

        // 1b. post_norm_res_pre_norm inline quant (__ldcs sub_out + 4-byte coalesced out_sc_swiz)
        CHECK_CUDA(cudaMemsetAsync(df0, 0xAA, fp4_alloc, st));
        CHECK_CUDA(cudaMemsetAsync(ds0, 0x55, sc_bytes, st));
        CHECK_CUDA(cudaMemsetAsync(df1, 0xAA, fp4_alloc, st));
        CHECK_CUDA(cudaMemsetAsync(ds1, 0x55, sc_bytes, st));
        ink::launch_mg_post_norm_res_pre_norm(
            dsub, dpw, dres0, dnw, dn0, M_pad, D, 1e-8f, 1e-5f, true, st,
            nullptr, nullptr, true, df0, ds0, M_pad, M_s_pad, d_real_M, false, false);
        ink::launch_mg_post_norm_res_pre_norm(
            dsub, dpw, dres1, dnw, dn1, M_pad, D, 1e-8f, 1e-5f, true, st,
            nullptr, nullptr, true, df1, ds1, M_pad, M_s_pad, d_real_M, false, true);
        CHECK_CUDA(cudaStreamSynchronize(st));

        CHECK_CUDA(cudaMemcpy(hf0.data(), df0, fp4_alloc, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hf1.data(), df1, fp4_alloc, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hs0.data(), ds0, sc_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hs1.data(), ds1, sc_bytes, cudaMemcpyDeviceToHost));
        const auto pdq0 = dequant_nvfp4_swiz_host(hf0, hs0, T, D);
        const auto pdq1 = dequant_nvfp4_swiz_host(hf1, hs1, T, D);
        REQUIRE(f32_cosine_sim(pdq0, pdq1) > 0.99999);
        for (int r = T; r < M_s_pad; ++r) {
            for (int blk = 0; blk < K_s; ++blk) {
                REQUIRE(hs1[ink::muse_glimmer_nvfp4_swizzle_idx_host(r, blk, K_s)] == 0u);
            }
        }
        for (size_t i = fp4_bytes; i < fp4_alloc; ++i) REQUIRE(hf1[i] == 0xAAu);

        cudaFree(dx); cudaFree(dsub); cudaFree(dres0); cudaFree(dres1); cudaFree(dpw); cudaFree(dnw);
        cudaFree(d_real_M); cudaFree(df0); cudaFree(ds0); cudaFree(df1); cudaFree(ds1); cudaFree(dn0); cudaFree(dn1);
    }

    // 2. Solo prefill GPU sampling parity: launch_mg_sample_f32_batch B=1, V=202048 vs CPU sample_token
    {
        const int V = 202048;
        std::vector<float> h_logits((size_t)V);
        std::normal_distribution<float> nd(0.0f, 3.0f);
        for (int i = 0; i < V; ++i) {
            h_logits[(size_t)i] = 20.0f * std::tanh(nd(rng) / 20.0f);
        }
        // Inject realistic peaked top candidates (similar to post-prefill language model logits)
        for (int k = 0; k < 80; ++k) {
            const int idx = (k * 2503 + 17) % V;
            h_logits[(size_t)idx] = 18.5f - 0.13f * (float)k;
        }
        float* d_logits = dev_alloc_copy(h_logits);
        ink::MgSampleRowParams* d_params = nullptr;
        int32_t* d_out = nullptr;
        CHECK_CUDA(cudaMalloc(&d_params, sizeof(ink::MgSampleRowParams)));
        CHECK_CUDA(cudaMalloc(&d_out, sizeof(int32_t)));

        struct Case { float temp; float top_p; int top_k; float min_p; };
        const Case cases[] = {
            {1.0f, 0.95f, 64, 0.0f},
            {0.7f, 0.90f, 40, 0.05f},
            {0.8f, 0.95f, 0,  0.0f},
        };
        int matches = 0;
        for (const auto& c : cases) {
            for (uint32_t seed : {42u, 1337u, 20261231u, 99991u}) {
                std::mt19937 rng_cpu(seed);
                std::mt19937 rng_gpu(seed);
                const int32_t cpu_tok = ink::sample_token(
                    h_logits.data(), V, c.temp, c.top_p, rng_cpu, 0.0f, -1, 0.0f, c.top_k, c.min_p);

                std::uniform_real_distribution<double> udist(0.0, 1.0);
                ink::MgSampleRowParams rp{};
                rp.temp = c.temp;
                rp.top_p = c.top_p;
                rp.min_p = c.min_p;
                rp.top_k = c.top_k;
                rp.bias_tok = -1;
                rp.bias_val = 0.0f;
                rp.dry_offset = 0;
                rp.dry_count = 0;
                rp.uniform_u = udist(rng_gpu);
                CHECK_CUDA(cudaMemcpyAsync(d_params, &rp, sizeof(rp), cudaMemcpyHostToDevice, st));
                ink::launch_mg_sample_f32_batch(
                    d_logits, 1, V, d_params, nullptr, nullptr, d_out, st, true, nullptr);
                int32_t gpu_tok = -1;
                CHECK_CUDA(cudaMemcpyAsync(&gpu_tok, d_out, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
                CHECK_CUDA(cudaStreamSynchronize(st));
                REQUIRE(gpu_tok >= 0);
                REQUIRE(gpu_tok == cpu_tok);
                ++matches;
            }
        }
        // Also verify no_sort_path exact GPU sampling (top_p=1.0, top_k=0 -> exact CPU match on GPU)
        {
            std::mt19937 rng_cpu(777u);
            std::mt19937 rng_gpu(777u);
            const int32_t cpu_tok = ink::sample_token(
                h_logits.data(), V, 0.8f, 1.0f, rng_cpu, 0.0f, -1, 0.0f, 0, 0.0f);
            std::uniform_real_distribution<double> udist(0.0, 1.0);
            ink::MgSampleRowParams rp{};
            rp.temp = 0.8f;
            rp.top_p = 1.0f;
            rp.min_p = 0.0f;
            rp.top_k = 0;
            rp.bias_tok = -1;
            rp.uniform_u = udist(rng_gpu);
            CHECK_CUDA(cudaMemcpyAsync(d_params, &rp, sizeof(rp), cudaMemcpyHostToDevice, st));
            ink::launch_mg_sample_f32_batch(
                d_logits, 1, V, d_params, nullptr, nullptr, d_out, st, true, nullptr);
            int32_t gpu_tok = -1;
            CHECK_CUDA(cudaMemcpyAsync(&gpu_tok, d_out, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
            CHECK_CUDA(cudaStreamSynchronize(st));
            REQUIRE(gpu_tok == cpu_tok);
            ++matches;
        }

        cudaFree(d_logits);
        cudaFree(d_params);
        cudaFree(d_out);
        printf("[PASS] Wave 5: L1 4-byte out_sc_swiz + __ldcs (D=6656 & D=576) + B=1 solo GPU prefill sampler (%d/%d exact CPU parity)\n",
               matches, matches);
    }
}

int main() {
    cudaStream_t st = nullptr;
    CHECK_CUDA(cudaStreamCreate(&st));
    std::mt19937 rng(20261230u);

    test_coal256_pipe(st, rng);
    test_splitk_tc_attn(st, rng);
    test_df2_splitv_topk16_and_select_par(st, rng);
    test_t1_exact_and_verify_argmax(st, rng);
    test_df2_fast_commit_devpos_graph(st, rng);
    test_w4b_gate_up_sk2(st, rng);
    test_w4c_ffn_w4a4_tc_multiwarp(st, rng);
    test_w3c_fast_epilogue(st, rng);
    test_c16_batch_fused_swiglu_nvfp4(st, rng);
    test_gqa16_splitk_tc_attn(st, rng);
    test_unified_v2_micro_opts(st, rng);
    test_unified_v3_stack(st, rng);
    test_prefill_fast_ttft_stack(st, rng);
    test_long_prefill_l1235_stack(st, rng);
    test_long_prefill_l4_attn_stack(st, rng);
    test_long_prefill_l6_stack(st, rng);
    test_wave5_l1_sc4_and_solo_gpu_sample(st, rng);

    CHECK_CUDA(cudaStreamDestroy(st));
    printf("ALL C1 WAVE 4 + C16 BATCH V1 + GQA16 TC ATTN + UNIFIED V2 + UNIFIED V3 + PREFILL_FAST + L1235 + L4 + L6 + WAVE5 CUDA VERIFY TESTS PASSED!\n");
    return 0;
}
