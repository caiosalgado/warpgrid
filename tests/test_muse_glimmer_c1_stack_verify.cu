#include "dflash2/cuda/kernels.cuh"
#include "models/inkling/cuda/dspark.hpp"
#include "models/muse_glimmer/config.hpp"
#include "models/muse_glimmer/cuda/kernels.cuh"
#include <cublasLt.h>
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

#define CHECK_CUBLAS(call) do { \
    cublasStatus_t _s = (call); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLASLt error %d at %s:%d\n", (int)_s, __FILE__, __LINE__); \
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
    const int I = 1024;
    const int Qdim = 512;
    const int KVdim = 256;
    const int V = 1024;
    const int K_sk = 4096;

    auto hx = rand_bf16((size_t)M * D, rng);
    auto hx_sk = rand_bf16((size_t)M * K_sk, rng);
    std::vector<uint8_t> wq_f, wq_s, wk_f, wk_s, wv_f, wv_s, wg_f, wg_s, wu_f, wu_s, wdn_f, wdn_s, wlm_f, wlm_s;
    rand_nvfp4(Qdim, D, rng, wq_f, wq_s);
    rand_nvfp4(KVdim, D, rng, wk_f, wk_s);
    rand_nvfp4(KVdim, D, rng, wv_f, wv_s);
    rand_nvfp4(I, D, rng, wg_f, wg_s);
    rand_nvfp4(I, D, rng, wu_f, wu_s);
    rand_nvfp4(D, K_sk, rng, wdn_f, wdn_s);
    rand_nvfp4(V, D, rng, wlm_f, wlm_s);

    auto* dx = dev_alloc_copy(hx);
    auto* dx_sk = dev_alloc_copy(hx_sk);
    auto* dwq_f = dev_alloc_copy(wq_f); auto* dwq_s = dev_alloc_copy(wq_s);
    auto* dwk_f = dev_alloc_copy(wk_f); auto* dwk_s = dev_alloc_copy(wk_s);
    auto* dwv_f = dev_alloc_copy(wv_f); auto* dwv_s = dev_alloc_copy(wv_s);
    auto* dwg_f = dev_alloc_copy(wg_f); auto* dwg_s = dev_alloc_copy(wg_s);
    auto* dwu_f = dev_alloc_copy(wu_f); auto* dwu_s = dev_alloc_copy(wu_s);
    auto* dwdn_f = dev_alloc_copy(wdn_f); auto* dwdn_s = dev_alloc_copy(wdn_s);
    auto* dwlm_f = dev_alloc_copy(wlm_f); auto* dwlm_s = dev_alloc_copy(wlm_s);

    __nv_bfloat16 *dq0, *dq1, *dk0, *dk1, *dv0, *dv1, *dg0, *dg1, *dgu0, *dgu1, *ddn0, *ddn1;
    float *dlm0, *dlm1, *d_sk_buf;
    CHECK_CUDA(cudaMalloc(&dq0, (size_t)M * Qdim * 2)); CHECK_CUDA(cudaMalloc(&dq1, (size_t)M * Qdim * 2));
    CHECK_CUDA(cudaMalloc(&dk0, (size_t)M * KVdim * 2)); CHECK_CUDA(cudaMalloc(&dk1, (size_t)M * KVdim * 2));
    CHECK_CUDA(cudaMalloc(&dv0, (size_t)M * KVdim * 2)); CHECK_CUDA(cudaMalloc(&dv1, (size_t)M * KVdim * 2));
    CHECK_CUDA(cudaMalloc(&dg0, (size_t)M * Qdim * 2)); CHECK_CUDA(cudaMalloc(&dg1, (size_t)M * Qdim * 2));
    CHECK_CUDA(cudaMalloc(&dgu0, (size_t)M * I * 2)); CHECK_CUDA(cudaMalloc(&dgu1, (size_t)M * I * 2));
    CHECK_CUDA(cudaMalloc(&ddn0, (size_t)M * D * 2)); CHECK_CUDA(cudaMalloc(&ddn1, (size_t)M * D * 2));
    CHECK_CUDA(cudaMalloc(&dlm0, (size_t)M * V * 4)); CHECK_CUDA(cudaMalloc(&dlm1, (size_t)M * V * 4));
    CHECK_CUDA(cudaMalloc(&d_sk_buf, 2u * 16u * 8192u * sizeof(float)));

    // 1a. qkvg
    ink::launch_mg_nvfp4_gemv_qkvg(dx, dwq_f, dwq_s, 0.25f, Qdim, dq0, dwk_f, dwk_s, 0.25f, KVdim, dk0,
                                   dwv_f, dwv_s, 0.25f, KVdim, dv0, dwq_f, dwq_s, 0.25f, Qdim, dg0, M, D, st, false);
    ink::launch_mg_nvfp4_gemv_qkvg(dx, dwq_f, dwq_s, 0.25f, Qdim, dq1, dwk_f, dwk_s, 0.25f, KVdim, dk1,
                                   dwv_f, dwv_s, 0.25f, KVdim, dv1, dwq_f, dwq_s, 0.25f, Qdim, dg1, M, D, st, true);
    // 1b. gate_up_swiglu
    ink::launch_mg_nvfp4_gate_up_swiglu(dx, dwg_f, dwg_s, 0.25f, dwu_f, dwu_s, 0.25f, dgu0, M, I, D, st, false);
    ink::launch_mg_nvfp4_gate_up_swiglu(dx, dwg_f, dwg_s, 0.25f, dwu_f, dwu_s, 0.25f, dgu1, M, I, D, st, true);
    // 1c. bf16_tc_gemm SK=2
    ink::launch_mg_nvfp4_bf16_tc_gemm(dx_sk, dwdn_f, dwdn_s, 0.25f, ddn0, M, D, K_sk, st, d_sk_buf, false);
    ink::launch_mg_nvfp4_bf16_tc_gemm(dx_sk, dwdn_f, dwdn_s, 0.25f, ddn1, M, D, K_sk, st, d_sk_buf, true);
    // 1d. lm_head_softcap
    ink::launch_mg_nvfp4_lm_head_softcap(dx, dwlm_f, dwlm_s, 0.25f, 0.196116f, 20.0f, dlm0, M, V, D, st, false);
    ink::launch_mg_nvfp4_lm_head_softcap(dx, dwlm_f, dwlm_s, 0.25f, 0.196116f, 20.0f, dlm1, M, V, D, st, true);
    CHECK_CUDA(cudaStreamSynchronize(st));

    std::vector<__nv_bfloat16> hq0(M * Qdim), hq1(M * Qdim), hgu0(M * I), hgu1(M * I), hdn0(M * D), hdn1(M * D);
    std::vector<float> hlm0(M * V), hlm1(M * V);
    CHECK_CUDA(cudaMemcpy(hq0.data(), dq0, hq0.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hq1.data(), dq1, hq1.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hgu0.data(), dgu0, hgu0.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hgu1.data(), dgu1, hgu1.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hdn0.data(), ddn0, hdn0.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hdn1.data(), ddn1, hdn1.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hlm0.data(), dlm0, hlm0.size() * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hlm1.data(), dlm1, hlm1.size() * 4, cudaMemcpyDeviceToHost));

    REQUIRE(count_bf16_bit_diffs(hq0, hq1) == 0);
    REQUIRE(count_bf16_bit_diffs(hgu0, hgu1) == 0);
    REQUIRE(count_bf16_bit_diffs(hdn0, hdn1) == 0);
    REQUIRE(count_f32_bit_diffs(hlm0, hlm1) == 0);
    printf("[PASS] COAL256_PIPE: 0 bit_diff across qkvg, gate_up_swiglu, bf16_tc_gemm(SK=2), lm_head\n");

    cudaFree(dx); cudaFree(dx_sk);
    cudaFree(dwq_f); cudaFree(dwq_s); cudaFree(dwk_f); cudaFree(dwk_s); cudaFree(dwv_f); cudaFree(dwv_s);
    cudaFree(dwg_f); cudaFree(dwg_s); cudaFree(dwu_f); cudaFree(dwu_s);
    cudaFree(dwdn_f); cudaFree(dwdn_s); cudaFree(dwlm_f); cudaFree(dwlm_s);
    cudaFree(dq0); cudaFree(dq1); cudaFree(dk0); cudaFree(dk1); cudaFree(dv0); cudaFree(dv1);
    cudaFree(dg0); cudaFree(dg1); cudaFree(dgu0); cudaFree(dgu1); cudaFree(ddn0); cudaFree(ddn1);
    cudaFree(dlm0); cudaFree(dlm1); cudaFree(d_sk_buf);
}

void test_splitk_tc_attn(cudaStream_t st, std::mt19937& rng) {
    // Target verify Split-K TC (S=4 bit-exact, S=32 tight parity)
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
    printf("[PASS] VERIFY_SPLITK_TC: S=4 bit_diff=%zu, S=32 cos=%.7f max_abs=%.5f\n", diffs_s4, cos32, ma32);

    // DF2 GQA-4 Split-K BF16 TC block_attn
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
    printf("[PASS] DF2_TC_ATTN: GQA-4 B=16 cap=2048 cos=%.7f max_abs=%.5f\n", cos_df, ma_df);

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

    // Note: launch_dflash2_topk16 mutates dlog in-place, whereas launch_mg_topk16_splitv_f32 is non-mutating.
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
    printf("[PASS] DF2_SPLITV_TOPK16: M=%d V=%d null draft_to_target -> 0 bit_diff\n", M, V);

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

    cudaFree(dlog); cudaFree(dtv0); cudaFree(dtv1); cudaFree(dti0); cudaFree(dti1); cudaFree(d_pv); cudaFree(d_pi);
    cudaFree(d_anc); cudaFree(d_cids); cudaFree(d_hsel); cudaFree(d_pcb); cudaFree(d_scb); cudaFree(d_out0); cudaFree(d_out1);
}

void test_t1_exact_and_verify_argmax(cudaStream_t st, std::mt19937& rng) {
    // T=1 GEMV_FAST bit-exactness
    const int D = 6656, I = 19968, Qdim = 4096, KVdim = 256, V = 202048;
    auto hx = rand_bf16(D, rng);
    std::vector<uint8_t> wg_f, wg_s, wu_f, wu_s;
    rand_nvfp4(I, D, rng, wg_f, wg_s);
    rand_nvfp4(I, D, rng, wu_f, wu_s);
    auto* dx = dev_alloc_copy(hx);
    auto* dwg_f = dev_alloc_copy(wg_f); auto* dwg_s = dev_alloc_copy(wg_s);
    auto* dwu_f = dev_alloc_copy(wu_f); auto* dwu_s = dev_alloc_copy(wu_s);
    __nv_bfloat16 *dy0, *dy1;
    CHECK_CUDA(cudaMalloc(&dy0, (size_t)I * 2));
    CHECK_CUDA(cudaMalloc(&dy1, (size_t)I * 2));

    ink::launch_mg_nvfp4_gemv(dx, dwg_f, dwg_s, 0.25f, dy0, 1, I, D, st, 0, 188);
    ink::launch_mg_nvfp4_gemv(dx, dwg_f, dwg_s, 0.25f, dy1, 1, I, D, st, 1, 188);
    CHECK_CUDA(cudaStreamSynchronize(st));
    std::vector<__nv_bfloat16> hy0(I), hy1(I);
    CHECK_CUDA(cudaMemcpy(hy0.data(), dy0, I * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hy1.data(), dy1, I * 2, cudaMemcpyDeviceToHost));
    REQUIRE(count_bf16_bit_diffs(hy0, hy1) == 0);

    ink::launch_mg_nvfp4_gate_up_swiglu(dx, dwg_f, dwg_s, 0.25f, dwu_f, dwu_s, 0.25f, dy0, 1, I, D, st, false, 0, 188);
    ink::launch_mg_nvfp4_gate_up_swiglu(dx, dwg_f, dwg_s, 0.25f, dwu_f, dwu_s, 0.25f, dy1, 1, I, D, st, false, 1, 188);
    CHECK_CUDA(cudaStreamSynchronize(st));
    CHECK_CUDA(cudaMemcpy(hy0.data(), dy0, I * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hy1.data(), dy1, I * 2, cudaMemcpyDeviceToHost));
    REQUIRE(count_bf16_bit_diffs(hy0, hy1) == 0);
    (void)Qdim; (void)KVdim;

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
    printf("[PASS] T1_EXACT + VERIFY_ARGMAX_PAR: GEMV_FAST=0 bit_diff, ATTN_FAST=1 0 bit_diff, ATTN_FAST=2 cos=%.7f, T1/Verify ARGMAX_PAR=0 bit_diff\n", cos_swa);

    cudaFree(dx); cudaFree(dwg_f); cudaFree(dwg_s); cudaFree(dwu_f); cudaFree(dwu_s); cudaFree(dy0); cudaFree(dy1);
    cudaFree(dq); cudaFree(dg); cudaFree(dkc); cudaFree(dvc); cudaFree(do0); cudaFree(do1); cudaFree(do2);
    cudaFree(sk.m); cudaFree(sk.l); cudaFree(sk.o);
    cudaFree(dlog); cudaFree(dp_t1_v); cudaFree(dp_t1_i); cudaFree(dp_b_v); cudaFree(dp_b_i); cudaFree(did0); cudaFree(did1);
}

void test_verify_lt2_ffn_and_graph(cudaStream_t st, std::mt19937& rng) {
    int dev = 0;
    CHECK_CUDA(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    if (prop.major < 10) {
        printf("[SKIP] VERIFY_LT=2 FFN test requires Blackwell SM >= 100 (found %d.%d)\n", prop.major, prop.minor);
        return;
    }

    const int T = 16, M_pad = 16, M_s_pad = 128;
    const int D = 512, I = 1024;
    auto hx = rand_bf16((size_t)T * D, rng, 0.5f);
    std::vector<uint8_t> wg_f, wg_s, wu_f, wu_s, wd_f, wd_s;
    rand_nvfp4(I, D, rng, wg_f, wg_s);
    rand_nvfp4(I, D, rng, wu_f, wu_s);
    rand_nvfp4(D, I, rng, wd_f, wd_s);
    const float gsg = 0.05f, gsu = 0.05f, gsd = 0.05f;

    auto* dx = dev_alloc_copy(hx);
    auto* dwg_f = dev_alloc_copy(wg_f); auto* dwg_s = dev_alloc_copy(wg_s);
    auto* dwu_f = dev_alloc_copy(wu_f); auto* dwu_s = dev_alloc_copy(wu_s);
    auto* dwd_f = dev_alloc_copy(wd_f); auto* dwd_s = dev_alloc_copy(wd_s);

    uint8_t *dwg_sw, *dwu_sw, *dwd_sw, *d_act_fp4, *d_act_sc_sw;
    CHECK_CUDA(cudaMalloc(&dwg_sw, wg_s.size()));
    CHECK_CUDA(cudaMalloc(&dwu_sw, wu_s.size()));
    CHECK_CUDA(cudaMalloc(&dwd_sw, wd_s.size()));
    CHECK_CUDA(cudaMalloc(&d_act_fp4, (size_t)M_pad * (size_t)(I / 2)));
    CHECK_CUDA(cudaMalloc(&d_act_sc_sw, (size_t)M_s_pad * (size_t)(I / 16)));
    ink::launch_mg_swizzle_nvfp4_scales(dwg_s, dwg_sw, I, D >> 4, st);
    ink::launch_mg_swizzle_nvfp4_scales(dwu_s, dwu_sw, I, D >> 4, st);
    ink::launch_mg_swizzle_nvfp4_scales(dwd_s, dwd_sw, D, I >> 4, st);

    __nv_bfloat16 *d_act_ref, *d_out_ref, *d_gate, *d_up, *d_out_lt, *d_out_graph;
    CHECK_CUDA(cudaMalloc(&d_act_ref, (size_t)T * I * 2));
    CHECK_CUDA(cudaMalloc(&d_out_ref, (size_t)M_pad * D * 2));
    CHECK_CUDA(cudaMalloc(&d_gate, (size_t)M_pad * I * 2));
    CHECK_CUDA(cudaMalloc(&d_up, (size_t)M_pad * I * 2));
    CHECK_CUDA(cudaMalloc(&d_out_lt, (size_t)M_pad * D * 2));
    CHECK_CUDA(cudaMalloc(&d_out_graph, (size_t)M_pad * D * 2));

    // Reference W4A16 COAL256_PIPE FFN
    ink::launch_mg_nvfp4_gate_up_swiglu(dx, dwg_f, dwg_s, gsg, dwu_f, dwu_s, gsu, d_act_ref, T, I, D, st, true);
    ink::launch_mg_nvfp4_bf16_tc_gemm(d_act_ref, dwd_f, dwd_s, gsd, d_out_ref, T, D, I, st, nullptr, true);

    // Prewarm cuBLASLt plans BEFORE CUDA Graph capture (matching prewarm_verify_lt_plans!)
    cublasLtHandle_t lt = nullptr;
    cublasLtMatmulDesc_t desc = nullptr;
    void* d_ws = nullptr;
    const size_t kWs = 32ull * 1024ull * 1024ull;
    CHECK_CUDA(cudaMalloc(&d_ws, kWs));
    CHECK_CUBLAS(cublasLtCreate(&lt));
    CHECK_CUBLAS(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t tA = CUBLAS_OP_T, tB = CUBLAS_OP_N;
    cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &tA, sizeof(tA)));
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &tB, sizeof(tB)));
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm)));
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm)));

    struct Plan {
        cublasLtMatrixLayout_t lA, lB, lD;
        cublasLtMatmulAlgo_t algo;
    };
    auto make_plan = [&](int N, int K, const uint8_t* a_sc) -> Plan {
        Plan p{};
        CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sc, sizeof(a_sc)));
        CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_act_sc_sw, sizeof(d_act_sc_sw)));
        CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&p.lA, CUDA_R_4F_E2M1, K, N, K));
        CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&p.lB, CUDA_R_4F_E2M1, K, M_pad, K));
        CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&p.lD, CUDA_R_16BF, N, M_pad, N));
        cublasLtMatmulPreference_t pref = nullptr;
        CHECK_CUBLAS(cublasLtMatmulPreferenceCreate(&pref));
        size_t ws = kWs;
        CHECK_CUBLAS(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
        cublasLtMatmulHeuristicResult_t heur{};
        int ret = 0;
        CHECK_CUBLAS(cublasLtMatmulAlgoGetHeuristic(lt, desc, p.lA, p.lB, p.lD, p.lD, pref, 1, &heur, &ret));
        cublasLtMatmulPreferenceDestroy(pref);
        REQUIRE(ret > 0);
        p.algo = heur.algo;
        return p;
    };
    Plan p_gu = make_plan(I, D, dwg_sw);
    Plan p_dn = make_plan(D, I, dwd_sw);

    auto run_lt_ffn = [&](__nv_bfloat16* dst) {
        const float beta0 = 0.0f;
        ink::launch_mg_quant_bf16_to_nvfp4_swiz(dx, d_act_fp4, d_act_sc_sw, T, M_pad, M_s_pad, D, st);
        CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dwg_sw, sizeof(dwg_sw)));
        CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_act_sc_sw, sizeof(d_act_sc_sw)));
        CHECK_CUBLAS(cublasLtMatmul(lt, desc, &gsg, dwg_f, p_gu.lA, d_act_fp4, p_gu.lB, &beta0, d_gate, p_gu.lD, d_gate, p_gu.lD, &p_gu.algo, d_ws, kWs, st));
        CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dwu_sw, sizeof(dwu_sw)));
        CHECK_CUBLAS(cublasLtMatmul(lt, desc, &gsu, dwu_f, p_gu.lA, d_act_fp4, p_gu.lB, &beta0, d_up, p_gu.lD, d_up, p_gu.lD, &p_gu.algo, d_ws, kWs, st));
        ink::launch_mg_swiglu_quant_nvfp4_swiz(d_gate, d_up, d_act_fp4, d_act_sc_sw, T, M_pad, M_s_pad, I, st);
        CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dwd_sw, sizeof(dwd_sw)));
        CHECK_CUBLAS(cublasLtMatmul(lt, desc, &gsd, dwd_f, p_dn.lA, d_act_fp4, p_dn.lB, &beta0, dst, p_dn.lD, dst, p_dn.lD, &p_dn.algo, d_ws, kWs, st));
    };

    // Eager run
    run_lt_ffn(d_out_lt);
    CHECK_CUDA(cudaStreamSynchronize(st));

    // CUDA Graph capture & replay (must succeed with prewarmed plans!)
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
    run_lt_ffn(d_out_graph);
    CHECK_CUDA(cudaStreamEndCapture(st, &graph));
    REQUIRE(graph != nullptr);
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CHECK_CUDA(cudaGraphDestroy(graph));
    CHECK_CUDA(cudaGraphLaunch(exec, st));
    CHECK_CUDA(cudaStreamSynchronize(st));
    CHECK_CUDA(cudaGraphExecDestroy(exec));

    std::vector<__nv_bfloat16> href(T * D), hlt(T * D), hgr(T * D);
    CHECK_CUDA(cudaMemcpy(href.data(), d_out_ref, href.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hlt.data(), d_out_lt, hlt.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hgr.data(), d_out_graph, hgr.size() * 2, cudaMemcpyDeviceToHost));

    const double cos_lt = bf16_cosine_sim(href, hlt);
    const size_t graph_diffs = count_bf16_bit_diffs(hlt, hgr);
    printf("[INFO] VERIFY_LT=2 FFN: W4A4 vs W4A16 cos=%.6f, CUDA Graph capture+replay bit_diff=%zu\n", cos_lt, graph_diffs);
    // Two cascaded W4A4 NVFP4 GEMMs through nonlinear SiLU(gate)*up naturally have ~10-18% FP4 act quant noise (cos > 0.95).
    REQUIRE(cos_lt > 0.95);
    REQUIRE(graph_diffs == 0);
    printf("[PASS] VERIFY_LT=2 FFN: W4A4 vs W4A16 cos=%.6f, CUDA Graph capture+replay bit_diff=%zu\n", cos_lt, graph_diffs);

    cublasLtMatrixLayoutDestroy(p_gu.lA); cublasLtMatrixLayoutDestroy(p_gu.lB); cublasLtMatrixLayoutDestroy(p_gu.lD);
    cublasLtMatrixLayoutDestroy(p_dn.lA); cublasLtMatrixLayoutDestroy(p_dn.lB); cublasLtMatrixLayoutDestroy(p_dn.lD);
    cublasLtMatmulDescDestroy(desc); cublasLtDestroy(lt);
    cudaFree(d_ws); cudaFree(dx);
    cudaFree(dwg_f); cudaFree(dwg_s); cudaFree(dwu_f); cudaFree(dwu_s); cudaFree(dwd_f); cudaFree(dwd_s);
    cudaFree(dwg_sw); cudaFree(dwu_sw); cudaFree(dwd_sw); cudaFree(d_act_fp4); cudaFree(d_act_sc_sw);
    cudaFree(d_act_ref); cudaFree(d_out_ref); cudaFree(d_gate); cudaFree(d_up); cudaFree(d_out_lt); cudaFree(d_out_graph);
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
    test_verify_lt2_ffn_and_graph(st, rng);

    CHECK_CUDA(cudaStreamDestroy(st));
    printf("ALL C1 UNIFIED STACK CUDA VERIFY TESTS PASSED!\n");
    return 0;
}
