#include "models/muse_glimmer/cuda/kernels.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK_CUDA(expr)                                                                         \
    do {                                                                                         \
        cudaError_t _e = (expr);                                                                 \
        if (_e != cudaSuccess) {                                                                 \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

struct ErrStats {
    int bit_diffs = 0;
    int nonfinite = 0;
    double max_abs = 0.0;
    double rmse = 0.0;
};

static ErrStats compare_bf16(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    ErrStats s{};
    if (a.size() != b.size()) {
        s.bit_diffs = -1;
        return s;
    }
    double sum_sq = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint16_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 2);
        std::memcpy(&ub, &b[i], 2);
        if (ua != ub) ++s.bit_diffs;
        const float fa = __bfloat162float(a[i]);
        const float fb = __bfloat162float(b[i]);
        if (!std::isfinite(fa) || !std::isfinite(fb)) {
            ++s.nonfinite;
            continue;
        }
        const double d = std::fabs((double)fa - (double)fb);
        if (d > s.max_abs) s.max_abs = d;
        sum_sq += d * d;
    }
    if (!a.empty()) s.rmse = std::sqrt(sum_sq / (double)a.size());
    return s;
}

static ErrStats compare_f32(const std::vector<float>& a, const std::vector<float>& b) {
    ErrStats s{};
    if (a.size() != b.size()) {
        s.bit_diffs = -1;
        return s;
    }
    double sum_sq = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) ++s.bit_diffs;
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            ++s.nonfinite;
            continue;
        }
        const double d = std::fabs((double)a[i] - (double)b[i]);
        if (d > s.max_abs) s.max_abs = d;
        sum_sq += d * d;
    }
    if (!a.empty()) s.rmse = std::sqrt(sum_sq / (double)a.size());
    return s;
}

static void fill_random_bf16(std::vector<__nv_bfloat16>& v, uint32_t seed, float scale) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (auto& x : v) x = __float2bfloat16(dist(rng));
}

static void fill_nvfp4_weights(std::vector<uint8_t>& fp4, std::vector<uint8_t>& sc, uint32_t seed) {
    std::mt19937 rng(seed);
    for (auto& b : fp4) b = static_cast<uint8_t>(rng() & 0xFFu);
    // Finite positive E4M3 scales in [0.25, 2.0)
    for (auto& s : sc) s = static_cast<uint8_t>(0x28u + (rng() % 0x18u));
}

int main() {
    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));

    int failures = 0;
    const int kMs[] = {2, 4, 8, 12, 16};

    float* d_sk = nullptr;
    CHECK_CUDA(cudaMalloc(&d_sk, sizeof(float) * 4u * 16u * 8192u));

    // =========================================================================
    // 1. bf16_tc_gemm_coal256: o_proj (N=6656, K=4096) & tail N=300 (K=4096)
    //    Verify 0 bit_diff for pipe vs baseline on SK=1 and SK=2 across M.
    // =========================================================================
    {
        struct GemmShape { const char* name; int N; int K; };
        const GemmShape shapes[] = {
            {"o_proj", 6656, 4096},
            {"tail_n300", 300, 4096},
        };
        for (const auto& sh : shapes) {
            const int N = sh.N, K = sh.K;
            std::vector<__nv_bfloat16> h_x(16u * (size_t)K);
            fill_random_bf16(h_x, 1001u + (uint32_t)N, 0.3f);
            std::vector<uint8_t> h_fp4((size_t)N * (K / 2)), h_sc((size_t)N * (K / 16));
            fill_nvfp4_weights(h_fp4, h_sc, 1002u + (uint32_t)N);

            __nv_bfloat16 *d_x = nullptr, *d_y0 = nullptr, *d_y1 = nullptr;
            uint8_t *d_fp4 = nullptr, *d_sc = nullptr;
            CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_y0, 16u * (size_t)N * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_y1, 16u * (size_t)N * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_fp4, h_fp4.size()));
            CHECK_CUDA(cudaMalloc(&d_sc, h_sc.size()));
            CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_fp4, h_fp4.data(), h_fp4.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_sc, h_sc.data(), h_sc.size(), cudaMemcpyHostToDevice));

            for (int M : kMs) {
                std::vector<__nv_bfloat16> y0((size_t)M * N), y1((size_t)M * N);
                // SK=1
                ink::launch_mg_nvfp4_bf16_tc_gemm(d_x, d_fp4, d_sc, 0.02f, d_y0, M, N, K, stream, nullptr, false, false);
                ink::launch_mg_nvfp4_bf16_tc_gemm(d_x, d_fp4, d_sc, 0.02f, d_y1, M, N, K, stream, nullptr, true, false);
                CHECK_CUDA(cudaStreamSynchronize(stream));
                CHECK_CUDA(cudaMemcpy(y0.data(), d_y0, y0.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(y1.data(), d_y1, y1.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                const ErrStats e1 = compare_bf16(y0, y1);
                printf("[gemm %-9s SK=1 M=%2d N=%4d K=%5d] bit_diff=%d max=%.6f nonfin=%d\n",
                       sh.name, M, N, K, e1.bit_diffs, e1.max_abs, e1.nonfinite);
                if (e1.nonfinite || e1.bit_diffs != 0) ++failures;

                // SK=2
                ink::launch_mg_nvfp4_bf16_tc_gemm(d_x, d_fp4, d_sc, 0.02f, d_y0, M, N, K, stream, d_sk, false, false);
                ink::launch_mg_nvfp4_bf16_tc_gemm(d_x, d_fp4, d_sc, 0.02f, d_y1, M, N, K, stream, d_sk, true, false);
                CHECK_CUDA(cudaStreamSynchronize(stream));
                CHECK_CUDA(cudaMemcpy(y0.data(), d_y0, y0.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(y1.data(), d_y1, y1.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                const ErrStats e2 = compare_bf16(y0, y1);
                printf("[gemm %-9s SK=2 M=%2d N=%4d K=%5d] bit_diff=%d max=%.6f nonfin=%d\n",
                       sh.name, M, N, K, e2.bit_diffs, e2.max_abs, e2.nonfinite);
                if (e2.nonfinite || e2.bit_diffs != 0) ++failures;
            }
            cudaFree(d_x); cudaFree(d_y0); cudaFree(d_y1); cudaFree(d_fp4); cudaFree(d_sc);
        }
    }

    // =========================================================================
    // 2. bf16_tc_gemm_coal256: down_proj (N=6656, K=19968) & df2_fc (N=6656, K=33280)
    //    Verify 0 bit_diff for pipe vs base on SK=2 & SK=4, and measure SK=4 vs SK=2.
    // =========================================================================
    {
        struct LongKShape { const char* name; int N; int K; };
        const LongKShape shapes[] = {
            {"down_proj", 6656, 19968},
            {"df2_fc", 6656, 33280},
        };
        for (const auto& sh : shapes) {
            const int N = sh.N, K = sh.K;
            std::vector<__nv_bfloat16> h_x(16u * (size_t)K);
            fill_random_bf16(h_x, 2001u + (uint32_t)K, 0.25f);
            std::vector<uint8_t> h_fp4((size_t)N * (K / 2)), h_sc((size_t)N * (K / 16));
            fill_nvfp4_weights(h_fp4, h_sc, 2002u + (uint32_t)K);

            __nv_bfloat16 *d_x = nullptr, *d_y_sk2 = nullptr, *d_y_sk2p = nullptr, *d_y_sk4 = nullptr, *d_y_sk4p = nullptr;
            uint8_t *d_fp4 = nullptr, *d_sc = nullptr;
            CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_y_sk2, 16u * (size_t)N * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_y_sk2p, 16u * (size_t)N * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_y_sk4, 16u * (size_t)N * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_y_sk4p, 16u * (size_t)N * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_fp4, h_fp4.size()));
            CHECK_CUDA(cudaMalloc(&d_sc, h_sc.size()));
            CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_fp4, h_fp4.data(), h_fp4.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_sc, h_sc.data(), h_sc.size(), cudaMemcpyHostToDevice));

            for (int M : kMs) {
                ink::launch_mg_nvfp4_bf16_tc_gemm(d_x, d_fp4, d_sc, 0.01f, d_y_sk2, M, N, K, stream, d_sk, false, false);
                ink::launch_mg_nvfp4_bf16_tc_gemm(d_x, d_fp4, d_sc, 0.01f, d_y_sk2p, M, N, K, stream, d_sk, true, false);
                ink::launch_mg_nvfp4_bf16_tc_gemm(d_x, d_fp4, d_sc, 0.01f, d_y_sk4, M, N, K, stream, d_sk, false, true);
                ink::launch_mg_nvfp4_bf16_tc_gemm(d_x, d_fp4, d_sc, 0.01f, d_y_sk4p, M, N, K, stream, d_sk, true, true);
                CHECK_CUDA(cudaStreamSynchronize(stream));

                std::vector<__nv_bfloat16> y_sk2((size_t)M * N), y_sk2p((size_t)M * N), y_sk4((size_t)M * N), y_sk4p((size_t)M * N);
                CHECK_CUDA(cudaMemcpy(y_sk2.data(), d_y_sk2, y_sk2.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(y_sk2p.data(), d_y_sk2p, y_sk2p.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(y_sk4.data(), d_y_sk4, y_sk4.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(y_sk4p.data(), d_y_sk4p, y_sk4p.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

                const ErrStats e2 = compare_bf16(y_sk2, y_sk2p);
                const ErrStats e4 = compare_bf16(y_sk4, y_sk4p);
                const ErrStats e24 = compare_bf16(y_sk2, y_sk4);
                printf("[gemm %-9s M=%2d N=%4d K=%5d] SK2_pipe_bitdiff=%d SK4_pipe_bitdiff=%d | SK4_vs_SK2 bitdiff=%d/%zu max=%.6f rmse=%.6f\n",
                       sh.name, M, N, K, e2.bit_diffs, e4.bit_diffs, e24.bit_diffs, y_sk2.size(), e24.max_abs, e24.rmse);
                if (e2.nonfinite || e2.bit_diffs != 0 || e4.nonfinite || e4.bit_diffs != 0 ||
                    e24.nonfinite || e24.max_abs > 0.05 || e24.rmse > 0.005) {
                    ++failures;
                }
            }
            cudaFree(d_x); cudaFree(d_y_sk2); cudaFree(d_y_sk2p); cudaFree(d_y_sk4); cudaFree(d_y_sk4p);
            cudaFree(d_fp4); cudaFree(d_sc);
        }
    }

    // =========================================================================
    // 3. qkvg_tc_coal256: 4-way target QKVG, 3-way drafter QKV, 2-way drafter KV
    // =========================================================================
    {
        const int K = 6656, Nq = 4096, Nk = 1024, Nv = 1024, Ng = 4096;
        std::vector<__nv_bfloat16> h_x(16u * (size_t)K);
        fill_random_bf16(h_x, 3001u, 0.3f);
        std::vector<uint8_t> h_wq((size_t)Nq * (K / 2)), h_sq((size_t)Nq * (K / 16));
        std::vector<uint8_t> h_wk((size_t)Nk * (K / 2)), h_sk((size_t)Nk * (K / 16));
        std::vector<uint8_t> h_wv((size_t)Nv * (K / 2)), h_sv((size_t)Nv * (K / 16));
        std::vector<uint8_t> h_wg((size_t)Ng * (K / 2)), h_sg((size_t)Ng * (K / 16));
        fill_nvfp4_weights(h_wq, h_sq, 3002u);
        fill_nvfp4_weights(h_wk, h_sk, 3003u);
        fill_nvfp4_weights(h_wv, h_sv, 3004u);
        fill_nvfp4_weights(h_wg, h_sg, 3005u);

        __nv_bfloat16 *d_x = nullptr, *d_q0 = nullptr, *d_k0 = nullptr, *d_v0 = nullptr, *d_g0 = nullptr;
        __nv_bfloat16 *d_q1 = nullptr, *d_k1 = nullptr, *d_v1 = nullptr, *d_g1 = nullptr;
        uint8_t *d_wq = nullptr, *d_sq = nullptr, *d_wk = nullptr, *d_skw = nullptr;
        uint8_t *d_wv = nullptr, *d_sv = nullptr, *d_wg = nullptr, *d_sg = nullptr;
        CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_q0, 16u * (size_t)Nq * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_k0, 16u * (size_t)Nk * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_v0, 16u * (size_t)Nv * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_g0, 16u * (size_t)Ng * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_q1, 16u * (size_t)Nq * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_k1, 16u * (size_t)Nk * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_v1, 16u * (size_t)Nv * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_g1, 16u * (size_t)Ng * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_wq, h_wq.size())); CHECK_CUDA(cudaMalloc(&d_sq, h_sq.size()));
        CHECK_CUDA(cudaMalloc(&d_wk, h_wk.size())); CHECK_CUDA(cudaMalloc(&d_skw, h_sk.size()));
        CHECK_CUDA(cudaMalloc(&d_wv, h_wv.size())); CHECK_CUDA(cudaMalloc(&d_sv, h_sv.size()));
        CHECK_CUDA(cudaMalloc(&d_wg, h_wg.size())); CHECK_CUDA(cudaMalloc(&d_sg, h_sg.size()));
        CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_wq, h_wq.data(), h_wq.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sq, h_sq.data(), h_sq.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_wk, h_wk.data(), h_wk.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_skw, h_sk.data(), h_sk.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_wv, h_wv.data(), h_wv.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sv, h_sv.data(), h_sv.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_wg, h_wg.data(), h_wg.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sg, h_sg.data(), h_sg.size(), cudaMemcpyHostToDevice));

        for (int M : kMs) {
            std::vector<__nv_bfloat16> q0((size_t)M * Nq), q1((size_t)M * Nq);
            std::vector<__nv_bfloat16> k0((size_t)M * Nk), k1((size_t)M * Nk);
            std::vector<__nv_bfloat16> v0((size_t)M * Nv), v1((size_t)M * Nv);
            std::vector<__nv_bfloat16> g0((size_t)M * Ng), g1((size_t)M * Ng);

            // 4-way target QKVG (Nk=256 slice)
            const int tNk = 256, tNv = 256;
            ink::launch_mg_nvfp4_gemv_qkvg(
                d_x, d_wq, d_sq, 0.02f, Nq, d_q0, d_wk, d_skw, 0.02f, tNk, d_k0,
                d_wv, d_sv, 0.02f, tNv, d_v0, d_wg, d_sg, 0.02f, Ng, d_g0, M, K, stream, false);
            ink::launch_mg_nvfp4_gemv_qkvg(
                d_x, d_wq, d_sq, 0.02f, Nq, d_q1, d_wk, d_skw, 0.02f, tNk, d_k1,
                d_wv, d_sv, 0.02f, tNv, d_v1, d_wg, d_sg, 0.02f, Ng, d_g1, M, K, stream, true);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            std::vector<__nv_bfloat16> tk0((size_t)M * tNk), tk1((size_t)M * tNk), tv0((size_t)M * tNv), tv1((size_t)M * tNv);
            CHECK_CUDA(cudaMemcpy(q0.data(), d_q0, q0.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(q1.data(), d_q1, q1.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(tk0.data(), d_k0, tk0.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(tk1.data(), d_k1, tk1.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(tv0.data(), d_v0, tv0.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(tv1.data(), d_v1, tv1.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(g0.data(), d_g0, g0.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(g1.data(), d_g1, g1.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            const ErrStats eq = compare_bf16(q0, q1), ek = compare_bf16(tk0, tk1), ev = compare_bf16(tv0, tv1), eg = compare_bf16(g0, g1);
            printf("[qkvg 4-way target M=%2d K=%4d] bit_diff Q=%d K=%d V=%d G=%d\n",
                   M, K, eq.bit_diffs, ek.bit_diffs, ev.bit_diffs, eg.bit_diffs);
            if (eq.bit_diffs || ek.bit_diffs || ev.bit_diffs || eg.bit_diffs ||
                eq.nonfinite || ek.nonfinite || ev.nonfinite || eg.nonfinite) ++failures;

            // 3-way drafter QKV (Ng=0)
            ink::launch_mg_nvfp4_gemv_qkvg(
                d_x, d_wq, d_sq, 0.02f, Nq, d_q0, d_wk, d_skw, 0.02f, Nk, d_k0,
                d_wv, d_sv, 0.02f, Nv, d_v0, nullptr, nullptr, 1.0f, 0, nullptr, M, K, stream, false);
            ink::launch_mg_nvfp4_gemv_qkvg(
                d_x, d_wq, d_sq, 0.02f, Nq, d_q1, d_wk, d_skw, 0.02f, Nk, d_k1,
                d_wv, d_sv, 0.02f, Nv, d_v1, nullptr, nullptr, 1.0f, 0, nullptr, M, K, stream, true);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaMemcpy(q0.data(), d_q0, q0.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(q1.data(), d_q1, q1.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(k0.data(), d_k0, k0.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(k1.data(), d_k1, k1.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(v0.data(), d_v0, v0.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(v1.data(), d_v1, v1.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            const ErrStats eq3 = compare_bf16(q0, q1), ek3 = compare_bf16(k0, k1), ev3 = compare_bf16(v0, v1);
            printf("[qkvg 3-way df2    M=%2d K=%4d] bit_diff Q=%d K=%d V=%d\n",
                   M, K, eq3.bit_diffs, ek3.bit_diffs, ev3.bit_diffs);
            if (eq3.bit_diffs || ek3.bit_diffs || ev3.bit_diffs ||
                eq3.nonfinite || ek3.nonfinite || ev3.nonfinite) ++failures;

            // 2-way drafter KV (Nq=0, Ng=0)
            ink::launch_mg_nvfp4_gemv_qkvg(
                d_x, nullptr, nullptr, 1.0f, 0, nullptr, d_wk, d_skw, 0.02f, Nk, d_k0,
                d_wv, d_sv, 0.02f, Nv, d_v0, nullptr, nullptr, 1.0f, 0, nullptr, M, K, stream, false);
            ink::launch_mg_nvfp4_gemv_qkvg(
                d_x, nullptr, nullptr, 1.0f, 0, nullptr, d_wk, d_skw, 0.02f, Nk, d_k1,
                d_wv, d_sv, 0.02f, Nv, d_v1, nullptr, nullptr, 1.0f, 0, nullptr, M, K, stream, true);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaMemcpy(k0.data(), d_k0, k0.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(k1.data(), d_k1, k1.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(v0.data(), d_v0, v0.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(v1.data(), d_v1, v1.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            const ErrStats ek2 = compare_bf16(k0, k1), ev2 = compare_bf16(v0, v1);
            printf("[qkvg 2-way df2    M=%2d K=%4d] bit_diff K=%d V=%d\n",
                   M, K, ek2.bit_diffs, ev2.bit_diffs);
            if (ek2.bit_diffs || ev2.bit_diffs || ek2.nonfinite || ev2.nonfinite) ++failures;
        }
        cudaFree(d_x); cudaFree(d_q0); cudaFree(d_k0); cudaFree(d_v0); cudaFree(d_g0);
        cudaFree(d_q1); cudaFree(d_k1); cudaFree(d_v1); cudaFree(d_g1);
        cudaFree(d_wq); cudaFree(d_sq); cudaFree(d_wk); cudaFree(d_skw);
        cudaFree(d_wv); cudaFree(d_sv); cudaFree(d_wg); cudaFree(d_sg);
    }

    // =========================================================================
    // 4. gate_up_swiglu_tc_coal256: inter=19968 and tail inter=500, K=6656
    // =========================================================================
    {
        const int K = 6656;
        const int inters[] = {19968, 500};
        for (int inter : inters) {
            std::vector<__nv_bfloat16> h_x(16u * (size_t)K);
            fill_random_bf16(h_x, 4001u + (uint32_t)inter, 0.25f);
            std::vector<uint8_t> h_wg((size_t)inter * (K / 2)), h_sg((size_t)inter * (K / 16));
            std::vector<uint8_t> h_wu((size_t)inter * (K / 2)), h_su((size_t)inter * (K / 16));
            fill_nvfp4_weights(h_wg, h_sg, 4002u + (uint32_t)inter);
            fill_nvfp4_weights(h_wu, h_su, 4003u + (uint32_t)inter);

            __nv_bfloat16 *d_x = nullptr, *d_o0 = nullptr, *d_o1 = nullptr;
            uint8_t *d_wg = nullptr, *d_sg = nullptr, *d_wu = nullptr, *d_su = nullptr;
            CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_o0, 16u * (size_t)inter * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_o1, 16u * (size_t)inter * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_wg, h_wg.size())); CHECK_CUDA(cudaMalloc(&d_sg, h_sg.size()));
            CHECK_CUDA(cudaMalloc(&d_wu, h_wu.size())); CHECK_CUDA(cudaMalloc(&d_su, h_su.size()));
            CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_wg, h_wg.data(), h_wg.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_sg, h_sg.data(), h_sg.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_wu, h_wu.data(), h_wu.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_su, h_su.data(), h_su.size(), cudaMemcpyHostToDevice));

            for (int M : kMs) {
                ink::launch_mg_nvfp4_gate_up_swiglu(d_x, d_wg, d_sg, 0.015f, d_wu, d_su, 0.015f, d_o0, M, inter, K, stream, false);
                ink::launch_mg_nvfp4_gate_up_swiglu(d_x, d_wg, d_sg, 0.015f, d_wu, d_su, 0.015f, d_o1, M, inter, K, stream, true);
                CHECK_CUDA(cudaStreamSynchronize(stream));
                std::vector<__nv_bfloat16> o0((size_t)M * inter), o1((size_t)M * inter);
                CHECK_CUDA(cudaMemcpy(o0.data(), d_o0, o0.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(o1.data(), d_o1, o1.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                const ErrStats e = compare_bf16(o0, o1);
                printf("[gate_up_swiglu M=%2d I=%5d K=%4d] bit_diff=%d max=%.6f nonfin=%d\n",
                       M, inter, K, e.bit_diffs, e.max_abs, e.nonfinite);
                if (e.nonfinite || e.bit_diffs != 0) ++failures;
            }
            cudaFree(d_x); cudaFree(d_o0); cudaFree(d_o1);
            cudaFree(d_wg); cudaFree(d_sg); cudaFree(d_wu); cudaFree(d_su);
        }
    }

    // =========================================================================
    // 5. lm_head_softcap_tc_coal256: target softcap (V=4100) & drafter linear (V=4096)
    // =========================================================================
    {
        struct LmCase { const char* name; int V; float mult; float cap; };
        const LmCase cases[] = {
            {"target_softcap", 4100, 0.196116f, 20.0f},
            {"df2_linear", 4096, 1.0f, 0.0f},
        };
        const int K = 6656;
        for (const auto& c : cases) {
            std::vector<__nv_bfloat16> h_x(16u * (size_t)K);
            fill_random_bf16(h_x, 5001u + (uint32_t)c.V, 0.25f);
            std::vector<uint8_t> h_fp4((size_t)c.V * (K / 2)), h_sc((size_t)c.V * (K / 16));
            fill_nvfp4_weights(h_fp4, h_sc, 5002u + (uint32_t)c.V);

            __nv_bfloat16* d_x = nullptr;
            uint8_t *d_fp4 = nullptr, *d_sc = nullptr;
            float *d_l0 = nullptr, *d_l1 = nullptr;
            CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_fp4, h_fp4.size()));
            CHECK_CUDA(cudaMalloc(&d_sc, h_sc.size()));
            CHECK_CUDA(cudaMalloc(&d_l0, 16u * (size_t)c.V * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_l1, 16u * (size_t)c.V * sizeof(float)));
            CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_fp4, h_fp4.data(), h_fp4.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_sc, h_sc.data(), h_sc.size(), cudaMemcpyHostToDevice));

            for (int M : kMs) {
                ink::launch_mg_nvfp4_lm_head_softcap(d_x, d_fp4, d_sc, 0.02f, c.mult, c.cap, d_l0, M, c.V, K, stream, false);
                ink::launch_mg_nvfp4_lm_head_softcap(d_x, d_fp4, d_sc, 0.02f, c.mult, c.cap, d_l1, M, c.V, K, stream, true);
                CHECK_CUDA(cudaStreamSynchronize(stream));
                std::vector<float> l0((size_t)M * c.V), l1((size_t)M * c.V);
                CHECK_CUDA(cudaMemcpy(l0.data(), d_l0, l0.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(l1.data(), d_l1, l1.size() * sizeof(float), cudaMemcpyDeviceToHost));
                const ErrStats e = compare_f32(l0, l1);
                printf("[lm_head %-14s M=%2d V=%4d K=%4d] bit_diff=%d max=%.6f nonfin=%d\n",
                       c.name, M, c.V, K, e.bit_diffs, e.max_abs, e.nonfinite);
                if (e.nonfinite || e.bit_diffs != 0) ++failures;
            }
            cudaFree(d_x); cudaFree(d_fp4); cudaFree(d_sc); cudaFree(d_l0); cudaFree(d_l1);
        }
    }

    cudaFree(d_sk);
    cudaStreamDestroy(stream);
    if (failures == 0) {
        printf("\nPASS: test_muse_glimmer_coal256_pipe (all bit-exact pipe + SK4 parity checks passed)\n");
        return 0;
    }
    fprintf(stderr, "\nFAIL: test_muse_glimmer_coal256_pipe (%d failures)\n", failures);
    return 1;
}
