// Exact bitwise test & mirrored ABBA CUDA Graph microbench for 2-kernel parallel T=1 argmax:
//   Compares ink::launch_mg_argmax_f32_t1_par2 (256 CTAs + 1 merge CTA, lowest-ID tie-break,
//   d_logits preserved) against production ink::launch_mg_argmax_f32 across:
//     1. V = 202048 (Muse-Glimmer) + odd/small/boundary sizes {1, 2, 31, 32, 255, 256, 257,
//        65535, 65536, 65537, 202047, 202048, 202049}.
//     2. All edge cases (Eager & CUDA Graph): ties across CTAs, +0.0f/-0.0f ties, NaN at 0 /
//        everywhere / mixed, +inf/-inf ties, all -FLT_MAX, tail-only winner V-1, and
//        byte-for-byte d_logits immutability check.
//     3. Mirrored ABBA CUDA Graph timing (Warm-L2 & Cold-L2 with 160 MiB flush outside event).

#include "models/muse_glimmer/cuda/kernels.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#define CHECK_CUDA(call)                                                               \
    do {                                                                               \
        cudaError_t _e = (call);                                                       \
        if (_e != cudaSuccess) {                                                       \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,           \
                    cudaGetErrorString(_e));                                           \
            std::exit(2);                                                              \
        }                                                                              \
    } while (0)

namespace {

__global__ void flush_l2_kernel(uint32_t* buf, size_t n, uint32_t seed) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        buf[i] = (uint32_t)i ^ seed;
    }
}

struct XorShift64 {
    uint64_t s;
    explicit XorShift64(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next() {
        uint64_t x = s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        return s = x;
    }
    float uniform(float lo, float hi) {
        double u = (double)(next() >> 11) * (1.0 / (double)(1ULL << 53));
        return (float)(lo + (hi - lo) * u);
    }
};

double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    printf("=== Muse-Glimmer T=1 2-Kernel Parallel Argmax Exactness & Timing ===\n");
    printf("Device: %s (sm_%d%d, SMs=%d, L2=%.1f MiB)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           (double)prop.l2CacheSize / (1024.0 * 1024.0));

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));

    const int kProdV = 202048;
    const int kMaxV = 202049;

    float* d_logits = nullptr;
    float* d_part_v = nullptr;
    int32_t* d_part_i = nullptr;
    int32_t* d_out_ref = nullptr;
    int32_t* d_out_par = nullptr;
    CHECK_CUDA(cudaMalloc(&d_logits, (size_t)kMaxV * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_part_v, 256u * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_part_i, 256u * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_out_ref, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_out_par, sizeof(int32_t)));

    int failures = 0;

    auto verify_case = [&](const char* name, const std::vector<float>& h_in,
                           cudaGraphExec_t g_ref, cudaGraphExec_t g_par,
                           bool check_immutability) {
        const int V = (int)h_in.size();
        CHECK_CUDA(cudaMemcpy(d_logits, h_in.data(), (size_t)V * sizeof(float), cudaMemcpyHostToDevice));

        int32_t sentinel = -777;
        CHECK_CUDA(cudaMemcpy(d_out_ref, &sentinel, sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_out_par, &sentinel, sizeof(int32_t), cudaMemcpyHostToDevice));

        // Eager
        ink::launch_mg_argmax_f32(d_logits, 1, V, d_out_ref, stream);
        ink::launch_mg_argmax_f32_t1_par2(d_logits, V, d_part_v, d_part_i, d_out_par, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        int32_t id_ref = -1, id_par = -1;
        CHECK_CUDA(cudaMemcpy(&id_ref, d_out_ref, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&id_par, d_out_par, sizeof(int32_t), cudaMemcpyDeviceToHost));

        auto unchanged = [&]() {
            if (!check_immutability) return true;
            std::vector<float> h_after((size_t)V);
            CHECK_CUDA(cudaMemcpy(h_after.data(), d_logits, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost));
            return (std::memcmp(h_in.data(), h_after.data(), (size_t)V * sizeof(float)) == 0);
        };
        bool immut_ok = unchanged();

        int32_t gid_ref = id_ref, gid_par = id_par;
        bool graph_ok = true;
        if (g_ref && g_par) {
            CHECK_CUDA(cudaMemcpy(d_out_ref, &sentinel, sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_out_par, &sentinel, sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaGraphLaunch(g_ref, stream));
            CHECK_CUDA(cudaGraphLaunch(g_par, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaMemcpy(&gid_ref, d_out_ref, sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(&gid_par, d_out_par, sizeof(int32_t), cudaMemcpyDeviceToHost));
            immut_ok = unchanged() && immut_ok;
            graph_ok = (gid_ref == id_ref && gid_par == id_ref);
        }

        const bool ok = (id_ref == id_par) && immut_ok && graph_ok;
        if (!ok) ++failures;
        printf("  %-26s V=%6d: ref=%6d par=%6d graph=%6d immut=%d -> %s\n",
               name, V, id_ref, id_par, gid_par, (int)immut_ok, ok ? "PASS" : "FAIL");
    };

    // Capture CUDA Graphs ONCE for V = 202048
    cudaGraphExec_t g_ref = nullptr, g_par = nullptr;
    {
        cudaGraph_t g = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        ink::launch_mg_argmax_f32(d_logits, 1, kProdV, d_out_ref, stream);
        CHECK_CUDA(cudaStreamEndCapture(stream, &g));
        CHECK_CUDA(cudaGraphInstantiate(&g_ref, g, nullptr, nullptr, 0));
        CHECK_CUDA(cudaGraphDestroy(g));

        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        ink::launch_mg_argmax_f32_t1_par2(d_logits, kProdV, d_part_v, d_part_i, d_out_par, stream);
        CHECK_CUDA(cudaStreamEndCapture(stream, &g));
        CHECK_CUDA(cudaGraphInstantiate(&g_par, g, nullptr, nullptr, 0));
        CHECK_CUDA(cudaGraphDestroy(g));
    }

    printf("\n[1] V=202048 Edge Cases (Eager + CUDA Graph + d_logits immutability):\n");
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    // 1. Random normal
    {
        std::vector<float> v((size_t)kProdV);
        XorShift64 rng(101);
        for (float& x : v) x = rng.uniform(-10.0f, 10.0f);
        verify_case("random_normal", v, g_ref, g_par, true);
    }
    // 2. Exact tie across CTAs -> lowest ID (17)
    {
        std::vector<float> v((size_t)kProdV, -1.0f);
        v[17] = 7.5f;
        v[65536 + 17] = 7.5f;
        v[131072 + 17] = 7.5f;
        v[kProdV - 1] = 7.5f;
        verify_case("tie_across_ctas", v, g_ref, g_par, true);
    }
    // 3. All +0.0f -> 0
    {
        std::vector<float> v((size_t)kProdV, 0.0f);
        verify_case("all_pos_zero", v, g_ref, g_par, false);
    }
    // 4. -0.0f at 500 vs +0.0f at 150000 -> 500
    {
        std::vector<float> v((size_t)kProdV, -1.0f);
        v[500] = -0.0f;
        v[150000] = +0.0f;
        verify_case("tie_neg0_before_pos0", v, g_ref, g_par, true);
    }
    // 5. +0.0f at 500 vs -0.0f at 150000 -> 500
    {
        std::vector<float> v((size_t)kProdV, -1.0f);
        v[500] = +0.0f;
        v[150000] = -0.0f;
        verify_case("tie_pos0_before_neg0", v, g_ref, g_par, true);
    }
    // 6. All -FLT_MAX -> 0
    {
        std::vector<float> v((size_t)kProdV, -FLT_MAX);
        verify_case("all_neg_flt_max", v, g_ref, g_par, false);
    }
    // 7. All -inf -> 0
    {
        std::vector<float> v((size_t)kProdV, ninf);
        verify_case("all_neg_inf", v, g_ref, g_par, false);
    }
    // 8. +inf tie across CTAs -> lowest ID (70000)
    {
        std::vector<float> v((size_t)kProdV, 1.0f);
        v[70000] = pinf;
        v[190000] = pinf;
        verify_case("pos_inf_tie", v, g_ref, g_par, true);
    }
    // 9. NaN at 0 with finite tail winner
    {
        std::vector<float> v((size_t)kProdV, -5.0f);
        v[0] = qnan;
        v[kProdV - 1] = -2.0f;
        verify_case("nan_at_0_tail_winner", v, g_ref, g_par, true);
    }
    // 10. NaN everywhere except V-1
    {
        std::vector<float> v((size_t)kProdV, qnan);
        v[kProdV - 1] = -100.0f;
        verify_case("nan_except_tail", v, g_ref, g_par, true);
    }
    // 11. All NaN -> 0
    {
        std::vector<float> v((size_t)kProdV, qnan);
        verify_case("all_nan", v, g_ref, g_par, false);
    }
    // 12. Mixed NaN, -inf, +inf tie
    {
        std::vector<float> v((size_t)kProdV, ninf);
        v[0] = qnan;
        v[12345] = pinf;
        v[200000] = pinf;
        v[202047] = qnan;
        verify_case("mixed_nan_ninf_pinf", v, g_ref, g_par, true);
    }
    // 13. Tail-only winner at V-1
    {
        std::vector<float> v((size_t)kProdV);
        XorShift64 rng(202);
        for (float& x : v) x = rng.uniform(-5.0f, 5.0f);
        v[kProdV - 1] = 20.0f;
        verify_case("tail_only_winner", v, g_ref, g_par, true);
    }

    printf("\n[2] Tail / Boundary Sizes (Eager):\n");
    const int sizes[] = {1, 2, 31, 32, 255, 256, 257, 65535, 65536, 65537, 202047, 202048, 202049};
    for (int sz : sizes) {
        std::vector<float> v((size_t)sz);
        XorShift64 rng((uint64_t)(300 + sz));
        for (float& x : v) x = rng.uniform(-10.0f, 10.0f);
        if (sz > 1) v[(size_t)(sz - 1)] = 15.0f;  // force tail winner
        if (sz > 10) v[3] = 15.0f;                // force tie with tail -> 3
        char label[32];
        snprintf(label, sizeof(label), "size_V_%d", sz);
        verify_case(label, v, nullptr, nullptr, false);
    }

    // -----------------------------------------------------------------------
    // [3] Mirrored ABBA CUDA Graph Timing (V=202048, Warm-L2 & Cold-L2)
    // -----------------------------------------------------------------------
    printf("\n[3] Mirrored ABBA CUDA Graph Timing (V=202048):\n");
    std::vector<float> h_bench((size_t)kProdV);
    XorShift64 rng(999);
    for (float& x : h_bench) x = rng.uniform(-10.0f, 10.0f);
    CHECK_CUDA(cudaMemcpy(d_logits, h_bench.data(), (size_t)kProdV * sizeof(float), cudaMemcpyHostToDevice));

    const size_t flush_elems = (160u * 1024u * 1024u) / sizeof(uint32_t);
    uint32_t* d_flush = nullptr;
    CHECK_CUDA(cudaMalloc(&d_flush, flush_elems * sizeof(uint32_t)));

    cudaEvent_t ev_s = nullptr, ev_e = nullptr;
    CHECK_CUDA(cudaEventCreate(&ev_s));
    CHECK_CUDA(cudaEventCreate(&ev_e));

    const int order[4] = {0, 1, 1, 0};
    for (int mode = 0; mode < 2; ++mode) {
        const bool cold = (mode == 1);
        const int inner_iters = cold ? 1 : 50;
        const int rounds = cold ? 20 : 12;

        cudaGraphExec_t ex[2] = {};
        for (int a = 0; a < 2; ++a) {
            cudaGraph_t g = nullptr;
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            for (int it = 0; it < inner_iters; ++it) {
                if (a == 0) ink::launch_mg_argmax_f32(d_logits, 1, kProdV, d_out_ref, stream);
                else ink::launch_mg_argmax_f32_t1_par2(d_logits, kProdV, d_part_v, d_part_i, d_out_par, stream);
            }
            CHECK_CUDA(cudaStreamEndCapture(stream, &g));
            CHECK_CUDA(cudaGraphInstantiate(&ex[a], g, nullptr, nullptr, 0));
            CHECK_CUDA(cudaGraphDestroy(g));
        }

        CHECK_CUDA(cudaGraphLaunch(ex[0], stream));
        CHECK_CUDA(cudaGraphLaunch(ex[1], stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::vector<double> samples[2];
        for (int r = 0; r < rounds; ++r) {
            for (int oi = 0; oi < 4; ++oi) {
                const int a = order[oi];
                if (cold) {
                    flush_l2_kernel<<<256, 256, 0, stream>>>(d_flush, flush_elems, (uint32_t)(r * 13 + oi));
                }
                CHECK_CUDA(cudaEventRecord(ev_s, stream));
                CHECK_CUDA(cudaGraphLaunch(ex[a], stream));
                CHECK_CUDA(cudaEventRecord(ev_e, stream));
                CHECK_CUDA(cudaEventSynchronize(ev_e));
                float ms = 0.0f;
                CHECK_CUDA(cudaEventElapsedTime(&ms, ev_s, ev_e));
                samples[a].push_back((double)ms * 1000.0 / (double)inner_iters);
            }
        }
        const double us_ref = median_of(samples[0]);
        const double us_par = median_of(samples[1]);
        printf("  %-4s-L2: orig=%7.2f us  par2=%7.2f us  delta=%+7.2f us  speedup=%.2fx\n",
               cold ? "COLD" : "WARM", us_ref, us_par, us_par - us_ref, us_ref / us_par);

        CHECK_CUDA(cudaGraphExecDestroy(ex[0]));
        CHECK_CUDA(cudaGraphExecDestroy(ex[1]));
    }

    CHECK_CUDA(cudaGraphExecDestroy(g_ref));
    CHECK_CUDA(cudaGraphExecDestroy(g_par));
    CHECK_CUDA(cudaEventDestroy(ev_s));
    CHECK_CUDA(cudaEventDestroy(ev_e));
    CHECK_CUDA(cudaFree(d_flush));
    CHECK_CUDA(cudaFree(d_logits));
    CHECK_CUDA(cudaFree(d_part_v));
    CHECK_CUDA(cudaFree(d_part_i));
    CHECK_CUDA(cudaFree(d_out_ref));
    CHECK_CUDA(cudaFree(d_out_par));
    CHECK_CUDA(cudaStreamDestroy(stream));

    printf("\nRESULT: %s (failures=%d)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
