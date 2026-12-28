// Prefill stage breakdown + 0-ULP parity & ABBA timing for bank-conflict-free ldmatrix
// prefill attention (legacy vs default fast BK=16) on Muse-Glimmer-1.5-30B-NVFP4.

#include "models/muse_glimmer/cuda/model.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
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

struct LogitCmp {
    int nonfin = 0;
    size_t bit_diff = 0;
    int top1_a = -1;
    int top1_b = -1;
    double max_abs = 0.0;
    double kl = 0.0;
    double l1 = 0.0;
};

LogitCmp compare_logits(const float* a, const float* b, size_t V) {
    LogitCmp r{};
    float max_a = -1e30f, max_b = -1e30f;
    for (size_t i = 0; i < V; ++i) {
        const float va = a[i], vb = b[i];
        if (!std::isfinite(va) || !std::isfinite(vb)) { ++r.nonfin; continue; }
        uint32_t ba = 0, bb = 0;
        std::memcpy(&ba, &va, 4);
        std::memcpy(&bb, &vb, 4);
        if (ba != bb) ++r.bit_diff;
        if (va > max_a) { max_a = va; r.top1_a = (int)i; }
        if (vb > max_b) { max_b = vb; r.top1_b = (int)i; }
        r.max_abs = std::max(r.max_abs, std::abs((double)vb - (double)va));
    }
    if (r.nonfin > 0 || r.bit_diff == 0) return r;
    double sa = 0.0, sb = 0.0;
    for (size_t i = 0; i < V; ++i) {
        sa += std::exp((double)a[i] - (double)max_a);
        sb += std::exp((double)b[i] - (double)max_b);
    }
    const double lza = (double)max_a + std::log(sa);
    const double lzb = (double)max_b + std::log(sb);
    for (size_t i = 0; i < V; ++i) {
        const double lp = (double)a[i] - lza;
        const double lq = (double)b[i] - lzb;
        const double pa = std::exp(lp);
        const double pb = std::exp(lq);
        r.l1 += std::abs(pa - pb);
        if (pa > 1e-12) r.kl += pa * (lp - lq);
    }
    return r;
}

double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t m = v.size() / 2;
    return (v.size() & 1u) ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

} // namespace

int main(int argc, char** argv) {
    std::string model_dir = "/mnt/models/Muse-Glimmer-1.5-30B-NVFP4";
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--model" && i + 1 < argc) model_dir = argv[++i];
        else if (argv[i][0] != '-') model_dir = argv[i];
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        fprintf(stderr, "No CUDA GPU available.\n");
        return 2;
    }

    auto model = std::make_unique<ink::MuseGlimmerModel>();
    model->load(model_dir, 8192, 4096, 2);

    const size_t V = (size_t)model->cfg.vocab_size;
    std::vector<int32_t> prompt(4100);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = 100 + (int32_t)((i * 7919 + 137) % 30000);

    printf("\n=== 1. Prefill Stage Breakdown (Legacy vs Default Fast BK16) ===\n");
    for (int T : {2048, 4096}) {
        for (bool leg : {true, false}) {
            model->prefill_attn_legacy = leg;
            model->profile_stages = true;
            model->reset_cache(0);
            (void)model->forward_and_greedy(prompt.data(), T, 0, 0);
            model->prof = {};
            model->reset_cache(0);
            (void)model->forward_and_greedy(prompt.data(), T, 0, 0);
            const auto& p = model->prof;
            const double tot = p.embed_ms + p.qkvg_ms + p.attn_ms + p.oproj_ms + p.mlp_gu_ms + p.mlp_dn_ms + p.norm_ms + p.lm_head_ms;
            printf("T=%4d %-6s | sum=%6.2f ms (%6.0f tok/s) | attn=%5.2f qkvg=%5.2f o=%5.2f mlp_gu=%5.2f mlp_dn=%5.2f norm=%4.2f lm=%4.2f\n",
                   T, leg ? "legacy" : "fast", tot, (double)T / (tot / 1000.0),
                   p.attn_ms, p.qkvg_ms, p.oproj_ms, p.mlp_gu_ms, p.mlp_dn_ms, p.norm_ms, p.lm_head_ms);
        }
    }
    model->profile_stages = false;

    printf("\n=== 2. Prefill 0-ULP Parity + ABBA Timing (Legacy -> Default Fast BK16) ===\n");
    int failures = 0;
    for (int T : {2048, 4096}) {
        std::vector<float> ref_pf, ref_t1, cand_pf, cand_t1;
        model->prefill_attn_legacy = true;
        model->reset_cache(0);
        model->forward_logits(prompt.data(), T, 0, ref_pf, 0);
        model->forward_logits(prompt.data() + T, 1, T, ref_t1, 0);

        model->prefill_attn_legacy = false;
        model->reset_cache(0);
        model->forward_logits(prompt.data(), T, 0, cand_pf, 0);
        model->forward_logits(prompt.data() + T, 1, T, cand_t1, 0);

        const auto cpf = compare_logits(ref_pf.data(), cand_pf.data(), V);
        const auto ct1 = compare_logits(ref_t1.data(), cand_t1.data(), V);

        auto run_arm = [&](bool leg) -> double {
            model->prefill_attn_legacy = leg;
            CHECK_CUDA(cudaStreamSynchronize(model->stream));
            const auto t0 = std::chrono::steady_clock::now();
            (void)model->forward_and_greedy(prompt.data(), T, 0, 0);
            CHECK_CUDA(cudaStreamSynchronize(model->stream));
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count();
        };
        (void)run_arm(true);
        (void)run_arm(false);
        std::vector<double> t_base, t_cand;
        const int order[4] = {0, 1, 1, 0};
        for (int rep = 0; rep < 3; ++rep) {
            for (int arm : order) {
                if (arm == 0) t_base.push_back(run_arm(true));
                else t_cand.push_back(run_arm(false));
            }
        }
        const double ms_base = median_of(t_base);
        const double ms_cand = median_of(t_cand);
        const bool ok = (cpf.nonfin == 0 && ct1.nonfin == 0 &&
                         cpf.bit_diff == 0 && ct1.bit_diff == 0);
        if (!ok) ++failures;
        printf("T=%4d legacy->fast | %6.2f -> %6.2f ms (%6.0f -> %6.0f tok/s, %.3fx) | "
               "pf_bdiff=%zu t1_bdiff=%zu pf_kl=%.6f t1_kl=%.6f -> %s\n",
               T, ms_base, ms_cand,
               (double)T / (ms_base / 1000.0), (double)T / (ms_cand / 1000.0), ms_base / ms_cand,
               cpf.bit_diff, ct1.bit_diff, cpf.kl, ct1.kl, ok ? "PASS" : "FAIL");
    }

    model.reset();
    CHECK_CUDA(cudaDeviceSynchronize());
    return failures == 0 ? 0 : 1;
}
