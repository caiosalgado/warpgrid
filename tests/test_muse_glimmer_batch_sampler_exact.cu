#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include "models/muse_glimmer/cuda/kernels.cuh"
#include "sampling.hpp"

#define CHECK_CUDA(expr)                                                               \
    do {                                                                               \
        cudaError_t _e = (expr);                                                       \
        if (_e != cudaSuccess) {                                                       \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,              \
                    cudaGetErrorString(_e));                                           \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

namespace {

int32_t cpu_reference_sample(
    const float* row, int V, const ink::MgSampleRowParams& rp,
    const std::vector<std::pair<int32_t, float>>* dp) {
    auto dist = ink::build_filtered_distribution(
        row, V, rp.temp, rp.top_p, 0.0f, rp.bias_tok, rp.bias_val, rp.top_k, rp.min_p, dp);
    if (dist.empty()) return 0;
    int32_t out_tok = dist.back().second;
    double acc = 0.0;
    for (const auto& kv : dist) {
        acc += kv.first;
        if (rp.uniform_u < acc) {
            out_tok = kv.second;
            break;
        }
    }
    return out_tok;
}

struct CaseSpec {
    const char* name;
    ink::MgSampleRowParams rp;
    std::vector<float> logits;
    std::vector<std::pair<int32_t, float>> dry;
    bool expect_no_fallback;
};

}  // namespace

int main() {
    constexpr int V = 202048;
    std::mt19937 gen(20261228u);
    std::uniform_real_distribution<double> udist(0.0, 1.0);

    std::vector<CaseSpec> cases;

    // 1. Muse default (temp=1.0, top_p=0.95, top_k=64, min_p=0.0): ultra-spiky (n_cand < 64)
    // Previously caused ~100% CPU fallback! Must have 0% fallback now.
    for (int active : {1, 2, 5, 16, 63}) {
        CaseSpec c{};
        static char names[5][64];
        static int idx = 0;
        snprintf(names[idx], sizeof(names[idx]), "muse_default_spiky_n%d", active);
        c.name = names[idx++];
        c.rp = {1.0f, 0.95f, 0.0f, 64, -1, 0.0f, udist(gen), 0, 0};
        c.logits.assign(V, -24.0f);
        for (int i = 0; i < V; ++i) {
            c.logits[i] = -14.0f - 0.0001f * (float)(i % 10000);
        }
        for (int j = 0; j < active; ++j) {
            const int id = (j * 2971 + 42) % V;
            c.logits[id] = 6.0f - 0.35f * (float)j;
        }
        c.expect_no_fallback = true;
        cases.push_back(std::move(c));
    }

    // 2. Muse default: medium (n_cand ~ 200) -> fast pass2 hit
    {
        CaseSpec c{};
        c.name = "muse_default_medium_n200";
        c.rp = {1.0f, 0.95f, 0.0f, 64, -1, 0.0f, udist(gen), 0, 0};
        c.logits.assign(V, -20.0f);
        for (int j = 0; j < 200; ++j) {
            c.logits[(j * 997 + 7) % V] = 4.0f - 0.03f * (float)j;
        }
        c.expect_no_fallback = true;
        cases.push_back(std::move(c));
    }

    // 3. Muse default: flat/high-entropy (n_cand = 5000 and 50000 > kMaxCand=1024) -> radix exact hit
    for (int flat_n : {5000, 50000}) {
        CaseSpec c{};
        c.name = (flat_n == 5000) ? "muse_default_flat_5k" : "muse_default_flat_50k";
        c.rp = {1.0f, 0.95f, 0.0f, 64, -1, 0.0f, udist(gen), 0, 0};
        std::normal_distribution<float> nd(0.0f, 2.0f);
        c.logits.resize(V);
        for (int i = 0; i < V; ++i) c.logits[i] = -18.0f;
        for (int i = 0; i < flat_n; ++i) {
            c.logits[(i * 3 + 11) % V] = 1.0f + 0.5f * nd(gen);
        }
        c.expect_no_fallback = true;
        cases.push_back(std::move(c));
    }

    // 4. Muse default with DRY penalties + thinking bias + -0.0f boundary
    {
        CaseSpec c{};
        c.name = "muse_default_dry_bias_negzero";
        c.rp = {1.0f, 0.95f, 0.0f, 64, 12345, 3.5f, udist(gen), 0, 0};
        c.logits.assign(V, -16.0f);
        for (int j = 0; j < 100; ++j) {
            c.logits[j * 17] = (j == 63) ? -0.0f : (2.0f - 0.04f * (float)j);
        }
        c.logits[12345] = -0.5f;  // becomes +3.0f with bias
        c.dry = {{0, 1.5f}, {17, 2.2f}, {34, 0.8f}};
        c.expect_no_fallback = true;
        cases.push_back(std::move(c));
    }

    // 5. top_k=0, top_p=0.95, min_p=0.0: medium and wide (n_cand > 1024, exercises log-bucket top-P)
    {
        CaseSpec c{};
        c.name = "topp_only_wide_3000";
        c.rp = {1.0f, 0.95f, 0.0f, 0, -1, 0.0f, udist(gen), 0, 0};
        c.logits.assign(V, -20.0f);
        // 3000 tokens with w >= 1e-4, but nucleus top_p=0.95 sits in the top ~200 tokens.
        for (int j = 0; j < 3000; ++j) {
            const float v = (j < 200) ? (5.0f - 0.015f * (float)j) : (-2.5f - 0.0005f * (float)j);
            c.logits[(j * 61 + 5) % V] = v;
        }
        c.expect_no_fallback = true;
        cases.push_back(std::move(c));
    }

    // 6. top_k=64 + min_p=0.05 (spiky and flat > 1024)
    {
        CaseSpec c{};
        c.name = "topk64_minp005_flat";
        c.rp = {1.0f, 0.95f, 0.05f, 64, -1, 0.0f, udist(gen), 0, 0};
        c.logits.assign(V, -12.0f);
        for (int j = 0; j < 3000; ++j) {
            c.logits[(j * 37 + 3) % V] = 2.0f - 0.0008f * (float)j;
        }
        c.expect_no_fallback = true;
        cases.push_back(std::move(c));
    }

    // 7. Grammar -inf masks (1, 16, 63, 64, 65, 200 valid tokens) with Muse default
    for (int vc : {1, 16, 63, 64, 65, 200}) {
        CaseSpec c{};
        static char gnames[6][64];
        static int gidx = 0;
        snprintf(gnames[gidx], sizeof(gnames[gidx]), "grammar_mask_vc%d", vc);
        c.name = gnames[gidx++];
        c.rp = {1.0f, 0.95f, 0.0f, 64, -1, 0.0f, udist(gen), 0, 0};
        c.logits.assign(V, -std::numeric_limits<float>::infinity());
        for (int j = 0; j < vc; ++j) {
            c.logits[(j * 197 + 13) % V] = 2.0f - 0.05f * (float)j;
        }
        c.expect_no_fallback = true;
        cases.push_back(std::move(c));
    }

    // 8. Adversarial counterexamples: must NEVER produce a wrong token (fallback -1 is allowed & verified).
    {
        // FP32 shift collapse
        CaseSpec c{};
        c.name = "adv_fp32_shift_collapse";
        c.rp = {1.0f, 0.95f, 0.0f, 64, -1, 0.0f, 0.5, 0, 0};
        c.logits.assign(V, -18.0f);
        c.logits[0] = 1.0f;
        for (int i = 1; i <= 64; ++i) c.logits[i] = (float)i * 1e-10f;
        c.expect_no_fallback = false;
        cases.push_back(std::move(c));
    }
    {
        // Double exp collapse near 0
        CaseSpec c{};
        c.name = "adv_double_exp_collapse";
        c.rp = {1.0f, 0.95f, 0.0f, 64, -1, 0.0f, 0.5, 0, 0};
        c.logits.assign(V, -18.0f);
        c.logits[0] = 0.0f;
        for (int i = 1; i <= 64; ++i) c.logits[i] = (float)(i - 65) * 1e-19f;
        c.expect_no_fallback = false;
        cases.push_back(std::move(c));
    }
    {
        // >1024 exact float ties at the 64th rank
        CaseSpec c{};
        c.name = "adv_exact_ties_2000";
        c.rp = {1.0f, 0.95f, 0.0f, 64, -1, 0.0f, 0.5, 0, 0};
        c.logits.assign(V, -18.0f);
        for (int i = 0; i < 10; ++i) c.logits[i] = 5.0f - 0.1f * (float)i;
        for (int i = 10; i < 2010; ++i) c.logits[i] = 1.0f;
        c.expect_no_fallback = false;
        cases.push_back(std::move(c));
    }
    {
        // NaN and +inf guards
        CaseSpec c{};
        c.name = "adv_nan_tail";
        c.rp = {1.0f, 0.95f, 0.0f, 64, -1, 0.0f, 0.5, 0, 0};
        c.logits.assign(V, -5.0f);
        c.logits[0] = 2.0f;
        c.logits[123456] = std::numeric_limits<float>::quiet_NaN();
        c.expect_no_fallback = false;
        cases.push_back(std::move(c));
    }
    {
        CaseSpec c{};
        c.name = "adv_all_neginf";
        c.rp = {1.0f, 0.95f, 0.0f, 64, -1, 0.0f, 0.5, 0, 0};
        c.logits.assign(V, -std::numeric_limits<float>::infinity());
        c.expect_no_fallback = false;
        cases.push_back(std::move(c));
    }

    // With exactly K positive weights the host sums by token ID before sorting.
    // Adding the two unit weights first would drop all 62 tiny contributions.
    const int id_sum_case = static_cast<int>(cases.size());
    for (int k : {64, 65}) {
        CaseSpec c{};
        c.name = k == 64 ? "nucleus_positive_eq_k" : "nucleus_positive_lt_k";
        c.rp = {1.0f, 0.5f, 0.0f, k, -1, 0.0f, 0.75, 0, 0};
        c.logits.assign(V, -std::numeric_limits<float>::infinity());
        std::fill_n(c.logits.begin(), 62, -37.0f);
        c.logits[62] = c.logits[63] = 0.0f;
        c.expect_no_fallback = true;
        cases.push_back(std::move(c));
    }
    // Warp zero has no collected candidates, while warp one has the maximum.
    // The second reduction must not overwrite the first one's shared result.
    {
        CaseSpec c{};
        c.name = "nucleus_cross_warp_scratch";
        c.rp = {1.0f, 0.99f, 0.0f, 0, -1, 0.0f, 0.0, 0, 0};
        c.logits.assign(V, -std::numeric_limits<float>::infinity());
        std::fill_n(c.logits.begin(), 1025, -10.0f);
        c.logits[32] = 0.0f;
        c.expect_no_fallback = false;  // tied bucket over capacity
        cases.push_back(std::move(c));
    }

    // A warp-local sum can retain sub-ULP terms that vanish in ID order.
    const int sparse_case = static_cast<int>(cases.size());
    for (float top_p : {0.5f, 1.0f}) {
        CaseSpec c{};
        c.name = top_p == 1.0f ? "sparse_cdf_boundary" : "sparse_top_p_boundary";
        c.rp = {1.0f, top_p, 0.0f, 0, -1, 0.0f, 0.0, 0, 0};
        c.logits.assign(V, -std::numeric_limits<float>::infinity());
        c.logits[0] = c.logits[1] = 0.0f;
        for (int j = 0; j < 8; ++j) c.logits[256 + j * 1024] = -37.0f;
        c.expect_no_fallback = false;
        cases.push_back(std::move(c));
    }
    // Force radix selection (>1024 candidates) with distinct raw logits
    // but equal shifted weights at the kept/excluded boundary.
    for (bool shift : {true, false}) {
        CaseSpec c{};
        c.name = shift ? "radix_shift_tie" : "radix_exp_tie";
        c.rp = {1.0f, 0.95f, 0.0f, 64, -1, 0.0f, 0.5, 0, 0};
        c.logits.assign(V, -std::numeric_limits<float>::infinity());
        c.logits[0] = shift ? 1.0f : 0.0f;
        for (int j = 1; j <= 2048; ++j)
            c.logits[j] = shift ? j * 1e-12f : (j - 2049) * 1e-20f;
        c.expect_no_fallback = false;
        cases.push_back(std::move(c));
    }

    // The CPU stores each normalized double before the CDF addition.
    const int rounded_case = static_cast<int>(cases.size());
    {
        CaseSpec c{};
        c.name = "normalized_product_rounding";
        c.rp = {1.0f, 0.95f, 0.0f, 64, -1, 0.0f, 0.0, 0, 0};
        c.logits.assign(V, -std::numeric_limits<float>::infinity());
        c.logits[0] = 0.0f;
        c.logits[1] = c.logits[2] = -0x1p-30f;
        c.expect_no_fallback = true;
        cases.push_back(std::move(c));
    }
    {
        CaseSpec c{};
        c.name = "negative_bias_raw_max";
        c.rp = {1.0f, 0.95f, 0.0f, 64, 0, -2.0f, 0.0, 0, 0};
        c.logits.assign(V, -std::numeric_limits<float>::infinity());
        c.logits[0] = 1.0f;
        c.logits[1] = 0.0f;
        c.logits[2] = 1e-9f;
        c.expect_no_fallback = false;
        cases.push_back(std::move(c));
    }

    {
        CaseSpec c{};
        c.name = "min_p_more_than_k";
        c.rp = {1.0f, 1.0f, 0.05f, 64, -1, 0.0f, 0.0, 0, 0};
        c.logits.assign(V, -20.0f);
        std::fill_n(c.logits.begin(), 100, 0.0f);
        c.expect_no_fallback = true;
        cases.push_back(std::move(c));
    }
    {
        CaseSpec c{};
        c.name = "subnormal_temperature_with_bias";
        c.rp = {1e-40f, 0.95f, 0.0f, 64, 1, 2.0f, 0.0, 0, 0};
        c.logits.assign(V, -std::numeric_limits<float>::infinity());
        c.logits[0] = 1.0f;
        c.logits[1] = 0.0f;
        c.expect_no_fallback = false;
        cases.push_back(std::move(c));
    }

    const int B = (int)cases.size();
    std::vector<float> h_logits((size_t)B * (size_t)V);
    std::vector<ink::MgSampleRowParams> h_params(B);
    std::vector<int32_t> h_dry_toks;
    std::vector<float> h_dry_vals;

    for (int b = 0; b < B; ++b) {
        std::copy(cases[b].logits.begin(), cases[b].logits.end(), h_logits.begin() + (size_t)b * (size_t)V);
        h_params[b] = cases[b].rp;
        h_params[b].dry_offset = (int32_t)h_dry_toks.size();
        h_params[b].dry_count = (int32_t)cases[b].dry.size();
        for (const auto& kv : cases[b].dry) {
            h_dry_toks.push_back(kv.first);
            h_dry_vals.push_back(kv.second);
        }
    }

    float* d_logits = nullptr;
    ink::MgSampleRowParams* d_params = nullptr;
    int32_t* d_dry_toks = nullptr;
    float* d_dry_vals = nullptr;
    int32_t* d_out_ids = nullptr;
    CHECK_CUDA(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_params, h_params.size() * sizeof(ink::MgSampleRowParams)));
    CHECK_CUDA(cudaMalloc(&d_dry_toks, std::max<size_t>(1, h_dry_toks.size()) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_dry_vals, std::max<size_t>(1, h_dry_vals.size()) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_ids, (size_t)B * sizeof(int32_t)));

    CHECK_CUDA(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    if (!h_dry_toks.empty()) {
        CHECK_CUDA(cudaMemcpy(d_dry_toks, h_dry_toks.data(), h_dry_toks.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_dry_vals, h_dry_vals.data(), h_dry_vals.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    // Verify 16 independent uniform draws per row to stress CDF boundaries!
    // Check BOTH 16-CTA radix AND 192-CTA Split-V radix (when WARPGRID_MG_RADIX_SPLITV=1 or unconditionally)!
    const char* sv_env = std::getenv("WARPGRID_MG_RADIX_SPLITV");
    const bool only_splitv = (sv_env && std::atoi(sv_env) != 0);
    ink::MgSampleSplitvScratch sv_scratch{};
    sv_scratch.max_B = std::max(B, 64);
    const size_t sv_cand_elems = (size_t)sv_scratch.max_B *
                                 (size_t)ink::MgSampleSplitvScratch::kSplits *
                                 (size_t)ink::MgSampleSplitvScratch::kPerSplitK;
    CHECK_CUDA(cudaMalloc(&sv_scratch.cand_v, sv_cand_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&sv_scratch.cand_i, sv_cand_elems * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&sv_scratch.meta, (size_t)sv_scratch.max_B *
                                                (size_t)ink::MgSampleSplitvScratch::kSplits *
                                                sizeof(ink::MgSampleSplitvMeta)));

    int mismatches = 0;
    int unexpected_fallbacks = 0;
    int total_checks = 0;
    std::vector<int32_t> h_out(B);
    std::vector<int32_t> h_out_sv(B);

    for (int draw = 0; draw < 16; ++draw) {
        for (int b = 0; b < B; ++b) {
            h_params[b].uniform_u = (draw == 0) ? 0.0 : (draw == 1 ? 0.9999999 : udist(gen));
            if (draw == 2 && b == sparse_case) h_params[b].uniform_u = 0.75;
            if (draw == 2 && b == sparse_case + 1) h_params[b].uniform_u = 0.4999999999999999;
            if (draw == 2 && b >= sparse_case + 2 && b < rounded_case) h_params[b].uniform_u = 0.5;
            if (draw == 2 && b == rounded_case) h_params[b].uniform_u = 0.66666666677014697;
            if (draw == 2 && (b == id_sum_case || b == id_sum_case + 1)) {
                h_params[b].uniform_u = 0.75;
            }
        }
        CHECK_CUDA(cudaMemcpy(d_params, h_params.data(), h_params.size() * sizeof(ink::MgSampleRowParams), cudaMemcpyHostToDevice));
        if (!only_splitv) {
            ink::launch_mg_sample_f32_batch(d_logits, B, V, d_params, d_dry_toks, d_dry_vals, d_out_ids, 0, true, nullptr);
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaMemcpy(h_out.data(), d_out_ids, (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToHost));
        }
        ink::launch_mg_sample_f32_batch(d_logits, B, V, d_params, d_dry_toks, d_dry_vals, d_out_ids, 0, true, &sv_scratch);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_out_sv.data(), d_out_ids, (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToHost));

        for (int b = 0; b < B; ++b) {
            ++total_checks;
            const auto* dp = cases[b].dry.empty() ? nullptr : &cases[b].dry;
            const int32_t ref_tok = cpu_reference_sample(cases[b].logits.data(), V, h_params[b], dp);
            if (!only_splitv) {
                const int32_t gpu_tok = h_out[b];
                if (gpu_tok < 0) {
                    if (cases[b].expect_no_fallback) {
                        fprintf(stderr, "[FAIL] unexpected fallback on %s (draw=%d u=%.12f)\n",
                                cases[b].name, draw, h_params[b].uniform_u);
                        ++unexpected_fallbacks;
                    }
                } else if (gpu_tok != ref_tok) {
                    fprintf(stderr, "[FAIL] mismatch on %s (draw=%d u=%.12f): gpu=%d ref=%d\n",
                            cases[b].name, draw, h_params[b].uniform_u, gpu_tok, ref_tok);
                    ++mismatches;
                }
            }
            const int32_t sv_tok = h_out_sv[b];
            if (sv_tok < 0) {
                if (cases[b].expect_no_fallback) {
                    fprintf(stderr, "[FAIL] SPLITV unexpected fallback on %s (draw=%d u=%.12f)\n",
                            cases[b].name, draw, h_params[b].uniform_u);
                    ++unexpected_fallbacks;
                }
            } else if (sv_tok != ref_tok) {
                fprintf(stderr, "[FAIL] SPLITV mismatch on %s (draw=%d u=%.12f): sv=%d ref=%d\n",
                        cases[b].name, draw, h_params[b].uniform_u, sv_tok, ref_tok);
                ++mismatches;
            }
        }
    }

    printf("Parity checks (16-CTA + 192-CTA Split-V): %d total, %d mismatches, %d unexpected_fallbacks\n",
           total_checks, mismatches, unexpected_fallbacks);

    CHECK_CUDA(cudaFree(d_logits));
    CHECK_CUDA(cudaFree(d_params));
    CHECK_CUDA(cudaFree(d_dry_toks));
    CHECK_CUDA(cudaFree(d_dry_vals));
    CHECK_CUDA(cudaFree(d_out_ids));

    // Benchmark realistic Muse default spiky decode rows for B=16, 32, 64 vs CPU serial fallback
    for (int bench_B : {16, 32, 64}) {
        std::vector<float> blogits((size_t)bench_B * (size_t)V);
        std::vector<ink::MgSampleRowParams> bparams(bench_B);
        for (int b = 0; b < bench_B; ++b) {
            float* row = blogits.data() + (size_t)b * (size_t)V;
            for (int i = 0; i < V; ++i) row[i] = -15.0f - 0.0001f * (float)((i + b * 31) % 10000);
            const int active = 4 + (b % 20);  // realistic spiky Muse tokens (< 64)
            for (int j = 0; j < active; ++j) {
                row[(j * 2971 + b * 131 + 17) % V] = 6.0f - 0.35f * (float)j;
            }
            bparams[b] = {1.0f, 0.95f, 0.0f, 64, -1, 0.0f, udist(gen), 0, 0};
        }
        float* d_bl = nullptr;
        ink::MgSampleRowParams* d_bp = nullptr;
        int32_t* d_bo = nullptr;
        int32_t* d_dt = nullptr;
        float* d_dv = nullptr;
        CHECK_CUDA(cudaMalloc(&d_bl, blogits.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_bp, bparams.size() * sizeof(ink::MgSampleRowParams)));
        CHECK_CUDA(cudaMalloc(&d_bo, (size_t)bench_B * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_dt, sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_dv, sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_bl, blogits.data(), blogits.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_bp, bparams.data(), bparams.size() * sizeof(ink::MgSampleRowParams), cudaMemcpyHostToDevice));

        // Warmup & verify zero fallbacks
        const ink::MgSampleSplitvScratch* bench_sv = only_splitv ? &sv_scratch : nullptr;
        ink::launch_mg_sample_f32_batch(d_bl, bench_B, V, d_bp, d_dt, d_dv, d_bo, 0, true, bench_sv);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<int32_t> bout(bench_B);
        CHECK_CUDA(cudaMemcpy(bout.data(), d_bo, (size_t)bench_B * sizeof(int32_t), cudaMemcpyDeviceToHost));
        int fb = 0, incorrect = 0;
        for (int b = 0; b < bench_B; ++b) {
            if (bout[b] < 0) ++fb;
        }

        cudaEvent_t ev0, ev1;
        CHECK_CUDA(cudaEventCreate(&ev0));
        CHECK_CUDA(cudaEventCreate(&ev1));
        constexpr int kIters = 100;
        CHECK_CUDA(cudaEventRecord(ev0, 0));
        for (int it = 0; it < kIters; ++it) {
            ink::launch_mg_sample_f32_batch(d_bl, bench_B, V, d_bp, d_dt, d_dv, d_bo, 0, true, bench_sv);
        }
        CHECK_CUDA(cudaEventRecord(ev1, 0));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float gpu_ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&gpu_ms, ev0, ev1));
        const double gpu_us = (double)gpu_ms * 1000.0 / (double)kIters;

        CHECK_CUDA(cudaEventRecord(ev0, 0));
        for (int it = 0; it < kIters; ++it) {
            ink::launch_mg_sample_f32_batch(d_bl, bench_B, V, d_bp, d_dt, d_dv, d_bo, 0, true, &sv_scratch);
        }
        CHECK_CUDA(cudaEventRecord(ev1, 0));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float sv_ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&sv_ms, ev0, ev1));
        const double sv_us = (double)sv_ms * 1000.0 / (double)kIters;

        auto t0 = std::chrono::steady_clock::now();
        int32_t cpu_sink = 0;
        for (int b = 0; b < bench_B; ++b) {
            const int32_t expected = cpu_reference_sample(blogits.data() + (size_t)b * (size_t)V, V, bparams[b], nullptr);
            cpu_sink ^= expected;
            if (bout[b] >= 0 && bout[b] != expected) ++incorrect;
        }
        auto t1 = std::chrono::steady_clock::now();
        const double cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        unexpected_fallbacks += fb;
        mismatches += incorrect;
        if (fb || incorrect) {
            fprintf(stderr, "[FAIL] B=%d unexpected fallbacks=%d mismatches=%d\n", bench_B, fb, incorrect);
        } else if (!mismatches && !unexpected_fallbacks) printf("BENCH B=%2d V=%d spiky(Muse default): radix=%.1f us splitv=%.1f us (%.2fx) (fallbacks=%d/%d) vs cpu_fallback=%.2f ms [sink=%d]\n",
               bench_B, V, gpu_us, sv_us, gpu_us / sv_us, fb, bench_B, cpu_ms, cpu_sink);

        CHECK_CUDA(cudaEventDestroy(ev0));
        CHECK_CUDA(cudaEventDestroy(ev1));
        CHECK_CUDA(cudaFree(d_bl));
        CHECK_CUDA(cudaFree(d_bp));
        CHECK_CUDA(cudaFree(d_bo));
        CHECK_CUDA(cudaFree(d_dt));
        CHECK_CUDA(cudaFree(d_dv));
    }

    CHECK_CUDA(cudaFree(sv_scratch.cand_v));
    CHECK_CUDA(cudaFree(sv_scratch.cand_i));
    CHECK_CUDA(cudaFree(sv_scratch.meta));
    return (mismatches == 0 && unexpected_fallbacks == 0) ? 0 : 1;
}
