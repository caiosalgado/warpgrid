// Real-model single-GPU validation for opt-in WARPGRID_MG_ATTN_T1_STRIDED8 (C10 U=2 pipelined)
// strictly gated to max_slots == 1 without PP/TP on origin/main 3f1f251 (zero scheduler edits):
//   1. Negative multislot controls (WARPGRID_MG_ATTN_T1_STRIDED8=1 with max_slots=2 and 16):
//      - Zero C10 scratch allocated (d_t1_s8_m/l/o == nullptr).
//      - T=1 decode_graphs[s] capture/replay never triggers C10:
//        decode_graphs_t1_s8[s] == 0, launches == 0, graph_replays == 0,
//        t1_strided8_attn_slot_captures == 0, t1_strided8_attn_slot_replays == 0.
//   2. Positive single-slot test (max_slots=1, OFF_A1(unset) -> OFF_A2(0) -> ON_U2(1)):
//      - Default OFF when env unset: scratch absent, launches == 0, replays == 0, slot0 == 0/0.
//      - ON_U2(1): scratch allocated, prefill T>1 never triggers C10, decode_graphs[0] captures
//        C10 U2 once (launches == num_layers, slot0 cap == 1) and replays on every T=1 step
//        (graph_replays == slot0 rep == exact step count).
//      - Bit-exact teacher-forced logits parity across p in {512, 1013, 2048, 3800} x 8 steps:
//        OFF_A1 vs OFF_A2 (A/A) and OFF_A1 vs ON_U2 (A/B): bit_diff == 0, nonfin == 0,
//        top1 == 100%, KL == 0, L1 == 0.
//      - Pure T=1 decode_graphs[0] timing (capture excluded, 32 greedy steps).

#include "models/muse_glimmer/cuda/model.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <charconv>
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

double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t m = v.size() / 2;
    return (v.size() & 1u) ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

struct LogitCmp {
    int nonfin = 0;
    size_t bit_diff = 0;
    int top1_a = -1;
    int top1_b = -1;
    double max_abs = 0.0;
    double kl = 0.0;
    double l1 = 0.0;
};

LogitCmp compare_logits(const std::vector<float>& a, const std::vector<float>& b) {
    LogitCmp r{};
    constexpr size_t V = 202048;  // Muse-Glimmer 1.5 30B
    if (a.size() != V || b.size() != V) {
        fprintf(stderr, "Invalid logit counts %zu / %zu (expected %zu)\n", a.size(), b.size(), V);
        std::exit(1);
    }
    float max_a = -1e30f, max_b = -1e30f;
    for (size_t i = 0; i < V; ++i) {
        const float va = a[i], vb = b[i];
        if (!std::isfinite(va) || !std::isfinite(vb)) {
            ++r.nonfin;
            continue;
        }
        uint32_t ba = 0, bb = 0;
        std::memcpy(&ba, &va, 4);
        std::memcpy(&bb, &vb, 4);
        if (ba != bb) ++r.bit_diff;
        if (va > max_a) { max_a = va; r.top1_a = (int)i; }
        if (vb > max_b) { max_b = vb; r.top1_b = (int)i; }
        r.max_abs = std::max(r.max_abs, std::abs((double)vb - (double)va));
    }
    if (r.nonfin > 0 || r.bit_diff == 0) return r;

    double sum_a = 0.0, sum_b = 0.0;
    for (size_t i = 0; i < V; ++i) {
        sum_a += std::exp((double)a[i] - (double)max_a);
        sum_b += std::exp((double)b[i] - (double)max_b);
    }
    const double lza = (double)max_a + std::log(sum_a);
    const double lzb = (double)max_b + std::log(sum_b);
    double kl = 0.0, l1 = 0.0;
    for (size_t i = 0; i < V; ++i) {
        const double lp = (double)a[i] - lza;
        const double lq = (double)b[i] - lzb;
        const double p = std::exp(lp);
        const double q = std::exp(lq);
        l1 += std::abs(p - q);
        if (p > 1e-30) kl += p * (lp - lq);
    }
    r.kl = std::max(0.0, kl);
    r.l1 = l1;
    return r;
}

void run_negative_multislot(
    const std::string& model_dir,
    int n_slots,
    const std::vector<int32_t>& tokens,
    int& failures) {
    setenv("WARPGRID_MG_ATTN_T1_STRIDED8", "1", 1);

    auto model = std::make_unique<ink::MuseGlimmerModel>();
    model->load(model_dir, 2048, 1024, n_slots);

    const bool scratch_absent =
        (model->d_t1_s8_m == nullptr && model->d_t1_s8_l == nullptr && model->d_t1_s8_o == nullptr &&
         model->d_t1_argmax_val == nullptr && model->d_t1_argmax_idx == nullptr);

    const int test_slots[2] = {0, n_slots - 1};
    bool graphs_ok = true;
    for (int s : test_slots) {
        model->reset_cache(s);
        (void)model->forward_and_greedy(tokens.data(), 128, 0, s);
        std::vector<float> logits;
        model->forward_logits(&tokens[128], 1, 128, logits, s);
        (void)model->forward_and_greedy(&tokens[129], 1, 129, s);
        if (model->decode_graphs[s] == nullptr || model->decode_graphs_t1_s8[s] != 0u) {
            graphs_ok = false;
        }
    }

    uint64_t total_slot_caps = 0;
    uint64_t total_slot_reps = 0;
    for (uint64_t v : model->t1_strided8_attn_slot_captures) total_slot_caps += v;
    for (uint64_t v : model->t1_strided8_attn_slot_replays) total_slot_reps += v;

    const bool ok =
        model->use_cuda_graph &&
        (model->max_slots == n_slots) &&
        (model->tp_size == 1) &&
        !model->pp_cfg.enabled() &&
        model->use_t1_strided8_attn &&
        scratch_absent &&
        graphs_ok &&
        (model->t1_strided8_attn_launches == 0) &&
        (model->t1_strided8_attn_graph_replays == 0) &&
        (total_slot_caps == 0) &&
        (total_slot_reps == 0);

    printf("[neg_multislot] max_slots=%2d env=1 scratch_absent=%d graphs_native=%d "
           "launches=%llu replays=%llu slot_caps=%llu slot_reps=%llu -> %s\n",
           n_slots, (int)scratch_absent, (int)graphs_ok,
           (unsigned long long)model->t1_strided8_attn_launches,
           (unsigned long long)model->t1_strided8_attn_graph_replays,
           (unsigned long long)total_slot_caps,
           (unsigned long long)total_slot_reps,
           ok ? "PASS" : "FAIL");
    if (!ok) ++failures;

    model.reset();
    CHECK_CUDA(cudaDeviceSynchronize());
}

constexpr int kNumCtx = 5;

struct ContextData {
    int32_t first_id = -1;
    int p = 0;
    std::vector<int32_t> greedy_ids;
    double greedy_med_ms = 0.0;
    std::vector<std::vector<float>> step_logits;
};

struct ArmResult {
    const char* name = "";
    uint64_t launches = 0;
    uint64_t graph_replays = 0;
    ContextData ctx[kNumCtx]; // p = 512, 2048, 3800, 10236 (1st wrap), 20476 (k_start>=kv_cap + 2nd wrap)
};

ArmResult run_pos_maxslots1(
    const std::string& model_dir,
    const char* arm_name,
    int env_mode, // -1 = unset (default OFF), 0 = explicit OFF, 1 = ON
    const std::vector<int32_t>& tokens,
    int parity_steps,
    int bench_steps,
    int& failures, bool greedy_first = false) {
    if (env_mode < 0) {
        unsetenv("WARPGRID_MG_ATTN_T1_STRIDED8");
    } else if (env_mode == 0) {
        setenv("WARPGRID_MG_ATTN_T1_STRIDED8", "0", 1);
    } else {
        setenv("WARPGRID_MG_ATTN_T1_STRIDED8", "1", 1);
    }

    auto model = std::make_unique<ink::MuseGlimmerModel>();
    model->load(model_dir, 24576, 1024, 1);

    const bool expect_on = (env_mode == 1);
    const bool scratch_present =
        (model->d_t1_s8_m != nullptr && model->d_t1_s8_l != nullptr && model->d_t1_s8_o != nullptr &&
         model->d_t1_argmax_val != nullptr && model->d_t1_argmax_idx != nullptr);
    const bool scratch_absent =
        (model->d_t1_s8_m == nullptr && model->d_t1_s8_l == nullptr && model->d_t1_s8_o == nullptr &&
         model->d_t1_argmax_val == nullptr && model->d_t1_argmax_idx == nullptr);
    const bool init_ok =
        model->use_cuda_graph &&
        (model->max_slots == 1) &&
        (model->tp_size == 1) &&
        !model->pp_cfg.enabled() &&
        (model->use_t1_strided8_attn == expect_on) &&
        (expect_on ? scratch_present : scratch_absent);

    printf("[arm_init] %-6s max_slots=%d expect_on=%d actual_on=%d scratch_alloc=%d graph=%d -> %s\n",
           arm_name, model->max_slots, (int)expect_on, (int)model->use_t1_strided8_attn,
           (int)scratch_present, (int)model->use_cuda_graph, init_ok ? "OK" : "FAIL");
    if (!init_ok) ++failures;

    ArmResult res{};
    res.name = arm_name;
    const int p_list[kNumCtx] = {512, 2048, 3800, 10236, 20476};
    uint64_t expected_replays = 0;

    for (int pi = 0; pi < kNumCtx; ++pi) {
        const int p = p_list[pi];
        ContextData& cd = res.ctx[pi];
        cd.p = p;
        cd.step_logits.resize((size_t)parity_steps);

        model->reset_cache(0);
        const uint64_t launches_before_pf = model->t1_strided8_attn_launches;
        (void)model->forward_and_greedy(tokens.data(), p, 0, 0);
        if (model->t1_strided8_attn_launches != launches_before_pf) {
            fprintf(stderr, "FAIL: prefill T=%d triggered C10 U2 launches!\n", p);
            ++failures;
        }

        int cur_pos = p;
        // Exercise both capture sites on fresh models before cross-API replay.
        // Native argmax never writes the parallel stage's partial IDs.
        int32_t partial_ids[256];
        if (expect_on && scratch_present)
            CHECK_CUDA(cudaMemsetAsync(model->d_t1_argmax_idx, 0xff, sizeof(partial_ids), model->stream));
        if (greedy_first) {
            cd.first_id = model->forward_and_greedy(&tokens[cur_pos], 1, cur_pos, 0);
        } else {
            std::vector<float> first;
            model->forward_logits(&tokens[cur_pos], 1, cur_pos, first, 0);
            if (first.size() != (size_t)model->cfg.vocab_size || first.empty()) ++failures;
            else cd.first_id = (int32_t)(std::max_element(first.begin(), first.end()) - first.begin());
        }
        if (expect_on) ++expected_replays;
        ++cur_pos;

        if (expect_on && scratch_present) {
            CHECK_CUDA(cudaMemcpyAsync(partial_ids, model->d_t1_argmax_idx, sizeof(partial_ids),
                                       cudaMemcpyDeviceToHost, model->stream));
            CHECK_CUDA(cudaStreamSynchronize(model->stream));
            for (int32_t id : partial_ids) {
                if (id < 0 || id >= model->cfg.vocab_size) {
                    fprintf(stderr, "FAIL: parallel argmax partial ID invalid arm=%s p=%d\n", arm_name, p);
                    ++failures;
                    break;
                }
            }
        }
        const bool g_ok = (model->decode_graphs[0] != nullptr) &&
                          (model->decode_graphs_t1_s8[0] == (expect_on ? 1u : 0u));
        if (!g_ok) {
            fprintf(stderr, "FAIL: decode_graphs[0] state mismatch arm=%s p=%d\n", arm_name, p);
            ++failures;
        }

        for (int st = 0; st < parity_steps; ++st) {
            model->forward_logits(&tokens[cur_pos], 1, cur_pos, cd.step_logits[(size_t)st], 0);
            if (expect_on) ++expected_replays;
            ++cur_pos;
        }

        std::vector<double> step_ms;
        cd.greedy_ids.reserve(bench_steps);
        step_ms.reserve((size_t)bench_steps);
        for (int st = 0; st < bench_steps; ++st) {
            CHECK_CUDA(cudaStreamSynchronize(model->stream));
            const auto t0 = std::chrono::steady_clock::now();
            const auto id = model->forward_and_greedy(&tokens[cur_pos], 1, cur_pos, 0);
            CHECK_CUDA(cudaStreamSynchronize(model->stream));
            const auto t1 = std::chrono::steady_clock::now();
            cd.greedy_ids.push_back(id);
            step_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            if (expect_on) ++expected_replays;
            ++cur_pos;
        }
        cd.greedy_med_ms = median_of(step_ms);
    }

    res.launches = model->t1_strided8_attn_launches;
    res.graph_replays = model->t1_strided8_attn_graph_replays;
    const uint64_t expected_launches = expect_on ? (uint64_t)model->cfg.num_hidden_layers : 0ull;
    const uint64_t expected_slot0_cap = expect_on ? 1ull : 0ull;
    const uint64_t slot0_cap = model->t1_strided8_attn_slot_captures.empty() ? 0ull : model->t1_strided8_attn_slot_captures[0];
    const uint64_t slot0_rep = model->t1_strided8_attn_slot_replays.empty() ? 0ull : model->t1_strided8_attn_slot_replays[0];
    const bool disp_ok = (res.launches == expected_launches &&
                          res.graph_replays == expected_replays &&
                          slot0_cap == expected_slot0_cap &&
                          slot0_rep == expected_replays);
    printf("[arm_disp] %-6s launches=%llu (exp=%llu) graph_replays=%llu (exp=%llu) slot0=%llu/%llu -> %s\n",
           arm_name, (unsigned long long)res.launches, (unsigned long long)expected_launches,
           (unsigned long long)res.graph_replays, (unsigned long long)expected_replays,
           (unsigned long long)slot0_cap, (unsigned long long)slot0_rep,
           disp_ok ? "OK" : "FAIL");
    if (!disp_ok) ++failures;

    model.reset();
    CHECK_CUDA(cudaDeviceSynchronize());
    return res;
}

} // namespace

int main(int argc, char** argv) {
    std::string model_dir = "/mnt/models/Muse-Glimmer-1.5-30B-NVFP4";
    int parity_steps = 8;
    int bench_steps = 32;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) {
            model_dir = argv[++i];
        } else if (a == "--parity-steps" || a == "--bench-steps") {
            if (++i >= argc) return 2;
            int& count = a == "--parity-steps" ? parity_steps : bench_steps;
            const char* end = argv[i] + std::strlen(argv[i]);
            const auto parsed = std::from_chars(argv[i], end, count);
            if (parsed.ec != std::errc{} || parsed.ptr != end ||
                count < 4) return 2;
        } else if (a == "--help" || a == "-h") {
            printf("Usage: %s [--model <muse_dir>] [--parity-steps 8] [--bench-steps 32]\n", argv[0]);
            return 0;
        } else if (a[0] != '-') {
            model_dir = a;
        }
    }

    // Largest prefill plus one capture token precedes the two measured loops.
    if ((int64_t)20476 + 1 + parity_steps + bench_steps > 24576) {
        fprintf(stderr, "Step counts exceed model context\n");
        return 2;
    }
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        fprintf(stderr, "No CUDA GPU available.\n");
        return 2;
    }

    std::vector<int32_t> tokens(24576);
    for (int i = 0; i < (int)tokens.size(); ++i) {
        tokens[i] = 100 + ((i * 7919 + 137) % 30000);
    }

    int failures = 0;
    printf("[t1_coop_w16t32_maxslots1_model_ab] model=%s max_seq=24576 parity_steps=%d bench_steps=%d\n",
           model_dir.c_str(), parity_steps, bench_steps);

    // 1. Negative multislot controls (env=1, max_slots=2 and max_slots=16 -> zero scratch/capture)
    run_negative_multislot(model_dir, 2,  tokens, failures);
    run_negative_multislot(model_dir, 16, tokens, failures);

    // 2. Positive max_slots=1 test (OFF_A1(unset) -> OFF_A2(0) -> ON_W16T32(1))
    ArmResult off_a1 = run_pos_maxslots1(model_dir, "OFF_A1",    -1, tokens, parity_steps, bench_steps, failures);
    ArmResult off_a2 = run_pos_maxslots1(model_dir, "OFF_A2",     0, tokens, parity_steps, bench_steps, failures);
    ArmResult on_u2  = run_pos_maxslots1(model_dir, "ON_W16T32",  1, tokens, parity_steps, bench_steps, failures);

    ArmResult greedy = run_pos_maxslots1(model_dir, "ON_GREEDY", 1, tokens, parity_steps, bench_steps, failures, true);

    auto report_cmp = [&](const char* tag, const ArmResult& a, const ArmResult& b) {
        printf("\n[%s] %s vs %s:\n", tag, a.name, b.name);
        printf("     p  steps  nonfin  bit_diff  top1_eq   max_kl   max_l1  max_abs  status\n");
        for (int pi = 0; pi < kNumCtx; ++pi) {
            int nonfin = 0, top1_eq = 0;
            size_t bit_diff = 0;
            double max_kl = 0.0, max_l1 = 0.0, max_abs = 0.0;
            for (int st = 0; st < parity_steps; ++st) {
                LogitCmp c = compare_logits(a.ctx[pi].step_logits[st], b.ctx[pi].step_logits[st]);
                nonfin += c.nonfin;
                bit_diff += c.bit_diff;
                if (c.top1_a == c.top1_b) ++top1_eq;
                max_kl = std::max(max_kl, c.kl);
                max_l1 = std::max(max_l1, c.l1);
                max_abs = std::max(max_abs, c.max_abs);
            }
            const bool greedy_ok = a.ctx[pi].first_id >= 0 && a.ctx[pi].first_id == b.ctx[pi].first_id &&
                                   a.ctx[pi].greedy_ids.size() == (size_t)bench_steps &&
                                   a.ctx[pi].greedy_ids == b.ctx[pi].greedy_ids;
            if (!greedy_ok) fprintf(stderr, "Greedy mismatch %s p=%d\n", tag, a.ctx[pi].p);
            const bool ok = (greedy_ok && nonfin == 0 && bit_diff == 0 && top1_eq == parity_steps);
            printf("%6d  %5d  %6d  %8zu  %3d/%-3d  %7.5f  %7.5f  %7.5f  %s\n",
                   a.ctx[pi].p, parity_steps, nonfin, bit_diff, top1_eq, parity_steps,
                   max_kl, max_l1, max_abs, ok ? "PASS" : "FAIL");
            if (!ok) ++failures;
        }
    };

    report_cmp("parity_off_aa", off_a1, off_a2);
    report_cmp("parity_off_vs_on", off_a1, on_u2);
    report_cmp("parity_greedy_first", off_a1, greedy);

    printf("\n[decode_graph_timing] Pure T=1 decode_graphs[0] median ms/step (capture excluded):\n");
    printf("     p  a1_ms   a2_ms  off_ms   on_ms  delta_ms   spd   off_tok_s  on_tok_s\n");
    for (int pi = 0; pi < kNumCtx; ++pi) {
        const double a1 = off_a1.ctx[pi].greedy_med_ms;
        const double a2 = off_a2.ctx[pi].greedy_med_ms;
        const double off_m = 0.5 * (a1 + a2);
        const double on_m = on_u2.ctx[pi].greedy_med_ms;
        const double spd = (on_m > 0.0) ? (off_m / on_m) : 0.0;
        printf("%6d  %6.3f  %6.3f  %6.3f  %6.3f  %+8.3f  %5.3fx  %9.2f  %8.2f\n",
               off_a1.ctx[pi].p, a1, a2, off_m, on_m, on_m - off_m, spd,
               (off_m > 0.0 ? 1000.0 / off_m : 0.0), (on_m > 0.0 ? 1000.0 / on_m : 0.0));
    }

    if (failures == 0) {
        printf("\nPASS: test_muse_glimmer_t1_c10_u2_maxslots1_model_ab (neg max_slots=2,16 + pos max_slots=1 W16T32 bit-exact incl. wrap/multi-wrap)\n");
        return 0;
    }
    printf("\nFAIL: test_muse_glimmer_t1_c10_u2_maxslots1_model_ab (failures=%d)\n", failures);
    return 1;
}
