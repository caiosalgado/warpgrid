// Real-model single-GPU Native vs GQA4 vs GQA8-Split4 validation for Muse-Glimmer CUDA.
// Validates on MuseGlimmerModel (post-#391, single GPU without PP/TP):
//   1. C1 protection (max_slots=1, 4-arg load): even with WARPGRID_MG_BATCH_ATTN=gqa8_s4,
//      max_slots==1, launches==0, graph_replays==0, d_batch_split_m==nullptr.
//   2. Physical ring-buffer wrap (max_seq=12288, max_chunk=1024, n_slots=4):
//      verifies sliding lw.kv_cap < max_seq_len (10240 < 12288), prefills across
//      sliding_cap-2 .. sliding_cap+7 so k % kv_cap physically wraps, and checks bit-exact
//      logits & greedy parity (Native vs GQA4 vs GQA8-Split4) in both CUDA Graphs.
//   3. Full multi-slot parity + real B=16->15 transition + B=64 (max_seq=4096, max_chunk=1024, n_slots=max_slots):
//      verifies effective m->max_slots == max_slots before populating slots; tests B in {2,3,7,8,16,15,32,64}
//      with persistent per-slot positions/tokens (dropping slot 6 on B=16->15 while preserving
//      accumulated positions and tokens of the 15 surviving slots across decode_lt_qkvg_min_b=16).
//   4. Paired real-model Graph greedy timing for C8, C16, C32, C64 at pos ~ 1850+
//      comparing Native vs GQA4 vs GQA8-Split4.
//
// Usage: ./tests/test_muse_glimmer_batch_attn_model_ab <model_dir> [max_slots=64]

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

using ink::MuseGlimmerModel;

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

static void set_batch_attn_env(const char* val) {
    unsetenv("WARPGRID_MG_BATCH_ATTN");
    unsetenv("WARPGRID_MG_BATCH_GQA4_ATTN");
    unsetenv("WARPGRID_MG_BATCH_GQA8_S4_ATTN");
    unsetenv("WARPGRID_MG_BATCH_ATTN_MIN_B");
    if (val && val[0] != '\0') {
        setenv("WARPGRID_MG_BATCH_ATTN", val, 1);
    }
}

struct LogitCmp {
    size_t nonfin = 0;
    size_t bit_diff = 0;
    int top1_a = -1;
    int top1_b = -1;
};

static LogitCmp compare_logits_row(const float* a, const float* b, size_t V) {
    LogitCmp r{};
    float max_a = -1e30f, max_b = -1e30f;
    for (size_t i = 0; i < V; ++i) {
        const float va = a[i];
        const float vb = b[i];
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
    }
    return r;
}

static int find_sliding_kv_cap(const MuseGlimmerModel& m) {
    for (const auto& lw : m.layers) {
        if (lw.is_sliding) return lw.kv_cap;
    }
    return m.max_seq_len;
}

struct WrapArmOutput {
    std::vector<std::vector<float>> logits_rows;
    std::vector<std::vector<int32_t>> greedy_steps;
    uint64_t launches = 0;
    uint64_t replays = 0;
    int sliding_cap = 0;
    int max_pos_tested = 0;
};

static WrapArmOutput run_physical_wrap_arm(const std::string& model_dir, const char* env_val) {
    constexpr int kMaxSeq = 12288;
    constexpr int kMaxChunk = 1024;
    constexpr int kSlots = 4;

    set_batch_attn_env(env_val);
    auto m = std::make_unique<MuseGlimmerModel>();
    m->load(model_dir, kMaxSeq, kMaxChunk, kSlots);
    if (m->max_slots != kSlots) {
        fprintf(stderr, "FAIL: expected max_slots=%d, got %d\n", kSlots, m->max_slots);
        std::exit(1);
    }

    const int sliding_cap = find_sliding_kv_cap(*m);
    if (sliding_cap >= m->max_seq_len) {
        fprintf(stderr, "FAIL: physical wrap cannot trigger when sliding_cap=%d >= max_seq_len=%d\n",
                sliding_cap, m->max_seq_len);
        std::exit(1);
    }

    WrapArmOutput out{};
    out.sliding_cap = sliding_cap;
    const size_t V = (size_t)m->cfg.vocab_size;

    const int offsets[kSlots] = {-2, -1, 0, 7};
    std::vector<int32_t> slots = {0, 1, 2, 3};
    std::vector<int32_t> pos(kSlots);
    std::vector<int32_t> toks(kSlots);

    for (int s = 0; s < kSlots; ++s) {
        const int target_len = sliding_cap + offsets[s];
        std::vector<int32_t> prompt(target_len);
        for (int i = 0; i < target_len; ++i) {
            prompt[i] = 100 + ((s * 41 + i * 7) % 10000);
        }
        toks[s] = m->forward_and_greedy(prompt.data(), target_len, 0, s);
        pos[s] = target_len;
    }

    // 4 steps Graph logits + 4 steps Graph greedy crossing physical sliding_cap
    for (int step = 0; step < 4; ++step) {
        std::vector<float> flat;
        m->forward_batch_decode_logits(toks.data(), slots.data(), pos.data(), kSlots, flat);
        for (int b = 0; b < kSlots; ++b) {
            out.logits_rows.emplace_back(flat.begin() + (size_t)b * V, flat.begin() + (size_t)(b + 1) * V);
            out.max_pos_tested = std::max(out.max_pos_tested, pos[b]);
            pos[b] += 1;
            toks[b] = 900 + b * 17 + step;
        }
    }
    std::vector<int32_t> g_out(kSlots);
    for (int step = 0; step < 4; ++step) {
        m->forward_batch_decode_greedy(toks.data(), slots.data(), pos.data(), kSlots, g_out.data());
        out.greedy_steps.push_back(g_out);
        for (int b = 0; b < kSlots; ++b) {
            out.max_pos_tested = std::max(out.max_pos_tested, pos[b]);
            toks[b] = g_out[b];
            pos[b] += 1;
        }
    }

    if (out.max_pos_tested < sliding_cap + 8) {
        fprintf(stderr, "FAIL: did not cross physical sliding_cap=%d (max_pos=%d)\n",
                sliding_cap, out.max_pos_tested);
        std::exit(1);
    }

    out.launches = m->batch_attn_opt_launches;
    out.replays = m->batch_attn_opt_graph_replays;
    return out;
}

struct ArmOutput {
    std::vector<std::vector<float>> logits_rows;
    std::vector<std::vector<int32_t>> greedy_steps;
    uint64_t launches = 0;
    uint64_t replays = 0;
    std::vector<double> timing_tps; // C8, C16, C32, C64
};

static ArmOutput run_multislot_arm(const std::string& model_dir, const char* env_val, int max_slots) {
    constexpr int kMaxSeq = 4096;
    constexpr int kMaxChunk = 1024;
    constexpr int kBasePos = 1850;

    set_batch_attn_env(env_val);
    auto m = std::make_unique<MuseGlimmerModel>();
    m->load(model_dir, kMaxSeq, kMaxChunk, max_slots);
    if (m->max_slots != max_slots) {
        fprintf(stderr, "FAIL: expected effective max_slots=%d, got %d\n", max_slots, m->max_slots);
        std::exit(1);
    }

    ArmOutput out{};
    const size_t V = (size_t)m->cfg.vocab_size;

    // Persistent per-slot state populated deterministically across all max_slots
    std::vector<int32_t> slot_pos(max_slots, 0);
    std::vector<int32_t> slot_tok(max_slots, 0);
    for (int s = 0; s < max_slots; ++s) {
        const int target_len = kBasePos + (s * 17) % 240;
        std::vector<int32_t> prompt(target_len);
        for (int i = 0; i < target_len; ++i) {
            prompt[i] = 100 + ((s * 31 + i * 7) % 10000);
        }
        slot_tok[s] = m->forward_and_greedy(prompt.data(), target_len, 0, s);
        slot_pos[s] = target_len;
    }

    auto run_batch_parity = [&](const std::vector<int32_t>& active_slots, int n_logits_steps, int n_greedy_steps) {
        const int B = (int)active_slots.size();
        std::vector<int32_t> toks(B), pos(B), g_out(B);
        for (int b = 0; b < B; ++b) {
            const int s = active_slots[b];
            toks[b] = slot_tok[s];
            pos[b] = slot_pos[s];
        }
        for (int step = 0; step < n_logits_steps; ++step) {
            std::vector<float> flat;
            m->forward_batch_decode_logits(toks.data(), active_slots.data(), pos.data(), B, flat);
            for (int b = 0; b < B; ++b) {
                out.logits_rows.emplace_back(flat.begin() + (size_t)b * V, flat.begin() + (size_t)(b + 1) * V);
                // Pick deterministic next token from argmax of logits row to advance state identically
                const float* row = flat.data() + (size_t)b * V;
                int best_id = 0;
                float best_v = row[0];
                for (size_t i = 1; i < V; ++i) {
                    if (row[i] > best_v) { best_v = row[i]; best_id = (int)i; }
                }
                toks[b] = best_id;
                pos[b] += 1;
            }
        }
        for (int step = 0; step < n_greedy_steps; ++step) {
            m->forward_batch_decode_greedy(toks.data(), active_slots.data(), pos.data(), B, g_out.data());
            out.greedy_steps.push_back(g_out);
            for (int b = 0; b < B; ++b) {
                toks[b] = g_out[b];
                pos[b] += 1;
            }
        }
        // Persist updated positions and tokens back to slot state
        for (int b = 0; b < B; ++b) {
            const int s = active_slots[b];
            slot_tok[s] = toks[b];
            slot_pos[s] = pos[b];
        }
    };

    auto make_prefix_slots = [](int B) {
        std::vector<int32_t> v(B);
        for (int b = 0; b < B; ++b) v[b] = b;
        return v;
    };

    // 1. Small batches and LT boundary B=8
    for (int B : {2, 3, 7, 8}) {
        if (B <= max_slots) run_batch_parity(make_prefix_slots(B), 2, 2);
    }

    // 2. Real B=16 -> B=15 transition preserving accumulated positions & tokens of surviving slots
    //    (drops slot 6 across decode_lt_qkvg_min_b=16 boundary)
    if (16 <= max_slots) {
        run_batch_parity(make_prefix_slots(16), 2, 2);
        std::vector<int32_t> slots15;
        slots15.reserve(15);
        for (int s = 0; s < 16; ++s) {
            if (s != 6) slots15.push_back(s);
        }
        run_batch_parity(slots15, 2, 2);
    }

    // 3. Production large batches B=32 and B=64
    for (int B : {32, 64}) {
        if (B <= max_slots) run_batch_parity(make_prefix_slots(B), 2, 2);
    }

    // 4. Paired Graph greedy timing for C8, C16, C32, C64 (capture separated, 16 steps)
    for (int B : {8, 16, 32, 64}) {
        if (B > max_slots) {
            out.timing_tps.push_back(0.0);
            continue;
        }
        std::vector<int32_t> slots = make_prefix_slots(B);
        std::vector<int32_t> toks(B), pos(B), g_out(B);
        for (int b = 0; b < B; ++b) {
            toks[b] = slot_tok[b];
            pos[b] = slot_pos[b];
        }
        // Warmup + graph capture
        m->forward_batch_decode_greedy(toks.data(), slots.data(), pos.data(), B, g_out.data());
        for (int b = 0; b < B; ++b) {
            toks[b] = g_out[b];
            pos[b] += 1;
        }
        CHECK_CUDA(cudaStreamSynchronize(m->stream));

        constexpr int kSteps = 16;
        const auto t0 = std::chrono::steady_clock::now();
        for (int s = 0; s < kSteps; ++s) {
            m->forward_batch_decode_greedy(toks.data(), slots.data(), pos.data(), B, g_out.data());
            for (int b = 0; b < B; ++b) {
                toks[b] = g_out[b];
                pos[b] += 1;
            }
        }
        CHECK_CUDA(cudaStreamSynchronize(m->stream));
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        out.timing_tps.push_back((double)(B * kSteps) / dt);
        for (int b = 0; b < B; ++b) {
            slot_tok[b] = toks[b];
            slot_pos[b] = pos[b];
        }
    }

    out.launches = m->batch_attn_opt_launches;
    out.replays = m->batch_attn_opt_graph_replays;
    return out;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model_dir> [max_slots=64]\n", argv[0]);
        return 2;
    }
    const std::string model_dir = argv[1];
    const int max_slots = (argc >= 3) ? std::atoi(argv[2]) : 64;

    // 1. C1 protection check (max_slots=1 with 4-arg load and WARPGRID_MG_BATCH_ATTN=gqa8_s4)
    {
        printf("=== 1. C1 Protection Check (max_slots=1, WARPGRID_MG_BATCH_ATTN=gqa8_s4) ===\n");
        set_batch_attn_env("gqa8_s4");
        auto m1 = std::make_unique<MuseGlimmerModel>();
        m1->load(model_dir, 4096, 1024, 1);
        if (m1->max_slots != 1) {
            fprintf(stderr, "FAIL: C1 protection check expected max_slots=1, got %d\n", m1->max_slots);
            return 1;
        }
        std::vector<int32_t> p = {100, 101, 102, 103};
        (void)m1->forward_and_greedy(p.data(), (int)p.size(), 0, 0);
        int32_t tok = 104;
        (void)m1->forward_and_greedy(&tok, 1, (int)p.size(), 0);
        if (m1->batch_attn_opt_launches != 0 || m1->batch_attn_opt_graph_replays != 0 ||
            m1->d_batch_split_m != nullptr) {
            fprintf(stderr, "FAIL: C1 protection violated! launches=%llu replays=%llu scratch=%p\n",
                    (unsigned long long)m1->batch_attn_opt_launches,
                    (unsigned long long)m1->batch_attn_opt_graph_replays,
                    (void*)m1->d_batch_split_m);
            return 1;
        }
        printf("  [PASS] max_slots=1: launches=0 replays=0 d_batch_split_m=nullptr\n");
    }

    // 2. Physical ring-buffer wrap test (max_seq=12288, sliding_cap=10240, n_slots=4)
    {
        printf("\n=== 2. Physical Ring-Buffer Wrap (max_seq=12288, max_chunk=1024, n_slots=4) ===\n");
        const auto w_nat = run_physical_wrap_arm(model_dir, nullptr);
        const auto w_g4  = run_physical_wrap_arm(model_dir, "gqa4");
        const auto w_g8  = run_physical_wrap_arm(model_dir, "gqa8_s4");

        size_t g4_bd = 0, g4_nf = 0, g8_bd = 0, g8_nf = 0, g4_gd = 0, g8_gd = 0;
        for (size_t i = 0; i < w_nat.logits_rows.size(); ++i) {
            const auto c4 = compare_logits_row(w_nat.logits_rows[i].data(), w_g4.logits_rows[i].data(), w_nat.logits_rows[i].size());
            const auto c8 = compare_logits_row(w_nat.logits_rows[i].data(), w_g8.logits_rows[i].data(), w_nat.logits_rows[i].size());
            g4_bd += c4.bit_diff; g4_nf += c4.nonfin;
            g8_bd += c8.bit_diff; g8_nf += c8.nonfin;
        }
        for (size_t s = 0; s < w_nat.greedy_steps.size(); ++s) {
            for (size_t b = 0; b < w_nat.greedy_steps[s].size(); ++b) {
                if (w_nat.greedy_steps[s][b] != w_g4.greedy_steps[s][b]) ++g4_gd;
                if (w_nat.greedy_steps[s][b] != w_g8.greedy_steps[s][b]) ++g8_gd;
            }
        }
        printf("  sliding_cap=%d max_pos=%d | counters nat(%llu/%llu) gqa4(%llu/%llu) gqa8_s4(%llu/%llu)\n",
               w_nat.sliding_cap, w_nat.max_pos_tested,
               (unsigned long long)w_nat.launches, (unsigned long long)w_nat.replays,
               (unsigned long long)w_g4.launches, (unsigned long long)w_g4.replays,
               (unsigned long long)w_g8.launches, (unsigned long long)w_g8.replays);
        printf("  Wrap parity (%zu rows, %zu greedy steps): gqa4 bd=%zu nf=%zu gd=%zu | gqa8_s4 bd=%zu nf=%zu gd=%zu\n",
               w_nat.logits_rows.size(), w_nat.greedy_steps.size(),
               g4_bd, g4_nf, g4_gd, g8_bd, g8_nf, g8_gd);
        if (w_nat.launches != 0 || w_nat.replays != 0 ||
            w_g4.launches == 0 || w_g4.replays == 0 ||
            w_g8.launches == 0 || w_g8.replays == 0 ||
            g4_bd != 0 || g4_nf != 0 || g4_gd != 0 ||
            g8_bd != 0 || g8_nf != 0 || g8_gd != 0) {
            fprintf(stderr, "FAIL: physical wrap parity or counter mismatch!\n");
            return 1;
        }
        printf("  [PASS] Physical ring-buffer wrap bit-exact across Native/GQA4/GQA8-Split4\n");
    }

    // 3. Full multi-slot parity (incl. B=16->15 transition & B=64) + C8/16/32/64 timing
    printf("\n=== 3. Multi-Slot Parity (B in {2,3,7,8,16->15,32,64}) & Timing (max_slots=%d) ===\n", max_slots);
    const auto arm_nat = run_multislot_arm(model_dir, nullptr, max_slots);
    const auto arm_g4  = run_multislot_arm(model_dir, "gqa4", max_slots);
    const auto arm_g8  = run_multislot_arm(model_dir, "gqa8_s4", max_slots);

    printf("  Counters: native(L=%llu,R=%llu) gqa4(L=%llu,R=%llu) gqa8_s4(L=%llu,R=%llu)\n",
           (unsigned long long)arm_nat.launches, (unsigned long long)arm_nat.replays,
           (unsigned long long)arm_g4.launches, (unsigned long long)arm_g4.replays,
           (unsigned long long)arm_g8.launches, (unsigned long long)arm_g8.replays);

    if (arm_nat.launches != 0 || arm_nat.replays != 0 ||
        arm_g4.launches == 0 || arm_g4.replays == 0 ||
        arm_g8.launches == 0 || arm_g8.replays == 0) {
        fprintf(stderr, "FAIL: unexpected dispatch/replay counters!\n");
        return 1;
    }

    size_t g4_bit_diff = 0, g4_nonfin = 0, g8_bit_diff = 0, g8_nonfin = 0;
    for (size_t i = 0; i < arm_nat.logits_rows.size(); ++i) {
        const auto c4 = compare_logits_row(arm_nat.logits_rows[i].data(), arm_g4.logits_rows[i].data(), arm_nat.logits_rows[i].size());
        const auto c8 = compare_logits_row(arm_nat.logits_rows[i].data(), arm_g8.logits_rows[i].data(), arm_nat.logits_rows[i].size());
        g4_bit_diff += c4.bit_diff; g4_nonfin += c4.nonfin;
        g8_bit_diff += c8.bit_diff; g8_nonfin += c8.nonfin;
    }
    size_t g4_greedy_diff = 0, g8_greedy_diff = 0;
    for (size_t s = 0; s < arm_nat.greedy_steps.size(); ++s) {
        for (size_t b = 0; b < arm_nat.greedy_steps[s].size(); ++b) {
            if (arm_nat.greedy_steps[s][b] != arm_g4.greedy_steps[s][b]) ++g4_greedy_diff;
            if (arm_nat.greedy_steps[s][b] != arm_g8.greedy_steps[s][b]) ++g8_greedy_diff;
        }
    }
    printf("  Logits (%zu rows): gqa4 bit_diff=%zu nonfin=%zu | gqa8_s4 bit_diff=%zu nonfin=%zu\n",
           arm_nat.logits_rows.size(), g4_bit_diff, g4_nonfin, g8_bit_diff, g8_nonfin);
    printf("  Greedy (%zu steps): gqa4 diff=%zu | gqa8_s4 diff=%zu\n",
           arm_nat.greedy_steps.size(), g4_greedy_diff, g8_greedy_diff);

    const int bs[4] = {8, 16, 32, 64};
    printf("\n=== 4. Real-Model Graph Greedy Decode Timing (pos ~ 1850+, 16 steps) ===\n");
    for (int i = 0; i < 4; ++i) {
        if (arm_nat.timing_tps[i] <= 0.0) continue;
        printf("  C%-2d | native=%7.2f tok/s | gqa4=%7.2f tok/s (%+.2f%%) | gqa8_s4=%7.2f tok/s (%+.2f%% vs nat, %+.2f%% vs gqa4)\n",
               bs[i],
               arm_nat.timing_tps[i],
               arm_g4.timing_tps[i], 100.0 * (arm_g4.timing_tps[i] / arm_nat.timing_tps[i] - 1.0),
               arm_g8.timing_tps[i], 100.0 * (arm_g8.timing_tps[i] / arm_nat.timing_tps[i] - 1.0),
               100.0 * (arm_g8.timing_tps[i] / arm_g4.timing_tps[i] - 1.0));
    }

    if (g4_bit_diff != 0 || g4_nonfin != 0 || g8_bit_diff != 0 || g8_nonfin != 0 ||
        g4_greedy_diff != 0 || g8_greedy_diff != 0) {
        fprintf(stderr, "FAIL: real-model parity mismatch!\n");
        return 1;
    }

    printf("\nALL PASSED.\n");
    return 0;
}
