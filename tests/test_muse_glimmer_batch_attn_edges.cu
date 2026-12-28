// Isolated CUDA kernel validation + ABBA timing for Muse-Glimmer multi-slot batch attention:
//   - Native control:  launch_mg_attn_gated_batch (mg_attn_head_impl, nwarps=4, strided-4)
//   - GQA4 control:    launch_mg_attn_gated_batch_gqa4 (4 Q-heads/CTA x 4 warps, TILE_K=16)
//   - GQA8-Split4 opt: launch_mg_attn_gated_batch_gqa8_s4 (8 Q-heads/CTA x 4 split CTAs + reduce)
//
// Verifies bit-exact uint16 BF16 parity (0 mismatches, nonfin=0) across:
//   1. Small/odd/production batches B in {2, 3, 4, 5, 7, 8, 15, 16, 31, 32, 64}
//   2. Transition B=16 -> B=15 with mixed short + long + wrap positions
//   3. Circular KV wrap (sliding_window=2048, kv_cap=2112; plus aggressive kv_cap=17, 37)
//   4. Varying q_per_kv in {1, 2, 3, 4, 6, 8, 16} (partial CTA groups)
//   5. CUDA Graph capture + replay with mutated d_positions (pre-wrap -> post-wrap)
//   6. Paired ABBA timing for C8, C16, C32, C64 at pos in {184, 1850, 2048, 4096}

#include "models/muse_glimmer/cuda/kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using ink::launch_mg_attn_gated_batch;
using ink::launch_mg_attn_gated_batch_gqa4;
using ink::launch_mg_attn_gated_batch_gqa8_s4;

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

static uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static __nv_bfloat16 rand_bf16(uint64_t& rng, float scale) {
    const uint32_t u = static_cast<uint32_t>(splitmix64(rng) >> 40);
    const float f = (static_cast<float>(u) / static_cast<float>(1u << 24) * 2.0f - 1.0f) * scale;
    return __float2bfloat16(f);
}

struct ParityStats {
    size_t bit_diff = 0;
    size_t nonfin = 0;
};

static ParityStats check_bf16_bitwise(const std::vector<__nv_bfloat16>& ref,
                                      const std::vector<__nv_bfloat16>& got) {
    ParityStats s{};
    for (size_t i = 0; i < ref.size(); ++i) {
        const float fa = __bfloat162float(ref[i]);
        const float fb = __bfloat162float(got[i]);
        if (!std::isfinite(fa) || !std::isfinite(fb)) {
            ++s.nonfin;
        }
        uint16_t ba = 0, bb = 0;
        std::memcpy(&ba, &ref[i], 2);
        std::memcpy(&bb, &got[i], 2);
        if (ba != bb) ++s.bit_diff;
    }
    return s;
}

static double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t m = v.size() / 2;
    return (v.size() & 1u) ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

struct CaseResult {
    bool ok = true;
};

static CaseResult run_parity_case(const char* name,
                                  int B, int Hq, int Hkv, int kv_cap, int sliding_window,
                                  const std::vector<int32_t>& positions,
                                  bool test_graph,
                                  const std::vector<int32_t>* graph_mutated_positions,
                                  cudaStream_t stream,
                                  uint64_t& rng) {
    constexpr int HD = 128;
    const size_t q_elems = (size_t)B * (size_t)Hq * (size_t)HD;
    const size_t kv_slot_elems = (size_t)kv_cap * (size_t)Hkv * (size_t)HD;

    std::vector<__nv_bfloat16> h_q(q_elems), h_gate(q_elems);
    for (size_t i = 0; i < q_elems; ++i) {
        h_q[i] = rand_bf16(rng, 1.5f);
        h_gate[i] = rand_bf16(rng, 2.0f);
    }

    __nv_bfloat16 *d_q = nullptr, *d_gate = nullptr;
    __nv_bfloat16 *d_out_nat = nullptr, *d_out_gqa4 = nullptr, *d_out_gqa8 = nullptr;
    int32_t* d_pos = nullptr;
    CHECK_CUDA(cudaMalloc(&d_q, q_elems * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_gate, q_elems * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_out_nat, q_elems * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_out_gqa4, q_elems * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_out_gqa8, q_elems * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_pos, (size_t)B * sizeof(int32_t)));

    CHECK_CUDA(cudaMemcpyAsync(d_q, h_q.data(), q_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_gate, h_gate.data(), q_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_pos, positions.data(), (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    // Allocate distinct KV pool (up to 4 unique buffers aliased across slots to keep test fast)
    const int n_unique = std::min(B, 4);
    std::vector<__nv_bfloat16*> d_k_pool(n_unique, nullptr), d_v_pool(n_unique, nullptr);
    std::vector<__nv_bfloat16> h_tmp(kv_slot_elems);
    for (int u = 0; u < n_unique; ++u) {
        CHECK_CUDA(cudaMalloc(&d_k_pool[u], kv_slot_elems * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_v_pool[u], kv_slot_elems * sizeof(__nv_bfloat16)));
        for (size_t i = 0; i < kv_slot_elems; ++i) h_tmp[i] = rand_bf16(rng, 1.5f);
        CHECK_CUDA(cudaMemcpyAsync(d_k_pool[u], h_tmp.data(), kv_slot_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        for (size_t i = 0; i < kv_slot_elems; ++i) h_tmp[i] = rand_bf16(rng, 1.5f);
        CHECK_CUDA(cudaMemcpyAsync(d_v_pool[u], h_tmp.data(), kv_slot_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    }

    std::vector<__nv_bfloat16*> h_k_ptrs(B), h_v_ptrs(B);
    for (int b = 0; b < B; ++b) {
        h_k_ptrs[b] = d_k_pool[b % n_unique];
        h_v_ptrs[b] = d_v_pool[b % n_unique];
    }
    __nv_bfloat16 **d_k_ptrs = nullptr, **d_v_ptrs = nullptr;
    CHECK_CUDA(cudaMalloc(&d_k_ptrs, (size_t)B * sizeof(__nv_bfloat16*)));
    CHECK_CUDA(cudaMalloc(&d_v_ptrs, (size_t)B * sizeof(__nv_bfloat16*)));
    CHECK_CUDA(cudaMemcpyAsync(d_k_ptrs, h_k_ptrs.data(), (size_t)B * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_v_ptrs, h_v_ptrs.data(), (size_t)B * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, stream));

    const size_t split_rows = (size_t)B * (size_t)Hq * 4u;
    float *d_sm = nullptr, *d_sl = nullptr, *d_so = nullptr;
    CHECK_CUDA(cudaMalloc(&d_sm, split_rows * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_sl, split_rows * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_so, split_rows * 128u * sizeof(float)));

    auto verify_current = [&](const char* tag) -> bool {
        std::vector<__nv_bfloat16> h_nat(q_elems), h_g4(q_elems), h_g8(q_elems);
        CHECK_CUDA(cudaMemcpyAsync(h_nat.data(), d_out_nat, q_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(h_g4.data(), d_out_gqa4, q_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(h_g8.data(), d_out_gqa8, q_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        const auto s4 = check_bf16_bitwise(h_nat, h_g4);
        const auto s8 = check_bf16_bitwise(h_nat, h_g8);
        const bool pass = (s4.bit_diff == 0 && s4.nonfin == 0 && s8.bit_diff == 0 && s8.nonfin == 0);
        printf("  [%s] %-26s (%s) B=%2d Hq=%2d Hkv=%d cap=%4d sw=%4d | gqa4 diff=%zu nf=%zu | gqa8_s4 diff=%zu nf=%zu\n",
               pass ? "PASS" : "FAIL", name, tag, B, Hq, Hkv, kv_cap, sliding_window,
               s4.bit_diff, s4.nonfin, s8.bit_diff, s8.nonfin);
        return pass;
    };

    bool all_ok = true;
    // Eager execution
    launch_mg_attn_gated_batch(d_q, d_gate, d_k_ptrs, d_v_ptrs, d_out_nat, d_pos, B, Hq, Hkv, HD, kv_cap, sliding_window, stream);
    launch_mg_attn_gated_batch_gqa4(d_q, d_gate, d_k_ptrs, d_v_ptrs, d_out_gqa4, d_pos, B, Hq, Hkv, HD, kv_cap, sliding_window, stream);
    launch_mg_attn_gated_batch_gqa8_s4(d_q, d_gate, d_k_ptrs, d_v_ptrs, d_out_gqa8, d_sm, d_sl, d_so, d_pos, B, Hq, Hkv, HD, kv_cap, sliding_window, stream);
    all_ok &= verify_current("eager");

    if (test_graph) {
        cudaGraph_t g_nat = nullptr, g_4 = nullptr, g_8 = nullptr;
        cudaGraphExec_t e_nat = nullptr, e_4 = nullptr, e_8 = nullptr;

        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        launch_mg_attn_gated_batch(d_q, d_gate, d_k_ptrs, d_v_ptrs, d_out_nat, d_pos, B, Hq, Hkv, HD, kv_cap, sliding_window, stream);
        CHECK_CUDA(cudaStreamEndCapture(stream, &g_nat));
        CHECK_CUDA(cudaGraphInstantiate(&e_nat, g_nat, nullptr, nullptr, 0));
        CHECK_CUDA(cudaGraphDestroy(g_nat));

        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        launch_mg_attn_gated_batch_gqa4(d_q, d_gate, d_k_ptrs, d_v_ptrs, d_out_gqa4, d_pos, B, Hq, Hkv, HD, kv_cap, sliding_window, stream);
        CHECK_CUDA(cudaStreamEndCapture(stream, &g_4));
        CHECK_CUDA(cudaGraphInstantiate(&e_4, g_4, nullptr, nullptr, 0));
        CHECK_CUDA(cudaGraphDestroy(g_4));

        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        launch_mg_attn_gated_batch_gqa8_s4(d_q, d_gate, d_k_ptrs, d_v_ptrs, d_out_gqa8, d_sm, d_sl, d_so, d_pos, B, Hq, Hkv, HD, kv_cap, sliding_window, stream);
        CHECK_CUDA(cudaStreamEndCapture(stream, &g_8));
        CHECK_CUDA(cudaGraphInstantiate(&e_8, g_8, nullptr, nullptr, 0));
        CHECK_CUDA(cudaGraphDestroy(g_8));

        CHECK_CUDA(cudaMemsetAsync(d_out_nat, 0, q_elems * sizeof(__nv_bfloat16), stream));
        CHECK_CUDA(cudaMemsetAsync(d_out_gqa4, 0, q_elems * sizeof(__nv_bfloat16), stream));
        CHECK_CUDA(cudaMemsetAsync(d_out_gqa8, 0, q_elems * sizeof(__nv_bfloat16), stream));
        CHECK_CUDA(cudaGraphLaunch(e_nat, stream));
        CHECK_CUDA(cudaGraphLaunch(e_4, stream));
        CHECK_CUDA(cudaGraphLaunch(e_8, stream));
        all_ok &= verify_current("graph");

        if (graph_mutated_positions) {
            CHECK_CUDA(cudaMemcpyAsync(d_pos, graph_mutated_positions->data(), (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemsetAsync(d_out_nat, 0, q_elems * sizeof(__nv_bfloat16), stream));
            CHECK_CUDA(cudaMemsetAsync(d_out_gqa4, 0, q_elems * sizeof(__nv_bfloat16), stream));
            CHECK_CUDA(cudaMemsetAsync(d_out_gqa8, 0, q_elems * sizeof(__nv_bfloat16), stream));
            CHECK_CUDA(cudaGraphLaunch(e_nat, stream));
            CHECK_CUDA(cudaGraphLaunch(e_4, stream));
            CHECK_CUDA(cudaGraphLaunch(e_8, stream));
            all_ok &= verify_current("graph_mut_wrap");
        }

        CHECK_CUDA(cudaGraphExecDestroy(e_nat));
        CHECK_CUDA(cudaGraphExecDestroy(e_4));
        CHECK_CUDA(cudaGraphExecDestroy(e_8));
    }

    CHECK_CUDA(cudaFree(d_sm));
    CHECK_CUDA(cudaFree(d_sl));
    CHECK_CUDA(cudaFree(d_so));
    CHECK_CUDA(cudaFree(d_k_ptrs));
    CHECK_CUDA(cudaFree(d_v_ptrs));
    for (int u = 0; u < n_unique; ++u) {
        CHECK_CUDA(cudaFree(d_k_pool[u]));
        CHECK_CUDA(cudaFree(d_v_pool[u]));
    }
    CHECK_CUDA(cudaFree(d_pos));
    CHECK_CUDA(cudaFree(d_out_nat));
    CHECK_CUDA(cudaFree(d_out_gqa4));
    CHECK_CUDA(cudaFree(d_out_gqa8));
    CHECK_CUDA(cudaFree(d_q));
    CHECK_CUDA(cudaFree(d_gate));
    return {all_ok};
}

static void run_abba_timing(int B, int pos, int kv_cap, int sliding_window, cudaStream_t stream, uint64_t& rng) {
    constexpr int Hq = 32, Hkv = 2, HD = 128;
    const size_t q_elems = (size_t)B * Hq * HD;
    const size_t kv_slot_elems = (size_t)kv_cap * Hkv * HD;

    __nv_bfloat16 *d_q = nullptr, *d_gate = nullptr, *d_out = nullptr;
    int32_t* d_pos = nullptr;
    CHECK_CUDA(cudaMalloc(&d_q, q_elems * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_gate, q_elems * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_out, q_elems * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_pos, (size_t)B * sizeof(int32_t)));
    std::vector<int32_t> h_pos(B, pos);
    CHECK_CUDA(cudaMemcpyAsync(d_pos, h_pos.data(), (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    // Distinct KV cache per batch row to avoid artificial L2 aliasing across slots!
    std::vector<__nv_bfloat16*> d_k_slots(B, nullptr), d_v_slots(B, nullptr);
    std::vector<__nv_bfloat16> h_init(kv_slot_elems);
    for (size_t i = 0; i < kv_slot_elems; ++i) h_init[i] = rand_bf16(rng, 1.0f);
    for (int b = 0; b < B; ++b) {
        CHECK_CUDA(cudaMalloc(&d_k_slots[b], kv_slot_elems * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_v_slots[b], kv_slot_elems * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemcpyAsync(d_k_slots[b], h_init.data(), kv_slot_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_v_slots[b], h_init.data(), kv_slot_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    }
    __nv_bfloat16 **d_k_ptrs = nullptr, **d_v_ptrs = nullptr;
    CHECK_CUDA(cudaMalloc(&d_k_ptrs, (size_t)B * sizeof(__nv_bfloat16*)));
    CHECK_CUDA(cudaMalloc(&d_v_ptrs, (size_t)B * sizeof(__nv_bfloat16*)));
    CHECK_CUDA(cudaMemcpyAsync(d_k_ptrs, d_k_slots.data(), (size_t)B * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_v_ptrs, d_v_slots.data(), (size_t)B * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, stream));

    const size_t split_rows = (size_t)B * Hq * 4u;
    float *d_sm = nullptr, *d_sl = nullptr, *d_so = nullptr;
    CHECK_CUDA(cudaMalloc(&d_sm, split_rows * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_sl, split_rows * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_so, split_rows * 128u * sizeof(float)));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    constexpr int kWarmup = 10;
    constexpr int kIters = 40;
    auto measure_us = [&](int mode) -> double {
        auto launch = [&]() {
            if (mode == 0) {
                launch_mg_attn_gated_batch(d_q, d_gate, d_k_ptrs, d_v_ptrs, d_out, d_pos, B, Hq, Hkv, HD, kv_cap, sliding_window, stream);
            } else if (mode == 1) {
                launch_mg_attn_gated_batch_gqa4(d_q, d_gate, d_k_ptrs, d_v_ptrs, d_out, d_pos, B, Hq, Hkv, HD, kv_cap, sliding_window, stream);
            } else {
                launch_mg_attn_gated_batch_gqa8_s4(d_q, d_gate, d_k_ptrs, d_v_ptrs, d_out, d_sm, d_sl, d_so, d_pos, B, Hq, Hkv, HD, kv_cap, sliding_window, stream);
            }
        };
        for (int i = 0; i < kWarmup; ++i) launch();
        cudaEvent_t ev0, ev1;
        CHECK_CUDA(cudaEventCreate(&ev0));
        CHECK_CUDA(cudaEventCreate(&ev1));
        CHECK_CUDA(cudaEventRecord(ev0, stream));
        for (int i = 0; i < kIters; ++i) launch();
        CHECK_CUDA(cudaEventRecord(ev1, stream));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        CHECK_CUDA(cudaEventDestroy(ev0));
        CHECK_CUDA(cudaEventDestroy(ev1));
        return (double)ms * 1000.0 / (double)kIters;
    };

    // Balanced ABCCBA x 3
    std::vector<double> t_nat, t_g4, t_g8;
    const int seq[6] = {0, 1, 2, 2, 1, 0};
    for (int rep = 0; rep < 3; ++rep) {
        for (int s = 0; s < 6; ++s) {
            const double us = measure_us(seq[s]);
            if (seq[s] == 0) t_nat.push_back(us);
            else if (seq[s] == 1) t_g4.push_back(us);
            else t_g8.push_back(us);
        }
    }
    const double m_nat = median_of(t_nat);
    const double m_g4 = median_of(t_g4);
    const double m_g8 = median_of(t_g8);
    printf("  C%-2d pos=%4d sw=%4d | native=%7.1f us | gqa4=%7.1f us (%.2fx) | gqa8_s4=%7.1f us (%.2fx vs nat, %.2fx vs gqa4) | 52L: %.2f -> %.2f -> %.2f ms\n",
           B, pos, sliding_window, m_nat, m_g4, m_nat / m_g4, m_g8, m_nat / m_g8, m_g4 / m_g8,
           m_nat * 52.0 / 1000.0, m_g4 * 52.0 / 1000.0, m_g8 * 52.0 / 1000.0);

    CHECK_CUDA(cudaFree(d_sm));
    CHECK_CUDA(cudaFree(d_sl));
    CHECK_CUDA(cudaFree(d_so));
    CHECK_CUDA(cudaFree(d_k_ptrs));
    CHECK_CUDA(cudaFree(d_v_ptrs));
    for (int b = 0; b < B; ++b) {
        CHECK_CUDA(cudaFree(d_k_slots[b]));
        CHECK_CUDA(cudaFree(d_v_slots[b]));
    }
    CHECK_CUDA(cudaFree(d_pos));
    CHECK_CUDA(cudaFree(d_out));
    CHECK_CUDA(cudaFree(d_q));
    CHECK_CUDA(cudaFree(d_gate));
}

} // namespace

int main() {
    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));
    uint64_t rng = 0x2026122700000001ULL;

    printf("=== Muse-Glimmer Multi-Slot Batch Attention Bitwise Parity & Edge Cases ===\n");
    bool ok = true;

    // 1. Small/odd/production batch sizes with mixed short + wrap positions
    for (int B : {2, 3, 4, 5, 7, 8, 16, 15, 31, 32, 64}) {
        std::vector<int32_t> pos(B), pos_wrap(B);
        for (int b = 0; b < B; ++b) {
            pos[b] = (b % 4 == 0) ? (b % 17) : (1850 + (b * 13) % 210);
            pos_wrap[b] = 2047 + (b * 19) % 500;
        }
        const bool do_graph = (B == 2 || B == 8 || B == 15 || B == 16 || B == 32);
        ok &= run_parity_case("sliding_wrap", B, 32, 2, 2112, 2048, pos, do_graph, do_graph ? &pos_wrap : nullptr, stream, rng).ok;
    }

    // 2. Full-attention layers (sliding_window=0) at long context (pos up to 4096)
    {
        std::vector<int32_t> pos16(16), pos15(15);
        for (int b = 0; b < 16; ++b) pos16[b] = 2048 + b * 127;
        for (int b = 0; b < 15; ++b) pos15[b] = 2048 + b * 127;
        ok &= run_parity_case("full_long_B16", 16, 32, 2, 4200, 0, pos16, true, nullptr, stream, rng).ok;
        ok &= run_parity_case("full_long_B15", 15, 32, 2, 4200, 0, pos15, true, nullptr, stream, rng).ok;
    }

    // 3. Aggressive non-power-of-2 kv_cap wrap (kv_cap < 32 tests inc_w = 32 % kv_cap)
    {
        std::vector<int32_t> pos_a = {0, 1, 3, 16, 17, 63, 64, 129};
        std::vector<int32_t> pos_b = {35, 36, 37, 73, 74, 148, 255, 511};
        ok &= run_parity_case("wrap_cap17", 8, 32, 2, 17, 16, pos_a, true, &pos_b, stream, rng).ok;
        ok &= run_parity_case("wrap_cap37", 8, 32, 2, 37, 32, pos_b, true, &pos_a, stream, rng).ok;
    }

    // 4. Varying q_per_kv (partial CTA groups)
    for (int qpk : {1, 2, 3, 4, 6, 8, 16}) {
        std::vector<int32_t> pos = {0, 15, 16, 65, 2049, 2500};
        ok &= run_parity_case("q_per_kv", 6, qpk * 2, 2, 2112, 2048, pos, false, nullptr, stream, rng).ok;
    }

    if (!ok) {
        fprintf(stderr, "FAIL: bitwise parity or nonfin check failed!\n");
        CHECK_CUDA(cudaStreamDestroy(stream));
        return 1;
    }

    printf("\n=== Paired ABCCBA Kernel Timing (distinct KV per slot, no L2 aliasing) ===\n");
    for (int B : {8, 16, 32, 64}) {
        run_abba_timing(B, 184, 2112, 2048, stream, rng);
        run_abba_timing(B, 1850, 2112, 2048, stream, rng);
        run_abba_timing(B, 2048, 2112, 2048, stream, rng);
        if (B <= 32) {
            run_abba_timing(B, 4096, 4200, 0, stream, rng);
        }
    }

    CHECK_CUDA(cudaStreamDestroy(stream));
    printf("\nALL PASSED.\n");
    return 0;
}
