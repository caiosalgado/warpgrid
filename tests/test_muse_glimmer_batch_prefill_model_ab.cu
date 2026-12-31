// Real-model single-GPU validation + ABBA timing for opt-in WARPGRID_MG_BATCH_PREFILL=1
// on Muse-Glimmer-1.5-30B-NVFP4 (default OFF, single-GPU, no PP/TP/DFlash2, max_slots >= 2):
//   1. Negative controls:
//      - env unset -> batch_prefill_enabled() == false
//      - max_slots=1 with env="1" or "nvfp4" -> batch_prefill_enabled() == false (C1 protected)
//      - K=1 call -> delegates to serial forward_logits/forward_and_greedy (0 batch_prefill_calls, 0 bit diffs)
//   2. Parity + KV-cache integrity (serial per-slot vs batched prefill + subsequent T=1 decode):
//      - Heterogeneous short batch (K=4, lens {24, 32, 48, 60}, T_total=164 < 256, with pre-populated
//        prefix on 2 slots to test start_pos > 0): checks logits + greedy + next T=1 decode step.
//      - Compare exact against serial for C8x154 and C4x256.
//      - Compare packed BF16 against exact for short, mixed and boundary cases.
//   3. ABBA timing (exact vs packed after parity, serial vs exact).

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
    if (V == 0) {
        r.nonfin = 1;
        return r;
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
        const double pa = std::exp(lp);
        const double pb = std::exp(lq);
        l1 += std::abs(pa - pb);
        if (pa > 1e-12) kl += pa * (lp - lq);
    }
    r.kl = kl;
    r.l1 = l1;
    return r;
}

double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t m = v.size() / 2;
    return (v.size() & 1u) ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

void run_parity_batch(
    ink::MuseGlimmerModel& model,
    const char* tag,
    const std::vector<int>& prefix_lens,
    const std::vector<int>& suffix_lens,
    const std::vector<int32_t>& tokens,
    bool require_zero_ulp,
    int& failures, bool compare_exact = false, bool expect_pack = false) {
    const int K = (int)suffix_lens.size();
    const size_t V = (size_t)model.cfg.vocab_size;

    std::vector<int> slots(K), starts(K), offsets(K);
    std::vector<int32_t> flat_toks;
    int T_total = 0;
    for (int i = 0; i < K; ++i) {
        slots[i] = i;
        starts[i] = prefix_lens[i];
        offsets[i] = T_total;
        const int base_off = i * 512 + prefix_lens[i];
        flat_toks.insert(flat_toks.end(),
                         tokens.begin() + base_off,
                         tokens.begin() + base_off + suffix_lens[i]);
        T_total += suffix_lens[i];
    }

    auto prepare = [&]() {
        for (int i = 0; i < K; ++i) {
            model.reset_cache(slots[i]);
            if (prefix_lens[i] > 0)
                (void)model.forward_and_greedy(tokens.data() + i * 512, prefix_lens[i], 0, slots[i]);
        }
    };
    std::vector<std::vector<float>> ref_pf_logits(K), ref_dec_logits(K);
    prepare();
    if (compare_exact) {
        model.pack_bf16_prefill = false;
        std::vector<float> flat;
        model.forward_batch_prefill_logits(
            flat_toks.data(), offsets.data(), suffix_lens.data(), slots.data(), starts.data(), K, T_total, flat);
        if (flat.size() != K * V) { ++failures; return; }
        for (int i = 0; i < K; ++i)
            ref_pf_logits[i].assign(flat.begin() + i * V, flat.begin() + (i + 1) * V);
        model.pack_bf16_prefill = true;
    }
    for (int i = 0; i < K; ++i) {
        const int base_off = i * 512;
        if (!compare_exact)
            model.forward_logits(tokens.data() + base_off + prefix_lens[i], suffix_lens[i],
                                 prefix_lens[i], ref_pf_logits[i], slots[i]);
        const int next_pos = prefix_lens[i] + suffix_lens[i];
        model.forward_logits(tokens.data() + base_off + next_pos, 1, next_pos, ref_dec_logits[i], slots[i]);
    }

    prepare();
    const uint64_t packed_before = model.packed_prefill_projections;
    const uint64_t calls_before = model.batch_prefill_calls;
    std::vector<float> bp_logits_flat;
    model.forward_batch_prefill_logits(
        flat_toks.data(), offsets.data(), suffix_lens.data(), slots.data(), starts.data(), K, T_total, bp_logits_flat);
    const uint64_t calls_delta = model.batch_prefill_calls - calls_before;
    if (bp_logits_flat.size() != K * V) { ++failures; return; }

    std::vector<std::vector<float>> bp_dec_logits(K);
    for (int i = 0; i < K; ++i) {
        const int base_off = i * 512;
        const int next_pos = prefix_lens[i] + suffix_lens[i];
        model.forward_logits(tokens.data() + base_off + next_pos, 1, next_pos, bp_dec_logits[i], slots[i]);
    }

    // Also verify greedy API matches logits argmax
    prepare();
    std::vector<int32_t> bp_greedy(K, -1);
    model.forward_batch_prefill_greedy(
        flat_toks.data(), offsets.data(), suffix_lens.data(), slots.data(), starts.data(), K, T_total, bp_greedy.data());

    int nonfin = 0;
    int pf_top1_eq = 0, dec_top1_eq = 0, greedy_eq_bp_logits = 0;
    size_t max_pf_bdiff = 0, max_dec_bdiff = 0;
    double max_pf_kl = 0.0, max_pf_l1 = 0.0, max_dec_kl = 0.0, max_dec_l1 = 0.0;
    for (int i = 0; i < K; ++i) {
        const float* row = bp_logits_flat.data() + (size_t)i * V;
        const LogitCmp cpf = compare_logits(ref_pf_logits[i].data(), row, V);
        const LogitCmp cdec = compare_logits(ref_dec_logits[i].data(), bp_dec_logits[i].data(), V);
        nonfin += cpf.nonfin + cdec.nonfin;
        if (cpf.top1_a == cpf.top1_b) ++pf_top1_eq;
        if (cdec.top1_a == cdec.top1_b) ++dec_top1_eq;
        if (bp_greedy[i] == cpf.top1_b) ++greedy_eq_bp_logits;
        max_pf_bdiff = std::max(max_pf_bdiff, cpf.bit_diff);
        max_dec_bdiff = std::max(max_dec_bdiff, cdec.bit_diff);
        max_pf_kl = std::max(max_pf_kl, cpf.kl);
        max_pf_l1 = std::max(max_pf_l1, cpf.l1);
        max_dec_kl = std::max(max_dec_kl, cdec.kl);
        max_dec_l1 = std::max(max_dec_l1, cdec.l1);
    }

    const uint64_t exp_calls = (K >= 2) ? 1ull : 0ull;
    const auto packed_delta = model.packed_prefill_projections - packed_before;
    // Two API calls (logits and greedy), each packing gate and up per layer.
    const uint64_t expected_packed = expect_pack ? 4ull * model.cfg.num_hidden_layers : 0ull;
    const bool ok = packed_delta == expected_packed && calls_delta == exp_calls &&
                    nonfin == 0 && greedy_eq_bp_logits == K &&
                    (!require_zero_ulp || (max_pf_bdiff == 0 && max_dec_bdiff == 0));

    printf("[parity] %-18s K=%2d T=%4d calls=%llu/%llu packed=%llu/%llu nonfin=%d pf_top1=%d/%d dec_top1=%d/%d "
           "pf_bdiff=%zu dec_bdiff=%zu pf_kl=%.6f dec_kl=%.6f greedy_eq=%d/%d -> %s\n",
           tag, K, T_total, (unsigned long long)calls_delta, (unsigned long long)exp_calls,
           (unsigned long long)packed_delta, (unsigned long long)expected_packed,
           nonfin, pf_top1_eq, K, dec_top1_eq, K, max_pf_bdiff, max_dec_bdiff,
           max_pf_kl, max_dec_kl, greedy_eq_bp_logits, K, ok ? "PASS" : "FAIL");
    if (!ok) ++failures;
}

void run_abba_timing(
    ink::MuseGlimmerModel& model,
    const char* tag,
    int K,
    int seq_len,
    const std::vector<int32_t>& tokens, bool compare_exact = false) {
    std::vector<int> slots(K), starts(K, 0), offsets(K), lens(K, seq_len);
    std::vector<int32_t> flat_toks;
    flat_toks.reserve((size_t)K * (size_t)seq_len);
    for (int i = 0; i < K; ++i) {
        slots[i] = i;
        offsets[i] = i * seq_len;
        const int base_off = i * 512;
        flat_toks.insert(flat_toks.end(), tokens.begin() + base_off, tokens.begin() + base_off + seq_len);
    }
    const int T_total = K * seq_len;
    std::vector<int32_t> out_ids(K, 0);

    auto measure_serial = [&]() -> double {
        CHECK_CUDA(cudaStreamSynchronize(model.stream));
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < K; ++i) {
            out_ids[i] = model.forward_and_greedy(tokens.data() + i * 512, seq_len, 0, slots[i]);
        }
        CHECK_CUDA(cudaStreamSynchronize(model.stream));
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };
    auto measure_batched = [&]() -> double {
        CHECK_CUDA(cudaStreamSynchronize(model.stream));
        const auto t0 = std::chrono::steady_clock::now();
        model.forward_batch_prefill_greedy(
            flat_toks.data(), offsets.data(), lens.data(), slots.data(), starts.data(), K, T_total, out_ids.data());
        CHECK_CUDA(cudaStreamSynchronize(model.stream));
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    auto measure = [&](bool candidate) {
        if (compare_exact) model.pack_bf16_prefill = candidate;
        return (compare_exact || candidate) ? measure_batched() : measure_serial();
    };
    // Warmup
    (void)measure(false);
    (void)measure(true);

    std::vector<double> t_ser, t_bat;
    const int order[4] = {0, 1, 1, 0};
    for (int rep = 0; rep < 3; ++rep) {
        for (int arm : order) {
            if (arm == 0) t_ser.push_back(measure(false));
            else t_bat.push_back(measure(true));
        }
    }
    const double ms_ser = median_of(t_ser);
    const double ms_bat = median_of(t_bat);
    printf("[timing] %-18s K=%2d x %3d (T=%4d) | %s=%7.2f ms (%6.0f tok/s) | %s=%7.2f ms (%6.0f tok/s) | %.2fx\n",
           tag, K, seq_len, T_total,
           compare_exact ? "exact" : "serial", ms_ser, (double)T_total / (ms_ser / 1000.0),
           compare_exact ? "packed" : "batched", ms_bat, (double)T_total / (ms_bat / 1000.0),
           ms_ser / ms_bat);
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

    int failures = 0;
    unsetenv("WARPGRID_MG_COLD_SLOTS");
    unsetenv("WARPGRID_MG_PREFILL_BF16_PACK");

    // 1. Negative controls: unset and max_slots=1 with "1" or "nvfp4"
    {
        unsetenv("WARPGRID_MG_BATCH_PREFILL");
        auto m_unset = std::make_unique<ink::MuseGlimmerModel>();
        m_unset->load(model_dir, 2048, 2048, 4);
        const bool ok_unset = m_unset->retain_inplace_prefix() && !m_unset->batch_prefill_enabled() && !m_unset->pack_bf16_prefill;
        printf("[neg_ctrl] unset max_slots=4 enabled=%d -> %s\n", (int)m_unset->batch_prefill_enabled(), ok_unset ? "PASS" : "FAIL");
        if (!ok_unset) ++failures;
        m_unset.reset();
        CHECK_CUDA(cudaDeviceSynchronize());

        setenv("WARPGRID_MG_COLD_SLOTS", "1", 1);
        for (const char* mode : {"1", "nvfp4"}) {
            setenv("WARPGRID_MG_BATCH_PREFILL", mode, 1);
            auto m_c1 = std::make_unique<ink::MuseGlimmerModel>();
            m_c1->load(model_dir, 2048, 2048, 1);
            using Mode = ink::MuseGlimmerModel::MgBatchPrefillMode;
            const bool ok_c1 = !m_c1->batch_prefill_enabled() && !m_c1->retain_inplace_prefix() &&
                m_c1->batch_prefill_mode == (mode[0] == '1' ? Mode::Exact : Mode::PackedNvfp4);
            printf("[neg_ctrl] env=%s max_slots=1 enabled=%d -> %s\n", mode,
                   (int)m_c1->batch_prefill_enabled(), ok_c1 ? "PASS" : "FAIL");
            if (!ok_c1) ++failures;
            m_c1.reset();
            CHECK_CUDA(cudaDeviceSynchronize());
        }
    }

    // 2. Positive multi-slot validation (max_slots=16, max_chunk=2048)
    setenv("WARPGRID_MG_BATCH_PREFILL", "1", 1);
    setenv("WARPGRID_MG_PREFILL_BF16_PACK", "1", 1);
    auto model = std::make_unique<ink::MuseGlimmerModel>();
    model->load(model_dir, 4096, 2048, 16);
    if (!model->batch_prefill_enabled()) {
        fprintf(stderr, "FAIL: batch_prefill_enabled() expected true for max_slots=16 env=1\n");
        ++failures;
    }

    if (!model->pack_bf16_prefill) ++failures;
    const int original_min_b = model->decode_lt_lm_head_min_b;
    model->decode_lt_lm_head_min_b = 1;
    if (model->batch_prefill_enabled()) ++failures;
    model->decode_lt_lm_head_min_b = original_min_b;
    model->pack_bf16_prefill = false;
    std::vector<int32_t> tokens(16 * 512);
    for (size_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = 100 + (int32_t)((i * 7919 + 137) % 30000);
    }

    // Hold tokens fixed and vary only the partition or the previous suffix.
    const size_t vocab = model->cfg.vocab_size;
    auto compare = [&](const char* name, const std::vector<float>& a,
                       const std::vector<float>& b, size_t rows, bool exact) {
        if (a.size() != rows*vocab || b.size() != a.size()) { ++failures; return; }
        for (size_t i = 0; i < rows; ++i) {
            auto r = compare_logits(a.data()+i*vocab, b.data()+i*vocab, vocab);
            printf("[probe] %s row=%zu diff=%zu max=%g kl=%g top=%d/%d\n",
                   name, i, r.bit_diff, r.max_abs, r.kl, r.top1_a, r.top1_b);
            if (r.nonfin || (exact && r.bit_diff)) ++failures;
        }
    };
    auto serial = [&](int prefix, bool overwrite, bool same_shape = false) {
        model->reset_cache(0);
        std::vector<float> logits;
        if (prefix) {
            auto previous = tokens;
            if (overwrite) std::fill(previous.begin()+prefix, previous.begin()+189, 12345);
            model->forward_logits(previous.data(), (overwrite || same_shape) ? 189 : prefix, 0, logits, 0);
        }
        model->forward_logits(tokens.data()+prefix, 189-prefix, prefix, logits, 0);
        return logits;
    };
    const size_t stride = size_t(model->cfg.num_key_value_heads)*model->cfg.head_dim;
    auto snapshot = [&]() {
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<uint16_t> data(2*189*stride*model->layers.size());
        size_t off = 0;
        for (size_t l = 0; l < model->layers.size(); ++l) {
            for (auto* cache : {model->slots[0].k_caches[l], model->slots[0].v_caches[l]}) {
                CHECK_CUDA(cudaMemcpy(data.data()+off, cache, 189*stride*sizeof(uint16_t), cudaMemcpyDeviceToHost));
                off += 189*stride;
            }
        }
        return data;
    };
    const auto full = serial(0, false);
    const auto full_kv = snapshot();
    auto first_diff = [&](const char* label, int begin, int end) {
        const auto current = snapshot();
        for (size_t i = 0; i < 2*model->layers.size(); ++i) {
            const auto off = (189*i+begin)*stride;
            if (std::memcmp(full_kv.data()+off, current.data()+off, (end-begin)*stride*sizeof(uint16_t))) {
                printf("[probe] %s first=%zu %c\n", label, i/2, i%2 ? 'V' : 'K');
                return;
            }
        }
        printf("[probe] %s equal\n", label);
    };
    for (int n : {32, 33}) {
        printf("[probe] prefix=%d\n", n);
        const auto split = serial(n, false);
        first_diff("split-prefix", 0, n);
        first_diff("split-suffix", n, 189);
        const auto control = serial(n, false, true);
        compare("split-control", split, control, 1, false);
        const auto reused = serial(n, true);
        compare("same-shape-suffix", control, reused, 1, true);
        first_diff("reuse-prefix", 0, n);
        first_diff("reuse-suffix", n, 189);
        compare("full-reused", full, reused, 1, false);
        compare("full-split", full, split, 1, false);
        compare("split-reused", split, reused, 1, false);
        compare("reused-repeat", reused, serial(n, true), 1, true);
    }
    if (std::getenv("WARPGRID_MG_PREFILL_RESIDENT_MIB")) {
        auto grouped = [&]() {
            model->pack_bf16_prefill = true;
            const int offsets[]{0,189}, lengths[]{189,154}, slots[]{0,1}, starts[]{0,0};
            model->reset_cache(0);
            model->reset_cache(1);
            std::vector<float> out, next;
            model->forward_batch_prefill_logits(tokens.data(), offsets, lengths, slots, starts, 2, 343, out);
            model->forward_logits(tokens.data()+189, 1, 189, next, 0);
            out.insert(out.end(), next.begin(), next.end());
            model->pack_bf16_prefill = false;
            return out;
        };
        const auto packed = grouped();
        auto saved = model->layers;
        size_t count = 0, bytes = 0;
        bool fits = false;
        for (auto& l : model->layers) {
            for (auto* w : {&l.q_proj, &l.k_proj, &l.v_proj, &l.gate_proj, &l.o_proj,
                            &l.mlp_gate_proj, &l.mlp_up_proj, &l.mlp_down_proj}) {
                const size_t size = size_t(w->N)*w->K*sizeof(__nv_bfloat16);
                fits |= w->fp4 && w->sc && size && size <= model->resident_budget_bytes;
                if (w->resident) {
                    ++count;
                    bytes += size;
                }
                w->resident = nullptr;
            }
        }
        printf("[probe] resident=%zu\n", count);
        if ((count != 0) != fits || bytes > model->resident_budget_bytes) ++failures;
        compare("resident-serial", full, serial(0, false), 1, true);
        compare("resident-packed-next", packed, grouped(), 3, true);
        model->layers.swap(saved);
    }

    // The final 257 rows would occupy 272 rows at offset 1791.
    {
        const int offsets[]{0, 1536, 1791}, lengths[]{1536, 255, 257};
        const int slots[]{0, 1, 2}, starts[]{0, 0, 0};
        auto check_invalid = [&](const int* off, const int* len, const int* ids, int total) {
            try {
                model->forward_batch_prefill_gpu(tokens.data(), off, len, ids, starts, 3, total);
            } catch (const std::runtime_error& e) {
                if (std::strstr(e.what(), "invalid sequence slice")) return;
            }
            ++failures;
        };
        check_invalid(offsets, lengths, slots, 2048);
        const int valid[]{0, 128, 256}, equal[]{128, 128, 128};
        const int repeated[]{0, 1, 0}, overlap[]{0, 127, 256};
        check_invalid(valid, equal, repeated, 384);
        check_invalid(overlap, equal, slots, 384);
        check_invalid(valid, equal, slots, 385);
    }

    printf("\n=== Mode: EXACT (0 ULP dequant-reuse, WARPGRID_MG_BATCH_PREFILL=1|exact) ===\n");
    run_parity_batch(*model, "exact_k1_fallback", {0},              {154},                                       tokens, true, failures);
    run_parity_batch(*model, "exact_het_lt256",   {0, 32, 0, 64},   {24, 32, 48, 60},                            tokens, true, failures);
    run_parity_batch(*model, "exact_c8_154",      {0, 0, 0, 0, 0, 0, 0, 0}, {154, 154, 154, 154, 154, 154, 154, 154}, tokens, true, failures);
    run_parity_batch(*model, "exact_c4_256",      {0, 0, 0, 0},     {256, 256, 256, 256},                        tokens, true, failures);

    // Compare against the same grouped exact path, including the first decode after KV writes.
    run_parity_batch(*model, "pack_k1", {0}, {154}, tokens, true, failures, true);
    run_parity_batch(*model, "pack_small", {0, 0}, {16, 154}, tokens, true, failures, true);
    run_parity_batch(*model, "pack_long", {0, 0}, {154, 256}, tokens, true, failures, true);
    run_parity_batch(*model, "pack_edges", {0, 32}, {17, 255}, tokens, true, failures, true);
    run_parity_batch(*model, "pack_het", {0, 32, 0, 64}, {24, 32, 48, 60}, tokens, true, failures, true);
    run_parity_batch(*model, "pack_lower", {0, 32}, {127, 255}, tokens, true, failures, true);
    run_parity_batch(*model, "pack_mlp_edges", {0, 32}, {128, 255}, tokens, true, failures, true, true);
    run_parity_batch(*model, "pack_mlp_het", {0, 32, 0, 64}, {151, 156, 153, 162}, tokens, true, failures, true, true);
    for (int k : {4, 8, 13}) {
        run_parity_batch(*model, "pack_154", std::vector<int>(k), std::vector<int>(k, 154),
                         tokens, true, failures, true, true);
    }
    if (!failures) {
        for (int k : {4, 8, 13}) run_abba_timing(*model, "pack_154", k, 154, tokens, true);
    }
    model->pack_bf16_prefill = false;

    printf("\n=== Paired ABBA Prefill Timing: EXACT (0 ULP) ===\n");
    run_abba_timing(*model, "exact_c8_154",  8,  154, tokens);
    run_abba_timing(*model, "exact_c13_154", 13, 154, tokens);
    run_abba_timing(*model, "exact_c4_256",  4,  256, tokens);

    if (model->use_nvfp4_tc_attn && model->use_nvfp4_tc_prefill) {
        // Report drift against serial. Quantization is not an exact mode.
        model->batch_prefill_mode = ink::MuseGlimmerModel::MgBatchPrefillMode::PackedNvfp4;
        const auto before = model->nvfp4_prefill_layers;
        run_parity_batch(*model, "nvfp4_single", {0}, {154}, tokens, true, failures);
        run_parity_batch(*model, "nvfp4_ineligible", {0, 0}, {127, 154}, tokens, true, failures);
        if (model->nvfp4_prefill_layers != before) ++failures;
        run_parity_batch(*model, "nvfp4_drift", {0, 32}, {128, 255}, tokens, false, failures);
        const int offsets[]{0, 128}, lengths[]{128, 255}, slots[]{0, 1}, starts[]{0, 0};
        auto isolate = [&](const std::vector<int32_t>& input) {
            model->reset_cache(0);
            model->reset_cache(1);
            std::vector<float> logits;
            model->forward_batch_prefill_logits(input.data(), offsets, lengths, slots, starts, 2, 383, logits);
            return logits;
        };
        const auto baseline = isolate(tokens);
        auto changed = tokens;
        std::fill_n(changed.begin(), 128, 12345);
        const auto perturb = isolate(changed);
        const size_t v = model->cfg.vocab_size;
        const bool isolated = baseline.size() == 2*v && perturb.size() == 2*v &&
            std::memcmp(baseline.data(), perturb.data(), v*sizeof(float)) != 0 &&
            std::memcmp(baseline.data()+v, perturb.data()+v, v*sizeof(float)) == 0;
        const auto count = model->nvfp4_prefill_layers - before;
        printf("[nvfp4] isolated=%d layers=%llu\n", int(isolated), (unsigned long long)count);
        if (!isolated || count != 4ull * model->cfg.num_hidden_layers) ++failures;
    }

    model.reset();
    CHECK_CUDA(cudaDeviceSynchronize());

    if (failures == 0) {
        printf("\nPASS: test_muse_glimmer_batch_prefill_model_ab\n");
        return 0;
    }
    printf("\nFAIL: test_muse_glimmer_batch_prefill_model_ab (failures=%d)\n", failures);
    return 1;
}
