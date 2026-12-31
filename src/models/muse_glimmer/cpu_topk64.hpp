#pragma once
#include "sampling.hpp"
#include <array>
#include <cstdlib>

namespace ink {

inline bool mg_cpu_topk64_enabled(const char* value) {
    return value && value[0] == '1' && value[1] == '\0';
}

inline bool mg_cpu_topk64_allowed(int batch, int slots, int tp, bool pp, bool enabled) {
    return enabled && batch == 1 && slots >= 1 && tp == 1 && !pp;
}

using MgDistribution = std::vector<std::pair<double, int32_t>>;

// As in 467879a, retain the first excluded candidate to check the cutoff.
// Return empty for generic sampling. No path here consumes the RNG.
inline MgDistribution mg_try_topk64(
    const float* logits, int vocab, float temp, float top_p, int top_k, float min_p,
    float bias, const std::vector<std::pair<int32_t, float>>* dry) {
    if (!logits || vocab != 202048 || top_k != 64 || !(temp > 0.f) ||
        !std::isfinite(temp) || !(top_p > 0.f && top_p <= 1.f) ||
        min_p != 0.f || bias != 0.f || (dry && !dry->empty())) return {};
    const float inv = 1.f / temp;
    if (!std::isfinite(inv) || inv <= 0.f) return {};

    struct Entry { float value; int32_t id; };
    std::array<Entry, 65> heap;
    auto greater = [](Entry a, Entry b) { return a.value > b.value; };
    for (int i = 0; i < 65; ++i) {
        if (!std::isfinite(logits[i])) return {};
        heap[i] = {logits[i], i};
    }
    std::make_heap(heap.begin(), heap.end(), greater);
    for (int i = 65; i < vocab; ++i) {
        const float v = logits[i];
        if (!std::isfinite(v)) return {};
        if (v <= heap.front().value) continue;
        std::pop_heap(heap.begin(), heap.end(), greater);
        heap.back() = {v, i};
        std::push_heap(heap.begin(), heap.end(), greater);
    }
    std::sort_heap(heap.begin(), heap.end(), greater);
    // Match the reference float subtraction and double exponent. Require
    // strictly ordered weights even after rounding, including ranks 64/65.
    MgDistribution probs;
    probs.reserve(64);
    double sum = 0;
    for (int i = 0; i < 65; ++i) {
        const double w = std::exp(double(heap[i].value - heap[0].value) * double(inv));
        if (!(w > 0) || (i && !(probs.back().first > w))) return {};
        if (i < 64) {
            probs.emplace_back(w, heap[i].id);
            sum += w;
        }
    }
    if (top_p < 1.f) {
        double cum = 0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i].first / sum;
            if (cum >= double(top_p)) {
                probs.resize(i+1);
                break;
            }
        }
        sum = 0;
        for (const auto& kv : probs) sum += kv.first;
    }
    const double scale = 1.0 / sum;
    for (auto& kv : probs) kv.first *= scale;
    return probs;
}

inline bool mg_prefill_cpu_topk64_allowed(
    int slots, int tp, bool pp, int vocab, int unpadded_vocab, bool enabled) {
    return enabled && slots >= 1 && tp == 1 && !pp &&
           vocab == 202048 && unpadded_vocab == vocab;
}

// Exact opt-in solo prefill fast path for CUDA Muse-Glimmer (softcap already
// applied on GPU in model.cu:341 so eff_softcap == 0.0f). Never consumes rng
// when returning false so caller can fall back to generic sample_token.
inline bool mg_try_sample_prefill_topk64(
    const float* logits, int vocab, float temp, float top_p, float eff_softcap,
    int top_k, float min_p, bool grammar_constraining, bool grammar_active,
    bool penalty_active, bool return_logprobs, bool model_allowed,
    std::mt19937& rng, int32_t& out_tok) {
    if (!model_allowed || eff_softcap != 0.0f ||
        grammar_constraining || grammar_active ||
        penalty_active || return_logprobs) {
        return false;
    }
    const auto dist = mg_try_topk64(logits, vocab, temp, top_p, top_k, min_p, 0.0f, nullptr);
    if (dist.empty()) return false;
    out_tok = sample_from_distribution(dist, rng);
    return true;
}

} // namespace ink
