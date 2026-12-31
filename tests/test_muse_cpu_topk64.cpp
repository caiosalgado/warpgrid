#include "models/muse_glimmer/cpu_topk64.hpp"
#include <cassert>
#include <iostream>
#include <limits>

int main() {
    using namespace ink;
    assert(!mg_cpu_topk64_enabled(nullptr) && !mg_cpu_topk64_enabled("") &&
           !mg_cpu_topk64_enabled("0") && !mg_cpu_topk64_enabled("11") &&
           mg_cpu_topk64_enabled("1"));
    for (int slots : {1, 16, 64}) {
        assert(mg_cpu_topk64_allowed(1, slots, 1, false, true));
        assert(!mg_cpu_topk64_allowed(2, slots, 1, false, true));
        assert(!mg_cpu_topk64_allowed(1, slots, 1, true, true));
        assert(!mg_cpu_topk64_allowed(1, slots, 2, false, true));
        assert(!mg_cpu_topk64_allowed(1, slots, 1, false, false));
    }
    constexpr int n = 202048;
    std::vector<float> logits(n);
    std::mt19937 data(19);
    int hits = 0;
    auto check = [&](float temp, float p, bool want) {
        auto fast = mg_try_topk64(logits.data(), n, temp, p, 64, 0, 0, nullptr);
        assert(!fast.empty() == want);
        if (!want) return;
        ++hits;
        auto ref = build_filtered_distribution(logits.data(), n, temp, p, 0, -1, 0, 64);
        assert(fast == ref);
        std::mt19937 a(42), b(42);
        for (int i = 0; i < 64; ++i) {
            assert(sample_from_distribution(ref, a) == sample_from_distribution(fast, b));
            assert(a == b);
        }
    };
    for (int i = 0; i < n; ++i) logits[i] = -float(i)/256;
    for (float temp : {0.1f, 0.7f, 1.f, 2.f}) {
        std::shuffle(logits.begin(), logits.end(), data);
        for (float p : {0.01f, 0.5f, 0.95f, 1.f}) check(temp, p, true);
    }
    std::sort(logits.begin(), logits.end(), std::greater<float>());
    for (int index : {1, 64}) {
        auto old = logits[index];
        logits[index] = logits[index-1];
        check(1, 1, false);
        logits[index] = old;
    }
    for (float bad : {std::numeric_limits<float>::quiet_NaN(),
                      std::numeric_limits<float>::infinity(),
                      -std::numeric_limits<float>::infinity()}) {
        float saved = logits.back();
        logits.back() = bad;
        check(1, 1, false);
        logits.back() = saved;
        check(bad, 1, false);
        check(1, bad, false);
    }
    check(0, 1, false);
    check(1, 0, false);
    check(0.00001f, 1, false);
    std::vector<std::pair<int32_t, float>> dry{{3, 1}};
    assert(mg_try_topk64(logits.data(), n, 1, 1, 64, 0, 0, &dry).empty());
    assert(mg_try_topk64(logits.data(), n, 1, 1, 64, 0, 1, nullptr).empty());
    assert(mg_try_topk64(logits.data(), n, 1, 1, 64, .1f, 0, nullptr).empty());
    assert(mg_try_topk64(logits.data(), n, 1, 1, 63, 0, 0, nullptr).empty());
    assert(mg_try_topk64(logits.data(), n-1, 1, 1, 64, 0, 0, nullptr).empty());

    // Opt-in solo prefill gate checks (default OFF, single-GPU non-PP CUDA Muse only).
    for (int slots : {1, 16, 64}) {
        assert(mg_prefill_cpu_topk64_allowed(slots, 1, false, n, n, true));
        assert(!mg_prefill_cpu_topk64_allowed(slots, 1, false, n, n, false));
        assert(!mg_prefill_cpu_topk64_allowed(slots, 2, false, n, n, true));
        assert(!mg_prefill_cpu_topk64_allowed(slots, 1, true, n, n, true));
        assert(!mg_prefill_cpu_topk64_allowed(slots, 1, false, n - 1, n - 1, true));
        assert(!mg_prefill_cpu_topk64_allowed(slots, 1, false, n, n - 1, true));
    }
    assert(!mg_prefill_cpu_topk64_allowed(0, 1, false, n, n, true));

    // Exact solo prefill sampling parity vs generic sample_token (distribution, IDs, RNG state).
    int prefill_hits = 0;
    for (int i = 0; i < n; ++i) logits[i] = -float(i) / 256.f;
    for (float temp : {0.1f, 0.7f, 1.f, 2.f}) {
        std::shuffle(logits.begin(), logits.end(), data);
        for (float p : {0.01f, 0.5f, 0.95f, 1.f}) {
            auto ref_dist = build_filtered_distribution(logits.data(), n, temp, p, 0.f, -1, 0.f, 64, 0.f, nullptr);
            auto fast_dist = mg_try_topk64(logits.data(), n, temp, p, 64, 0.f, 0.f, nullptr);
            assert(fast_dist == ref_dist);
            std::mt19937 rng_fast(12345), rng_ref(12345);
            for (int draw = 0; draw < 64; ++draw) {
                int32_t tok_fast = -1;
                const bool ok = mg_try_sample_prefill_topk64(
                    logits.data(), n, temp, p, 0.f, 64, 0.f,
                    false, false, false, false, true, rng_fast, tok_fast);
                assert(ok);
                const int32_t tok_ref = sample_token(logits, temp, p, rng_ref, 0.f, -1, 0.f, 64, 0.f);
                assert(tok_fast == tok_ref);
                assert(rng_fast == rng_ref);
            }
            ++prefill_hits;
        }
    }

    // Negative / fallback checks: every rejection must return false, leave out_tok and rng
    // untouched, and match sample_token identically on fallback.
    auto check_prefill_fallback = [&](const float* ptr, int vocab, float temp, float top_p,
                                      float eff_softcap, int top_k, float min_p,
                                      bool gram_con, bool gram_act, bool pen_act,
                                      bool ret_lp, bool allowed) {
        std::mt19937 rng_fast(777), rng_before(777), rng_ref(777);
        int32_t out_tok = -999;
        const bool ok = mg_try_sample_prefill_topk64(
            ptr, vocab, temp, top_p, eff_softcap, top_k, min_p,
            gram_con, gram_act, pen_act, ret_lp, allowed, rng_fast, out_tok);
        assert(!ok);
        assert(out_tok == -999);
        assert(rng_fast == rng_before);
        if (ptr && vocab > 0 && std::isfinite(eff_softcap)) {
            const int32_t fb_tok = sample_token(ptr, vocab, temp, top_p, rng_fast,
                                                eff_softcap, -1, 0.f, top_k, min_p);
            const int32_t ref_tok = sample_token(ptr, vocab, temp, top_p, rng_ref,
                                                 eff_softcap, -1, 0.f, top_k, min_p);
            assert(fb_tok == ref_tok);
            assert(rng_fast == rng_ref);
        }
    };
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    check_prefill_fallback(logits.data(), n, 1.f, 0.95f, 0.f, 64, 0.f, false, false, false, false, false);
    check_prefill_fallback(logits.data(), n, 1.f, 0.95f, 20.f, 64, 0.f, false, false, false, false, true);
    check_prefill_fallback(logits.data(), n, 1.f, 0.95f, -1.f, 64, 0.f, false, false, false, false, true);
    check_prefill_fallback(logits.data(), n, 1.f, 0.95f, qnan, 64, 0.f, false, false, false, false, true);
    check_prefill_fallback(logits.data(), n, 1.f, 0.95f, 0.f, 64, 0.f, true, false, false, false, true);
    check_prefill_fallback(logits.data(), n, 1.f, 0.95f, 0.f, 64, 0.f, false, true, false, false, true);
    check_prefill_fallback(logits.data(), n, 1.f, 0.95f, 0.f, 64, 0.f, false, false, true, false, true);
    check_prefill_fallback(logits.data(), n, 1.f, 0.95f, 0.f, 64, 0.f, false, false, false, true, true);
    check_prefill_fallback(logits.data(), n, 1.f, 0.95f, 0.f, 0, 0.f, false, false, false, false, true);
    check_prefill_fallback(logits.data(), n, 1.f, 0.95f, 0.f, 63, 0.f, false, false, false, false, true);
    check_prefill_fallback(logits.data(), n, 1.f, 0.95f, 0.f, 65, 0.f, false, false, false, false, true);
    check_prefill_fallback(logits.data(), n, 0.f, 0.95f, 0.f, 64, 0.f, false, false, false, false, true);
    check_prefill_fallback(logits.data(), n, 1.f, 0.95f, 0.f, 64, 0.05f, false, false, false, false, true);
    check_prefill_fallback(logits.data(), n - 1, 1.f, 0.95f, 0.f, 64, 0.f, false, false, false, false, true);
    check_prefill_fallback(nullptr, n, 1.f, 0.95f, 0.f, 64, 0.f, false, false, false, false, true);

    std::sort(logits.begin(), logits.end(), std::greater<float>());
    for (int index : {1, 64}) {
        const float old = logits[index];
        logits[index] = logits[index - 1];
        check_prefill_fallback(logits.data(), n, 1.f, 1.f, 0.f, 64, 0.f, false, false, false, false, true);
        logits[index] = old;
    }
    for (float bad : {qnan, std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()}) {
        const float saved = logits.back();
        logits.back() = bad;
        check_prefill_fallback(logits.data(), n, 1.f, 1.f, 0.f, 64, 0.f, false, false, false, false, true);
        logits.back() = saved;
    }

    std::cout << hits << " exact distributions, " << hits * 64 << " matching decode token/RNG draws, "
              << prefill_hits << " exact prefill distributions, " << prefill_hits * 64
              << " matching prefill token/RNG draws\n";
}
