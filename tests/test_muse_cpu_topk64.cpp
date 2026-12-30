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
    std::cout << hits << " exact distributions, " << hits*64 << " matching token/RNG draws\n";
}
