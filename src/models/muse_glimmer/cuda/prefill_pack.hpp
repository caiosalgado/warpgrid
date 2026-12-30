#pragma once

namespace ink {

// Decimal MiB only. Reserve 8 GiB for graphs and late runtime allocations.
constexpr unsigned long long mg_resident_bytes(const char* mib, unsigned long long free_bytes) {
    if (!mib) return 0;
    unsigned value = 0;
    for (; *mib; ++mib) {
        if (*mib < '0' || *mib > '9') return 0;
        value = value * 10 + (*mib - '0');
        if (value > 61440) return 0;
    }
    constexpr auto reserve = 8ull << 30;
    if (free_bytes <= reserve) return 0;
    const auto requested = 1ull * value << 20;
    return requested < free_bytes - reserve ? requested : free_bytes - reserve;
}


// cuBLASLt writes a multiple of 16 rows starting at each slice offset.
// Unaligned large slices must stay on the serial path with its own padding.
constexpr bool mg_prefill_slice_supported(int rows) {
    return rows > 0 && (rows < 256 || rows % 16 == 0);
}

constexpr bool mg_prefill_cache_supported(bool int2, bool kvqsa) {
    return !int2 && !kvqsa;
}

// Only collapse a complete partition. A single short or long outlier keeps
// the entire batch on its original per-slot projection paths.
constexpr bool mg_can_pack_bf16(const int* offsets, const int* lens, int count, int total) {
    if (count < 2 || total <= 0) return false;
    int end = 0;
    for (int i = 0; i < count; ++i) {
        if (offsets[i] != end || lens[i] < 128 || lens[i] >= 256 || lens[i] > total - end)
            return false;
        end += lens[i];
    }
    return end == total;
}

// The whole batch is padded once. No per-slice Lt output is written.
constexpr bool mg_can_pack_nvfp4(bool requested, bool attn, bool mlp,
                                 const int* offsets, const int* lens, int count, int total) {
    return requested && attn && mlp && mg_can_pack_bf16(offsets, lens, count, total);
}

} // namespace ink
