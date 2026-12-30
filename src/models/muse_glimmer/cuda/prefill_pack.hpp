#pragma once

namespace ink {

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
