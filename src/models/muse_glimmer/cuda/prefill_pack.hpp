#pragma once
#include <cstdint>
#include <cstring>

namespace ink {

enum class MgBatchPrefillMode : uint8_t {
    Off = 0,
    Exact = 1,
    PackedNvfp4 = 2,
    Nvfp4Ffn = 3,
};

inline MgBatchPrefillMode mg_parse_batch_prefill_mode(const char* ev) {
    if (!ev || ev[0] == '\0') return MgBatchPrefillMode::Off;
    if (std::strcmp(ev, "1") == 0 || std::strcmp(ev, "exact") == 0) {
        return MgBatchPrefillMode::Exact;
    }
    if (std::strcmp(ev, "nvfp4") == 0) {
        return MgBatchPrefillMode::PackedNvfp4;
    }
    if (std::strcmp(ev, "nvfp4_ffn") == 0) {
        return MgBatchPrefillMode::Nvfp4Ffn;
    }
    return MgBatchPrefillMode::Off;
}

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

// Nvfp4Ffn packs the entire batch into one M=T_total projection (padded once at batch level
// for FFN cuBLASLt and exact BF16 GEMM for attention), so any slice length > 0 is supported.
constexpr bool mg_prefill_slice_supported_mode(int rows, MgBatchPrefillMode mode) {
    if (mode == MgBatchPrefillMode::Nvfp4Ffn) return rows > 0;
    return mg_prefill_slice_supported(rows);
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

// Hybrid FFN-only NVFP4 packed prefill: exact packed BF16 attention + packed NVFP4 FFN.
// Relaxes the [128, 255] per-slice cap so whole prompts of any length <= max_chunk pack in 1 wave.
constexpr bool mg_can_pack_nvfp4_ffn(bool requested, bool mlp,
                                     const int* offsets, const int* lens, int count, int total) {
    if (!requested || !mlp || count < 2 || total <= 0) return false;
    int end = 0;
    for (int i = 0; i < count; ++i) {
        if (offsets[i] != end || lens[i] <= 0 || lens[i] > total - end)
            return false;
        end += lens[i];
    }
    return end == total;
}

// Minimum token count for single-request (K=1) NVFP4 cuBLASLt FFN prefill:
// lower from 256 to 128 under nvfp4 / nvfp4_ffn so 128..255-tok solo prompts avoid BF16 FFN dequant.
constexpr int mg_prefill_mlp_nvfp4_min_t(MgBatchPrefillMode mode) {
    return (mode == MgBatchPrefillMode::PackedNvfp4 || mode == MgBatchPrefillMode::Nvfp4Ffn) ? 128 : 256;
}

constexpr int mg_prefill_attn_nvfp4_min_t(MgBatchPrefillMode mode) {
    return (mode == MgBatchPrefillMode::PackedNvfp4) ? 128 : 256;
}

} // namespace ink
