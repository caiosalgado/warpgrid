// Opt-in batch sampler from b16e05a. Included inside the CUDA kernel namespace.
__device__ __forceinline__ uint32_t mg_float_to_ordered_u32(float f) {
    if (f == 0.0f) f = 0.0f;  // canonicalize -0.0f to +0.0f
    const uint32_t u = __float_as_uint(f);
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ bool mg_logit_has_pos_weight(float v, float max_l, double inv_t) {
    const double x = (double)(v - max_l) * inv_t;
    if (x > -744.0) return true;
    if (x < -746.0) return false;
    return exp(x) > 0.0;
}

__device__ __forceinline__ void mg_atomic_add_double(double* addr, double val) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 600
    atomicAdd(addr, val);
#else
    unsigned long long* addr_ull = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long old = *addr_ull;
    unsigned long long assumed;
    do {
        assumed = old;
        const double sum = __longlong_as_double(assumed) + val;
        old = atomicCAS(addr_ull, assumed, __double_as_longlong(sum));
    } while (assumed != old);
#endif
}

__device__ __forceinline__ void mg_warp_hist_inc(uint32_t* sm_hist, bool valid, uint32_t bucket) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    const unsigned active = __ballot_sync(0xFFFFFFFFu, valid);
    if (!valid) return;
    const unsigned peers = __match_any_sync(active, bucket);
    const int leader = __ffs(peers) - 1;
    if ((threadIdx.x & 31) == leader) {
        atomicAdd(&sm_hist[bucket], (uint32_t)__popc(peers));
    }
#else
    if (valid) atomicAdd(&sm_hist[bucket], 1u);
#endif
}

__device__ __forceinline__ float mg_apply_bias(float v, int i, const MgSampleRowParams& p) {
    if (p.bias_tok >= 0 && i == p.bias_tok && p.bias_val != 0.0f) {
        v += p.bias_val;
    }
    return v;
}

__device__ __forceinline__ double mg_block_reduce_sum_double(double val, double* sm_warp, int tid) {
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, off);
    }
    if (lane == 0) sm_warp[warp] = val;
    __syncthreads();
    if (warp == 0) {
        double wv = sm_warp[lane];
        for (int off = 16; off > 0; off >>= 1) {
            wv += __shfl_down_sync(0xFFFFFFFFu, wv, off);
        }
        if (lane == 0) sm_warp[0] = wv;
    }
    __syncthreads();
    return sm_warp[0];
}

__device__ __forceinline__ float mg_block_reduce_max_float(float val, float* sm_warp, int tid) {
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, val, off);
        if (ov > val) val = ov;
    }
    if (lane == 0) sm_warp[warp] = val;
    __syncthreads();
    if (warp == 0) {
        float wv = sm_warp[lane];
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, wv, off);
            if (ov > wv) wv = ov;
        }
        if (lane == 0) sm_warp[0] = wv;
    }
    __syncthreads();
    return sm_warp[0];
}

struct MgRadixShared {
    static constexpr int kBlock = 1024;
    static constexpr int kWarps = kBlock / 32;
    static constexpr int kMaxCand = 1024;
    float v[kWarps];
    int32_t i[kWarps];
    double d[kBlock];
    double cand_w[kMaxCand];
    int32_t cand_id[kMaxCand];
    uint32_t hist[256];
    double bucket_sum[256];
    int32_t count;
    int32_t pos_count;
    int32_t picked;
    int32_t nonfinite;
    uint32_t prefix;
    int32_t above_strict;
    int32_t radix_done;
    int32_t b_cut;
    int32_t b_ok;
};

__device__ void mg_sample_radix_row_device(
    MgRadixShared& sm,
    const float* __restrict__ logits,
    int b,
    int V,
    const MgSampleRowParams* __restrict__ d_params,
    const int32_t* __restrict__ d_dry_toks,
    const float* __restrict__ d_dry_vals,
    int32_t* __restrict__ d_out_ids) {
    constexpr int kBlock = MgRadixShared::kBlock;
    constexpr int kMaxCand = MgRadixShared::kMaxCand;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const MgSampleRowParams p = d_params[b];
    const float* row = logits + (size_t)b * (size_t)V;
    const bool fast_vec4 = (p.dry_count == 0) && (((uintptr_t)row & 15u) == 0u) && ((V & 3) == 0);
    const int V4 = V >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);

    auto& sm_v = sm.v;
    auto& sm_i = sm.i;
    auto& sm_d = sm.d;
    auto& sm_cand_w = sm.cand_w;
    auto& sm_cand_id = sm.cand_id;
    auto& sm_hist = sm.hist;
    auto& sm_bucket_sum = sm.bucket_sum;
    auto& sm_count = sm.count;
    auto& sm_pos_count = sm.pos_count;
    auto& sm_picked = sm.picked;
    auto& sm_nonfinite = sm.nonfinite;
    auto& sm_prefix = sm.prefix;
    auto& sm_above_strict = sm.above_strict;
    auto& sm_radix_done = sm.radix_done;
    auto& sm_b_cut = sm.b_cut;
    auto& sm_b_ok = sm.b_ok;

    if (tid == 0) sm_nonfinite = 0;
    __syncthreads();

    // Pass 1: exact max logit & argmax with lowest-index tie break + non-finite guard.
    float best_v = -INFINITY;
    int32_t best_i = 0;
    int local_nf = 0;
    if (fast_vec4) {
        for (int i4 = tid; i4 < V4; i4 += kBlock) {
            const float4 q = row4[i4];
            const int base_i = i4 << 2;
            const float vals[4] = {
                mg_apply_bias(q.x, base_i + 0, p),
                mg_apply_bias(q.y, base_i + 1, p),
                mg_apply_bias(q.z, base_i + 2, p),
                mg_apply_bias(q.w, base_i + 3, p),
            };
            #pragma unroll
            for (int lane4 = 0; lane4 < 4; ++lane4) {
                const float v = vals[lane4];
                const int idx = base_i + lane4;
                if (isnan(v) || (isinf(v) && v > 0.0f)) local_nf = 1;
                if (v > best_v || (v == best_v && idx < best_i)) {
                    best_v = v;
                    best_i = idx;
                }
            }
        }
    } else {
        for (int i = tid; i < V; i += kBlock) {
            const float v = mg_sample_adj_logit(row, i, p, d_dry_toks, d_dry_vals);
            if (isnan(v) || (isinf(v) && v > 0.0f)) {
                local_nf = 1;
            }
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
    }
    if (local_nf) atomicOr(&sm_nonfinite, 1);
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        sm_v[warp] = best_v;
        sm_i[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float wv = sm_v[lane];
        int32_t wi = sm_i[lane];
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, wv, off);
            const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0) {
            sm_v[0] = wv;
            sm_i[0] = wi;
        }
    }
    __syncthreads();
    if (sm_nonfinite != 0) {
        if (tid == 0) d_out_ids[b] = -1;
        return;
    }
    const float max_l = sm_v[0];
    const int32_t argmax_i = sm_i[0];
    // Check the bits before any FTZ comparison. Positive subnormal
    // temperatures may overflow the reciprocal or flush to greedy.
    const unsigned temp_bits = __float_as_uint(p.temp);
    if (temp_bits > 0u && temp_bits < 0x00800000u) {
        if (tid == 0) d_out_ids[b] = -1;
        return;
    }
    if (p.temp <= 0.0f) {
        if (tid == 0) d_out_ids[b] = argmax_i;
        return;
    }
    // Without DRY the host retains the raw maximum even when a negative
    // bias lowers it. Replay that uncommon case with the original draw.
    if (!isfinite(max_l) || (p.dry_count == 0 && p.bias_tok >= 0 &&
                             p.bias_tok < V && p.bias_val < 0.0f)) {
        if (tid == 0) d_out_ids[b] = -1;
        return;
    }

    const double inv_t = (double)(1.0f / p.temp);
    const double clamped_min_p = (p.min_p > 0.0f) ? fmin(1.0, (double)p.min_p) : 0.0;
    const bool no_sort_path = (p.top_k <= 0 && p.top_p >= 1.0f);

    // A positive sum over V terms may round differently in parallel and
    // in host ID order. Allow for both sums and normalization. An ambiguous
    // comparison must replay this row on the host with its original draw.
    const double mass_slack = 8.0 * ((double)V + 1.0) * 0x1p-52;
    if (no_sort_path) {
        // Fast exact path: no sorting required (temp > 0, top_k == 0, top_p >= 1.0, optional min_p).
        double local_sum = 0.0;
        for (int i = tid; i < V; i += kBlock) {
            const float v = mg_sample_adj_logit(row, i, p, d_dry_toks, d_dry_vals);
            const double w = exp((double)(v - max_l) * inv_t);
            if (w >= clamped_min_p) local_sum += w;
        }
        const double total_sum = mg_block_reduce_sum_double(local_sum, sm_d, tid);
        if (total_sum <= 0.0) {
            if (tid == 0) d_out_ids[b] = argmax_i;
            return;
        }
        const double target = p.uniform_u * total_sum;
        // The host includes pruned weights in the denominator only.
        const double floor_w = (V > 1024 && p.min_p <= 0.0f) ? 1e-9 : 0.0;
        if (tid == 0) sm_picked = -1;
        __syncthreads();
        double prefix_base = 0.0;
        for (int base = 0; base < V; base += kBlock) {
            const int i = base + tid;
            double w = 0.0;
            if (i < V) {
                const float v = mg_sample_adj_logit(row, i, p, d_dry_toks, d_dry_vals);
                const double cand = exp((double)(v - max_l) * inv_t);
                if (cand >= clamped_min_p && cand > floor_w) w = cand;
            }
            sm_d[tid] = w;
            __syncthreads();
            if (tid == 0) {
                double run = prefix_base;
                for (int k = 0; k < kBlock && (base + k) < V; ++k) {
                    const double wk = sm_d[k];
                    if (wk > 0.0) {
                        run += wk;
                        if (fabs(run - target) <= mass_slack * total_sum) {
                            sm_picked = -2;
                            break;
                        }
                        if (target < run) {
                            sm_picked = base + k;
                            break;
                        }
                    }
                }
                sm_d[0] = run;
            }
            __syncthreads();
            if (sm_picked != -1) {
                if (tid == 0) d_out_ids[b] = (sm_picked == -2) ? -1 : sm_picked;
                return;
            }
            prefix_base = sm_d[0];
            __syncthreads();  // protect readers from the next tile's write
        }
        // A draw in the pruned tail needs the host's last eligible ID.
        if (tid == 0) d_out_ids[b] = -1;
        return;
    }

    // Exact top_k / min_p / top_p path using shared-memory candidate buffer (up to kMaxCand = 1024),
    // with fused shift=24 radix histogram + warp-aggregated exact GPU radix top-K and adaptive top-P.
    const double collect_thresh = (p.min_p > 0.0f) ? clamped_min_p : 1e-4;
    const double collect_log_lo = log(collect_thresh) - 1e-3;
    const double prune_eps = (V > 1024 && p.top_k <= 0 && p.min_p <= 0.0f) ? 1e-9 : 0.0;
    const bool need_total_sum = (p.top_k <= 0 && p.min_p <= 0.0f);
    const bool fuse_msb_hist = (p.top_k > 0 && p.top_k <= kMaxCand && p.min_p <= 0.0f);
    if (tid == 0) {
        sm_count = 0;
        sm_pos_count = 0;
    }
    if (fuse_msb_hist && tid < 256) {
        sm_hist[tid] = 0u;
    }
    __syncthreads();

    double local_sum = 0.0;
    double local_cand_sum = 0.0;
    int32_t local_pos = 0;
    if (fuse_msb_hist) {
        // Convergent loop: computes pass-2 collection AND shift=24 radix histogram in a single pass!
        if (fast_vec4) {
            for (int base4 = 0; base4 < V4; base4 += kBlock) {
                const int i4 = base4 + tid;
                const bool in_bounds = (i4 < V4);
                float4 q{};
                if (in_bounds) q = row4[i4];
                const int base_i = i4 << 2;
                const float vals[4] = {
                    in_bounds ? mg_apply_bias(q.x, base_i + 0, p) : -INFINITY,
                    in_bounds ? mg_apply_bias(q.y, base_i + 1, p) : -INFINITY,
                    in_bounds ? mg_apply_bias(q.z, base_i + 2, p) : -INFINITY,
                    in_bounds ? mg_apply_bias(q.w, base_i + 3, p) : -INFINITY,
                };
                #pragma unroll
                for (int lane4 = 0; lane4 < 4; ++lane4) {
                    const float v = vals[lane4];
                    const bool pos_ok = in_bounds && mg_logit_has_pos_weight(v, max_l, inv_t);
                    uint32_t bk = 0u;
                    if (pos_ok) {
                        ++local_pos;
                        bk = mg_float_to_ordered_u32(v) >> 24;
                        const double x = (double)(v - max_l) * inv_t;
                        if (x >= collect_log_lo) {
                            const double w = exp(x);
                            if (w >= collect_thresh) {
                                const int pos = atomicAdd(&sm_count, 1);
                                if (pos < kMaxCand) {
                                    sm_cand_w[pos] = w;
                                    sm_cand_id[pos] = base_i + lane4;
                                }
                            }
                        }
                    }
                    mg_warp_hist_inc(sm_hist, pos_ok, bk);
                }
            }
        } else {
            for (int base = 0; base < V; base += kBlock) {
                const int i = base + tid;
                const bool in_bounds = (i < V);
                const float v = in_bounds ? mg_sample_adj_logit(row, i, p, d_dry_toks, d_dry_vals) : -INFINITY;
                const bool pos_ok = in_bounds && mg_logit_has_pos_weight(v, max_l, inv_t);
                uint32_t bk = 0u;
                if (pos_ok) {
                    ++local_pos;
                    bk = mg_float_to_ordered_u32(v) >> 24;
                    const double x = (double)(v - max_l) * inv_t;
                    if (x >= collect_log_lo) {
                        const double w = exp(x);
                        if (w >= collect_thresh) {
                            const int pos = atomicAdd(&sm_count, 1);
                            if (pos < kMaxCand) {
                                sm_cand_w[pos] = w;
                                sm_cand_id[pos] = i;
                            }
                        }
                    }
                }
                mg_warp_hist_inc(sm_hist, pos_ok, bk);
            }
        }
    } else {
        for (int i = tid; i < V; i += kBlock) {
            const float v = mg_sample_adj_logit(row, i, p, d_dry_toks, d_dry_vals);
            const double x = (double)(v - max_l) * inv_t;
            if (need_total_sum) {
                const double w = exp(x);
                local_sum += w;
                if (w > prune_eps) {
                    ++local_pos;
                    if (w >= collect_thresh) {
                        local_cand_sum += w;
                        const int pos = atomicAdd(&sm_count, 1);
                        if (pos < kMaxCand) {
                            sm_cand_w[pos] = w;
                            sm_cand_id[pos] = i;
                        }
                    }
                }
            } else if (p.min_p > 0.0f) {
                if (x >= collect_log_lo) {
                    const double w = exp(x);
                    if (w >= clamped_min_p) {
                        ++local_pos;
                        const int pos = atomicAdd(&sm_count, 1);
                        if (pos < kMaxCand) {
                            sm_cand_w[pos] = w;
                            sm_cand_id[pos] = i;
                        }
                    }
                }
            } else {
                if (mg_logit_has_pos_weight(v, max_l, inv_t)) {
                    ++local_pos;
                    if (x >= collect_log_lo) {
                        const double w = exp(x);
                        if (w >= collect_thresh) {
                            const int pos = atomicAdd(&sm_count, 1);
                            if (pos < kMaxCand) {
                                sm_cand_w[pos] = w;
                                sm_cand_id[pos] = i;
                            }
                        }
                    }
                }
            }
        }
    }
    // Warp-aggregate local_pos before atomicAdd to sm_pos_count
    for (int off = 16; off > 0; off >>= 1) {
        local_pos += __shfl_down_sync(0xFFFFFFFFu, local_pos, off);
    }
    if (lane == 0 && local_pos > 0) atomicAdd(&sm_pos_count, local_pos);
    double total_sum = 1.0;
    double pass2_cand_sum = 0.0;
    if (need_total_sum) {
        total_sum = mg_block_reduce_sum_double(local_sum, sm_d, tid);
        // All warps must read sm_d[0] before warp zero reuses it.
        __syncthreads();
        pass2_cand_sum = mg_block_reduce_sum_double(local_cand_sum, sm_d, tid);
    } else {
        __syncthreads();
    }

    int n_cand = sm_count;
    const int n_pos = sm_pos_count;
    if (n_pos == 0 || (need_total_sum && total_sum <= 0.0)) {
        if (tid == 0) d_out_ids[b] = argmax_i;
        return;
    }

    // Without nucleus sorting (top_p >= 1.0), CPU retains token-ID order if top_k <= 0 or n_pos <= top_k
    // (and min_p prefilter can alter whether partial_sort ran). Defer those ambiguous rows to CPU.
    const bool preserve_cpu_order = p.top_p >= 1.0f &&
        (p.top_k <= 0 || n_pos <= p.top_k || (p.min_p > 0.0f && n_cand <= p.top_k));
    if (preserve_cpu_order) {
        if (tid == 0) d_out_ids[b] = -1;
        return;
    }

    bool used_radix_topk = false;
    int radix_k_target = 0;
    bool used_bucket_topp = false;
    float max_excl_v = -INFINITY;

    const bool topk_pass2_need_radix =
        (p.top_k > 0) &&
        ((n_cand > kMaxCand) || (p.min_p <= 0.0f && n_cand < p.top_k && n_cand < n_pos));

    if (topk_pass2_need_radix) {
        if (p.top_k > kMaxCand) {
            if (tid == 0) d_out_ids[b] = -1;
            return;
        }
        // Exact GPU 8-bit MSB radix select over ordered float keys for eligible tokens.
        const int k_target = (p.top_k < n_pos) ? p.top_k : n_pos;
        uint32_t prefix = 0u;
        int above_strict = 0;
        uint32_t thresh_u = 0u;
        bool radix_fit = false;

        for (int shift = 24; shift >= 0; shift -= 8) {
            // When fuse_msb_hist is true, shift==24 histogram is ALREADY computed in sm_hist!
            if (!(fuse_msb_hist && shift == 24)) {
                if (tid < 256) sm_hist[tid] = 0u;
                __syncthreads();
                if (fast_vec4 && p.min_p <= 0.0f) {
                    for (int base4 = 0; base4 < V4; base4 += kBlock) {
                        const int i4 = base4 + tid;
                        const bool in_bounds = (i4 < V4);
                        float4 q{};
                        if (in_bounds) q = row4[i4];
                        const int base_i = i4 << 2;
                        const float vals[4] = {
                            in_bounds ? mg_apply_bias(q.x, base_i + 0, p) : -INFINITY,
                            in_bounds ? mg_apply_bias(q.y, base_i + 1, p) : -INFINITY,
                            in_bounds ? mg_apply_bias(q.z, base_i + 2, p) : -INFINITY,
                            in_bounds ? mg_apply_bias(q.w, base_i + 3, p) : -INFINITY,
                        };
                        #pragma unroll
                        for (int lane4 = 0; lane4 < 4; ++lane4) {
                            const float v = vals[lane4];
                            bool valid = in_bounds && mg_logit_has_pos_weight(v, max_l, inv_t);
                            uint32_t bk = 0u;
                            if (valid) {
                                const uint32_t u = mg_float_to_ordered_u32(v);
                                if (shift == 24 || (u >> ((shift + 8) & 31)) == prefix) {
                                    bk = (u >> shift) & 0xFFu;
                                } else {
                                    valid = false;
                                }
                            }
                            mg_warp_hist_inc(sm_hist, valid, bk);
                        }
                    }
                } else {
                    for (int base = 0; base < V; base += kBlock) {
                        const int i = base + tid;
                        bool valid = (i < V);
                        uint32_t bk = 0u;
                        if (valid) {
                            const float v = mg_sample_adj_logit(row, i, p, d_dry_toks, d_dry_vals);
                            if (p.min_p > 0.0f) {
                                const double x = (double)(v - max_l) * inv_t;
                                valid = (x >= collect_log_lo) && (exp(x) >= clamped_min_p);
                            } else {
                                valid = mg_logit_has_pos_weight(v, max_l, inv_t);
                            }
                            if (valid) {
                                const uint32_t u = mg_float_to_ordered_u32(v);
                                if (shift == 24 || (u >> ((shift + 8) & 31)) == prefix) {
                                    bk = (u >> shift) & 0xFFu;
                                } else {
                                    valid = false;
                                }
                            }
                        }
                        mg_warp_hist_inc(sm_hist, valid, bk);
                    }
                }
                __syncthreads();
            }
            if (tid == 0) {
                int acc = above_strict;
                int chosen_b = 0;
                for (int bi = 255; bi >= 0; --bi) {
                    const int c = (int)sm_hist[bi];
                    if (acc + c >= k_target) {
                        chosen_b = bi;
                        break;
                    }
                    acc += c;
                }
                const uint32_t next_prefix = (prefix << 8) | (uint32_t)chosen_b;
                const int total_ge = acc + (int)sm_hist[chosen_b];
                sm_prefix = next_prefix;
                sm_above_strict = acc;
                sm_radix_done = (total_ge <= kMaxCand) ? 1 : 0;
            }
            __syncthreads();
            prefix = sm_prefix;
            above_strict = sm_above_strict;
            if (sm_radix_done) {
                thresh_u = prefix << shift;
                radix_fit = true;
                break;
            }
        }
        if (!radix_fit) {
            // > kMaxCand tokens share the exact same boundary float; defer to CPU for lowest-ID tie break.
            if (tid == 0) d_out_ids[b] = -1;
            return;
        }
        if (tid == 0) sm_count = 0;
        __syncthreads();
        float local_max_excl = -INFINITY;
        if (fast_vec4) {
            for (int i4 = tid; i4 < V4; i4 += kBlock) {
                const float4 q = row4[i4];
                const int base_i = i4 << 2;
                const float vals[4] = {
                    mg_apply_bias(q.x, base_i + 0, p),
                    mg_apply_bias(q.y, base_i + 1, p),
                    mg_apply_bias(q.z, base_i + 2, p),
                    mg_apply_bias(q.w, base_i + 3, p),
                };
                #pragma unroll
                for (int lane4 = 0; lane4 < 4; ++lane4) {
                    const float v = vals[lane4];
                    const uint32_t u = mg_float_to_ordered_u32(v);
                    if (u < thresh_u) {
                        if (v > local_max_excl) local_max_excl = v;
                        continue;
                    }
                    const double w = exp((double)(v - max_l) * inv_t);
                    if (w <= 0.0 || (p.min_p > 0.0f && w < clamped_min_p)) continue;
                    const int pos = atomicAdd(&sm_count, 1);
                    if (pos < kMaxCand) {
                        sm_cand_w[pos] = w;
                        sm_cand_id[pos] = base_i + lane4;
                    }
                }
            }
        } else {
            for (int i = tid; i < V; i += kBlock) {
                const float v = mg_sample_adj_logit(row, i, p, d_dry_toks, d_dry_vals);
                const uint32_t u = mg_float_to_ordered_u32(v);
                if (u < thresh_u) {
                    if (v > local_max_excl) local_max_excl = v;
                    continue;
                }
                const double w = exp((double)(v - max_l) * inv_t);
                if (w <= 0.0 || (p.min_p > 0.0f && w < clamped_min_p)) continue;
                const int pos = atomicAdd(&sm_count, 1);
                if (pos < kMaxCand) {
                    sm_cand_w[pos] = w;
                    sm_cand_id[pos] = i;
                }
            }
        }
        max_excl_v = mg_block_reduce_max_float(local_max_excl, sm_v, tid);
        n_cand = sm_count;
        if (n_cand < k_target || n_cand > kMaxCand) {
            if (tid == 0) d_out_ids[b] = -1;
            return;
        }
        used_radix_topk = true;
        radix_k_target = k_target;
    } else if (need_total_sum && (n_cand > kMaxCand || pass2_cand_sum < (double)p.top_p * total_sum * (1.0 + 1e-12))) {
        // Exact GPU adaptive log-bucket refinement for top_k == 0, min_p == 0, top_p < 1.0.
        if (tid < 256) {
            sm_hist[tid] = 0u;
            sm_bucket_sum[tid] = 0.0;
        }
        __syncthreads();
        for (int base = 0; base < V; base += kBlock) {
            const int i = base + tid;
            bool valid = (i < V);
            uint32_t bk = 0u;
            double w = 0.0;
            if (valid) {
                const float v = mg_sample_adj_logit(row, i, p, d_dry_toks, d_dry_vals);
                const double x = (double)(v - max_l) * inv_t;
                w = exp(x);
                if (w <= prune_eps) {
                    valid = false;
                } else {
                    const double d = -x;
                    int bki = (d >= 15.9375) ? 255 : (int)(d * 16.0);
                    if (bki < 0) bki = 0;
                    if (bki > 255) bki = 255;
                    bk = (uint32_t)bki;
                }
            }
            mg_warp_hist_inc(sm_hist, valid, bk);
            if (valid) mg_atomic_add_double(&sm_bucket_sum[bk], w);
        }
        __syncthreads();
        if (tid == 0) {
            const double need_sum = (double)p.top_p * total_sum * (1.0 + 1e-12);
            double csum = 0.0;
            int ccnt = 0;
            int bcut = 255;
            for (int bi = 0; bi < 255; ++bi) {
                csum += sm_bucket_sum[bi];
                ccnt += (int)sm_hist[bi];
                if (csum >= need_sum) {
                    bcut = bi;
                    break;
                }
            }
            sm_b_cut = bcut;
            sm_b_ok = (bcut < 255 && ccnt > 0 && ccnt <= kMaxCand) ? 1 : 0;
        }
        __syncthreads();
        if (!sm_b_ok) {
            if (tid == 0) d_out_ids[b] = -1;
            return;
        }
        const int bucket_topp_cut = sm_b_cut;
        if (tid == 0) sm_count = 0;
        __syncthreads();
        float local_max_excl = -INFINITY;
        for (int i = tid; i < V; i += kBlock) {
            const float v = mg_sample_adj_logit(row, i, p, d_dry_toks, d_dry_vals);
            const double x = (double)(v - max_l) * inv_t;
            const double d = -x;
            int bk = (d >= 15.9375) ? 255 : (int)(d * 16.0);
            if (bk < 0) bk = 0;
            if (bk > 255) bk = 255;
            if (bk > bucket_topp_cut) {
                if (v > local_max_excl) local_max_excl = v;
                continue;
            }
            const double w = exp(x);
            if (w <= prune_eps) continue;
            const int pos = atomicAdd(&sm_count, 1);
            if (pos < kMaxCand) {
                sm_cand_w[pos] = w;
                sm_cand_id[pos] = i;
            }
        }
        max_excl_v = mg_block_reduce_max_float(local_max_excl, sm_v, tid);
        n_cand = sm_count;
        if (n_cand == 0 || n_cand > kMaxCand) {
            if (tid == 0) d_out_ids[b] = -1;
            return;
        }
        used_bucket_topp = true;
    } else if (n_cand == 0 || n_cand > kMaxCand) {
        if (tid == 0) d_out_ids[b] = -1;
        return;
    }

    // Without top-k truncation the host accumulates positive weights in
    // token-ID order before sorting for top-p. Atomics collect in arbitrary
    // order. Recover the ID rank in scratch only for sparse masked rows.
    const bool sum_by_id = p.top_p < 1.0f && p.top_k > 0 &&
                           n_pos <= p.top_k && p.min_p <= 0.0f;
    if (sum_by_id) {
        if (n_cand != n_pos) {
            if (tid == 0) d_out_ids[b] = -1;
            return;
        }
        if (tid < n_cand) {
            const int id = sm_cand_id[tid];
            int rank = 0;
            for (int j = 0; j < n_cand; ++j) rank += sm_cand_id[j] < id;
            sm_d[rank] = sm_cand_w[tid];
        }
        __syncthreads();
    }

    // Pad to next power of 2 <= kMaxCand and run parallel bitonic sort descending by (w, -id).
    int n_pow2 = 1;
    while (n_pow2 < n_cand) n_pow2 <<= 1;
    for (int i = n_cand + tid; i < n_pow2; i += kBlock) {
        sm_cand_w[i] = -1.0;
        sm_cand_id[i] = INT_MAX;
    }
    __syncthreads();

    for (int k = 2; k <= n_pow2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < n_pow2; i += kBlock) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool desc = ((i & k) == 0);
                    const double wi = sm_cand_w[i];
                    const double wj = sm_cand_w[ixj];
                    const int32_t idi = sm_cand_id[i];
                    const int32_t idj = sm_cand_id[ixj];
                    const bool i_before_j = (wi > wj) || (wi == wj && idi < idj);
                    const bool swap = desc ? (!i_before_j) : i_before_j;
                    if (swap) {
                        sm_cand_w[i] = wj;
                        sm_cand_id[i] = idj;
                        sm_cand_w[ixj] = wi;
                        sm_cand_id[ixj] = idi;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        // Exact boundary tie-safety guard for radix top-K: compare the actual largest
        // excluded logit against the K-th kept weight (catches FP32 shift & double exp collapse
        // with zero false fallbacks on normal rows).
        if (used_radix_topk && radix_k_target < n_pos && isfinite(max_excl_v)) {
            const double max_excl_w = exp((double)(max_excl_v - max_l) * inv_t);
            if (max_excl_w >= sm_cand_w[radix_k_target - 1]) {
                d_out_ids[b] = -1;
                return;
            }
        }

        int n = n_cand;
        if (p.top_k > 0 && p.top_k < n) n = p.top_k;
        if (p.min_p > 0.0f && n > 1) {
            const double thresh = clamped_min_p * sm_cand_w[0];
            int keep = 1;
            while (keep < n && sm_cand_w[keep] >= thresh) ++keep;
            n = keep;
        }
        double kept_sum = 0.0;
        for (int i = 0; i < n; ++i) kept_sum += sum_by_id ? sm_d[i] : sm_cand_w[i];
        if (kept_sum <= 0.0) {
            d_out_ids[b] = argmax_i;
            return;
        }
        if (p.top_p < 1.0f) {
            const double denom = (p.top_k > 0 || p.min_p > 0.0f) ? kept_sum : total_sum;
            if (p.top_k <= 0 && p.min_p <= 0.0f && kept_sum < (double)p.top_p * denom) {
                // Nucleus extends beyond collected candidates: exact host fallback for this row.
                d_out_ids[b] = -1;
                return;
            }
            int cut = 1;
            if (p.top_p > 0.0f) {
                double cum = 0.0;
                cut = n;
                for (int i = 0; i < n; ++i) {
                    cum += sm_cand_w[i] / denom;
                    if ((p.top_k <= 0 || p.min_p > 0.0f) &&
                        fabs(cum - (double)p.top_p) <= mass_slack) {
                        d_out_ids[b] = -1;
                        return;
                    }
                    if (cum >= (double)p.top_p) {
                        cut = i + 1;
                        break;
                    }
                }
            }
            if (used_bucket_topp && isfinite(max_excl_v)) {
                const double max_excl_w = exp((double)(max_excl_v - max_l) * inv_t);
                if (sm_cand_w[cut - 1] <= max_excl_w) {
                    d_out_ids[b] = -1;
                    return;
                }
            }
            n = cut;
            kept_sum = 0.0;
            for (int i = 0; i < n; ++i) kept_sum += sm_cand_w[i];
        }
        const double inv_sum = 1.0 / kept_sum;
        double acc = 0.0;
        int32_t out_tok = sm_cand_id[n - 1];
        for (int i = 0; i < n; ++i) {
            // The host materializes the normalized distribution before sampling.
            acc += __dmul_rn(sm_cand_w[i], inv_sum);
            if (p.uniform_u < acc) {
                out_tok = sm_cand_id[i];
                break;
            }
        }
        d_out_ids[b] = out_tok;
    }
}

__global__ void mg_sample_radix_batch_kernel(
    const float* __restrict__ logits,
    int B,
    int V,
    const MgSampleRowParams* __restrict__ d_params,
    const int32_t* __restrict__ d_dry_toks,
    const float* __restrict__ d_dry_vals,
    int32_t* __restrict__ d_out_ids) {
    const int b = blockIdx.x;
    if (b >= B) return;
    __shared__ MgRadixShared sm;
    mg_sample_radix_row_device(sm, logits, b, V, d_params, d_dry_toks, d_dry_vals, d_out_ids);
}

// ============================================================================
// Unified V3: 192-CTA Split-V Exact Radix Sampler (S=12 splits/row -> 192 CTAs
// on B=16 = 1.02 waves on 188 SMs, 1 single read of logits for top_k <= 64 and
// greedy rows, 0 bit_diff vs mg_sample_radix_batch_kernel across all configs!).
// ============================================================================
__global__ void mg_sample_radix_splitv_stage1_kernel(
    const float* __restrict__ logits,
    int B,
    int V,
    const MgSampleRowParams* __restrict__ d_params,
    const int32_t* __restrict__ d_dry_toks,
    const float* __restrict__ d_dry_vals,
    float* __restrict__ cand_v,
    int32_t* __restrict__ cand_i,
    MgSampleSplitvMeta* __restrict__ d_meta) {
    constexpr int kSplits = MgSampleSplitvScratch::kSplits;
    constexpr int kPerSplitK = MgSampleSplitvScratch::kPerSplitK;
    constexpr int kBlock = 128;
    constexpr int kWarps = kBlock / 32;
    constexpr int kBufCap = 1024;
    constexpr int kTileElems = kBlock * 4;  // 512 elements/tile: 256 + 512 = 768 <= 1024 (overflow-impossible!)

    const int s = blockIdx.x;
    const int b = blockIdx.y;
    if (s >= kSplits || b >= B) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const MgSampleRowParams p = d_params[b];
    const int meta_idx = b * kSplits + s;

    // Subnormal temperature or unsupported top_k range -> delegate row to exact full radix in Stage 2.
    const unsigned temp_bits = __float_as_uint(p.temp);
    const bool subnormal_temp = (temp_bits > 0u && temp_bits < 0x00800000u);
    const bool is_greedy = (!subnormal_temp && p.temp <= 0.0f);
    const bool use_topk65 = (!subnormal_temp && p.temp > 0.0f && p.top_k > 0 && p.top_k <= 64);
    if (!is_greedy && !use_topk65) {
        if (tid == 0) {
            MgSampleSplitvMeta m{};
            m.max_v = -INFINITY;
            m.max_i = V;
            m.max_excl_v = -INFINITY;
            m.count = 0;
            m.nonfinite = 0;
            m.overflow = 1;
            d_meta[meta_idx] = m;
        }
        return;
    }

    const int chunk = (((V + kSplits - 1) / kSplits) + 3) & ~3;
    const int v_start = s * chunk;
    const int v_end = (v_start + chunk < V) ? (v_start + chunk) : V;
    if (v_start >= v_end) {
        if (tid == 0) {
            MgSampleSplitvMeta m{};
            m.max_v = -INFINITY;
            m.max_i = V;
            m.max_excl_v = -INFINITY;
            m.count = 0;
            m.nonfinite = 0;
            m.overflow = 0;
            d_meta[meta_idx] = m;
        }
        return;
    }

    const float* row = logits + (size_t)b * (size_t)V;
    const bool fast_vec4 = (p.dry_count == 0) && (((uintptr_t)row & 15u) == 0u);

    __shared__ float sm_wv[kWarps];
    __shared__ int32_t sm_wi[kWarps];
    __shared__ float sm_buf_v[kBufCap];
    __shared__ int32_t sm_buf_i[kBufCap];
    __shared__ int32_t sm_cnt;
    __shared__ float sm_thresh_v;
    __shared__ float sm_max_excl;
    __shared__ int32_t sm_nf;
    __shared__ int32_t sm_overflow;

    if (tid == 0) {
        sm_cnt = 0;
        sm_thresh_v = -INFINITY;
        sm_max_excl = -INFINITY;
        sm_nf = 0;
        sm_overflow = 0;
    }
    __syncthreads();

    float best_v = -INFINITY;
    int32_t best_i = V;
    float local_max_excl = -INFINITY;
    int local_nf = 0;

    if (is_greedy) {
        for (int base = v_start; base < v_end; base += kTileElems) {
            const int i0 = base + tid * 4;
            if (fast_vec4 && i0 + 4 <= v_end) {
                const float4 q = *reinterpret_cast<const float4*>(row + i0);
                const float vals[4] = {
                    mg_apply_bias(q.x, i0 + 0, p),
                    mg_apply_bias(q.y, i0 + 1, p),
                    mg_apply_bias(q.z, i0 + 2, p),
                    mg_apply_bias(q.w, i0 + 3, p),
                };
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float v = vals[k];
                    const int idx = i0 + k;
                    if (isnan(v) || (isinf(v) && v > 0.0f)) local_nf = 1;
                    if (v > best_v || (v == best_v && idx < best_i)) {
                        best_v = v;
                        best_i = idx;
                    }
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int idx = i0 + k;
                    if (idx < v_end) {
                        const float v = mg_sample_adj_logit(row, idx, p, d_dry_toks, d_dry_vals);
                        if (isnan(v) || (isinf(v) && v > 0.0f)) local_nf = 1;
                        if (v > best_v || (v == best_v && idx < best_i)) {
                            best_v = v;
                            best_i = idx;
                        }
                    }
                }
            }
        }
    } else {
        auto compact_top65 = [&]() {
            const int cnt = sm_cnt;
            int n_pow2 = 1;
            while (n_pow2 < cnt) n_pow2 <<= 1;
            for (int i = cnt + tid; i < n_pow2; i += kBlock) {
                sm_buf_v[i] = -INFINITY;
                sm_buf_i[i] = INT_MAX;
            }
            __syncthreads();
            for (int k = 2; k <= n_pow2; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    for (int i = tid; i < n_pow2; i += kBlock) {
                        const int ixj = i ^ j;
                        if (ixj > i) {
                            const bool desc = ((i & k) == 0);
                            const float vi = sm_buf_v[i];
                            const float vj = sm_buf_v[ixj];
                            const int32_t idi = sm_buf_i[i];
                            const int32_t idj = sm_buf_i[ixj];
                            const bool i_before_j = (vi > vj) || (vi == vj && idi < idj);
                            const bool swap = desc ? (!i_before_j) : i_before_j;
                            if (swap) {
                                sm_buf_v[i] = vj;
                                sm_buf_i[i] = idj;
                                sm_buf_v[ixj] = vi;
                                sm_buf_i[ixj] = idi;
                            }
                        }
                    }
                    __syncthreads();
                }
            }
            if (tid == 0) {
                if (cnt > kPerSplitK) {
                    if (sm_buf_v[kPerSplitK] > sm_max_excl) sm_max_excl = sm_buf_v[kPerSplitK];
                    sm_cnt = kPerSplitK;
                    sm_thresh_v = sm_buf_v[kPerSplitK - 1];
                }
            }
            __syncthreads();
        };

        for (int base = v_start; base < v_end; base += kTileElems) {
            const float thresh_v = sm_thresh_v;
            const int i0 = base + tid * 4;
            if (fast_vec4 && i0 + 4 <= v_end) {
                const float4 q = *reinterpret_cast<const float4*>(row + i0);
                const float vals[4] = {
                    mg_apply_bias(q.x, i0 + 0, p),
                    mg_apply_bias(q.y, i0 + 1, p),
                    mg_apply_bias(q.z, i0 + 2, p),
                    mg_apply_bias(q.w, i0 + 3, p),
                };
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float v = vals[k];
                    const int idx = i0 + k;
                    if (isnan(v) || (isinf(v) && v > 0.0f)) {
                        local_nf = 1;
                    } else {
                        if (v > best_v || (v == best_v && idx < best_i)) {
                            best_v = v;
                            best_i = idx;
                        }
                        if (v > thresh_v) {
                            const int pos = atomicAdd(&sm_cnt, 1);
                            if (pos < kBufCap) {
                                sm_buf_v[pos] = v;
                                sm_buf_i[pos] = idx;
                            } else {
                                sm_overflow = 1;
                            }
                        } else if (v > local_max_excl) {
                            local_max_excl = v;
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int idx = i0 + k;
                    if (idx < v_end) {
                        const float v = mg_sample_adj_logit(row, idx, p, d_dry_toks, d_dry_vals);
                        if (isnan(v) || (isinf(v) && v > 0.0f)) {
                            local_nf = 1;
                        } else {
                            if (v > best_v || (v == best_v && idx < best_i)) {
                                best_v = v;
                                best_i = idx;
                            }
                            if (v > thresh_v) {
                                const int pos = atomicAdd(&sm_cnt, 1);
                                if (pos < kBufCap) {
                                    sm_buf_v[pos] = v;
                                    sm_buf_i[pos] = idx;
                                } else {
                                    sm_overflow = 1;
                                }
                            } else if (v > local_max_excl) {
                                local_max_excl = v;
                            }
                        }
                    }
                }
            }
            __syncthreads();
            if (sm_overflow != 0) break;
            if (sm_cnt > 256) {
                compact_top65();
            }
        }

        if (sm_overflow == 0 && sm_cnt > 0) {
            compact_top65();
        }
    }

    if (local_nf) atomicOr(&sm_nf, 1);
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        sm_wv[warp] = best_v;
        sm_wi[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < kWarps) ? sm_wv[lane] : -INFINITY;
        int32_t wi = (lane < kWarps) ? sm_wi[lane] : V;
        for (int off = 2; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, wv, off);
            const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0) {
            sm_wv[0] = wv;
            sm_wi[0] = wi;
        }
    }
    __syncthreads();

    // Reduce local_max_excl across block
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, local_max_excl, off);
        if (ov > local_max_excl) local_max_excl = ov;
    }
    __shared__ float sm_ex[kWarps];
    if (lane == 0) sm_ex[warp] = local_max_excl;
    __syncthreads();
    if (warp == 0) {
        float ev = (lane < kWarps) ? sm_ex[lane] : -INFINITY;
        for (int off = 2; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, ev, off);
            if (ov > ev) ev = ov;
        }
        if (lane == 0 && ev > sm_max_excl) sm_max_excl = ev;
    }
    __syncthreads();

    const int out_n = (use_topk65 && sm_overflow == 0 && sm_nf == 0)
                          ? ((sm_cnt < kPerSplitK) ? sm_cnt : kPerSplitK)
                          : 0;
    if (out_n > 0 && tid < out_n) {
        const size_t base_out = (size_t)meta_idx * (size_t)kPerSplitK;
        cand_v[base_out + (size_t)tid] = sm_buf_v[tid];
        cand_i[base_out + (size_t)tid] = sm_buf_i[tid];
    }
    if (tid == 0) {
        MgSampleSplitvMeta m{};
        m.max_v = sm_wv[0];
        m.max_i = sm_wi[0];
        m.max_excl_v = sm_max_excl;
        m.count = out_n;
        m.nonfinite = sm_nf;
        m.overflow = sm_overflow;
        d_meta[meta_idx] = m;
    }
}

__global__ void mg_sample_radix_splitv_stage2_kernel(
    const float* __restrict__ logits,
    int B,
    int V,
    const MgSampleRowParams* __restrict__ d_params,
    const int32_t* __restrict__ d_dry_toks,
    const float* __restrict__ d_dry_vals,
    const float* __restrict__ cand_v,
    const int32_t* __restrict__ cand_i,
    const MgSampleSplitvMeta* __restrict__ d_meta,
    int32_t* __restrict__ d_out_ids) {
    constexpr int kSplits = MgSampleSplitvScratch::kSplits;
    constexpr int kPerSplitK = MgSampleSplitvScratch::kPerSplitK;
    constexpr int kBlock = MgRadixShared::kBlock;
    constexpr int kMaxCand = MgRadixShared::kMaxCand;

    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const MgSampleRowParams p = d_params[b];

    __shared__ MgRadixShared sm;
    __shared__ float sm_max_l;
    __shared__ int32_t sm_argmax_i;
    __shared__ float sm_max_excl_v;
    __shared__ int32_t sm_any_nf;
    __shared__ int32_t sm_any_ov;
    __shared__ int32_t sm_need_full_radix;
    __shared__ int32_t sm_split_off[kSplits + 1];

    if (tid == 0) {
        sm_need_full_radix = 0;
        float best_v = -INFINITY;
        int32_t best_i = V;
        float max_excl = -INFINITY;
        int32_t any_nf = 0;
        int32_t any_ov = 0;
        int32_t total = 0;
        for (int s = 0; s < kSplits; ++s) {
            const MgSampleSplitvMeta m = d_meta[b * kSplits + s];
            any_nf |= m.nonfinite;
            any_ov |= m.overflow;
            if (m.max_v > best_v || (m.max_v == best_v && m.max_i < best_i)) {
                best_v = m.max_v;
                best_i = m.max_i;
            }
            if (m.max_excl_v > max_excl) max_excl = m.max_excl_v;
            sm_split_off[s] = total;
            total += m.count;
        }
        sm_split_off[kSplits] = total;
        sm_max_l = best_v;
        sm_argmax_i = best_i;
        sm_max_excl_v = max_excl;
        sm_any_nf = any_nf;
        sm_any_ov = any_ov;
        sm.count = 0;
        sm.pos_count = 0;
    }
    __syncthreads();

    if (sm_any_ov != 0) {
        mg_sample_radix_row_device(sm, logits, b, V, d_params, d_dry_toks, d_dry_vals, d_out_ids);
        return;
    }
    if (sm_any_nf != 0) {
        if (tid == 0) d_out_ids[b] = -1;
        return;
    }
    const float max_l = sm_max_l;
    const int32_t argmax_i = sm_argmax_i;
    const unsigned temp_bits = __float_as_uint(p.temp);
    if (temp_bits > 0u && temp_bits < 0x00800000u) {
        if (tid == 0) d_out_ids[b] = -1;
        return;
    }
    if (p.temp <= 0.0f) {
        if (tid == 0) d_out_ids[b] = argmax_i;
        return;
    }
    if (!isfinite(max_l) || (p.dry_count == 0 && p.bias_tok >= 0 &&
                             p.bias_tok < V && p.bias_val < 0.0f)) {
        if (tid == 0) d_out_ids[b] = -1;
        return;
    }

    const double inv_t = (double)(1.0f / p.temp);
    const double clamped_min_p = (p.min_p > 0.0f) ? fmin(1.0, (double)p.min_p) : 0.0;
    const double mass_slack = 8.0 * ((double)V + 1.0) * 0x1p-52;
    const int total_merged = sm_split_off[kSplits];

    // Load all <= 12*65 = 780 merged candidates in parallel and compute exact double weights.
    if (tid < total_merged) {
        int s = 0;
        while (s + 1 < kSplits && tid >= sm_split_off[s + 1]) ++s;
        const int local_idx = tid - sm_split_off[s];
        const size_t src_idx = (size_t)(b * kSplits + s) * (size_t)kPerSplitK + (size_t)local_idx;
        const float v = cand_v[src_idx];
        const int32_t id = cand_i[src_idx];
        const double w = exp((double)(v - max_l) * inv_t);
        if (w > 0.0) {
            atomicAdd(&sm.pos_count, 1);
            if (p.min_p <= 0.0f || w >= clamped_min_p) {
                const int pos = atomicAdd(&sm.count, 1);
                if (pos < kMaxCand) {
                    sm.cand_w[pos] = w;
                    sm.cand_id[pos] = id;
                }
            }
        }
    }
    __syncthreads();

    const int n_cand = sm.count;
    const int n_pos_merged = sm.pos_count;
    if (n_pos_merged == 0) {
        if (tid == 0) d_out_ids[b] = argmax_i;
        return;
    }

    // Because each split retained top-65 (>= p.top_k + 1) finite values, any excluded positive-weight
    // token implies its split contributed >= 65 positive-weight tokens -> n_pos_merged >= 65 > p.top_k.
    // Hence (n_pos_merged <= p.top_k) is 100% exact for (n_pos <= p.top_k), and likewise for min_p!
    const bool n_pos_le_topk = (n_pos_merged <= p.top_k);
    const bool preserve_cpu_order = p.top_p >= 1.0f &&
        (n_pos_le_topk || (p.min_p > 0.0f && n_cand <= p.top_k));
    if (preserve_cpu_order) {
        if (tid == 0) d_out_ids[b] = -1;
        return;
    }
    if (n_cand == 0 || n_cand > kMaxCand) {
        if (tid == 0) d_out_ids[b] = -1;
        return;
    }

    const bool sum_by_id = p.top_p < 1.0f && p.top_k > 0 &&
                           n_pos_le_topk && p.min_p <= 0.0f;
    if (sum_by_id) {
        if (n_cand != n_pos_merged) {
            if (tid == 0) d_out_ids[b] = -1;
            return;
        }
        if (tid < n_cand) {
            const int id = sm.cand_id[tid];
            int rank = 0;
            for (int j = 0; j < n_cand; ++j) rank += sm.cand_id[j] < id;
            sm.d[rank] = sm.cand_w[tid];
        }
        __syncthreads();
    }

    int n_pow2 = 1;
    while (n_pow2 < n_cand) n_pow2 <<= 1;
    for (int i = n_cand + tid; i < n_pow2; i += kBlock) {
        sm.cand_w[i] = -1.0;
        sm.cand_id[i] = INT_MAX;
    }
    __syncthreads();

    for (int k = 2; k <= n_pow2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < n_pow2; i += kBlock) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool desc = ((i & k) == 0);
                    const double wi = sm.cand_w[i];
                    const double wj = sm.cand_w[ixj];
                    const int32_t idi = sm.cand_id[i];
                    const int32_t idj = sm.cand_id[ixj];
                    const bool i_before_j = (wi > wj) || (wi == wj && idi < idj);
                    const bool swap = desc ? (!i_before_j) : i_before_j;
                    if (swap) {
                        sm.cand_w[i] = wj;
                        sm.cand_id[i] = idj;
                        sm.cand_w[ixj] = wi;
                        sm.cand_id[ixj] = idi;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        const float max_excl_v = sm_max_excl_v;
        const int k_target = (p.top_k < n_cand) ? p.top_k : n_cand;
        if (!n_pos_le_topk && isfinite(max_excl_v) && k_target > 0) {
            const double max_excl_w = exp((double)(max_excl_v - max_l) * inv_t);
            if (max_excl_w >= sm.cand_w[k_target - 1]) {
                sm_need_full_radix = 1;
            }
        }
    }
    __syncthreads();
    if (sm_need_full_radix != 0) {
        mg_sample_radix_row_device(sm, logits, b, V, d_params, d_dry_toks, d_dry_vals, d_out_ids);
        return;
    }

    if (tid == 0) {
        int n = n_cand;
        if (p.top_k > 0 && p.top_k < n) n = p.top_k;
        if (p.min_p > 0.0f && n > 1) {
            const double thresh = clamped_min_p * sm.cand_w[0];
            int keep = 1;
            while (keep < n && sm.cand_w[keep] >= thresh) ++keep;
            n = keep;
        }
        double kept_sum = 0.0;
        for (int i = 0; i < n; ++i) kept_sum += sum_by_id ? sm.d[i] : sm.cand_w[i];
        if (kept_sum <= 0.0) {
            d_out_ids[b] = argmax_i;
            return;
        }
        if (p.top_p < 1.0f) {
            const double denom = kept_sum;
            int cut = 1;
            if (p.top_p > 0.0f) {
                double cum = 0.0;
                cut = n;
                for (int i = 0; i < n; ++i) {
                    cum += sm.cand_w[i] / denom;
                    if (p.min_p > 0.0f && fabs(cum - (double)p.top_p) <= mass_slack) {
                        d_out_ids[b] = -1;
                        return;
                    }
                    if (cum >= (double)p.top_p) {
                        cut = i + 1;
                        break;
                    }
                }
            }
            n = cut;
            kept_sum = 0.0;
            for (int i = 0; i < n; ++i) kept_sum += sm.cand_w[i];
        }
        const double inv_sum = 1.0 / kept_sum;
        double acc = 0.0;
        int32_t out_tok = sm.cand_id[n - 1];
        for (int i = 0; i < n; ++i) {
            acc += __dmul_rn(sm.cand_w[i], inv_sum);
            if (p.uniform_u < acc) {
                out_tok = sm.cand_id[i];
                break;
            }
        }
        d_out_ids[b] = out_tok;
    }
}
