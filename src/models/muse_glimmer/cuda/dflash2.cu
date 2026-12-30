#include "models/muse_glimmer/cuda/dflash2.hpp"
#include "models/muse_glimmer/config.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace ink {

#define MGDF_CHECK_CUDA(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        throw std::runtime_error(std::string("MuseGlimmerDF2 CUDA error: ") + cudaGetErrorString(_e)); \
    } \
} while (0)

#define MGDF_CHECK_CUBLAS(call) do { \
    cublasStatus_t _s = (call); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        throw std::runtime_error("MuseGlimmerDF2 cuBLAS error: " + std::to_string((int)_s)); \
    } \
} while (0)

MuseGlimmerDf2Nvfp4 MuseGlimmerDFlash2::load_nvfp4(SafetensorsFile& st, const std::string& prefix, int N, int K) {
    const std::string w_name = prefix + ".weight";
    const std::string sc_name = prefix + ".weight_scale";
    const std::string gs_name = prefix + ".weight_scale_2";
    const auto& wi = st.info(w_name);
    const auto& sci = st.info(sc_name);
    const auto& gsi = st.info(gs_name);
    MuseGlimmerDf2Nvfp4 w;
    w.N = N;
    w.K = K;

    std::vector<uint8_t> hw(wi.nbytes);
    st.read_into(w_name, hw.data(), hw.size());
    w.fp4 = reinterpret_cast<uint8_t*>(engine.gpu_alloc(hw.size()));
    MGDF_CHECK_CUDA(cudaMemcpy(w.fp4, hw.data(), hw.size(), cudaMemcpyHostToDevice));

    std::vector<uint8_t> hsc(sci.nbytes);
    st.read_into(sc_name, hsc.data(), hsc.size());
    w.sc = reinterpret_cast<uint8_t*>(engine.gpu_alloc(hsc.size()));
    MGDF_CHECK_CUDA(cudaMemcpy(w.sc, hsc.data(), hsc.size(), cudaMemcpyHostToDevice));

    if (gsi.dtype == "F32") {
        st.read_into(gs_name, &w.global_scale, sizeof(float));
    } else if (gsi.dtype == "BF16") {
        uint16_t u16 = 0;
        st.read_into(gs_name, &u16, sizeof(uint16_t));
        uint32_t bits = (uint32_t)u16 << 16;
        std::memcpy(&w.global_scale, &bits, sizeof(float));
    } else {
        throw std::runtime_error("MuseGlimmerDFlash2: unsupported weight_scale_2 dtype " + gsi.dtype);
    }
    return w;
}

void MuseGlimmerDFlash2::nvfp4_linear(
    const __nv_bfloat16* X, const MuseGlimmerDf2Nvfp4& W, __nv_bfloat16* Y, int M, cudaStream_t st,
    const __half* pre_scaled_x, int max_split_k) {
    if (M == 1 && use_fast_commit && W.K > 20480 && (W.K & 255) == 0) {
        const __half* x_half = nullptr;
        const bool v2 = (use_coal256_v2 || use_coal256_v3) &&
                        (pre_scaled_x != nullptr || (d_a_half_scaled != nullptr && W.K <= max_a_half_k_));
        const bool v3 = v2 && use_coal256_v3;
        if (v2) {
            x_half = pre_scaled_x ? pre_scaled_x : d_a_half_scaled;
            if (!pre_scaled_x) launch_mg_bf16_to_scaled_half(X, d_a_half_scaled, M, W.K, st);
        }
        launch_mg_nvfp4_bf16_tc_gemm(
            X, W.fp4, W.sc, W.global_scale, Y, M, W.N, W.K, st,
            d_tc_splitk_scratch, coal256_pipe_mode, tc_splitk_scratch_floats, x_half, v2, max_split_k, v3);
        return;
    }
    if (M <= 1 || (M <= 16 && (W.K & 127) != 0)) {
        launch_mg_nvfp4_gemv(X, W.fp4, W.sc, W.global_scale, Y, M, W.N, W.K, st);
        return;
    }
    if (M <= 16) {
        const __half* x_half = nullptr;
        const bool v2 = (use_coal256_v2 || use_coal256_v3) && ((W.K & 255) == 0) &&
                        (pre_scaled_x != nullptr || (d_a_half_scaled != nullptr && W.K <= max_a_half_k_));
        const bool v3 = v2 && use_coal256_v3;
        if (v2) {
            x_half = pre_scaled_x ? pre_scaled_x : d_a_half_scaled;
            if (!pre_scaled_x) launch_mg_bf16_to_scaled_half(X, d_a_half_scaled, M, W.K, st);
        }
        launch_mg_nvfp4_bf16_tc_gemm(
            X, W.fp4, W.sc, W.global_scale, Y, M, W.N, W.K, st,
            d_tc_splitk_scratch, coal256_pipe_mode, tc_splitk_scratch_floats, x_half, v2, max_split_k, v3);
        return;
    }
    launch_mg_dequant_nvfp4_to_bf16(W.fp4, W.sc, 1.0f, d_dequant_scratch, W.N, W.K, st);
    const float alpha = W.global_scale;
    const float beta = 0.0f;
    MGDF_CHECK_CUBLAS(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        W.N, M, W.K,
        &alpha,
        d_dequant_scratch, CUDA_R_16BF, W.K,
        X, CUDA_R_16BF, W.K,
        &beta,
        Y, CUDA_R_16BF, W.N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void MuseGlimmerDFlash2::load(
    const std::string& df2_dir,
    const uint8_t* embed_fp4,
    const uint8_t* embed_sc,
    float embed_gscale,
    const uint8_t* lm_head_fp4,
    const uint8_t* lm_head_sc,
    float lm_head_gscale,
    int target_vocab_size,
    float output_mult,
    float logit_softcap,
    float target_eps,
    cublasHandle_t shared_cublas,
    cudaStream_t shared_stream,
    int max_ctx_chunk,
    int n_slots,
    const std::string& tokenizer_json_path,
    int max_seq_len) {
    target_embed_fp4 = embed_fp4;
    target_embed_sc = embed_sc;
    target_embed_gscale = embed_gscale;
    target_rms_eps = target_eps;
    target_output_mult = output_mult;
    target_logit_softcap = logit_softcap;
    vocab_size = target_vocab_size;
    cublas = shared_cublas;
    stream = shared_stream;

    const MuseGlimmerDf2Opts df2_opts = muse_glimmer_df2_opts_from_env();
    coal256_pipe_mode = df2_opts.coal256_pipe_mode;
    use_coal256_v2 = df2_opts.coal256_v2;
    use_coal256_v3 = df2_opts.coal256_v3;
    use_gate_up_sk2 = df2_opts.gate_up_sk2;
    use_verify_fast_epilogue = df2_opts.verify_fast_epilogue;
    use_df2_tc_attn = df2_opts.tc_attn;
    use_full_vocab = muse_glimmer_df2_use_full_vocab(
        df2_opts.full_vocab, vocab_size, lm_head_fp4 != nullptr, lm_head_sc != nullptr);
    use_splitv_topk16 = df2_opts.splitv_topk16;
    use_select_par = df2_opts.select_par;
    use_fix_swa = df2_opts.fix_swa;
    use_fast_commit = df2_opts.fast_commit;

    auto pre_cfg = DFlash2Config::load_from_dir(df2_dir, DFlash2Config::muse_glimmer_defaults());

    DFlash2CudaLoadOptions opts;
    opts.df2_dir = df2_dir;
    opts.defaults = DFlash2Config::muse_glimmer_defaults();
    opts.target_vocab_size = target_vocab_size;
    opts.max_seq_len = std::max(1, max_seq_len);
    opts.override_kv_cap = muse_glimmer_df2_resolve_override_kv_cap(
        use_fix_swa, pre_cfg.sliding_window, dflash2_server_swa_window(pre_cfg));
    opts.cublas = shared_cublas;
    opts.stream = shared_stream;
    opts.max_ctx_chunk = max_ctx_chunk;
    opts.ctx_cap_limit = 256;
    opts.n_slots = n_slots;
    opts.use_bf16_default_weights = false;
    opts.allocate_default_mlp_scratch = false;
    opts.use_tensor_op_cublas = true;
    opts.max_graph_block = 16;
    opts.use_fast_commit = use_fast_commit;
    opts.use_rope_lut = use_verify_fast_epilogue;

    DFlash2CudaTargetHooks hooks;
    hooks.load_weights = [this](SafetensorsFile& st, const DFlash2Config& c) {
        const int n_taps = (int)c.target_layer_ids.size();
        const int D = c.hidden_size;
        const int q_dim = c.num_heads * c.head_dim;
        const int kv_dim = c.num_kv_heads * c.head_dim;
        df2_fc = load_nvfp4(st, "fc", D, n_taps * D);
        if (c.has_candidate_selector) {
            df2_sel_hproj = engine.load_bf16("candidate_selector.hidden_projection.weight");
        }
        layers.resize((size_t)c.num_layers);
        for (int l = 0; l < c.num_layers; ++l) {
            auto& lw = layers[(size_t)l];
            const std::string p = "layers." + std::to_string(l) + ".";
            if (c.has_dynamic_conv) {
                lw.attn_conv_proj = engine.load_bf16(p + "attention_conv.kernel_projection.weight");
                lw.mlp_conv_proj = engine.load_bf16(p + "mlp_conv.kernel_projection.weight");
            }
            lw.q_proj = load_nvfp4(st, p + "self_attn.q_proj", q_dim, D);
            lw.k_proj = load_nvfp4(st, p + "self_attn.k_proj", kv_dim, D);
            lw.v_proj = load_nvfp4(st, p + "self_attn.v_proj", kv_dim, D);
            lw.o_proj = load_nvfp4(st, p + "self_attn.o_proj", D, q_dim);
            lw.gate_proj = load_nvfp4(st, p + "mlp.gate_proj", c.intermediate_size, D);
            lw.up_proj = load_nvfp4(st, p + "mlp.up_proj", c.intermediate_size, D);
            lw.down_proj = load_nvfp4(st, p + "mlp.down_proj", D, c.intermediate_size);
        }
    };

    hooks.embed_block = [this](const int32_t* d_anchor_tok, int32_t mid, __nv_bfloat16* d_res, int B, int, cudaStream_t st) {
        dflash2_cuda::launch_fill_block_tokens(d_anchor_tok, mid, engine.d_df2_tokens, B, st);
        launch_mg_embed_norm_nvfp4(
            engine.d_df2_tokens, target_embed_fp4, target_embed_sc, target_embed_gscale,
            d_res, B, hidden_size, vocab_size, muse_glimmer_dflash2_embed_eps(), st);
    };
    hooks.fc_proj = [this](const __nv_bfloat16* X, __nv_bfloat16* Y, int M, cudaStream_t st) {
        nvfp4_linear(X, df2_fc, Y, M, st);
    };
    hooks.attn_conv_proj = [this](int l, const __nv_bfloat16* X, __nv_bfloat16* Y, int M, cudaStream_t) {
        engine.bf16_linear(X, layers[(size_t)l].attn_conv_proj, Y, M, engine.cfg.dyn_conv_dim(), hidden_size);
    };
    hooks.mlp_conv_proj = [this](int l, const __nv_bfloat16* X, __nv_bfloat16* Y, int M, cudaStream_t) {
        engine.bf16_linear(X, layers[(size_t)l].mlp_conv_proj, Y, M, engine.cfg.dyn_conv_dim(), hidden_size);
    };
    hooks.qkv_proj = [this](int l, const __nv_bfloat16* X, __nv_bfloat16* Q, __nv_bfloat16* K, __nv_bfloat16* V, int M, cudaStream_t st) {
        const auto& lw = layers[(size_t)l];
        if (M <= 16) {
            const bool v2 = (use_coal256_v2 || use_coal256_v3) && M >= 2 && ((lw.q_proj.K & 255) == 0) && d_a_half_scaled != nullptr;
            const bool v3 = v2 && use_coal256_v3;
            if (v2) launch_mg_bf16_to_scaled_half(X, d_a_half_scaled, M, lw.q_proj.K, st);
            launch_mg_nvfp4_gemv_qkvg(
                X,
                lw.q_proj.fp4, lw.q_proj.sc, lw.q_proj.global_scale, lw.q_proj.N, Q,
                lw.k_proj.fp4, lw.k_proj.sc, lw.k_proj.global_scale, lw.k_proj.N, K,
                lw.v_proj.fp4, lw.v_proj.sc, lw.v_proj.global_scale, lw.v_proj.N, V,
                nullptr, nullptr, 1.0f, 0, nullptr,
                M, lw.q_proj.K, st, coal256_pipe_mode, 0, 188,
                d_tc_splitk_scratch, tc_splitk_scratch_floats, v2 ? d_a_half_scaled : nullptr, v2, v3);
            return;
        }
        nvfp4_linear(X, lw.q_proj, Q, M, st);
        nvfp4_linear(X, lw.k_proj, K, M, st);
        nvfp4_linear(X, lw.v_proj, V, M, st);
    };
    hooks.kv_proj = [this](int l, const __nv_bfloat16* X, __nv_bfloat16* K, __nv_bfloat16* V, int M, cudaStream_t st) {
        const auto& lw = layers[(size_t)l];
        if (M <= 16) {
            const bool v2 = (use_coal256_v2 || use_coal256_v3) && M >= 2 && ((lw.k_proj.K & 255) == 0) && d_a_half_scaled != nullptr;
            const bool v3 = v2 && use_coal256_v3;
            if (v2) launch_mg_bf16_to_scaled_half(X, d_a_half_scaled, M, lw.k_proj.K, st);
            launch_mg_nvfp4_gemv_qkvg(
                X,
                nullptr, nullptr, 1.0f, 0, nullptr,
                lw.k_proj.fp4, lw.k_proj.sc, lw.k_proj.global_scale, lw.k_proj.N, K,
                lw.v_proj.fp4, lw.v_proj.sc, lw.v_proj.global_scale, lw.v_proj.N, V,
                nullptr, nullptr, 1.0f, 0, nullptr,
                M, lw.k_proj.K, st, coal256_pipe_mode, 0, 188,
                d_tc_splitk_scratch, tc_splitk_scratch_floats, v2 ? d_a_half_scaled : nullptr, v2, v3);
            return;
        }
        nvfp4_linear(X, lw.k_proj, K, M, st);
        nvfp4_linear(X, lw.v_proj, V, M, st);
    };
    hooks.o_proj = [this](int l, const __nv_bfloat16* X, __nv_bfloat16* Y, int M, cudaStream_t st) {
        nvfp4_linear(X, layers[(size_t)l].o_proj, Y, M, st, nullptr,
                     muse_glimmer_c1_verify_o_proj_max_splitk(use_coal256_v3));
    };
    hooks.mlp_forward = [this](int l, const __nv_bfloat16* X, __nv_bfloat16* Y, int B, cudaStream_t st) {
        const auto& lw = layers[(size_t)l];
        const bool v2 = (use_coal256_v2 || use_coal256_v3) && B >= 2 && B <= 16 && ((hidden_size & 255) == 0) &&
                        d_a_half_scaled != nullptr && d_mlp_half_scaled != nullptr;
        const bool v3 = v2 && use_coal256_v3;
        const bool skip_mlp_bf16 = v3 && ((inter_size & 255) == 0);
        if (B <= 16) {
            if (v2) launch_mg_bf16_to_scaled_half(X, d_a_half_scaled, B, hidden_size, st);
            const bool use_gu_sk2 = v2 && use_gate_up_sk2 && d_gate_up_splitk != nullptr;
            launch_mg_nvfp4_gate_up_swiglu(
                X,
                lw.gate_proj.fp4, lw.gate_proj.sc, lw.gate_proj.global_scale,
                lw.up_proj.fp4, lw.up_proj.sc, lw.up_proj.global_scale,
                skip_mlp_bf16 ? nullptr : d_mlp_act, B, inter_size, hidden_size, st, coal256_pipe_mode, 0, 188,
                v2 ? d_a_half_scaled : nullptr, v2 ? d_mlp_half_scaled : nullptr, v2,
                use_gu_sk2 ? d_gate_up_splitk : nullptr,
                use_gu_sk2 ? gate_up_splitk_floats : 0u,
                v3);
        } else {
            nvfp4_linear(X, lw.gate_proj, d_mlp_act, B, st);
            nvfp4_linear(X, lw.up_proj, d_dequant_scratch, B, st);
            launch_mg_swiglu(d_mlp_act, d_dequant_scratch, d_mlp_act, B * inter_size, st);
        }
        nvfp4_linear(d_mlp_act, lw.down_proj, Y, B, st,
                     (v2 && (inter_size & 255) == 0) ? d_mlp_half_scaled : nullptr,
                     muse_glimmer_c1_verify_down_proj_max_splitk(v3));
    };
    hooks.block_attn = [this](int, const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
                              const __nv_bfloat16* kc, const __nv_bfloat16* vc, __nv_bfloat16* out,
                              const int32_t* d_ap, int B, int cap, int win, cudaStream_t st) {
        if (use_df2_tc_attn &&
            muse_glimmer_df2_tc_attn_eligible(B, block_size, num_heads, num_kv_heads, head_dim) &&
            engine.d_attn_part_o && engine.d_attn_part_ml && d_ap && cap > 0) {
            launch_mg_df2_block_attn_splitk_tc(
                Q, K, V, kc, vc, engine.d_attn_part_o, engine.d_attn_part_ml, out, d_ap,
                B, cap, win, num_heads, num_kv_heads, head_dim, st);
            return;
        }
        if (win > 0) {
            launch_dflash2_block_attn(
                Q, K, V, kc, vc, out, 0, d_ap, B, cap, win,
                num_heads, num_kv_heads, head_dim, st);
        } else {
            dflash2_cuda::launch_block_attn(
                Q, K, V, kc, vc, out, d_ap, B, cap, 0,
                num_heads, num_kv_heads, head_dim, st);
        }
    };
    hooks.lm_head_and_topk = [this](const __nv_bfloat16* d_x, int nd, float* d_top_v, int32_t* d_top_i, cudaStream_t st) {
        const bool v2 = (use_coal256_v2 || use_coal256_v3) && nd >= 2 && nd <= 16 && ((hidden_size & 255) == 0) && d_a_half_scaled != nullptr;
        const bool v3 = v2 && use_coal256_v3;
        if (v2) launch_mg_bf16_to_scaled_half(d_x, d_a_half_scaled, nd, hidden_size, st);
        launch_mg_nvfp4_lm_head_softcap(
            d_x, pruned_lm_head.fp4, pruned_lm_head.sc, pruned_lm_head.global_scale,
            1.0f, 0.0f, d_logits_f32, nd, draft_vocab_size, hidden_size, st, coal256_pipe_mode, 0, 188,
            v2 ? d_a_half_scaled : nullptr, v2, v3);
        if (engine.cfg.selector_top_k == 16) {
            if (muse_glimmer_df2_use_splitv_topk16(
                    use_splitv_topk16, engine.cfg.selector_top_k, nd, topk_part_max_rows,
                    draft_vocab_size, d_topk_part_v != nullptr && d_topk_part_i != nullptr)) {
                launch_mg_topk16_splitv_f32(
                    d_logits_f32, d_top_v, d_top_i, d_draft_to_target,
                    d_topk_part_v, d_topk_part_i, nd, draft_vocab_size, st);
            } else {
                launch_dflash2_topk16(d_logits_f32, d_top_v, d_top_i, d_draft_to_target, nd, draft_vocab_size, st);
            }
        } else {
            dflash2_cuda::launch_topk_f32(d_logits_f32, d_top_v, d_top_i, d_draft_to_target, nd, draft_vocab_size, engine.cfg.selector_top_k, st);
        }
    };
    hooks.sel_hproj = [this](const __nv_bfloat16* d_x, __nv_bfloat16* d_h_sel, int nd, cudaStream_t) {
        engine.bf16_linear(d_x, df2_sel_hproj, d_h_sel, nd, sel_rank, hidden_size);
    };
    hooks.resolve_select_params = [this](const DFlash2SelectParams* user_sp) {
        return muse_glimmer_dflash2_resolve_select_params(user_sp, target_output_mult, target_logit_softcap);
    };
    hooks.select_path = [this](const int32_t* d_at, const float* d_top_v, const int32_t* d_top_i,
                               const __nv_bfloat16* d_h_sel, const __nv_bfloat16* d_pred_cb, const __nv_bfloat16* d_succ_cb,
                               int32_t* d_dt, const DFlash2SelectParams* d_sp, DraftTokenDist* d_qo,
                               int nd, int sr, int tk, cudaStream_t st) {
        if (sr > 0 && tk == 16) {
            launch_dflash2_select_path(
                d_at, d_top_v, d_top_i, d_h_sel, d_pred_cb, d_succ_cb, d_dt, nd, sr, st, d_sp, d_qo,
                use_select_par);
        } else {
            dflash2_cuda::launch_select_path(d_at, d_top_v, d_top_i, d_h_sel, d_pred_cb, d_succ_cb, d_dt, d_qo, nd, sr, tk, st);
        }
    };

    engine.use_cuda_graph = use_cuda_graph;
    engine.load(opts, std::move(hooks));

    num_layers = engine.cfg.num_layers;
    hidden_size = engine.cfg.hidden_size;
    num_heads = engine.cfg.num_heads;
    num_kv_heads = engine.cfg.num_kv_heads;
    head_dim = engine.cfg.head_dim;
    inter_size = engine.cfg.intermediate_size;
    block_size = engine.cfg.block_size;
    window_size = muse_glimmer_df2_resolve_window_size(
        use_fix_swa, engine.cfg.sliding_window, engine.swa_window);
    kv_cap = engine.max_kv_cap;
    group_size = engine.cfg.conv_group_size;
    sel_rank = engine.cfg.selector_rank;
    mask_id = engine.cfg.mask_token_id;
    rope_theta = engine.cfg.rope_theta;
    rms_norm_eps = engine.cfg.rms_norm_eps;
    target_layer_ids = engine.cfg.target_layer_ids;
    max_slots = engine.max_slots;
    use_cuda_graph = engine.use_cuda_graph;

    const int D = hidden_size;
    const int n_taps = (int)target_layer_ids.size();
    if (use_full_vocab) {
        draft_vocab_size = vocab_size;
        d_draft_to_target = nullptr;
        pruned_lm_head.N = vocab_size;
        pruned_lm_head.K = D;
        pruned_lm_head.global_scale = lm_head_gscale;
        // Zero-copy non-owning alias of target lm_head (NOT in engine.allocs; never freed by engine).
        pruned_lm_head.fp4 = const_cast<uint8_t*>(lm_head_fp4);
        pruned_lm_head.sc = const_cast<uint8_t*>(lm_head_sc);
    } else {
        draft_vocab_size = std::min(65536, vocab_size);
        auto hot_map = build_hot_draft_vocab_map(vocab_size, draft_vocab_size, tokenizer_json_path, 200000);
        if (hot_map.empty()) {
            hot_map.resize((size_t)vocab_size);
            for (int i = 0; i < vocab_size; ++i) hot_map[(size_t)i] = i;
        }
        draft_vocab_size = (int)hot_map.size();
        d_draft_to_target = reinterpret_cast<int32_t*>(engine.gpu_alloc((size_t)draft_vocab_size * sizeof(int32_t)));
        MGDF_CHECK_CUDA(cudaMemcpy(d_draft_to_target, hot_map.data(), (size_t)draft_vocab_size * sizeof(int32_t), cudaMemcpyHostToDevice));

        const int fp4_row = D / 2;
        const int sc_row = D / 16;
        const size_t fp4_bytes = (size_t)draft_vocab_size * (size_t)fp4_row;
        const size_t sc_bytes = (size_t)draft_vocab_size * (size_t)sc_row;
        pruned_lm_head.N = draft_vocab_size;
        pruned_lm_head.K = D;
        pruned_lm_head.global_scale = lm_head_gscale;
        pruned_lm_head.fp4 = reinterpret_cast<uint8_t*>(engine.gpu_alloc(fp4_bytes));
        pruned_lm_head.sc = reinterpret_cast<uint8_t*>(engine.gpu_alloc(sc_bytes));
        dflash2_cuda::launch_gather_rows_u8(lm_head_fp4, d_draft_to_target, pruned_lm_head.fp4, draft_vocab_size, fp4_row, stream);
        dflash2_cuda::launch_gather_rows_u8(lm_head_sc, d_draft_to_target, pruned_lm_head.sc, draft_vocab_size, sc_row, stream);
    }

    const size_t max_w_elems = std::max((size_t)D * (size_t)(n_taps * D), (size_t)inter_size * (size_t)D);
    d_dequant_scratch = reinterpret_cast<__nv_bfloat16*>(engine.gpu_alloc(sizeof(__nv_bfloat16) * max_w_elems));
    d_mlp_act = reinterpret_cast<__nv_bfloat16*>(engine.gpu_alloc(sizeof(__nv_bfloat16) * (size_t)block_size * (size_t)inter_size));
    d_logits_f32 = reinterpret_cast<float*>(engine.gpu_alloc(sizeof(float) * (size_t)block_size * (size_t)draft_vocab_size));
    if (muse_glimmer_df2_needs_splitv_scratch(use_splitv_topk16, engine.cfg.selector_top_k)) {
        topk_part_max_rows = std::max(block_size, 16);
        d_topk_part_v = reinterpret_cast<float*>(engine.gpu_alloc(sizeof(float) * (size_t)topk_part_max_rows * 12u * 16u));
        d_topk_part_i = reinterpret_cast<int32_t*>(engine.gpu_alloc(sizeof(int32_t) * (size_t)topk_part_max_rows * 12u * 16u));
    } else {
        topk_part_max_rows = 0;
        d_topk_part_v = nullptr;
        d_topk_part_i = nullptr;
    }
    if (use_coal256_v2 || use_coal256_v3) {
        const int q_dim_alloc = num_heads * head_dim;
        const int kv_dim_alloc = num_kv_heads * head_dim;
        const size_t max_sk_n = (size_t)std::max(8192, std::max(D, q_dim_alloc + 2 * kv_dim_alloc));
        tc_splitk_scratch_floats = 4u * 16u * max_sk_n;
        const size_t max_a_k = (size_t)std::max(n_taps * D, std::max(D, q_dim_alloc));
        max_a_half_k_ = (int)max_a_k;
        d_a_half_scaled = reinterpret_cast<__half*>(engine.gpu_alloc(sizeof(__half) * 16u * max_a_k));
        d_mlp_half_scaled = reinterpret_cast<__half*>(engine.gpu_alloc(sizeof(__half) * 16u * (size_t)inter_size));
        if (use_gate_up_sk2) {
            gate_up_splitk_floats = 4u * 16u * (size_t)inter_size;
            d_gate_up_splitk = reinterpret_cast<float*>(engine.gpu_alloc(sizeof(float) * gate_up_splitk_floats));
        } else {
            gate_up_splitk_floats = 0;
            d_gate_up_splitk = nullptr;
        }
        if (use_coal256_v3) {
            launch_mg_init_v3_carveout();
        }
    } else {
        tc_splitk_scratch_floats = 2u * 16u * 8192u;
        max_a_half_k_ = 0;
        d_a_half_scaled = nullptr;
        d_mlp_half_scaled = nullptr;
        gate_up_splitk_floats = 0;
        d_gate_up_splitk = nullptr;
    }
    d_tc_splitk_scratch = reinterpret_cast<float*>(engine.gpu_alloc(sizeof(float) * tc_splitk_scratch_floats));

    MGDF_CHECK_CUDA(cudaStreamSynchronize(stream));
    loaded = true;
    fprintf(stderr,
            "[warpgrid] MuseGlimmer DFlash2 CUDA loaded (%d layers, block=%d, mask=%d, hot_vocab=%d, nvfp4=1, "
            "coal256_pipe=%d, coal256_v2=%d, coal256_v3=%d, gate_up_sk2=%d, rope_lut=%d, tc_attn=%d, full_vocab=%d, splitv_topk16=%d, "
            "select_par=%d, fix_swa=%d, fast_commit=%d)\n",
            num_layers, block_size, mask_id, draft_vocab_size,
            coal256_pipe_mode, use_coal256_v2 ? 1 : 0, use_coal256_v3 ? 1 : 0, use_gate_up_sk2 ? 1 : 0, use_verify_fast_epilogue ? 1 : 0,
            use_df2_tc_attn ? 1 : 0,
            use_full_vocab ? 1 : 0, use_splitv_topk16 ? 1 : 0, use_select_par ? 1 : 0,
            use_fix_swa ? 1 : 0, use_fast_commit ? 1 : 0);
}

void MuseGlimmerDFlash2::reset_slot(int slot_id) {
    engine.reset_slot(slot_id);
}

void MuseGlimmerDFlash2::store_context_kv(
    const __nv_bfloat16* aux_taps, int aux_stride, int T, int start_pos, int slot_id) {
    if (!use_cuda_graph) engine.use_cuda_graph = false;
    engine.store_context_kv(aux_taps, aux_stride, T, start_pos, slot_id);
}

int MuseGlimmerDFlash2::draft_tokens(
    int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id,
    const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q) {
    if (!use_cuda_graph) engine.use_cuda_graph = false;
    return engine.draft_tokens(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id, sel_params, h_out_q);
}

}
