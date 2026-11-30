#include "rem5-env.h"
#include "models.h"
#include "../llama-memory-hybrid.h"
#ifdef REM5_ANE_AVAILABLE
#include "../rem5-ane-graph.h"
#endif
#include "llama-memory-recurrent.h"

void llama_model_qwen35::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);
    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    // Load linear attention (gated delta net) parameters
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // Mark recurrent layers (linear attention layers). MTP layers are dense
    // attention-only and must be flagged non-recurrent.
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    switch (hparams.n_layer()) {
        case 24: type = hparams.n_embd == 1024 ? LLM_TYPE_0_8B : LLM_TYPE_2B; break;
        case 32: type = hparams.n_embd == 2560 ? LLM_TYPE_4B : LLM_TYPE_9B; break;
        case 64: type = LLM_TYPE_27B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen35::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const auto nf = nextn_flags(ml);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), { n_embd }, 0);
    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);

    // optional projection of the embeddings output
    cls_out   = create_tensor(tn(LLM_TENSOR_CLS_OUT, "weight"), { n_embd, hparams.n_embd_out() }, TENSOR_NOT_REQUIRED);
    cls_out_b = create_tensor(tn(LLM_TENSOR_CLS_OUT, "bias"),   { hparams.n_embd_out() },         TENSOR_NOT_REQUIRED);

    // if output is NULL, init from the input tok embed
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    auto load_block_trunk = [&](int il, int flags) {
        auto & layer = layers[il];

        // Calculate dimensions from hyperparameters
        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", il), { n_embd }, flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", il), { n_embd }, flags);

        if (!hparams.is_recr(il)) {
            // Attention layers
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            // Q/K normalization for attention layers
            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);
        } else {
            // Linear attention (gated delta net) specific tensors
            // Create tensors with calculated dimensions
            layer.wqkv           = create_tensor(tn(LLM_TENSOR_ATTN_QKV,       "weight", il), { n_embd, key_dim * 2 + value_dim }, TENSOR_NOT_REQUIRED);
            layer.wqkv_gate      = create_tensor(tn(LLM_TENSOR_ATTN_GATE,      "weight", il), { n_embd, value_dim }, TENSOR_NOT_REQUIRED);
            layer.ssm_conv1d     = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,     "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt         = create_tensor(tn(LLM_TENSOR_SSM_DT,         "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a          = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,             il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_beta       = create_tensor(tn(LLM_TENSOR_SSM_BETA,       "weight", il), { n_embd, n_v_heads }, flags);
            layer.ssm_alpha      = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,      "weight", il), { n_embd, n_v_heads }, flags);
            layer.ssm_norm       = create_tensor(tn(LLM_TENSOR_SSM_NORM,       "weight", il), { head_v_dim }, flags);
            layer.ssm_out        = create_tensor(tn(LLM_TENSOR_SSM_OUT,        "weight", il), { value_dim, n_embd }, flags);
        }

        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), {n_embd,   n_ff}, flags);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), {  n_ff, n_embd}, flags);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), {n_embd,   n_ff}, flags);
    };

    auto load_block_mtp = [&](int il) {
        auto & layer = layers[il];

        // MTP block looks like a full-attention Qwen3.5 decoder block.
        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", il), { n_embd }, mtp_flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", il), { n_embd }, mtp_flags);

        create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, mtp_flags);
        layer.wo          = create_tensor(tn(LLM_TENSOR_ATTN_OUT,    "weight", il), { n_embd_head_k * n_head, n_embd }, mtp_flags);
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, mtp_flags);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, mtp_flags);

        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), {n_embd,   n_ff}, mtp_flags);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), {  n_ff, n_embd}, mtp_flags);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), {n_embd,   n_ff}, mtp_flags);

        // NextN-specific tensors that define the MTP block.
        layer.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", il), { 2 * n_embd, n_embd }, mtp_flags);
        layer.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", il), { n_embd },              mtp_flags);
        layer.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", il), { n_embd },              mtp_flags);
        layer.nextn.embed_tokens     = create_tensor(tn(LLM_TENSOR_NEXTN_EMBED_TOKENS,     "weight", il), { n_embd, n_vocab },     mtp_flags|TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_head = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", il), { n_embd, n_vocab },     mtp_flags|TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", il), { n_embd },              mtp_flags|TENSOR_NOT_REQUIRED);
    };

    for (int i = 0; i < n_layer; ++i) {
        load_block_trunk(i, trunk_flags);
    }
    for (int i = n_layer; i < n_layer_all; ++i) {
        load_block_mtp(i);
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen35::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

llama_model_qwen35::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    cb(inpL, "model.input_embed", -1);

    auto * inp = build_inp_mem_hybrid();

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    int il_start = 0;
    if (appl_halves_ok(n_tokens)) {
        // appllama halves: layers 0 .. n_layer-2 on the batch's two halves, interleaved so that the Neural Engine's FFN
        // slice of one half runs while the GPU works on the other; the last layer (output rows) runs on the whole batch
        // the first half has 512 rows; the second the rest (512 for a full batch, fewer for an odd-sized one)
        // with 256-row programs (REM5_ANE_ROWS2) a batch of 512 rows or fewer splits as 256 + the rest
        const int64_t T2 = (n_tokens > 512 || appllama::ane_rows2() == 0) ? 512 : appllama::ane_rows2(), T2b = n_tokens - T2;
        ggml_tensor * h[2] = {
            ggml_view_2d(ctx0, inpL, n_embd, T2,  inpL->nb[1], 0),
            ggml_view_2d(ctx0, inpL, n_embd, T2b, inpL->nb[1], T2 * inpL->nb[1]) };
        appl_ffn_pend pend1; ggml_tensor * res1 = nullptr; bool have_pend1 = false;
        auto finish = [&](const appl_ffn_pend & p, ggml_tensor * residual, int il_) {
            ggml_tensor * o = ggml_add(ctx0, appl_ffn_end(p), residual);
            return build_cvec(o, il_);
        };
        auto attn_part = [&](ggml_tensor * x, int il_, int half, appl_gdn_carry & carry, ggml_tensor ** residual) {
            ggml_tensor * c = build_norm(x, model.layers[il_].attn_norm, nullptr, LLM_NORM_RMS, il_);
            c = appl_gdn_half(inp->get_recr(), c, il_, half, carry);
            c = ggml_add(ctx0, c, x);
            *residual = c;
            return build_norm(c, model.layers[il_].attn_post_norm, nullptr, LLM_NORM_RMS, il_);
        };
        for (int il = 0; il < n_layer - 1; ++il) {
            res->t_layer_inp[il] = nullptr;
            if (hparams.is_recr(il)) {
                appl_gdn_carry carry;
                ggml_tensor * r0;
                ggml_tensor * p0in = attn_part(h[0], il, 0, carry, &r0);
                appl_ffn_pend f0 = appl_ffn_begin(p0in, il, 0);
                if (have_pend1) { h[1] = finish(pend1, res1, il - 1); have_pend1 = false; }
                ggml_tensor * r1;
                ggml_tensor * p1in = attn_part(h[1], il, 1, carry, &r1);
                h[0] = finish(f0, r0, il);
                ggml_build_forward_expand(gf, h[0]);
                pend1 = appl_ffn_begin(p1in, il, 1); res1 = r1; have_pend1 = true;
            } else {
                if (have_pend1) { h[1] = finish(pend1, res1, il - 1); have_pend1 = false; }
                ggml_tensor * full = ggml_concat(ctx0, h[0], h[1], 1);
                ggml_tensor * c = build_norm(full, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
                c = build_layer_attn(inp->get_attn(), c, inp_pos, il);
                c = ggml_add(ctx0, c, full);
                ggml_tensor * post = build_norm(c, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
                ggml_tensor * r0 = ggml_view_2d(ctx0, c, n_embd, T2, c->nb[1], 0);
                ggml_tensor * r1 = ggml_view_2d(ctx0, c, n_embd, T2b, c->nb[1], T2 * c->nb[1]);
                ggml_tensor * q0 = ggml_cont(ctx0, ggml_view_2d(ctx0, post, n_embd, T2, post->nb[1], 0));
                ggml_tensor * q1 = ggml_cont(ctx0, ggml_view_2d(ctx0, post, n_embd, T2b, post->nb[1], T2 * post->nb[1]));
                appl_ffn_pend f0 = appl_ffn_begin(q0, il, 0);
                pend1 = appl_ffn_begin(q1, il, 1); res1 = r1; have_pend1 = true;
                h[0] = finish(f0, r0, il);
                ggml_build_forward_expand(gf, h[0]);
            }
        }
        if (have_pend1) { h[1] = finish(pend1, res1, n_layer - 2); }
        inpL = ggml_concat(ctx0, h[0], h[1], 1);
        il_start = n_layer - 1;
    }

    // MTP/NextN layers are loaded as extra decoder blocks but not executed in the main pass.
    for (int il = il_start; il < n_layer; ++il) {
        res->t_layer_inp[il] = inpL;

        ggml_tensor * inpSA = inpL;

        cur = build_norm(inpL, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        ggml_build_forward_expand(gf, cur);

        // Determine layer type and build appropriate attention mechanism
        if (hparams.is_recr(il)) {
            // Linear attention layer (gated delta net)
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            // Full attention layer
            cur = build_layer_attn(inp->get_attn(), cur, inp_pos, il);
        }

        if (il == n_layer - 1 && crop_before_nextn(inp_out_ids)) {
            cur   = ggml_get_rows(ctx0, cur,   inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        // Residual connection
        cur = ggml_add(ctx0, cur, inpSA);
        cb(cur, "attn_residual", il);

        // Save the tensor before post-attention norm for residual connection
        ggml_tensor * ffn_residual = cur;

        // Post-attention norm
        ggml_tensor * attn_post_norm = build_norm(cur, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
        cb(attn_post_norm, "attn_post_norm", il);

        // Dense FFN layer - without residual connection
        cur = build_layer_ffn(attn_post_norm, il);
        cb(cur, "ffn_out", il);

        // Residual connection for FFN - add to the tensor from before post_attention_layernorm
        cur = ggml_add(ctx0, cur, ffn_residual);
        cb(cur, "post_ffn", il);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // Input for next layer
        inpL = cur;
    }
    cur = inpL;

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    if (crop_after_nextn(inp_out_ids)) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    if (model.cls_out) {
        ggml_tensor * embd = build_lora_mm(model.cls_out, cur);
        if (model.cls_out_b) {
            embd = ggml_add(ctx0, embd, model.cls_out_b);
        }
        cb(embd, "result_embd_proj", -1);
        res->t_embd = embd;
        ggml_build_forward_expand(gf, embd);
    }

    // LM head
    cur = build_lora_mm(model.output, cur, model.output_s);

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen35::graph::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = input->ne[1] / ubatch.n_seqs;

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input, model.layers[il].wqkv_s);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input, model.layers[il].wqkv_gate_s);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen35::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated_silu = ggml_silu(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated_silu);
}

ggml_tensor * llama_model_qwen35::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // Order: joint QG projection, QG split, Q norm, KV projection, K norm, RoPE, attention

    // Qwen3Next uses a single Q projection that outputs query + gate
    auto [Qcur_full, Kcur, Vcur] = build_qkv(model.layers[il], cur,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            il, false);
    cb(Qcur_full, "Qcur_full", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    // Apply Q normalization
    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    // Apply K normalization
    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply MRoPE
    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    // Attention computation
    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    cur = nullptr;
#ifdef REM5_ANE_AVAILABLE
    // rem5 (11/30, REM5_ANE_ATTN=1): the first KV group's query heads on the Neural Engine, the other groups in the GPU's
    // flash attention at the same time (the Neural Engine is idle here: the halves have joined for this layer)
    {
        static const int min_rows = rem5_getenv("REM5_ANE_ATTN_MIN") ? atoi(rem5_getenv("REM5_ANE_ATTN_MIN")) : 512;
        const int HQ = (int) (n_head / n_head_kv);
        appllama::attn_ud * aud = nullptr;
        if (n_tokens >= min_rows && n_head_kv > 1 && n_head % n_head_kv == 0 && cparams.flash_attn && !cparams.training &&
            !inp->self_attn_mask.rows && !inp->self_k_rot[il] && !inp->self_v_rot[il] && n_embd_head == 256) {
            aud = appllama::ane_attn_ud(&model, il, (int) hparams.n_layer(), (int) n_embd_head, HQ);
        }
        const int n_kv_now = aud ? (int) inp->mctx->get_n_kv() : 0;
        // REM5_ANE_ATTN_MINKV: only from this KV length on (shallow attention is short: the copies and sync cost more)
        static const int min_kv = rem5_getenv("REM5_ANE_ATTN_MINKV") ? atoi(rem5_getenv("REM5_ANE_ATTN_MINKV")) : 0;
        if (aud && n_tokens <= appllama::ane_attn_ud_max_rows(aud) && n_kv_now <= appllama::ane_attn_ud_max_kv(aud) && n_kv_now >= min_kv) {
            ggml_build_forward_expand(gf, Qcur);
            ggml_build_forward_expand(gf, Vcur);
            ggml_build_forward_expand(gf, Kcur);
            const auto * mctx_cur = inp->mctx;
            ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, Kcur, inp->get_k_idxs(), il));
            ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, Vcur, inp->get_v_idxs(), il));
            ggml_tensor * k = mctx_cur->get_k(ctx0, il);   // [D, n_head_kv, n_kv, streams]
            ggml_tensor * v = mctx_cur->get_v(ctx0, il);
            if (v->nb[1] <= v->nb[2] && k->ne[3] == 1 && k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16) {
                ggml_tensor * mask = inp->self_attn_mask.raw;
                ggml_tensor * k0 = ggml_view_2d(ctx0, k, n_embd_head, k->ne[2], k->nb[2], 0);
                ggml_tensor * v0 = ggml_view_2d(ctx0, v, n_embd_head, v->ne[2], v->nb[2], 0);
                ggml_tensor * started = appllama::ane_attn_start(ctx0, Qcur, k0, v0, mask, aud);
                ggml_build_forward_expand(gf, started);
                ggml_tensor * qg = ggml_view_3d(ctx0, Qcur, n_embd_head, n_head - HQ, n_tokens, Qcur->nb[1], Qcur->nb[2], HQ * Qcur->nb[1]);
                ggml_tensor * kg = ggml_view_4d(ctx0, k, n_embd_head, n_head_kv - 1, k->ne[2], k->ne[3], k->nb[1], k->nb[2], k->nb[3], k->nb[1]);
                ggml_tensor * vg = ggml_view_4d(ctx0, v, n_embd_head, n_head_kv - 1, v->ne[2], v->ne[3], v->nb[1], v->nb[2], v->nb[3], v->nb[1]);
                ggml_tensor * g = build_attn_mha(qg, kg, vg, nullptr, mask, nullptr, nullptr, nullptr, 0, kq_scale, il);
                ggml_tensor * a = appllama::ane_attn_join(ctx0, started, (int) n_embd_head, HQ, (int) n_tokens, aud);
                a = ggml_reshape_2d(ctx0, a, n_embd_head * HQ, n_tokens);
                cur = ggml_concat(ctx0, a, g, 0);
            }
        }
    }
#endif
    if (!cur) {
    cur = build_attn(inp,
                nullptr, nullptr, nullptr,
                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    }
    cb(cur, "attn_pregate", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen35::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = d_inner / num_v_heads;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);

    // Input projections
    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    ggml_tensor * beta = build_lora_mm(model.layers[il].ssm_beta, cur, model.layers[il].ssm_beta_s);
    beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);
    cb(beta, "beta", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * alpha = build_lora_mm(model.layers[il].ssm_alpha, cur, model.layers[il].ssm_alpha_s);
    alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    cb(alpha, "alpha", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];
    const int64_t conv_channels    = d_inner + 2 * hparams.ssm_n_group * hparams.ssm_d_state;

    ggml_tensor * conv_input = build_conv_state(inp, conv_states_all, qkv_mixed, conv_kernel_size, conv_channels, il);

    // appllama tape mode: the delta-net state row comes from s_copy_tape (plane 1 on a rollback), the conv state keeps s_copy
    ggml_tensor * state = mctx_cur->is_tape() ?
        build_rs(ssm_states_all, inp->s_copy_tape, nullptr, hparams.n_embd_s(), n_seqs,
                 mctx_cur->get_n_rs(), mctx_cur->get_head(), mctx_cur->get_size(), mctx_cur->get_rs_z(), nullptr) :
        build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    // Calculate the total conv dimension
    int64_t qkv_dim = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;
    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, qkv_dim);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);


    const float eps_norm = hparams.f_norm_rms_eps;

    q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);

    //q_conv = ggml_cont_4d(ctx0, q_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs);
    //k_conv = ggml_cont_4d(ctx0, k_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs);
    //v_conv = ggml_cont_4d(ctx0, v_conv, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);

    // if head keys and value keys are different, repeat to force tensors into matching shapes
    // note: need explicit repeat only if we are not using the fused GDN.
    if (num_k_heads != num_v_heads && (!cparams.fused_gdn_ar || !cparams.fused_gdn_ch)) {
        GGML_ASSERT(num_v_heads % num_k_heads == 0);
        q_conv = ggml_repeat_4d(ctx0, q_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
        k_conv = ggml_repeat_4d(ctx0, k_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
    }

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);

    // z: [head_dim, n_heads, n_tokens, n_seqs] -> [n_heads * n_tokens * n_seqs, head_dim]
    ggml_tensor * z_2d = ggml_reshape_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);

    // Apply gated normalization: self.norm(core_attn_out, z)
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    // Final reshape: [head_dim, n_heads, n_tokens, n_seqs] -> [n_heads * head_dim , n_tokens * n_seqs ]
    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    cb(final_output, "final_output", il);

    // Output projection
    cur = build_lora_mm(model.layers[il].ssm_out, final_output, model.layers[il].ssm_out_s);
    cb(cur, "linear_attn_out", il);

    return cur;
}

// ---------------------------------------------------------------------------------------------------------------------
// appllama halves

bool llama_model_qwen35::graph::appl_halves_ok(int64_t n_tokens) const {
#ifdef REM5_ANE_AVAILABLE
    static const bool on = rem5_getenv("REM5_HALVES") && atoi(rem5_getenv("REM5_HALVES")) != 0;
    const auto * mctx_h = static_cast<const llama_memory_hybrid_context *>(mctx);
    const auto * rc = mctx_h ? mctx_h->get_recr() : nullptr;
    // REM5_HALVES_MIN: the smallest second half (an odd-sized batch of 512 + that or more rows also runs as halves)
    static const int min_b = [] { const char * e = rem5_getenv("REM5_HALVES_MIN"); return e ? atoi(e) : 256; }();   // 768 rows +12%, 896 +19%; 705 and less no gain (11/30)
    // with 256-row programs: REM5_HALVES_MIN2 (default 64) is the smallest second half, after 512 or after 256 rows
    static const int min_b2 = [] { const char * e = rem5_getenv("REM5_HALVES_MIN2"); return e ? atoi(e) : 128; }();   // 384 rows +8%, 320 none (11/30)
    const int r2 = appllama::ane_rows2();
    // above 512 rows both halves use the 512-row programs (the sizes are not mixed in a layer), so min_b applies there
    const bool size_ok = (r2 > 0 && n_tokens <= 512) ? n_tokens >= r2 + std::max(1, min_b2) : n_tokens >= 512 + std::max(1, min_b);
    return on && n_tokens <= 2 * 512 && size_ok && ubatch.n_seqs == 1 && ubatch.equal_seqs() && (!loras || loras->empty()) &&
           rc && (rc->is_tape() || cparams.n_rs_seq == 0);
#else
    GGML_UNUSED(n_tokens);
    return false;
#endif
}

llama_model_qwen35::graph::appl_ffn_pend llama_model_qwen35::graph::appl_ffn_begin(ggml_tensor * cur, int il, int slot) {
    appl_ffn_pend p;
    p.rows = cur->ne[1];
#ifdef REM5_ANE_AVAILABLE
    const auto & L = model.layers[il];
    const int n_ff_l = (int) L.ffn_gate->ne[1];
    const int C = appllama::ane_share_channels(n_ff_l, (int) cur->ne[1], true);
    if (C > 0 && !L.ffn_up_s && !L.ffn_gate_s && !L.ffn_down_s && cur->type == GGML_TYPE_F32) {
        std::vector<appllama::ffn_tensors> all;
        for (int i = 0; i < (int) hparams.n_layer(); i++) all.push_back({ model.layers[i].ffn_gate, model.layers[i].ffn_up, model.layers[i].ffn_down });
        appllama::ane_ffn * a = appllama::ane_for_model(&model, (int) n_embd, n_ff_l, C, (int) hparams.n_layer(), all);
        appllama::layer_ud * ud = a ? appllama::ane_layer_ud(&model, il, slot) : nullptr;
        // a batch of 512 rows or fewer runs its halves on the 256-row programs: a layer without one runs on the GPU
        if (ud && n_tokens <= 512 && !appllama::ane_layer_has_rows2(&model, il)) ud = nullptr;
        if (ud) {
            ggml_tensor * x = ggml_is_contiguous(cur) ? cur : ggml_cont(ctx0, cur);
            p.started = appllama::ane_start(ctx0, x, ud);
            ggml_build_forward_expand(gf, p.started);
            const int Cg = n_ff_l - C;
            ggml_tensor * wg = ggml_view_2d(ctx0, L.ffn_gate, L.ffn_gate->ne[0], Cg, L.ffn_gate->nb[1], 0);
            ggml_tensor * wu = ggml_view_2d(ctx0, L.ffn_up,   L.ffn_up->ne[0],   Cg, L.ffn_up->nb[1],   0);
            ggml_tensor * wd = ggml_view_2d(ctx0, L.ffn_down, Cg, L.ffn_down->ne[1], L.ffn_down->nb[1], 0);
            ggml_tensor * h = ggml_swiglu_split(ctx0, build_lora_mm(wg, x, nullptr), build_lora_mm(wu, x, nullptr));
            p.dg = build_lora_mm(wd, h, nullptr);
            ggml_build_forward_expand(gf, p.dg);
            p.ud = ud;
            return p;
        }
    }
#endif
    GGML_UNUSED(slot);
    p.out = build_layer_ffn(cur, il);
    ggml_build_forward_expand(gf, p.out);
    return p;
}

ggml_tensor * llama_model_qwen35::graph::appl_ffn_end(const appl_ffn_pend & p) {
    if (p.out) return p.out;
#ifdef REM5_ANE_AVAILABLE
    ggml_tensor * joined = appllama::ane_join(ctx0, p.started, (int) n_embd, (int) p.rows, (appllama::layer_ud *) p.ud);
    return ggml_add(ctx0, p.dg, joined);
#else
    return nullptr;
#endif
}

// the delta-net layer on half `half` of the batch: half 0 starts from the cache (folding a pending tape rollback in),
// half 1 from half 0's conv tail and state, and writes the conv and delta-net states back
ggml_tensor * llama_model_qwen35::graph::appl_gdn_half(llm_graph_input_rs * inp, ggml_tensor * cur, int il, int half, appl_gdn_carry & carry) {
    const auto * mctx_cur = inp->mctx;
    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = d_inner / num_v_heads;
    const int64_t n_seq_tokens = cur->ne[1];
    const int64_t n_seqs       = 1;

    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;
    ggml_tensor * beta = build_lora_mm(model.layers[il].ssm_beta, cur, model.layers[il].ssm_beta_s);
    beta = ggml_sigmoid(ctx0, ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs));
    ggml_tensor * alpha = build_lora_mm(model.layers[il].ssm_alpha, cur, model.layers[il].ssm_alpha_s);
    alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    ggml_tensor * gate = ggml_mul(ctx0, ggml_softplus(ctx0, ggml_add(ctx0, alpha, model.layers[il].ssm_dt)), model.layers[il].ssm_a);
    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);
    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];
    const int64_t conv_channels    = d_inner + 2 * hparams.ssm_n_group * hparams.ssm_d_state;

    ggml_tensor * prev = nullptr;
    if (half == 0) {
        prev = build_rs(inp, conv_states_all, hparams.n_embd_r(), n_seqs);
        prev = ggml_reshape_3d(ctx0, prev, conv_kernel_size - 1, conv_channels, n_seqs);
    } else {
        prev = carry.conv_tail;
    }
    ggml_tensor * conv_input = ggml_concat(ctx0, prev, ggml_transpose(ctx0, qkv_mixed), 0);
    if (half == 0) {
        carry.conv_tail = ggml_cont(ctx0, ggml_view_3d(ctx0, conv_input, conv_kernel_size - 1, conv_channels, n_seqs,
                conv_input->nb[1], conv_input->nb[2], ggml_row_size(conv_input->type, n_seq_tokens)));
    } else {
        build_conv_state_store(inp, conv_states_all, conv_input, conv_kernel_size - 1, 0);
    }

    ggml_tensor * conv_out = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv_input, conv_kernel));
    const int64_t qkv_dim = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;
    const size_t nb1_qkv = ggml_row_size(conv_out->type, qkv_dim);
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_out, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_out->type, head_k_dim), nb1_qkv, nb1_qkv * n_seq_tokens, 0);
    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_out, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_out->type, head_k_dim), nb1_qkv, nb1_qkv * n_seq_tokens, head_k_dim * num_k_heads * ggml_element_size(conv_out));
    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_out, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_out->type, head_v_dim), nb1_qkv, nb1_qkv * n_seq_tokens, ggml_row_size(conv_out->type, 2 * head_k_dim * num_k_heads));
    q_conv = build_gdn_l2_norm(ctx0, q_conv, hparams.f_norm_rms_eps);
    k_conv = build_gdn_l2_norm(ctx0, k_conv, hparams.f_norm_rms_eps);
    GGML_ASSERT(num_k_heads == num_v_heads || (cparams.fused_gdn_ar && cparams.fused_gdn_ch));

    const size_t row_size = hparams.n_embd_s() * ggml_element_size(ssm_states_all);
    const auto kv_head = mctx_cur->get_head();
    ggml_tensor * s = nullptr;
    if (half == 0) {
        if (mctx_cur->is_tape()) {
            s = build_rs(ssm_states_all, inp->s_copy_tape, nullptr, hparams.n_embd_s(), n_seqs,
                         mctx_cur->get_n_rs(), mctx_cur->get_head(), mctx_cur->get_size(), mctx_cur->get_rs_z(), nullptr);
            s = ggml_reshape_4d(ctx0, s, head_v_dim, head_v_dim, num_v_heads, n_seqs);
            s = appl_tape_fold(inp, ssm_states_all, s, head_v_dim, num_v_heads, head_k_dim, num_k_heads, il);
        } else {
            s = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
            s = ggml_reshape_4d(ctx0, s, head_v_dim, head_v_dim, num_v_heads, n_seqs);
        }
    } else {
        s = carry.state;
    }
    auto at = build_delta_net(q_conv, k_conv, v_conv, gate, beta, s, il);
    if (half == 0) {
        carry.state = at.second;
    } else {
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, at.second,
                ggml_view_2d(ctx0, ssm_states_all, hparams.n_embd_s(), n_seqs, ssm_states_all->nb[1], kv_head * row_size)));
    }
    ggml_tensor * z_2d = ggml_reshape_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);
    ggml_tensor * normed = build_norm_gated(at.first, model.layers[il].ssm_norm, z_2d, il);
    ggml_tensor * out = ggml_reshape_2d(ctx0, normed, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    return build_lora_mm(model.layers[il].ssm_out, out, model.layers[il].ssm_out_s);
}

ggml_tensor * llama_model_qwen35::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    // Qwen3.5 does not use MoE FFN
    GGML_ASSERT(model.layers[il].ffn_gate_inp == nullptr);

#ifdef REM5_ANE_AVAILABLE
    // appllama (M5): in prompt reading, the last intermediate channels go to the Neural Engine (started before the
    // GPU's share, joined after it) and the GPU runs the rest - the two run at the same time.
    {
        const auto & L = model.layers[il];
        const int n_ff_l = (int) L.ffn_gate->ne[1];
        const int C = appllama::ane_share_channels(n_ff_l, (int) cur->ne[1]);
        if (C > 0 && !L.ffn_up_s && !L.ffn_gate_s && !L.ffn_down_s && il < (int) hparams.n_layer() &&
            cur->type == GGML_TYPE_F32 && (!loras || loras->empty())) {
            std::vector<appllama::ffn_tensors> all;
            for (int i = 0; i < (int) hparams.n_layer(); i++) {
                all.push_back({ model.layers[i].ffn_gate, model.layers[i].ffn_up, model.layers[i].ffn_down });
            }
            appllama::ane_ffn * a = appllama::ane_for_model(&model, (int) n_embd, n_ff_l, C, (int) hparams.n_layer(), all);
            appllama::layer_ud * ud = a ? appllama::ane_layer_ud(&model, il) : nullptr;
            if (ud) {
                ggml_tensor * x = ggml_is_contiguous(cur) ? cur : ggml_cont(ctx0, cur);
                ggml_tensor * started = appllama::ane_start(ctx0, x, ud);
                ggml_build_forward_expand(gf, started);
                const int Cg = n_ff_l - C;
                ggml_tensor * wg = ggml_view_2d(ctx0, L.ffn_gate, L.ffn_gate->ne[0], Cg, L.ffn_gate->nb[1], 0);
                ggml_tensor * wu = ggml_view_2d(ctx0, L.ffn_up,   L.ffn_up->ne[0],   Cg, L.ffn_up->nb[1],   0);
                ggml_tensor * wd = ggml_view_2d(ctx0, L.ffn_down, Cg, L.ffn_down->ne[1], L.ffn_down->nb[1], 0);
                ggml_tensor * g = build_lora_mm(wg, x, nullptr);
                ggml_tensor * u = build_lora_mm(wu, x, nullptr);
                ggml_tensor * h = ggml_swiglu_split(ctx0, g, u);
                ggml_tensor * dg = build_lora_mm(wd, h, nullptr);
                ggml_tensor * joined = appllama::ane_join(ctx0, started, (int) n_embd, (int) x->ne[1], ud);
                cur = ggml_add(ctx0, dg, joined);
                cb(cur, "ffn_out", il);
                return cur;
            }
        }
    }
#endif

    cur = build_ffn(cur,
        model.layers[il].ffn_up, NULL, model.layers[il].ffn_up_s,
        model.layers[il].ffn_gate, NULL, model.layers[il].ffn_gate_s,
        model.layers[il].ffn_down, NULL, model.layers[il].ffn_down_s,
        NULL,
        LLM_FFN_SILU, LLM_FFN_PAR, il);
    cb(cur, "ffn_out", il);

    return cur;
}

// LLM_GRAPH_TYPE_DECODER_MTP draft head for Qwen3.5/3.6 dense series
llama_model_qwen35::graph_mtp::graph_mtp(const llm_graph_params & params)
    : llm_graph_context(params) {
    GGML_ASSERT(hparams.n_layer_nextn > 0 && "QWEN35 MTP requires n_layer_nextn > 0");
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "QWEN35 MTP currently only supports a single MTP block");

    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // hparams.n_layer includes both main model layers and MTP layers. The MTP
    // layer is stored immediately after the main layers in model.layers[].
    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && "MTP block missing nextn.eh_proj");
    GGML_ASSERT(layer.nextn.enorm   && "MTP block missing nextn.enorm");
    GGML_ASSERT(layer.nextn.hnorm   && "MTP block missing nextn.hnorm");

    // TODO: extract in a common llm_graph_context::build_inp_embd_h()
    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    // TODO: make static using `ggml_build_forward_select()`
    //       see llm_graph_context::build_inp_embd() for reference
    ggml_tensor * tok_embd;
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.token) {
        ggml_tensor * tok_embd_w = layer.nextn.embed_tokens ? layer.nextn.embed_tokens : model.tok_embd;

        tok_embd = ggml_get_rows(ctx0, tok_embd_w, inp->tokens);

        // a Hadamard-latent table stores rotated rows; restore the primal basis
        if (hdmd) {
            if (const auto it = hdmd->inv.find(tok_embd_w); it != hdmd->inv.end()) {
                tok_embd = llama_mul_mat_hadamard(ctx0, tok_embd, it->second.rot);
                if (it->second.signs) {
                    tok_embd = ggml_mul(ctx0, tok_embd, it->second.signs);
                }
            }
        }
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd);

    ggml_tensor * h_embd = inp->h;

    res->add_input(std::move(inp));

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    auto * inp_attn = build_attn_inp_kv();

    ggml_tensor * h_norm = build_norm(h_embd, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    cb(e_norm, "mtp_enorm", il);

    ggml_tensor * concat = ggml_concat(ctx0, e_norm, h_norm, /*dim=*/ 0);
    cb(concat, "mtp_concat", il);

    ggml_tensor * cur = build_lora_mm(layer.nextn.eh_proj, concat, layer.nextn.eh_proj_s);
    cb(cur, "mtp_eh_proj", il);

    ggml_tensor * inpSA = cur;

    cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_norm", il);

    auto [Qcur_full, Kcur, Vcur] = build_qkv(layer, cur,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            il, false);
    cb(Qcur_full, "mtp_Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full,
            n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
            0);
    Qcur = build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "mtp_Qcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full,
            n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
            ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "mtp_gate", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "mtp_Kcur_normed", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
    cb(Vcur, "mtp_Vcur", il);

    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    const float kq_scale = hparams.f_attention_scale == 0.0f
            ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    cur = build_attn(inp_attn,
            nullptr, nullptr, nullptr,
            Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    cb(cur, "mtp_attn_pregate", il);

    cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate));
    cur = build_lora_mm(layer.wo, cur, layer.wo_s);
    cb(cur, "mtp_attn_out", il);

    cur = ggml_add(ctx0, cur, inpSA);
    cb(cur, "mtp_attn_residual", il);

    ggml_tensor * ffn_residual = cur;
    cur = build_norm(cur, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_post_norm", il);

    cur = build_ffn(cur,
            layer.ffn_up,   nullptr, layer.ffn_up_s,
            layer.ffn_gate, nullptr, layer.ffn_gate_s,
            layer.ffn_down, nullptr, layer.ffn_down_s,
            nullptr,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
    cb(cur, "mtp_ffn_out", il);

    cur = ggml_add(ctx0, cur, ffn_residual);
    cb(cur, "mtp_post_ffn", il);

    ggml_tensor * head_norm_w = layer.nextn.shared_head_norm
            ? layer.nextn.shared_head_norm
            : model.output_norm;
    GGML_ASSERT(head_norm_w && "QWEN35 MTP: missing both nextn.shared_head_norm and output_norm");
    cur = build_norm(cur, head_norm_w, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    cb(cur, "mtp_shared_head_norm", -1);

    ggml_tensor * head_w = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : model.output;
    ggml_tensor * head_s = layer.nextn.shared_head_head ? layer.nextn.shared_head_head_s : model.output_s;
    GGML_ASSERT(head_w && "QWEN35 MTP: missing LM head (nextn.shared_head_head or model.output)");
    if (model.appl_mtp_head && cur->ne[1] == 1 && !head_s) {
        // appllama: score the restricted vocabulary alone, the rest of the logits at -inf
        ggml_tensor * sub  = ggml_mul_mat(ctx0, model.appl_mtp_head, cur);                   // [n_ids, 1]
        ggml_tensor * full = ggml_dup(ctx0, model.appl_mtp_neg);                             // [1, n_vocab]
        full = ggml_set_rows(ctx0, full, ggml_reshape_2d(ctx0, sub, 1, sub->ne[0]), model.appl_mtp_ids);
        cur = ggml_reshape_2d(ctx0, full, full->ne[1], 1);
    } else {
        cur = build_lora_mm(head_w, cur, head_s);
    }
    cb(cur, "result_output", -1);

    res->t_logits = cur;
}
