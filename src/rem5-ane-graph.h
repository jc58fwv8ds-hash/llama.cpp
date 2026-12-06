#pragma once
#include <vector>

struct ggml_context;
struct ggml_tensor;

namespace appllama {

struct ane_ffn;
struct layer_ud { ane_ffn * a; int il; int slot; };
struct ffn_tensors { const ggml_tensor * gate; const ggml_tensor * up; const ggml_tensor * down; };

// Intermediate channels the Neural Engine takes for a batch of n_tokens (APPLLAMA_ANE: 1 = a third, or a fraction);
// 0 when the slice is off or the batch is outside the prompt-reading range.
int ane_share_channels(int n_ff, int n_tokens, bool half = false);
int ane_rows2();   // the smaller program row count for halves (256), 0 if not built

// The model's slice, built once (its int8 weights dequantized from the model's tensors); nullptr if unavailable.
ane_ffn * ane_for_model(const void * model_key, int n_embd, int n_ff, int C, int n_layer, const std::vector<ffn_tensors> & layers);
struct lin_slice { const ggml_tensor * w; int row0; int col0; };
// rem5 (12/06): a plain matmul slice per layer (W's rows [row0, row0+n_out), columns [col0, col0+n_in)); nullptr if unavailable
ane_ffn * ane_lin_for_model(const void * model_key, int n_in, int n_out, int n_layer, const std::vector<lin_slice> & layers);
bool ane_layer_has_rows2(const void * model_key, int il);   // the layer has a 256-row program
layer_ud * ane_layer_ud(const void * model_key, int il, int slot = 0);   // slot 1: the second half of a batch (x2 / y2)

// rem5 (11/30): the first KV group of a full-attention layer on the Neural Engine (REM5_ANE_ATTN=1); nullptr if off
struct ane_attn;
struct attn_ud { ane_attn * t; int il; };
attn_ud * ane_attn_ud(const void * model_key, int il, int n_layer, int D, int HQ);
int ane_attn_ud_max_kv(const attn_ud * u);
int ane_attn_ud_max_rows(const attn_ud * u);
// start: q F32 [D, heads, tokens] (its first HQ heads), k / v F16 [D, n_kv] views of the group's head, mask F16 [n_kv, tokens];
// join: F32 [D, HQ, tokens]
ggml_tensor * ane_attn_start(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * mask, attn_ud * ud);
ggml_tensor * ane_attn_join(ggml_context * ctx, ggml_tensor * started, int D, int HQ, int n_tokens, attn_ud * ud);

// Custom ops: start the layer's slice on x (before the GPU's share), and join it (an F32 [n_embd, n_tokens] tensor).
ggml_tensor * ane_start(ggml_context * ctx, ggml_tensor * x, layer_ud * ud);
ggml_tensor * ane_join(ggml_context * ctx, ggml_tensor * started, int n_embd, int n_tokens, layer_ud * ud);

} // namespace appllama
