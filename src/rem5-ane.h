#pragma once
// appllama (M5): a slice of a dense SwiGLU FFN run on the Neural Engine, in parallel with the GPU's share.
// The ANE takes the last `channels` intermediate channels: y[R, H] = (silu(x Wg_s^T) * (x Wu_s^T)) Wd_s^T, with the
// slice's weights kept as int8 (one scale per row) in IOSurfaces and x, y as fp16. One program per row bucket.
#include <cstdint>
#include <vector>

struct ggml_tensor;

namespace appllama {

struct ane_ffn;

// nullptr when the Neural Engine client cannot be used here (the GPU path then runs alone).
ane_ffn * ane_ffn_create(int n_embd, int n_ff, int channels, int n_layer);
void      ane_ffn_free(ane_ffn * a);
// rem5 (12/06): a plain matmul y[R, n_out] = x[R, n_in] W^T on the same start/join machinery (set_layer's gate is W)
ane_ffn * ane_lin_create(int n_in, int n_out, int n_layer);

// int8 rows of the slice of one layer, from F32 rows: gate/up [channels][n_embd], down [n_embd][channels].
bool ane_ffn_set_layer(ane_ffn * a, int il, const float * gate, const float * up, const float * down);
bool ane_ffn_ready(const ane_ffn * a);
// const mode: the one row count its programs take (0: weights as inputs, any bucket)
int ane_ffn_const_rows(void);
void ane_set_default_const_rows(int rows);   // the program row count when REM5_HALVES is unset (default 1024)
int ane_ffn_const_rows2(void);   // the second, smaller program row count (REM5_ANE_ROWS2), 0 if none
bool ane_ffn_has_rows2(const ane_ffn * a, int il);   // layer il has a 256-row program
bool ane_ffn_has_layer(const ane_ffn * a, int il);

// Starts the layer's slice on x (F32 [rows][n_embd]); join waits for it and writes F32 [rows][n_embd].
void ane_ffn_start(ane_ffn * a, int il, const float * x, int rows, int64_t x_row_stride);
bool ane_ffn_join(ane_ffn * a, int il, float * y, int rows, int64_t y_row_stride);

// GPU-driven start / join (shared events): encoded into ggml-metal's compute stream by its custom-op hook, with no CPU
// sync in the graph. `event` / `obj` are ggml_metal_appl_encoder_event / ggml_metal_appl_encoder_obj.
bool ane_ffn_metal_init(ane_ffn * a);
bool ane_ffn_metal_ready(const ane_ffn * a);
void ane_ffn_metal_start(ane_ffn * a, int il, int slot, void * encoder, void * src_buf, size_t src_offs, int rows, int64_t src_row_bytes,
                         void (*event)(void *, void *, uint64_t, bool), void * (*obj)(void *));
void ane_ffn_metal_join(ane_ffn * a, int il, int slot, void * encoder, void * dst_buf, size_t dst_offs, int rows, int64_t dst_row_bytes,
                        void (*event)(void *, void *, uint64_t, bool), void * (*obj)(void *));

// rem5 (11/30): one KV group of a full-attention layer on the Neural Engine (REM5_ANE_ATTN), beside the GPU's
// flash attention for the other groups. Programs without weights, one per KV length bucket (1024 steps) for up to
// 1024 query rows: out = softmax(q k^T / sqrt(D) + mask) v for HQ query heads sharing one K/V head.
struct ane_attn;
struct ane_attn_io {
    void * q; size_t qo; int64_t q_nb1, q_nb2;    // F32 q [D, heads, tokens]: the group's first head at qo
    void * k; size_t ko; int64_t k_nb;            // F16 K rows (the group's head) of n_kv cells, k_nb bytes apart
    void * v; size_t vo; int64_t v_nb;
    void * m; size_t mo; int64_t m_nb1;           // F16 mask [n_kv, tokens]
    int n_tok, n_kv;
};
ane_attn * ane_attn_create(ane_ffn * a, int n_layer, int D, int HQ);
int  ane_attn_max_kv(const ane_attn * t);          // the largest n_kv it takes (0: unavailable)
int  ane_attn_max_rows(const ane_attn * t);
bool ane_attn_metal_ready(const ane_attn * t);
void ane_attn_metal_start(ane_attn * t, int il, void * encoder, const ane_attn_io & io,
                          void (*event)(void *, void *, uint64_t, bool), void * (*obj)(void *));
void ane_attn_metal_join(ane_attn * t, int il, void * encoder, void * dst_buf, size_t dst_offs, int n_tok,
                         void (*event)(void *, void *, uint64_t, bool), void * (*obj)(void *));

// diagnostics: evaluations, their total milliseconds, and failures
void ane_ffn_stats(const ane_ffn * a, int64_t * evals, double * ms, int64_t * failures);

} // namespace appllama
