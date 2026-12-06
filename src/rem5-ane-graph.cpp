// appllama (M5): graph side of the Neural Engine FFN slice - which channels it takes, the int8 weights of its slice
// (dequantized from the model's tensors once), and the custom ops that start it before the GPU's share and join it after.
#include "rem5-env.h"
#include "rem5-ane-graph.h"
#include "rem5-ane.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#ifdef REM5_ANE_METAL
#include "ggml-metal.h"
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

namespace appllama {

int ane_rows2() { return ane_ffn_const_rows2(); }

int ane_share_channels(int n_ff, int n_tokens, bool half) {
    static const double share = [] { const char * e = rem5_getenv("REM5_ANE"); return e ? atof(e) : 0.0; }();
    static const int min_rows = [] { const char * e = rem5_getenv("REM5_ANE_MIN_ROWS"); return e ? atoi(e) : 256; }();
    // a half's minimum (REM5_ANE_HALF_MIN, default 64): with a 256-row program a small second half is cheap on the Neural Engine
    static const int half_min = [] { const char * e = rem5_getenv("REM5_ANE_HALF_MIN"); return e ? atoi(e) : 64; }();
    if (share <= 0.0 || n_tokens < (half && ane_ffn_const_rows2() > 0 ? half_min : min_rows) || n_tokens > 1024) return 0;
    // a half of a batch (the second half of an odd-sized one) may have fewer rows than the programs: the other half's GPU
    // work covers the Neural Engine's fixed time. A batch on its own does not (256 rows: 242 -> 187 tok/s, 11/30), unless
    // REM5_ANE_PAD=1.
    static const bool pad = [] { const char * e = rem5_getenv("REM5_ANE_PAD"); return e && atoi(e) != 0; }();
    if (ane_ffn_const_rows() > 0 && ((half || pad) ? n_tokens > ane_ffn_const_rows() : n_tokens != ane_ffn_const_rows())) return 0;
    const double f = share >= 1.0 ? 1.0 / 3.0 : share;     // APPLLAMA_ANE=1 means the default third
    int c = (int) (n_ff * f) / 256 * 256;
    return c >= 256 && c < n_ff ? c : 0;
}

static void dequant_rows(const ggml_tensor * t, int row0, int rows, int col0, int cols, float * out) {
    const auto * tr = ggml_get_type_traits(t->type);
    const int64_t ne0 = t->ne[0];
    const size_t row_bytes = t->nb[1];
    const int nthreads = 8;
    std::vector<std::thread> th;
    for (int w = 0; w < nthreads; w++) th.emplace_back([&, w] {
        std::vector<uint8_t> raw(row_bytes);
        std::vector<float> full(ne0);
        for (int r = w; r < rows; r += nthreads) {
            ggml_backend_tensor_get(t, raw.data(), (size_t) (row0 + r) * row_bytes, row_bytes);
            if (t->type == GGML_TYPE_F32) memcpy(full.data(), raw.data(), ne0 * sizeof(float));
            else tr->to_float(raw.data(), full.data(), ne0);
            memcpy(out + (int64_t) r * cols, full.data() + col0, cols * sizeof(float));
        }
    });
    for (auto & x : th) x.join();
}

struct model_ane { ane_ffn * a = nullptr; bool tried = false; std::vector<layer_ud> uds; std::vector<bool> have; };
static std::mutex g_mu;
static std::map<const void *, model_ane> g_models;

// rem5 (11/30): one KV group of the full-attention layers on the Neural Engine (REM5_ANE_ATTN=1)
struct model_attn { ane_attn * t = nullptr; bool tried = false; std::vector<attn_ud> uds; };
static std::map<const void *, model_attn> g_attn;

#ifdef REM5_ANE_METAL
static bool metal_hook(const ggml_tensor * node, struct ggml_metal_encoder * enc, void * src_buf, size_t src_offs, void * dst_buf, size_t dst_offs);
#endif

ane_ffn * ane_for_model(const void * model_key, int n_embd, int n_ff, int C, int n_layer,
                        const std::vector<ffn_tensors> & layers) {
    std::lock_guard<std::mutex> lock(g_mu);
    model_ane & m = g_models[model_key];
    if (m.tried) return m.a;
    // the weights are uploaded after the context's first (reserve) graph: wait for them, the GPU runs alone till then
    for (const auto & t : layers) {
        if (t.gate && t.gate->buffer && !t.gate->data) return nullptr;
    }
    m.tried = true;
    ane_ffn * a = ane_ffn_create(n_embd, n_ff, C, n_layer);
    if (!a) { fprintf(stderr, "rem5 ANE: the Neural Engine client is unavailable; the GPU runs the FFN alone\n"); return nullptr; }
    const int g0 = n_ff - C;
    std::vector<float> gate((size_t) C * n_embd), up((size_t) C * n_embd), down((size_t) n_embd * C);
    auto loaded = [&](const ffn_tensors & t) {
        return t.gate && t.up && t.down && t.gate->data && t.up->data && t.down->data && t.gate->buffer && t.up->buffer && t.down->buffer;
    };
    // with the 256-row programs the Neural Engine holds one program too many (127 load, 11/30): the last decoder layer,
    // which runs on the whole batch after the halves and so never on the Neural Engine, gets none
    int skip = -1;
    if (ane_ffn_const_rows2() > 0) for (int il = 0; il < n_layer; il++) if (loaded(layers[il])) skip = il;
    for (int il = 0; il < n_layer; il++) {
        const ffn_tensors & t = layers[il];
        if (il == skip) continue;
        if (!loaded(t)) {   // not loaded (e.g. an MTP layer)
            if (rem5_getenv("REM5_ANE_DEBUG")) fprintf(stderr, "rem5 ANE: layer %d skipped (gate %p data %p buffer %p)\n", il, (void *) t.gate, t.gate ? t.gate->data : nullptr, t.gate ? (void *) t.gate->buffer : nullptr);
            continue;
        }
        dequant_rows(t.gate, g0, C, 0, n_embd, gate.data());
        dequant_rows(t.up,   g0, C, 0, n_embd, up.data());
        dequant_rows(t.down, 0, n_embd, g0, C, down.data());
        ane_ffn_set_layer(a, il, gate.data(), up.data(), down.data());
    }
    if (!ane_ffn_ready(a)) {
        fprintf(stderr, "rem5 ANE: programs did not load; the GPU runs the FFN alone\n");
        ane_ffn_free(a);
        return nullptr;
    }
    fprintf(stderr, "rem5 ANE: FFN channels %d..%d of %d on the Neural Engine, %d layers\n", g0, n_ff, n_ff, n_layer);
#ifdef REM5_ANE_METAL
    if (ane_ffn_metal_init(a)) ggml_metal_appl_set_custom_hook(metal_hook);
#endif
    m.a = a;
    m.uds.resize(2*n_layer);
    for (int il = 0; il < n_layer; il++) { m.uds[il] = { a, il, 0 }; m.uds[n_layer + il] = { a, il, 1 }; }
    m.have.resize(n_layer);
    for (int il = 0; il < n_layer; il++) m.have[il] = ane_ffn_has_layer(a, il);
    return a;
}

// rem5 (12/06): a linear slice: per layer the [row0, row0+n_out) x [col0, col0+n_in) block of W ([out, in]) as a plain
// matmul on the Neural Engine, keyed by its own model_key (one per site)
ane_ffn * ane_lin_for_model(const void * model_key, int n_in, int n_out, int n_layer, const std::vector<lin_slice> & layers) {
    std::lock_guard<std::mutex> lock(g_mu);
    model_ane & m = g_models[model_key];
    if (m.tried) return m.a;
    for (const auto & t : layers) if (t.w && t.w->buffer && !t.w->data) return nullptr;
    m.tried = true;
    ane_ffn * a = ane_lin_create(n_in, n_out, n_layer);
    if (!a) return nullptr;
    std::vector<float> w((size_t) n_out * n_in);
    int n_set = 0;
    for (int il = 0; il < n_layer; il++) {
        const lin_slice & t = layers[il];
        if (!t.w || !t.w->data || !t.w->buffer) continue;
        dequant_rows(t.w, t.row0, n_out, t.col0, n_in, w.data());
        ane_ffn_set_layer(a, il, w.data(), nullptr, nullptr);
        n_set++;
    }
    if (!n_set || !ane_ffn_ready(a)) { fprintf(stderr, "rem5 ANE lin: programs did not load\n"); ane_ffn_free(a); return nullptr; }
    fprintf(stderr, "rem5 ANE lin: %d x %d on the Neural Engine, %d layers\n", n_out, n_in, n_set);
#ifdef REM5_ANE_METAL
    if (ane_ffn_metal_init(a)) ggml_metal_appl_set_custom_hook(metal_hook);
#endif
    m.a = a;
    m.uds.resize(2*n_layer);
    for (int il = 0; il < n_layer; il++) { m.uds[il] = { a, il, 0 }; m.uds[n_layer + il] = { a, il, 1 }; }
    m.have.resize(n_layer);
    for (int il = 0; il < n_layer; il++) m.have[il] = ane_ffn_has_layer(a, il);
    return a;
}

bool ane_layer_has_rows2(const void * model_key, int il) {
    std::lock_guard<std::mutex> lock(g_mu);
    auto it = g_models.find(model_key);
    return it != g_models.end() && it->second.a && ane_ffn_has_rows2(it->second.a, il);
}

attn_ud * ane_attn_ud(const void * model_key, int il, int n_layer, int D, int HQ) {
    static const bool on = rem5_getenv("REM5_ANE_ATTN") && atoi(rem5_getenv("REM5_ANE_ATTN")) != 0;
    if (!on) return nullptr;
    std::lock_guard<std::mutex> lock(g_mu);
    auto it = g_models.find(model_key);
    if (it == g_models.end() || !it->second.a || !ane_ffn_metal_ready(it->second.a)) return nullptr;   // the FFN slice sets up the hook
    model_attn & m = g_attn[model_key];
    if (!m.tried) {
        m.tried = true;
        m.t = ane_attn_create(it->second.a, n_layer, D, HQ);
        if (m.t) { m.uds.resize(n_layer); for (int i = 0; i < n_layer; i++) m.uds[i] = { m.t, i }; }
    }
    if (!m.t || !ane_attn_metal_ready(m.t) || il >= (int) m.uds.size()) return nullptr;
    return &m.uds[il];
}

int ane_attn_ud_max_kv(const attn_ud * u) { return u ? ane_attn_max_kv(u->t) : 0; }
int ane_attn_ud_max_rows(const attn_ud * u) { return u ? ane_attn_max_rows(u->t) : 0; }

layer_ud * ane_layer_ud(const void * model_key, int il, int slot) {
    std::lock_guard<std::mutex> lock(g_mu);
    auto it = g_models.find(model_key);
    if (it == g_models.end() || !it->second.a || il >= (int) it->second.have.size() || !it->second.have[il]) return nullptr;
    return &it->second.uds[(size_t) slot * it->second.have.size() + il];
}

static void start_cb(ggml_tensor * dst, int ith, int nth, void * ud) {
    (void) dst; (void) nth;
    if (ith != 0) return;
    auto * u = (layer_ud *) ud;
    const ggml_tensor * x = dst->src[0];
    ane_ffn_start(u->a, u->il, (const float *) x->data, (int) x->ne[1], (int64_t) (x->nb[1] / sizeof(float)));
}

static void join_cb(ggml_tensor * dst, int ith, int nth, void * ud) {
    (void) nth;
    if (ith != 0) return;
    auto * u = (layer_ud *) ud;
    if (!ane_ffn_join(u->a, u->il, (float *) dst->data, (int) dst->ne[1], (int64_t) (dst->nb[1] / sizeof(float)))) {
        fprintf(stderr, "rem5 ANE: layer %d slice failed; its share is missing from this batch\n", u->il);
        GGML_ABORT("rem5 ANE slice failed");
    }
}

static void attn_start_cb(ggml_tensor * dst, int ith, int nth, void * ud) { (void) dst; (void) ith; (void) nth; (void) ud;
    GGML_ABORT("rem5 ANE attn: the GPU-driven path only"); }
static void attn_join_cb(ggml_tensor * dst, int ith, int nth, void * ud) { (void) dst; (void) ith; (void) nth; (void) ud;
    GGML_ABORT("rem5 ANE attn: the GPU-driven path only"); }

#ifdef REM5_ANE_METAL
// the layout ggml_custom_4d keeps in op_params (ggml-impl.h, struct ggml_custom_op_params)
struct custom_params { ggml_custom_op_t fun; int n_tasks; void * userdata; };

static void ev_tramp(void * enc, void * ev, uint64_t v, bool wait) { ggml_metal_appl_encoder_event((struct ggml_metal_encoder *) enc, ev, v, wait); }
static void * obj_tramp(void * enc) { return ggml_metal_appl_encoder_obj((struct ggml_metal_encoder *) enc); }

static bool metal_hook(const ggml_tensor * node, struct ggml_metal_encoder * enc, void * src_buf, size_t src_offs, void * dst_buf, size_t dst_offs) {
    if (node->op != GGML_OP_CUSTOM) return false;
    custom_params p;
    memcpy(&p, node->op_params, sizeof(p));
    if (p.fun == attn_start_cb || p.fun == attn_join_cb) {
        auto * u = (attn_ud *) p.userdata;
        if (!ane_attn_metal_ready(u->t)) return false;
        if (!enc) return true;
        if (p.fun == attn_start_cb) {
            const ggml_tensor * q = node->src[0], * k = node->src[1], * v = node->src[2], * m = node->src[3];
            ane_attn_io io = {};
            io.q = src_buf; io.qo = src_offs; io.q_nb1 = (int64_t) q->nb[1]; io.q_nb2 = (int64_t) q->nb[2];
            GGML_ASSERT(ggml_metal_appl_buffer_of(k, &io.k, &io.ko) && ggml_metal_appl_buffer_of(v, &io.v, &io.vo) && ggml_metal_appl_buffer_of(m, &io.m, &io.mo));
            io.k_nb = (int64_t) k->nb[1]; io.v_nb = (int64_t) v->nb[1]; io.m_nb1 = (int64_t) m->nb[1];
            io.n_tok = (int) q->ne[2]; io.n_kv = (int) k->ne[1];
            ane_attn_metal_start(u->t, u->il, enc, io, ev_tramp, obj_tramp);
        } else {
            ane_attn_metal_join(u->t, u->il, enc, dst_buf, dst_offs, (int) node->ne[2], ev_tramp, obj_tramp);
        }
        return true;
    }
    if (p.fun != start_cb && p.fun != join_cb) return false;
    auto * u = (layer_ud *) p.userdata;
    if (!ane_ffn_metal_ready(u->a)) return false;
    if (!enc) return true;
    if (p.fun == start_cb) {
        const ggml_tensor * x = node->src[0];
        ane_ffn_metal_start(u->a, u->il, u->slot, enc, src_buf, src_offs, (int) x->ne[1], (int64_t) x->nb[1], ev_tramp, obj_tramp);
    } else {
        ane_ffn_metal_join(u->a, u->il, u->slot, enc, dst_buf, dst_offs, (int) node->ne[1], (int64_t) node->nb[1], ev_tramp, obj_tramp);
    }
    return true;
}
#endif

ggml_tensor * ane_attn_start(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * mask, attn_ud * ud) {
    ggml_tensor * args[4] = { q, k, v, mask };
    return ggml_custom_4d(ctx, GGML_TYPE_F32, 1, 1, 1, 1, args, 4, attn_start_cb, 1, ud);
}

ggml_tensor * ane_attn_join(ggml_context * ctx, ggml_tensor * started, int D, int HQ, int n_tokens, attn_ud * ud) {
    ggml_tensor * args[1] = { started };
    return ggml_custom_4d(ctx, GGML_TYPE_F32, D, HQ, n_tokens, 1, args, 1, attn_join_cb, 1, ud);
}

ggml_tensor * ane_start(ggml_context * ctx, ggml_tensor * x, layer_ud * ud) {
    ggml_tensor * args[1] = { x };
    return ggml_custom_4d(ctx, GGML_TYPE_F32, 1, 1, 1, 1, args, 1, start_cb, 1, ud);
}

ggml_tensor * ane_join(ggml_context * ctx, ggml_tensor * started, int n_embd, int n_tokens, layer_ud * ud) {
    ggml_tensor * args[1] = { started };
    return ggml_custom_4d(ctx, GGML_TYPE_F32, n_embd, n_tokens, 1, 1, args, 1, join_cb, 1, ud);
}

} // namespace appllama
