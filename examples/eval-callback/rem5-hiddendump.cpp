// rem5 hidden-state dumper: captures the "l_last-{il}" residual-stream tensor (the same per-layer hidden
// state build_cvec/imatrix use) for a chosen set of layers, mean-reduces the hc (hyper-connections) axis the
// same way hc_stream_mean() does in src/models/qwen4exp.cpp, and writes raw float32 to a binary file for
// offline (Python-side) training-data use.
//
//   rem5-hiddendump -m model.gguf -p "text" --layers 19,23,27,31,35 --out hidden.bin
//
// Binary format: u32 n_layers, u32 n_embd, u32 n_tokens, u32 layer_ids[n_layers], i32 tokens[n_tokens],
//                then for each layer: f32 data[n_embd * n_tokens] (column-major: embd fastest, then token)
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstring>
#include <cstdint>
#include <map>
#include <sstream>
#include <string>
#include <vector>

struct dump_state {
    bool active = false;
    std::vector<int> layers;
    std::map<int, std::vector<float>> hc_mean; // layer -> [n_embd * n_tokens], accumulated then scaled
    int64_t n_embd = 0, n_tokens = 0;
};

static bool wants(const dump_state * st, int il) {
    for (int l : st->layers) if (l == il) return true;
    return false;
}

static bool cb(struct ggml_tensor * t, bool ask, void * ud) {
    auto * st = (dump_state *) ud;
    if (strncmp(t->name, "l_last-", 7) != 0) return true;
    const int il = atoi(t->name + 7);
    const bool want = st->active && wants(st, il);
    if (ask) return want;
    if (!want) return true;

    const int64_t n_embd = t->ne[0], hc = t->ne[1], nt = t->ne[2];
    st->n_embd = n_embd; st->n_tokens = nt;
    std::vector<uint8_t> buf(ggml_nbytes(t));
    ggml_backend_tensor_get(t, buf.data(), 0, buf.size());

    std::vector<float> &out = st->hc_mean[il];
    out.assign(n_embd * nt, 0.0f);
    for (int64_t s = 0; s < hc; ++s) {
        const uint8_t * base = buf.data() + s * t->nb[1];
        for (int64_t tok = 0; tok < nt; ++tok) {
            const float * row = (const float *) (base + tok * t->nb[2]);
            for (int64_t e = 0; e < n_embd; ++e) out[tok * n_embd + e] += row[e];
        }
    }
    for (auto & v : out) v /= (float) hc;
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    std::string out_path = "hidden.bin";
    std::vector<int> layers;
    std::vector<char *> rest;
    for (int i = 0; i < argc; ++i) {
        if (!strcmp(argv[i], "--out") && i + 1 < argc) { out_path = argv[++i]; continue; }
        if (!strcmp(argv[i], "--layers") && i + 1 < argc) {
            std::stringstream ss(argv[++i]); std::string tok;
            while (std::getline(ss, tok, ',')) layers.push_back(atoi(tok.c_str()));
            continue;
        }
        rest.push_back(argv[i]);
    }
    if (layers.empty()) layers = {19, 23, 27, 31, 35};

    common_params params;
    common_init();
    if (!common_params_parse((int) rest.size(), rest.data(), params, LLAMA_EXAMPLE_COMMON)) return 1;

    llama_backend_init();
    llama_numa_init(params.numa);

    dump_state st;
    st.layers = layers;
    params.cb_eval = cb;
    params.cb_eval_user_data = &st;
    params.warmup = false;

    auto init = common_init_from_params(params);
    llama_context * ctx = init->context();
    llama_model * model = init->model();
    if (!ctx || !model) { LOG_ERR("init failed\n"); return 1; }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens = common_tokenize(ctx, params.prompt, llama_vocab_get_add_bos(vocab), true);
    if (tokens.empty()) { LOG_ERR("no input tokens, pass -p\n"); return 1; }
    LOG_INF("n_tokens=%zu, capturing layers:", tokens.size());
    for (int l : layers) LOG_INF(" %d", l);
    LOG_INF("\n");

    st.active = true;
    common_batch batch = common_batch_get_one(ctx, tokens);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) { LOG_ERR("eval failed\n"); return 1; }
    st.active = false;

    for (int l : layers) {
        if (!st.hc_mean.count(l)) { LOG_ERR("layer %d: no data captured (bad layer id?)\n", l); return 1; }
    }

    FILE * f = fopen(out_path.c_str(), "wb");
    if (!f) { LOG_ERR("cannot open %s\n", out_path.c_str()); return 1; }
    uint32_t n_layers = (uint32_t) layers.size();
    uint32_t n_embd = (uint32_t) st.n_embd;
    uint32_t n_tokens = (uint32_t) st.n_tokens;
    fwrite(&n_layers, 4, 1, f);
    fwrite(&n_embd, 4, 1, f);
    fwrite(&n_tokens, 4, 1, f);
    for (int l : layers) { uint32_t u = (uint32_t) l; fwrite(&u, 4, 1, f); }
    for (llama_token t : tokens) { int32_t v = (int32_t) t; fwrite(&v, 4, 1, f); }
    for (int l : layers) fwrite(st.hc_mean[l].data(), sizeof(float), st.hc_mean[l].size(), f);
    fclose(f);

    LOG_INF("wrote %s: n_layers=%u n_embd=%u n_tokens=%u\n", out_path.c_str(), n_layers, n_embd, n_tokens);
    return 0;
}
