// rem5 h_nextn dumper: captures the "h_nextn" tensor (the flat n_embd*hc residual feature that
// the existing MTP head reads to draft one token ahead) for every token position, plus the token
// ids, for offline training of extra lightweight (Medusa-style) heads that predict further ahead
// from the SAME feature MTP already computes -- no new forward-pass cost at inference beyond the
// small head matmuls themselves.
//
//   rem5-nextndump -m model.gguf -p "text" --out nextn.bin
//
// Binary format: u32 n_embd_hc, u32 n_tokens, i32 tokens[n_tokens], f32 data[n_embd_hc * n_tokens]
// (token-major: embd fastest, then token -- same convention as rem5-hiddendump).
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "../../src/llama-ext.h" // staging API: llama_set_embeddings_nextn (unmasked = every position, not just the last)

#include <cstdio>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>

struct dump_state {
    bool active = false;
    std::vector<float> data; // [n_tokens, n_embd_hc]
    int64_t n_embd_hc = 0, n_tokens = 0;
    bool captured = false;
};

static bool cb(struct ggml_tensor * t, bool ask, void * ud) {
    auto * st = (dump_state *) ud;
    const bool want = st->active && !st->captured && strcmp(t->name, "h_nextn") == 0;
    if (ask) return want;
    if (!want) return true;

    const int64_t n_embd_hc = t->ne[0], nt = t->ne[1];
    st->n_embd_hc = n_embd_hc; st->n_tokens = nt;
    std::vector<uint8_t> buf(ggml_nbytes(t));
    ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
    st->data.assign(n_embd_hc * nt, 0.0f);
    for (int64_t tok = 0; tok < nt; ++tok) {
        const float * row = (const float *) (buf.data() + tok * t->nb[1]);
        for (int64_t e = 0; e < n_embd_hc; ++e) st->data[tok * n_embd_hc + e] = row[e];
    }
    st->captured = true;
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    std::string out_path = "nextn.bin";
    std::vector<char *> rest;
    for (int i = 0; i < argc; ++i) {
        if (!strcmp(argv[i], "--out") && i + 1 < argc) { out_path = argv[++i]; continue; }
        rest.push_back(argv[i]);
    }

    common_params params;
    common_init();
    if (!common_params_parse((int) rest.size(), rest.data(), params, LLAMA_EXAMPLE_COMMON)) return 1;

    llama_backend_init();
    llama_numa_init(params.numa);

    dump_state st;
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
    LOG_INF("n_tokens=%zu\n", tokens.size());

    llama_set_embeddings_nextn(ctx, true, /*masked*/ false); // every position, not just the last

    st.active = true;
    common_batch batch = common_batch_get_one(ctx, tokens);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) { LOG_ERR("eval failed\n"); return 1; }
    st.active = false;

    if (!st.captured) { LOG_ERR("h_nextn not captured -- does this model have MTP layers?\n"); return 1; }

    FILE * f = fopen(out_path.c_str(), "wb");
    if (!f) { LOG_ERR("cannot open %s\n", out_path.c_str()); return 1; }
    uint32_t n_embd_hc = (uint32_t) st.n_embd_hc;
    uint32_t n_tokens = (uint32_t) st.n_tokens;
    fwrite(&n_embd_hc, 4, 1, f);
    fwrite(&n_tokens, 4, 1, f);
    for (llama_token t : tokens) { int32_t v = (int32_t) t; fwrite(&v, 4, 1, f); }
    fwrite(st.data.data(), sizeof(float), st.data.size(), f);
    fclose(f);

    LOG_INF("wrote %s: n_embd_hc=%u n_tokens=%u\n", out_path.c_str(), n_embd_hc, n_tokens);
    return 0;
}
