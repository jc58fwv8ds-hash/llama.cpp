// rem5 expert profiler: for prompts of 1..N tokens (the first n tokens of -p), times the prompt-reading forward pass
// (no callbacks, median of reps) and records which experts each MoE layer selects (a second pass that reads the
// ffn_moe_topk tensors). Prints one JSON line per prompt length.
//   rem5-expprof -m model.gguf -p "text" [--reps 5] [--sizes 1,2,4,8,16,32,64,128,256]
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <clocale>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

struct exp_state {
    bool active = false;
    std::map<int, std::set<int>> distinct;     // layer -> experts used by any token
    std::map<int, std::map<int, int>> counts;  // layer -> expert -> tokens
};

static bool cb(struct ggml_tensor * t, bool ask, void * ud) {
    auto * st = (exp_state *) ud;
    const bool want = st->active && strncmp(t->name, "ffn_moe_topk-", 13) == 0;
    if (ask) return want;
    if (!want) return true;
    const int il = atoi(t->name + 13);
    std::vector<uint8_t> buf(ggml_nbytes(t));
    ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
    for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
        for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
            const int e = *(const int32_t *) (buf.data() + i1*t->nb[1] + i0*t->nb[0]);
            st->distinct[il].insert(e);
            st->counts[il][e]++;
        }
    }
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    int reps = 5;
    std::string dump; int chunk = 0, ntok = 0;
    std::vector<int> sizes = {1, 2, 4, 8, 16, 32, 64, 128, 256};
    // take our own flags out before common_params_parse sees them
    std::vector<char *> rest;
    for (int i = 0; i < argc; ++i) {
        if (!strcmp(argv[i], "--reps") && i + 1 < argc) { reps = atoi(argv[++i]); continue; }
        if (!strcmp(argv[i], "--dump-logits") && i + 1 < argc) { dump = argv[++i]; continue; }
        if (!strcmp(argv[i], "--chunk") && i + 1 < argc) { chunk = atoi(argv[++i]); continue; }
        if (!strcmp(argv[i], "--ntok") && i + 1 < argc) { ntok = atoi(argv[++i]); continue; }
        if (!strcmp(argv[i], "--sizes") && i + 1 < argc) {
            sizes.clear();
            std::stringstream ss(argv[++i]); std::string x;
            while (std::getline(ss, x, ',')) sizes.push_back(atoi(x.c_str()));
            continue;
        }
        rest.push_back(argv[i]);
    }
    common_params params;
    if (!common_params_parse((int) rest.size(), rest.data(), params, LLAMA_EXAMPLE_COMMON)) return 1;
    exp_state st;
    params.cb_eval = cb;
    params.cb_eval_user_data = &st;
    params.warmup = false;
    common_init();
    llama_backend_init();
    auto init = common_init_from_params(params);
    llama_context * ctx = init->context();
    if (!ctx) { LOG_ERR("no context\n"); return 1; }
    std::vector<llama_token> all = common_tokenize(ctx, params.prompt, true, true);
    auto run = [&](int n) {
        llama_memory_clear(llama_get_memory(ctx), true);
        std::vector<llama_token> tk(all.begin(), all.begin() + n);
        common_batch b = common_batch_get_one(ctx, tk);
        auto t0 = std::chrono::steady_clock::now();
        llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get());
        llama_synchronize(ctx);
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    if (!dump.empty()) {
        // accuracy mode: read the first ntok tokens in batches of `chunk`, save every position's logits (f32)
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
        llama_memory_clear(llama_get_memory(ctx), true);
        FILE * f = fopen(dump.c_str(), "wb");
        fwrite(&n_vocab, sizeof(int), 1, f);
        for (int i0 = 0; i0 < ntok; i0 += chunk) {
            const int n = std::min(chunk, ntok - i0);
            common_batch b(ctx);
            for (int j = 0; j < n; ++j) b.add(all[i0 + j], i0 + j, 0, true);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get())) { LOG_ERR("decode failed\n"); return 1; }
            for (int j = 0; j < n; ++j) fwrite(llama_get_logits_ith(ctx, j), sizeof(float), n_vocab, f);
        }
        fclose(f);
        return 0;
    }
    run(std::min<int>(16, (int) all.size()));  // warm
    for (int n : sizes) {
        if (n > (int) all.size()) { LOG_ERR("prompt has only %zu tokens\n", all.size()); break; }
        std::vector<double> ms;
        for (int r = 0; r < reps; ++r) ms.push_back(run(n));
        const double ms_first = ms[0];  // the graph was built for another size before this one
        double alt = 0;               // alternating with n+1 tokens: a new graph every time
        for (int r = 0; r < reps; ++r) { run(n + 1); alt += run(n); }
        alt /= reps;
        std::sort(ms.begin(), ms.end());
        st.distinct.clear(); st.counts.clear(); st.active = true;
        run(n);
        st.active = false;
        printf("{\"n\": %d, \"ms_median\": %.2f, \"ms_min\": %.2f, \"ms_first\": %.2f, \"ms_alt\": %.2f, \"layers\": {", n, ms[ms.size()/2], ms[0], ms_first, alt);
        bool first = true;
        for (auto & [il, s] : st.distinct) {
            printf("%s\"%d\": [", first ? "" : ", ", il); first = false;
            bool f2 = true;
            for (auto & [e, c] : st.counts[il]) { printf("%s[%d,%d]", f2 ? "" : ",", e, c); f2 = false; }
            printf("]");
        }
        printf("}}\n");
        fflush(stdout);
    }
    return 0;
}
