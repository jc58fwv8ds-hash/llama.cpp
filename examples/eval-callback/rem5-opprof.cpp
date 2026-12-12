// appllama per-op profiler: runs one prompt-reading batch with the scheduler stopping after every node, and sums
// the wall time between callbacks by op (and by matmul weight type). The forced sync per node inflates the total,
// so the figures are shares, not absolute speed.
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <chrono>
#include <clocale>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

struct prof_state {
    std::chrono::steady_clock::time_point last;
    std::map<std::string, double> ms;
    std::map<std::string, int> n;
    bool active = false;
};

static bool cb(struct ggml_tensor * t, bool ask, void * ud) {
    auto * st = (prof_state *) ud;
    if (ask) return st->active;           // stop after every node while profiling
    auto now = std::chrono::steady_clock::now();
    double d = std::chrono::duration<double, std::milli>(now - st->last).count();
    st->last = now;
    std::string key = ggml_op_desc(t);
    if (t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) {
        key += std::string(" ") + ggml_type_name(t->src[0]->type) + " x " + ggml_type_name(t->src[1]->type);
    }
    st->ms[key] += d; st->n[key]++;
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;
    prof_state st;
    params.cb_eval = cb;
    params.cb_eval_user_data = &st;
    params.warmup = false;
    common_init();
    llama_backend_init();
    auto init = common_init_from_params(params);
    llama_context * ctx = init->context();
    if (!ctx) { LOG_ERR("no context\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    std::vector<llama_token> tokens = common_tokenize(ctx, params.prompt, true, true);
    tokens.resize(std::min<size_t>(tokens.size(), params.n_ubatch));
    while ((int) tokens.size() < params.n_ubatch) tokens.push_back(tokens[tokens.size() % 7 + 1]);
    // warm run without profiling
    { common_batch b = common_batch_get_one(ctx, tokens); llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()); }
    llama_memory_clear(llama_get_memory(ctx), true);
    // REM5_OPPROF_DEPTH=N: fill N tokens of prior context first (unprofiled, chunked like a real prefill), so the
    // profiled ubatch below runs at that depth instead of position 0 (attention cost grows with depth).
    if (const char * e = getenv("REM5_OPPROF_DEPTH")) {
        int depth = atoi(e);
        std::vector<llama_token> filler(params.n_batch);
        for (auto & t : filler) t = tokens[0];
        for (int done = 0; done < depth; ) {
            int n = std::min(depth - done, params.n_batch);
            common_batch b = common_batch_get_one(ctx, filler.data(), n);
            llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get());
            done += n;
        }
        llama_synchronize(ctx);
    }
    st.active = true;
    st.last = std::chrono::steady_clock::now();
    auto t0 = st.last;
    common_batch b = common_batch_get_one(ctx, tokens);
    llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get());
    double total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::vector<std::pair<double, std::string>> v;
    for (auto & kv : st.ms) v.push_back({kv.second, kv.first});
    std::sort(v.rbegin(), v.rend());
    printf("tokens %zu  total %.1f ms (synced per node)\n", tokens.size(), total);
    for (size_t i = 0; i < v.size() && i < 25; i++)
        printf("%8.1f ms %5.1f%%  n=%-5d %s\n", v[i].first, 100.0 * v[i].first / total, st.n[v[i].second], v[i].second.c_str());
    (void) vocab;
    return 0;
}
