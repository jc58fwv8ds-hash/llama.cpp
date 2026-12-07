// rem5: the in-batch captured recurrent state (llama_rem5_capture_request) against the state of a decode that stops
// 4 tokens earlier. usage: rem5-capcheck -m MODEL -p PROMPT [common args]
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include <clocale>
#include <cmath>
#include <cstdio>
#include <vector>

static std::vector<uint8_t> state(llama_context * ctx, llama_state_seq_flags fl) {
    std::vector<uint8_t> b(llama_state_seq_get_size_ext(ctx, 0, fl));
    b.resize(llama_state_seq_get_data_ext(ctx, b.data(), b.size(), 0, fl));
    return b;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;
    llama_backend_init();
    params.warmup = false;
    auto init = common_init_from_params(params);
    llama_context * ctx = init->context();
    if (!ctx) return 1;
    const llama_vocab * vocab = llama_model_get_vocab(init->model());
    std::vector<llama_token> tok = common_tokenize(ctx, params.prompt, llama_vocab_get_add_bos(vocab), true);
    const int n = (int) tok.size();
    const llama_state_seq_flags P = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;

    // A: the whole prompt in one decode, keeping the state after n - 4 tokens (position n - 5)
    if (!llama_rem5_capture_request(ctx, 0, n - 5)) { LOG_ERR("capture not supported\n"); return 1; }
    { common_batch b = common_batch_get_one(ctx, tok); if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get())) return 1; }
    llama_synchronize(ctx);
    printf("captured pos %d (asked %d)\n", llama_rem5_capture_pos(ctx, 0), n - 5);
    auto a = state(ctx, P | LLAMA_STATE_SEQ_FLAGS_REM5_CAPTURED);
    auto full = state(ctx, P);

    // B: the first n - 4 tokens alone
    llama_memory_clear(llama_get_memory(ctx), true);
    std::vector<llama_token> head(tok.begin(), tok.end() - 4);
    { common_batch b = common_batch_get_one(ctx, head); if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get())) return 1; }
    llama_synchronize(ctx);
    auto bb = state(ctx, P);

    printf("%d tokens; state bytes captured %zu, split %zu, full %zu\n", n, a.size(), bb.size(), full.size());
    if (a.size() != bb.size()) { printf("SIZE MISMATCH\n"); return 2; }
    // the payload is mostly f32 rows: compare as floats, and count differing header bytes separately
    const float * fa = (const float *) a.data(); const float * fb = (const float *) bb.data(); const float * ff = (const float *) full.data();
    const size_t nf = a.size() / 4;
    double se = 0, s0 = 0, sef = 0; size_t nonfin = 0;
    for (size_t i = 0; i < nf; i++) {
        if (!std::isfinite(fa[i]) || !std::isfinite(fb[i])) { nonfin++; continue; }
        double d = fa[i] - fb[i]; se += d*d; s0 += (double) fb[i]*fb[i];
        if (full.size() == a.size() && std::isfinite(ff[i])) { double e = ff[i] - fb[i]; sef += e*e; }
    }
    printf("captured vs split: rel RMS %.3e; full (after n tokens) vs split: rel RMS %.3e; nonfinite %zu\n",
           std::sqrt(se / s0), std::sqrt(sef / s0), nonfin);
    return 0;
}
