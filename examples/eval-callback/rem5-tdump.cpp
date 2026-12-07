// rem5: save named graph tensors of one prompt decode, for checking a graph against a reference.
// usage: rem5-tdump -m MODEL -p PROMPT [common args], with REM5_TDUMP=name1,name2,... and REM5_TDUMP_DIR=dir.
// Each tensor goes to <dir>/<name>.bin: 4 x int64 ne, then the f32 data in ggml order (a repeated name keeps its first).
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml-backend.h"

#include <clocale>
#include <cstdio>
#include <set>
#include <sstream>
#include <string>
#include <vector>

struct tdump {
    std::set<std::string> want;
    std::set<std::string> done;
    std::string dir;
};

static bool tdump_cb(ggml_tensor * t, bool ask, void * ud) {
    auto * d = (tdump *) ud;
    const std::string name = ggml_get_name(t);
    const bool hit = d->want.count(name) && !d->done.count(name) && t->type == GGML_TYPE_F32;
    if (ask) {
        return hit;
    }
    if (!hit) {
        return true;
    }
    std::vector<float> v(ggml_nelements(t));
    if (ggml_is_contiguous(t)) {
        ggml_backend_tensor_get(t, v.data(), 0, v.size()*sizeof(float));
    } else {
        std::vector<uint8_t> raw(ggml_nbytes(t));
        ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
        size_t i = 0;
        for (int64_t i3 = 0; i3 < t->ne[3]; i3++) for (int64_t i2 = 0; i2 < t->ne[2]; i2++)
        for (int64_t i1 = 0; i1 < t->ne[1]; i1++) for (int64_t i0 = 0; i0 < t->ne[0]; i0++) {
            v[i++] = *(const float *) (raw.data() + i0*t->nb[0] + i1*t->nb[1] + i2*t->nb[2] + i3*t->nb[3]);
        }
    }
    FILE * f = fopen((d->dir + "/" + name + ".bin").c_str(), "wb");
    if (f) {
        int64_t ne[4] = { t->ne[0], t->ne[1], t->ne[2], t->ne[3] };
        fwrite(ne, sizeof(ne), 1, f);
        fwrite(v.data(), sizeof(float), v.size(), f);
        fclose(f);
        d->done.insert(name);
        LOG_INF("dumped %s [%lld, %lld, %lld, %lld]\n", name.c_str(), (long long) ne[0], (long long) ne[1], (long long) ne[2], (long long) ne[3]);
    }
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    tdump d;
    const char * w = getenv("REM5_TDUMP");
    const char * dir = getenv("REM5_TDUMP_DIR");
    if (!w || !dir) {
        LOG_ERR("set REM5_TDUMP and REM5_TDUMP_DIR\n");
        return 1;
    }
    d.dir = dir;
    std::stringstream ss(w);
    for (std::string s; std::getline(ss, s, ','); ) d.want.insert(s);

    llama_backend_init();
    params.cb_eval = tdump_cb;
    params.cb_eval_user_data = &d;
    params.warmup = false;
    auto init = common_init_from_params(params);
    llama_context * ctx = init->context();
    if (!ctx) {
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(init->model());
    std::vector<llama_token> tokens = common_tokenize(ctx, params.prompt, llama_vocab_get_add_bos(vocab), true);
    common_batch batch = common_batch_get_one(ctx, tokens);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        LOG_ERR("decode failed\n");
        return 1;
    }
    llama_synchronize(ctx);
    LOG_INF("%zu tokens, %zu of %zu tensors dumped\n", tokens.size(), d.done.size(), d.want.size());
    return d.done.size() == d.want.size() ? 0 : 2;
}
