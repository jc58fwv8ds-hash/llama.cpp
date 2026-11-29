// appllama: one quantized matmul on Metal vs the CPU backend (NMSE), at sizes that reach the int8 path.
// usage: appllama-mmcheck TYPE M N K
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static ggml_type type_by_name(const char * n) {
    for (int t = 0; t < GGML_TYPE_COUNT; t++) {
        const char * tn = ggml_type_name((ggml_type) t);
        if (tn && strcmp(tn, n) == 0) return (ggml_type) t;
    }
    return GGML_TYPE_COUNT;
}

static std::vector<float> run(ggml_backend_t be, ggml_type ta, int M, int N, int K, const std::vector<uint8_t> & qa, const std::vector<float> & b) {
    const int nrep = getenv("PERF_ONLY") ? 20 : 1;   // perf: 20 products in one graph, so launch overhead is spread
    ggml_init_params ip = { (8 + 2*nrep)*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * A = ggml_new_tensor_2d(ctx, ta, K, M);
    ggml_tensor * B = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    ggml_tensor * C = ggml_mul_mat(ctx, A, B);
    ggml_cgraph * g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, C);
    for (int r = 1; r < nrep; r++) ggml_build_forward_expand(g, ggml_mul_mat(ctx, A, B));
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);   // as a model's weights (the decode repack path)
    ggml_backend_tensor_set(A, qa.data(), 0, qa.size());
    ggml_backend_tensor_set(B, b.data(), 0, b.size()*sizeof(float));
    ggml_backend_graph_compute(be, g);
    if (getenv("PERF_ONLY") && strcmp(ggml_backend_name(be), "CPU") != 0) {
        int reps = getenv("PERF_REPS") ? atoi(getenv("PERF_REPS")) : 30; auto t0 = ggml_time_us();
        for (int r = 0; r < reps; r++) ggml_backend_graph_compute(be, g);
        double us = (ggml_time_us() - t0) / (double) reps / 20.0;
        printf("%s M=%d N=%d K=%d: %.1f us  %.2f TFLOPS  %.0f GB/s weights\n", ggml_type_name(ta), M, N, K, us, 2.0*M*N*K/us/1e6, (double) ggml_row_size(ta, K)*M/us/1e3);
    }
    std::vector<float> c((size_t) M*N);
    ggml_backend_tensor_get(C, c.data(), 0, c.size()*sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return c;
}

int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s TYPE M N K\n", argv[0]); return 1; }
    ggml_type ta = type_by_name(argv[1]);
    int M = atoi(argv[2]), N = atoi(argv[3]), K = atoi(argv[4]);
    ggml_backend_load_all();
    std::mt19937 rng(42); std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> af((size_t) M*K), b((size_t) N*K);
    for (auto & v : af) v = nd(rng) * 0.02f;
    for (size_t i = 0; i < b.size(); i++) b[i] = nd(rng) * ((i % K) % 97 == 0 ? (getenv("OUTLIER") ? atof(getenv("OUTLIER")) : 20.0f) : 1.0f); // a few outlier channels
    std::vector<uint8_t> qa(ggml_row_size(ta, K) * M);
    std::vector<float> ones(K, 1.0f); const float * imat = ones.data();
    ggml_quantize_init(ta);
    ggml_quantize_chunk(ta, af.data(), qa.data(), 0, M, K, imat);
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_t gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (getenv("PERF_ONLY")) { ggml_time_init(); run(gpu, ta, M, N, K, qa, b); return 0; }
    auto rc = run(cpu, ta, M, N, K, qa, b);
    auto rg = run(gpu, ta, M, N, K, qa, b);
    double se = 0, s0 = 0; size_t bad = 0;
    for (size_t i = 0; i < rc.size(); i++) { double d = rg[i] - rc[i]; se += d*d; s0 += rc[i]*rc[i]; if (!std::isfinite(rg[i])) bad++; }
    size_t zeros = 0; for (float v : rg) if (v == 0.0f) zeros++;
    size_t firstz = rg.size(); for (size_t i = 0; i < rg.size(); i++) if (rg[i] == 0.0f) { firstz = i; break; }
    printf("zeros %zu of %zu, first zero at n=%zu m=%zu\n", zeros, rg.size(), firstz / M, firstz % M);
    printf("%s M=%d N=%d K=%d  NMSE %.3e  nonfinite %zu  c[0] cpu %.5f gpu %.5f  c[last] cpu %.5f gpu %.5f\n",
           argv[1], M, N, K, se / s0, bad, rc[0], rg[0], rc.back(), rg.back());
    return 0;
}
