// appllama (M5): Neural Engine FFN slice. Own implementation through the private AppleNeuralEngine client (the service
// behind Core ML); splash's runtime/ane was read for the client's interface only.
#include "rem5-env.h"
#include "rem5-ane.h"

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <dlfcn.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <atomic>
#include <set>
#include <mutex>
#include <string>
#include <vector>

@protocol ALAneModel
+ (id)modelAtURL:(NSURL *)url key:(NSString *)key;
- (NSDictionary *)modelAttributes;
@end
@protocol ALAneClient
+ (id)sharedConnection;
- (BOOL)compileModel:(id)model options:(NSDictionary *)options qos:(unsigned)qos error:(NSError **)error;
- (BOOL)loadModel:(id)model options:(NSDictionary *)options qos:(unsigned)qos error:(NSError **)error;
- (BOOL)evaluateWithModel:(id)model options:(NSDictionary *)options request:(id)request qos:(unsigned)qos error:(NSError **)error;
@end
@protocol ALAneSurface
+ (id)objectWithIOSurface:(IOSurfaceRef)surface;
@end
@protocol ALAneRequest
+ (id)requestWithInputs:(NSArray *)inputs inputIndices:(NSArray *)inputIndices outputs:(NSArray *)outputs
          outputIndices:(NSArray *)outputIndices weightsBuffer:(id)weights perfStats:(id)stats
         procedureIndex:(NSNumber *)procedure sharedEvents:(id)events transactionHandle:(NSNumber *)transaction;
@end

namespace appllama {
#define GGML_UNUSED_APPL(x) (void)(x)
#define GGML_ASSERT_APPL(x) do { if (!(x)) { fprintf(stderr, "rem5 ANE: %s failed\n", #x); abort(); } } while (0)

static const unsigned kQos = 25;
static const int kBuckets[] = { 256, 512, 1024 };
// const mode: the one row count programs are built for - a batch, or half of one when its halves interleave
// REM5_HALVES set: 512 if nonzero, else 1024; unset: the model's default (ane_set_default_const_rows, 1024 unless a
// model sets it before building its first program, as qwen4exp does with 512 for its default 512-row ubatch)
static int g_default_rows = 1024;
void ane_set_default_const_rows(int r) { g_default_rows = r; }
static int const_rows_now() {
    static const int env = [] { const char * e = rem5_getenv("REM5_HALVES"); return e ? (atoi(e) ? 512 : 1024) : 0; }();
    return env ? env : g_default_rows;
}
#define kConstRows (const_rows_now())
// REM5_ANE_ROWS2: a second, smaller row count (256) built beside kConstRows, for the smaller half of an odd-sized batch
static int rows2_now() {
    static const int v = [] { const char * e = rem5_getenv("REM5_ANE_ROWS2"); const int r = e ? atoi(e) : 0;
                              return (r == 256 && const_rows_now() == 512) ? r : 0; }();
    return v;
}

struct surf {
    IOSurfaceRef s = nullptr;
    uint32_t rows = 0, width = 0, stride = 0;
    bool i8 = false;
};

static surf make_surf(uint32_t rows, uint32_t width, bool i8) {
    surf r;
    const uint32_t eb = i8 ? 1 : 2;
    r.rows = rows; r.width = width; r.i8 = i8; r.stride = (width * eb + 63) / 64 * 64;
    const size_t size = ((size_t) r.stride * rows + 16383) / 16384 * 16384;
    NSDictionary * p = @{ (id) kIOSurfaceWidth: @(width), (id) kIOSurfaceHeight: @(rows), (id) kIOSurfaceBytesPerElement: @(eb),
                          (id) kIOSurfaceBytesPerRow: @(r.stride), (id) kIOSurfaceAllocSize: @(size),
                          (id) kIOSurfacePixelFormat: @(i8 ? 0x4c303038 : 0x4c303068) };
    r.s = IOSurfaceCreate((__bridge CFDictionaryRef) p);
    return r;
}

static std::string dims(uint32_t r, uint32_t w) { return "[1, 1, " + std::to_string(r) + ", " + std::to_string(w) + "]"; }
static std::string strides_of(const surf & s, uint32_t rows) {
    const uint64_t st = s.stride / (s.i8 ? 1 : 2), plane = (uint64_t) rows * st;
    return "[" + std::to_string(plane) + ", " + std::to_string(plane) + ", " + std::to_string(st) + ", 1]";
}
static std::string btype(const surf & s, uint32_t rows) {
    return std::string("tensor_buffer<") + (s.i8 ? "int8" : "fp16") + ", shape=" + dims(rows, s.width) + ", strides=" +
           strides_of(s, rows) + ", interleave_factors=[1, 1, 1, 1]>";
}
static std::string f16c(double v) { char t[48]; snprintf(t, sizeof t, "fp16(%a)", v); return t; }

struct layer_w { surf wg, wu, wd, sg, su, sd; bool set = false; std::string blob; };   // blob: const mode weights.bin

// APPLLAMA_ANE_CONST (default on): each layer's slice weights are constants of its own programs (int8 with a per-row
// scale, constexpr_blockwise_shift_scale) instead of inputs. With the weights as inputs the Neural Engine re-read
// them for every tile of rows (time proportional to their bytes: fp16 weights took twice as long); as constants the
// compiler keeps them on the fixed side. Measured on M5 (5120 x 5632, 1024 rows): 23.7 -> 15.1 ms, 7.5 -> 11.7 TFLOPS.
static bool const_mode() { static const bool v = !rem5_getenv("REM5_ANE_CONST") || atoi(rem5_getenv("REM5_ANE_CONST")) != 0; return v; }

// MIL weight blob file: a 64-byte header (count, version 2), then per blob a 64-byte record (0xDEADBEEF, type, size,
// data offset) and its data, each record 64-byte aligned. Types: 1 fp16, 4 int8.
struct blobs {
    std::vector<uint8_t> f;
    uint32_t n = 0;
    blobs() { f.assign(64, 0); }
    uint64_t add(const void * data, uint64_t size, uint32_t type) {
        const uint64_t rec = f.size();
        f.resize(rec + 64, 0);
        const uint32_t sent = 0xDEADBEEF; memcpy(&f[rec], &sent, 4); memcpy(&f[rec + 4], &type, 4);
        memcpy(&f[rec + 8], &size, 8); const uint64_t off = rec + 64; memcpy(&f[rec + 16], &off, 8);
        f.insert(f.end(), (const uint8_t *) data, (const uint8_t *) data + size);
        f.resize((f.size() + 63) / 64 * 64, 0);
        n++; memcpy(&f[0], &n, 4); const uint32_t ver = 2; memcpy(&f[4], &ver, 4);
        return rec;
    }
};

// rem5 (12/06, REM5_ANE_BLK=B): one scale per B columns instead of per row (B = 32 rebuilds Q8_0 weights exactly);
// used by the linear slices and by an FFN slice of one channel chunk (REM5_ANE_CHUNKS=1)
static int ane_blk() { static const int v = [] { const char * e = rem5_getenv("REM5_ANE_BLK"); return e ? atoi(e) : 0; }(); return v; }
static void quant_blk(const float * src, int rows, int cols, int64_t stride, int B, std::vector<int8_t> & q, std::vector<_Float16> & sc) {
    const int nb = cols / B;
    q.resize((size_t) rows * cols); sc.resize((size_t) rows * nb);
    for (int r = 0; r < rows; r++) for (int b = 0; b < nb; b++) {
        const float * x = src + (int64_t) r * stride + (int64_t) b * B;
        float mx = 0.0f; for (int c = 0; c < B; c++) mx = std::max(mx, std::fabs(x[c]));
        const _Float16 s16 = (_Float16) (mx > 0.0f ? mx / 127.0f : 1.0f);
        const float s = (float) s16, inv = 1.0f / s;
        for (int c = 0; c < B; c++) q[(size_t) r * cols + (size_t) b * B + c] = (int8_t) std::lrint(std::max(-127.0f, std::min(127.0f, x[c] * inv)));
        sc[(size_t) r * nb + b] = s16;
    }
}
// rem5 (12/06, REM5_ANE_KCH=n): a linear slice's input columns in n chunks, each with its own per-row scales, laid out
// [n][rows][cols/n] (the program runs one batched matmul over the chunks and sums them): finer scales without blockwise
// scales, which the compiler refuses (InvalidMILProgram for any block of columns, 12/06)
static int ane_kch() { static const int v = [] { const char * e = rem5_getenv("REM5_ANE_KCH"); return e ? atoi(e) : 1; }(); return v; }
static void quant_rows(const float * src, int rows, int cols, int64_t stride, std::vector<int8_t> & q, std::vector<_Float16> & sc);
static void quant_kch(const float * src, int rows, int cols, int n, std::vector<int8_t> & q, std::vector<_Float16> & sc) {
    const int cc = cols / n;
    std::vector<int8_t> qk; std::vector<_Float16> sk;
    q.resize((size_t) rows * cols); sc.resize((size_t) rows * n);
    for (int k = 0; k < n; k++) {
        quant_rows(src + (size_t) k * cc, rows, cc, cols, qk, sk);
        memcpy(q.data() + (size_t) k * rows * cc, qk.data(), qk.size());
        memcpy(sc.data() + (size_t) k * rows, sk.data(), sk.size() * sizeof(_Float16));
    }
}
static void quant_rows(const float * src, int rows, int cols, int64_t stride, std::vector<int8_t> & q, std::vector<_Float16> & sc) {
    q.resize((size_t) rows * cols); sc.resize(rows);
    for (int r = 0; r < rows; r++) {
        const float * row = src + (int64_t) r * stride;
        float mx = 0.0f; for (int c = 0; c < cols; c++) mx = std::max(mx, std::fabs(row[c]));
        const float s = mx > 0.0f ? mx / 127.0f : 1.0f, inv = 1.0f / s;
        for (int c = 0; c < cols; c++) q[(size_t) r * cols + c] = (int8_t) std::lrint(std::max(-127.0f, std::min(127.0f, row[c] * inv)));
        sc[r] = (_Float16) s;
    }
}

struct program {
    id model = nil;
    int rows = 0;
    NSArray * symbols = nil;
    NSArray * in_idx = nil;
    NSArray * out_idx = nil;
};

struct ane_ffn {
    int n_embd = 0, n_ff = 0, C = 0, n_layer = 0;
    bool lin = false;                // rem5 (12/06): a plain matmul y[R, C] = x[R, n_embd] W^T (ane_lin_create), not the FFN
    Class SurfObj = nil, Request = nil;
    id client = nil;
    std::vector<layer_w> layers;
    surf x, y;                       // [1024][n_embd] fp16, shared by every layer
    surf x2, y2;                     // a second set: the two halves of a batch in flight (APPLLAMA_HALVES)
    std::vector<program> progs;      // one per row bucket
    std::vector<std::vector<id>> requests;   // [bucket][layer]
    std::vector<std::vector<id>> requests2;  // the same on x2 / y2
    std::vector<std::vector<id>> cmodels;    // const mode: [bucket][layer] programs with the layer's weights inside
    // per channel chunk (each its own blob: a BLOBFILE offset must point at a blob's 64-byte record, not inside its data)
    struct cw { uint64_t g, sg, u, su, d, sd; std::vector<uint64_t> gk, sgk, uk, suk, dk; };
    std::vector<cw> cofs;                    // const mode: blob offsets per layer
    std::vector<std::string> cache_dirs;     // const mode: this run's weight directories (others are removed)
    dispatch_queue_t queue = nullptr;
    dispatch_semaphore_t done = nullptr;
    std::atomic<bool> ok{true};
    int pending_layer = -1;
    int64_t evals = 0, failures = 0; double ms = 0;
    double ms_in = 0, ms_wait = 0, ms_out = 0;

    // GPU-driven path (ane_ffn_metal_*): the x / y surfaces seen as Metal buffers (no copy), the conversions as GPU
    // kernels, and per layer a start event the GPU signals once x is written (a listener then runs the Neural Engine)
    // and a done event the GPU waits on before it reads y
    id<MTLDevice> dev = nil;
    id<MTLBuffer> xb = nil, yb = nil, xb2 = nil, yb2 = nil;
    id<MTLComputePipelineState> p_in = nil, p_out = nil;
    std::vector<id<MTLSharedEvent>> ev_start, ev_done;
    std::vector<uint64_t> n_start, n_join;
    std::vector<int> big0;                   // per layer: the last first half used the kConstRows program (REM5_ANE_ROWS2)
    MTLSharedEventListener * listener = nil;
    bool metal = false;
};

static bool build_program(ane_ffn * a, program & pr, int rows) {
    const uint32_t H = a->n_embd, C = a->C;
    const layer_w * wp = nullptr;
    for (const auto & l : a->layers) if (l.set) { wp = &l; break; }
    const layer_w & w0 = *wp;
    const double unit = 1.0 / 127.0;
    std::string P, B;
    auto line = [&](const std::string & t) { B += "        " + t + ";\n"; };
    auto t16 = [&](uint32_t r, uint32_t w) { return "tensor<fp16, " + dims(r, w) + ">"; };
    struct in { const char * n; const surf * s; uint32_t rows; };
    const in ins[] = { {"x", &a->x, (uint32_t) rows}, {"wg", &w0.wg, C}, {"wu", &w0.wu, C}, {"wd", &w0.wd, H},
                       {"sg", &w0.sg, 1}, {"su", &w0.su, 1}, {"sd", &w0.sd, 1} };
    for (const auto & i : ins) {
        P += (P.empty() ? "" : ", ") + btype(*i.s, i.rows) + " " + i.n;
        line(std::string("tensor<") + (i.s->i8 ? "int8" : "fp16") + ", " + dims(i.rows, i.s->width) + "> " + i.n +
             "_t = tensor_buffer_to_tensor<ios17>(input = " + i.n + ")");
    }
    // x [R, H]; weights [C, H] / [H, C]: products with transpose_y, so x and y stay token-major as ggml has them
    line(t16(C, H) + " wg_d = dequantize(input = wg_t, scale = " + f16c(unit) + ")");
    line(t16(C, H) + " wu_d = dequantize(input = wu_t, scale = " + f16c(unit) + ")");
    line(t16(H, C) + " wd_d = dequantize(input = wd_t, scale = " + f16c(unit) + ")");
    line(t16(rows, C) + " g0 = matmul(transpose_x = bool(false), transpose_y = bool(true), x = x_t, y = wg_d)");
    line(t16(rows, C) + " u0 = matmul(transpose_x = bool(false), transpose_y = bool(true), x = x_t, y = wu_d)");
    line(t16(rows, C) + " g = mul(x = g0, y = sg_t)");
    line(t16(rows, C) + " u = mul(x = u0, y = su_t)");
    line(t16(rows, C) + " gh = mul(x = g, y = " + f16c(0.5) + ")");
    line(t16(rows, C) + " th = tanh(x = gh)");
    line(t16(rows, C) + " tp = add(x = th, y = " + f16c(1.0) + ")");
    line(t16(rows, C) + " silu = mul(x = gh, y = tp)");
    line(t16(rows, C) + " h = mul(x = silu, y = u)");
    line(t16(rows, H) + " d0 = matmul(transpose_x = bool(false), transpose_y = bool(true), x = h, y = wd_d)");
    line(t16(rows, H) + " yt = mul(x = d0, y = sd_t)");
    line(btype(a->y, rows) + " y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" + strides_of(a->y, rows) + "))");
    const std::string mil = "program(1.3)\n{\n    func main<ios18>(" + P + ") {\n" + B + "    } -> (y);\n}\n";

    NSString * dir = [NSTemporaryDirectory() stringByAppendingPathComponent:
        [NSString stringWithFormat:@"rem5-ane-ffn-%u-%u-%d-%zx", H, C, rows, std::hash<std::string>{}(mil)]];
    [[NSFileManager defaultManager] createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil];
    [[NSData dataWithBytes:mil.data() length:mil.size()] writeToFile:[dir stringByAppendingPathComponent:@"model.mil"] atomically:YES];
    std::vector<uint8_t> blob(128, 0); uint32_t ver = 2; memcpy(blob.data() + 4, &ver, 4);
    [[NSData dataWithBytes:blob.data() length:blob.size()] writeToFile:[dir stringByAppendingPathComponent:@"weights.bin"] atomically:YES];
    NSString * key = [NSString stringWithFormat:@"appllama-ffn-%zx", std::hash<std::string>{}(mil)];
    id model = [(id<ALAneModel>) NSClassFromString(@"_ANEModel") modelAtURL:[NSURL fileURLWithPath:dir isDirectory:YES] key:key];
    NSError * err = nil;
    if (!model || ![a->client compileModel:model options:@{@"kANEFModelType": @"kANEFModelMIL", @"kANEFNetPlistFilenameKey": @"model.mil"} qos:kQos error:&err] ||
        ![a->client loadModel:model options:@{} qos:kQos error:&err]) {
        fprintf(stderr, "rem5 ANE: program for %d rows failed: %s\n", rows, err ? err.description.UTF8String : "no model");
        return false;
    }
    NSDictionary * desc = [model modelAttributes][@"ANEFModelDescription"];
    NSDictionary * proc = [desc[@"ANEFModelProcedures"] firstObject];
    pr.model = model; pr.rows = rows;
    pr.symbols = desc[@"kANEFModelInputSymbolsArrayKey"];
    pr.in_idx = proc[@"ANEFModelInputSymbolIndexArray"];
    pr.out_idx = proc[@"ANEFModelOutputSymbolIndexArray"];
    return pr.symbols && pr.in_idx && pr.out_idx;
}

ane_ffn * ane_ffn_create(int n_embd, int n_ff, int channels, int n_layer) {
    @autoreleasepool {
        if (!dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW)) return nullptr;
        Class Client = NSClassFromString(@"_ANEClient");
        if (!Client || !NSClassFromString(@"_ANEModel") || !NSClassFromString(@"_ANEIOSurfaceObject") || !NSClassFromString(@"_ANERequest")) return nullptr;
        auto * a = new ane_ffn();
        a->n_embd = n_embd; a->n_ff = n_ff; a->C = channels; a->n_layer = n_layer;
        a->client = [(id<ALAneClient>) Client sharedConnection];
        a->SurfObj = NSClassFromString(@"_ANEIOSurfaceObject");
        a->Request = NSClassFromString(@"_ANERequest");
        a->layers.resize(n_layer);
        a->x = make_surf(1024, n_embd, false);
        a->y = make_surf(1024, n_embd, false);
        a->x2 = make_surf(1024, n_embd, false);
        a->y2 = make_surf(1024, n_embd, false);
        // the queue that starts each Neural Engine evaluation: an unspecified QoS can land on an efficiency core and
        // delay every start (APPLLAMA_ANE_QOS: 0 default, 1 user-initiated, 2 user-interactive)
        {
            const int q = rem5_getenv("REM5_ANE_QOS") ? atoi(rem5_getenv("REM5_ANE_QOS")) : 2;
            dispatch_queue_attr_t attr = DISPATCH_QUEUE_SERIAL;
            if (q == 1) attr = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0);
            if (q == 2) attr = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
            a->queue = dispatch_queue_create("appllama.ane", attr);
        }
        a->done = dispatch_semaphore_create(0);
        return a;
    }
}

void ane_ffn_free(ane_ffn * a) { delete a; }

ane_ffn * ane_lin_create(int n_in, int n_out, int n_layer) {
    ane_ffn * a = ane_ffn_create(n_in, n_out, n_out, n_layer);
    if (!a) return nullptr;
    a->lin = true;
    a->y  = make_surf(1024, n_out, false);
    a->y2 = make_surf(1024, n_out, false);
    return a;
}

static void fill_i8(surf & s, const float * src, int rows, int cols, int64_t src_stride, int col0, std::vector<_Float16> & scales) {
    IOSurfaceLock(s.s, 0, nil);
    uint8_t * base = (uint8_t *) IOSurfaceGetBaseAddress(s.s);
    scales.resize(rows);
    for (int r = 0; r < rows; r++) {
        const float * row = src + (int64_t) r * src_stride + col0;
        float mx = 0.0f;
        for (int c = 0; c < cols; c++) mx = std::max(mx, std::fabs(row[c]));
        const float sc = mx > 0 ? mx / 127.0f : 1.0f, inv = 1.0f / sc;
        int8_t * dst = (int8_t *) (base + (size_t) r * s.stride);
        for (int c = 0; c < cols; c++) dst[c] = (int8_t) std::lrint(std::max(-127.0f, std::min(127.0f, row[c] * inv)));
        scales[r] = (_Float16) sc;   // the program multiplies by unit (1/127) after dequantizing, so carry 127*sc
        scales[r] = (_Float16) (sc * 127.0f);
    }
    IOSurfaceUnlock(s.s, 0, nil);
}

static void fill_scales(surf & s, const std::vector<_Float16> & v) {
    IOSurfaceLock(s.s, 0, nil);
    memcpy(IOSurfaceGetBaseAddress(s.s), v.data(), v.size() * sizeof(_Float16));
    IOSurfaceUnlock(s.s, 0, nil);
}

// REM5_ANE_CHUNKS (default 2): the FFN slice split into channel chunks inside each program. A program's weights over
// ~67 MB run slower on the Neural Engine: C = 8704 in one piece 9.0 TFLOPS, as 2 x 4352 11.9 TFLOPS (R = 512, 11/30)
static int rem5_ane_chunks(int C) {
    static const int want = [] { const char * e = rem5_getenv("REM5_ANE_CHUNKS"); return e ? atoi(e) : 2; }();
    int k = want > 1 ? want : 1;
    while (k > 1 && (C % k != 0 || (C / k) % 64 != 0)) k--;
    return k;
}

bool ane_ffn_set_layer(ane_ffn * a, int il, const float * gate, const float * up, const float * down) {
    layer_w & w = a->layers[il];
    const int H = a->n_embd, C = a->C;
    if (const_mode() && a->lin) {
        std::vector<int8_t> q; std::vector<_Float16> sc;
        blobs b; ane_ffn::cw o;
        if (ane_kch() > 1 && H % (ane_kch() * 64) == 0) quant_kch(gate, C, H, ane_kch(), q, sc);
        else if (ane_blk() > 0 && H % ane_blk() == 0) quant_blk(gate, C, H, H, ane_blk(), q, sc); else quant_rows(gate, C, H, H, q, sc);
        o.g = b.add(q.data(), q.size(), 4); o.sg = b.add(sc.data(), sc.size()*2, 1);
        uint64_t hsh = 1469598103934665603ull ^ b.f.size();
        { const uint64_t * w64 = (const uint64_t *) b.f.data(); for (size_t i = 0; i < b.f.size() / 8; i++) { hsh ^= w64[i]; hsh *= 0x100000001b3ull; hsh ^= hsh >> 29; } }
        NSString * root = [NSHomeDirectory() stringByAppendingPathComponent:@"Library/Caches/rem5/ane"];
        NSString * dir = [root stringByAppendingPathComponent:[NSString stringWithFormat:@"lin-%d-%d-%016llx", H, C, (unsigned long long) hsh]];
        [[NSFileManager defaultManager] createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil];
        NSString * path = [dir stringByAppendingPathComponent:@"weights.bin"];
        NSDictionary * at = [[NSFileManager defaultManager] attributesOfItemAtPath:path error:nil];
        if (!at || [at fileSize] != b.f.size()) [[NSData dataWithBytesNoCopy:b.f.data() length:b.f.size() freeWhenDone:NO] writeToFile:path atomically:YES];
        a->cache_dirs.push_back(dir.lastPathComponent.UTF8String);
        w.blob = path.UTF8String;
        if ((int) a->cofs.size() < (int) a->layers.size()) a->cofs.resize(a->layers.size());
        a->cofs[il] = o;
        w.set = true;
        return true;
    }
    if (const_mode()) {
        std::vector<int8_t> q; std::vector<_Float16> sc;
        blobs b; ane_ffn::cw o;
        const int Kc = rem5_ane_chunks(C), Cc = C / Kc;
        o.gk.clear(); o.sgk.clear(); o.uk.clear(); o.suk.clear();
        // chunked: only the chunk blobs are written (the whole-tensor blobs would double the cache, 8.6 -> 16 GB)
        const bool bk = Kc == 1 && ane_blk() > 0 && H % ane_blk() == 0 && C % ane_blk() == 0;
        if (bk) quant_blk(gate, C, H, H, ane_blk(), q, sc); else
        quant_rows(gate, C, H, H, q, sc); if (Kc == 1) { o.g = b.add(q.data(), q.size(), 4); o.sg = b.add(sc.data(), sc.size()*2, 1); }
        if (Kc > 1) for (int k = 0; k < Kc; k++) {
            o.gk.push_back(b.add(q.data() + (size_t) k * Cc * H, (size_t) Cc * H, 4)); o.sgk.push_back(b.add(sc.data() + (size_t) k * Cc, (size_t) Cc * 2, 1));
        }
        if (bk) quant_blk(up, C, H, H, ane_blk(), q, sc); else
        quant_rows(up,   C, H, H, q, sc); if (Kc == 1) { o.u = b.add(q.data(), q.size(), 4); o.su = b.add(sc.data(), sc.size()*2, 1); }
        if (Kc > 1) for (int k = 0; k < Kc; k++) {
            o.uk.push_back(b.add(q.data() + (size_t) k * Cc * H, (size_t) Cc * H, 4)); o.suk.push_back(b.add(sc.data() + (size_t) k * Cc, (size_t) Cc * 2, 1));
        }
        if (bk) quant_blk(down, H, C, C, ane_blk(), q, sc); else
        quant_rows(down, H, C, C, q, sc); if (Kc == 1) o.d = b.add(q.data(), q.size(), 4); o.sd = b.add(sc.data(), sc.size()*2, 1);
        {   // the down weights again as K column chunks [H][C/K] (the program splits the channels, rem5_ane_chunks)
            const int K = rem5_ane_chunks(C), Ck = C / K;
            std::vector<int8_t> part((size_t) H * Ck);
            o.dk.clear();
            if (K > 1) for (int k = 0; k < K; k++) {
                for (int h = 0; h < H; h++) memcpy(part.data() + (size_t) h * Ck, q.data() + (size_t) h * C + (size_t) k * Ck, Ck);
                o.dk.push_back(b.add(part.data(), part.size(), 4));
            }
        }
        // one directory per weight content, kept and reused across runs (a run writes ~5.5 GB of these at share 0.33:
        // per-process temporary directories filled the disk); entries of other contents are removed once all are ready
        uint64_t hsh = 1469598103934665603ull ^ b.f.size();
        {
            const uint64_t * w64 = (const uint64_t *) b.f.data();
            for (size_t i = 0; i < b.f.size() / 8; i++) { hsh ^= w64[i]; hsh *= 0x100000001b3ull; hsh ^= hsh >> 29; }
        }
        NSString * root = [NSHomeDirectory() stringByAppendingPathComponent:@"Library/Caches/rem5/ane"];
        NSString * dir = [root stringByAppendingPathComponent:[NSString stringWithFormat:@"%d-%d-%016llx", H, C, (unsigned long long) hsh]];
        [[NSFileManager defaultManager] createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil];
        NSString * path = [dir stringByAppendingPathComponent:@"weights.bin"];
        NSDictionary * at = [[NSFileManager defaultManager] attributesOfItemAtPath:path error:nil];
        if (!at || [at fileSize] != b.f.size()) {
            [[NSData dataWithBytesNoCopy:b.f.data() length:b.f.size() freeWhenDone:NO] writeToFile:path atomically:YES];
        }
        a->cache_dirs.push_back(dir.lastPathComponent.UTF8String);
        w.blob = path.UTF8String;
        if ((int) a->cofs.size() < (int) a->layers.size()) a->cofs.resize(a->layers.size());
        a->cofs[il] = o;
        w.set = true;
        return true;
    }
    w.wg = make_surf(C, H, true); w.wu = make_surf(C, H, true); w.wd = make_surf(H, C, true);
    w.sg = make_surf(1, C, false); w.su = make_surf(1, C, false); w.sd = make_surf(1, H, false);
    std::vector<_Float16> sc;
    fill_i8(w.wg, gate, C, H, H, 0, sc); fill_scales(w.sg, sc);
    fill_i8(w.wu, up,   C, H, H, 0, sc); fill_scales(w.su, sc);
    fill_i8(w.wd, down, H, C, C, 0, sc); fill_scales(w.sd, sc);
    w.set = true;
    return true;
}

static id build_const_program(ane_ffn * a, int il, int rows, program & pr) {
    const uint32_t H = a->n_embd, C = a->C;
    const auto & o = a->cofs[il];
    auto S = [](uint64_t v) { return std::to_string(v); };
    auto t2 = [&](uint32_t r, uint32_t c) { return "tensor<fp16, [" + S(r) + ", " + S(c) + "]>"; };
    // per-row scales, or one per ane_blk() columns (whole-tensor blobs only: the chunked FFN keeps per-row scales)
    const bool blkd = ane_blk() > 0 && (a->lin || (int) o.dk.size() <= 1) && H % ane_blk() == 0 && C % ane_blk() == 0;
    auto blk_cols = [&](uint32_t c) -> uint32_t { return blkd ? c / ane_blk() : 1; };
    auto cw = [&](const char * nm, uint32_t r, uint32_t c, uint64_t o8, uint64_t os) {
        return t2(r, c) + " " + nm + " = constexpr_blockwise_shift_scale(data = tensor<int8, [" + S(r) + ", " + S(c) +
               "]>(BLOBFILE(path = string(\"@model_path/weights.bin\"), offset = uint64(" + S(o8) + "))), scale = tensor<fp16, [" + S(r) +
               ", " + S(blk_cols(c)) + "]>(BLOBFILE(path = string(\"@model_path/weights.bin\"), offset = uint64(" + S(os) + "))))[name = string(\"" + nm + "\")]";
    };
    std::string B;
    auto line = [&](const std::string & t) { B += "        " + t + ";\n"; };
    line("tensor<fp16, " + dims(rows, H) + "> x_t = tensor_buffer_to_tensor<ios17>(input = x)");
    line(t2(rows, H) + " x2 = reshape(x = x_t, shape = tensor<int32, [2]>([" + S(rows) + ", " + S(H) + "]))");
    const int K = (int) o.dk.size() > 1 ? (int) o.dk.size() : 1;
    if (a->lin && ane_kch() > 1 && H % (ane_kch() * 64) == 0) {
    const uint32_t n = ane_kch(), Hc = H / n;
    auto t3 = [&](uint32_t d0, uint32_t d1, uint32_t d2) { return "tensor<fp16, [" + S(d0) + ", " + S(d1) + ", " + S(d2) + "]>"; };
    line(t3(n, C, Hc) + " wg = constexpr_blockwise_shift_scale(data = tensor<int8, [" + S(n) + ", " + S(C) + ", " + S(Hc) +
         "]>(BLOBFILE(path = string(\"@model_path/weights.bin\"), offset = uint64(" + S(o.g) + "))), scale = tensor<fp16, [" + S(n) + ", " + S(C) +
         ", 1]>(BLOBFILE(path = string(\"@model_path/weights.bin\"), offset = uint64(" + S(o.sg) + "))))[name = string(\"wg\")]");
    line(t3(rows, n, Hc) + " x3 = reshape(x = x2, shape = tensor<int32, [3]>([" + S(rows) + ", " + S(n) + ", " + S(Hc) + "]))");
    line(t3(n, rows, Hc) + " xt = transpose(x = x3, perm = tensor<int32, [3]>([1, 0, 2]))");
    line(t3(n, rows, C) + " dp = matmul(transpose_x = bool(false), transpose_y = bool(true), x = xt, y = wg)");
    line(t2(rows, C) + " d = reduce_sum(x = dp, axes = tensor<int32, [1]>([0]), keep_dims = bool(false))");
    } else if (a->lin) {
    line(cw("wg", C, H, o.g, o.sg));
    line(t2(rows, C) + " d = matmul(transpose_x = bool(false), transpose_y = bool(true), x = x2, y = wg)");
    } else if (K == 1) {
    line(cw("wg", C, H, o.g, o.sg)); line(cw("wu", C, H, o.u, o.su)); line(cw("wd", H, C, o.d, o.sd));
    line(t2(rows, C) + " g = matmul(transpose_x = bool(false), transpose_y = bool(true), x = x2, y = wg)");
    line(t2(rows, C) + " u = matmul(transpose_x = bool(false), transpose_y = bool(true), x = x2, y = wu)");
    line(t2(rows, C) + " sg = silu(x = g)");
    line(t2(rows, C) + " h = mul(x = sg, y = u)");
    line(t2(rows, H) + " d = matmul(transpose_x = bool(false), transpose_y = bool(true), x = h, y = wd)");
    } else {
        // channel chunks: gate/up rows [k*Ck, (k+1)*Ck) and down columns of chunk k, each from its own blob
        const uint32_t Ck = C / K;
        std::string sum;
        for (int k = 0; k < K; k++) {
            const std::string ks = S(k);
            line(cw(("wg" + ks).c_str(), Ck, H, o.gk[k], o.sgk[k]));
            line(cw(("wu" + ks).c_str(), Ck, H, o.uk[k], o.suk[k]));
            line(cw(("wd" + ks).c_str(), H, Ck, o.dk[k], o.sd));
            line(t2(rows, Ck) + " g" + ks + " = matmul(transpose_x = bool(false), transpose_y = bool(true), x = x2, y = wg" + ks + ")");
            line(t2(rows, Ck) + " u" + ks + " = matmul(transpose_x = bool(false), transpose_y = bool(true), x = x2, y = wu" + ks + ")");
            line(t2(rows, Ck) + " s" + ks + " = silu(x = g" + ks + ")");
            line(t2(rows, Ck) + " h" + ks + " = mul(x = s" + ks + ", y = u" + ks + ")");
            line(t2(rows, H) + " d" + ks + " = matmul(transpose_x = bool(false), transpose_y = bool(true), x = h" + ks + ", y = wd" + ks + ")");
            if (k == 0) sum = "d0";
            else {
                const std::string nm = k == K - 1 ? std::string("d") : "a" + ks;
                line(t2(rows, H) + " " + nm + " = add(x = " + sum + ", y = d" + ks + ")"); sum = nm;
            }
        }
    }
    const uint32_t HO = a->lin ? C : H;
    line("tensor<fp16, " + dims(rows, HO) + "> d4 = reshape(x = d, shape = tensor<int32, [4]>([1, 1, " + S(rows) + ", " + S(HO) + "]))");
    line(btype(a->y, rows) + " y = tensor_to_tensor_buffer<ios17>(input = d4, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" + strides_of(a->y, rows) + "))");
    const std::string mil = "program(1.3)\n{\n    func main<ios18>(" + btype(a->x, rows) + " x) {\n" + B + "    } -> (y);\n}\n";
    NSString * wpath = @(a->layers[il].blob.c_str());
    NSString * dir = [[wpath stringByDeletingLastPathComponent] stringByAppendingPathComponent:[NSString stringWithFormat:@"r%d", rows]];
    [[NSFileManager defaultManager] createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil];
    [[NSData dataWithBytes:mil.data() length:mil.size()] writeToFile:[dir stringByAppendingPathComponent:@"model.mil"] atomically:YES];
    NSString * link = [dir stringByAppendingPathComponent:@"weights.bin"];
    [[NSFileManager defaultManager] removeItemAtPath:link error:nil];
    [[NSFileManager defaultManager] linkItemAtPath:wpath toPath:link error:nil];
    NSString * key = [NSString stringWithFormat:@"appllama-ffnc-%d-%d-%zx", il, rows, std::hash<std::string>{}(mil)];
    id model = [(id<ALAneModel>) NSClassFromString(@"_ANEModel") modelAtURL:[NSURL fileURLWithPath:dir isDirectory:YES] key:key];
    NSError * err = nil;
    if (!model || ![a->client compileModel:model options:@{@"kANEFModelType": @"kANEFModelMIL", @"kANEFNetPlistFilenameKey": @"model.mil"} qos:kQos error:&err] ||
        ![a->client loadModel:model options:@{} qos:kQos error:&err]) {
        fprintf(stderr, "rem5 ANE: const program (layer %d, %d rows) failed: %s\n", il, rows, err ? err.description.UTF8String : "no model");
        return nil;
    }
    NSDictionary * desc = [model modelAttributes][@"ANEFModelDescription"];
    NSDictionary * proc = [desc[@"ANEFModelProcedures"] firstObject];
    pr.model = model; pr.rows = rows; pr.symbols = desc[@"kANEFModelInputSymbolsArrayKey"];
    pr.in_idx = proc[@"ANEFModelInputSymbolIndexArray"]; pr.out_idx = proc[@"ANEFModelOutputSymbolIndexArray"];
    return model;
}

static bool ready_const(ane_ffn * m) {
    @autoreleasepool {
        auto t0 = std::chrono::steady_clock::now();
        // one row count only: 3 per layer (192 programs) ran out of Neural Engine resources ("no ANE resources");
        // a batch of other rows runs on the GPU alone (ane_share_channels)
        for (int rows : kBuckets) {
            if (rows != kConstRows && rows != rows2_now()) { m->cmodels.push_back({}); m->requests.push_back({}); m->requests2.push_back({}); program d; m->progs.push_back(d); continue; }
            std::vector<id> models, r0, r1;
            // REM5_ANE_ROWS2_LAYERS=N: the 256-row programs for layers 0..N-1 only (a second full set does not stay
            // resident: each switch between the sets costs 5-7 s, 11/30)
            static const int r2_layers = [] { const char * e = rem5_getenv("REM5_ANE_ROWS2_LAYERS"); return e ? atoi(e) : 1 << 20; }();
            for (size_t il = 0; il < m->layers.size(); il++) {
                if (!m->layers[il].set || (rows == rows2_now() && (int) il >= r2_layers)) { models.push_back(nil); r0.push_back(nil); r1.push_back(nil); continue; }
                program pr;
                id model = build_const_program(m, (int) il, rows, pr);
                if (!model) { m->ok = false; return false; }
                models.push_back(model);
                for (int slot = 0; slot < 2; slot++) {
                    const surf & sx = slot ? m->x2 : m->x;
                    const surf & sy = slot ? m->y2 : m->y;
                    id req = [(id<ALAneRequest>) m->Request requestWithInputs:@[[(id<ALAneSurface>) m->SurfObj objectWithIOSurface:sx.s]] inputIndices:pr.in_idx
                                outputs:@[[(id<ALAneSurface>) m->SurfObj objectWithIOSurface:sy.s]] outputIndices:pr.out_idx
                                weightsBuffer:nil perfStats:nil procedureIndex:@0 sharedEvents:nil transactionHandle:nil];
                    (slot ? r1 : r0).push_back(req);
                }
            }
            m->cmodels.push_back(models); m->requests.push_back(r0); m->requests2.push_back(r1);
            program dummy; dummy.rows = rows; m->progs.push_back(dummy);
        }
        {
            NSString * root = [NSHomeDirectory() stringByAppendingPathComponent:@"Library/Caches/rem5/ane"];
            static std::set<std::string> keep;   // every instance of this process (the FFN slice and the linear ones)
            keep.insert(m->cache_dirs.begin(), m->cache_dirs.end());
            for (NSString * e in [[NSFileManager defaultManager] contentsOfDirectoryAtPath:root error:nil]) {
                if (!keep.count(e.UTF8String)) [[NSFileManager defaultManager] removeItemAtPath:[root stringByAppendingPathComponent:e] error:nil];
            }
        }
        size_t nprog = 0; for (const auto & b : m->cmodels) for (id x : b) nprog += x != nil;
        fprintf(stderr, "rem5 ANE: %zu const programs (%d rows%s) ready in %.1f s\n", nprog, kConstRows, rows2_now() ? " and 256" : "",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    return m->ok;
}

bool ane_ffn_ready(const ane_ffn * a) {
    if (!a) return false;
    auto * m = const_cast<ane_ffn *>(a);
    if (!m->progs.empty()) return m->ok;
    if (const_mode()) {
        bool any = false;
        for (const auto & l : m->layers) any |= l.set;
        return any && ready_const(m);
    }
    bool any = false;
    for (const auto & l : m->layers) any |= l.set;
    if (!any) return false;
    @autoreleasepool {
        for (int rows : kBuckets) {
            program pr;
            if (!build_program(m, pr, rows)) { m->ok = false; return false; }
            m->progs.push_back(pr);
            for (int slot = 0; slot < 2; slot++) {
            const surf & sx = slot ? m->x2 : m->x;
            const surf & sy = slot ? m->y2 : m->y;
            std::vector<id> reqs;
            for (auto & w : m->layers) {
                if (!w.set) { reqs.push_back(nil); continue; }
                const struct { const char * n; IOSurfaceRef s; } ins[] = { {"x", sx.s}, {"wg", w.wg.s}, {"wu", w.wu.s}, {"wd", w.wd.s},
                                                                           {"sg", w.sg.s}, {"su", w.su.s}, {"sd", w.sd.s} };
                NSMutableArray * inputs = [NSMutableArray array]; NSMutableArray * indices = [NSMutableArray array];
                for (NSNumber * sym in pr.in_idx) {
                    NSString * name = pr.symbols[sym.unsignedIntegerValue];
                    for (const auto & i : ins) if ([name isEqualToString:@(i.n)]) {
                        [inputs addObject:[(id<ALAneSurface>) m->SurfObj objectWithIOSurface:i.s]]; [indices addObject:sym];
                    }
                }
                id req = [(id<ALAneRequest>) m->Request requestWithInputs:inputs inputIndices:indices
                            outputs:@[[(id<ALAneSurface>) m->SurfObj objectWithIOSurface:sy.s]] outputIndices:pr.out_idx
                            weightsBuffer:nil perfStats:nil procedureIndex:@0 sharedEvents:nil transactionHandle:nil];
                if (!req) { m->ok = false; return false; }
                reqs.push_back(req);
            }
            (slot ? m->requests2 : m->requests).push_back(reqs);
            }
        }
    }
    return m->ok;
}

static int bucket_of(int rows) {
    // const mode: the one program (kConstRows) also takes fewer rows - those are copied in and out, the rest of the
    // surface is left as it was and its rows are not read back (rows are independent in the FFN)
    if (const_mode()) {
        if (rows > kConstRows) return -1;
        for (size_t b = 0; b < sizeof(kBuckets)/sizeof(kBuckets[0]); b++)
            if ((kBuckets[b] == kConstRows || kBuckets[b] == rows2_now()) && rows <= kBuckets[b]) return (int) b;
        return -1;
    }
    for (size_t b = 0; b < sizeof(kBuckets)/sizeof(kBuckets[0]); b++) if (rows <= kBuckets[b]) return (int) b;
    return -1;
}

void ane_ffn_start(ane_ffn * a, int il, const float * x, int rows, int64_t x_row_stride) {
    const int b = bucket_of(rows);
    if (!a->ok || b < 0) { a->pending_layer = -1; return; }
    auto tin = std::chrono::steady_clock::now();
    IOSurfaceLock(a->x.s, 0, nil);
    uint8_t * base = (uint8_t *) IOSurfaceGetBaseAddress(a->x.s);
    for (int r = 0; r < rows; r++) {
        const float * src = x + (int64_t) r * x_row_stride;
        _Float16 * dst = (_Float16 *) (base + (size_t) r * a->x.stride);
        for (int c = 0; c < a->n_embd; c++) dst[c] = (_Float16) src[c];
    }
    IOSurfaceUnlock(a->x.s, 0, nil);
    a->ms_in += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tin).count();
    a->pending_layer = il;
    id model = const_mode() ? a->cmodels[b][il] : a->progs[b].model; id req = a->requests[b][il]; id client = a->client;
    dispatch_async(a->queue, ^{
        auto t0 = std::chrono::steady_clock::now();
        NSError * err = nil;
        const BOOL ok = [client evaluateWithModel:model options:@{} request:req qos:kQos error:&err];
        a->ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        a->evals++;
        if (!ok) { a->failures++; a->ok = false; fprintf(stderr, "rem5 ANE: evaluate failed: %s\n", err.description.UTF8String); }
        dispatch_semaphore_signal(a->done);
    });
}

bool ane_ffn_join(ane_ffn * a, int il, float * y, int rows, int64_t y_row_stride) {
    if (a->pending_layer != il) return false;
    auto tw = std::chrono::steady_clock::now();
    dispatch_semaphore_wait(a->done, DISPATCH_TIME_FOREVER);
    a->ms_wait += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw).count();
    auto to = std::chrono::steady_clock::now();
    a->pending_layer = -1;
    if (!a->ok) return false;
    IOSurfaceLock(a->y.s, kIOSurfaceLockReadOnly, nil);
    const uint8_t * base = (const uint8_t *) IOSurfaceGetBaseAddress(a->y.s);
    for (int r = 0; r < rows; r++) {
        const _Float16 * src = (const _Float16 *) (base + (size_t) r * a->y.stride);
        float * dst = y + (int64_t) r * y_row_stride;
        for (int c = 0; c < a->n_embd; c++) dst[c] = (float) src[c];
    }
    IOSurfaceUnlock(a->y.s, kIOSurfaceLockReadOnly, nil);
    a->ms_out += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - to).count();
    static bool reg = false;
    if (!reg && rem5_getenv("REM5_ANE_DEBUG")) {
        reg = true;
        static ane_ffn * self = a;
        atexit([] { fprintf(stderr, "rem5 ANE: %lld evals, ANE %.0f ms, x in %.0f ms, wait %.0f ms, y out %.0f ms\n",
                            (long long) self->evals, self->ms, self->ms_in, self->ms_wait, self->ms_out); });
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------- GPU-driven

static NSString * const kConvSrc = @"#include <metal_stdlib>\nusing namespace metal;\n"
    "struct cv { uint cols4; uint rows; uint src_stride; uint dst_stride; };\n"
    "kernel void f32_to_f16(device const char * s [[buffer(0)]], device char * d [[buffer(1)]], constant cv & p [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {\n"
    "  if (g.x >= p.cols4 || g.y >= p.rows) return;\n"
    "  ((device half4 *)(d + g.y*p.dst_stride))[g.x] = half4(((device const float4 *)(s + g.y*p.src_stride))[g.x]); }\n"
    "kernel void f16_to_f32(device const char * s [[buffer(0)]], device char * d [[buffer(1)]], constant cv & p [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {\n"
    "  if (g.x >= p.cols4 || g.y >= p.rows) return;\n"
    "  ((device float4 *)(d + g.y*p.dst_stride))[g.x] = float4(((device const half4 *)(s + g.y*p.src_stride))[g.x]); }\n";

// The Metal objects are made on the first encode, from the encoder's own device: events and buffers of another
// MTLDevice object are not those ggml's command buffers signal and wait on.
static bool metal_objects(ane_ffn * a, id<MTLDevice> dev) {
    if (a->dev) return a->dev == dev;
    @autoreleasepool {
        a->dev = dev;
        a->xb = [dev newBufferWithBytesNoCopy:IOSurfaceGetBaseAddress(a->x.s) length:IOSurfaceGetAllocSize(a->x.s)
                                      options:MTLResourceStorageModeShared deallocator:nil];
        a->yb = [dev newBufferWithBytesNoCopy:IOSurfaceGetBaseAddress(a->y.s) length:IOSurfaceGetAllocSize(a->y.s)
                                      options:MTLResourceStorageModeShared deallocator:nil];
        a->xb2 = [dev newBufferWithBytesNoCopy:IOSurfaceGetBaseAddress(a->x2.s) length:IOSurfaceGetAllocSize(a->x2.s)
                                       options:MTLResourceStorageModeShared deallocator:nil];
        a->yb2 = [dev newBufferWithBytesNoCopy:IOSurfaceGetBaseAddress(a->y2.s) length:IOSurfaceGetAllocSize(a->y2.s)
                                       options:MTLResourceStorageModeShared deallocator:nil];
        NSError * err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:kConvSrc options:nil error:&err];
        if (!a->xb || !a->yb || !lib) { fprintf(stderr, "rem5 ANE: GPU path unavailable (%s)\n", err ? err.description.UTF8String : "buffers"); a->ok = false; return false; }
        a->p_in  = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"f32_to_f16"] error:&err];
        a->p_out = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"f16_to_f32"] error:&err];
        const size_t n = a->layers.size();
        for (size_t i = 0; i < n; i++) { a->ev_start.push_back([dev newSharedEvent]); a->ev_done.push_back([dev newSharedEvent]); }
        a->n_start.assign(n, 0); a->n_join.assign(n, 0);
        a->listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:a->queue];
    }
    return a->p_in && a->p_out;
}

bool ane_ffn_metal_init(ane_ffn * a) {
    if (!a) return false;
    if (rem5_getenv("REM5_ANE_DEBUG")) {
        static ane_ffn * self = a;
        atexit([] { fprintf(stderr, "rem5 ANE (GPU-driven): %lld evals, ANE %.0f ms (%.2f ms each)\n",
                            (long long) self->evals, self->ms, self->evals ? self->ms / self->evals : 0.0); });
    }
    if (rem5_getenv("REM5_ANE_GPU") && atoi(rem5_getenv("REM5_ANE_GPU")) == 0) return false;
    a->metal = true;
    fprintf(stderr, "rem5 ANE: GPU-driven start/join (shared events, no CPU sync)\n");
    return true;
}

bool ane_ffn_metal_ready(const ane_ffn * a) { return a && a->metal && a->ok; }

static void encode_conv(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p, id<MTLBuffer> s, size_t so,
                        id<MTLBuffer> d, size_t dofs, uint32_t cols, uint32_t rows, uint32_t ss, uint32_t ds) {
    struct { uint32_t cols4, rows, src_stride, dst_stride; } prm = { cols / 4, rows, ss, ds };
    [enc setComputePipelineState:p];
    [enc setBuffer:s offset:so atIndex:0];
    [enc setBuffer:d offset:dofs atIndex:1];
    [enc setBytes:&prm length:sizeof(prm) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(cols / 4, rows, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
}

void ane_ffn_metal_start(ane_ffn * a, int il, int slot, void * enc_obj_holder, void * src_buf, size_t src_offs, int rows, int64_t src_row_bytes,
                         void (*event)(void *, void *, uint64_t, bool), void * (*obj)(void *)) {
    const int b = bucket_of(rows);
    GGML_UNUSED_APPL(b);
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>) obj(enc_obj_holder);
    GGML_ASSERT_APPL(metal_objects(a, enc.device));
    encode_conv(enc, a->p_in, (__bridge id<MTLBuffer>) src_buf, src_offs, slot ? a->xb2 : a->xb, 0, a->n_embd, rows, (uint32_t) src_row_bytes, a->x.stride);
    const uint64_t v = ++a->n_start[il];
    id<MTLSharedEvent> es = a->ev_start[il], ed = a->ev_done[il];
    // APPLLAMA_ANE_SAMELAYER=N (timing diagnosis only, wrong output): every layer evaluates layer N's weights
    static const int same = rem5_getenv("REM5_ANE_SAMELAYER") ? atoi(rem5_getenv("REM5_ANE_SAMELAYER")) : -1;
    // the two halves of a layer use one program size: alternating 512- and 256-row programs makes every evaluation
    // ~60 ms instead of 8-16 (11/30), so a second half after a 512-row first half takes the 512-row program
    if ((int) a->big0.size() <= il) a->big0.resize(il + 1, 0);
    int bk = bucket_of(rows);
    if (slot == 0) a->big0[il] = rows > rows2_now();
    else if (a->big0[il] && rows2_now() > 0) bk = bucket_of(kConstRows);
    const int lk = same >= 0 ? same : il;
    id model = const_mode() ? a->cmodels[bk][lk] : a->progs[bk].model; id req = (slot ? a->requests2 : a->requests)[bk][lk]; id client = a->client;
    static const bool trace = rem5_getenv("REM5_ANE_TRACE") != nullptr;
    if (trace) fprintf(stderr, "ane start encode il=%d v=%llu rows=%d\n", il, (unsigned long long) v, rows);
    [es notifyListener:a->listener atValue:v block:^(id<MTLSharedEvent> e, uint64_t value) {
        (void) e; (void) value;
        if (trace) fprintf(stderr, "ane listener il=%d v=%llu\n", il, (unsigned long long) v);
        auto t0 = std::chrono::steady_clock::now();
        NSError * err = nil;
        const BOOL ok = [client evaluateWithModel:model options:@{} request:req qos:kQos error:&err];
        const double dms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        a->ms += dms;
        a->evals++;
        static const bool times = rem5_getenv("REM5_ANE_TIMES") != nullptr;   // diagnosis: one line per evaluation
        if (times) fprintf(stderr, "ane eval il=%d rows=%d bucket=%d slot=%d %.2f ms\n", il, rows, bk, slot, dms);
        if (!ok) { a->failures++; a->ok = false; fprintf(stderr, "rem5 ANE: evaluate failed: %s\n", err.description.UTF8String); }
        ed.signaledValue = v;   // also on failure, so the GPU does not wait forever (the run aborts on a->ok)
    }];
    event(enc_obj_holder, (__bridge void *) es, v, false);
}

void ane_ffn_metal_join(ane_ffn * a, int il, int slot, void * enc_obj_holder, void * dst_buf, size_t dst_offs, int rows, int64_t dst_row_bytes,
                        void (*event)(void *, void *, uint64_t, bool), void * (*obj)(void *)) {
    const uint64_t v = ++a->n_join[il];
    if (rem5_getenv("REM5_ANE_TRACE")) fprintf(stderr, "ane join encode il=%d v=%llu\n", il, (unsigned long long) v);
    event(enc_obj_holder, (__bridge void *) a->ev_done[il], v, true);
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>) obj(enc_obj_holder);
    encode_conv(enc, a->p_out, slot ? a->yb2 : a->yb, 0, (__bridge id<MTLBuffer>) dst_buf, dst_offs, a->lin ? a->C : a->n_embd, rows, a->y.stride, (uint32_t) dst_row_bytes);
}

int ane_ffn_const_rows(void) { return const_mode() ? kConstRows : 0; }
int ane_ffn_const_rows2(void) { return const_mode() ? rows2_now() : 0; }
bool ane_ffn_has_rows2(const ane_ffn * a, int il) {
    if (!a || rows2_now() == 0) return false;
    const int b = bucket_of(rows2_now());
    return b >= 0 && b < (int) a->cmodels.size() && il < (int) a->cmodels[b].size() && a->cmodels[b][il] != nil;
}

bool ane_ffn_has_layer(const ane_ffn * a, int il) { return a && il < (int) a->layers.size() && a->layers[il].set; }

void ane_ffn_stats(const ane_ffn * a, int64_t * evals, double * ms, int64_t * failures) {
    if (evals) *evals = a ? a->evals : 0; if (ms) *ms = a ? a->ms : 0; if (failures) *failures = a ? a->failures : 0;
}


// ---------------------------------------------------------------------------------------------------------------- attention

struct ane_attn {
    ane_ffn * a = nullptr;            // its client, classes, queue and listener (evaluations stay in one serial queue)
    int D = 256, HQ = 6, Rb = 1024, Tmax = 0, n_layer = 0;
    surf q, k, v, o;
    std::vector<surf> m;              // per bucket: the mask [Rb][T]
    std::vector<id> models, reqs;     // per bucket (T = 1024 * (b + 1))
    id<MTLDevice> dev = nil;
    id<MTLBuffer> qb = nil, kb = nil, vb = nil, ob = nil;
    std::vector<id<MTLBuffer>> mb;
    id<MTLComputePipelineState> p_q = nil, p_kv = nil, p_m = nil, p_o = nil;
    std::vector<id<MTLSharedEvent>> ev_start, ev_done;
    std::vector<uint64_t> n_start, n_join;
    std::atomic<bool> ok{true};
    int64_t evals = 0; double ms = 0;
};

static id build_attn_program(ane_attn * t, int T, NSArray ** syms, NSDictionary ** proc) {
    const uint32_t D = t->D, R = t->Rb, HQ = t->HQ;
    auto S = [](uint64_t x) { return std::to_string(x); };
    auto t3 = [&](uint32_t a, uint32_t b, uint32_t c) { return "tensor<fp16, [" + S(a) + ", " + S(b) + ", " + S(c) + "]>"; };
    std::string B;
    auto line = [&](const std::string & x) { B += "        " + x + ";\n"; };
    const surf & ms = t->m[T / 1024 - 1];
    line("tensor<fp16, " + dims(HQ * R, D) + "> qt = tensor_buffer_to_tensor<ios17>(input = q)");
    line("tensor<fp16, " + dims(T, D) + "> kt = tensor_buffer_to_tensor<ios17>(input = k)");
    line("tensor<fp16, " + dims(T, D) + "> vt = tensor_buffer_to_tensor<ios17>(input = v)");
    line("tensor<fp16, " + dims(R, T) + "> mt = tensor_buffer_to_tensor<ios17>(input = mk)");
    line(t3(1, HQ * R, D) + " q3 = reshape(x = qt, shape = tensor<int32, [3]>([1, " + S(HQ * R) + ", " + S(D) + "]))");
    line(t3(1, HQ * R, D) + " qs = mul(x = q3, y = " + f16c(1.0 / std::sqrt((double) D)) + ")");
    line(t3(1, T, D) + " k3 = reshape(x = kt, shape = tensor<int32, [3]>([1, " + S(T) + ", " + S(D) + "]))");
    line(t3(1, T, D) + " v3 = reshape(x = vt, shape = tensor<int32, [3]>([1, " + S(T) + ", " + S(D) + "]))");
    line(t3(1, HQ * R, T) + " s = matmul(transpose_x = bool(false), transpose_y = bool(true), x = qs, y = k3)");
    line("tensor<fp16, [1, " + S(HQ) + ", " + S(R) + ", " + S(T) + "]> s4 = reshape(x = s, shape = tensor<int32, [4]>([1, " + S(HQ) + ", " + S(R) + ", " + S(T) + "]))");
    line("tensor<fp16, [1, 1, " + S(R) + ", " + S(T) + "]> m4 = reshape(x = mt, shape = tensor<int32, [4]>([1, 1, " + S(R) + ", " + S(T) + "]))");
    line("tensor<fp16, [1, " + S(HQ) + ", " + S(R) + ", " + S(T) + "]> sm4 = add(x = s4, y = m4)");
    line(t3(1, HQ * R, T) + " sm = reshape(x = sm4, shape = tensor<int32, [3]>([1, " + S(HQ * R) + ", " + S(T) + "]))");
    line(t3(1, HQ * R, T) + " p = softmax(x = sm, axis = int32(-1))");
    line(t3(1, HQ * R, D) + " oo = matmul(transpose_x = bool(false), transpose_y = bool(false), x = p, y = v3)");
    line("tensor<fp16, " + dims(HQ * R, D) + "> o4 = reshape(x = oo, shape = tensor<int32, [4]>([1, 1, " + S(HQ * R) + ", " + S(D) + "]))");
    line(btype(t->o, HQ * R) + " out = tensor_to_tensor_buffer<ios17>(input = o4, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" + strides_of(t->o, HQ * R) + "))");
    const std::string params = btype(t->k, T) + " k, " + btype(ms, R) + " mk, " + btype(t->q, HQ * R) + " q, " + btype(t->v, T) + " v";
    const std::string mil = "program(1.3)\n{\n    func main<ios18>(" + params + ") {\n" + B + "    } -> (out);\n}\n";
    NSString * dir = [NSTemporaryDirectory() stringByAppendingPathComponent:[NSString stringWithFormat:@"rem5-ane-attn-%d-%d-%zx", R, T, std::hash<std::string>{}(mil)]];
    [[NSFileManager defaultManager] createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil];
    [[NSData dataWithBytes:mil.data() length:mil.size()] writeToFile:[dir stringByAppendingPathComponent:@"model.mil"] atomically:YES];
    { std::vector<uint8_t> hdr(64, 0); uint32_t ver = 2; memcpy(&hdr[4], &ver, 4);
      [[NSData dataWithBytes:hdr.data() length:hdr.size()] writeToFile:[dir stringByAppendingPathComponent:@"weights.bin"] atomically:YES]; }
    NSString * key = [NSString stringWithFormat:@"rem5-attn-%zx", std::hash<std::string>{}(mil)];
    id model = [(id<ALAneModel>) NSClassFromString(@"_ANEModel") modelAtURL:[NSURL fileURLWithPath:dir isDirectory:YES] key:key];
    NSError * err = nil;
    if (!model || ![t->a->client compileModel:model options:@{@"kANEFModelType": @"kANEFModelMIL", @"kANEFNetPlistFilenameKey": @"model.mil"} qos:kQos error:&err] ||
        ![t->a->client loadModel:model options:@{} qos:kQos error:&err]) {
        fprintf(stderr, "rem5 ANE attn: program (T %d) failed: %s\n", T, err ? err.description.UTF8String : "no model");
        return nil;
    }
    NSDictionary * desc = [model modelAttributes][@"ANEFModelDescription"];
    *syms = desc[@"kANEFModelInputSymbolsArrayKey"];
    *proc = [desc[@"ANEFModelProcedures"] firstObject];
    return model;
}

ane_attn * ane_attn_create(ane_ffn * a, int n_layer, int D, int HQ) {
    if (!a || !a->ok) return nullptr;
    @autoreleasepool {
        auto * t = new ane_attn();
        t->a = a; t->D = D; t->HQ = HQ; t->n_layer = n_layer;
        t->Tmax = rem5_getenv("REM5_ANE_ATTN_TMAX") ? atoi(rem5_getenv("REM5_ANE_ATTN_TMAX")) : 8192;
        t->Tmax = t->Tmax / 1024 * 1024;
        t->q = make_surf(HQ * t->Rb, D, false); t->o = make_surf(HQ * t->Rb, D, false);
        t->k = make_surf(t->Tmax, D, false);    t->v = make_surf(t->Tmax, D, false);
        auto t0 = std::chrono::steady_clock::now();
        for (int T = 1024; T <= t->Tmax; T += 1024) {
            t->m.push_back(make_surf(t->Rb, T, false));
            NSArray * syms = nil; NSDictionary * proc = nil;
            id model = build_attn_program(t, T, &syms, &proc);
            if (!model) { delete t; return nullptr; }
            NSMutableArray * ins = [NSMutableArray array];
            for (NSString * sy in syms) {
                IOSurfaceRef r = [sy isEqualToString:@"q"] ? t->q.s : [sy isEqualToString:@"k"] ? t->k.s : [sy isEqualToString:@"v"] ? t->v.s : t->m.back().s;
                [ins addObject:[(id<ALAneSurface>) a->SurfObj objectWithIOSurface:r]];
            }
            id req = [(id<ALAneRequest>) a->Request requestWithInputs:ins inputIndices:proc[@"ANEFModelInputSymbolIndexArray"]
                        outputs:@[[(id<ALAneSurface>) a->SurfObj objectWithIOSurface:t->o.s]] outputIndices:proc[@"ANEFModelOutputSymbolIndexArray"]
                        weightsBuffer:nil perfStats:nil procedureIndex:@0 sharedEvents:nil transactionHandle:nil];
            t->models.push_back(model); t->reqs.push_back(req);
        }
        fprintf(stderr, "rem5 ANE attn: %zu programs (%d rows, KV up to %d) ready in %.1f s\n", t->models.size(), t->Rb, t->Tmax,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        if (rem5_getenv("REM5_ANE_DEBUG")) {
            static ane_attn * self = t;
            atexit([] { fprintf(stderr, "rem5 ANE attn: %lld evals, %.0f ms (%.2f ms each)\n", (long long) self->evals, self->ms, self->evals ? self->ms / self->evals : 0.0); });
        }
        return t;
    }
}

int  ane_attn_max_kv(const ane_attn * t)   { return t && t->ok ? t->Tmax : 0; }
int  ane_attn_max_rows(const ane_attn * t) { return t ? t->Rb : 0; }
bool ane_attn_metal_ready(const ane_attn * t) { return t && t->ok && t->a && t->a->metal; }

static NSString * const kAttnSrc = @"#include <metal_stdlib>\nusing namespace metal;\n"
    "struct qp { uint R; uint Rb; uint nb1; uint nb2; uint ds; };\n"
    "kernel void aq(device const char * s [[buffer(0)]], device char * d [[buffer(1)]], constant qp & p [[buffer(2)]], uint3 g [[thread_position_in_grid]]) {\n"
    "  if (g.y >= p.R || g.x >= 64) return;\n"
    "  ((device half4 *)(d + (g.z*p.Rb + g.y)*p.ds))[g.x] = half4(((device const float4 *)(s + g.z*p.nb1 + g.y*p.nb2))[g.x]); }\n"
    "struct kp { uint n; uint ss; uint ds; };\n"
    "kernel void akv(device const char * s [[buffer(0)]], device char * d [[buffer(1)]], constant kp & p [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {\n"
    "  if (g.y >= p.n || g.x >= 64) return;\n"
    "  ((device half4 *)(d + g.y*p.ds))[g.x] = ((device const half4 *)(s + g.y*p.ss))[g.x]; }\n"
    "struct mp { uint R; uint nkv; uint T; uint ss; uint ds; };\n"
    "kernel void am(device const char * s [[buffer(0)]], device char * d [[buffer(1)]], constant mp & p [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {\n"
    "  if (g.x >= p.T) return;\n"
    "  half x = 0.0h;\n"
    "  if (g.y < p.R) x = g.x < p.nkv ? max(((device const half *)(s + g.y*p.ss))[g.x], -30000.0h) : -30000.0h;\n"
    "  ((device half *)(d + g.y*p.ds))[g.x] = x; }\n"
    "struct op { uint R; uint Rb; uint ss; uint HQ; };\n"
    "kernel void ao(device const char * s [[buffer(0)]], device char * d [[buffer(1)]], constant op & p [[buffer(2)]], uint3 g [[thread_position_in_grid]]) {\n"
    "  if (g.y >= p.R || g.x >= 64) return;\n"
    "  ((device float4 *)(d + ((g.y*p.HQ + g.z)*256)*4))[g.x] = float4(((device const half4 *)(s + (g.z*p.Rb + g.y)*p.ss))[g.x]); }\n";

static bool attn_metal_objects(ane_attn * t, id<MTLDevice> dev) {
    if (t->dev) return t->dev == dev;
    @autoreleasepool {
        t->dev = dev;
        auto wrap = [&](const surf & x) { return [dev newBufferWithBytesNoCopy:IOSurfaceGetBaseAddress(x.s) length:IOSurfaceGetAllocSize(x.s) options:MTLResourceStorageModeShared deallocator:nil]; };
        t->qb = wrap(t->q); t->kb = wrap(t->k); t->vb = wrap(t->v); t->ob = wrap(t->o);
        for (const auto & x : t->m) t->mb.push_back(wrap(x));
        NSError * err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:kAttnSrc options:nil error:&err];
        if (!lib) { fprintf(stderr, "rem5 ANE attn: kernels failed (%s)\n", err ? err.description.UTF8String : "?"); t->ok = false; return false; }
        t->p_q  = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"aq"]  error:&err];
        t->p_kv = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"akv"] error:&err];
        t->p_m  = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"am"]  error:&err];
        t->p_o  = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"ao"]  error:&err];
        for (int i = 0; i < t->n_layer; i++) { t->ev_start.push_back([dev newSharedEvent]); t->ev_done.push_back([dev newSharedEvent]); }
        t->n_start.assign(t->n_layer, 0); t->n_join.assign(t->n_layer, 0);
        if (!t->a->listener) {   // the FFN's Metal objects may not exist yet
            if (!metal_objects(t->a, dev)) { t->ok = false; return false; }
        }
    }
    return t->p_q && t->p_kv && t->p_m && t->p_o;
}

void ane_attn_metal_start(ane_attn * t, int il, void * enc_obj_holder, const ane_attn_io & io,
                          void (*event)(void *, void *, uint64_t, bool), void * (*obj)(void *)) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>) obj(enc_obj_holder);
    GGML_ASSERT_APPL(attn_metal_objects(t, enc.device));
    GGML_ASSERT_APPL(io.n_tok <= t->Rb && io.n_kv <= t->Tmax);
    const int b = (io.n_kv + 1023) / 1024 - 1, T = (b + 1) * 1024;
    struct { uint32_t R, Rb, nb1, nb2, ds; } pq = { (uint32_t) io.n_tok, (uint32_t) t->Rb, (uint32_t) io.q_nb1, (uint32_t) io.q_nb2, t->q.stride };
    [enc setComputePipelineState:t->p_q];
    [enc setBuffer:(__bridge id<MTLBuffer>) io.q offset:io.qo atIndex:0]; [enc setBuffer:t->qb offset:0 atIndex:1]; [enc setBytes:&pq length:sizeof(pq) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(64, io.n_tok, t->HQ) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
    struct { uint32_t n, ss, ds; } pk = { (uint32_t) io.n_kv, (uint32_t) io.k_nb, t->k.stride }, pv = { (uint32_t) io.n_kv, (uint32_t) io.v_nb, t->v.stride };
    [enc setComputePipelineState:t->p_kv];
    [enc setBuffer:(__bridge id<MTLBuffer>) io.k offset:io.ko atIndex:0]; [enc setBuffer:t->kb offset:0 atIndex:1]; [enc setBytes:&pk length:sizeof(pk) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(64, io.n_kv, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
    [enc setBuffer:(__bridge id<MTLBuffer>) io.v offset:io.vo atIndex:0]; [enc setBuffer:t->vb offset:0 atIndex:1]; [enc setBytes:&pv length:sizeof(pv) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(64, io.n_kv, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
    struct { uint32_t R, nkv, T, ss, ds; } pm = { (uint32_t) io.n_tok, (uint32_t) io.n_kv, (uint32_t) T, (uint32_t) io.m_nb1, t->m[b].stride };
    [enc setComputePipelineState:t->p_m];
    [enc setBuffer:(__bridge id<MTLBuffer>) io.m offset:io.mo atIndex:0]; [enc setBuffer:t->mb[b] offset:0 atIndex:1]; [enc setBytes:&pm length:sizeof(pm) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(T, t->Rb, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    const uint64_t v = ++t->n_start[il];
    id<MTLSharedEvent> es = t->ev_start[il], ed = t->ev_done[il];
    id model = t->models[b], req = t->reqs[b], client = t->a->client;
    ane_attn * tt = t;
    [es notifyListener:t->a->listener atValue:v block:^(id<MTLSharedEvent> e, uint64_t value) {
        (void) e; (void) value;
        auto t0 = std::chrono::steady_clock::now();
        NSError * err = nil;
        static const bool skip = rem5_getenv("REM5_ANE_ATTN_SKIP") != nullptr;   // timing diagnosis only (wrong output)
        const BOOL ok = skip ? YES : [client evaluateWithModel:model options:@{} request:req qos:kQos error:&err];
        tt->ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        tt->evals++;
        if (!ok) { tt->ok = false; fprintf(stderr, "rem5 ANE attn: evaluate failed: %s\n", err.description.UTF8String); }
        ed.signaledValue = v;
    }];
    event(enc_obj_holder, (__bridge void *) es, v, false);
}

void ane_attn_metal_join(ane_attn * t, int il, void * enc_obj_holder, void * dst_buf, size_t dst_offs, int n_tok,
                         void (*event)(void *, void *, uint64_t, bool), void * (*obj)(void *)) {
    const uint64_t v = ++t->n_join[il];
    event(enc_obj_holder, (__bridge void *) t->ev_done[il], v, true);
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>) obj(enc_obj_holder);
    struct { uint32_t R, Rb, ss, HQ; } po = { (uint32_t) n_tok, (uint32_t) t->Rb, t->o.stride, (uint32_t) t->HQ };
    [enc setComputePipelineState:t->p_o];
    [enc setBuffer:t->ob offset:0 atIndex:0]; [enc setBuffer:(__bridge id<MTLBuffer>) dst_buf offset:dst_offs atIndex:1]; [enc setBytes:&po length:sizeof(po) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(64, n_tok, t->HQ) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
}

} // namespace appllama
