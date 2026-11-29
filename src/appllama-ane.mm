// appllama (M5): Neural Engine FFN slice. Own implementation through the private AppleNeuralEngine client (the service
// behind Core ML); splash's runtime/ane was read for the client's interface only.
#include "appllama-ane.h"

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <dlfcn.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <atomic>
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
#define GGML_ASSERT_APPL(x) do { if (!(x)) { fprintf(stderr, "appllama ANE: %s failed\n", #x); abort(); } } while (0)

static const unsigned kQos = 25;
static const int kBuckets[] = { 256, 512, 1024 };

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

struct layer_w { surf wg, wu, wd, sg, su, sd; bool set = false; };

struct program {
    id model = nil;
    int rows = 0;
    NSArray * symbols = nil;
    NSArray * in_idx = nil;
    NSArray * out_idx = nil;
};

struct ane_ffn {
    int n_embd = 0, n_ff = 0, C = 0, n_layer = 0;
    Class SurfObj = nil, Request = nil;
    id client = nil;
    std::vector<layer_w> layers;
    surf x, y;                       // [1024][n_embd] fp16, shared by every layer
    surf x2, y2;                     // a second set: the two halves of a batch in flight (APPLLAMA_HALVES)
    std::vector<program> progs;      // one per row bucket
    std::vector<std::vector<id>> requests;   // [bucket][layer]
    std::vector<std::vector<id>> requests2;  // the same on x2 / y2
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
        [NSString stringWithFormat:@"appllama-ane-ffn-%u-%u-%d-%zx", H, C, rows, std::hash<std::string>{}(mil)]];
    [[NSFileManager defaultManager] createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil];
    [[NSData dataWithBytes:mil.data() length:mil.size()] writeToFile:[dir stringByAppendingPathComponent:@"model.mil"] atomically:YES];
    std::vector<uint8_t> blob(128, 0); uint32_t ver = 2; memcpy(blob.data() + 4, &ver, 4);
    [[NSData dataWithBytes:blob.data() length:blob.size()] writeToFile:[dir stringByAppendingPathComponent:@"weights.bin"] atomically:YES];
    NSString * key = [NSString stringWithFormat:@"appllama-ffn-%zx", std::hash<std::string>{}(mil)];
    id model = [(id<ALAneModel>) NSClassFromString(@"_ANEModel") modelAtURL:[NSURL fileURLWithPath:dir isDirectory:YES] key:key];
    NSError * err = nil;
    if (!model || ![a->client compileModel:model options:@{@"kANEFModelType": @"kANEFModelMIL", @"kANEFNetPlistFilenameKey": @"model.mil"} qos:kQos error:&err] ||
        ![a->client loadModel:model options:@{} qos:kQos error:&err]) {
        fprintf(stderr, "appllama ANE: program for %d rows failed: %s\n", rows, err ? err.description.UTF8String : "no model");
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
        a->queue = dispatch_queue_create("appllama.ane", DISPATCH_QUEUE_SERIAL);
        a->done = dispatch_semaphore_create(0);
        return a;
    }
}

void ane_ffn_free(ane_ffn * a) { delete a; }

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

bool ane_ffn_set_layer(ane_ffn * a, int il, const float * gate, const float * up, const float * down) {
    layer_w & w = a->layers[il];
    const int H = a->n_embd, C = a->C;
    w.wg = make_surf(C, H, true); w.wu = make_surf(C, H, true); w.wd = make_surf(H, C, true);
    w.sg = make_surf(1, C, false); w.su = make_surf(1, C, false); w.sd = make_surf(1, H, false);
    std::vector<_Float16> sc;
    fill_i8(w.wg, gate, C, H, H, 0, sc); fill_scales(w.sg, sc);
    fill_i8(w.wu, up,   C, H, H, 0, sc); fill_scales(w.su, sc);
    fill_i8(w.wd, down, H, C, C, 0, sc); fill_scales(w.sd, sc);
    w.set = true;
    return true;
}

bool ane_ffn_ready(const ane_ffn * a) {
    if (!a) return false;
    auto * m = const_cast<ane_ffn *>(a);
    if (!m->progs.empty()) return m->ok;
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
    id model = a->progs[b].model; id req = a->requests[b][il]; id client = a->client;
    dispatch_async(a->queue, ^{
        auto t0 = std::chrono::steady_clock::now();
        NSError * err = nil;
        const BOOL ok = [client evaluateWithModel:model options:@{} request:req qos:kQos error:&err];
        a->ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        a->evals++;
        if (!ok) { a->failures++; a->ok = false; fprintf(stderr, "appllama ANE: evaluate failed: %s\n", err.description.UTF8String); }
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
    if (!reg && getenv("APPLLAMA_ANE_DEBUG")) {
        reg = true;
        static ane_ffn * self = a;
        atexit([] { fprintf(stderr, "appllama ANE: %lld evals, ANE %.0f ms, x in %.0f ms, wait %.0f ms, y out %.0f ms\n",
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
        if (!a->xb || !a->yb || !lib) { fprintf(stderr, "appllama ANE: GPU path unavailable (%s)\n", err ? err.description.UTF8String : "buffers"); a->ok = false; return false; }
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
    if (getenv("APPLLAMA_ANE_DEBUG")) {
        static ane_ffn * self = a;
        atexit([] { fprintf(stderr, "appllama ANE (GPU-driven): %lld evals, ANE %.0f ms (%.2f ms each)\n",
                            (long long) self->evals, self->ms, self->evals ? self->ms / self->evals : 0.0); });
    }
    if (getenv("APPLLAMA_ANE_GPU") && atoi(getenv("APPLLAMA_ANE_GPU")) == 0) return false;
    a->metal = true;
    fprintf(stderr, "appllama ANE: GPU-driven start/join (shared events, no CPU sync)\n");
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
    static const int same = getenv("APPLLAMA_ANE_SAMELAYER") ? atoi(getenv("APPLLAMA_ANE_SAMELAYER")) : -1;
    id model = a->progs[bucket_of(rows)].model; id req = (slot ? a->requests2 : a->requests)[bucket_of(rows)][same >= 0 ? same : il]; id client = a->client;
    static const bool trace = getenv("APPLLAMA_ANE_TRACE") != nullptr;
    if (trace) fprintf(stderr, "ane start encode il=%d v=%llu rows=%d\n", il, (unsigned long long) v, rows);
    [es notifyListener:a->listener atValue:v block:^(id<MTLSharedEvent> e, uint64_t value) {
        (void) e; (void) value;
        if (trace) fprintf(stderr, "ane listener il=%d v=%llu\n", il, (unsigned long long) v);
        auto t0 = std::chrono::steady_clock::now();
        NSError * err = nil;
        const BOOL ok = [client evaluateWithModel:model options:@{} request:req qos:kQos error:&err];
        a->ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        a->evals++;
        if (!ok) { a->failures++; a->ok = false; fprintf(stderr, "appllama ANE: evaluate failed: %s\n", err.description.UTF8String); }
        ed.signaledValue = v;   // also on failure, so the GPU does not wait forever (the run aborts on a->ok)
    }];
    event(enc_obj_holder, (__bridge void *) es, v, false);
}

void ane_ffn_metal_join(ane_ffn * a, int il, int slot, void * enc_obj_holder, void * dst_buf, size_t dst_offs, int rows, int64_t dst_row_bytes,
                        void (*event)(void *, void *, uint64_t, bool), void * (*obj)(void *)) {
    const uint64_t v = ++a->n_join[il];
    if (getenv("APPLLAMA_ANE_TRACE")) fprintf(stderr, "ane join encode il=%d v=%llu\n", il, (unsigned long long) v);
    event(enc_obj_holder, (__bridge void *) a->ev_done[il], v, true);
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>) obj(enc_obj_holder);
    encode_conv(enc, a->p_out, slot ? a->yb2 : a->yb, 0, (__bridge id<MTLBuffer>) dst_buf, dst_offs, a->n_embd, rows, a->y.stride, (uint32_t) dst_row_bytes);
}

bool ane_ffn_has_layer(const ane_ffn * a, int il) { return a && il < (int) a->layers.size() && a->layers[il].set; }

void ane_ffn_stats(const ane_ffn * a, int64_t * evals, double * ms, int64_t * failures) {
    if (evals) *evals = a ? a->evals : 0; if (ms) *ms = a ? a->ms : 0; if (failures) *failures = a ? a->failures : 0;
}

} // namespace appllama
