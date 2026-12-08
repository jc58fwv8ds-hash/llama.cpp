// A long-lived GPU warmer: each stdin line "N" keeps the GPU busy with tiny spin kernels for N ms, then prints "done".
import Metal
import Foundation
let device = MTLCreateSystemDefaultDevice()!
let src = """
#include <metal_stdlib>
using namespace metal;
kernel void spin(device float *out [[buffer(0)]], constant uint &iters [[buffer(1)]], uint id [[thread_position_in_grid]]) {
    float a = float(id) * 1e-6f, b = 1.0001f;
    for (uint i = 0; i < iters; i++) { a = fma(a, b, 1e-7f); }
    if (a == 12345.0f) out[id] = a;
}
"""
let lib = try! device.makeLibrary(source: src, options: nil)
let pipe = try! device.makeComputePipelineState(function: lib.makeFunction(name: "spin")!)
let queue = device.makeCommandQueue()!
let out = device.makeBuffer(length: 4 * 1024, options: .storageModeShared)!
var iters: UInt32 = UInt32(ProcessInfo.processInfo.environment["WARM_ITERS"] ?? "20000")!
let threads = Int(ProcessInfo.processInfo.environment["WARM_THREADS"] ?? "1024")!
func spinOnce() -> MTLCommandBuffer {
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pipe)
    enc.setBuffer(out, offset: 0, index: 0)
    enc.setBytes(&iters, length: 4, index: 1)
    enc.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    enc.endEncoding(); cb.commit(); return cb
}
// one timing line at start: how long one spin takes on a warm GPU
for _ in 0..<20 { spinOnce().waitUntilCompleted() }
let t0 = Date(); spinOnce().waitUntilCompleted()
print("ready spin_ms \(String(format: "%.3f", Date().timeIntervalSince(t0) * 1000))"); fflush(stdout)
while let line = readLine() {
    let ms = Double(line) ?? 0
    let end = Date().addingTimeInterval(ms / 1000)
    var last: MTLCommandBuffer? = nil
    while Date() < end { last = spinOnce(); last!.waitUntilCompleted() }
    print("done"); fflush(stdout)
}
