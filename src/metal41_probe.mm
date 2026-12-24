// Phase-0 Metal 4.1 capability + throughput probe (Apple M5 Pro).
// Run through bench_daemon probe suite so the single-GPU FIFO owns the GPU.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct P { int M, N, K; };
struct Q { int M, N, K, ng; };

static std::string nsstr(NSString* s) { return s ? std::string([s UTF8String]) : std::string(); }
static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static id<MTLLibrary> compile_lib(id<MTLDevice> dev, const std::string& src, MTLLanguageVersion ver,
                                  std::string& err, double& comp_ms) {
    @autoreleasepool {
        MTLCompileOptions* o = [MTLCompileOptions new];
        o.languageVersion = ver;
        o.mathMode = MTLMathModeFast;
        NSError* e = nil;
        double t0 = now_ms();
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:o error:&e];
        comp_ms = now_ms() - t0;
        if (!lib) { err = e ? nsstr([e localizedDescription]) : "compile failed"; return nil; }
        return lib;
    }
}

static void print_pso_props(const char* name, id<MTLComputePipelineState> ps) {
    if (!ps) return;
    std::printf("PSO_PROPS %-28s maxThreadsPerTG=%lu threadExecWidth=%lu staticTGMem=%lu\n",
                name, (unsigned long)[ps maxTotalThreadsPerThreadgroup],
                (unsigned long)[ps threadExecutionWidth], (unsigned long)[ps staticThreadgroupMemoryLength]);
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name, std::string& err) {
    @autoreleasepool {
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) { err = std::string("missing function ") + name; return nil; }
        NSError* e = nil;
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&e];
        if (!p) { err = e ? nsstr([e localizedDescription]) : "PSO error"; return nil; }
        return p;
    }
}

static id<MTLBuffer> mk_buf(id<MTLDevice> dev, size_t n, uint8_t fill = 0) {
    id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(n, 128) options:MTLResourceStorageModeShared];
    if (fill) std::memset(b.contents, fill, std::min<size_t>(n, (size_t)b.length));
    return b;
}

template <typename F>
static double bench_ms(id<MTLCommandQueue> q, F&& setup, int warm = 2, int reps = 7) {
    for (int i = 0; i < warm; ++i) @autoreleasepool {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        setup(e);
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
    }
    std::vector<double> v;
    for (int i = 0; i < reps; ++i) @autoreleasepool {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        setup(e);
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        v.push_back(([cb GPUEndTime] - [cb GPUStartTime]) * 1e3);
    }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// ---------------------------------------------------------------------------
// Source group 1: int2 semantics, sub-byte alignment, feature compile tests
// ---------------------------------------------------------------------------
static const char* kSemSrc = R"METAL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
struct P { int M, N, K; };

kernel void int2_half_sem(device half* X, device uchar* W, device half* Y,
    constant P& p, uint2 tg [[threadgroup_position_in_grid]]) {
    auto tA = tensor<device half, dextents<int32_t,2>, tensor_inline>(X, dextents<int32_t,2>(p.K, p.M));
    auto tB = tensor<device metal::int2b_format, dextents<int32_t,2>, tensor_inline>(
        W, dextents<int32_t,2>(p.K, p.N), metal::array<int32_t,2>{1, p.K});
    auto tY = tensor<device half, dextents<int32_t,2>, tensor_inline>(Y, dextents<int32_t,2>(p.N, p.M));
    constexpr auto desc = matmul2d_descriptor(32, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    int m0 = int(tg.y * 32), n0 = int(tg.x * 64);
    auto mA0 = tA.slice(0, m0);
    auto mB0 = tB.slice(0, n0);
    auto mY = tY.slice(n0, m0);
    auto acc = op.get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;
    for (int k0 = 0; k0 < p.K; k0 += 128) {
        auto mA = tA.slice(k0, m0);
        auto mB = tB.slice(k0, n0);
        op.run(mA, mB, acc);
    }
    auto out_h = op.get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < out_h.get_capacity(); ++i) if (out_h.is_valid_element(i)) out_h[i] = half(acc[i]);
    out_h.store(mY);
}

kernel void int2_i8_sem(device uchar* X, device uchar* W, device int* Y,
    constant P& p, uint2 tg [[threadgroup_position_in_grid]]) {
    auto tA = tensor<device int8_t, dextents<int32_t,2>, tensor_inline>(
        reinterpret_cast<device int8_t*>(X), dextents<int32_t,2>(p.K, p.M));
    auto tB = tensor<device metal::int2b_format, dextents<int32_t,2>, tensor_inline>(
        W, dextents<int32_t,2>(p.K, p.N), metal::array<int32_t,2>{1, p.K});
    auto tY = tensor<device int32_t, dextents<int32_t,2>, tensor_inline>(Y, dextents<int32_t,2>(p.N, p.M));
    constexpr auto desc = matmul2d_descriptor(32, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    int m0 = int(tg.y * 32), n0 = int(tg.x * 64);
    auto mA0 = tA.slice(0, m0);
    auto mB0 = tB.slice(0, n0);
    auto mY = tY.slice(n0, m0);
    auto acc = op.get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), int32_t>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0;
    for (int k0 = 0; k0 < p.K; k0 += 128) {
        auto mA = tA.slice(k0, m0);
        auto mB = tB.slice(k0, n0);
        op.run(mA, mB, acc);
    }
    acc.store(mY);
}
)METAL";

static const char* kSemStaticBadSrc = R"METAL(
#include <metal_stdlib>
#include <metal_tensor>
using namespace metal;
kernel void bad_int2_static(device uchar* W, device half* Y) {
    auto tB = tensor<device metal::int2b_format, extents<int32_t, 256, 64>, tensor_inline>(
        W, extents<int32_t, 256, 64>());
    (void)tB;
}
)METAL";

static const char* kSemStaticGoodSrc = R"METAL(
#include <metal_stdlib>
#include <metal_tensor>
using namespace metal;
kernel void ok_int2_static(device uchar* W, device half* Y) {
    auto tB = tensor<device metal::int2b_format, extents<int32_t, 512, 64>, tensor_inline>(
        W, extents<int32_t, 512, 64>());
    (void)tB;
}
)METAL";

// ---------------------------------------------------------------------------
// Source group 2: raw matmul2d throughput (per-channel, device tensors)
// ---------------------------------------------------------------------------
static const char* kRawSrc = R"METAL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
struct P { int M, N, K; };

template <typename RightT, typename WPtr, int BM, int BN, int NSG>
inline void gemm_i8xR(device const int8_t* X, WPtr W, device const half* SX, device const half* SW,
                      device half* Y, constant P& p, uint2 tgid) {
    int m0 = int(tgid.y * uint(BM)), n0 = int(tgid.x * uint(BN));
    if (m0 >= p.M || n0 >= p.N) return;
    auto tA = tensor<device int8_t, dextents<int32_t,2>, tensor_inline>(
        const_cast<device int8_t*>(X), dextents<int32_t,2>(p.K, p.M));
    auto tB = tensor<device RightT, dextents<int32_t,2>, tensor_inline>(
        W, dextents<int32_t,2>(p.K, p.N), metal::array<int32_t,2>{1, p.K});
    auto tY = tensor<device half, dextents<int32_t,2>, tensor_inline>(Y, dextents<int32_t,2>(p.N, p.M));
    constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto mY = tY.slice(n0, m0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0;
    op.run(mA, mB, acc);
    auto out_h = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < out_h.get_capacity(); ++i) {
        if (out_h.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            out_h[i] = half(float(acc[i]) * float(SX[idx[1]]) * float(SW[idx[0]]));
        }
    }
    out_h.store(mY);
}

template <typename RightT, typename WPtr, int BM, int BN, int NSG>
inline void gemm_f16xR(device const half* X, WPtr W, device const half* SW,
                       device half* Y, constant P& p, uint2 tgid) {
    int m0 = int(tgid.y * uint(BM)), n0 = int(tgid.x * uint(BN));
    if (m0 >= p.M || n0 >= p.N) return;
    auto tA = tensor<device half, dextents<int32_t,2>, tensor_inline>(
        const_cast<device half*>(X), dextents<int32_t,2>(p.K, p.M));
    auto tB = tensor<device RightT, dextents<int32_t,2>, tensor_inline>(
        W, dextents<int32_t,2>(p.K, p.N), metal::array<int32_t,2>{1, p.K});
    auto tY = tensor<device half, dextents<int32_t,2>, tensor_inline>(Y, dextents<int32_t,2>(p.N, p.M));
    constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto mY = tY.slice(n0, m0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;
    op.run(mA, mB, acc);
    auto out_h = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < out_h.get_capacity(); ++i) {
        if (out_h.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            out_h[i] = half(acc[i] * float(SW[idx[0]]));
        }
    }
    out_h.store(mY);
}

#define DEF_W8A8(NAME, BM, BN, NSG) \
kernel void NAME(device const int8_t* X [[buffer(0)]], device int8_t* W [[buffer(1)]], \
    device const half* SX [[buffer(2)]], device const half* SW [[buffer(3)]], device half* Y [[buffer(4)]], \
    constant P& p [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]]) { \
    gemm_i8xR<int8_t, device int8_t*, BM, BN, NSG>(X, W, SX, SW, Y, p, tg); }
#define DEF_W2A8(NAME, BM, BN, NSG) \
kernel void NAME(device const int8_t* X [[buffer(0)]], device uchar* W [[buffer(1)]], \
    device const half* SX [[buffer(2)]], device const half* SW [[buffer(3)]], device half* Y [[buffer(4)]], \
    constant P& p [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]]) { \
    gemm_i8xR<metal::int2b_format, device uchar*, BM, BN, NSG>(X, W, SX, SW, Y, p, tg); }
#define DEF_W4A8(NAME, BM, BN, NSG) \
kernel void NAME(device const int8_t* X [[buffer(0)]], device uchar* W [[buffer(1)]], \
    device const half* SX [[buffer(2)]], device const half* SW [[buffer(3)]], device half* Y [[buffer(4)]], \
    constant P& p [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]]) { \
    gemm_i8xR<metal::int4b_format, device uchar*, BM, BN, NSG>(X, W, SX, SW, Y, p, tg); }
#define DEF_F16W(NAME, RT, PT, BM, BN, NSG) \
kernel void NAME(device const half* X [[buffer(0)]], device PT* W [[buffer(1)]], \
    device const half* SW [[buffer(2)]], device half* Y [[buffer(3)]], \
    constant P& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]]) { \
    gemm_f16xR<RT, device PT*, BM, BN, NSG>(X, W, SW, Y, p, tg); }

DEF_W8A8(w8a8_bm64_bn128, 64, 128, 4)
DEF_W8A8(w8a8_bm128_bn64, 128, 64, 4)
DEF_W4A8(w4a8_bm64_bn64, 64, 64, 4)
DEF_W2A8(w2a8_bm64_bn64, 64, 64, 4)
DEF_W2A8(w2a8_bm64_bn128, 64, 128, 4)
DEF_F16W(f16_w2_bm64_bn64, metal::int2b_format, uchar, 64, 64, 4)
DEF_F16W(f16_w4_bm64_bn64, metal::int4b_format, uchar, 64, 64, 4)
DEF_F16W(f16_fp4_bm64_bn64, metal::metal_fp4_e2m1_format, uchar, 64, 64, 4)
DEF_F16W(f16_fp8_bm64_bn64, metal::metal_fp8_e4m3_format, uchar, 64, 64, 4)
DEF_F16W(f16_f16_bm64_bn64, half, half, 64, 64, 4)

kernel void fp8_fp8_bm64_bn64(device const uchar* X [[buffer(0)]], device uchar* W [[buffer(1)]],
    device const half* SW [[buffer(2)]], device half* Y [[buffer(3)]], constant P& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
    int m0 = int(tgid.y * 64u), n0 = int(tgid.x * 64u);
    if (m0 >= p.M || n0 >= p.N) return;
    auto tA = tensor<device metal::metal_fp8_e4m3_format, dextents<int32_t,2>, tensor_inline>(
        const_cast<device uchar*>(X), dextents<int32_t,2>(p.K, p.M));
    auto tB = tensor<device metal::metal_fp8_e4m3_format, dextents<int32_t,2>, tensor_inline>(
        W, dextents<int32_t,2>(p.K, p.N), metal::array<int32_t,2>{1, p.K});
    auto tY = tensor<device half, dextents<int32_t,2>, tensor_inline>(Y, dextents<int32_t,2>(p.N, p.M));
    constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, m0); auto mB = tB.slice(0, n0); auto mY = tY.slice(n0, m0);
    auto acc = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;
    op.run(mA, mB, acc);
    auto out_h = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < out_h.get_capacity(); ++i) {
        if (out_h.is_valid_element(i)) { auto idx = acc.get_multidimensional_index(i); out_h[i] = half(acc[i] * float(SW[idx[0]])); }
    }
    out_h.store(mY);
}
)METAL";

// ---------------------------------------------------------------------------
// Source group 3: static-extents + BK tile sweep (int8 x int8 device tensors)
// ---------------------------------------------------------------------------
static const char* kTileSrc = R"METAL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
struct P { int M, N, K; };

template <int BM, int BN, int BK, int NSG>
inline void gemm_tile_static(device const int8_t* X, device const int8_t* W, device const half* SX,
                      device const half* SW, device half* Y, constant P& p, uint2 tgid) {
    int m0 = int(tgid.y * uint(BM)), n0 = int(tgid.x * uint(BN));
    if (m0 >= p.M || n0 >= p.N) return;
    auto tA = tensor<device int8_t, dextents<int32_t,2>, tensor_inline>(
        const_cast<device int8_t*>(X), dextents<int32_t,2>(p.K, p.M));
    auto tB = tensor<device int8_t, dextents<int32_t,2>, tensor_inline>(
        const_cast<device int8_t*>(W), dextents<int32_t,2>(p.K, p.N), metal::array<int32_t,2>{1, p.K});
    auto tY = tensor<device half, dextents<int32_t,2>, tensor_inline>(Y, dextents<int32_t,2>(p.N, p.M));
    constexpr int KB = (BK == 0) ? static_cast<int>(dynamic_extent) : BK;
    constexpr auto desc = matmul2d_descriptor(BM, BN, KB, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto mA = tA.slice<dynamic_extent, BM>(0, m0);
    auto mB = tB.slice<dynamic_extent, BN>(0, n0);
    auto mY = tY.slice(n0, m0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0;
    if constexpr (BK == 0) {
        op.run(mA, mB, acc);
    } else {
        for (int k0 = 0; k0 < p.K; k0 += BK) {
            auto a = tA.slice<BK, BM>(k0, m0);
            auto b = tB.slice<BK, BN>(k0, n0);
            op.run(a, b, acc);
        }
    }
    auto out_h = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < out_h.get_capacity(); ++i) {
        if (out_h.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            out_h[i] = half(float(acc[i]) * float(SX[idx[1]]) * float(SW[idx[0]]));
        }
    }
    out_h.store(mY);
}

template <int BM, int BN, int NSG>
inline void gemm_tile_dyn(device const int8_t* X, device const int8_t* W, device const half* SX,
                      device const half* SW, device half* Y, constant P& p, uint2 tgid) {
    int m0 = int(tgid.y * uint(BM)), n0 = int(tgid.x * uint(BN));
    if (m0 >= p.M || n0 >= p.N) return;
    auto tA = tensor<device int8_t, dextents<int32_t,2>, tensor_inline>(
        const_cast<device int8_t*>(X), dextents<int32_t,2>(p.K, p.M));
    auto tB = tensor<device int8_t, dextents<int32_t,2>, tensor_inline>(
        const_cast<device int8_t*>(W), dextents<int32_t,2>(p.K, p.N), metal::array<int32_t,2>{1, p.K});
    auto tY = tensor<device half, dextents<int32_t,2>, tensor_inline>(Y, dextents<int32_t,2>(p.N, p.M));
    constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto mY = tY.slice(n0, m0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0;
    op.run(mA, mB, acc);
    auto out_h = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < out_h.get_capacity(); ++i) {
        if (out_h.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            out_h[i] = half(float(acc[i]) * float(SX[idx[1]]) * float(SW[idx[0]]));
        }
    }
    out_h.store(mY);
}

#define DEF_TILE(NAME, BM, BN, BK, NSG) \
kernel void NAME(device const int8_t* X [[buffer(0)]], device const int8_t* W [[buffer(1)]], \
    device const half* SX [[buffer(2)]], device const half* SW [[buffer(3)]], device half* Y [[buffer(4)]], \
    constant P& p [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]]) { \
    gemm_tile_static<BM, BN, BK, NSG>(X, W, SX, SW, Y, p, tg); }
#define DEF_TILE_DYN(NAME, BM, BN, NSG) \
kernel void NAME(device const int8_t* X [[buffer(0)]], device const int8_t* W [[buffer(1)]], \
    device const half* SX [[buffer(2)]], device const half* SW [[buffer(3)]], device half* Y [[buffer(4)]], \
    constant P& p [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]]) { \
    gemm_tile_dyn<BM, BN, NSG>(X, W, SX, SW, Y, p, tg); }

DEF_TILE_DYN(t_bm64_bn128_dyn_def, 64, 128, 4)
DEF_TILE(t_bm64_bn128_dyn_sta, 64, 128, 0, 4)
DEF_TILE(t_bm64_bn128_bk128, 64, 128, 128, 4)
DEF_TILE(t_bm64_bn128_bk256, 64, 128, 256, 4)
DEF_TILE_DYN(t_bm128_bn64_dyn_def, 128, 64, 4)
DEF_TILE(t_bm128_bn64_dyn_sta, 128, 64, 0, 4)
DEF_TILE(t_bm128_bn64_bk128, 128, 64, 128, 4)
DEF_TILE(t_bm128_bn64_bk256, 128, 64, 256, 4)
DEF_TILE(t_bm64_bn64_bk128, 64, 64, 128, 4)
DEF_TILE(t_bm128_bn128_bk128, 128, 128, 128, 4)
)METAL";

// ---------------------------------------------------------------------------
// Source group 4: E8M0 block-32 scale planes (left X and/or right W)
// ---------------------------------------------------------------------------
static const char* kScaleSrc = R"METAL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
struct P { int M, N, K; };
using scl_tag = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;
using scl_plane = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;

kernel void w8a8_blk32_right(device const int8_t* X [[buffer(0)]], device int8_t* W [[buffer(1)]],
    device const half* SX [[buffer(2)]], device const uchar* SW [[buffer(3)]], device half* Y [[buffer(4)]],
    constant P& p [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    int m0 = int(tgid.y * 64u), n0 = int(tgid.x * 64u);
    if (m0 >= p.M || n0 >= p.N) return;
    auto tA = tensor<device int8_t, dextents<int32_t,2>, tensor_inline>(
        const_cast<device int8_t*>(X), dextents<int32_t,2>(p.K, p.M));
    auto tB = tensor<device int8_t, dextents<int32_t,2>, tensor_inline, scl_tag>(
        W, dextents<int32_t,2>(p.K, p.N),
        metal::array<int32_t,2>{1, p.K},
        scl_plane(const_cast<device uchar*>(SW)));
    auto tY = tensor<device half, dextents<int32_t,2>, tensor_inline>(Y, dextents<int32_t,2>(p.N, p.M));
    constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, m0); auto mB = tB.slice(0, n0); auto mY = tY.slice(n0, m0);
    auto acc = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = half(0);
    op.run(mA, mB, acc);
    auto out_h = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < out_h.get_capacity(); ++i) {
        if (out_h.is_valid_element(i)) { auto idx = acc.get_multidimensional_index(i); out_h[i] = half(float(acc[i]) * float(SX[idx[1]])); }
    }
    out_h.store(mY);
}

kernel void w8a8_blk32_left(device const int8_t* X [[buffer(0)]], device uchar* SXblk [[buffer(1)]],
    device const half* SX [[buffer(2)]], device int8_t* W [[buffer(3)]], device const half* SW [[buffer(4)]],
    device half* Y [[buffer(5)]], constant P& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    int m0 = int(tgid.y * 64u), n0 = int(tgid.x * 64u);
    if (m0 >= p.M || n0 >= p.N) return;
    auto tA = tensor<device int8_t, dextents<int32_t,2>, tensor_inline, scl_tag>(
        const_cast<device int8_t*>(X), dextents<int32_t,2>(p.K, p.M),
        scl_plane(const_cast<device uchar*>(SXblk)));
    auto tB = tensor<device int8_t, dextents<int32_t,2>, tensor_inline>(
        W, dextents<int32_t,2>(p.K, p.N), metal::array<int32_t,2>{1, p.K});
    auto tY = tensor<device half, dextents<int32_t,2>, tensor_inline>(Y, dextents<int32_t,2>(p.N, p.M));
    constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, m0); auto mB = tB.slice(0, n0); auto mY = tY.slice(n0, m0);
    auto acc = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = half(0);
    op.run(mA, mB, acc);
    auto out_h = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < out_h.get_capacity(); ++i) {
        if (out_h.is_valid_element(i)) { auto idx = acc.get_multidimensional_index(i); out_h[i] = half(float(acc[i]) * float(SW[idx[0]])); }
    }
    out_h.store(mY);
}
)METAL";

// ---------------------------------------------------------------------------
// Source group 5: cooperative-tensor left input (single SIMD group)
// ---------------------------------------------------------------------------
static const char* kCoop1Src = R"METAL(
#include <metal_stdlib>
#include <metal_tensor>
#include <metal_cooperative_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
struct P { int M, N, K; };

kernel void chain_half_1sg(device const half* X [[buffer(0)]], device const half* W1 [[buffer(1)]],
    device const half* W2 [[buffer(2)]], device half* Y [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]]) {
    constexpr int K = 128, H = 64, N = 64;
    constexpr auto desc1 = matmul2d_descriptor(32, H, K, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc2 = matmul2d_descriptor(32, N, H, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc1, execution_simdgroup> op1;
    matmul2d<desc2, execution_simdgroup> op2;
    auto x = op1.get_left_input_cooperative_tensor<half, half, half>();
    for (uint16_t i = 0; i < x.get_capacity(); ++i) {
        if (x.is_valid_element(i)) {
            auto idx = x.get_multidimensional_index(i);
            int pixel = int(tgid * 32u) + int(idx[1]);
            x[i] = X[ulong(pixel) * K + uint(idx[0])];
        }
    }
    auto tW1 = tensor<device half, extents<int32_t, K, H>, tensor_inline>(const_cast<device half*>(W1), extents<int32_t, K, H>());
    auto tW2 = tensor<device half, extents<int32_t, H, N>, tensor_inline>(const_cast<device half*>(W2), extents<int32_t, H, N>());
    auto h = op1.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(x)>, decltype(tW1), half>();
    op1.run(x, tW1, h);
    auto h2 = op2.get_left_input_cooperative_tensor<half, half, half>(h);
    auto y = op2.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(h2)>, decltype(tW2), half>();
    op2.run(h2, tW2, y);
    for (uint16_t i = 0; i < y.get_capacity(); ++i) {
        if (y.is_valid_element(i)) {
            auto idx = y.get_multidimensional_index(i);
            int pixel = int(tgid * 32u) + int(idx[1]);
            Y[ulong(pixel) * N + uint(idx[0])] = y[i];
        }
    }
}

kernel void half_single_1sg(device const half* X [[buffer(0)]], device const half* W [[buffer(1)]],
    device half* Y [[buffer(2)]], constant P& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    int m0 = int(tgid.y * 32u), n0 = int(tgid.x * 64u);
    if (m0 >= p.M || n0 >= p.N) return;
    auto tA = tensor<device half, dextents<int32_t,2>, tensor_inline>(
        const_cast<device half*>(X), dextents<int32_t,2>(p.K, p.M));
    auto tB = tensor<device half, dextents<int32_t,2>, tensor_inline>(
        const_cast<device half*>(W), dextents<int32_t,2>(p.K, p.N), metal::array<int32_t,2>{1, p.K});
    auto tY = tensor<device half, dextents<int32_t,2>, tensor_inline>(Y, dextents<int32_t,2>(p.N, p.M));
    constexpr auto desc = matmul2d_descriptor(32, 64, static_cast<int>(dynamic_extent), false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto mA = tA.slice(0, m0); auto mB = tB.slice(0, n0); auto mY = tY.slice(n0, m0);
    auto acc = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;
    op.run(mA, mB, acc);
    auto out_h = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < out_h.get_capacity(); ++i) if (out_h.is_valid_element(i)) out_h[i] = half(acc[i]);
    out_h.store(mY);
}
)METAL";

static const char* kCoop4Src = R"METAL(
#include <metal_stdlib>
#include <metal_tensor>
#include <metal_cooperative_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
kernel void chain_half_4sg(device const half* X [[buffer(0)]], device const half* W1 [[buffer(1)]],
    device const half* W2 [[buffer(2)]], device half* Y [[buffer(3)]], uint tgid [[threadgroup_position_in_grid]]) {
    constexpr int K = 128, H = 64, N = 64;
    constexpr auto desc1 = matmul2d_descriptor(32, H, K, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc1, execution_simdgroups<4>> op1;
    auto x = op1.get_left_input_cooperative_tensor<half, half, half>();
    (void)W1; (void)W2; (void)Y; (void)x; (void)K; (void)H; (void)N;
}
)METAL";

static const char* kOtfSrc = R"METAL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
struct Q { int M, N, K, ng; };

kernel void q35_int8row_mpp_bm128_bn64(device const int8_t* Xq [[buffer(0)]], device const half* SX [[buffer(1)]],
    device const float* SMA [[buffer(2)]], device const uint4* W [[buffer(3)]], device const half* S [[buffer(4)]],
    device half* Y [[buffer(5)]], constant Q& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]], uint2 tgid [[threadgroup_position_in_grid]]) {
    const int BM = 128, BN = 64, BK = 256;
    const int m0 = int(tgid.y * uint(BM));
    const int n0 = int(tgid.x * uint(BN));
    if (m0 >= p.M || n0 >= p.N) return;
    threadgroup int8_t B_tg[64 * 256];
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(Xq), dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(
        B_tg, dextents<int32_t, 2>(BK, BN));
    auto tY = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        Y, dextents<int32_t, 2>(p.N, p.M));
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA0 = tA.slice(0, m0);
    auto mY  = tY.slice(n0, m0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), int32_t>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0;
    const uint ng = p.ng;
    const uint ntiles = ng >> 1;
    const uint row = tid >> 1, q = tid & 1u;
    const uint g_row = uint(n0) + row;
    const bool valid_row = (g_row < uint(p.N));
    const float sma_row = valid_row ? fmax(float(SMA[g_row]), 1e-30f) : 1.0f;
    const float inv_sma = 1.0f / sma_row;
    const device uint* W32 = reinterpret_cast<const device uint*>(W);
    threadgroup uint* dst = reinterpret_cast<threadgroup uint*>(B_tg + row * uint(BK) + q * 128u);
    for (uint t = 0u; t < ntiles; ++t) {
        const uint g = t * 2u + q;
        if (valid_row) {
            const int f = int(clamp(rint(float(S[ulong(g_row) * ng + g]) * inv_sma), 0.0f, 127.0f));
            const char4 fc = char4(int8_t(f));
            const device uint* rw = W32 + (ulong(g_row) * ng + g) * 8u;
            #pragma clang loop unroll(full)
            for (uint w = 0u; w < 8u; ++w) {
                const uint u = rw[w];
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    const char4 c = as_type<char4>(as_type<uchar4>((u >> (2u * j)) & 0x03030303u)) - char4(1);
                    dst[w * 4u + j] = as_type<uint>(c * fc);
                }
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint w = 0u; w < 32u; ++w) dst[w] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice(int(t * uint(BK)), m0);
        op.run(mA, tB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto out_h = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const uint gn = min(uint(n0) + uint(idx[0]), p.N - 1u);
            const uint gm = min(uint(m0) + uint(idx[1]), p.M - 1u);
            out_h[i] = half(float(acc[i]) * float(SX[gm]) * float(SMA[gn]));
        }
    }
    out_h.store(mY);
}
)METAL";

} // namespace

int main() { @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { std::printf("NO_DEVICE\n"); return 1; }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    std::printf("ENV device=%s macOS=%s unified=%d maxBuf=%.2fGB maxWorkingSet=%.2fGB\n",
        nsstr([dev name]).c_str(), nsstr([[NSProcessInfo processInfo] operatingSystemVersionString]).c_str(),
        (int)[dev hasUnifiedMemory], double([dev maxBufferLength]) / 1e9,
        double([dev recommendedMaxWorkingSetSize]) / 1e9);

    // ---- compile version probes
    {
        std::ifstream f("shaders/qwen35_mpp.metal"); std::stringstream ss; ss << f.rdbuf();
        std::string src = ss.str();
        for (int ver : {40, 41}) {
            std::string err; double cms = 0;
            MTLLanguageVersion lv = (ver == 41) ? MTLLanguageVersion4_1 : MTLLanguageVersion4_0;
            id<MTLLibrary> lib = (@available(macOS 27.0, *)) ? compile_lib(dev, src, lv, err, cms) :
                                                              (ver == 40 ? compile_lib(dev, src, MTLLanguageVersion4_0, err, cms) : nil);
            std::string pso_err; id<MTLComputePipelineState> pso = lib ? make_pso(dev, lib, "q35_int8row_mpp_bm128_bn64", pso_err) : nil;
            std::printf("COMPILE qwen35_mpp metal4.%d ok=%d ms=%.1f pso_ok=%d err=%s\n",
                        ver == 41 ? 1 : 0, lib != nil, cms, pso != nil, (err + pso_err).c_str());
        }
    }
    // ---- feature source groups compile status
    {
        struct G { const char* name; const char* src; };
        G groups[] = {
            {"semantics", kSemSrc}, {"raw_bench", kRawSrc}, {"tile_bench", kTileSrc},
            {"e8m0_scales", kScaleSrc}, {"coop_1sg", kCoop1Src}, {"otf_w8a8", kOtfSrc},
        };
        for (auto& g : groups) {
            std::string err; double cms = 0;
            id<MTLLibrary> lib = compile_lib(dev, g.src, MTLLanguageVersion4_1, err, cms);
            std::printf("COMPILE_GROUP %-12s ok=%d ms=%.1f err=%s\n", g.name, lib != nil, cms,
                        err.substr(0, 1600).c_str());
        }
        // expected-fail feature probes
        {
            std::string err; double cms = 0;
            id<MTLLibrary> lib = compile_lib(dev, kSemStaticBadSrc, MTLLanguageVersion4_1, err, cms);
            std::printf("PROBE int2_static_K256 compile_ok=%d (expected 0: 128B row-stride/alignment rule) err=%s\n",
                        lib != nil, err.substr(0, 300).c_str());
        }
        {
            std::string err; double cms = 0;
            id<MTLLibrary> lib = compile_lib(dev, kSemStaticGoodSrc, MTLLanguageVersion4_1, err, cms);
            std::printf("PROBE int2_static_K512 compile_ok=%d (expected 1) err=%s\n", lib != nil, err.substr(0, 300).c_str());
        }
        {
            std::string err; double cms = 0;
            id<MTLLibrary> lib = compile_lib(dev, kCoop4Src, MTLLanguageVersion4_1, err, cms);
            std::printf("PROBE coop_left_4sg compile_ok=%d (expected 0: cooperative input requires single SIMD group) err=%s\n",
                        lib != nil, err.substr(0, 300).c_str());
        }
    }
    // ---- MTLTensor descriptor validation (OS API, not shader)
    {
        auto test_tensor = [&](const char* name, int dimK, int dimN, int strideN,
                               MTLTensorDataType dt, bool use_strides, bool scales, int blockK) {
            @autoreleasepool {
                MTLTensorDescriptor* d = [MTLTensorDescriptor new];
                d.dataType = dt;
                NSInteger dims[2] = {(NSInteger)dimK, (NSInteger)dimN};
                d.dimensions = [[MTLTensorExtents alloc] initWithRank:2 values:dims];
                if (use_strides) {
                    NSInteger st[2] = {1, (NSInteger)strideN};
                    d.strides = [[MTLTensorExtents alloc] initWithRank:2 values:st];
                }
                d.usage = MTLTensorUsageCompute;
                if (scales) {
                    MTLTensorAuxiliaryPlaneDescriptor* ap = [MTLTensorAuxiliaryPlaneDescriptor new];
                    ap.dataType = MTLTensorDataTypeMetalFloat8UE8M0;
                    NSInteger bf[2] = {(NSInteger)blockK, 1};
                    ap.blockFactors = [[MTLTensorExtents alloc] initWithRank:2 values:bf];
                    MTLTensorAuxiliaryPlaneDescriptorMap* m = [MTLTensorAuxiliaryPlaneDescriptorMap new];
                    [m setDescriptor:ap forPlane:MTLTensorPlaneTypeScales];
                    d.auxiliaryPlanes = m;
                }
                NSError* e = nil;
                id<MTLTensor> t = [dev newTensorWithDescriptor:d error:&e];
                std::printf("TENSOR_API %-28s ok=%d err=%s\n", name, t != nil,
                            e ? nsstr([e localizedDescription]).substr(0, 160).c_str() : "");
            }
        };
        test_tensor("int2_K512_N64_nostride", 512, 64, 512, MTLTensorDataTypeInt2, false, false, 0);
        test_tensor("int2_K256_N64_nostride", 256, 64, 256, MTLTensorDataTypeInt2, false, false, 0);
        test_tensor("int2_K16_N64_nostride", 16, 64, 16, MTLTensorDataTypeInt2, false, false, 0);
        test_tensor("int2_K32_N64_nostride", 32, 64, 32, MTLTensorDataTypeInt2, false, false, 0);
        test_tensor("int2_K512_N64_withstride", 512, 64, 512, MTLTensorDataTypeInt2, true, false, 0);
        test_tensor("int2_K512_strideN576", 512, 64, 576, MTLTensorDataTypeInt2, true, false, 0);
        test_tensor("int8_K512_N64_scale32", 512, 64, 512, MTLTensorDataTypeInt8, false, true, 32);
        // multi-plane tensor creation via attachments (data + scales planes)
        {
            @autoreleasepool {
                MTLTensorDescriptor* d = [MTLTensorDescriptor new];
                d.dataType = MTLTensorDataTypeInt8;
                NSInteger dims[2] = {512, 64};
                d.dimensions = [[MTLTensorExtents alloc] initWithRank:2 values:dims];
                NSInteger st[2] = {1, 512};
                d.strides = [[MTLTensorExtents alloc] initWithRank:2 values:st];
                d.usage = MTLTensorUsageCompute;
                MTLTensorAuxiliaryPlaneDescriptor* ap = [MTLTensorAuxiliaryPlaneDescriptor new];
                ap.dataType = MTLTensorDataTypeMetalFloat8UE8M0;
                NSInteger bf[2] = {32, 1};
                ap.blockFactors = [[MTLTensorExtents alloc] initWithRank:2 values:bf];
                MTLTensorAuxiliaryPlaneDescriptorMap* m = [MTLTensorAuxiliaryPlaneDescriptorMap new];
                [m setDescriptor:ap forPlane:MTLTensorPlaneTypeScales];
                d.auxiliaryPlanes = m;
                id<MTLBuffer> bd = mk_buf(dev, 512 * 64, 1);
                id<MTLBuffer> bs = mk_buf(dev, 64 * 16, 127);
                MTLTensorBufferAttachments* at = [MTLTensorBufferAttachments new];
                [at setBuffer:bd offset:0 forPlane:MTLTensorPlaneTypeData];
                [at setBuffer:bs offset:0 forPlane:MTLTensorPlaneTypeScales];
                NSError* e = nil;
                id<MTLTensor> t = [dev newTensorWithDescriptor:d attachments:at error:&e];
                std::printf("TENSOR_API %-28s ok=%d err=%s\n", "multiaplane_int8_scale32", t != nil,
                            e ? nsstr([e localizedDescription]).substr(0, 160).c_str() : "");
            }
        }
    }

    // ---- int2 semantics
    {
        std::string err; double cms = 0;
        id<MTLLibrary> lib = compile_lib(dev, kSemSrc, MTLLanguageVersion4_1, err, cms);
        if (lib) {
            std::string e2; id<MTLComputePipelineState> p_half = make_pso(dev, lib, "int2_half_sem", e2);
            id<MTLComputePipelineState> p_i8 = make_pso(dev, lib, "int2_i8_sem", e2);
            const int M = 32, N = 64, K = 512;
            std::vector<_Float16> X(M * K, 1.0f);
            std::vector<_Float16> Y(M * N, 0.0f);
            std::vector<int> Yi(M * N, 0);
            std::vector<uint8_t> W(N * (K / 4), 0);
            for (int n = 0; n < N; ++n) {
                uint8_t code = uint8_t(n & 3);
                uint8_t byte = code | (code << 2) | (code << 4) | (code << 6);
                for (int b = 0; b < K / 4; ++b) W[n * (K / 4) + b] = byte;
            }
            id<MTLBuffer> bX = [dev newBufferWithBytes:X.data() length:X.size() * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bWh = [dev newBufferWithBytes:W.data() length:W.size() options:MTLResourceStorageModeShared];
            id<MTLBuffer> bY = [dev newBufferWithLength:Y.size() * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bYi = [dev newBufferWithLength:Yi.size() * 4 options:MTLResourceStorageModeShared];
            P p{M, N, K};
            auto disp = [&](id<MTLComputePipelineState> ps, id<MTLBuffer> bx, id<MTLBuffer> bw, id<MTLBuffer> by, bool i8) {
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    [e setComputePipelineState:ps];
                    [e setBuffer:bx offset:0 atIndex:0]; [e setBuffer:bw offset:0 atIndex:1]; [e setBuffer:by offset:0 atIndex:2];
                    [e setBytes:&p length:sizeof(p) atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake(N / 64, M / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    if (i8) std::printf("SEM_INT2 int8xint2_rc=%d first8=%d,%d,%d,%d,%d,%d,%d,%d expected codes0..3=[0,512,-1024,-512] repeating\n",
                        [cb status] == MTLCommandBufferStatusCompleted,
                        ((int*)by.contents)[0], ((int*)by.contents)[1], ((int*)by.contents)[2], ((int*)by.contents)[3],
                        ((int*)by.contents)[4], ((int*)by.contents)[5], ((int*)by.contents)[6], ((int*)by.contents)[7]);
                    else std::printf("SEM_INT2 halfxint2_rc=%d first8=%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f expected codes0..3=[0,512,-1024,-512] repeating\n",
                        [cb status] == MTLCommandBufferStatusCompleted,
                        (double)((_Float16*)by.contents)[0], (double)((_Float16*)by.contents)[1], (double)((_Float16*)by.contents)[2], (double)((_Float16*)by.contents)[3],
                        (double)((_Float16*)by.contents)[4], (double)((_Float16*)by.contents)[5], (double)((_Float16*)by.contents)[6], (double)((_Float16*)by.contents)[7]);
                }
            };
            disp(p_half, bX, bWh, bY, false);
            // int8 X all ones
            std::vector<int8_t> Xi(M * K, 1);
            id<MTLBuffer> bXi = [dev newBufferWithBytes:Xi.data() length:Xi.size() options:MTLResourceStorageModeShared];
            disp(p_i8, bXi, bWh, bYi, true);
            // slot-order test with X impulse at k=0..3
            std::vector<_Float16> Xr(M * K, 0.0f);
            Xr[0] = 1.0f; Xr[1] = 2.0f; Xr[2] = 4.0f; Xr[3] = 8.0f;
            std::vector<uint8_t> Wp(N * (K / 4), 0);
            for (int n = 0; n < N; ++n) {
                uint8_t b0 = (n < 4) ? uint8_t(((n == 0) ? 0xE4 : (n == 1) ? 0x4E : (n == 2) ? 0x1B : 0xB1)) : 0;
                for (int b = 0; b < K / 4; ++b) Wp[n * (K / 4) + b] = (b == 0) ? b0 : 0;
            }
            id<MTLBuffer> bXr = [dev newBufferWithBytes:Xr.data() length:Xr.size() * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bWp = [dev newBufferWithBytes:Wp.data() length:Wp.size() options:MTLResourceStorageModeShared];
            id<MTLBuffer> bYr = [dev newBufferWithLength:Y.size() * 2 options:MTLResourceStorageModeShared];
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:p_half];
                [e setBuffer:bXr offset:0 atIndex:0]; [e setBuffer:bWp offset:0 atIndex:1]; [e setBuffer:bYr offset:0 atIndex:2];
                [e setBytes:&p length:sizeof(p) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(N / 64, M / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                std::printf("SEM_SLOT_ORDER first4_impulse=%.1f,%.1f,%.1f,%.1f (patterns 0xE4,0x4E,0x1B,0xB1)\n",
                    (double)((_Float16*)bYr.contents)[0], (double)((_Float16*)bYr.contents)[1],
                    (double)((_Float16*)bYr.contents)[2], (double)((_Float16*)bYr.contents)[3]);
            }
        } else std::printf("SEM_INT2 skipped (compile failed: %s)\n", err.substr(0, 300).c_str());
    }

    // ---- throughput microbench
    struct Shape { const char* name; int M, N, K; };
    Shape shapes[] = {
        {"pp_chunk_MLP_gu",   512, 34816, 5120},
        {"pp_chunk_MLP_down", 512, 5120, 17408},
        {"pp_chunk_GDN_qkv",  512, 10240, 5120},
    };
    struct KSpec { const char* name; double bytes_per_w; int bm, bn; bool int_left; };
    KSpec kspecs[] = {
        {"w8a8_bm64_bn128", 1.0, 64, 128, true},
        {"w8a8_bm128_bn64", 1.0, 128, 64, true},
        {"w4a8_bm64_bn64", 0.5, 64, 64, true},
        {"w2a8_bm64_bn64", 0.25, 64, 64, true},
        {"w2a8_bm64_bn128", 0.25, 64, 128, true},
        {"f16_w2_bm64_bn64", 0.25, 64, 64, false},
        {"f16_w4_bm64_bn64", 0.5, 64, 64, false},
        {"f16_fp4_bm64_bn64", 0.5, 64, 64, false},
        {"f16_fp8_bm64_bn64", 1.0, 64, 64, false},
        {"f16_f16_bm64_bn64", 2.0, 64, 64, false},
        {"fp8_fp8_bm64_bn64", 1.0, 64, 64, false},
    };
    {
        std::string err; double cms = 0;
        id<MTLLibrary> rawlib = compile_lib(dev, kRawSrc, MTLLanguageVersion4_1, err, cms);
        if (!rawlib) {
            std::printf("RAW_BENCH skipped compile_err=%s\n", err.substr(0, 400).c_str());
        } else {
            for (auto& sh : shapes) {
                // allocate per-shape buffers
                size_t nXhalf = size_t(sh.M) * sh.K * 2;
                size_t nXint = size_t(sh.M) * sh.K;
                size_t nWmax = size_t(sh.N) * sh.K * 2;
                size_t nY = size_t(sh.M) * sh.N * 2;
                size_t nSX = size_t(sh.M) * 2, nSW = size_t(sh.N) * 2;
                id<MTLBuffer> bXh = mk_buf(dev, nXhalf, 0x3C);
                id<MTLBuffer> bXi = mk_buf(dev, nXint, 1);
                id<MTLBuffer> bW = mk_buf(dev, nWmax, 0x11);
                id<MTLBuffer> bY = mk_buf(dev, nY, 0);
                id<MTLBuffer> bSX = mk_buf(dev, nSX, 0x3C);
                id<MTLBuffer> bSW = mk_buf(dev, nSW, 0x3C);
                // fill scales with 0.5h pattern
                std::vector<_Float16> ones(std::max<size_t>(nSX, nSW) / 2, 0.5f);
                std::memcpy(bSX.contents, ones.data(), ones.size() * 2);
                std::memcpy(bSW.contents, ones.data(), ones.size() * 2);
                P p{sh.M, sh.N, sh.K};
                for (auto& ks : kspecs) {
                    std::string pe; id<MTLComputePipelineState> ps = make_pso(dev, rawlib, ks.name, pe);
                    if (!ps) { std::printf("KERNEL_FAIL %s %s\n", ks.name, pe.c_str()); continue; }
                    int gx = (sh.N + ks.bn - 1) / ks.bn, gy = (sh.M + ks.bm - 1) / ks.bm;
                    double ms = bench_ms(q, [&](id<MTLComputeCommandEncoder> e) {
                        [e setComputePipelineState:ps];
                        if (ks.int_left) {
                            [e setBuffer:bXi offset:0 atIndex:0]; [e setBuffer:bW offset:0 atIndex:1];
                            [e setBuffer:bSX offset:0 atIndex:2]; [e setBuffer:bSW offset:0 atIndex:3];
                            [e setBuffer:bY offset:0 atIndex:4]; [e setBytes:&p length:sizeof(p) atIndex:5];
                        } else if (std::strncmp(ks.name, "fp8_fp8", 7) == 0) {
                            [e setBuffer:bXi offset:0 atIndex:0]; [e setBuffer:bW offset:0 atIndex:1];
                            [e setBuffer:bSW offset:0 atIndex:2]; [e setBuffer:bY offset:0 atIndex:3];
                            [e setBytes:&p length:sizeof(p) atIndex:4];
                        } else if (std::strncmp(ks.name, "f16_f16", 7) == 0) {
                            [e setBuffer:bXh offset:0 atIndex:0]; [e setBuffer:bW offset:0 atIndex:1]; // bW half bytes: use bW as half but pattern 0x11 -> small half fine
                            [e setBuffer:bSW offset:0 atIndex:2]; [e setBuffer:bY offset:0 atIndex:3];
                            [e setBytes:&p length:sizeof(p) atIndex:4];
                        } else {
                            [e setBuffer:bXh offset:0 atIndex:0]; [e setBuffer:bW offset:0 atIndex:1];
                            [e setBuffer:bSW offset:0 atIndex:2]; [e setBuffer:bY offset:0 atIndex:3];
                            [e setBytes:&p length:sizeof(p) atIndex:4];
                        }
                        [e dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }, 2, 5);
                    double flops = 2.0 * sh.M * sh.N * sh.K;
                    double tops = flops / (ms * 1e9);
                    double wbytes = double(sh.N) * sh.K * ks.bytes_per_w;
                    double gbs = wbytes / (ms * 1e6);
                    std::printf("BENCH %-18s %-20s ms=%9.3f TOP/s=%6.2f eff_w_GB/s=%7.1f\n",
                                sh.name, ks.name, ms, tops, gbs);
                }
            }
        }
    }

    // ---- tile sweep (static extents / BK / BM/BN)
    {
        std::string err; double cms = 0;
        id<MTLLibrary> lib = compile_lib(dev, kTileSrc, MTLLanguageVersion4_1, err, cms);
        if (!lib) std::printf("TILE_BENCH skipped compile_err=%s\n", err.substr(0, 1600).c_str());
        else {
            const char* tnames[] = {
                "t_bm64_bn128_dyn_def","t_bm64_bn128_dyn_sta","t_bm64_bn128_bk128","t_bm64_bn128_bk256",
                "t_bm128_bn64_dyn_def","t_bm128_bn64_dyn_sta","t_bm128_bn64_bk128","t_bm128_bn64_bk256",
                "t_bm64_bn64_bk128","t_bm128_bn128_bk128"};
            int tbm[] = {64,64,64,64,128,128,128,128,64,128};
            int tbn[] = {128,128,128,128,64,64,64,64,64,128};
            for (auto& sh : shapes) {
                size_t nX = size_t(sh.M) * sh.K, nW = size_t(sh.N) * sh.K, nY = size_t(sh.M) * sh.N * 2;
                id<MTLBuffer> bX = mk_buf(dev, nX, 1), bW = mk_buf(dev, nW, 0x11), bY = mk_buf(dev, nY, 0);
                id<MTLBuffer> bSX = mk_buf(dev, size_t(sh.M) * 2, 0x3C), bSW = mk_buf(dev, size_t(sh.N) * 2, 0x3C);
                P p{sh.M, sh.N, sh.K};
                for (int ti = 0; ti < 10; ++ti) {
                    std::string pe; id<MTLComputePipelineState> ps = make_pso(dev, lib, tnames[ti], pe);
                    if (!ps) { std::printf("TILE_KERNEL_FAIL %s %s\n", tnames[ti], pe.c_str()); continue; }
                    int gx = (sh.N + tbn[ti] - 1) / tbn[ti], gy = (sh.M + tbm[ti] - 1) / tbm[ti];
                    double ms = bench_ms(q, [&](id<MTLComputeCommandEncoder> e) {
                        [e setComputePipelineState:ps];
                        [e setBuffer:bX offset:0 atIndex:0]; [e setBuffer:bW offset:0 atIndex:1];
                        [e setBuffer:bSX offset:0 atIndex:2]; [e setBuffer:bSW offset:0 atIndex:3];
                        [e setBuffer:bY offset:0 atIndex:4]; [e setBytes:&p length:sizeof(p) atIndex:5];
                        [e dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }, 2, 5);
                    double tops = 2.0 * sh.M * sh.N * sh.K / (ms * 1e9);
                    std::printf("TILE %-18s %-24s ms=%9.3f TOP/s=%6.2f\n", sh.name, tnames[ti], ms, tops);
                }
            }
        }
    }

    // ---- E8M0 block-32 scale planes semantics + throughput
    {
        std::string err; double cms = 0;
        id<MTLLibrary> lib = compile_lib(dev, kScaleSrc, MTLLanguageVersion4_1, err, cms);
        if (!lib) std::printf("SCALE_BENCH skipped compile_err=%s\n", err.substr(0, 600).c_str());
        else {
            std::string pe;
            id<MTLComputePipelineState> pr = make_pso(dev, lib, "w8a8_blk32_right", pe);
            id<MTLComputePipelineState> pl = make_pso(dev, lib, "w8a8_blk32_left", pe);
            std::printf("SCALE_PSO right=%d left=%d err=%s\n", pr != nil, pl != nil, pe.c_str());
            if (pr) {
                const int M = 64, N = 64, K = 512;
                std::vector<int8_t> X(M * K, 1), W(N * K, 1);
                std::vector<_Float16> SX(M, 1.0f), Y(M * N, 0.0f);
                // scales plane: N rows x K/32 bytes, code 127 => expect 1.0
                std::vector<uint8_t> SW(N * (K / 32), 127);
                id<MTLBuffer> bX = [dev newBufferWithBytes:X.data() length:X.size() options:MTLResourceStorageModeShared];
                id<MTLBuffer> bW = [dev newBufferWithBytes:W.data() length:W.size() options:MTLResourceStorageModeShared];
                id<MTLBuffer> bSX = [dev newBufferWithBytes:SX.data() length:SX.size() * 2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bSW = [dev newBufferWithBytes:SW.data() length:SW.size() options:MTLResourceStorageModeShared];
                id<MTLBuffer> bY = [dev newBufferWithLength:Y.size() * 2 options:MTLResourceStorageModeShared];
                P p{M, N, K};
                auto run1 = [&]() {
                    @autoreleasepool {
                        id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                        [e setComputePipelineState:pr];
                        [e setBuffer:bX offset:0 atIndex:0]; [e setBuffer:bW offset:0 atIndex:1];
                        [e setBuffer:bSX offset:0 atIndex:2]; [e setBuffer:bSW offset:0 atIndex:3];
                        [e setBuffer:bY offset:0 atIndex:4]; [e setBytes:&p length:sizeof(p) atIndex:5];
                        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    }
                };
                run1();
                std::printf("SCALE_SEM right_scale127 Y0=%.1f (expect 512.0) status=%s\n",
                    (double)((_Float16*)bY.contents)[0], "ok/check");
                // code 128 and 126
                for (int code : {126, 128}) {
                    std::fill(SW.begin(), SW.end(), (uint8_t)code);
                    std::memcpy(bSW.contents, SW.data(), SW.size());
                    run1();
                    std::printf("SCALE_SEM right_code%d Y0=%.1f\n", code, (double)((_Float16*)bY.contents)[0]);
                }
            }
            if (pl) {
                const int M = 64, N = 64, K = 512;
                std::vector<int8_t> X(M * K, 1), W(N * K, 1);
                std::vector<_Float16> SX(M, 1.0f), SW(N, 1.0f), Y(M * N, 0.0f);
                std::vector<uint8_t> SXblk(M * (K / 32), 127);
                id<MTLBuffer> bX = [dev newBufferWithBytes:X.data() length:X.size() options:MTLResourceStorageModeShared];
                id<MTLBuffer> bSXb = [dev newBufferWithBytes:SXblk.data() length:SXblk.size() options:MTLResourceStorageModeShared];
                id<MTLBuffer> bSX = [dev newBufferWithBytes:SX.data() length:SX.size() * 2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bW = [dev newBufferWithBytes:W.data() length:W.size() options:MTLResourceStorageModeShared];
                id<MTLBuffer> bSW = [dev newBufferWithBytes:SW.data() length:SW.size() * 2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bY = [dev newBufferWithLength:Y.size() * 2 options:MTLResourceStorageModeShared];
                P p{M, N, K};
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    [e setComputePipelineState:pl];
                    [e setBuffer:bX offset:0 atIndex:0]; [e setBuffer:bSXb offset:0 atIndex:1];
                    [e setBuffer:bSX offset:0 atIndex:2]; [e setBuffer:bW offset:0 atIndex:3];
                    [e setBuffer:bSW offset:0 atIndex:4]; [e setBuffer:bY offset:0 atIndex:5];
                    [e setBytes:&p length:sizeof(p) atIndex:6];
                    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
                std::printf("SCALE_SEM left_scale127 Y0=%.1f (expect 512.0)\n", (double)((_Float16*)bY.contents)[0]);
            }
            // throughput on 27B shapes vs per-row
            if (pr) {
                for (auto& sh : shapes) {
                    size_t nX = size_t(sh.M) * sh.K, nW = size_t(sh.N) * sh.K, nY = size_t(sh.M) * sh.N * 2;
                    id<MTLBuffer> bX = mk_buf(dev, nX, 1), bW = mk_buf(dev, nW, 1), bY = mk_buf(dev, nY, 0);
                    id<MTLBuffer> bSX = mk_buf(dev, size_t(sh.M) * 2, 0x3C), bSW = mk_buf(dev, size_t(sh.N) * 2, 0x3C);
                    id<MTLBuffer> bSWb = mk_buf(dev, size_t(sh.N) * (sh.K / 32), 127);
                    P p{sh.M, sh.N, sh.K};
                    int gx = (sh.N + 63) / 64, gy = (sh.M + 63) / 64;
                    double ms = bench_ms(q, [&](id<MTLComputeCommandEncoder> e) {
                        [e setComputePipelineState:pr];
                        [e setBuffer:bX offset:0 atIndex:0]; [e setBuffer:bW offset:0 atIndex:1];
                        [e setBuffer:bSX offset:0 atIndex:2]; [e setBuffer:bSWb offset:0 atIndex:3];
                        [e setBuffer:bY offset:0 atIndex:4]; [e setBytes:&p length:sizeof(p) atIndex:5];
                        [e dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }, 2, 5);
                    std::printf("SCALE_BENCH %-18s w8a8_blk32_right ms=%9.3f TOP/s=%6.2f\n",
                                sh.name, ms, 2.0 * sh.M * sh.N * sh.K / (ms * 1e9));
                }
            }
        }
    }

    // ---- cooperative-tensor left input chain benchmark
    {
        std::string err; double cms = 0;
        id<MTLLibrary> lib = compile_lib(dev, kCoop1Src, MTLLanguageVersion4_1, err, cms);
        if (!lib) std::printf("COOP_BENCH skipped compile_err=%s\n", err.substr(0, 600).c_str());
        else {
            std::string pe; id<MTLComputePipelineState> ps = make_pso(dev, lib, "chain_half_1sg", pe);
            if (!ps) std::printf("COOP_PSO_FAIL %s\n", pe.c_str());
            else {
                const int TGs = 2048, M = TGs * 32, K = 128, H = 64, N = 64;
                id<MTLBuffer> bX = mk_buf(dev, size_t(M) * K * 2, 0x3C);
                id<MTLBuffer> bW1 = mk_buf(dev, size_t(H) * K * 2, 0x3C);
                id<MTLBuffer> bW2 = mk_buf(dev, size_t(N) * H * 2, 0x3C);
                id<MTLBuffer> bY = mk_buf(dev, size_t(M) * N * 2, 0);
                double ms = bench_ms(q, [&](id<MTLComputeCommandEncoder> e) {
                    [e setComputePipelineState:ps];
                    [e setBuffer:bX offset:0 atIndex:0]; [e setBuffer:bW1 offset:0 atIndex:1];
                    [e setBuffer:bW2 offset:0 atIndex:2]; [e setBuffer:bY offset:0 atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake(TGs, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }, 2, 5);
                double flops = 2.0 * M * (K * H + H * N);
                std::printf("COOP_BENCH chain_half_1sg M=%d ms=%.3f TOP/s=%.2f (2 matmuls fused, 1 SG/TG)\n",
                            M, ms, flops / (ms * 1e9));
            }
        }
    }

    // ---- current OTF W8A8 kernel: Metal 4.0 vs 4.1 throughput
    {
        std::ifstream mf("shaders/qwen35_mpp.metal"); std::stringstream mss; mss << mf.rdbuf();
        std::string msrc = mss.str();
        for (int ver : {40, 41}) {
            std::string err; double cms = 0;
            MTLLanguageVersion lv = (ver == 41) ? MTLLanguageVersion4_1 : MTLLanguageVersion4_0;
            id<MTLLibrary> lib = compile_lib(dev, msrc, lv, err, cms);
            if (!lib) { std::printf("OTF_BENCH_V4%d skipped compile_err=%s\n", ver, err.substr(0, 400).c_str()); continue; }
            std::string pe; id<MTLComputePipelineState> ps = make_pso(dev, lib, "q35_int8row_mpp_bm128_bn64", pe);
            if (!ps) { std::printf("OTF_BENCH_V4%d pso_err=%s\n", ver, pe.c_str()); continue; }
            if (ver == 41) { print_pso_props("q35_int8row_mpp_bm128_bn64", ps); }
            for (auto& sh : shapes) {
                int ng = sh.K / 128;
                Q qp{sh.M, sh.N, sh.K, ng};
                id<MTLBuffer> bXq = mk_buf(dev, size_t(sh.M) * sh.K, 1);
                id<MTLBuffer> bSX = mk_buf(dev, size_t(sh.M) * 2, 0x3C);
                id<MTLBuffer> bSMA = mk_buf(dev, size_t(sh.N) * 4, 1);
                id<MTLBuffer> bW = mk_buf(dev, size_t(sh.N) * (sh.K / 16) * 4, 0x11);
                id<MTLBuffer> bS = mk_buf(dev, size_t(sh.N) * ng * 2, 0x3C);
                id<MTLBuffer> bY = mk_buf(dev, size_t(sh.M) * sh.N * 2, 0);
                std::vector<float> sma(sh.N, 0.01f);
                std::memcpy(bSMA.contents, sma.data(), sma.size() * 4);
                std::vector<_Float16> shalf(size_t(sh.N) * ng, 0.01f);
                std::memcpy(bS.contents, shalf.data(), shalf.size() * 2);
                double ms = bench_ms(q, [&](id<MTLComputeCommandEncoder> e) {
                    [e setComputePipelineState:ps];
                    [e setBuffer:bXq offset:0 atIndex:0]; [e setBuffer:bSX offset:0 atIndex:1];
                    [e setBuffer:bSMA offset:0 atIndex:2]; [e setBuffer:bW offset:0 atIndex:3];
                    [e setBuffer:bS offset:0 atIndex:4]; [e setBuffer:bY offset:0 atIndex:5];
                    [e setBytes:&qp length:sizeof(qp) atIndex:6];
                    [e dispatchThreadgroups:MTLSizeMake((sh.N + 63) / 64, (sh.M + 127) / 128, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }, 2, 5);
                double tops = 2.0 * sh.M * sh.N * sh.K / (ms * 1e9);
                std::printf("OTF_BENCH_V4%d %-18s q35_int8row_bm128_bn64 ms=%9.3f TOP/s=%6.2f\n", ver, sh.name, ms, tops);
            }
        }
    }

    // ---- 1-SG direct device half matmul baseline (coop-capability scope comparison)
    {
        std::string err; double cms = 0;
        id<MTLLibrary> lib = compile_lib(dev, kCoop1Src, MTLLanguageVersion4_1, err, cms);
        if (lib) {
            std::string pe; id<MTLComputePipelineState> ps = make_pso(dev, lib, "half_single_1sg", pe);
            if (ps) {
                auto& sh = shapes[0];
                id<MTLBuffer> bX = mk_buf(dev, size_t(sh.M) * sh.K * 2, 0x3C);
                id<MTLBuffer> bW = mk_buf(dev, size_t(sh.N) * sh.K * 2, 0x3C);
                id<MTLBuffer> bY = mk_buf(dev, size_t(sh.M) * sh.N * 2, 0);
                P p{sh.M, sh.N, sh.K};
                double ms = bench_ms(q, [&](id<MTLComputeCommandEncoder> e) {
                    [e setComputePipelineState:ps];
                    [e setBuffer:bX offset:0 atIndex:0]; [e setBuffer:bW offset:0 atIndex:1];
                    [e setBuffer:bY offset:0 atIndex:2]; [e setBytes:&p length:sizeof(p) atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake((sh.N + 63) / 64, (sh.M + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }, 2, 5);
                std::printf("COOP_1SG_SINGLE %-18s half_single_1sg ms=%.3f TOP/s=%.2f\n",
                            sh.name, ms, 2.0 * sh.M * sh.N * sh.K / (ms * 1e9));
            }
        }
    }

    std::printf("PROBE_DONE\n");
    return 0;
} }
