// Wave 8 Step 0 standalone microbenchmark: M=4/6/8 Ternary-Bonsai-2.5-27B projections
// on Apple M5 Pro (Metal 4.1).  Run ONLY under exclusive GPU lock:
//   python3 .research/gpu_locked.py ./build/microbench_m48_mma --all
//
// Variants:
//   1. scalar  : v2 Base-243 LUT GEMV / v1 2-bit g128 SWAR GEMV (Wave-7 kernel patterns)
//   2. sgmma   : simdgroup_matrix<half,8,8> FP16xFP16->FP32, BM=8, packed OTF unpack
//                + dense FP16 reference
//   3. mpp     : Metal 4.1 narrow-tile mpp::tensor_ops::matmul2d geometry probe and
//                OTF-unpack narrow benchmark (standard + transposed orientation)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static double now_ms() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

static id<MTLLibrary> compile_lib(id<MTLDevice> dev, const std::string& src,
                                  MTLLanguageVersion ver, std::string& err, double& comp_ms) {
    @autoreleasepool {
        MTLCompileOptions* o = [MTLCompileOptions new];
        o.languageVersion = ver;
        o.mathMode = MTLMathModeFast;
        NSError* e = nil;
        double t0 = now_ms();
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()]
                                               options:o error:&e];
        comp_ms = now_ms() - t0;
        if (!lib) {
            err = e ? std::string([[e localizedDescription] UTF8String]) : "compile failed";
            return nil;
        }
        return lib;
    }
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib,
                                            const char* name, std::string& err) {
    @autoreleasepool {
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) { err = std::string("missing function ") + name; return nil; }
        NSError* e = nil;
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&e];
        if (!p) { err = e ? std::string([[e localizedDescription] UTF8String]) : "PSO error"; return nil; }
        return p;
    }
}

static id<MTLBuffer> mk_buf(id<MTLDevice> dev, size_t n, uint8_t fill = 0) {
    id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(n, 128)
                                       options:MTLResourceStorageModeShared];
    if (b && fill) std::memset(b.contents, fill, std::min<size_t>(n, (size_t)b.length));
    return b;
}

static void fill_u64(id<MTLBuffer> b, uint64_t pat) {
    uint64_t* p = (uint64_t*)[b contents];
    size_t n = (size_t)b.length / 8;
    for (size_t i = 0; i < n; ++i) p[i] = pat;
    size_t rem = (size_t)b.length % 8;
    if (rem) std::memset((char*)p + n * 8, 0, rem);
}

static void fill_half_const(id<MTLBuffer> b, uint16_t bits) {
    uint64_t pat = (uint64_t(bits) << 48) | (uint64_t(bits) << 32) |
                   (uint64_t(bits) << 16) | uint64_t(bits);
    fill_u64(b, pat);
    size_t rem = (size_t)b.length % 8;
    if (rem) {
        uint8_t* p = (uint8_t*)[b contents] + ((size_t)b.length / 8) * 8;
        for (size_t i = 0; i + 1 < rem; i += 2) { p[i] = uint8_t(bits & 0xff); p[i + 1] = uint8_t(bits >> 8); }
    }
}

// ---------------------------------------------------------------------------
// MPP geometry probe
// ---------------------------------------------------------------------------
static std::string probe_src_std(int BM, int BN, int NSG, bool is_half, const std::string& kspec) {
    std::string t = is_half ? "half" : "int8_t";
    std::string acc = is_half ? "float" : "int32_t";
    std::string init = is_half ? "0.0f" : "0";
    std::string store = is_half ? "half(acc[i])" : "half(float(acc[i]))";
    std::string s;
    s += "#include <metal_stdlib>\n#include <metal_tensor>\n";
    s += "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n";
    s += "using namespace metal;\nusing namespace mpp::tensor_ops;\n";
    s += "struct P { int M,N,K; };\n";
    s += "kernel void probe(device " + t + "* A [[buffer(0)]], device " + t +
         "* B [[buffer(1)]], device half* Y [[buffer(2)]], constant P& p [[buffer(3)]], "
         "uint2 tg [[threadgroup_position_in_grid]]) {\n";
    s += "  int m0=int(tg.y*" + std::to_string(BM) + "), n0=int(tg.x*" + std::to_string(BN) + ");\n";
    s += "  if (m0>=p.M || n0>=p.N) return;\n";
    s += "  auto tA = tensor<device " + t + ", dextents<int32_t,2>, tensor_inline>(A, dextents<int32_t,2>(p.K,p.M));\n";
    s += "  auto tB = tensor<device " + t + ", dextents<int32_t,2>, tensor_inline>(B, dextents<int32_t,2>(p.K,p.N), metal::array<int32_t,2>{1,p.K});\n";
    s += "  auto tY = tensor<device half, dextents<int32_t,2>, tensor_inline>(Y, dextents<int32_t,2>(p.N,p.M));\n";
    s += "  constexpr auto desc = matmul2d_descriptor(" + std::to_string(BM) + "," + std::to_string(BN) +
         "," + kspec + ",false,true,false,matmul2d_descriptor::mode::multiply_accumulate);\n";
    s += "  matmul2d<desc, execution_simdgroups<" + std::to_string(NSG) + ">> op;\n";
    s += "  auto mA=tA.slice(0,m0); auto mB=tB.slice(0,n0); auto mY=tY.slice(n0,m0);\n";
    s += "  auto acc = op.get_destination_cooperative_tensor<decltype(mA),decltype(mB)," + acc + ">();\n";
    s += "  #pragma clang loop unroll(full)\n  for (uint16_t i=0;i<acc.get_capacity();++i) if (acc.is_valid_element(i)) acc[i]=" + init + ";\n";
    s += "  op.run(mA,mB,acc);\n";
    s += "  auto out_h = op.get_destination_cooperative_tensor<decltype(mA),decltype(mB),half>();\n";
    s += "  #pragma clang loop unroll(full)\n  for (uint16_t i=0;i<out_h.get_capacity();++i) if (out_h.is_valid_element(i)) out_h[i]=" + store + ";\n";
    s += "  out_h.store(mY);\n}\n";
    return s;
}

static std::string probe_src_transposed(int BM, int BN, int NSG, bool is_half, const std::string& kspec) {
    std::string t = is_half ? "half" : "int8_t";
    std::string acc = is_half ? "float" : "int32_t";
    std::string init = is_half ? "0.0f" : "0";
    std::string store = is_half ? "half(acc[i])" : "half(float(acc[i]))";
    std::string s;
    s += "#include <metal_stdlib>\n#include <metal_tensor>\n";
    s += "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n";
    s += "using namespace metal;\nusing namespace mpp::tensor_ops;\n";
    s += "struct P { int M,N,K; };\n";
    s += "kernel void probe(device " + t + "* W [[buffer(0)]], device " + t +
         "* X [[buffer(1)]], device half* Y [[buffer(2)]], constant P& p [[buffer(3)]], "
         "uint2 tg [[threadgroup_position_in_grid]]) {\n";
    s += "  int n0=int(tg.x*" + std::to_string(BM) + "), m0=int(tg.y*" + std::to_string(BN) + ");\n";
    s += "  if (n0>=p.N || m0>=p.M) return;\n";
    s += "  auto tA = tensor<device " + t + ", dextents<int32_t,2>, tensor_inline>(W, dextents<int32_t,2>(p.K,p.N), metal::array<int32_t,2>{1,p.K});\n";
    s += "  auto tB = tensor<device " + t + ", dextents<int32_t,2>, tensor_inline>(X, dextents<int32_t,2>(p.K,p.M));\n";
    s += "  auto tY = tensor<device half, dextents<int32_t,2>, tensor_inline>(Y, dextents<int32_t,2>(p.N,p.M));\n";
    s += "  constexpr auto desc = matmul2d_descriptor(" + std::to_string(BM) + "," + std::to_string(BN) +
         "," + kspec + ",false,true,false,matmul2d_descriptor::mode::multiply_accumulate);\n";
    s += "  matmul2d<desc, execution_simdgroups<" + std::to_string(NSG) + ">> op;\n";
    s += "  auto mA=tA.slice(0,n0); auto mB=tB.slice(0,m0); auto mY=tY.slice(n0,m0);\n";
    s += "  auto acc = op.get_destination_cooperative_tensor<decltype(mA),decltype(mB)," + acc + ">();\n";
    s += "  #pragma clang loop unroll(full)\n  for (uint16_t i=0;i<acc.get_capacity();++i) if (acc.is_valid_element(i)) acc[i]=" + init + ";\n";
    s += "  op.run(mA,mB,acc);\n";
    s += "  auto out_h = op.get_destination_cooperative_tensor<decltype(mA),decltype(mB),half>();\n";
    s += "  #pragma clang loop unroll(full)\n  for (uint16_t i=0;i<out_h.get_capacity();++i) if (out_h.is_valid_element(i)) out_h[i]=" + store + ";\n";
    s += "  out_h.store(mY);\n}\n";
    return s;
}

struct ProbeCfg {
    std::string label;
    std::string src;
    int gridx, gridy, threads;
    bool half_buffers;
    int M, N, K;
};

static std::vector<ProbeCfg> build_probe_cfgs(bool fixed_bk_too) {
    const int M = 64, N = 512, K = 512;
    const std::string dyn = "static_cast<int>(dynamic_extent)";
    std::vector<ProbeCfg> cfgs;
    auto add_std = [&](int BM, int BN, int NSG, bool half, const std::string& kspec, const std::string& ks) {
        ProbeCfg c;
        c.label = std::string(half ? "std_f16" : "std_i8") + "_bm" + std::to_string(BM) +
                  "_bn" + std::to_string(BN) + "_nsg" + std::to_string(NSG) + "_" + ks;
        c.src = probe_src_std(BM, BN, NSG, half, kspec);
        c.gridx = (N + BN - 1) / BN; c.gridy = (M + BM - 1) / BM;
        c.threads = NSG * 32; c.half_buffers = half; c.M = M; c.N = N; c.K = K;
        cfgs.push_back(c);
    };
    auto add_tr = [&](int BM, int BN, int NSG, bool half, const std::string& kspec, const std::string& ks) {
        ProbeCfg c;
        c.label = std::string(half ? "tr_f16" : "tr_i8") + "_bm" + std::to_string(BM) +
                  "_bn" + std::to_string(BN) + "_nsg" + std::to_string(NSG) + "_" + ks;
        c.src = probe_src_transposed(BM, BN, NSG, half, kspec);
        c.gridx = (N + BM - 1) / BM; c.gridy = (M + BN - 1) / BN;
        c.threads = NSG * 32; c.half_buffers = half; c.M = M; c.N = N; c.K = K;
        cfgs.push_back(c);
    };
    const int bms[] = {8, 16, 32};
    const int bns[] = {32, 64, 128};
    for (int bm : bms) for (int bn : bns) add_std(bm, bn, 4, true, dyn, "dyn");
    for (int bm : bms) for (int bn : bns) add_std(bm, bn, 1, true, dyn, "dyn");
    for (int bm : bms) for (int bn : bns) add_std(bm, bn, 4, false, dyn, "dyn");
    for (int bm : {64, 128}) for (int bn : {8, 16, 32}) add_tr(bm, bn, 4, true, dyn, "dyn");
    for (int bm : {64, 128}) for (int bn : {8, 16, 32}) add_tr(bm, bn, 4, false, dyn, "dyn");
    if (fixed_bk_too) {
        for (int bk : {32, 64, 128}) {
            for (int bm : bms) for (int bn : bns)
                add_std(bm, bn, 4, true, std::to_string(bk), "bk" + std::to_string(bk));
            for (int bm : {64, 128}) for (int bn : {8, 16, 32})
                add_tr(bm, bn, 4, true, std::to_string(bk), "bk" + std::to_string(bk));
        }
    }
    return cfgs;
}

struct ProbeResult {
    std::string label;
    bool compile_ok = false, pso_ok = false, run_ok = false;
    double comp_ms = 0, gpu_ms = 0, y0 = 0;
    std::string err;
};

static void run_probe_geoms(id<MTLDevice> dev, id<MTLCommandQueue> q,
                            std::vector<ProbeResult>& out, bool fixed_bk_too) {
    auto cfgs = build_probe_cfgs(fixed_bk_too);
    const int M = 64, N = 512, K = 512;
    id<MTLBuffer> bHalfA = mk_buf(dev, size_t(M) * K * 2, 0);
    id<MTLBuffer> bHalfB = mk_buf(dev, size_t(N) * K * 2, 0);
    id<MTLBuffer> bI8A = mk_buf(dev, size_t(M) * K, 0);
    id<MTLBuffer> bI8B = mk_buf(dev, size_t(N) * K, 0);
    id<MTLBuffer> bY = mk_buf(dev, size_t(M) * N * 2, 0);
    {
        uint64_t pat = 0x3C003C003C003C00ull;
        fill_u64(bHalfA, pat); fill_u64(bHalfB, pat);
        std::memset([bI8A contents], 1, size_t(M) * K);
        std::memset([bI8B contents], 1, size_t(N) * K);
    }
    for (auto& c : cfgs) {
        ProbeResult r; r.label = c.label;
        std::string err; double cms = 0;
        id<MTLLibrary> lib = compile_lib(dev, c.src, MTLLanguageVersion4_1, err, cms);
        r.comp_ms = cms;
        if (!lib) {
            r.err = err.substr(0, 500);
            std::printf("MPP_PROBE %-38s compile=FAIL (%.0f ms) err=%s\n",
                        c.label.c_str(), cms, r.err.c_str());
            out.push_back(r); continue;
        }
        r.compile_ok = true;
        std::string perr;
        id<MTLComputePipelineState> ps = make_pso(dev, lib, "probe", perr);
        if (!ps) {
            r.err = perr.substr(0, 400);
            std::printf("MPP_PROBE %-38s compile=OK pso=FAIL err=%s\n",
                        c.label.c_str(), r.err.c_str());
            out.push_back(r); continue;
        }
        r.pso_ok = true;
        int32_t pv[3] = {c.M, c.N, c.K};
        __block int run_ok = 1; __block double gms = 0; __block double y0 = 0;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:ps];
            if (c.half_buffers) {
                [e setBuffer:bHalfA offset:0 atIndex:0];
                [e setBuffer:bHalfB offset:0 atIndex:1];
            } else {
                [e setBuffer:bI8A offset:0 atIndex:0];
                [e setBuffer:bI8B offset:0 atIndex:1];
            }
            [e setBuffer:bY offset:0 atIndex:2];
            [e setBytes:pv length:sizeof(pv) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(c.gridx, c.gridy, 1)
               threadsPerThreadgroup:MTLSizeMake(c.threads, 1, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) run_ok = 0;
            gms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
            y0 = (double)((_Float16*)[bY contents])[0];
        }
        r.run_ok = run_ok != 0;
        r.gpu_ms = gms; r.y0 = y0;
        int tgCount = (int)[ps maxTotalThreadsPerThreadgroup];
        std::printf("MPP_PROBE %-38s compile=OK(%.0fms) pso=%dT run=%s gpu=%.4fms y0=%.1f(tgmem=%lu)\n",
                    c.label.c_str(), cms, tgCount, r.run_ok ? "OK" : "FAIL", gms, y0,
                    (unsigned long)[ps staticThreadgroupMemoryLength]);
        out.push_back(r);
    }
    int ok = 0, fail = 0;
    for (auto& r : out) { if (r.compile_ok && r.pso_ok && r.run_ok) ++ok; else ++fail; }
    std::printf("MPP_PROBE_SUMMARY ok=%d fail=%d\n", ok, fail);
}

// ---------------------------------------------------------------------------
// Metal common source (helpers + kernels)
// ---------------------------------------------------------------------------
static const char* kMetalCommon = R"METAL(
#include <metal_stdlib>
#include <metal_tensor>
#include <metal_simdgroup_matrix>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct P { int M, N, K, ng; };

inline void b243_word4(uint4 L0, uint4 L1, uint4 L2, uint4 L3,
    thread half4& w0, thread half4& w1, thread half4& w2, thread half4& w3, thread half4& w4) {
    const half4 lo0 = as_type<half4>(uint2(L0.x, L0.y)); const half hi0 = as_type<half>(ushort(L0.z & 0xffffu));
    const half4 lo1 = as_type<half4>(uint2(L1.x, L1.y)); const half hi1 = as_type<half>(ushort(L1.z & 0xffffu));
    const half4 lo2 = as_type<half4>(uint2(L2.x, L2.y)); const half hi2 = as_type<half>(ushort(L2.z & 0xffffu));
    const half4 lo3 = as_type<half4>(uint2(L3.x, L3.y)); const half hi3 = as_type<half>(ushort(L3.z & 0xffffu));
    w0 = lo0;
    w1 = half4(hi0, lo1.x, lo1.y, lo1.z);
    w2 = half4(lo1.w, hi1, lo2.x, lo2.y);
    w3 = half4(lo2.z, lo2.w, hi2, lo3.x);
    w4 = half4(lo3.y, lo3.z, lo3.w, hi3);
}

inline float gemv_g128_group_term(half4 h, float gs, float sg) {
#pragma clang fp reassociate(off) contract(off)
    const half sxy = h.x + h.y;
    const half szw = h.z + h.w;
    const float raw = float(sxy) + float(szw);
    const float dotf = raw - gs;
    return dotf * sg;
}

// ---------------- scalar v2 Base-243 (Wave-7 gemv_b243_row_mt pattern) ----------------
#define SC_B243_APPLY(WW, XI) \
    if constexpr (MT >= 1u) h0 = fma((WW), xp0[(XI)], h0); \
    if constexpr (MT >= 2u) h1 = fma((WW), xp1[(XI)], h1); \
    if constexpr (MT >= 3u) h2 = fma((WW), xp2[(XI)], h2); \
    if constexpr (MT >= 4u) h3 = fma((WW), xp3[(XI)], h3); \
    if constexpr (MT >= 5u) h4 = fma((WW), xp4[(XI)], h4); \
    if constexpr (MT >= 6u) h5 = fma((WW), xp5[(XI)], h5); \
    if constexpr (MT >= 7u) h6 = fma((WW), xp6[(XI)], h6); \
    if constexpr (MT >= 8u) h7 = fma((WW), xp7[(XI)], h7);

template <uint MT>
inline void scalar_b243_impl(
    device const half* X, device const uint2* WA, device const ushort* WB,
    device const half* SC, device half* Y, device const float* GS,
    device const uint4* lut, constant P& p, uint row, uint sl
) {
    const uint N = uint(p.N), K4 = uint(p.K) >> 2, ng = uint(p.ng);
    if (row >= N) return;
    device const uint2* rowA = WA + ulong(row) * (ng * 3u);
    device const ushort* rowB = WB + ulong(row) * ng;
    device const half* rowS = SC + ulong(row) * ng;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    device const half4* x4 = reinterpret_cast<device const half4*>(X);
    device const half4* const xp0 = x4;
    device const half4* const xp1 = x4 + ((MT >= 2u) ? K4 : 0u);
    device const half4* const xp2 = x4 + ((MT >= 3u) ? 2u * K4 : 0u);
    device const half4* const xp3 = x4 + ((MT >= 4u) ? 3u * K4 : 0u);
    device const half4* const xp4 = x4 + ((MT >= 5u) ? 4u * K4 : 0u);
    device const half4* const xp5 = x4 + ((MT >= 6u) ? 5u * K4 : 0u);
    device const half4* const xp6 = x4 + ((MT >= 7u) ? 6u * K4 : 0u);
    device const half4* const xp7 = x4 + ((MT >= 8u) ? 7u * K4 : 0u);
    for (uint g = sl; g < ng; g += 8u) {
        const uint2 q0 = rowA[g * 3u + 0u];
        const uint2 q1 = rowA[g * 3u + 1u];
        const uint2 q2 = rowA[g * 3u + 2u];
        const uint words[6] = { q0.x, q0.y, q1.x, q1.y, q2.x, q2.y };
        const uint tail = uint(rowB[g]);
        const uint xbase = g * 32u;
        half4 h0 = 0.0h, h1 = 0.0h, h2 = 0.0h, h3 = 0.0h;
        half4 h4 = 0.0h, h5 = 0.0h, h6 = 0.0h, h7 = 0.0h;
        #pragma clang loop unroll(full)
        for (uint wi = 0u; wi < 6u; ++wi) {
            const uint u = words[wi];
            const uchar4 b = as_type<uchar4>(u);
            const uint4 L0 = lut[b.x], L1 = lut[b.y], L2 = lut[b.z], L3 = lut[b.w];
            half4 w0, w1, w2, w3, w4;
            b243_word4(L0, L1, L2, L3, w0, w1, w2, w3, w4);
            const uint xi = xbase + wi * 5u;
            SC_B243_APPLY(w0, xi + 0u)
            SC_B243_APPLY(w1, xi + 1u)
            SC_B243_APPLY(w2, xi + 2u)
            SC_B243_APPLY(w3, xi + 3u)
            SC_B243_APPLY(w4, xi + 4u)
        }
        {
            const uint b0 = tail & 0xffu, b1 = (tail >> 8) & 0xffu;
            const uint4 L0 = lut[b0], L1 = lut[b1];
            const half4 lo0 = as_type<half4>(uint2(L0.x, L0.y));
            const half hi0 = as_type<half>(ushort(L0.z & 0xffffu));
            const half4 lo1 = as_type<half4>(uint2(L1.x, L1.y));
            const half4 wt0 = lo0;
            const half4 wt1 = half4(hi0, lo1.x, lo1.y, lo1.z);
            SC_B243_APPLY(wt0, xbase + 30u)
            SC_B243_APPLY(wt1, xbase + 31u)
        }
        const float sg = float(rowS[g]);
        if constexpr (MT >= 1u) a0 += gemv_g128_group_term(h0, GS[0u * ng + g], sg);
        if constexpr (MT >= 2u) a1 += gemv_g128_group_term(h1, GS[1u * ng + g], sg);
        if constexpr (MT >= 3u) a2 += gemv_g128_group_term(h2, GS[2u * ng + g], sg);
        if constexpr (MT >= 4u) a3 += gemv_g128_group_term(h3, GS[3u * ng + g], sg);
        if constexpr (MT >= 5u) a4 += gemv_g128_group_term(h4, GS[4u * ng + g], sg);
        if constexpr (MT >= 6u) a5 += gemv_g128_group_term(h5, GS[5u * ng + g], sg);
        if constexpr (MT >= 7u) a6 += gemv_g128_group_term(h6, GS[6u * ng + g], sg);
        if constexpr (MT >= 8u) a7 += gemv_g128_group_term(h7, GS[7u * ng + g], sg);
    }
    if (sl == 0u) {
        if constexpr (MT >= 1u) { float v = a0; v += simd_shuffle_xor(v,4u); v += simd_shuffle_xor(v,2u); v += simd_shuffle_xor(v,1u); Y[0u * N + row] = half(v); }
        if constexpr (MT >= 2u) { float v = a1; v += simd_shuffle_xor(v,4u); v += simd_shuffle_xor(v,2u); v += simd_shuffle_xor(v,1u); Y[1u * N + row] = half(v); }
        if constexpr (MT >= 3u) { float v = a2; v += simd_shuffle_xor(v,4u); v += simd_shuffle_xor(v,2u); v += simd_shuffle_xor(v,1u); Y[2u * N + row] = half(v); }
        if constexpr (MT >= 4u) { float v = a3; v += simd_shuffle_xor(v,4u); v += simd_shuffle_xor(v,2u); v += simd_shuffle_xor(v,1u); Y[3u * N + row] = half(v); }
        if constexpr (MT >= 5u) { float v = a4; v += simd_shuffle_xor(v,4u); v += simd_shuffle_xor(v,2u); v += simd_shuffle_xor(v,1u); Y[4u * N + row] = half(v); }
        if constexpr (MT >= 6u) { float v = a5; v += simd_shuffle_xor(v,4u); v += simd_shuffle_xor(v,2u); v += simd_shuffle_xor(v,1u); Y[5u * N + row] = half(v); }
        if constexpr (MT >= 7u) { float v = a6; v += simd_shuffle_xor(v,4u); v += simd_shuffle_xor(v,2u); v += simd_shuffle_xor(v,1u); Y[6u * N + row] = half(v); }
        if constexpr (MT >= 8u) { float v = a7; v += simd_shuffle_xor(v,4u); v += simd_shuffle_xor(v,2u); v += simd_shuffle_xor(v,1u); Y[7u * N + row] = half(v); }
    }
}
#undef SC_B243_APPLY

// ---------------- scalar v1 2-bit g128 (Wave-7 gemv_2bit_g128_q35_impl pattern) ----------------
template <uint MT>
inline void scalar_v1_impl(
    device const half* X, device const uint4* W, device const half* SC, device half* Y,
    device const float* GS, constant P& p, uint row, uint sl
) {
    const uint N = uint(p.N), K = uint(p.K), ng = uint(p.ng);
    if (row >= N) return;
    device const uint4* W_row = W + ulong(row) * (ng * 2u);
    device const half* S_row = SC + ulong(row) * ng;
    float acc[8];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < 8u; ++m) acc[m] = 0.0f;
    for (uint g = sl; g < ng; g += 8u) {
        const uint4 r0 = W_row[g * 2u + 0u];
        const uint4 r1 = W_row[g * 2u + 1u];
        const float sg = float(S_row[g]);
        half4 h[8];
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < 8u; ++m) h[m] = half4(0.0h);
        #pragma clang loop unroll(full)
        for (uint hi = 0u; hi < 2u; ++hi) {
            const uint4 rr = (hi == 0u) ? r0 : r1;
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
                const uint u = rr[c];
                const uint k_off = g * 128u + hi * 64u + c * 16u;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    const half4 w = half4(as_type<uchar4>((u >> (j * 2u)) & 0x03030303u));
                    #pragma clang loop unroll(full)
                    for (uint m = 0u; m < MT; ++m) {
                        const half4 xv = reinterpret_cast<device const half4*>(X + ulong(m) * K + k_off)[j];
                        h[m] = fma(w, xv, h[m]);
                    }
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < MT; ++m) acc[m] += gemv_g128_group_term(h[m], GS[m * ng + g], sg);
    }
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MT; ++m) {
        float v = acc[m];
        v += simd_shuffle_xor(v, 4u); v += simd_shuffle_xor(v, 2u); v += simd_shuffle_xor(v, 1u);
        if (sl == 0u) Y[m * N + row] = half(v);
    }
}

// ---------------- packed decode helpers (compile-time stream positions) ----------------
template <int J>
inline uint b243_byte_regs(uint2 q0, uint2 q1, uint2 q2, uint tail) {
    if constexpr (J < 4) return (q0.x >> (8u * uint(J))) & 0xffu;
    else if constexpr (J < 8) return (q0.y >> (8u * uint(J - 4))) & 0xffu;
    else if constexpr (J < 12) return (q1.x >> (8u * uint(J - 8))) & 0xffu;
    else if constexpr (J < 16) return (q1.y >> (8u * uint(J - 12))) & 0xffu;
    else if constexpr (J < 20) return (q2.x >> (8u * uint(J - 16))) & 0xffu;
    else if constexpr (J < 24) return (q2.y >> (8u * uint(J - 20))) & 0xffu;
    else if constexpr (J == 24) return tail & 0xffu;
    else return (tail >> 8u) & 0xffu;
}

// 4 base-243 codes starting at weight position POS (multiple of 4, 0..124) in g128 group.
template <int POS>
inline uint b243_codes_regs(uint2 q0, uint2 q1, uint2 q2, uint tail, device const uint2* lut) {
    constexpr int J = POS / 5;
    constexpr int D = POS - 5 * J;
    const uint b0 = b243_byte_regs<J>(q0, q1, q2, tail);
    const uint2 L0 = lut[b0];
    if constexpr (D == 0) {
        return L0.x;
    } else if constexpr (D == 1) {
        return L0.y;
    } else {
        const uint b1 = b243_byte_regs<J + 1>(q0, q1, q2, tail);
        const uint2 L1 = lut[b1];
        if constexpr (D == 2) return (L0.y >> 8) | (L1.x << 24);
        else if constexpr (D == 3) return (L0.y >> 16) | (L1.x << 16);
        else return (L0.y >> 24) | (L1.x << 8);
    }
}

// 4 v1 SWAR codes at weight position POS (multiple of 4, 0..124) in g128 group.
template <int POS>
inline uint v1_codes_regs(uint4 r0, uint4 r1) {
    constexpr int WI = POS / 16;
    constexpr int J = (POS - WI * 16) / 4;
    uint u;
    if constexpr (WI == 0) u = r0.x;
    else if constexpr (WI == 1) u = r0.y;
    else if constexpr (WI == 2) u = r0.z;
    else if constexpr (WI == 3) u = r0.w;
    else if constexpr (WI == 4) u = r1.x;
    else if constexpr (WI == 5) u = r1.y;
    else if constexpr (WI == 6) u = r1.z;
    else u = r1.w;
    return (u >> (2u * uint(J))) & 0x03030303u;
}

// ---------------- task-based BK=128 unpack (coalesced, half-LUT) ----------------
inline void unpack_v1_tile128(device const uint* W32, device const half* S, threadgroup half* B,
    uint stride, uint rows, uint wrow_base, uint g, uint k16, uint ng, uint tid, uint nthreads) {
    const uint total = rows * 8u;
    for (uint task = tid; task < total; task += nthreads) {
        const uint row = task >> 3;
        const uint wi = task & 7u;
        const ulong wr = ulong(wrow_base + row);
        const uint u = W32[wr * k16 + ulong(g) * 8u + wi];
        const half s = S[wr * ng + g];
        threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(B + row * stride + wi * 16u);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const uint cw = (u >> (2u * j)) & 0x03030303u;
            dst[j] = (half4(as_type<uchar4>(cw)) - 1.0h) * s;
        }
    }
}

inline void unpack_v2_tile128(device const uint* WA32, device const ushort* WB, device const half* S,
    device const uint4* lutH, threadgroup half* B, uint stride, uint rows, uint wrow_base,
    uint g, uint ng, uint tid, uint nthreads) {
    const uint nwords = rows * 6u;
    for (uint task = tid; task < nwords; task += nthreads) {
        const uint row = task / 6u;
        const uint wi = task - row * 6u;
        const ulong wr = ulong(wrow_base + row);
        const uint u = WA32[(wr * ng + g) * 6u + wi];
        const half s = S[wr * ng + g];
        const uchar4 b = as_type<uchar4>(u);
        const uint4 L0 = lutH[b.x], L1 = lutH[b.y], L2 = lutH[b.z], L3 = lutH[b.w];
        half4 w0, w1, w2, w3, w4;
        b243_word4(L0, L1, L2, L3, w0, w1, w2, w3, w4);
        threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(B + row * stride + wi * 20u);
        dst[0] = (w0 - 1.0h) * s;
        dst[1] = (w1 - 1.0h) * s;
        dst[2] = (w2 - 1.0h) * s;
        dst[3] = (w3 - 1.0h) * s;
        dst[4] = (w4 - 1.0h) * s;
    }
    for (uint row = tid; row < rows; row += nthreads) {
        const ulong wr = ulong(wrow_base + row);
        const uint tail = uint(WB[wr * ng + g]);
        const half s = S[wr * ng + g];
        const uint b0 = tail & 0xffu, b1 = (tail >> 8) & 0xffu;
        const uint4 L0 = lutH[b0], L1 = lutH[b1];
        const half4 lo0 = as_type<half4>(uint2(L0.x, L0.y));
        const half hi0 = as_type<half>(ushort(L0.z & 0xffffu));
        const half4 lo1 = as_type<half4>(uint2(L1.x, L1.y));
        const half4 wt0 = lo0;
        const half4 wt1 = half4(hi0, lo1.x, lo1.y, lo1.z);
        threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(B + row * stride + 120u);
        dst[0] = (wt0 - 1.0h) * s;
        dst[1] = (wt1 - 1.0h) * s;
    }
}

// ---------------- warp-per-row unpack (BK-param generic, coalesced loads + conflict-free TG stores) ----------------
template <int BK>
inline void unpack_v1_warp(device const uint* W32, device const half* S, threadgroup half* B,
    uint stride, uint rows, uint wrow_base, uint g, uint st, uint k16, uint ng, uint tid, uint nthreads) {
    constexpr int LPR = BK / 4;
    constexpr int RPW = 32 / LPR;
    const uint warp = tid >> 5, lane = tid & 31u;
    const uint sub = lane / uint(LPR), lin = lane % uint(LPR);
    const uint nwarps = nthreads >> 5;
    const uint wi = lin >> 2, jj = lin & 3u;
    const uint word_off = g * 8u + st * uint(BK / 16) + wi;
    for (uint row = warp * uint(RPW) + sub; row < rows; row += nwarps * uint(RPW)) {
        const ulong wr = ulong(wrow_base + row);
        const uint u = W32[wr * k16 + ulong(word_off)];
        const half s = S[wr * ng + g];
        const uint cw = (u >> (2u * jj)) & 0x03030303u;
        const half4 h = (half4(as_type<uchar4>(cw)) - 1.0h) * s;
        *reinterpret_cast<threadgroup half4*>(B + row * stride + lin * 4u) = h;
    }
}

template <int BK>
inline void unpack_v2_warp(device const uchar* WAbytes, device const ushort* WB, device const half* S,
    device const uint2* lutCode, threadgroup half* B, uint stride, uint rows, uint wrow_base,
    uint g, uint st, uint ng, uint tid, uint nthreads) {
    constexpr int LPR = BK / 4;
    constexpr int RPW = 32 / LPR;
    const uint warp = tid >> 5, lane = tid & 31u;
    const uint sub = lane / uint(LPR), lin = lane % uint(LPR);
    const uint nwarps = nthreads >> 5;
    const uint P = st * uint(BK) + lin * 4u;
    const uint J = P / 5u;
    const uint D = P - 5u * J;
    const uint shift = (D == 0u) ? 0u : 8u * (D - 1u);
    const uint msel = (D == 0u) ? 0xffffffffu : 0u;
    for (uint row = warp * uint(RPW) + sub; row < rows; row += nwarps * uint(RPW)) {
        const ulong wr = ulong(wrow_base + row);
        device const uchar* rowWA = WAbytes + (wr * ng + g) * 24u;
        const uint tail = uint(WB[wr * ng + g]);
        const uint wb0 = tail & 0xffu, wb1 = (tail >> 8u) & 0xffu;
        const uint wa0 = uint(rowWA[J]);
        const uint wa1 = uint(rowWA[J + 1u]);
        const uint b0 = (J < 24u) ? wa0 : wb0;
        const uint b1 = (J + 1u < 24u) ? wa1 : ((J + 1u == 24u) ? wb0 : wb1);
        const uint2 L0 = lutCode[b0], L1 = lutCode[b1];
        const ulong V = (ulong(L1.x) << 32) | ulong(L0.y);
        const uint cw = (L0.x & msel) | (uint(V >> shift) & ~msel);
        const half s = S[wr * ng + g];
        const half4 h = (half4(as_type<uchar4>(cw)) - 1.0h) * s;
        *reinterpret_cast<threadgroup half4*>(B + row * stride + lin * 4u) = h;
    }
}

// ---------------- compile-time unpack range / part / subtile helpers ----------------
template <int POS, int PEND, int ST, int BK, int STRIDE>
inline void unpack_v1_range(uint4 r0, uint4 r1, half s, threadgroup half* B, uint row) {
    if constexpr (POS < PEND) {
        const uint cw = v1_codes_regs<POS>(r0, r1);
        const half4 h = (half4(as_type<uchar4>(cw)) - 1.0h) * s;
        *reinterpret_cast<threadgroup half4*>(B + row * uint(STRIDE) + uint(POS - ST * BK)) = h;
        unpack_v1_range<POS + 4, PEND, ST, BK, STRIDE>(r0, r1, s, B, row);
    }
}
template <int PART, int TP, int ST, int BK, int CH, int STRIDE>
inline void unpack_v1_part(uint part, uint4 r0, uint4 r1, half s, threadgroup half* B, uint row) {
    if constexpr (PART < TP) {
        if (part == uint(PART)) {
            unpack_v1_range<ST * BK + PART * CH, ST * BK + (PART + 1) * CH, ST, BK, STRIDE>(r0, r1, s, B, row);
        } else {
            unpack_v1_part<PART + 1, TP, ST, BK, CH, STRIDE>(part, r0, r1, s, B, row);
        }
    }
}
template <int ST, int BK, int TP, int CH, int STRIDE>
inline void unpack_v1_st(uint part, uint4 r0, uint4 r1, half s, threadgroup half* B, uint row) {
    unpack_v1_part<0, TP, ST, BK, CH, STRIDE>(part, r0, r1, s, B, row);
}

template <int POS, int PEND, int ST, int BK, int STRIDE>
inline void unpack_v2_range(uint2 q0, uint2 q1, uint2 q2, uint tail, half s, device const uint2* lut,
                            threadgroup half* B, uint row) {
    if constexpr (POS < PEND) {
        const uint cw = b243_codes_regs<POS>(q0, q1, q2, tail, lut);
        const half4 h = (half4(as_type<uchar4>(cw)) - 1.0h) * s;
        *reinterpret_cast<threadgroup half4*>(B + row * uint(STRIDE) + uint(POS - ST * BK)) = h;
        unpack_v2_range<POS + 4, PEND, ST, BK, STRIDE>(q0, q1, q2, tail, s, lut, B, row);
    }
}
template <int PART, int TP, int ST, int BK, int CH, int STRIDE>
inline void unpack_v2_part(uint part, uint2 q0, uint2 q1, uint2 q2, uint tail, half s,
                           device const uint2* lut, threadgroup half* B, uint row) {
    if constexpr (PART < TP) {
        if (part == uint(PART)) {
            unpack_v2_range<ST * BK + PART * CH, ST * BK + (PART + 1) * CH, ST, BK, STRIDE>(
                q0, q1, q2, tail, s, lut, B, row);
        } else {
            unpack_v2_part<PART + 1, TP, ST, BK, CH, STRIDE>(part, q0, q1, q2, tail, s, lut, B, row);
        }
    }
}
template <int ST, int BK, int TP, int CH, int STRIDE>
inline void unpack_v2_st(uint part, uint2 q0, uint2 q1, uint2 q2, uint tail, half s,
                         device const uint2* lut, threadgroup half* B, uint row) {
    unpack_v2_part<0, TP, ST, BK, CH, STRIDE>(part, q0, q1, q2, tail, s, lut, B, row);
}

// ---------------- SGMMA kernel impl (BM=8 padded) ----------------
template <int BN, int BK, int NSG>
inline void sgmma_v1_impl(
    device const half* X, device const uint4* W, device const half* S, device half* Y,
    constant P& p, threadgroup half* B, uint tid, uint2 tg
) {
    constexpr int NT = BN / (8 * NSG);
    constexpr int NTH = NSG * 32;
    constexpr int TP = NTH / BN;
    constexpr int CH = BK / TP;
    constexpr int NST = 128 / BK;
    constexpr int STRIDE = (BN * BK <= 8192) ? (BK + 4) : BK;
    const int n0 = int(tg.x) * BN;
    const uint K = uint(p.K), ng = uint(p.ng), N = uint(p.N);
    const uint sg = tid >> 5, lane = tid & 31;
    const uint row = tid % uint(BN);
    const uint part = tid / uint(BN);
    simdgroup_matrix<float, 8, 8> acc[NT];
    #pragma clang loop unroll(full)
    for (int i = 0; i < NT; ++i) acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    device const uint4* Wrow = W + ulong(n0 + int(row)) * (ng * 2u);
    device const half* Srow = S + ulong(n0 + int(row)) * ng;
    for (uint g = 0u; g < ng; ++g) {
        uint4 r0 = uint4(0u), r1 = uint4(0u);
        half s = 0.0h;
        if constexpr (BK != 128) {
            r0 = Wrow[g * 2u + 0u];
            r1 = Wrow[g * 2u + 1u];
            s = Srow[g];
        }
        #pragma clang loop unroll(full)
        for (int st = 0; st < NST; ++st) {
            if constexpr (BK == 128) {
                if (st == 0) {
                    device const uint* W32 = reinterpret_cast<device const uint*>(W);
                    unpack_v1_tile128(W32, S, B, uint(STRIDE), uint(BN), uint(n0),
                                      g, K / 16u, ng, tid, uint(NTH));
                }
            } else {
                if (st == 0) unpack_v1_st<0, BK, TP, CH, STRIDE>(part, r0, r1, s, B, row);
                if constexpr (NST > 1) { if (st == 1) unpack_v1_st<1, BK, TP, CH, STRIDE>(part, r0, r1, s, B, row); }
                if constexpr (NST > 2) { if (st == 2) unpack_v1_st<2, BK, TP, CH, STRIDE>(part, r0, r1, s, B, row); }
                if constexpr (NST > 3) { if (st == 3) unpack_v1_st<3, BK, TP, CH, STRIDE>(part, r0, r1, s, B, row); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (int kk = 0; kk < BK; kk += 8) {
                simdgroup_matrix<half, 8, 8> af;
                simdgroup_load(af, X + ulong(g * 128u + uint(st * BK + kk)), ulong(K));
                #pragma clang loop unroll(full)
                for (int nt = 0; nt < NT; ++nt) {
                    simdgroup_matrix<half, 8, 8> bf;
                    simdgroup_load(bf, B + (sg * uint(BN / NSG) + uint(nt * 8)) * uint(STRIDE) + uint(kk),
                                   ulong(STRIDE), ulong2(0), true);
                    simdgroup_multiply_accumulate(acc[nt], af, bf, acc[nt]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    // epilogue via reused B memory as float scratch [8][BN]
    threadgroup float* scratch = reinterpret_cast<threadgroup float*>(B);
    #pragma clang loop unroll(full)
    for (int nt = 0; nt < NT; ++nt)
        simdgroup_store(acc[nt], scratch + (sg * uint(BN / NSG) + uint(nt * 8)), ulong(BN));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(tid); idx < 8 * BN; idx += NTH) {
        const int m = idx / BN, c = idx - m * BN;
        Y[ulong(m) * N + ulong(n0 + c)] = half(scratch[idx]);
    }
}

template <int BN, int BK, int NSG>
inline void sgmma_v2_impl(
    device const half* X, device const uint2* WA, device const ushort* WB, device const half* S,
    device half* Y, device const uint2* lut, device const uint4* lutH, constant P& p,
    threadgroup half* B, uint tid, uint2 tg
) {
    constexpr int NT = BN / (8 * NSG);
    constexpr int NTH = NSG * 32;
    constexpr int TP = NTH / BN;
    constexpr int CH = BK / TP;
    constexpr int NST = 128 / BK;
    constexpr int STRIDE = (BN * BK <= 8192) ? (BK + 4) : BK;
    const int n0 = int(tg.x) * BN;
    const uint K = uint(p.K), ng = uint(p.ng), N = uint(p.N);
    const uint sg = tid >> 5, lane = tid & 31;
    const uint row = tid % uint(BN);
    const uint part = tid / uint(BN);
    simdgroup_matrix<float, 8, 8> acc[NT];
    #pragma clang loop unroll(full)
    for (int i = 0; i < NT; ++i) acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint wrow = uint(n0) + row;
    for (uint g = 0u; g < ng; ++g) {
        uint2 q0 = uint2(0u), q1 = uint2(0u), q2 = uint2(0u);
        uint tail = 0u;
        half s = 0.0h;
        if constexpr (BK != 128) {
            const ulong gidx = (ulong(wrow) * ng + g) * 3u;
            q0 = WA[gidx + 0u]; q1 = WA[gidx + 1u]; q2 = WA[gidx + 2u];
            tail = uint(WB[ulong(wrow) * ng + g]);
            s = S[ulong(wrow) * ng + g];
        }
        #pragma clang loop unroll(full)
        for (int st = 0; st < NST; ++st) {
            if constexpr (BK == 128) {
                if (st == 0) {
                    device const uint* WA32 = reinterpret_cast<device const uint*>(WA);
                    unpack_v2_tile128(WA32, WB, S, lutH, B, uint(STRIDE), uint(BN), uint(n0),
                                      g, ng, tid, uint(NTH));
                }
            } else {
                if (st == 0) unpack_v2_st<0, BK, TP, CH, STRIDE>(part, q0, q1, q2, tail, s, lut, B, row);
                if constexpr (NST > 1) { if (st == 1) unpack_v2_st<1, BK, TP, CH, STRIDE>(part, q0, q1, q2, tail, s, lut, B, row); }
                if constexpr (NST > 2) { if (st == 2) unpack_v2_st<2, BK, TP, CH, STRIDE>(part, q0, q1, q2, tail, s, lut, B, row); }
                if constexpr (NST > 3) { if (st == 3) unpack_v2_st<3, BK, TP, CH, STRIDE>(part, q0, q1, q2, tail, s, lut, B, row); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (int kk = 0; kk < BK; kk += 8) {
                simdgroup_matrix<half, 8, 8> af;
                simdgroup_load(af, X + ulong(g * 128u + uint(st * BK + kk)), ulong(K));
                #pragma clang loop unroll(full)
                for (int nt = 0; nt < NT; ++nt) {
                    simdgroup_matrix<half, 8, 8> bf;
                    simdgroup_load(bf, B + (sg * uint(BN / NSG) + uint(nt * 8)) * uint(STRIDE) + uint(kk),
                                   ulong(STRIDE), ulong2(0), true);
                    simdgroup_multiply_accumulate(acc[nt], af, bf, acc[nt]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup float* scratch = reinterpret_cast<threadgroup float*>(B);
    #pragma clang loop unroll(full)
    for (int nt = 0; nt < NT; ++nt)
        simdgroup_store(acc[nt], scratch + (sg * uint(BN / NSG) + uint(nt * 8)), ulong(BN));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(tid); idx < 8 * BN; idx += NTH) {
        const int m = idx / BN, c = idx - m * BN;
        Y[ulong(m) * N + ulong(n0 + c)] = half(scratch[idx]);
    }
}

template <int BN, int BK, int NSG>
inline void sgmma_dense_impl(
    device const half* X, device const half* W, device half* Y, constant P& p,
    threadgroup half* B, uint tid, uint2 tg
) {
    constexpr int NT = BN / (8 * NSG);
    constexpr int NTH = NSG * 32;
    constexpr int STRIDE = (BN * BK <= 8192) ? (BK + 4) : BK;
    const int n0 = int(tg.x) * BN;
    const uint K = uint(p.K), N = uint(p.N);
    const uint sg = tid >> 5;
    simdgroup_matrix<float, 8, 8> acc[NT];
    #pragma clang loop unroll(full)
    for (int i = 0; i < NT; ++i) acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint chunks = uint(BN) * uint(BK) / 8u;
    for (uint k0 = 0u; k0 < K; k0 += uint(BK)) {
        for (uint idx = tid; idx < chunks; idx += uint(NTH)) {
            const uint r = idx / (uint(BK) / 8u);
            const uint c = idx - r * (uint(BK) / 8u);
            const uint4 v = *reinterpret_cast<device const uint4*>(W + ulong(n0 + int(r)) * K + k0 + c * 8u);
            *reinterpret_cast<threadgroup uint4*>(B + r * uint(STRIDE) + c * 8u) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (int kk = 0; kk < BK; kk += 8) {
            simdgroup_matrix<half, 8, 8> af;
            simdgroup_load(af, X + ulong(k0 + uint(kk)), ulong(K));
            #pragma clang loop unroll(full)
            for (int nt = 0; nt < NT; ++nt) {
                simdgroup_matrix<half, 8, 8> bf;
                simdgroup_load(bf, B + (sg * uint(BN / NSG) + uint(nt * 8)) * uint(STRIDE) + uint(kk),
                               ulong(STRIDE), ulong2(0), true);
                simdgroup_multiply_accumulate(acc[nt], af, bf, acc[nt]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* scratch = reinterpret_cast<threadgroup float*>(B);
    #pragma clang loop unroll(full)
    for (int nt = 0; nt < NT; ++nt)
        simdgroup_store(acc[nt], scratch + (sg * uint(BN / NSG) + uint(nt * 8)), ulong(BN));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(tid); idx < 8 * BN; idx += NTH) {
        const int m = idx / BN, c = idx - m * BN;
        Y[ulong(m) * N + ulong(n0 + c)] = half(scratch[idx]);
    }
}

// ---------------- MPP narrow OTF impls ----------------
// FMT: 0 = v1 2-bit g128, 1 = v2 Base-243.  Buffers: 0 X, 1 Wraw, 2 WB, 3 S, 4 Y, 5 lut, 6 P.
template <int BM, int BN, int BK, int NSG, int FMT, bool TRANSPOSED>
inline void mpp_otf_impl(
    device const half* X, device const uchar* Wraw, device const ushort* WB, device const half* S,
    device half* Y, device const uint2* lut, device const uint4* lutH, constant P& p,
    threadgroup half* B, uint tid, uint2 tg
) {
    constexpr int NTH = NSG * 32;
    constexpr int ROWS = TRANSPOSED ? BM : BN;
    constexpr int TP = NTH / ROWS;
    constexpr int CH = BK / TP;
    constexpr int NST = 128 / BK;
    constexpr int STRIDE = BK;
    const uint K = uint(p.K), ng = uint(p.ng), N = uint(p.N), M = uint(p.M);
    const uint sg = tid >> 5, lane = tid & 31;
    const uint row = tid % uint(ROWS);
    const uint part = tid / uint(ROWS);
    const int n0w = TRANSPOSED ? int(tg.x) * BM : int(tg.x) * BN;
    // Tensor variables. Standard: A = X[BM,K] device, B = B_tg[BK,BN].
    // Transposed: A = B_tg[BK,BM] (weights), B = X[K,BN] device (tokens padded to BN).
    auto tY = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        Y, dextents<int32_t, 2>(int(N), int(M)));
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    if constexpr (!TRANSPOSED) {
        auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device half*>(X), dextents<int32_t, 2>(int(K), int(M)));
        auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
            B, dextents<int32_t, 2>(BK, BN));
        auto mA0 = tA.slice(0, 0);
        auto mY = tY.slice(n0w, 0);
        auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;
        device const uint4* W1 = reinterpret_cast<device const uint4*>(Wraw);
        device const uint2* WA = reinterpret_cast<device const uint2*>(Wraw);
        const uint wrow = uint(n0w) + row;
        for (uint g = 0u; g < ng; ++g) {
            uint4 r0 = uint4(0u), r1 = uint4(0u);
            uint2 q0 = uint2(0u), q1 = uint2(0u), q2 = uint2(0u);
            uint tail = 0u;
            half s = 0.0h;
            if constexpr (BK != 128) {
                if constexpr (FMT == 0) {
                    device const uint4* Wrow = W1 + ulong(wrow) * (ng * 2u);
                    r0 = Wrow[g * 2u + 0u]; r1 = Wrow[g * 2u + 1u];
                    s = S[ulong(wrow) * ng + g];
                } else {
                    const ulong gidx = (ulong(wrow) * ng + g) * 3u;
                    q0 = WA[gidx + 0u]; q1 = WA[gidx + 1u]; q2 = WA[gidx + 2u];
                    tail = uint(WB[ulong(wrow) * ng + g]);
                    s = S[ulong(wrow) * ng + g];
                }
            }
            #pragma clang loop unroll(full)
            for (int st = 0; st < NST; ++st) {
                if constexpr (BK == 128) {
                    if (st == 0) {
                        if constexpr (FMT == 0) {
                            device const uint* W32 = reinterpret_cast<device const uint*>(Wraw);
                            unpack_v1_tile128(W32, S, B, uint(STRIDE), uint(ROWS), uint(n0w),
                                              g, K / 16u, ng, tid, uint(NTH));
                        } else {
                            device const uint* WA32 = reinterpret_cast<device const uint*>(Wraw);
                            unpack_v2_tile128(WA32, WB, S, lutH, B, uint(STRIDE), uint(ROWS), uint(n0w),
                                              g, ng, tid, uint(NTH));
                        }
                    }
                } else {
                    if constexpr (FMT == 0) {
                        if (st == 0) unpack_v1_st<0, BK, TP, CH, STRIDE>(part, r0, r1, s, B, row);
                        if constexpr (NST > 1) { if (st == 1) unpack_v1_st<1, BK, TP, CH, STRIDE>(part, r0, r1, s, B, row); }
                        if constexpr (NST > 2) { if (st == 2) unpack_v1_st<2, BK, TP, CH, STRIDE>(part, r0, r1, s, B, row); }
                        if constexpr (NST > 3) { if (st == 3) unpack_v1_st<3, BK, TP, CH, STRIDE>(part, r0, r1, s, B, row); }
                    } else {
                        if (st == 0) unpack_v2_st<0, BK, TP, CH, STRIDE>(part, q0, q1, q2, tail, s, lut, B, row);
                        if constexpr (NST > 1) { if (st == 1) unpack_v2_st<1, BK, TP, CH, STRIDE>(part, q0, q1, q2, tail, s, lut, B, row); }
                        if constexpr (NST > 2) { if (st == 2) unpack_v2_st<2, BK, TP, CH, STRIDE>(part, q0, q1, q2, tail, s, lut, B, row); }
                        if constexpr (NST > 3) { if (st == 3) unpack_v2_st<3, BK, TP, CH, STRIDE>(part, q0, q1, q2, tail, s, lut, B, row); }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto mA = tA.slice(int(g * 128u) + st * BK, 0);
                op.run(mA, tB, acc);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        auto out_h = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), half>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < out_h.get_capacity(); ++i) if (out_h.is_valid_element(i)) out_h[i] = half(acc[i]);
        out_h.store(mY);
    } else {
        auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
            B, dextents<int32_t, 2>(BK, BM));
        auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            const_cast<device half*>(X), dextents<int32_t, 2>(int(K), int(M)));
        auto mA0 = tA.slice(0, 0);
        auto mB0 = tB.slice(0, 0);
        auto mY = tY.slice(n0w, 0);
        auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;
        device const uint4* W1 = reinterpret_cast<device const uint4*>(Wraw);
        device const uint2* WA = reinterpret_cast<device const uint2*>(Wraw);
        const uint wrow = uint(n0w) + row;
        for (uint g = 0u; g < ng; ++g) {
            uint4 r0 = uint4(0u), r1 = uint4(0u);
            uint2 q0 = uint2(0u), q1 = uint2(0u), q2 = uint2(0u);
            uint tail = 0u;
            half s = 0.0h;
            if constexpr (BK != 128) {
                if constexpr (FMT == 0) {
                    device const uint4* Wrow = W1 + ulong(wrow) * (ng * 2u);
                    r0 = Wrow[g * 2u + 0u]; r1 = Wrow[g * 2u + 1u];
                    s = S[ulong(wrow) * ng + g];
                } else {
                    const ulong gidx = (ulong(wrow) * ng + g) * 3u;
                    q0 = WA[gidx + 0u]; q1 = WA[gidx + 1u]; q2 = WA[gidx + 2u];
                    tail = uint(WB[ulong(wrow) * ng + g]);
                    s = S[ulong(wrow) * ng + g];
                }
            }
            #pragma clang loop unroll(full)
            for (int st = 0; st < NST; ++st) {
                if constexpr (BK == 128) {
                    if (st == 0) {
                        if constexpr (FMT == 0) {
                            device const uint* W32 = reinterpret_cast<device const uint*>(Wraw);
                            unpack_v1_tile128(W32, S, B, uint(STRIDE), uint(ROWS), uint(n0w),
                                              g, K / 16u, ng, tid, uint(NTH));
                        } else {
                            device const uint* WA32 = reinterpret_cast<device const uint*>(Wraw);
                            unpack_v2_tile128(WA32, WB, S, lutH, B, uint(STRIDE), uint(ROWS), uint(n0w),
                                              g, ng, tid, uint(NTH));
                        }
                    }
                } else {
                    if constexpr (FMT == 0) {
                        if (st == 0) unpack_v1_st<0, BK, TP, CH, STRIDE>(part, r0, r1, s, B, row);
                        if constexpr (NST > 1) { if (st == 1) unpack_v1_st<1, BK, TP, CH, STRIDE>(part, r0, r1, s, B, row); }
                        if constexpr (NST > 2) { if (st == 2) unpack_v1_st<2, BK, TP, CH, STRIDE>(part, r0, r1, s, B, row); }
                        if constexpr (NST > 3) { if (st == 3) unpack_v1_st<3, BK, TP, CH, STRIDE>(part, r0, r1, s, B, row); }
                    } else {
                        if (st == 0) unpack_v2_st<0, BK, TP, CH, STRIDE>(part, q0, q1, q2, tail, s, lut, B, row);
                        if constexpr (NST > 1) { if (st == 1) unpack_v2_st<1, BK, TP, CH, STRIDE>(part, q0, q1, q2, tail, s, lut, B, row); }
                        if constexpr (NST > 2) { if (st == 2) unpack_v2_st<2, BK, TP, CH, STRIDE>(part, q0, q1, q2, tail, s, lut, B, row); }
                        if constexpr (NST > 3) { if (st == 3) unpack_v2_st<3, BK, TP, CH, STRIDE>(part, q0, q1, q2, tail, s, lut, B, row); }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto mB = tB.slice(int(g * 128u) + st * BK, 0);
                op.run(tA, mB, acc);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        auto out_h = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), half>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < out_h.get_capacity(); ++i) if (out_h.is_valid_element(i)) out_h[i] = half(acc[i]);
        out_h.store(mY);
    }
}
)METAL";

// Kernel entry source for scalar + sgmma (all configs).
static std::string build_main_src(const std::vector<std::pair<int,int>>& sg_cfgs) {
    std::string s = kMetalCommon;
    s += R"METAL(
#define DEF_SC_B243(NAME, MT) \
kernel void NAME(device const half* X [[buffer(0)]], device const uint2* WA [[buffer(1)]], \
    device const ushort* WB [[buffer(2)]], device const half* S [[buffer(3)]], \
    device half* Y [[buffer(4)]], device const float* GS [[buffer(5)]], \
    device const uint4* lut [[buffer(6)]], constant P& p [[buffer(7)]], \
    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) { \
    const uint sg = tid >> 5, lane = tid & 31; \
    const uint row = tg.x * 8u + sg * 4u + (lane >> 3); \
    scalar_b243_impl<MT>(X, WA, WB, S, Y, GS, lut, p, row, lane & 7u); \
}
DEF_SC_B243(scalar_b243_m4, 4u)
DEF_SC_B243(scalar_b243_m6, 6u)
DEF_SC_B243(scalar_b243_m8, 8u)

#define DEF_SC_V1(NAME, MT) \
kernel void NAME(device const half* X [[buffer(0)]], device const uint4* W [[buffer(1)]], \
    device const half* S [[buffer(2)]], device half* Y [[buffer(3)]], \
    device const float* GS [[buffer(4)]], constant P& p [[buffer(5)]], \
    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) { \
    const uint sg = tid >> 5, lane = tid & 31; \
    const uint row = tg.x * 8u + sg * 4u + (lane >> 3); \
    scalar_v1_impl<MT>(X, W, S, Y, GS, p, row, lane & 7u); \
}
DEF_SC_V1(scalar_v1_m4, 4u)
DEF_SC_V1(scalar_v1_m6, 6u)
DEF_SC_V1(scalar_v1_m8, 8u)

#define DEF_SG_V1(NAME, BN, BK, NSG) \
kernel void NAME(device const half* X [[buffer(0)]], device const uint4* W [[buffer(1)]], \
    device const half* S [[buffer(2)]], device half* Y [[buffer(3)]], \
    constant P& p [[buffer(4)]], uint tid [[thread_index_in_threadgroup]], \
    uint2 tg [[threadgroup_position_in_grid]]) { \
    constexpr int STRIDE = (BN * BK <= 8192) ? (BK + 4) : BK; \
    constexpr int U4 = (BN * STRIDE * 2 + 15) / 16; \
    threadgroup uint4 Braw[U4]; \
    sgmma_v1_impl<BN, BK, NSG>(X, W, S, Y, p, reinterpret_cast<threadgroup half*>(Braw), tid, tg); \
}
#define DEF_SG_V2(NAME, BN, BK, NSG) \
kernel void NAME(device const half* X [[buffer(0)]], device const uint2* WA [[buffer(1)]], \
    device const ushort* WB [[buffer(2)]], device const half* S [[buffer(3)]], \
    device half* Y [[buffer(4)]], constant P& p [[buffer(5)]], \
    device const uint2* lut [[buffer(6)]], device const uint4* lutH [[buffer(7)]], \
    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) { \
    constexpr int STRIDE = (BN * BK <= 8192) ? (BK + 4) : BK; \
    constexpr int U4 = (BN * STRIDE * 2 + 15) / 16; \
    threadgroup uint4 Braw[U4]; \
    sgmma_v2_impl<BN, BK, NSG>(X, WA, WB, S, Y, lut, lutH, p, reinterpret_cast<threadgroup half*>(Braw), tid, tg); \
}
#define DEF_SG_DENSE(NAME, BN, BK, NSG) \
kernel void NAME(device const half* X [[buffer(0)]], device const half* W [[buffer(1)]], \
    device half* Y [[buffer(2)]], constant P& p [[buffer(3)]], \
    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) { \
    constexpr int STRIDE = (BN * BK <= 8192) ? (BK + 4) : BK; \
    constexpr int U4 = (BN * STRIDE * 2 + 15) / 16; \
    threadgroup uint4 Braw[U4]; \
    sgmma_dense_impl<BN, BK, NSG>(X, W, Y, p, reinterpret_cast<threadgroup half*>(Braw), tid, tg); \
}
)METAL";
    char buf[256];
    for (auto& c : sg_cfgs) {
        int bn = c.first, bk = c.second;
        for (int nsg : {4, 8}) {
            if (bn < 8 * nsg) continue;
            std::snprintf(buf, sizeof(buf), "DEF_SG_V1(sg_v1_bn%d_bk%d_nsg%d, %d, %d, %d)\n", bn, bk, nsg, bn, bk, nsg);
            s += buf;
            std::snprintf(buf, sizeof(buf), "DEF_SG_V2(sg_v2_bn%d_bk%d_nsg%d, %d, %d, %d)\n", bn, bk, nsg, bn, bk, nsg);
            s += buf;
            std::snprintf(buf, sizeof(buf), "DEF_SG_DENSE(sg_dense_bn%d_bk%d_nsg%d, %d, %d, %d)\n", bn, bk, nsg, bn, bk, nsg);
            s += buf;
        }
    }
    return s;
}

// MPP OTF kernel source for one config.
static std::string build_mpp_src(int BM, int BN, int BK, int NSG, int FMT, bool transposed) {
    std::string s = kMetalCommon;
    char buf[512];
    s += "\nkernel void mpp_otf(device const half* X [[buffer(0)]], device const uchar* Wraw [[buffer(1)]], "
         "device const ushort* WB [[buffer(2)]], device const half* S [[buffer(3)]], "
         "device half* Y [[buffer(4)]], device const uint2* lut [[buffer(5)]], "
         "device const uint4* lutH [[buffer(7)]], constant P& p [[buffer(6)]], "
         "uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {\n";
    std::snprintf(buf, sizeof(buf), "  constexpr int ROWS = %s ? %d : %d;\n", transposed ? "true" : "false", BM, BN);
    s += buf;
    std::snprintf(buf, sizeof(buf), "  threadgroup uint4 Braw[(ROWS * %d * 2 + 15) / 16];\n", BK);
    s += buf;
    std::snprintf(buf, sizeof(buf), "  mpp_otf_impl<%d, %d, %d, %d, %d, %s>(X, Wraw, WB, S, Y, lut, lutH, p, "
                  "reinterpret_cast<threadgroup half*>(Braw), tid, tg);\n}\n",
                  BM, BN, BK, NSG, FMT, transposed ? "true" : "false");
    s += buf;
    return s;
}

// ---------------------------------------------------------------------------
// Host benchmark
// ---------------------------------------------------------------------------
struct Shape {
    const char* name;
    int N, K, layers;
};
static const Shape kShapes[7] = {
    {"gu_proj",   34816,  5120, 64},
    {"down_proj",  5120, 17408, 64},
    {"in_qkv",    10240,  5120, 48},
    {"in_z",       6144,  5120, 48},
    {"out_proj",   5120,  6144, 48},
    {"qkv_proj",  14336,  5120, 16},
    {"o_proj",     5120,  6144, 16},
};

struct RowResult {
    std::string variant, fmt;
    int M = 0;
    bool compile_ok = true;
    std::string status = "OK";
    double proj_ms[7] = {0,0,0,0,0,0,0};
    double total_ms = 0, tops = 0;
    double per_call_ms[7] = {0,0,0,0,0,0,0};
};

static std::vector<RowResult> g_rows;
static std::vector<ProbeResult> g_probes;

template <typename F>
static double measure_cb(id<MTLCommandQueue> q, int warm, int reps, F&& encode, bool& ok) {
    ok = true;
    for (int i = 0; i < warm; ++i) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            encode(e);
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) ok = false;
        }
    }
    std::vector<double> v;
    for (int i = 0; i < reps; ++i) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            encode(e);
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) ok = false;
            v.push_back(([cb GPUEndTime] - [cb GPUStartTime]) * 1e3);
        }
    }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static double shape_flops(int M, int idx) {
    return 2.0 * double(M) * double(kShapes[idx].N) * double(kShapes[idx].K) * double(kShapes[idx].layers);
}

struct FmtBufs {
    id<MTLBuffer> A[7], B[7], S[7];
    size_t strideA[7] = {0}, strideB[7] = {0}, strideS[7] = {0};
};

static FmtBufs alloc_format(id<MTLDevice> dev, int fmt) {
    FmtBufs f;
    uint16_t scBits = 0;
    { _Float16 h = (_Float16)0.01f; std::memcpy(&scBits, &h, 2); }
    for (int i = 0; i < 7; ++i) {
        const Shape& sh = kShapes[i];
        const size_t ng = size_t(sh.K / 128);
        const size_t Ntot = size_t(sh.N) * size_t(sh.layers);
        if (fmt == 1) { // v2 Base-243
            f.strideA[i] = size_t(sh.N) * ng * 24; // WA bytes per layer
            f.strideB[i] = size_t(sh.N) * ng * 2;
            f.strideS[i] = size_t(sh.N) * ng * 2;
            f.A[i] = mk_buf(dev, f.strideA[i] * sh.layers + 64, 0);
            f.B[i] = mk_buf(dev, f.strideB[i] * sh.layers + 64, 0);
            f.S[i] = mk_buf(dev, f.strideS[i] * sh.layers + 64, 0);
            fill_u64(f.A[i], 0x0706050403020100ull);
            fill_u64(f.B[i], 0x0000000000000000ull);
            fill_half_const(f.S[i], scBits);
        } else { // v1
            f.strideA[i] = size_t(sh.N) * (size_t(sh.K) / 4); // W bytes per layer
            f.strideS[i] = size_t(sh.N) * ng * 2;
            f.A[i] = mk_buf(dev, f.strideA[i] * sh.layers + 64, 0);
            f.B[i] = nil;
            f.S[i] = mk_buf(dev, f.strideS[i] * sh.layers + 64, 0);
            fill_u64(f.A[i], 0x0706050403020100ull);
            fill_half_const(f.S[i], scBits);
        }
        (void)Ntot;
    }
    return f;
}

static void free_format(FmtBufs& f) {
    for (int i = 0; i < 7; ++i) { f.A[i] = nil; f.B[i] = nil; f.S[i] = nil; }
}

// Single-projection benchmark across layers (encodes `layers` dispatches in one CB).
template <typename Enc>
static double bench_shape(id<MTLCommandQueue> q, int idx, Enc&& encLayer, bool& ok) {
    return measure_cb(q, 1, 5, [&](id<MTLComputeCommandEncoder> e) {
        for (int l = 0; l < kShapes[idx].layers; ++l) encLayer(e, l);
    }, ok);
}

int main(int argc, char** argv) {
    @autoreleasepool {
        bool do_probe = false, do_bench = false, fixed_probe = false, only_scalar = false, compile_test = false;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--probe") == 0) do_probe = true;
            else if (std::strcmp(argv[i], "--fixed-probe") == 0) { do_probe = true; fixed_probe = true; }
            else if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
            else if (std::strcmp(argv[i], "--all") == 0) { do_probe = true; do_bench = true; }
            else if (std::strcmp(argv[i], "--scalar") == 0) only_scalar = true;
            else if (std::strcmp(argv[i], "--compile-test") == 0) compile_test = true;
        }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { std::fprintf(stderr, "NO_DEVICE\n"); return 1; }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        std::printf("ENV device=%s macOS=%s unified=%d maxBuf=%.2fGB maxWorkingSet=%.2fGB\n",
                    [[dev name] UTF8String],
                    [[[NSProcessInfo processInfo] operatingSystemVersionString] UTF8String],
                    (int)[dev hasUnifiedMemory], double([dev maxBufferLength]) / 1e9,
                    double([dev recommendedMaxWorkingSetSize]) / 1e9);
        if (do_probe) run_probe_geoms(dev, q, g_probes, fixed_probe);
        if (!do_bench && !compile_test) return 0;

        // LUT buffers
        id<MTLBuffer> lutB243 = nil, lutCode = nil;
        {
            std::vector<uint16_t> lut(256 * 8, 0);
            for (uint32_t b = 0; b < 256; ++b) {
                uint32_t v = b;
                for (int i = 0; i < 5; ++i) {
                    uint32_t d = (b < 243u) ? (v % 3u) : 0u; v /= 3u;
                    _Float16 h = (_Float16)float(d); uint16_t hb; std::memcpy(&hb, &h, 2);
                    lut[b * 8 + i] = hb;
                }
            }
            lutB243 = [dev newBufferWithBytes:lut.data() length:lut.size() * 2 options:MTLResourceStorageModeShared];
            std::vector<uint32_t> lc(256 * 2, 0);
            for (uint32_t b = 0; b < 256; ++b) {
                uint32_t v = b, c[5];
                for (int i = 0; i < 5; ++i) { c[i] = (b < 243u) ? (v % 3u) : 0u; v /= 3u; }
                lc[b * 2 + 0] = c[0] | (c[1] << 8) | (c[2] << 16) | (c[3] << 24);
                lc[b * 2 + 1] = c[1] | (c[2] << 8) | (c[3] << 16) | (c[4] << 24);
            }
            lutCode = [dev newBufferWithBytes:lc.data() length:lc.size() * 4 options:MTLResourceStorageModeShared];
        }
        // GS buffer (scalar group sums)
        id<MTLBuffer> gsBuf = mk_buf(dev, size_t(8) * 136 * 4, 0);
        { float* gp = (float*)[gsBuf contents]; for (size_t i = 0; i < 8 * 136; ++i) gp[i] = 0.02f * float(i % 7); }

        // X / Y per shape (max 32 padded rows)
        id<MTLBuffer> Xbuf[7], Ybuf[7];
        uint16_t xbits = 0;
        { _Float16 h = (_Float16)0.03125f; std::memcpy(&xbits, &h, 2); }
        for (int i = 0; i < 7; ++i) {
            Xbuf[i] = mk_buf(dev, size_t(32) * kShapes[i].K * 2, 0);
            Ybuf[i] = mk_buf(dev, size_t(32) * kShapes[i].N * 2, 0);
            fill_half_const(Xbuf[i], xbits);
        }
        auto zero_tail_X = [&](int M) {
            for (int i = 0; i < 7; ++i) {
                uint16_t* xp = (uint16_t*)[Xbuf[i] contents];
                const size_t K = size_t(kShapes[i].K);
                for (int r = 0; r < 8; ++r) {
                    const uint16_t v = (r < M) ? xbits : 0u;
                    uint16_t* rowp = xp + size_t(r) * K;
                    std::memset(rowp, 0, K * 2);
                    if (v) {
                        uint64_t pat = (uint64_t(v) << 48) | (uint64_t(v) << 32) |
                                       (uint64_t(v) << 16) | uint64_t(v);
                        uint64_t* p64 = (uint64_t*)rowp;
                        for (size_t k = 0; k < K / 4; ++k) p64[k] = pat;
                    }
                }
            }
        };

        // SGMMA configs (BN,BK)
        std::vector<std::pair<int,int>> sg_cfgs = {
            {32,32},{32,64},{32,128},
            {64,32},{64,64},{64,128},
            {128,32},{128,64},{128,128}
        };
        std::string err; double comp_ms = 0;
        std::string mainSrc = build_main_src(sg_cfgs);
        double t0 = now_ms();
        id<MTLLibrary> mainLib = compile_lib(dev, mainSrc, MTLLanguageVersion4_1, err, comp_ms);
        std::printf("MAIN_LIB compile=%s (%.0f ms, %.1f KB src) err=%s\n",
                    mainLib ? "OK" : "FAIL", comp_ms, mainSrc.size() / 1024.0, err.substr(0, 500).c_str());
        if (!mainLib) return 1;
        if (compile_test) {
            const char* kn[] = {"scalar_b243_m4","scalar_b243_m6","scalar_b243_m8",
                                "scalar_v1_m4","scalar_v1_m6","scalar_v1_m8"};
            for (auto n : kn) { std::string pe; auto ps = make_pso(dev, mainLib, n, pe); std::printf("PSO %-22s %s %s\n", n, ps?"OK":"FAIL", pe.substr(0,120).c_str()); }
            for (auto& cfg : sg_cfgs) for (int nsg : {4,8}) {
                if (cfg.first < 8*nsg) continue;
                for (int fmtid : {0,1}) {
                    char n[128]; std::snprintf(n,sizeof(n),"sg_%s_bn%d_bk%d_nsg%d", fmtid?"v2":"v1", cfg.first, cfg.second, nsg);
                    std::string pe; auto ps = make_pso(dev, mainLib, n, pe);
                    std::printf("PSO %-28s %s %s\n", n, ps?"OK":"FAIL", pe.substr(0,160).c_str());
                }
                char n[128]; std::snprintf(n,sizeof(n),"sg_dense_bn%d_bk%d_nsg%d", cfg.first, cfg.second, nsg);
                std::string pe; auto ps = make_pso(dev, mainLib, n, pe);
                std::printf("PSO %-28s %s %s\n", n, ps?"OK":"FAIL", pe.substr(0,160).c_str());
            }
            for (auto& mc : std::vector<std::array<int,5>>{{8,64,64,4,0},{8,64,128,4,0},{64,8,64,4,1},{128,8,64,4,1}}) {
                std::string ms = build_mpp_src(mc[0],mc[1],mc[2],mc[3],1,mc[4]!=0);
                std::string me; double mm=0; auto ml = compile_lib(dev, ms, MTLLanguageVersion4_1, me, mm);
                std::printf("MPP_SRC bm%d bn%d bk%d nsg%d tr%d compile=%s (%.0fms) %s\n", mc[0],mc[1],mc[2],mc[3],mc[4], ml?"OK":"FAIL", mm, me.substr(0,300).c_str());
                if (ml) { std::string pe; auto ps=make_pso(dev,ml,"mpp_otf",pe); std::printf("  PSO %s %s\n", ps?"OK":"FAIL", pe.substr(0,200).c_str()); }
            }
            return 0;
        }

        // Track best sgmma config per (fmt,M)
        struct Best { double ms = 1e30; std::string cfg; int bn = 0, bk = 0, nsg = 0; };
        Best bestSg[2][9];

        for (int fi = 0; fi < 2; ++fi) {
            const int fmt = fi; // 0 = v1 BQ350001, 1 = v2 BQ350002
            FmtBufs fb = alloc_format(dev, fmt);
            // ---------- scalar baseline ----------
            for (int M : {4, 6, 8}) {
                RowResult rr; rr.fmt = fmt == 0 ? "v1" : "v2"; rr.M = M;
                rr.variant = rr.fmt + "_scalar";
                zero_tail_X(M);
                int32_t pv[4] = {M, 0, 0, 0};
                const char* kname = fmt == 0 ? (M == 4 ? "scalar_v1_m4" : M == 6 ? "scalar_v1_m6" : "scalar_v1_m8")
                                             : (M == 4 ? "scalar_b243_m4" : M == 6 ? "scalar_b243_m6" : "scalar_b243_m8");
                std::string perr;
                id<MTLComputePipelineState> ps = make_pso(dev, mainLib, kname, perr);
                if (!ps) { rr.compile_ok = false; rr.status = "PSO_FAIL:" + perr.substr(0, 120); g_rows.push_back(rr); continue; }
                bool allok = true;
                for (int i = 0; i < 7; ++i) {
                    const Shape& sh = kShapes[i];
                    int32_t pp[4] = {M, sh.N, sh.K, sh.K / 128};
                    bool ok = true;
                    double ms = bench_shape(q, i, [&](id<MTLComputeCommandEncoder> e, int l) {
                        [e setComputePipelineState:ps];
                        [e setBuffer:Xbuf[i] offset:0 atIndex:0];
                        if (fmt == 1) {
                            [e setBuffer:fb.A[i] offset:size_t(l) * fb.strideA[i] atIndex:1];
                            [e setBuffer:fb.B[i] offset:size_t(l) * fb.strideB[i] atIndex:2];
                            [e setBuffer:fb.S[i] offset:size_t(l) * fb.strideS[i] atIndex:3];
                            [e setBuffer:Ybuf[i] offset:0 atIndex:4];
                            [e setBuffer:gsBuf offset:0 atIndex:5];
                            [e setBuffer:lutB243 offset:0 atIndex:6];
                            [e setBytes:pp length:sizeof(pp) atIndex:7];
                        } else {
                            [e setBuffer:fb.A[i] offset:size_t(l) * fb.strideA[i] atIndex:1];
                            [e setBuffer:fb.S[i] offset:size_t(l) * fb.strideS[i] atIndex:2];
                            [e setBuffer:Ybuf[i] offset:0 atIndex:3];
                            [e setBuffer:gsBuf offset:0 atIndex:4];
                            [e setBytes:pp length:sizeof(pp) atIndex:5];
                        }
                        [e dispatchThreadgroups:MTLSizeMake((sh.N + 7) / 8, 1, 1)
                           threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    }, ok);
                    if (!ok) allok = false;
                    rr.proj_ms[i] = ms; rr.per_call_ms[i] = ms / sh.layers;
                    rr.total_ms += ms;
                }
                rr.status = allok ? "OK" : "CB_FAIL";
                double fl = 0; for (int i = 0; i < 7; ++i) fl += shape_flops(M, i);
                rr.tops = fl / (rr.total_ms * 1e9);
                g_rows.push_back(rr);
                std::printf("RESULT %-26s M=%d total=%8.3f ms TOP/s=%6.2f\n",
                            rr.variant.c_str(), M, rr.total_ms, rr.tops);
            }

            // ---------- sgmma sweep ----------
            for (auto& cfg : sg_cfgs) {
                int bn = cfg.first, bk = cfg.second;
                for (int nsg : {4, 8}) {
                    if (bn < 8 * nsg) continue;
                    std::string base = (fmt == 0 ? "v1" : "v2");
                    char vname[128];
                    std::snprintf(vname, sizeof(vname), "%s_sgmma_bn%d_bk%d_nsg%d", base.c_str(), bn, bk, nsg);
                    char kname[128];
                    std::snprintf(kname, sizeof(kname), "sg_%s_bn%d_bk%d_nsg%d",
                                  fmt == 0 ? "v1" : "v2", bn, bk, nsg);
                    std::string perr;
                    id<MTLComputePipelineState> ps = make_pso(dev, mainLib, kname, perr);
                    if (!ps) {
                        RowResult rr; rr.variant = vname; rr.fmt = base; rr.M = 0;
                        rr.compile_ok = false; rr.status = "PSO_FAIL:" + perr.substr(0, 120);
                        g_rows.push_back(rr);
                        std::printf("SGMMA_CFG %s PSO_FAIL %s\n", vname, perr.substr(0, 200).c_str());
                        continue;
                    }
                    for (int M : {4, 6, 8}) {
                        RowResult rr; rr.variant = vname; rr.fmt = base; rr.M = M;
                        zero_tail_X(M);
                        bool allok = true;
                        for (int i = 0; i < 7; ++i) {
                            const Shape& sh = kShapes[i];
                            int32_t pp[4] = {8, sh.N, sh.K, sh.K / 128};
                            bool ok = true;
                            double ms = bench_shape(q, i, [&](id<MTLComputeCommandEncoder> e, int l) {
                                [e setComputePipelineState:ps];
                                [e setBuffer:Xbuf[i] offset:0 atIndex:0];
                                if (fmt == 1) {
                                    [e setBuffer:fb.A[i] offset:size_t(l) * fb.strideA[i] atIndex:1];
                                    [e setBuffer:fb.B[i] offset:size_t(l) * fb.strideB[i] atIndex:2];
                                    [e setBuffer:fb.S[i] offset:size_t(l) * fb.strideS[i] atIndex:3];
                                    [e setBuffer:Ybuf[i] offset:0 atIndex:4];
                                    [e setBytes:pp length:sizeof(pp) atIndex:5];
                                    [e setBuffer:lutCode offset:0 atIndex:6];
                                    [e setBuffer:lutB243 offset:0 atIndex:7];
                                } else {
                                    [e setBuffer:fb.A[i] offset:size_t(l) * fb.strideA[i] atIndex:1];
                                    [e setBuffer:fb.S[i] offset:size_t(l) * fb.strideS[i] atIndex:2];
                                    [e setBuffer:Ybuf[i] offset:0 atIndex:3];
                                    [e setBytes:pp length:sizeof(pp) atIndex:4];
                                }
                                [e dispatchThreadgroups:MTLSizeMake(sh.N / bn, 1, 1)
                                   threadsPerThreadgroup:MTLSizeMake(nsg * 32, 1, 1)];
                            }, ok);
                            if (!ok) allok = false;
                            rr.proj_ms[i] = ms; rr.per_call_ms[i] = ms / sh.layers;
                            rr.total_ms += ms;
                        }
                        rr.status = allok ? "OK" : "CB_FAIL";
                        double fl = 0; for (int i = 0; i < 7; ++i) fl += shape_flops(M, i);
                        rr.tops = fl / (rr.total_ms * 1e9);
                        g_rows.push_back(rr);
                        Best& b = bestSg[fi][M == 4 ? 0 : M == 6 ? 1 : 2];
                        if (rr.total_ms < b.ms) {
                            b.ms = rr.total_ms; b.cfg = vname; b.bn = bn; b.bk = bk; b.nsg = nsg;
                        }
                        std::printf("RESULT %-26s M=%d total=%8.3f ms TOP/s=%6.2f\n",
                                    rr.variant.c_str(), M, rr.total_ms, rr.tops);
                    }
                }
            }
            // ---------- MPP narrow OTF sweep ----------
            struct MppCfg { int bm, bn, bk, nsg; bool tr; };
            std::vector<MppCfg> mpp_cfgs = {
                {8, 64, 64, 4, false},
                {8, 64, 128, 4, false},
                {8, 128, 64, 4, false},
                {8, 128, 128, 4, false},
                {8, 32, 128, 4, false},
                {8, 32, 64, 4, false},
                {8, 32, 32, 4, false},
                {16, 64, 64, 4, false},
                {16, 64, 128, 4, false},
                {16, 128, 64, 4, false},
                {32, 64, 64, 4, false},
                {64, 8, 64, 4, true},
                {64, 8, 128, 4, true},
                {64, 16, 64, 4, true},
                {128, 8, 64, 4, true},
                {128, 8, 128, 4, true},
            };
            for (auto& mc : mpp_cfgs) {
                char vname[160];
                std::snprintf(vname, sizeof(vname), "%s_mpp_%s_bm%d_bn%d_bk%d_nsg%d",
                              fmt == 0 ? "v1" : "v2", mc.tr ? "tr" : "std",
                              mc.bm, mc.bn, mc.bk, mc.nsg);
                RowResult rr0; rr0.variant = vname; rr0.fmt = fmt == 0 ? "v1" : "v2";
                std::string mpsrc = build_mpp_src(mc.bm, mc.bn, mc.bk, mc.nsg, fmt == 1 ? 1 : 0, mc.tr);
                std::string merr; double mcms = 0;
                id<MTLLibrary> ml = compile_lib(dev, mpsrc, MTLLanguageVersion4_1, merr, mcms);
                if (!ml) {
                    rr0.compile_ok = false; rr0.status = "COMPILE_FAIL:" + merr.substr(0, 160);
                    g_rows.push_back(rr0);
                    std::printf("MPP_BENCH %-44s compile=FAIL err=%s\n", vname, merr.substr(0, 200).c_str());
                    continue;
                }
                std::string perr;
                id<MTLComputePipelineState> ps = make_pso(dev, ml, "mpp_otf", perr);
                if (!ps) {
                    rr0.compile_ok = false; rr0.status = "PSO_FAIL:" + perr.substr(0, 160);
                    g_rows.push_back(rr0);
                    std::printf("MPP_BENCH %-44s compile=OK pso=FAIL err=%s\n", vname, perr.substr(0, 200).c_str());
                    continue;
                }
                const int Mpad = mc.tr ? mc.bn : mc.bm;
                for (int M : {4, 6, 8}) {
                    RowResult rr; rr.variant = vname; rr.fmt = fmt == 0 ? "v1" : "v2"; rr.M = M;
                    zero_tail_X(M);
                    bool allok = true;
                    for (int i = 0; i < 7; ++i) {
                        const Shape& sh = kShapes[i];
                        int32_t pp[4] = {Mpad, sh.N, sh.K, sh.K / 128};
                        bool ok = true;
                        double ms = bench_shape(q, i, [&](id<MTLComputeCommandEncoder> e, int l) {
                            [e setComputePipelineState:ps];
                            [e setBuffer:Xbuf[i] offset:0 atIndex:0];
                            [e setBuffer:fb.A[i] offset:size_t(l) * fb.strideA[i] atIndex:1];
                            if (fmt == 1) {
                                [e setBuffer:fb.B[i] offset:size_t(l) * fb.strideB[i] atIndex:2];
                                [e setBuffer:fb.S[i] offset:size_t(l) * fb.strideS[i] atIndex:3];
                                [e setBuffer:Ybuf[i] offset:0 atIndex:4];
                                [e setBuffer:lutCode offset:0 atIndex:5];
                                [e setBuffer:lutB243 offset:0 atIndex:7];
                            } else {
                                [e setBuffer:fb.S[i] offset:0 atIndex:2];
                                [e setBuffer:fb.S[i] offset:size_t(l) * fb.strideS[i] atIndex:3];
                                [e setBuffer:Ybuf[i] offset:0 atIndex:4];
                                [e setBuffer:gsBuf offset:0 atIndex:5];
                                [e setBuffer:lutB243 offset:0 atIndex:7];
                            }
                            [e setBytes:pp length:sizeof(pp) atIndex:6];
                            const int tgb = mc.tr ? mc.bm : mc.bn;
                            [e dispatchThreadgroups:MTLSizeMake(sh.N / tgb, 1, 1)
                               threadsPerThreadgroup:MTLSizeMake(mc.nsg * 32, 1, 1)];
                        }, ok);
                        if (!ok) allok = false;
                        rr.proj_ms[i] = ms; rr.per_call_ms[i] = ms / sh.layers;
                        rr.total_ms += ms;
                    }
                    rr.status = allok ? "OK" : "CB_FAIL";
                    double fl = 0; for (int i = 0; i < 7; ++i) fl += shape_flops(M, i);
                    rr.tops = fl / (rr.total_ms * 1e9);
                    g_rows.push_back(rr);
                    std::printf("RESULT %-44s M=%d total=%8.3f ms TOP/s=%6.2f\n",
                                rr.variant.c_str(), M, rr.total_ms, rr.tops);
                }
            }
            // release format buffers before next format
            free_format(fb);
            @autoreleasepool {}
        }

        // ---------- dense FP16 reference (one best sgmma config) ----------
        {
            // pick best config reported for v2 M=8 (or first)
            Best b = bestSg[1][2];
            if (b.nsg == 0) b = bestSg[0][2];
            int bn = b.bn ? b.bn : 64, bk = b.bk ? b.bk : 128, nsg = b.nsg ? b.nsg : 4;
            char vname[128], kname[128];
            std::snprintf(vname, sizeof(vname), "dense_fp16_sgmma_bn%d_bk%d_nsg%d", bn, bk, nsg);
            std::snprintf(kname, sizeof(kname), "sg_dense_bn%d_bk%d_nsg%d", bn, bk, nsg);
            std::string perr;
            id<MTLComputePipelineState> ps = make_pso(dev, mainLib, kname, perr);
            if (ps) {
                uint16_t wbits = 0; { _Float16 h = (_Float16)0.015625f; std::memcpy(&wbits, &h, 2); }
                id<MTLBuffer> Wd[7];
                for (int i = 0; i < 7; ++i) {
                    Wd[i] = mk_buf(dev, size_t(kShapes[i].N) * kShapes[i].K * 2, 0);
                    fill_half_const(Wd[i], wbits);
                }
                for (int M : {4, 6, 8}) {
                    RowResult rr; rr.variant = vname; rr.fmt = "fp16dense"; rr.M = M;
                    zero_tail_X(M);
                    bool allok = true;
                    for (int i = 0; i < 7; ++i) {
                        const Shape& sh = kShapes[i];
                        int32_t pp[4] = {8, sh.N, sh.K, sh.K / 128};
                        bool ok = true;
                        double ms = bench_shape(q, i, [&](id<MTLComputeCommandEncoder> e, int l) {
                            (void)l;
                            [e setComputePipelineState:ps];
                            [e setBuffer:Xbuf[i] offset:0 atIndex:0];
                            [e setBuffer:Wd[i] offset:0 atIndex:1];
                            [e setBuffer:Ybuf[i] offset:0 atIndex:2];
                            [e setBytes:pp length:sizeof(pp) atIndex:3];
                            [e dispatchThreadgroups:MTLSizeMake(sh.N / bn, 1, 1)
                               threadsPerThreadgroup:MTLSizeMake(nsg * 32, 1, 1)];
                        }, ok);
                        if (!ok) allok = false;
                        rr.proj_ms[i] = ms; rr.per_call_ms[i] = ms / sh.layers;
                        rr.total_ms += ms;
                    }
                    rr.status = allok ? "OK" : "CB_FAIL";
                    double fl = 0; for (int i = 0; i < 7; ++i) fl += shape_flops(M, i);
                    rr.tops = fl / (rr.total_ms * 1e9);
                    g_rows.push_back(rr);
                    std::printf("RESULT %-26s M=%d total=%8.3f ms TOP/s=%6.2f (dense 2B/w DRAM-limited reference)\n",
                                rr.variant.c_str(), M, rr.total_ms, rr.tops);
                }
                for (int i = 0; i < 7; ++i) Wd[i] = nil;
            } else {
                std::printf("DENSE_PSO_FAIL %s\n", perr.substr(0, 200).c_str());
            }
        }
        (void)only_scalar;

        // ---------- write JSON ----------
        if (do_bench) {
            FILE* jf = std::fopen(".research/wave8_step0_microbench.json", "w");
            if (jf) {
                std::fprintf(jf, "{\n  \"device\": \"%s\",\n  \"metal\": \"4.1\",\n  \"reps\": 5,\n  \"shapes\": [\n",
                             [[dev name] UTF8String]);
                for (int i = 0; i < 7; ++i) {
                    std::fprintf(jf, "    {\"name\":\"%s\",\"N\":%d,\"K\":%d,\"layers\":%d}%s\n",
                                 kShapes[i].name, kShapes[i].N, kShapes[i].K, kShapes[i].layers,
                                 i == 6 ? "" : ",");
                }
                std::fprintf(jf, "  ],\n  \"mpp_probe\": [\n");
                for (size_t i = 0; i < g_probes.size(); ++i) {
                    auto& p = g_probes[i];
                    std::fprintf(jf, "    {\"label\":\"%s\",\"compile_ok\":%s,\"pso_ok\":%s,\"run_ok\":%s,"
                                 "\"compile_ms\":%.1f,\"gpu_ms\":%.5f,\"y0\":%.3f,\"err\":\"%s\"}%s\n",
                                 p.label.c_str(), p.compile_ok ? "true" : "false",
                                 p.pso_ok ? "true" : "false", p.run_ok ? "true" : "false",
                                 p.comp_ms, p.gpu_ms, p.y0, p.err.c_str(),
                                 i + 1 == g_probes.size() ? "" : ",");
                }
                std::fprintf(jf, "  ],\n  \"results\": [\n");
                for (size_t i = 0; i < g_rows.size(); ++i) {
                    auto& r = g_rows[i];
                    std::fprintf(jf, "    {\"variant\":\"%s\",\"format\":\"%s\",\"M\":%d,\"compile_ok\":%s,"
                                 "\"status\":\"%s\",\"total_ms\":%.4f,\"tops\":%.4f,"
                                 "\"proj_ms\":[%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f],"
                                 "\"per_call_ms\":[%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f]}%s\n",
                                 r.variant.c_str(), r.fmt.c_str(), r.M, r.compile_ok ? "true" : "false",
                                 r.status.c_str(), r.total_ms, r.tops,
                                 r.proj_ms[0], r.proj_ms[1], r.proj_ms[2], r.proj_ms[3],
                                 r.proj_ms[4], r.proj_ms[5], r.proj_ms[6],
                                 r.per_call_ms[0], r.per_call_ms[1], r.per_call_ms[2], r.per_call_ms[3],
                                 r.per_call_ms[4], r.per_call_ms[5], r.per_call_ms[6],
                                 i + 1 == g_rows.size() ? "" : ",");
                }
                std::fprintf(jf, "  ]\n}\n");
                std::fclose(jf);
                std::printf("WROTE .research/wave8_step0_microbench.json (%zu rows, %zu probes)\n",
                            g_rows.size(), g_probes.size());
            }
        }
    }
    return 0;
}
