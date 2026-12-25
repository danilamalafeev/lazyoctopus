// Wave 8 Track 2 (w8_narrow_mpp): M=8 narrow MPP matmul2d (BM=8, BN=32, BK=128/256,
// NSG=4) packed-OTF unpack optimization microbenchmark (v1 2bit_g128 + v2 Base-243).
// Run ONLY under exclusive GPU lock:
//   python3 .research/gpu_locked.py ./build/w8_mpp_narrow_opt --bench
//
// Variants per format (kernel entry mpp_otf):
//   base        : exact Wave-8 Step-0 baseline (2 barriers, task-mapped unpack)
//   diag_unpack : baseline unpack + 2 barriers, NO MPP op.run (keeps B live)
//   diag_mma    : MPP op.run + 2 barriers, B filled once (no per-group unpack)
//   diag_bar    : 2 barriers only
//   lut         : v1 signed half4 byte-LUT, 4 threads/row balanced, scale 1/thread
//   lut_bk256   : same with BK=256 descriptor (halves barriers/op.run)
//   lut_1bar    : BK=128 ping-pong double buffer, 1 barrier/group
//   v2_lut      : v2 signed half LUT (no -1 sub), baseline task mapping
//   v2_bal      : v2 signed LUT + balanced word/tail task mapping
//   v2_bal_bk256: v2 balanced + BK=256 descriptor
//   v2_bal_1bar : v2 balanced + BK=128 ping-pong single barrier
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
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
}

static const char* kMetal = R"METAL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct P { int M, N, K, ng; };

// engine-style unsigned LUT helper: 4 LUT uint4 entries -> 5 half4 (20 trits)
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

// ---- Step-0 baseline unpack (BK=128) ----
inline void unpack_v1_base128(device const uint* W32, device const half* S, threadgroup half* B,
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

inline void unpack_v2_base128(device const uint* WA32, device const ushort* WB, device const half* S,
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

// ---- optimized v1: signed byte LUT, 4 threads/row (32 weights/thread), scale once ----
inline void unpack_v1_lut128(device const uint2* W2, device const half* S, device const half4* lutS,
    threadgroup half* B, uint stride, uint wrow_base, uint g, uint ng, uint tid) {
    const uint row = tid >> 2, q = tid & 3u;
    const ulong wr = ulong(wrow_base + row);
    // 8 words per group per row = 4 uint2; thread q owns words 2q, 2q+1 = 1 uint2
    const uint2 ww = W2[(wr * ng + g) * 4u + q];
    const half s = S[wr * ng + g];
    threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(B + row * stride + q * 32u);
    const uint words[2] = { ww.x, ww.y };
    #pragma clang loop unroll(full)
    for (uint wi = 0u; wi < 2u; ++wi) {
        const uint u = words[wi];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const uint b = (u >> (8u * j)) & 0xffu;
            dst[wi * 4u + j] = lutS[b] * s;
        }
    }
}

// unpack one 128-group at B offset koff (halves) with stride; wrow fixed
inline void unpack_v1_lut128_at(device const uint2* W2, device const half* S, device const half4* lutS,
    threadgroup half* B, uint stride, uint koff, uint wrow_base, uint g, uint ng, uint tid) {
    const uint row = tid >> 2, q = tid & 3u;
    const ulong wr = ulong(wrow_base + row);
    const uint2 ww = W2[(wr * ng + g) * 4u + q];
    const half s = S[wr * ng + g];
    threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(B + row * stride + koff + q * 32u);
    const uint words[2] = { ww.x, ww.y };
    #pragma clang loop unroll(full)
    for (uint wi = 0u; wi < 2u; ++wi) {
        const uint u = words[wi];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const uint b = (u >> (8u * j)) & 0xffu;
            dst[wi * 4u + j] = lutS[b] * s;
        }
    }
}

// ---- optimized v2: signed half LUT (no -1 sub), tail-stripped word decode ----
inline void v2_decode_word(device const uint* WA32, device const ushort* WB, device const half* S,
    device const uint4* lutS, threadgroup half* B, uint stride, uint wrow_base, uint g, uint ng,
    uint row, uint wi, half s) {
    const ulong wr = ulong(wrow_base + row);
    const uint u = WA32[(wr * ng + g) * 6u + wi];
    const uchar4 b = as_type<uchar4>(u);
    const uint4 L0 = lutS[b.x], L1 = lutS[b.y], L2 = lutS[b.z], L3 = lutS[b.w];
    half4 w0, w1, w2, w3, w4;
    b243_word4(L0, L1, L2, L3, w0, w1, w2, w3, w4);
    threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(B + row * stride + wi * 20u);
    dst[0] = w0 * s; dst[1] = w1 * s; dst[2] = w2 * s; dst[3] = w3 * s; dst[4] = w4 * s;
}
inline void v2_decode_tail(device const ushort* WB, device const half* S,
    device const uint4* lutS, threadgroup half* B, uint stride, uint wrow_base, uint g, uint ng,
    uint row, half s) {
    const ulong wr = ulong(wrow_base + row);
    const uint tail = uint(WB[wr * ng + g]);
    const uint b0 = tail & 0xffu, b1 = (tail >> 8) & 0xffu;
    const uint4 L0 = lutS[b0], L1 = lutS[b1];
    const half4 lo0 = as_type<half4>(uint2(L0.x, L0.y));
    const half hi0 = as_type<half>(ushort(L0.z & 0xffffu));
    const half4 lo1 = as_type<half4>(uint2(L1.x, L1.y));
    threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(B + row * stride + 120u);
    dst[0] = lo0 * s;
    dst[1] = half4(hi0, lo1.x, lo1.y, lo1.z) * s;
}

// v2 signed-LUT task mapping identical to baseline (unbalanced) but no -1 sub
inline void unpack_v2_lut128(device const uint* WA32, device const ushort* WB, device const half* S,
    device const uint4* lutS, threadgroup half* B, uint stride, uint rows, uint wrow_base,
    uint g, uint ng, uint tid, uint nthreads) {
    const uint nwords = rows * 6u;
    for (uint task = tid; task < nwords; task += nthreads) {
        const uint row = task / 6u;
        const uint wi = task - row * 6u;
        const half s = S[ulong(wrow_base + row) * ng + g];
        v2_decode_word(WA32, WB, S, lutS, B, stride, wrow_base, g, ng, row, wi, s);
    }
    for (uint row = tid; row < rows; row += nthreads) {
        const half s = S[ulong(wrow_base + row) * ng + g];
        v2_decode_tail(WB, S, lutS, B, stride, wrow_base, g, ng, row, s);
    }
}

// balanced mapping: tid<64 -> 2 words (0..127); tid 64..95 -> 1 word (128..159) + tail row;
// tid 96..127 -> 1 word (160..191). max 10 half4 vs avg 8.
inline void unpack_v2_bal128(device const uint* WA32, device const ushort* WB, device const half* S,
    device const uint4* lutS, threadgroup half* B, uint stride, uint wrow_base, uint g, uint ng,
    uint tid, uint koff) {
    if (tid < 64u) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 2u; ++k) {
            const uint w = 2u * tid + k;
            const uint row = w / 6u, wi = w - row * 6u;
            const half s = S[ulong(wrow_base + row) * ng + g];
            v2_decode_word(WA32, WB, S, lutS, B + koff, stride, wrow_base, g, ng, row, wi, s);
        }
    } else if (tid < 96u) {
        const uint w = 128u + (tid - 64u);
        const uint row = w / 6u, wi = w - row * 6u;
        const half s = S[ulong(wrow_base + row) * ng + g];
        v2_decode_word(WA32, WB, S, lutS, B + koff, stride, wrow_base, g, ng, row, wi, s);
        const uint trow = tid - 64u;
        const half st = S[ulong(wrow_base + trow) * ng + g];
        v2_decode_tail(WB, S, lutS, B + koff, stride, wrow_base, g, ng, trow, st);
    } else {
        const uint w = 160u + (tid - 96u);
        const uint row = w / 6u, wi = w - row * 6u;
        const half s = S[ulong(wrow_base + row) * ng + g];
        v2_decode_word(WA32, WB, S, lutS, B + koff, stride, wrow_base, g, ng, row, wi, s);
    }
}

// Variant ids
// fmt 0 = v1, fmt 1 = v2
template <int VAR, int FMT, int BK>
inline void run_inner(device const half* X, device const uchar* Wraw, device const ushort* WB,
    device const half* S, device half* Y, device const half4* lutA, device const uint4* lutB,
    constant P& p, threadgroup half* B, uint tid, uint2 tg) {
    constexpr int BM = 8, BN = 32;
    const uint K = uint(p.K), ng = uint(p.ng), N = uint(p.N), M = uint(p.M);
    const int n0w = int(tg.x) * BN;
    auto tY = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        Y, dextents<int32_t, 2>(int(N), int(M)));
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(X), dextents<int32_t, 2>(int(K), int(M)));
    auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        B, dextents<int32_t, 2>(BK, BN));
    auto mA0 = tA.slice(0, 0);
    auto mY = tY.slice(n0w, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    device const uint* W32 = reinterpret_cast<device const uint*>(Wraw);
    device const uint2* W2 = reinterpret_cast<device const uint2*>(Wraw);
    const uint wr0 = uint(n0w);

    if constexpr (BK == 128) {
        for (uint g = 0u; g < ng; ++g) {
            if constexpr (VAR == 0) { // base
                if constexpr (FMT == 0) unpack_v1_base128(W32, S, B, uint(BK), uint(BN), wr0, g, K / 16u, ng, tid, 128u);
                else unpack_v2_base128(W32, WB, S, lutB, B, uint(BK), uint(BN), wr0, g, ng, tid, 128u);
            } else if constexpr (VAR == 1) { // diag_unpack (no MMA)
                if constexpr (FMT == 0) unpack_v1_base128(W32, S, B, uint(BK), uint(BN), wr0, g, K / 16u, ng, tid, 128u);
                else unpack_v2_base128(W32, WB, S, lutB, B, uint(BK), uint(BN), wr0, g, ng, tid, 128u);
            } else if constexpr (VAR == 2 || VAR == 3) {
                // diag_mma / diag_bar: no per-group unpack
            } else if constexpr (VAR == 4) { // v1 lut 2bar
                unpack_v1_lut128(W2, S, lutA, B, uint(BK), wr0, g, ng, tid);
            } else if constexpr (VAR == 6) { // v1 lut 1bar ping-pong handled outside
            } else if constexpr (VAR == 7) { // v2 lut unbalanced signed
                unpack_v2_lut128(W32, WB, S, lutB, B, uint(BK), uint(BN), wr0, g, ng, tid, 128u);
            } else if constexpr (VAR == 8) { // v2 bal signed
                unpack_v2_bal128(W32, WB, S, lutB, B, uint(BK), wr0, g, ng, tid, 0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if constexpr (VAR == 1) {
                // keep B live: fold one element per thread (parity-cheap)
                acc[0] += float(B[tid]);
            } else if constexpr (VAR != 3) {
                auto mA = tA.slice(int(g * 128u), 0);
                op.run(mA, tB, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else { // BK == 256, 2 groups per tile
        for (uint t = 0u; t < ng >> 1; ++t) {
            const uint g0 = 2u * t;
            if constexpr (VAR == 4 || VAR == 5) { // v1 lut bk256
                unpack_v1_lut128_at(W2, S, lutA, B, uint(BK), 0u, wr0, g0, ng, tid);
                unpack_v1_lut128_at(W2, S, lutA, B, uint(BK), 128u, wr0, g0 + 1u, ng, tid);
            } else if constexpr (VAR == 8 || VAR == 9) { // v2 bal bk256
                unpack_v2_bal128(W32, WB, S, lutB, B, uint(BK), wr0, g0, ng, tid, 0u);
                unpack_v2_bal128(W32, WB, S, lutB, B, uint(BK), wr0, g0 + 1u, ng, tid, 128u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mA = tA.slice(int(t * 256u), 0);
            op.run(mA, tB, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if constexpr (VAR == 2) { // diag_mma: keep B initialized once
    }
    auto out_h = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) out_h[i] = half(acc[i]);
    out_h.store(mY);
}

// pure-TG MMA diagnostic: A (X) staged in threadgroup [BK][BM] once, B in TG,
// loop ng x (barrier, op.run, barrier) -> isolates MMA+TG-operand throughput.
template <int BM, int BN, int BK>
inline void run_pure_tg(device half* Y, constant P& p, threadgroup half* Atg, threadgroup half* B,
    uint tid, uint2 tg) {
    const uint ng = uint(p.ng), N = uint(p.N), M = uint(p.M);
    const int n0w = int(tg.x) * BN;
    auto tY = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        Y, dextents<int32_t, 2>(int(N), int(M)));
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Atg, dextents<int32_t, 2>(BK, BM));
    auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(BK, BN));
    auto mA = tA.slice(0, 0);
    auto mY = tY.slice(n0w, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;
    // initialize TG tiles once (avoid uninit / DCE)
    for (uint i = tid; i < uint(BM * BK); i += 128u) Atg[i] = half(0.0h);
    for (uint i = tid; i < uint(BN * BK); i += 128u) B[i] = half(0.0h);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = 0u; g < ng; ++g) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(mA, tB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto out_h = op.template get_destination_cooperative_tensor<decltype(mA), decltype(tB), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) out_h[i] = half(acc[i]);
    out_h.store(mY);
}

// A-in-TG staging: load X[BK][BM] device -> threadgroup half Atg[BK*BM] (16B per thread)
inline void stage_x_tile(device const half* X, threadgroup half* Atg, uint g, uint K, uint tid) {
    const uint m = tid >> 4;           // 0..7
    const uint k0 = (tid & 15u) * 8u;  // 0..120 step 8
    const uint4 v = *reinterpret_cast<device const uint4*>(X + ulong(m) * K + g * 128u + k0);
    *reinterpret_cast<threadgroup uint4*>(Atg + m * 128u + k0) = v;
}

// staged-X real kernel: v1 LUT unpack + X staged in TG, A from TG
template <int FMT>
inline void run_staged128(device const half* X, device const uchar* Wraw, device const ushort* WB,
    device const half* S, device half* Y, device const half4* lutA, device const uint4* lutB,
    constant P& p, threadgroup half* Atg, threadgroup half* B, uint tid, uint2 tg) {
    constexpr int BM = 8, BN = 32, BK = 128;
    const uint K = uint(p.K), ng = uint(p.ng), N = uint(p.N), M = uint(p.M);
    const int n0w = int(tg.x) * BN;
    auto tY = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        Y, dextents<int32_t, 2>(int(N), int(M)));
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Atg, dextents<int32_t, 2>(BK, BM));
    auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(BK, BN));
    auto mA = tA.slice(0, 0);
    auto mY = tY.slice(n0w, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;
    device const uint* W32 = reinterpret_cast<device const uint*>(Wraw);
    device const uint2* W2 = reinterpret_cast<device const uint2*>(Wraw);
    const uint wr0 = uint(n0w);
    for (uint g = 0u; g < ng; ++g) {
        stage_x_tile(X, Atg, g, K, tid);
        if constexpr (FMT == 0) unpack_v1_lut128(W2, S, lutA, B, uint(BK), wr0, g, ng, tid);
        else unpack_v2_bal128(W32, WB, S, lutB, B, uint(BK), wr0, g, ng, tid, 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(mA, tB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto out_h = op.template get_destination_cooperative_tensor<decltype(mA), decltype(tB), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) out_h[i] = half(acc[i]);
    out_h.store(mY);
}

// 1-barrier ping-pong (BK=128, 2 B buffers 8KB each)
template <int FMT>
inline void run_pingpong(device const half* X, device const uchar* Wraw, device const ushort* WB,
    device const half* S, device half* Y, device const half4* lutA, device const uint4* lutB,
    constant P& p, threadgroup half* B0, threadgroup half* B1, uint tid, uint2 tg) {
    constexpr int BM = 8, BN = 32, BK = 128;
    const uint K = uint(p.K), ng = uint(p.ng), N = uint(p.N), M = uint(p.M);
    const int n0w = int(tg.x) * BN;
    auto tY = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        Y, dextents<int32_t, 2>(int(N), int(M)));
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(X), dextents<int32_t, 2>(int(K), int(M)));
    auto tB0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(B0, dextents<int32_t, 2>(BK, BN));
    auto tB1 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(B1, dextents<int32_t, 2>(BK, BN));
    auto mA0 = tA.slice(0, 0);
    auto mY = tY.slice(n0w, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;
    device const uint* W32 = reinterpret_cast<device const uint*>(Wraw);
    device const uint2* W2 = reinterpret_cast<device const uint2*>(Wraw);
    const uint wr0 = uint(n0w);
    if constexpr (FMT == 0) unpack_v1_lut128(W2, S, lutA, B0, uint(BK), wr0, 0u, ng, tid);
    else unpack_v2_bal128(W32, WB, S, lutB, B0, uint(BK), wr0, 0u, ng, tid, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = 0u; g < ng; ++g) {
        auto mA = tA.slice(int(g * 128u), 0);
        if ((g & 1u) == 0u) op.run(mA, tB0, acc);
        else op.run(mA, tB1, acc);
        if (g + 1u < ng) {
            if ((g & 1u) == 0u) {
                if constexpr (FMT == 0) unpack_v1_lut128(W2, S, lutA, B1, uint(BK), wr0, g + 1u, ng, tid);
                else unpack_v2_bal128(W32, WB, S, lutB, B1, uint(BK), wr0, g + 1u, ng, tid, 0u);
            } else {
                if constexpr (FMT == 0) unpack_v1_lut128(W2, S, lutA, B0, uint(BK), wr0, g + 1u, ng, tid);
                else unpack_v2_bal128(W32, WB, S, lutB, B0, uint(BK), wr0, g + 1u, ng, tid, 0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto out_h = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB0), half>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) out_h[i] = half(acc[i]);
    out_h.store(mY);
}

#define DEF_K(NAME, VAR, FMT, BK) \
kernel void NAME(device const half* X [[buffer(0)]], device const uchar* Wraw [[buffer(1)]], \
    device const ushort* WB [[buffer(2)]], device const half* S [[buffer(3)]], \
    device half* Y [[buffer(4)]], device const half4* lutA [[buffer(5)]], \
    device const uint4* lutB [[buffer(6)]], constant P& p [[buffer(7)]], \
    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) { \
    threadgroup half B[32 * BK]; \
    run_inner<VAR, FMT, BK>(X, Wraw, WB, S, Y, lutA, lutB, p, B, tid, tg); \
}
DEF_K(k_base_v1, 0, 0, 128)
DEF_K(k_base_v2, 0, 1, 128)
DEF_K(k_diag_unpack_v1, 1, 0, 128)
DEF_K(k_diag_unpack_v2, 1, 1, 128)
DEF_K(k_diag_mma, 2, 0, 128)
DEF_K(k_diag_bar, 3, 0, 128)
DEF_K(k_lut_v1, 4, 0, 128)
DEF_K(k_lut_bk256_v1, 5, 0, 256)
DEF_K(k_lut_v2, 7, 1, 128)
DEF_K(k_v2_bal, 8, 1, 128)
DEF_K(k_v2_bal_bk256, 9, 1, 256)

#define DEF_PP(NAME, FMT) \
kernel void NAME(device const half* X [[buffer(0)]], device const uchar* Wraw [[buffer(1)]], \
    device const ushort* WB [[buffer(2)]], device const half* S [[buffer(3)]], \
    device half* Y [[buffer(4)]], device const half4* lutA [[buffer(5)]], \
    device const uint4* lutB [[buffer(6)]], constant P& p [[buffer(7)]], \
    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) { \
    threadgroup half B0[32 * 128]; \
    threadgroup half B1[32 * 128]; \
    run_pingpong<FMT>(X, Wraw, WB, S, Y, lutA, lutB, p, B0, B1, tid, tg); \
}
DEF_PP(k_pp_v1, 0)
DEF_PP(k_pp_v2, 1)

kernel void k_pure_tg(device const half* X [[buffer(0)]], device const uchar* Wraw [[buffer(1)]],
    device const ushort* WB [[buffer(2)]], device const half* S [[buffer(3)]],
    device half* Y [[buffer(4)]], device const half4* lutA [[buffer(5)]],
    device const uint4* lutB [[buffer(6)]], constant P& p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
    (void)X; (void)Wraw; (void)WB; (void)S; (void)lutA; (void)lutB;
    threadgroup half Atg[8 * 128];
    threadgroup half B[32 * 128];
    run_pure_tg<8, 32, 128>(Y, p, Atg, B, tid, tg);
}

#define DEF_STAGE(NAME, FMT) \
kernel void NAME(device const half* X [[buffer(0)]], device const uchar* Wraw [[buffer(1)]], \
    device const ushort* WB [[buffer(2)]], device const half* S [[buffer(3)]], \
    device half* Y [[buffer(4)]], device const half4* lutA [[buffer(5)]], \
    device const uint4* lutB [[buffer(6)]], constant P& p [[buffer(7)]], \
    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) { \
    threadgroup half Atg[8 * 128]; \
    threadgroup half B[32 * 128]; \
    run_staged128<FMT>(X, Wraw, WB, S, Y, lutA, lutB, p, Atg, B, tid, tg); \
}
DEF_STAGE(k_stage_v1, 0)
DEF_STAGE(k_stage_v2, 1)
)METAL";

struct Shape { const char* name; int N, K, layers; };
static const Shape kShapes[7] = {
    {"gu_proj",   34816,  5120, 64},
    {"down_proj",  5120, 17408, 64},
    {"in_qkv",    10240,  5120, 48},
    {"in_z",       6144,  5120, 48},
    {"out_proj",   5120,  6144, 48},
    {"qkv_proj",  14336,  5120, 16},
    {"o_proj",     5120,  6144, 16},
};

template <typename F>
static double measure_cb(id<MTLCommandQueue> q, int reps, F&& encode, bool& ok) {
    ok = true;
    for (int i = 0; i < 1; ++i) {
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

struct Bufs {
    id<MTLBuffer> W[7], WB[7], S[7];
    size_t sw[7] = {0}, swb[7] = {0}, ss[7] = {0};
};

static Bufs alloc_fmt(id<MTLDevice> dev, int fmt) {
    Bufs f;
    uint16_t scBits = 0;
    { _Float16 h = (_Float16)0.01f; std::memcpy(&scBits, &h, 2); }
    for (int i = 0; i < 7; ++i) {
        const Shape& sh = kShapes[i];
        const size_t ng = size_t(sh.K / 128);
        if (fmt == 1) {
            f.sw[i] = size_t(sh.N) * ng * 24 * sh.layers;
            f.swb[i] = size_t(sh.N) * ng * 2 * sh.layers;
            f.ss[i] = size_t(sh.N) * ng * 2 * sh.layers;
            f.W[i] = mk_buf(dev, f.sw[i] + 64);
            f.WB[i] = mk_buf(dev, f.swb[i] + 64);
            f.S[i] = mk_buf(dev, f.ss[i] + 64);
            fill_u64(f.W[i], 0x0706050403020100ull);
            fill_u64(f.WB[i], 0x0000000000000000ull);
        } else {
            f.sw[i] = size_t(sh.N) * (size_t(sh.K) / 4) * sh.layers;
            f.ss[i] = size_t(sh.N) * ng * 2 * sh.layers;
            f.W[i] = mk_buf(dev, f.sw[i] + 64);
            f.WB[i] = mk_buf(dev, 64);
            f.S[i] = mk_buf(dev, f.ss[i] + 64);
            fill_u64(f.W[i], 0x0706050403020100ull);
        }
        uint64_t pat = (uint64_t(scBits) << 48) | (uint64_t(scBits) << 32) |
                       (uint64_t(scBits) << 16) | uint64_t(scBits);
        fill_u64(f.S[i], pat);
    }
    return f;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        int reps = 3;
        bool compile_only = false;
        bool skip_diag = false;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--compile-test") == 0) compile_only = true;
            else if (std::strcmp(argv[i], "--skip-diag") == 0) skip_diag = true;
        }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { std::fprintf(stderr, "NO_DEVICE\n"); return 1; }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        std::string err; double cms = 0;
        double t0 = now_ms();
        id<MTLLibrary> lib = compile_lib(dev, kMetal, MTLLanguageVersion4_1, err, cms);
        std::printf("LIB compile=%s %.0fms (wall %.0fms) %s\n", lib ? "OK" : "FAIL", cms,
                    now_ms() - t0, err.substr(0, 400).c_str());
        if (!lib) return 1;

        // LUTs
        id<MTLBuffer> lutV1 = nil, lutV2u = nil, lutV2s = nil;
        {
            // v1 signed byte -> half4 (-1..2)
            uint16_t h[256 * 4];
            for (uint32_t b = 0; b < 256; ++b) {
                for (int i = 0; i < 4; ++i) {
                    int c = int((b >> (2 * i)) & 3u) - 1;
                    _Float16 v = (_Float16)float(c);
                    std::memcpy(&h[b * 4 + i], &v, 2);
                }
            }
            lutV1 = [dev newBufferWithBytes:h length:sizeof(h) options:MTLResourceStorageModeShared];
            // v2 unsigned + signed 256-entry uint4 (5 halfs: 4 in x,y; 5th in z low16)
            std::vector<uint16_t> u(256 * 8, 0), s(256 * 8, 0);
            for (uint32_t b = 0; b < 256; ++b) {
                uint32_t v = b;
                for (int i = 0; i < 5; ++i) {
                    uint32_t d = (b < 243u) ? (v % 3u) : 0u;
                    v /= 3u;
                    _Float16 hu = (_Float16)float(d), hs = (_Float16)float(int(d) - 1);
                    std::memcpy(&u[b * 8 + i], &hu, 2);
                    std::memcpy(&s[b * 8 + i], &hs, 2);
                }
            }
            lutV2u = [dev newBufferWithBytes:u.data() length:u.size() * 2 options:MTLResourceStorageModeShared];
            lutV2s = [dev newBufferWithBytes:s.data() length:s.size() * 2 options:MTLResourceStorageModeShared];
        }

        struct Variant { const char* name; const char* k_v1; const char* k_v2; int fmt; int bk; };
        std::vector<Variant> vars = {
            {"base_v1", "k_base_v1", nullptr, 0, 128},
            {"base_v2", nullptr, "k_base_v2", 1, 128},
            {"v1_lut", "k_lut_v1", nullptr, 0, 128},
            {"v1_lut_bk256", "k_lut_bk256_v1", nullptr, 0, 256},
            {"v1_pp_1bar", "k_pp_v1", nullptr, 0, 128},
            {"v2_lut", nullptr, "k_lut_v2", 1, 128},
            {"v2_bal", nullptr, "k_v2_bal", 1, 128},
            {"v2_bal_bk256", nullptr, "k_v2_bal_bk256", 1, 256},
            {"v2_pp_1bar", nullptr, "k_pp_v2", 1, 128},
            {"v1_stageX", "k_stage_v1", nullptr, 0, 128},
            {"v2_stageX", nullptr, "k_stage_v2", 1, 128},
        };
        std::vector<Variant> diags = {
            {"diag_unpack_v1", "k_diag_unpack_v1", nullptr, 0, 128},
            {"diag_unpack_v2", nullptr, "k_diag_unpack_v2", 1, 128},
            {"diag_mma", "k_diag_mma", nullptr, 0, 128},
            {"diag_mma_pureTG", "k_pure_tg", nullptr, 0, 128},
            {"diag_bar", "k_diag_bar", nullptr, 0, 128},
        };
        if (compile_only) {
            auto tryp = [&](const char* nm) {
                std::string pe;
                auto ps = make_pso(dev, lib, nm, pe);
                std::printf("PSO %-22s %s tgmem=%zu %s\n", nm, ps ? "OK" : "FAIL",
                            ps ? (size_t)[ps staticThreadgroupMemoryLength] : 0, pe.substr(0, 200).c_str());
            };
            for (auto& v : vars) if (v.k_v1) tryp(v.k_v1);
            for (auto& v : vars) if (v.k_v2) tryp(v.k_v2);
            for (auto& v : diags) if (v.k_v1) tryp(v.k_v1);
            for (auto& v : diags) if (v.k_v2) tryp(v.k_v2);
            return 0;
        }

        id<MTLBuffer> Xbuf[7], Ybuf[7];
        uint16_t xbits = 0;
        { _Float16 hx = (_Float16)0.03125f; std::memcpy(&xbits, &hx, 2); }
        for (int i = 0; i < 7; ++i) {
            Xbuf[i] = mk_buf(dev, size_t(8) * kShapes[i].K * 2);
            Ybuf[i] = mk_buf(dev, size_t(8) * kShapes[i].N * 2);
            uint64_t pat = (uint64_t(xbits) << 48) | (uint64_t(xbits) << 32) |
                           (uint64_t(xbits) << 16) | uint64_t(xbits);
            fill_u64(Xbuf[i], pat);
        }
        Bufs fb[2] = {alloc_fmt(dev, 0), alloc_fmt(dev, 1)};

        auto run_list = [&](const std::vector<Variant>& list) {
            for (auto& v : list) {
                const char* kn = (v.fmt == 0) ? v.k_v1 : v.k_v2;
                std::string pe;
                id<MTLComputePipelineState> ps = make_pso(dev, lib, kn, pe);
                if (!ps) {
                    std::printf("RESULT %-18s PSO_FAIL %s\n", v.name, pe.substr(0, 160).c_str());
                    continue;
                }
                Bufs& f = fb[v.fmt];
                id<MTLBuffer> lutA = (v.fmt == 0) ? lutV1 : nullptr;
                id<MTLBuffer> lutB = (v.fmt == 0) ? nullptr
                    : (std::strstr(v.name, "base") != nullptr ? lutV2u : lutV2s);
                double total = 0.0; double proj[7];
                bool allok = true;
                for (int i = 0; i < 7; ++i) {
                    const Shape& sh = kShapes[i];
                    int32_t pp[4] = {8, sh.N, sh.K, sh.K / 128};
                    bool ok = true;
                    double ms = measure_cb(q, reps, [&](id<MTLComputeCommandEncoder> e) {
                        for (int l = 0; l < sh.layers; ++l) {
                            [e setComputePipelineState:ps];
                            [e setBuffer:Xbuf[i] offset:0 atIndex:0];
                            [e setBuffer:f.W[i] offset:size_t(l) * f.sw[i] / sh.layers atIndex:1];
                            [e setBuffer:f.WB[i] offset:size_t(l) * f.swb[i] / sh.layers atIndex:2];
                            [e setBuffer:f.S[i] offset:size_t(l) * f.ss[i] / sh.layers atIndex:3];
                            [e setBuffer:Ybuf[i] offset:0 atIndex:4];
                            if (lutA) [e setBuffer:lutA offset:0 atIndex:5];
                            if (lutB) [e setBuffer:lutB offset:0 atIndex:6];
                            [e setBytes:pp length:sizeof(pp) atIndex:7];
                            [e dispatchThreadgroups:MTLSizeMake(sh.N / 32, 1, 1)
                               threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                    }, ok);
                    if (!ok) allok = false;
                    proj[i] = ms; total += ms;
                }
                double tflop = 0;
                for (int i = 0; i < 7; ++i)
                    tflop += 2.0 * 8.0 * double(kShapes[i].N) * double(kShapes[i].K) * double(kShapes[i].layers);
                std::printf("RESULT %-18s total=%8.3f ms TOP/s=%5.2f %s proj=[%.2f %.2f %.2f %.2f %.2f %.2f %.2f]\n",
                            v.name, total, tflop / (total * 1e9), allok ? "OK" : "CBFAIL",
                            proj[0], proj[1], proj[2], proj[3], proj[4], proj[5], proj[6]);
                std::fflush(stdout);
            }
        };
        if (!skip_diag) run_list(diags);
        run_list(vars);
    }
    return 0;
}
