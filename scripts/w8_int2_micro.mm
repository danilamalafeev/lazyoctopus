// Wave 8 Track 2: M=8 narrow MPP matmul2d with packed int2b_format threadgroup B tile
// (half X x int2b W -> float32 acc, exact ternary weights, per-group FP32 epilogue scale).
// v1 SWAR 2-bit weights -> linear int2b via 1KB spread LUT; v2 Base-243 -> int2b via 10-bit LUT.
// Run ONLY under exclusive GPU lock:
//   python3 .research/gpu_locked.py ./build/w8_int2_micro --check --bench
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

// ---- v1 SWAR word -> linear int2b word (16 trits) ----
inline uint v1_spread(uint u, device const uint* lut1) {
    const uchar4 b = as_type<uchar4>(u);
    return lut1[b.x] | (lut1[b.y] << 2) | (lut1[b.z] << 4) | (lut1[b.w] << 6);
}

struct V1Args { device const half* X; device const uchar* Wraw; device const ushort* WB;
                device const half* S; device half* Y; device const uint* lut1;
                device const ushort* lut2; };

inline uint v2_byte(device const uchar* wbase, uint tail, uint idx) {
    if (idx < 24u) return uint(wbase[idx]);
    if (idx == 24u) return tail & 0xffu;
    return (tail >> 8u) & 0xffu;
}

// decode one 16-trit linear int2b word at group position ci (0..7) for row wr, group g
inline uint v2_chunk_word(device const uchar* Wraw, device const ushort* WB,
    device const ushort* lut2, uint wr, uint g, uint ng, uint ci) {
    const ulong goff = (ulong(wr) * ng + g) * 24u;
    device const uchar* wbase = Wraw + goff;
    const uint tail = uint(WB[ulong(wr) * ng + g]);
    const uint bstart = (16u * ci) / 5u;
    const uint r = (16u * ci) % 5u;
    ulong C = 0;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        const uint b = v2_byte(wbase, tail, bstart + j);
        C |= ulong(lut2[b]) << (10u * j);
    }
    return uint((C >> (2u * r)) & 0xfffffffful);
}

// v2 chunk decode from a 16-byte window at byte offset OFF (bytes OFF..OFF+15) + tail bytes 24,25
template <int CI, int OFF>
inline uint v2_chunk_win(uint w0, uint w1, uint w2, uint w3, uint tail, device const ushort* lut2) {
    constexpr uint bstart = (16u * CI) / 5u;
    constexpr uint r = (16u * CI) % 5u;
    const uint ws[4] = {w0, w1, w2, w3};
    ulong C = 0;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        const uint idx = bstart + j;
        uint b;
        if (idx < 24u) {
            const uint loc = idx - uint(OFF);
            b = (ws[loc >> 2] >> (8u * (loc & 3u))) & 0xffu;
        } else if (idx == 24u) b = tail & 0xffu;
        else b = (tail >> 8u) & 0xffu;
        C |= ulong(lut2[b]) << (10u * j);
    }
    return uint((C >> (2u * r)) & 0xfffffffful);
}

// compile-time-position v2 chunk decode from 6 LS words + tail (base243 26-byte group)
template <int CI>
inline uint v2_chunk_regs(uint w0, uint w1, uint w2, uint w3, uint w4, uint w5, uint tail,
                          device const ushort* lut2) {
    constexpr uint bstart = (16u * CI) / 5u;
    constexpr uint r = (16u * CI) % 5u;
    const uint ws[6] = {w0, w1, w2, w3, w4, w5};
    ulong C = 0;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        const uint idx = bstart + j;
        uint b;
        if (idx < 24u) b = (ws[idx >> 2] >> (8u * (idx & 3u))) & 0xffu;
        else if (idx == 24u) b = tail & 0xffu;
        else b = (tail >> 8u) & 0xffu;
        C |= ulong(lut2[b]) << (10u * j);
    }
    return uint((C >> (2u * r)) & 0xfffffffful);
}

// int2 kernel: M=8, BN rows, BK=128 (one g128 group per tile), 4 SG / 128 threads.
// Per-group FP32 epilogue scaling: out[m,n] += acc_g * S[n,g].
// DIAG: 0 = real (unpack + op.run + epilogue scale), 1 = unpack-only (checksum kept live),
//       2 = mma+epilogue only (B filled once), 3 = pure-TG mma (A staged once in TG)
// UNPACK: 0 = task loop (FMT-aware), 1 = row-mapped vectorized (v1: uint2/uint4 loads,
//         v2 NSG=1: 3x uint2 + tail per row word-register decode)
template <int BN, int FMT, int DIAG, int NSG = 4, int BM = 8, bool STAGE_X = false, int UNPACK = 0>
inline void int2_impl(
    device const half* X, device const uchar* Wraw, device const ushort* WB,
    device const half* S, device half* Y, device const uint* lut1, device const ushort* lut2,
    constant P& p, threadgroup uchar* Braw, threadgroup half* Atg, threadgroup half* Stg,
    uint tid, uint2 tg
) {
    constexpr int BK = 128;
    constexpr int NTH = NSG * 32;
    const uint K = uint(p.K), ng = uint(p.ng), N = uint(p.N), M = uint(p.M);
    const uint n0 = uint(tg.x) * uint(BN);
    auto tY = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        Y, dextents<int32_t, 2>(int(N), int(M)));
    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(X), dextents<int32_t, 2>(int(K), int(M)));
    auto tB = tensor<threadgroup metal::int2b_format, dextents<int32_t, 2>, tensor_inline>(
        Braw, dextents<int32_t, 2>(BK, BN));
    auto tAtg = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        Atg, dextents<int32_t, 2>(BK, BM));
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto mA0 = tA.slice(0, 0);
    auto mA0tg = tAtg.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    constexpr bool FAST = (NSG == 1 && BN == 32 && BM == 8 && DIAG == 0 && !STAGE_X);
    constexpr int CAP = 16;
    float outv[CAP];
    uint nco[CAP], mco[CAP];
    bool val[CAP];
    // NSG1 fast layout: lane l -> m = l>>2, n = (l&3)*4 + {0..3,16..19};
    // valid acc indices 0..3 and 8..11 (capacity 16).
    float fout[8];
    if constexpr (FAST) {
        #pragma clang loop unroll(full)
        for (int j = 0; j < 8; ++j) fout[j] = 0.0f;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < 16; ++i) if (i < acc.get_capacity()) acc[i] = 0.0f;
    } else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < CAP; ++i) {
            val[i] = false; outv[i] = 0.0f; nco[i] = 0u; mco[i] = 0u;
            if (i < acc.get_capacity()) {
                if (acc.is_valid_element(i)) {
                    auto idx = acc.get_multidimensional_index(i);
                    nco[i] = n0 + uint(idx[0]);
                    mco[i] = uint(idx[1]);
                    val[i] = true;
                }
                acc[i] = 0.0f;
            }
        }
    }
    constexpr uint WORDS_PER_ROW = BK / 16;
    const uint nwords = uint(BN) * WORDS_PER_ROW;
    device const uint* W32 = reinterpret_cast<device const uint*>(Wraw);

    if constexpr (DIAG == 2 || DIAG == 3 || DIAG == 4) {
        for (uint t = tid; t < nwords; t += NTH) reinterpret_cast<threadgroup uint*>(Braw)[t] = 0u;
        if constexpr (DIAG == 3) {
            for (uint t = tid; t < uint(BM * BK); t += NTH) Atg[t] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint chk = 0u;
    threadgroup uint* Bw = reinterpret_cast<threadgroup uint*>(Braw);
    for (uint g = 0u; g < ng; ++g) {
        if constexpr (DIAG == 0 || DIAG == 1) {
            if constexpr (UNPACK == 1 && FMT == 0) {
                // row-mapped v1: NSG=4 -> 4 thr/row (2 words), NSG=2 -> 2 thr/row (4), NSG=1 -> 1 thr/row (8)
                if constexpr (NSG == 4) {
                    const uint row = tid >> 2, q = tid & 3u;
                    const ulong wr = ulong(n0 + row);
                    const uint2 uu = *reinterpret_cast<device const uint2*>(W32 + wr * (K / 16u) + ulong(g) * 8u + q * 2u);
                    const uint2 oo = uint2(v1_spread(uu.x, lut1), v1_spread(uu.y, lut1));
                    *reinterpret_cast<threadgroup uint2*>(Bw + row * 8u + q * 2u) = oo;
                } else if constexpr (NSG == 2) {
                    const uint row = tid >> 1, q = tid & 1u;
                    const ulong wr = ulong(n0 + row);
                    const uint4 uu = *reinterpret_cast<device const uint4*>(W32 + wr * (K / 16u) + ulong(g) * 8u + q * 4u);
                    const uint4 oo = uint4(v1_spread(uu.x, lut1), v1_spread(uu.y, lut1),
                                           v1_spread(uu.z, lut1), v1_spread(uu.w, lut1));
                    *reinterpret_cast<threadgroup uint4*>(Bw + row * 8u + q * 4u) = oo;
                } else {
                    for (uint row = tid; row < uint(BN); row += NTH) {
                        const ulong wr = ulong(n0 + row);
                        device const uint4* src = reinterpret_cast<device const uint4*>(W32 + wr * (K / 16u) + ulong(g) * 8u);
                        const uint4 u0 = src[0], u1 = src[1];
                        const uint4 o0 = uint4(v1_spread(u0.x, lut1), v1_spread(u0.y, lut1),
                                               v1_spread(u0.z, lut1), v1_spread(u0.w, lut1));
                        const uint4 o1 = uint4(v1_spread(u1.x, lut1), v1_spread(u1.y, lut1),
                                               v1_spread(u1.z, lut1), v1_spread(u1.w, lut1));
                        *reinterpret_cast<threadgroup uint4*>(Bw + row * 8u) = o0;
                        *reinterpret_cast<threadgroup uint4*>(Bw + row * 8u + 4u) = o1;
                    }
                }
            } else if constexpr (UNPACK == 1 && FMT == 1 && NSG == 2) {
                // v2 row-mapped NSG=2: 2 threads/row, q=0 -> chunks 0..3 (bytes 0..15),
                // q=1 -> chunks 4..7 (bytes 12..23 + tail)
                const uint row = tid >> 1, q = tid & 1u;
                const ulong wr = ulong(n0 + row);
                device const uint* wsrc = reinterpret_cast<device const uint*>(Wraw + (wr * ng + g) * 24u);
                const uint tail = uint(WB[wr * ng + g]);
                if (q == 0u) {
                    const uint a0 = wsrc[0], a1 = wsrc[1], a2 = wsrc[2], a3 = wsrc[3];
                    const uint4 d0 = uint4(
                        v2_chunk_win<0, 0>(a0, a1, a2, a3, tail, lut2),
                        v2_chunk_win<1, 0>(a0, a1, a2, a3, tail, lut2),
                        v2_chunk_win<2, 0>(a0, a1, a2, a3, tail, lut2),
                        v2_chunk_win<3, 0>(a0, a1, a2, a3, tail, lut2));
                    *reinterpret_cast<threadgroup uint4*>(Bw + row * 8u) = d0;
                } else {
                    const uint b0 = wsrc[3], b1 = wsrc[4], b2 = wsrc[5], b3 = 0u;
                    const uint4 d1 = uint4(
                        v2_chunk_win<4, 12>(b0, b1, b2, b3, tail, lut2),
                        v2_chunk_win<5, 12>(b0, b1, b2, b3, tail, lut2),
                        v2_chunk_win<6, 12>(b0, b1, b2, b3, tail, lut2),
                        v2_chunk_win<7, 12>(b0, b1, b2, b3, tail, lut2));
                    *reinterpret_cast<threadgroup uint4*>(Bw + row * 8u + 4u) = d1;
                }
            } else if constexpr (UNPACK == 1 && FMT == 1 && NSG == 1) {
                // v2 row-mapped: NSG=1 (32 threads), 3x uint2 + tail -> 8 uint words
                for (uint row = tid; row < uint(BN); row += NTH) {
                    const ulong wr = ulong(n0 + row);
                    device const uint2* src = reinterpret_cast<device const uint2*>(Wraw + (wr * ng + g) * 24u);
                    const uint2 a0 = src[0], a1 = src[1], a2 = src[2];
                    const uint tail = uint(WB[wr * ng + g]);
                    const uint4 d0 = uint4(
                        v2_chunk_regs<0>(a0.x, a0.y, a1.x, a1.y, a2.x, a2.y, tail, lut2),
                        v2_chunk_regs<1>(a0.x, a0.y, a1.x, a1.y, a2.x, a2.y, tail, lut2),
                        v2_chunk_regs<2>(a0.x, a0.y, a1.x, a1.y, a2.x, a2.y, tail, lut2),
                        v2_chunk_regs<3>(a0.x, a0.y, a1.x, a1.y, a2.x, a2.y, tail, lut2));
                    const uint4 d1 = uint4(
                        v2_chunk_regs<4>(a0.x, a0.y, a1.x, a1.y, a2.x, a2.y, tail, lut2),
                        v2_chunk_regs<5>(a0.x, a0.y, a1.x, a1.y, a2.x, a2.y, tail, lut2),
                        v2_chunk_regs<6>(a0.x, a0.y, a1.x, a1.y, a2.x, a2.y, tail, lut2),
                        v2_chunk_regs<7>(a0.x, a0.y, a1.x, a1.y, a2.x, a2.y, tail, lut2));
                    *reinterpret_cast<threadgroup uint4*>(Bw + row * 8u) = d0;
                    *reinterpret_cast<threadgroup uint4*>(Bw + row * 8u + 4u) = d1;
                }
            } else if constexpr (FMT == 0) {
                for (uint task = tid; task < nwords; task += NTH) {
                    const uint row = task >> 3;
                    const uint wi = task & 7u;
                    const ulong wr = ulong(n0 + row);
                    const uint u = W32[wr * (K / 16u) + ulong(g) * 8u + wi];
                    Bw[task] = v1_spread(u, lut1);
                }
            } else {
                for (uint task = tid; task < nwords; task += NTH) {
                    const uint row = task >> 3;
                    const uint ci = task & 7u;
                    Bw[task] = v2_chunk_word(Wraw, WB, lut2, n0 + row, g, ng, ci);
                }
            }
        }
        if constexpr (STAGE_X && DIAG == 0) {
            // stage X[BK][BM=8] into TG: 128 threads x 16B (NSG=4 only)
            const uint4 v = *reinterpret_cast<device const uint4*>(X + ulong(tid >> 4) * K + g * 128u + (tid & 15u) * 8u);
            *reinterpret_cast<threadgroup uint4*>(Atg + (tid >> 4) * 128u + (tid & 15u) * 8u) = v;
        }
        if constexpr (FAST) {
            // ping-pong scale row preload (one device half load per thread per group)
            Stg[(g & 1u) * 32u + tid] = S[ulong(n0 + tid) * ng + g];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (DIAG == 0) {
            if constexpr (STAGE_X) op.run(mA0tg, tB, acc);
            else { auto mA = tA.slice(int(g * 128u), 0); op.run(mA, tB, acc); }
        } else if constexpr (DIAG == 2 || DIAG == 4) {
            auto mA = tA.slice(int(g * 128u), 0);
            op.run(mA, tB, acc);
        } else if constexpr (DIAG == 3) {
            op.run(mA0tg, tB, acc);
        } else {
            // DIAG 1: checksum read of all words written by other threads (keeps stores live)
            chk ^= reinterpret_cast<threadgroup uint*>(Braw)[(tid * 7u + g * 3u) % nwords];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (FAST) {
            const uint lane = tid & 31u;
            const uint nb = ((lane & 8u) ? 8u : 0u) + ((lane & 1u) ? 4u : 0u);
            threadgroup const half* sg = Stg + (g & 1u) * 32u;
            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                const uint nr = nb + uint(j);
                fout[j] = fma(acc[j], float(sg[nr]), fout[j]);
                fout[4 + j] = fma(acc[8 + j], float(sg[nr + 16u]), fout[4 + j]);
                acc[j] = 0.0f;
                acc[8 + j] = 0.0f;
            }
        } else if constexpr (DIAG == 0 || DIAG == 2) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < CAP; ++i) {
                if (i < acc.get_capacity() && val[i]) {
                    const float s = float(S[ulong(nco[i]) * ng + g]);
                    outv[i] = fma(acc[i], s, outv[i]);
                    acc[i] = 0.0f;
                }
            }
        } else if constexpr (DIAG == 4) {
            const float s = float(S[ulong(nco[0]) * ng + g]);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < CAP; ++i) {
                if (i < acc.get_capacity() && val[i]) {
                    outv[i] = fma(acc[i], s, outv[i]);
                    acc[i] = 0.0f;
                }
            }
        } else if constexpr (DIAG == 3) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < CAP; ++i) {
                if (i < acc.get_capacity() && val[i]) { outv[i] += acc[i]; acc[i] = 0.0f; }
            }
        }
    }
    if constexpr (DIAG == 1) {
        if (tid == 0u) Y[0] = half(float(chk & 1u));
        return;
    }
    if constexpr (FAST) {
        const uint lane = tid & 31u;
        const uint m = ((lane >> 1) & 3u) | ((lane >> 4) << 2);
        const uint nb = ((lane & 8u) ? 8u : 0u) + ((lane & 1u) ? 4u : 0u);
        if (m < M) {
            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                const uint nr = n0 + nb + uint(j);
                const uint nr2 = nr + 16u;
                if (nr < N) Y[ulong(m) * N + nr] = half(fout[j]);
                if (nr2 < N) Y[ulong(m) * N + nr2] = half(fout[4 + j]);
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < CAP; ++i) {
            if (i < acc.get_capacity() && val[i]) {
                if (nco[i] < N && mco[i] < M) Y[ulong(mco[i]) * N + ulong(nco[i])] = half(outv[i]);
            }
        }
    }
}

#define DEF_KXW(NAME, BN_, FMT_, DIAG_, NSG_, BM_, STAGEX_, UNP_) \
kernel void NAME(device const half* X [[buffer(0)]], device const uchar* Wraw [[buffer(1)]], \
    device const ushort* WB [[buffer(2)]], device const half* S [[buffer(3)]], \
    device half* Y [[buffer(4)]], device const uint* lut1 [[buffer(5)]], \
    device const ushort* lut2 [[buffer(6)]], constant P& p [[buffer(7)]], \
    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) { \
    threadgroup uchar Braw[BN_ * 128 / 4 + 64]; \
    threadgroup half Atg[((STAGEX_ || DIAG_ == 3) ? BM_ * 128 : 8)]; \
    threadgroup half Stg[64]; \
    int2_impl<BN_, FMT_, DIAG_, NSG_, BM_, STAGEX_, UNP_>(X, Wraw, WB, S, Y, lut1, lut2, p, Braw, Atg, Stg, tid, tg); \
}
#define DEF_KX(NAME, BN_, FMT_, DIAG_, NSG_, BM_, STAGEX_) DEF_KXW(NAME, BN_, FMT_, DIAG_, NSG_, BM_, STAGEX_, 0)
#define DEF_K(NAME, BN_, FMT_, DIAG_) DEF_KX(NAME, BN_, FMT_, DIAG_, 4, 8, false)
DEF_K(k_v1_bn32, 32, 0, 0)
DEF_K(k_v2_bn32, 32, 1, 0)
DEF_K(k_v1_bn64, 64, 0, 0)
DEF_K(k_v2_bn64, 64, 1, 0)
DEF_K(k_v1_diag_unpack, 32, 0, 1)
DEF_K(k_v2_diag_unpack, 32, 1, 1)
DEF_K(k_v1_diag_mma, 32, 0, 2)
DEF_KX(k_v1_mma_pureTG, 32, 0, 3, 4, 8, false)
DEF_KX(k_v1_mma_pureTG_bm16, 32, 0, 3, 4, 16, false)
DEF_KX(k_v1_nsg1, 32, 0, 0, 1, 8, false)
DEF_KX(k_v1_nsg2, 32, 0, 0, 2, 8, false)
DEF_KX(k_v1_nsg1_mma, 32, 0, 2, 1, 8, false)
DEF_KX(k_v1_nsg1_mma1s, 32, 0, 4, 1, 8, false)
DEF_KX(k_v1_nsg2_mma, 32, 0, 2, 2, 8, false)
DEF_KX(k_v1_bm16, 32, 0, 0, 4, 16, false)
DEF_KX(k_v1_bm16_mma, 32, 0, 2, 4, 16, false)
DEF_KX(k_v1_stageX, 32, 0, 0, 4, 8, true)
DEF_KX(k_v1_diag_unpack_nsg1, 32, 0, 1, 1, 8, false)
DEF_KXW(k_v1_row_nsg4, 32, 0, 0, 4, 8, false, 1)
DEF_KXW(k_v1_row_nsg2, 32, 0, 0, 2, 8, false, 1)
DEF_KXW(k_v1_row_nsg1, 32, 0, 0, 1, 8, false, 1)
DEF_KXW(k_v2_row_nsg1, 32, 1, 0, 1, 8, false, 1)
DEF_KXW(k_v1_row_nsg1_bn64, 64, 0, 0, 1, 8, false, 1)
DEF_KXW(k_v2_row_nsg1_bn64, 64, 1, 0, 1, 8, false, 1)
DEF_KXW(k_v1_row_nsg1_unpack, 32, 0, 1, 1, 8, false, 1)
DEF_KXW(k_v2_row_nsg1_unpack, 32, 1, 1, 1, 8, false, 1)
DEF_KX(k_v2_nsg1_mma, 32, 1, 2, 1, 8, false)
DEF_KX(k_v1_dma_bn64_n4, 64, 0, 2, 4, 8, false)
DEF_KX(k_v1_dma_bn64_n2, 64, 0, 2, 2, 8, false)
DEF_KX(k_v1_ptg_bn64, 64, 0, 3, 4, 8, false)
DEF_KXW(k_v2_row_nsg2, 32, 1, 0, 2, 8, false, 1)
DEF_KXW(k_v1_row_nsg2b, 32, 0, 0, 2, 8, false, 1)

template <int BM, int BN, int BK>
inline void pure_mma_kernel(device half* Y, constant P& p, threadgroup uchar* Braw,
                            threadgroup half* Atg, uint tid, uint2 tg) {
    const uint ng = uint(p.ng), N = uint(p.N);
    constexpr int NG = BK / 128;
    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Atg, dextents<int32_t, 2>(BK, BM));
    auto tB = tensor<threadgroup metal::int2b_format, dextents<int32_t, 2>, tensor_inline>(Braw, dextents<int32_t, 2>(BK, BN));
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;
    for (uint i = tid; i < uint(BN * BK / 16); i += 128u) reinterpret_cast<threadgroup uint*>(Braw)[i] = 0x55555555u;
    for (uint i = tid; i < uint(BM * BK); i += 128u) Atg[i] = half(0.03125h);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    const uint ntiles = ng / uint(NG);
    for (uint t = 0u; t < ntiles; ++t) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(mA, tB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) { tot += acc[i]; acc[i] = 0.0f; }
        }
    }
    Y[ulong(tg.x) * 128u + tid] = half(tot);
}

#define DEF_PURE(NAME, BM_, BN_, BK_) \
kernel void NAME(device const half* X [[buffer(0)]], device const uchar* Wraw [[buffer(1)]], \
    device const ushort* WB [[buffer(2)]], device const half* S [[buffer(3)]], device half* Y [[buffer(4)]], \
    device const uint* lut1 [[buffer(5)]], device const ushort* lut2 [[buffer(6)]], constant P& p [[buffer(7)]], \
    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) { \
    (void)X; (void)Wraw; (void)WB; (void)S; (void)lut1; (void)lut2; \
    threadgroup uchar Braw[BN_ * BK_ / 4 + 64]; \
    threadgroup half Atg[BM_ * BK_]; \
    pure_mma_kernel<BM_, BN_, BK_>(Y, p, Braw, Atg, tid, tg); }
DEF_PURE(k_pure_bm8_bn32_bk128, 8, 32, 128)
DEF_PURE(k_pure_bm8_bn32_bk256, 8, 32, 256)
DEF_PURE(k_pure_bm16_bn32_bk128, 16, 32, 128)
DEF_PURE(k_pure_bm16_bn64_bk128, 16, 64, 128)
DEF_PURE(k_pure_bm16_bn128_bk128, 16, 128, 128)
DEF_PURE(k_pure_bm32_bn64_bk128, 32, 64, 128)

template <int NSG>
inline void layout_dump(device half* Y, threadgroup uchar* Braw, uint tid) {
    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        nullptr, dextents<int32_t, 2>(128, 8));
    auto tB = tensor<threadgroup metal::int2b_format, dextents<int32_t, 2>, tensor_inline>(
        Braw, dextents<int32_t, 2>(128, 32));
    constexpr auto desc = matmul2d_descriptor(8, 32, 128, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto mY = tensor<device half, dextents<int32_t, 2>, tensor_inline>(Y, dextents<int32_t, 2>(32, 8));
    auto mA0 = tA.slice(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    const uint cap = acc.get_capacity();
    if (tid < 64u) {
        for (uint i = 0; i < 12u; ++i) Y[tid * 26u + i * 2u + 1u] = half(0.0h);
        Y[tid * 26u + 25u] = half(float(cap));
        for (uint i = 0; i < cap && i < 12u; ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                Y[tid * 26u + i * 2u] = half(float(idx[0]));
                Y[tid * 26u + i * 2u + 1u] = half(float(idx[1]));
            }
        }
    }
}
#define DEF_L(NAME, NSG_) \
kernel void NAME(device const half* X [[buffer(0)]], device const uchar* Wraw [[buffer(1)]], \
    device const ushort* WB [[buffer(2)]], device const half* S [[buffer(3)]], device half* Y [[buffer(4)]], \
    device const uint* lut1 [[buffer(5)]], device const ushort* lut2 [[buffer(6)]], constant P& p [[buffer(7)]], \
    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) { \
    threadgroup uchar Braw[32 * 128 / 4 + 64]; \
    layout_dump<NSG_>(Y, Braw, tid); }
DEF_L(k_layout_nsg1, 1)
DEF_L(k_layout_nsg2, 2)
DEF_L(k_layout_nsg4, 4)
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

static uint16_t hbits(float v) {
    _Float16 h = (_Float16)v;
    uint16_t u; std::memcpy(&u, &h, 2); return u;
}
static float h2f(uint16_t u) {
    _Float16 h; std::memcpy(&h, &u, 2); return float(h);
}

// v1 SWAR pack of 16 trits (trit in {-1,0,1}) -> uint32 (packer.cpp layout)
static uint32_t pack_swar16(const int8_t t[16]) {
    uint32_t u = 0;
    for (int g = 0; g < 4; ++g)
        for (int c = 0; c < 4; ++c) {
            const uint32_t d = uint32_t(t[g * 4 + c] + 1);
            u |= (d & 3u) << (c * 8 + g * 2);
        }
    return u;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        bool do_check = false, do_bench = false, compile_only = false, do_layout = false, do_audit = false;
        int reps = 3;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--check") == 0) do_check = true;
            else if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
            else if (std::strcmp(argv[i], "--layout") == 0) do_layout = true;
            else if (std::strcmp(argv[i], "--audit") == 0) do_audit = true;
            else if (std::strcmp(argv[i], "--compile-test") == 0) compile_only = true;
        }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { std::fprintf(stderr, "NO_DEVICE\n"); return 1; }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        std::string err; double cms = 0;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--check40") == 0) {
                std::string e40; double c40 = 0;
                id<MTLLibrary> l40 = compile_lib(dev, kMetal, MTLLanguageVersion4_0, e40, c40);
                std::printf("LIB40 compile=%s %.0fms %s\n", l40 ? "OK" : "FAIL", c40, e40.substr(0, 800).c_str());
                return 0;
            }
        }
        id<MTLLibrary> lib = compile_lib(dev, kMetal, MTLLanguageVersion4_1, err, cms);
        std::printf("LIB compile=%s %.0fms %s\n", lib ? "OK" : "FAIL", cms, err.substr(0, 1200).c_str());
        if (!lib) return 1;

        // LUT1: v1 SWAR byte -> spread of mapped int2 codes at byte positions 8g
        // source byte b holds d_g (2-bit at bit 2g), g=0..3; code = (d==0?3:d-1)
        std::vector<uint32_t> lut1(256);
        for (uint32_t b = 0; b < 256; ++b) {
            uint32_t r = 0;
            for (int g = 0; g < 4; ++g) {
                uint32_t d = (b >> (2 * g)) & 3u;
                uint32_t code = (d == 0u) ? 3u : (d == 1u ? 0u : 1u);
                r |= (code & 3u) << (8 * g);
            }
            lut1[b] = r;
        }
        // LUT2: base243 byte -> 5 trit codes in 10 bits (code0 at bits 0-1...)
        std::vector<uint16_t> lut2(256);
        for (uint32_t b = 0; b < 256; ++b) {
            uint32_t v = b, r = 0;
            for (int i = 0; i < 5; ++i) {
                uint32_t d = (b < 243u) ? (v % 3u) : 0u;
                v /= 3u;
                uint32_t code = (d == 0u) ? 3u : (d == 1u ? 0u : 1u);
                r |= (code & 3u) << (2 * i);
            }
            lut2[b] = uint16_t(r);
        }
        id<MTLBuffer> lut1B = [dev newBufferWithBytes:lut1.data() length:256 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> lut2B = [dev newBufferWithBytes:lut2.data() length:256 * 2 options:MTLResourceStorageModeShared];

        if (compile_only) {
            for (auto nm : {"k_v1_bn32", "k_v2_bn32", "k_v1_bn64", "k_v2_bn64",
                            "k_v1_diag_unpack", "k_v2_diag_unpack", "k_v1_diag_mma",
                            "k_v1_mma_pureTG", "k_v1_mma_pureTG_bm16", "k_v1_nsg1", "k_v1_nsg2",
                            "k_v1_nsg1_mma", "k_v1_nsg1_mma1s", "k_v1_nsg2_mma", "k_v1_bm16",
                            "k_v1_bm16_mma", "k_v1_stageX", "k_v1_diag_unpack_nsg1",
                            "k_v1_row_nsg4", "k_v1_row_nsg2", "k_v1_row_nsg1", "k_v2_row_nsg1",
                            "k_v1_row_nsg1_bn64", "k_v2_row_nsg1_bn64", "k_v1_row_nsg1_unpack",
                            "k_v2_row_nsg1_unpack", "k_v2_row_nsg2", "k_v1_row_nsg2b",
                            "k_v1_dma_bn64_n4", "k_v1_dma_bn64_n2", "k_v1_ptg_bn64",
                            "k_pure_bm8_bn32_bk128", "k_pure_bm8_bn32_bk256",
                            "k_pure_bm16_bn32_bk128", "k_pure_bm16_bn64_bk128",
                            "k_pure_bm16_bn128_bk128", "k_pure_bm32_bn64_bk128"}) {
                std::string pe;
                auto ps = make_pso(dev, lib, nm, pe);
                std::printf("PSO %-20s %s tgmem=%zu %s\n", nm, ps ? "OK" : "FAIL",
                            ps ? (size_t)[ps staticThreadgroupMemoryLength] : 0, pe.substr(0, 300).c_str());
            }
            return 0;
        }

        if (do_layout) {
            id<MTLBuffer> Xb = mk_buf(dev, 8 * 128 * 2, 0);
            id<MTLBuffer> Yb = mk_buf(dev, 64 * 26 * 2 + 256, 0);
            int32_t pp[4] = {8, 32, 128, 1};
            for (auto nm : {"k_layout_nsg1", "k_layout_nsg2", "k_layout_nsg4"}) {
                std::string pe;
                auto ps = make_pso(dev, lib, nm, pe);
                if (!ps) { std::printf("LAYOUT %s PSO_FAIL %s\n", nm, pe.substr(0, 200).c_str()); continue; }
                std::memset([Yb contents], 0, Yb.length);
                int nth = std::strcmp(nm, "k_layout_nsg1") == 0 ? 32 : (std::strcmp(nm, "k_layout_nsg2") == 0 ? 64 : 128);
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    [e setComputePipelineState:ps];
                    [e setBuffer:Xb offset:0 atIndex:0]; [e setBuffer:Xb offset:0 atIndex:1];
                    [e setBuffer:Xb offset:0 atIndex:2]; [e setBuffer:Xb offset:0 atIndex:3];
                    [e setBuffer:Yb offset:0 atIndex:4]; [e setBuffer:lut1B offset:0 atIndex:5];
                    [e setBuffer:lut2B offset:0 atIndex:6]; [e setBytes:pp length:sizeof(pp) atIndex:7];
                    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
                    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
                const uint16_t* yh = (const uint16_t*)[Yb contents];
                std::printf("LAYOUT %s cap=%.0f\n", nm, h2f(yh[25]));
                for (int t = 0; t < nth; ++t) {
                    std::printf("  tid=%2d:", t);
                    for (int i = 0; i < 8; ++i) {
                        std::printf(" (%.0f,%.0f)", h2f(yh[t * 26 + i * 2]), h2f(yh[t * 26 + i * 2 + 1]));
                    }
                    std::printf(" | (%.0f,%.0f) (%.0f,%.0f)\n",
                                h2f(yh[t * 26 + 16]), h2f(yh[t * 26 + 17]),
                                h2f(yh[t * 26 + 18]), h2f(yh[t * 26 + 19]));
                }
            }
            return 0;
        }

        // ---------------- numerical quality audit (realistic distributions) ----------------
        if (do_audit) {
            const int M = 8, N = 512, K = 1024, ng = K / 128, TRIALS = 10;
            uint64_t s = 987654321ull;
            auto rnd = [&]() { s = s * 6364136223846793005ull + 1442695040888963407ull; return uint32_t(s >> 33); };
            auto rndf = [&]() { return float(rnd() & 0xffffff) / float(0x1000000); };
            for (int fmt = 0; fmt < 2; ++fmt) {
                std::string pe;
                id<MTLComputePipelineState> ps = make_pso(dev, lib, fmt == 0 ? "k_v1_row_nsg2b" : "k_v2_row_nsg2", pe);
                if (!ps) { std::printf("AUDIT fmt=%d PSO_FAIL %s\n", fmt, pe.substr(0, 160).c_str()); continue; }
                int top1_ok = 0; double worst_nrmse = 0, worst_maxabs = 0, sum_nrmse = 0;
                long top1_tot = 0, top1_same = 0;
                for (int tr = 0; tr < TRIALS; ++tr) {
                    std::vector<int8_t> trits(size_t(N) * K);
                    for (auto& v : trits) {
                        uint32_t r = rnd() % 100;
                        v = (r < 21) ? 0 : ((r < 60) ? 1 : -1);  // ~21% zeros like ternary LLMs
                    }
                    std::vector<uint16_t> sc(size_t(N) * ng), xb(size_t(M) * K);
                    for (int n = 0; n < N; ++n)
                        for (int g = 0; g < ng; ++g) {
                            // lognormal-ish scales 0.015..0.085
                            float u = rndf();
                            sc[size_t(n) * ng + g] = hbits(0.015f + 0.07f * u * u);
                        }
                    for (auto& v : xb) {
                        // gaussian-ish activation ~ N(0, 0.5)
                        float a = (rndf() + rndf() + rndf() + rndf() - 2.0f) * 0.43f;
                        v = hbits(a);
                    }
                    std::vector<uint8_t> w1(size_t(N) * ng * 32);
                    std::vector<uint8_t> w2(size_t(N) * ng * 24);
                    std::vector<uint16_t> w2b(size_t(N) * ng);
                    for (int n = 0; n < N; ++n)
                        for (int g = 0; g < ng; ++g) {
                            int8_t t[128];
                            for (int k = 0; k < 128; ++k) t[k] = trits[n * K + g * 128 + k];
                            for (int w = 0; w < 8; ++w) {
                                uint32_t u = pack_swar16(t + w * 16);
                                std::memcpy(&w1[(size_t(n) * ng + g) * 32 + w * 4], &u, 4);
                            }
                            uint8_t* base = &w2[(size_t(n) * ng + g) * 24];
                            for (int by = 0; by < 24; ++by) {
                                uint32_t v = 0, p3 = 1;
                                for (int i = 0; i < 5; ++i) { v += uint32_t(t[by * 5 + i] + 1) * p3; p3 *= 3; }
                                base[by] = uint8_t(v);
                            }
                            uint32_t b0 = 0, b1 = 0, p3 = 1;
                            for (int i = 0; i < 5; ++i) { b0 += uint32_t(t[120 + i] + 1) * p3; p3 *= 3; }
                            p3 = 1;
                            for (int i = 0; i < 3; ++i) { b1 += uint32_t(t[125 + i] + 1) * p3; p3 *= 3; }
                            w2b[size_t(n) * ng + g] = uint16_t(b0 | (b1 << 8));
                        }
                    id<MTLBuffer> X = [dev newBufferWithBytes:xb.data() length:xb.size() * 2 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> S = [dev newBufferWithBytes:sc.data() length:sc.size() * 2 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> W = [dev newBufferWithBytes:(fmt == 0 ? w1.data() : w2.data())
                                                       length:(fmt == 0 ? w1.size() : w2.size())
                                                      options:MTLResourceStorageModeShared];
                    id<MTLBuffer> WB = [dev newBufferWithBytes:w2b.data() length:w2b.size() * 2 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> Y = mk_buf(dev, size_t(M) * N * 2, 0);
                    int32_t pp[4] = {M, N, K, ng};
                    @autoreleasepool {
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                        [e setComputePipelineState:ps];
                        [e setBuffer:X offset:0 atIndex:0]; [e setBuffer:W offset:0 atIndex:1];
                        [e setBuffer:WB offset:0 atIndex:2]; [e setBuffer:S offset:0 atIndex:3];
                        [e setBuffer:Y offset:0 atIndex:4]; [e setBuffer:lut1B offset:0 atIndex:5];
                        [e setBuffer:lut2B offset:0 atIndex:6]; [e setBytes:pp length:sizeof(pp) atIndex:7];
                        [e dispatchThreadgroups:MTLSizeMake(N / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    }
                    std::vector<uint16_t> yb(size_t(M) * N);
                    std::memcpy(yb.data(), [Y contents], yb.size() * 2);
                    double max_abs = 0, sum_e2 = 0, sum_r2 = 0;
                    int trial_rows_ok = 0;
                    for (int m = 0; m < M; ++m) {
                        double best_ref = -1e30; int arg_ref = -1, arg_got = -1; double best_got = -1e30;
                        for (int n = 0; n < N; ++n) {
                            double ref = 0;
                            for (int g = 0; g < ng; ++g) {
                                double dot = 0;
                                for (int k = 0; k < 128; ++k)
                                    dot += double(trits[n * K + g * 128 + k]) * double(h2f(xb[m * K + g * 128 + k]));
                                ref += double(h2f(sc[n * ng + g])) * dot;
                            }
                            double got = double(h2f(yb[m * N + n]));
                            double e = std::fabs(got - ref);
                            max_abs = std::max(max_abs, e);
                            sum_e2 += e * e; sum_r2 += ref * ref;
                            if (ref > best_ref) { best_ref = ref; arg_ref = n; }
                            if (got > best_got) { best_got = got; arg_got = n; }
                        }
                        top1_tot++;
                        if (arg_ref == arg_got) { top1_same++; trial_rows_ok++; }
                    }
                    if (trial_rows_ok == M) top1_ok++;
                    double nrmse = 100.0 * std::sqrt(sum_e2 / std::max(sum_r2, 1e-30));
                    worst_nrmse = std::max(worst_nrmse, nrmse);
                    worst_maxabs = std::max(worst_maxabs, max_abs);
                    sum_nrmse += nrmse;
                }
                std::printf("AUDIT %s trials=%d NRMSE_mean=%.4f%% NRMSE_max=%.4f%% maxAbs=%.5f "
                            "top1_rows=%ld/%ld (%.2f%%) top1_trials_all_rows=%d/%d\n",
                            fmt == 0 ? "v1_int2_mma_m8" : "v2_int2_mma_m8", TRIALS,
                            sum_nrmse / TRIALS, worst_nrmse, worst_maxabs,
                            top1_same, top1_tot, 100.0 * double(top1_same) / double(std::max(top1_tot, 1L)),
                            top1_ok, TRIALS);
            }
            return 0;
        }

        // ---------------- correctness check ----------------
        if (do_check) {
            const int M = 8, N = 64, K = 256, ng = K / 128;
            std::vector<int8_t> trits(N * K);
            uint64_t s = 1234567ull;
            auto rnd = [&]() { s = s * 6364136223846793005ull + 1442695040888963407ull; return uint32_t(s >> 33); };
            for (int i = 0; i < N * K; ++i) {
                uint32_t r = rnd() % 7;
                trits[i] = (r < 2) ? -1 : (r < 4 ? 0 : 1);
            }
            std::vector<uint16_t> sc(N * ng), xb(M * K);
            for (auto& v : sc) v = hbits(0.005f + 0.01f * float(rnd() % 100) / 100.0f);
            for (auto& v : xb) v = hbits((float(rnd() % 2001) / 1000.0f) - 1.0f);
            // v1 packed (bytes per group g: 8 uint32)
            std::vector<uint8_t> w1(size_t(N) * ng * 32);
            for (int n = 0; n < N; ++n)
                for (int g = 0; g < ng; ++g) {
                    int8_t t[128];
                    for (int k = 0; k < 128; ++k) t[k] = trits[n * K + g * 128 + k];
                    for (int w = 0; w < 8; ++w) {
                        uint32_t u = pack_swar16(t + w * 16);
                        std::memcpy(&w1[(size_t(n) * ng + g) * 32 + w * 4], &u, 4);
                    }
                }
            // v2 packed: per (n,g): 24 bytes WA + ushort WB tail
            std::vector<uint8_t> w2(size_t(N) * ng * 24);
            std::vector<uint16_t> w2b(size_t(N) * ng);
            for (int n = 0; n < N; ++n)
                for (int g = 0; g < ng; ++g) {
                    int8_t t[128];
                    for (int k = 0; k < 128; ++k) t[k] = trits[n * K + g * 128 + k];
                    uint8_t* base = &w2[(size_t(n) * ng + g) * 24];
                    for (int by = 0; by < 24; ++by) {
                        uint32_t v = 0, p3 = 1;
                        for (int i = 0; i < 5; ++i) { v += uint32_t(t[by * 5 + i] + 1) * p3; p3 *= 3; }
                        base[by] = uint8_t(v);
                    }
                    uint32_t b0 = 0, b1 = 0, p3 = 1;
                    for (int i = 0; i < 5; ++i) { b0 += uint32_t(t[120 + i] + 1) * p3; p3 *= 3; }
                    p3 = 1;
                    for (int i = 0; i < 3; ++i) { b1 += uint32_t(t[125 + i] + 1) * p3; p3 *= 3; }
                    w2b[size_t(n) * ng + g] = uint16_t(b0 | (b1 << 8));
                }
            auto check_one = [&](const char* kname, int fmt) {
                std::string pe;
                id<MTLComputePipelineState> ps = make_pso(dev, lib, kname, pe);
                if (!ps) { std::printf("CHECK %-8s PSO_FAIL %s\n", kname, pe.substr(0, 200).c_str()); return; }
                id<MTLBuffer> X = [dev newBufferWithBytes:xb.data() length:xb.size() * 2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> S = [dev newBufferWithBytes:sc.data() length:sc.size() * 2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> W = [dev newBufferWithBytes:(fmt == 0 ? w1.data() : w2.data())
                                                   length:(fmt == 0 ? w1.size() : w2.size())
                                                  options:MTLResourceStorageModeShared];
                id<MTLBuffer> WB = [dev newBufferWithBytes:w2b.data() length:w2b.size() * 2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> Y = mk_buf(dev, size_t(M) * N * 2, 0);
                int32_t pp[4] = {M, N, K, ng};
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    [e setComputePipelineState:ps];
                    [e setBuffer:X offset:0 atIndex:0]; [e setBuffer:W offset:0 atIndex:1];
                    [e setBuffer:WB offset:0 atIndex:2]; [e setBuffer:S offset:0 atIndex:3];
                    [e setBuffer:Y offset:0 atIndex:4]; [e setBuffer:lut1B offset:0 atIndex:5];
                    [e setBuffer:lut2B offset:0 atIndex:6]; [e setBytes:pp length:sizeof(pp) atIndex:7];
                    [e dispatchThreadgroups:MTLSizeMake(N / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
                std::vector<uint16_t> yb(size_t(M) * N);
                std::memcpy(yb.data(), [Y contents], yb.size() * 2);
                double max_err = 0, max_ref = 0, sum_e2 = 0, sum_r2 = 0;
                for (int m = 0; m < M; ++m)
                    for (int n = 0; n < N; ++n) {
                        double ref = 0;
                        for (int g = 0; g < ng; ++g) {
                            double dot = 0;
                            for (int k = 0; k < 128; ++k)
                                dot += double(trits[n * K + g * 128 + k]) * double(h2f(xb[m * K + g * 128 + k]));
                            ref += double(h2f(sc[n * ng + g])) * dot;
                        }
                        double got = double(h2f(yb[m * N + n]));
                        double e = std::fabs(got - ref);
                        max_err = std::max(max_err, e);
                        max_ref = std::max(max_ref, std::fabs(ref));
                        sum_e2 += e * e; sum_r2 += ref * ref;
                    }
                std::printf("CHECK %-8s maxAbs=%.5f maxRef=%.3f nrmse=%.5f%% (ps0=%.4f)\n",
                            kname, max_err, max_ref, 100.0 * std::sqrt(sum_e2 / std::max(sum_r2, 1e-30)),
                            double(h2f(yb[0])));
            };
            check_one("k_v1_bn32", 0);
            check_one("k_v2_bn32", 1);
            check_one("k_v1_row_nsg1", 0);
            check_one("k_v2_row_nsg1", 1);
            check_one("k_v1_row_nsg4", 0);
            check_one("k_v1_row_nsg2b", 0);
            check_one("k_v2_row_nsg2", 1);
            return 0;
        }

        if (!do_bench) return 0;

        // allocate format buffers
        struct Bufs {
            id<MTLBuffer> W[7], WB[7], S[7];
            size_t sw[7], swb[7], ss[7];
        };
        Bufs fb[2];
        for (int fmt = 0; fmt < 2; ++fmt) {
            for (int i = 0; i < 7; ++i) {
                const Shape& sh = kShapes[i];
                const size_t ng = size_t(sh.K / 128);
                if (fmt == 0) {
                    fb[fmt].sw[i] = size_t(sh.N) * ng * 32 * sh.layers;
                    fb[fmt].swb[i] = 64;
                    fb[fmt].ss[i] = size_t(sh.N) * ng * 2 * sh.layers;
                    fb[fmt].W[i] = mk_buf(dev, fb[fmt].sw[i] + 64);
                    fill_u64(fb[fmt].W[i], 0x0706050403020100ull);
                } else {
                    fb[fmt].sw[i] = size_t(sh.N) * ng * 24 * sh.layers;
                    fb[fmt].swb[i] = size_t(sh.N) * ng * 2 * sh.layers;
                    fb[fmt].ss[i] = size_t(sh.N) * ng * 2 * sh.layers;
                    fb[fmt].W[i] = mk_buf(dev, fb[fmt].sw[i] + 64);
                    fb[fmt].WB[i] = mk_buf(dev, fb[fmt].swb[i] + 64);
                    fb[fmt].ss[i] = size_t(sh.N) * ng * 2 * sh.layers;
                    fill_u64(fb[fmt].W[i], 0x0706050403020100ull);
                    fill_u64(fb[fmt].WB[i], 0x0000000000000000ull);
                }
                fb[fmt].S[i] = mk_buf(dev, fb[fmt].ss[i] + 64);
                uint16_t sb = hbits(0.01f);
                fill_u64(fb[fmt].S[i], (uint64_t(sb) << 48) | (uint64_t(sb) << 32) |
                                        (uint64_t(sb) << 16) | uint64_t(sb));
            }
        }
        id<MTLBuffer> Xbuf[7], Ybuf[7];
        uint16_t xbits = hbits(0.03125f);
        for (int i = 0; i < 7; ++i) {
            Xbuf[i] = mk_buf(dev, size_t(32) * kShapes[i].K * 2);
            Ybuf[i] = mk_buf(dev, size_t(32) * kShapes[i].N * 2);
            fill_u64(Xbuf[i], (uint64_t(xbits) << 48) | (uint64_t(xbits) << 32) |
                               (uint64_t(xbits) << 16) | uint64_t(xbits));
            // zero rows >= 8 so BM=16 padded variants see clean zeros for rows 8..15
            std::memset(static_cast<char*>([Xbuf[i] contents]) + size_t(8) * kShapes[i].K * 2,
                        0, size_t(24) * kShapes[i].K * 2);
        }

        struct Var { const char* name; const char* kn; int fmt; int bn; int bm; int nth; };
        std::vector<Var> vars = {
            {"v1_row_nsg4", "k_v1_row_nsg4", 0, 32, 8, 128},
            {"v1_row_nsg2", "k_v1_row_nsg2b", 0, 32, 8, 64},
            {"v1_row_nsg1", "k_v1_row_nsg1", 0, 32, 8, 32},
            {"v2_row_nsg2", "k_v2_row_nsg2", 1, 32, 8, 64},
            {"v2_row_nsg1", "k_v2_row_nsg1", 1, 32, 8, 32},
            {"v2_bn32", "k_v2_bn32", 1, 32, 8, 128},
            {"v1_diag_unpack", "k_v1_diag_unpack", 0, 32, 8, 128},
            {"v2_diag_unpack", "k_v2_diag_unpack", 1, 32, 8, 128},
            {"v2_row_nsg1_unpack", "k_v2_row_nsg1_unpack", 1, 32, 8, 32},
            {"v1_diag_mma", "k_v1_diag_mma", 0, 32, 8, 128},
            {"v1_pureTG_mma", "k_v1_mma_pureTG", 0, 32, 8, 128},
            {"v1_pureTG_bm16", "k_v1_mma_pureTG_bm16", 0, 32, 16, 128},
            {"v1_ptg_bn64", "k_v1_ptg_bn64", 0, 64, 8, 128},
            {"v1_dma_bn64_n4", "k_v1_dma_bn64_n4", 0, 64, 8, 128},
            {"v1_dma_bn64_n2", "k_v1_dma_bn64_n2", 0, 64, 8, 64},
            {"pure_m8_n32_bk128", "k_pure_bm8_bn32_bk128", 0, 32, 8, 128},
            {"pure_m8_n32_bk256", "k_pure_bm8_bn32_bk256", 0, 32, 8, 128},
            {"pure_m16_n32", "k_pure_bm16_bn32_bk128", 0, 32, 16, 128},
            {"pure_m16_n64", "k_pure_bm16_bn64_bk128", 0, 64, 16, 128},
            {"pure_m16_n128", "k_pure_bm16_bn128_bk128", 0, 128, 16, 128},
            {"pure_m32_n64", "k_pure_bm32_bn64_bk128", 0, 64, 32, 128},
            {"v1_nsg1_mma", "k_v1_nsg1_mma", 0, 32, 8, 32},
            {"v1_nsg2_mma", "k_v1_nsg2_mma", 0, 32, 8, 64},
        };
        for (auto& v : vars) {
            std::string pe;
            id<MTLComputePipelineState> ps = make_pso(dev, lib, v.kn, pe);
            if (!ps) { std::printf("RESULT %-18s PSO_FAIL %s\n", v.name, pe.substr(0, 200).c_str()); continue; }
            Bufs& f = fb[v.fmt];
            double total = 0; double proj[7]; bool allok = true;
            for (int i = 0; i < 7; ++i) {
                const Shape& sh = kShapes[i];
                int32_t pp[4] = {v.bm, sh.N, sh.K, sh.K / 128};
                bool ok = true;
                double ms = measure_cb(q, reps, [&](id<MTLComputeCommandEncoder> e) {
                    for (int l = 0; l < sh.layers; ++l) {
                        [e setComputePipelineState:ps];
                        [e setBuffer:Xbuf[i] offset:0 atIndex:0];
                        [e setBuffer:f.W[i] offset:size_t(l) * f.sw[i] / sh.layers atIndex:1];
                        [e setBuffer:f.WB[i] offset:size_t(l) * f.swb[i] / sh.layers atIndex:2];
                        [e setBuffer:f.S[i] offset:size_t(l) * f.ss[i] / sh.layers atIndex:3];
                        [e setBuffer:Ybuf[i] offset:0 atIndex:4];
                        [e setBuffer:lut1B offset:0 atIndex:5];
                        [e setBuffer:lut2B offset:0 atIndex:6];
                        [e setBytes:pp length:sizeof(pp) atIndex:7];
                        [e dispatchThreadgroups:MTLSizeMake(sh.N / v.bn, 1, 1)
                           threadsPerThreadgroup:MTLSizeMake(v.nth, 1, 1)];
                    }
                }, ok);
                if (!ok) allok = false;
                proj[i] = ms; total += ms;
            }
            double tf = 0;
            for (int i = 0; i < 7; ++i)
                tf += 2.0 * 8.0 * double(kShapes[i].N) * double(kShapes[i].K) * double(kShapes[i].layers);
            std::printf("RESULT %-16s total=%8.3f ms TOP/s=%5.2f %s proj=[%.2f %.2f %.2f %.2f %.2f %.2f %.2f]\n",
                        v.name, total, tf / (total * 1e9), allok ? "OK" : "CBFAIL",
                        proj[0], proj[1], proj[2], proj[3], proj[4], proj[5], proj[6]);
            std::fflush(stdout);
        }
    }
    return 0;
}
