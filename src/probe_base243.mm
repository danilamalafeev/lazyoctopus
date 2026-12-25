// Worktree-local microbenchmark probe for H6 Base-243 (5 trits/byte) decode GEMV vs
// the current 2bit_g128 Bonsai-2.5-27B M=1 GEMV kernel.
// Run ONLY through the bench daemon probe suite:
//   python3 scripts/bench_submit.py --suite probe --worktree "$PWD" \
//       --probe-argv build/probe_base243 --agent researcher --note "..."
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace {

typedef id<MTLComputeCommandEncoder> Enc;

struct Q35LinearParams { uint32_t M, N, K, num_g; };

static std::string nsstr(NSString* s) { return s ? std::string([s UTF8String]) : std::string(); }
static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static const char* kSrc = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct Q35LinearParams { uint M, N, K, num_g; };

// ===== v1 baseline: exact copy of gemv_2bit_g128_q35_impl<1> / gemv_2bit_g128_q35_m1 =====
template <uint MT>
inline void gemv_2bit_g128_q35_impl(
    device const half*        X,
    device const float*       GS,
    device const uint4*       W_row,
    device const half*        S_row,
    device half*              Y,
    constant Q35LinearParams& p,
    uint N_eff, uint row, uint sl, uint m_base
) {
    const uint num_g = p.num_g;
    float acc[MT];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MT; ++m) acc[m] = 0.0f;

    if (row < N_eff) {
        for (uint g = sl; g < num_g; g += 8u) {
            const uint4 r0 = W_row[g * 2u + 0u];
            const uint4 r1 = W_row[g * 2u + 1u];
            const float sg = float(S_row[g]);
            if (MT == 1u) {
                half4 h = 0.0h;
                device const half4* xp = reinterpret_cast<device const half4*>(X + ulong(m_base) * p.K + g * 128u);
                #pragma clang loop unroll(full)
                for (uint hi = 0u; hi < 2u; ++hi) {
                    const uint4 rr = (hi == 0u) ? r0 : r1;
                    device const half4* xh = xp + hi * 16u;
                    #pragma clang loop unroll(full)
                    for (uint c = 0u; c < 4u; ++c) {
                        const uint u = rr[c];
                        #pragma clang loop unroll(full)
                        for (uint j = 0u; j < 4u; ++j) {
                            const half4 w = half4(as_type<uchar4>((u >> (j * 2u)) & 0x03030303u));
                            h = fma(w, xh[c * 4u + j], h);
                        }
                    }
                }
                acc[0] += ((float(h.x + h.y) + float(h.z + h.w)) - GS[ulong(m_base) * num_g + g]) * sg;
            } else {
                acc[0] += 0.0f;
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < MT; ++m) {
        float v = acc[m];
        v += simd_shuffle_xor(v, 4u); v += simd_shuffle_xor(v, 2u); v += simd_shuffle_xor(v, 1u);
        if (sl == 0u && row < N_eff) Y[ulong(m_base + m) * N_eff + row] = half(v);
    }
}

#define DEF_Q2_M(nm, MT) \
kernel void nm( \
    device const half* X [[buffer(0)]], device const uint4* W [[buffer(1)]], \
    device const half* scales [[buffer(2)]], device half* Y [[buffer(3)]], \
    device const float* GS [[buffer(4)]], constant Q35LinearParams& p [[buffer(5)]], \
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
    uint2 tg_pos [[threadgroup_position_in_grid]]) { \
    const uint row = tg_pos.x * 8u + sg_id * 4u + (lane >> 3); \
    const uint sl  = lane & 7u; \
    const uint m_base = 0u; \
    gemv_2bit_g128_q35_impl<MT>(X, GS, W + ulong(row) * (p.num_g * 2u), scales + ulong(row) * p.num_g, Y, p, p.N, row, sl, m_base); \
}

DEF_Q2_M(gemv_2bit_g128_q35_m1, 1u)

// ===== Base-243 decode helpers =====
// Group of 128 trits = 26 bytes: 25 bytes x 5 trits (base-243 code = trit+1 in {0,1,2})
// + 1 byte x 3 trits. Stored as A = 24 bytes (6 uint32 words = 120 trits) and
// B = 2 bytes (trits 120..127, uint16). Same g128 scales as v1.
// Canonical trit order: byte j holds trits 5j..5j+4 (j=0..24), byte 25 holds trits 125..127.
// Unpack: 4 bytes = 20 trits = 5 aligned half4 -> same ascending-k half4 FMA chain as v1.

inline void word_from_uint4s(uint4 L0, uint4 L1, uint4 L2, uint4 L3,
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

inline void word_from_halfs(half4 lo0, half hi0, half4 lo1, half hi1, half4 lo2, half hi2, half4 lo3, half hi3,
    thread half4& w0, thread half4& w1, thread half4& w2, thread half4& w3, thread half4& w4) {
    w0 = lo0;
    w1 = half4(hi0, lo1.x, lo1.y, lo1.z);
    w2 = half4(lo1.w, hi1, lo2.x, lo2.y);
    w3 = half4(lo2.z, lo2.w, hi2, lo3.x);
    w4 = half4(lo3.y, lo3.z, lo3.w, hi3);
}

inline void word_from_mulshift(uint u,
    thread half4& w0, thread half4& w1, thread half4& w2, thread half4& w3, thread half4& w4) {
    const ushort4 b  = ushort4(as_type<uchar4>(u));
    const ushort4 q0 = (b * ushort(171)) >> 9;   // b/3
    const ushort4 q1 = (b * ushort(57))  >> 9;   // b/9
    const ushort4 q2 = (b * ushort(19))  >> 9;   // b/27
    const ushort4 q3 = (b * ushort(203)) >> 14;  // b/81
    const half4 d0 = half4(b - ushort(3) * q0);
    const half4 d1 = half4(q0 - ushort(3) * q1);
    const half4 d2 = half4(q1 - ushort(3) * q2);
    const half4 d3 = half4(q2 - ushort(3) * q3);
    const half4 d4 = half4(q3);
    w0 = half4(d0.x, d1.x, d2.x, d3.x);
    w1 = half4(d4.x, d0.y, d1.y, d2.y);
    w2 = half4(d3.y, d4.y, d0.z, d1.z);
    w3 = half4(d2.z, d3.z, d4.z, d0.w);
    w4 = half4(d1.w, d2.w, d3.w, d4.w);
}

// Build the 256-entry LUT (uint4 = 4 halfs codes0..3 + half code4) in threadgroup memory.
// Used by tg16 / tghalf variants; lut_half variant uses separate half4 + half arrays below.
#define B243_HEAD \
    const uint row = tg_pos.x * 8u + sg_id * 4u + (lane >> 3); \
    const uint sl  = lane & 7u; \
    const uint ng  = p.num_g; \
    if (row < p.N) { \
        device const uint2*  rowA = WA + ulong(row) * (ng * 3u); \
        device const ushort* rowB = WB + ulong(row) * ng; \
        device const half*   rowS = scales + ulong(row) * ng; \
        device const half4*  x4   = reinterpret_cast<device const half4*>(X); \
        float acc = 0.0f; \
        for (uint g = sl; g < ng; g += 8u) { \
            const uint2 q0 = rowA[g * 3u + 0u]; \
            const uint2 q1 = rowA[g * 3u + 1u]; \
            const uint2 q2 = rowA[g * 3u + 2u]; \
            const uint words[6] = { q0.x, q0.y, q1.x, q1.y, q2.x, q2.y }; \
            const uint tail = uint(rowB[g]); \
            const uint xbase = g * 32u; \
            half4 h = 0.0h;

#define B243_TAIL \
            { \
                const uint b0 = tail & 0xffu, b1 = (tail >> 8) & 0xffu; \
                half4 lo0, lo1; half hi0; \
                B243_LOOKUP_TAIL \
                h = fma(lo0, x4[xbase + 30u], h); \
                half4 w31 = half4(hi0, lo1.x, lo1.y, lo1.z); \
                h = fma(w31, x4[xbase + 31u], h); \
            } \
            const float sg = float(rowS[g]); \
            acc += ((float(h.x + h.y) + float(h.z + h.w)) - GS[g]) * sg; \
        } \
        acc += simd_shuffle_xor(acc, 4u); acc += simd_shuffle_xor(acc, 2u); acc += simd_shuffle_xor(acc, 1u); \
        if (sl == 0u) Y[row] = half(acc); \
    }

// ---- tg16: TG copy of uint4[256] (4 KB), 1 LDS.128 per byte ----
#define B243_LOOKUP_TAIL \
    { const uint4 L0 = tlut[b0], L1 = tlut[b1]; \
      lo0 = as_type<half4>(uint2(L0.x, L0.y)); hi0 = as_type<half>(ushort(L0.z & 0xffffu)); \
      lo1 = as_type<half4>(uint2(L1.x, L1.y)); }
#define B243_WORD(wi, u) \
    { const uchar4 b = as_type<uchar4>(u); \
      const uint4 L0 = tlut[b.x], L1 = tlut[b.y], L2 = tlut[b.z], L3 = tlut[b.w]; \
      half4 w0, w1, w2, w3, w4; \
      word_from_uint4s(L0, L1, L2, L3, w0, w1, w2, w3, w4); \
      const uint xi = xbase + (wi) * 5u; \
      h = fma(w0, x4[xi + 0u], h); h = fma(w1, x4[xi + 1u], h); \
      h = fma(w2, x4[xi + 2u], h); h = fma(w3, x4[xi + 3u], h); \
      h = fma(w4, x4[xi + 4u], h); }

kernel void gemv_b243_lut_tg(
    device const half* X [[buffer(0)]], device const uint2* WA [[buffer(1)]],
    device const ushort* WB [[buffer(2)]], device const half* scales [[buffer(3)]],
    device half* Y [[buffer(4)]], device const float* GS [[buffer(5)]],
    constant Q35LinearParams& p [[buffer(6)]], device const uint4* lut_src [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    threadgroup uint4 tlut[256];
    for (uint i = tid; i < 256u; i += 64u) tlut[i] = lut_src[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    B243_HEAD
    #pragma clang loop unroll(full)
    for (uint wi = 0u; wi < 6u; ++wi) { const uint u = words[wi]; B243_WORD(wi, u); }
    B243_TAIL
}
#undef B243_WORD
#undef B243_LOOKUP_TAIL

// ---- dev16: device LUT (L1-cached), no TG copy / barrier ----
#define B243_LOOKUP_TAIL \
    { const uint4 L0 = lut[b0], L1 = lut[b1]; \
      lo0 = as_type<half4>(uint2(L0.x, L0.y)); hi0 = as_type<half>(ushort(L0.z & 0xffffu)); \
      lo1 = as_type<half4>(uint2(L1.x, L1.y)); }
#define B243_WORD(wi, u) \
    { const uchar4 b = as_type<uchar4>(u); \
      const uint4 L0 = lut[b.x], L1 = lut[b.y], L2 = lut[b.z], L3 = lut[b.w]; \
      half4 w0, w1, w2, w3, w4; \
      word_from_uint4s(L0, L1, L2, L3, w0, w1, w2, w3, w4); \
      const uint xi = xbase + (wi) * 5u; \
      h = fma(w0, x4[xi + 0u], h); h = fma(w1, x4[xi + 1u], h); \
      h = fma(w2, x4[xi + 2u], h); h = fma(w3, x4[xi + 3u], h); \
      h = fma(w4, x4[xi + 4u], h); }

kernel void gemv_b243_lut_dev(
    device const half* X [[buffer(0)]], device const uint2* WA [[buffer(1)]],
    device const ushort* WB [[buffer(2)]], device const half* scales [[buffer(3)]],
    device half* Y [[buffer(4)]], device const float* GS [[buffer(5)]],
    constant Q35LinearParams& p [[buffer(6)]], device const uint4* lut [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    B243_HEAD
    #pragma clang loop unroll(full)
    for (uint wi = 0u; wi < 6u; ++wi) { const uint u = words[wi]; B243_WORD(wi, u); }
    B243_TAIL
}
#undef B243_WORD
#undef B243_LOOKUP_TAIL

// ---- tghalf: TG half4[256] lo + half[256] hi (2 LDS per byte, 10 B/byte TG traffic) ----
#define B243_LOOKUP_TAIL \
    { lo0 = lutlo[b0]; hi0 = luthi[b0]; lo1 = lutlo[b1]; }
#define B243_WORD(wi, u) \
    { const uchar4 b = as_type<uchar4>(u); \
      const half4 lo0 = lutlo[b.x], lo1 = lutlo[b.y], lo2 = lutlo[b.z], lo3 = lutlo[b.w]; \
      const half hi0 = luthi[b.x], hi1 = luthi[b.y], hi2 = luthi[b.z], hi3 = luthi[b.w]; \
      half4 w0, w1, w2, w3, w4; \
      word_from_halfs(lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3, w0, w1, w2, w3, w4); \
      const uint xi = xbase + (wi) * 5u; \
      h = fma(w0, x4[xi + 0u], h); h = fma(w1, x4[xi + 1u], h); \
      h = fma(w2, x4[xi + 2u], h); h = fma(w3, x4[xi + 3u], h); \
      h = fma(w4, x4[xi + 4u], h); }

kernel void gemv_b243_lut_tghalf(
    device const half* X [[buffer(0)]], device const uint2* WA [[buffer(1)]],
    device const ushort* WB [[buffer(2)]], device const half* scales [[buffer(3)]],
    device half* Y [[buffer(4)]], device const float* GS [[buffer(5)]],
    constant Q35LinearParams& p [[buffer(6)]], device const half* lut_src [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    threadgroup half4 lutlo[256];
    threadgroup half  luthi[256];
    for (uint i = tid; i < 256u; i += 64u) {
        const device half* e = lut_src + i * 8u;
        lutlo[i] = half4(e[0], e[1], e[2], e[3]);
        luthi[i] = e[4];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    B243_HEAD
    #pragma clang loop unroll(full)
    for (uint wi = 0u; wi < 6u; ++wi) { const uint u = words[wi]; B243_WORD(wi, u); }
    B243_TAIL
}
#undef B243_WORD
#undef B243_LOOKUP_TAIL

// ---- mulshift: table-free ushort4 mulshift, no LUT ----
#define B243_LOOKUP_TAIL \
    { half4 t0, t1, t2, t3, t4; \
      word_from_mulshift(b0, t0, t1, t2, t3, t4); lo0 = t0; hi0 = t1.x; \
      /* b1 = 3 trits -> reuse mulshift; lo1 = its first 3 codes */ \
      half4 u0, u1, u2, u3, u4; word_from_mulshift(b1, u0, u1, u2, u3, u4); lo1 = u0; }
#define B243_WORD(wi, u) \
    { half4 w0, w1, w2, w3, w4; \
      word_from_mulshift(u, w0, w1, w2, w3, w4); \
      const uint xi = xbase + (wi) * 5u; \
      h = fma(w0, x4[xi + 0u], h); h = fma(w1, x4[xi + 1u], h); \
      h = fma(w2, x4[xi + 2u], h); h = fma(w3, x4[xi + 3u], h); \
      h = fma(w4, x4[xi + 4u], h); }

kernel void gemv_b243_mulshift(
    device const half* X [[buffer(0)]], device const uint2* WA [[buffer(1)]],
    device const ushort* WB [[buffer(2)]], device const half* scales [[buffer(3)]],
    device half* Y [[buffer(4)]], device const float* GS [[buffer(5)]],
    constant Q35LinearParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]], uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    B243_HEAD
    #pragma clang loop unroll(full)
    for (uint wi = 0u; wi < 6u; ++wi) { const uint u = words[wi]; B243_WORD(wi, u); }
    B243_TAIL
}
#undef B243_WORD
#undef B243_LOOKUP_TAIL

// ---- tg8: 16 rows/TG (128 threads) with TG LUT, to amortize LUT init ----
kernel void gemv_b243_lut_tg8(
    device const half* X [[buffer(0)]], device const uint2* WA [[buffer(1)]],
    device const ushort* WB [[buffer(2)]], device const half* scales [[buffer(3)]],
    device half* Y [[buffer(4)]], device const float* GS [[buffer(5)]],
    constant Q35LinearParams& p [[buffer(6)]], device const uint4* lut_src [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg_pos [[threadgroup_position_in_grid]]
) {
    threadgroup uint4 tlut[256];
    for (uint i = tid; i < 256u; i += 128u) tlut[i] = lut_src[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // 4 SGs x 4 rows/SG = 16 rows per TG
    const uint row = tg_pos.x * 16u + sg_id * 4u + (lane >> 3);
    const uint sl  = lane & 7u;
    const uint ng  = p.num_g;
    if (row < p.N) {
        device const uint2*  rowA = WA + ulong(row) * (ng * 3u);
        device const ushort* rowB = WB + ulong(row) * ng;
        device const half*   rowS = scales + ulong(row) * ng;
        device const half4*  x4   = reinterpret_cast<device const half4*>(X);
        float acc = 0.0f;
        for (uint g = sl; g < ng; g += 8u) {
            const uint2 q0 = rowA[g * 3u + 0u];
            const uint2 q1 = rowA[g * 3u + 1u];
            const uint2 q2 = rowA[g * 3u + 2u];
            const uint words[6] = { q0.x, q0.y, q1.x, q1.y, q2.x, q2.y };
            const uint tail = uint(rowB[g]);
            const uint xbase = g * 32u;
            half4 h = 0.0h;
            #pragma clang loop unroll(full)
            for (uint wi = 0u; wi < 6u; ++wi) {
                const uchar4 b = as_type<uchar4>(words[wi]);
                const uint4 L0 = tlut[b.x], L1 = tlut[b.y], L2 = tlut[b.z], L3 = tlut[b.w];
                half4 w0, w1, w2, w3, w4;
                word_from_uint4s(L0, L1, L2, L3, w0, w1, w2, w3, w4);
                const uint xi = xbase + wi * 5u;
                h = fma(w0, x4[xi + 0u], h); h = fma(w1, x4[xi + 1u], h);
                h = fma(w2, x4[xi + 2u], h); h = fma(w3, x4[xi + 3u], h);
                h = fma(w4, x4[xi + 4u], h);
            }
            const uint b0 = tail & 0xffu, b1 = (tail >> 8) & 0xffu;
            const uint4 L0 = tlut[b0], L1 = tlut[b1];
            const half4 lo0 = as_type<half4>(uint2(L0.x, L0.y));
            const half hi0 = as_type<half>(ushort(L0.z & 0xffffu));
            const half4 lo1 = as_type<half4>(uint2(L1.x, L1.y));
            h = fma(lo0, x4[xbase + 30u], h);
            h = fma(half4(hi0, lo1.x, lo1.y, lo1.z), x4[xbase + 31u], h);
            const float sg = float(rowS[g]);
            acc += ((float(h.x + h.y) + float(h.z + h.w)) - GS[g]) * sg;
        }
        acc += simd_shuffle_xor(acc, 4u); acc += simd_shuffle_xor(acc, 2u); acc += simd_shuffle_xor(acc, 1u);
        if (sl == 0u) Y[row] = half(acc);
    }
}
)METAL";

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

static id<MTLBuffer> mk_buf(id<MTLDevice> dev, size_t n) {
    return [dev newBufferWithLength:std::max<size_t>(n, 256) options:MTLResourceStorageModeShared];
}

// deterministic xorshift32
static inline uint32_t xs(uint32_t& s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }

static inline uint16_t f2h(float f) {
    _Float16 h = (_Float16)f;
    uint16_t b; std::memcpy(&b, &h, 2); return b;
}
static inline float h2f(uint16_t v) {
    _Float16 h; std::memcpy(&h, &v, 2); return (float)h;
}

struct Shape { const char* name; uint32_t N, K; };

// Build the shared LUT table (256 entries x 8 halfs = 16 B each)
// entry b: halfs[0..3] = base-3 codes (trit+1) of digits 0..3, halfs[4] = digit 4.
static void build_lut(std::vector<uint16_t>& out_uint4, std::vector<uint16_t>& out_half) {
    out_uint4.assign(256 * 8, 0);
    out_half.assign(256 * 8, 0);
    for (uint32_t b = 0; b < 256; ++b) {
        uint32_t v = b;
        uint32_t d[5];
        for (int i = 0; i < 5; ++i) { d[i] = (b < 243) ? (v % 3u) : 0u; v /= 3u; }
        for (int i = 0; i < 5; ++i) {
            const uint16_t h = f2h((float)d[i]);
            out_uint4[b * 8 + i] = h;
            out_half[b * 8 + i] = h;
        }
    }
}

// Encode a trit row (values 0..2 = trit+1) into v1 2-bit SWAR words.
static void encode_v1(const uint8_t* codes, uint32_t K, uint32_t* out_words) {
    // word p//16, bit offset 8*(p%4) + 2*((p%16)//4)
    const uint32_t nwords = K / 16u;
    std::memset(out_words, 0, nwords * 4u);
    for (uint32_t p = 0; p < K; ++p) {
        const uint32_t w = p / 16u, e = p & 3u, j = (p & 15u) >> 2;
        out_words[w] |= uint32_t(codes[p]) << (8u * e + 2u * j);
    }
}

// Encode a group of 128 codes into v2 A[6 words] + B(uint16).
static void encode_v2_group(const uint8_t* c128, uint32_t* A6, uint16_t* Bv) {
    uint32_t bytes[26];
    for (uint32_t j = 0; j < 25; ++j) {
        uint32_t v = 0, p3 = 1;
        for (uint32_t i = 0; i < 5; ++i) { v += uint32_t(c128[j * 5u + i]) * p3; p3 *= 3u; }
        bytes[j] = v;
    }
    {
        uint32_t v = 0, p3 = 1;
        for (uint32_t i = 0; i < 3; ++i) { v += uint32_t(c128[125u + i]) * p3; p3 *= 3u; }
        bytes[25] = v;
    }
    for (uint32_t w = 0; w < 6; ++w)
        A6[w] = bytes[w * 4u] | (bytes[w * 4u + 1] << 8) | (bytes[w * 4u + 2] << 16) | (bytes[w * 4u + 3] << 24);
    *Bv = uint16_t(bytes[24] | (bytes[25] << 8));
}

} // namespace

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { std::printf("NO_DEVICE\n"); return 1; }
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion3_1;
        opts.mathMode = MTLMathModeFast;
        NSError* err = nil;
        double t0 = now_ms();
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kSrc] options:opts error:&err];
        if (!lib) { std::printf("COMPILE_FAIL %s\n", err ? nsstr([err localizedDescription]).c_str() : "?"); return 1; }
        std::printf("compiled in %.0f ms\n", now_ms() - t0);
        std::string e;
        id<MTLComputePipelineState> p_v1 = make_pso(dev, lib, "gemv_2bit_g128_q35_m1", e);
        id<MTLComputePipelineState> p_tg = make_pso(dev, lib, "gemv_b243_lut_tg", e);
        id<MTLComputePipelineState> p_dev = make_pso(dev, lib, "gemv_b243_lut_dev", e);
        id<MTLComputePipelineState> p_th = make_pso(dev, lib, "gemv_b243_lut_tghalf", e);
        id<MTLComputePipelineState> p_mul = make_pso(dev, lib, "gemv_b243_mulshift", e);
        id<MTLComputePipelineState> p_tg8 = make_pso(dev, lib, "gemv_b243_lut_tg8", e);
        if (!p_v1 || !p_tg || !p_dev || !p_th || !p_mul || !p_tg8) {
            std::printf("PSO_FAIL %s\n", e.c_str()); return 1;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];

        std::vector<uint16_t> lut_u4, lut_half;
        build_lut(lut_u4, lut_half);
        id<MTLBuffer> lut_buf = mk_buf(dev, lut_u4.size() * 2);
        std::memcpy(lut_buf.contents, lut_u4.data(), lut_u4.size() * 2);

        // GPU clock ramp warm-up: ~200 ms of back-to-back dispatches in one CB
        {
            id<MTLBuffer> wb = mk_buf(dev, 8 << 20);
            std::memset(wb.contents, 0x5a, 8 << 20);
            Q35LinearParams lp{1u, 4096u, 5120u, 40u};
            id<MTLBuffer> xb = mk_buf(dev, 5120u * 2u);
            id<MTLBuffer> sb = mk_buf(dev, 4096u * 40u * 2u);
            id<MTLBuffer> gb = mk_buf(dev, 40u * 4u);
            id<MTLBuffer> yb = mk_buf(dev, 4096u * 2u);
            for (int rep = 0; rep < 160; ++rep) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
                [en setComputePipelineState:p_v1];
                [en setBuffer:xb offset:0 atIndex:0]; [en setBuffer:wb offset:0 atIndex:1];
                [en setBuffer:sb offset:0 atIndex:2]; [en setBuffer:yb offset:0 atIndex:3];
                [en setBuffer:gb offset:0 atIndex:4]; [en setBytes:&lp length:sizeof(lp) atIndex:5];
                [en dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [en endEncoding]; [cb commit];
                if (rep % 16 == 15) [cb waitUntilCompleted];
            }
        }

        const Shape shapes[] = {
            {"gu_proj",  34816, 5120},
            {"down_proj", 5120, 17408},
            {"qkv_proj", 14336, 5120},
            {"in_z",      6144, 5120},
            {"o_proj",    5120, 6144},
            {"lm_head", 248320, 5120},
        };

        std::printf("\n=== H6 Base-243 decode microbench vs gemv_2bit_g128_q35_m1 (M=1) ===\n");
        std::printf("v1 group = 32B W + 2B scale = 34B (2.125 bpw) | v2 = 24B A + 2B B + 2B scale = 28B (1.750 bpw)\n");
        std::printf("timing: batched async CBs (no idle gaps), rotating weight copies (>=~300MB working set), 36 reps\n\n");
        std::printf("%-10s %-13s %9s %9s %7s %8s %7s  %s\n",
                    "shape", "kernel", "med_ms", "min_ms", "GB/s", "TOP/s", "sp_med", "parity");

        const int WARM = 12, REPS = 36;
        for (const Shape& sh : shapes) {
            const uint32_t N = sh.N, K = sh.K, ng = K / 128u;
            const uint64_t wbytes_v1 = uint64_t(N) * (K / 4u) + uint64_t(N) * ng * 2u;
            const uint64_t wbytes_v2 = uint64_t(N) * ng * (24u + 2u + 2u);
            const bool do_parity = (uint64_t(N) * K <= 200ull * 1000ull * 1000ull);

            // choose copy count so each kernel streams ~>= 300 MB distinct weight memory
            uint64_t target = 300ull << 20;
            uint64_t minbytes = std::min(wbytes_v1, wbytes_v2);
            int ncopies = int((target + minbytes - 1) / minbytes);
            if (ncopies < 1) ncopies = 1;
            if (ncopies > 40) ncopies = 40;
            // reduce copies slightly for biggest shape
            const uint64_t stride_v1 = ((wbytes_v1 + 4095) / 4096) * 4096;
            const uint64_t stride_v2 = ((wbytes_v2 + 4095) / 4096) * 4096;
            // keep total allocation per shape < ~1.2 GB
            while (uint64_t(ncopies) * (stride_v1 + stride_v2) > (1200ull << 20) && ncopies > 1) ncopies /= 2;

            id<MTLBuffer> xbuf = mk_buf(dev, size_t(K) * 2);
            id<MTLBuffer> gsbuf = mk_buf(dev, size_t(ng) * 4);
            {
                uint16_t* xh = (uint16_t*)xbuf.contents;
                uint32_t s = 0x1234567u;
                for (uint32_t k = 0; k < K; ++k) {
                    float v = ((int)(xs(s) % 2001u) - 1000) * 0.001f;
                    xh[k] = f2h(v);
                }
                float* gs = (float*)gsbuf.contents;
                for (uint32_t g = 0; g < ng; ++g) {
                    float sm = 0.0f;
                    for (uint32_t i = 0; i < 128u; ++i) sm += h2f(xh[g * 128u + i]);
                    gs[g] = sm;
                }
            }

            id<MTLBuffer> w1 = mk_buf(dev, size_t(ncopies) * stride_v1);
            id<MTLBuffer> s1 = mk_buf(dev, size_t(N) * ng * 2u);
            id<MTLBuffer> wa = mk_buf(dev, size_t(ncopies) * stride_v2);
            id<MTLBuffer> wb = mk_buf(dev, size_t(ncopies) * stride_v2 / 12u + 4096);
            id<MTLBuffer> y1 = mk_buf(dev, size_t(N) * 2u);
            id<MTLBuffer> y2 = mk_buf(dev, size_t(N) * 2u);
            {
                uint16_t* sm = (uint16_t*)s1.contents;
                uint32_t s = 0x9e3779b9u;
                for (uint64_t i = 0; i < uint64_t(N) * ng; ++i) {
                    float scl = 0.001f + float(xs(s) % 1000u) * 0.00001f;
                    sm[i] = f2h(scl);
                }
            }
            uint32_t sgen = 0xdeadbeefu;
            if (do_parity) {
                std::vector<uint8_t> codes(K);
                std::vector<uint32_t> w1row(K / 16u);
                std::vector<uint32_t> a6(ng * 6u);
                std::vector<uint16_t> bv(ng);
                for (uint32_t n = 0; n < N; ++n) {
                    for (uint32_t k = 0; k < K; ++k) codes[k] = uint8_t(xs(sgen) % 3u);
                    encode_v1(codes.data(), K, w1row.data());
                    std::memcpy((uint8_t*)w1.contents + uint64_t(n) * (K / 4u),
                                w1row.data(), size_t(K / 4u));
                    for (uint32_t g = 0; g < ng; ++g)
                        encode_v2_group(codes.data() + g * 128u, &a6[g * 6u], &bv[g]);
                    std::memcpy((uint8_t*)wa.contents + uint64_t(n) * ng * 24u,
                                a6.data(), size_t(ng) * 24u);
                    std::memcpy((uint8_t*)wb.contents + uint64_t(n) * ng * 2u,
                                bv.data(), size_t(ng) * 2u);
                }
                // replicate copy0 to all copies
                for (int cp = 1; cp < ncopies; ++cp) {
                    std::memcpy((uint8_t*)w1.contents + uint64_t(cp) * stride_v1, w1.contents, wbytes_v1);
                    std::memcpy((uint8_t*)wa.contents + uint64_t(cp) * stride_v2, wa.contents, uint64_t(N) * ng * 24u);
                    // B copy: stored at offset cp*(N*ng*2) within wb
                    std::memcpy((uint8_t*)wb.contents + uint64_t(cp) * uint64_t(N) * ng * 2u, wb.contents, uint64_t(N) * ng * 2u);
                }
            } else {
                uint8_t* pa = (uint8_t*)wa.contents;
                uint8_t* pb = (uint8_t*)wb.contents;
                uint32_t* p1 = (uint32_t*)w1.contents;
                // fill copy 0 with loops
                {
                    uint32_t s = 0x51ed270bu;
                    for (uint64_t i = 0; i < uint64_t(N) * ng * 24u; ++i) { s = s * 1664525u + 1013904223u; pa[i] = uint8_t((s >> 8) % 243u); }
                    for (uint64_t i = 0; i < uint64_t(N) * ng; ++i) {
                        s = s * 1664525u + 1013904223u; uint32_t v = (s >> 8) % 243u;
                        s = s * 1664525u + 1013904223u; uint32_t v2t = (s >> 8) % 27u;
                        pb[i * 2] = uint8_t(v); pb[i * 2 + 1] = uint8_t(v2t);
                    }
                    for (uint64_t i = 0; i < uint64_t(N) * (K / 16u); ++i) {
                        s = s * 1664525u + 1013904223u;
                        uint32_t u = 0;
                        for (int b = 0; b < 8; ++b) { s = s * 1664525u + 1013904223u; u |= ((s >> 10) % 3u) << (2 * b); }
                        p1[i] = u;
                    }
                }
                for (int cp = 1; cp < ncopies; ++cp) {
                    std::memcpy((uint8_t*)w1.contents + uint64_t(cp) * stride_v1, w1.contents, wbytes_v1);
                    std::memcpy((uint8_t*)wa.contents + uint64_t(cp) * stride_v2, wa.contents, uint64_t(N) * ng * 24u);
                    std::memcpy((uint8_t*)wb.contents + uint64_t(cp) * uint64_t(N) * ng * 2u, wb.contents, uint64_t(N) * ng * 2u);
                }
            }
            const uint64_t bstride = uint64_t(N) * ng * 2u;

            const uint32_t n_tg = (N + 7u) / 8u;
            const uint32_t n_tg16 = (N + 15u) / 16u;
            Q35LinearParams lp{1u, N, K, ng};

            auto run_v1 = [&](id<MTLComputeCommandEncoder> en, uint64_t off, id<MTLBuffer>, uint64_t) {
                [en setComputePipelineState:p_v1];
                [en setBuffer:xbuf offset:0 atIndex:0];
                [en setBuffer:w1 offset:NSUInteger(off) atIndex:1];
                [en setBuffer:s1 offset:0 atIndex:2]; [en setBuffer:y1 offset:0 atIndex:3];
                [en setBuffer:gsbuf offset:0 atIndex:4]; [en setBytes:&lp length:sizeof(lp) atIndex:5];
                [en dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            };
            auto make_cand = [&](id<MTLComputePipelineState> ps, id<MTLBuffer> ybuf, uint32_t ltgs, uint32_t thr, id<MTLBuffer> lutb) {
                return [&, ps, ybuf, ltgs, thr, lutb](id<MTLComputeCommandEncoder> en, uint64_t off, id<MTLBuffer> bsel, uint64_t) {
                    [en setComputePipelineState:ps];
                    [en setBuffer:xbuf offset:0 atIndex:0];
                    [en setBuffer:wa offset:NSUInteger(off) atIndex:1];
                    [en setBuffer:wb offset:NSUInteger((off / stride_v2) * bstride) atIndex:2];
                    [en setBuffer:s1 offset:0 atIndex:3];
                    [en setBuffer:ybuf offset:0 atIndex:4]; [en setBuffer:gsbuf offset:0 atIndex:5];
                    [en setBytes:&lp length:sizeof(lp) atIndex:6];
                    if (lutb) [en setBuffer:lutb offset:0 atIndex:7];
                    [en dispatchThreadgroups:MTLSizeMake(ltgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(thr, 1, 1)];
                };
            };

            auto exec_once = [&](std::function<void(Enc)> fn) {
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
                    fn(en);
                    [en endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
            };

            auto run_cand_job = [&](id<MTLComputePipelineState> ps, id<MTLBuffer> ybuf, uint32_t ltgs, uint32_t thr, id<MTLBuffer> lutb) {
                return [&, ps, ybuf, ltgs, thr, lutb](id<MTLComputeCommandEncoder> en, int r) {
                    const uint64_t cp = uint64_t(r % ncopies);
                    [en setComputePipelineState:ps];
                    [en setBuffer:xbuf offset:0 atIndex:0];
                    [en setBuffer:wa offset:NSUInteger(cp * stride_v2) atIndex:1];
                    [en setBuffer:wb offset:NSUInteger(cp * bstride) atIndex:2];
                    [en setBuffer:s1 offset:0 atIndex:3];
                    [en setBuffer:ybuf offset:0 atIndex:4]; [en setBuffer:gsbuf offset:0 atIndex:5];
                    [en setBytes:&lp length:sizeof(lp) atIndex:6];
                    if (lutb) [en setBuffer:lutb offset:0 atIndex:7];
                    [en dispatchThreadgroups:MTLSizeMake(ltgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(thr, 1, 1)];
                };
            };
            auto run_v1_job = [&](id<MTLComputeCommandEncoder> en, int r) {
                const uint64_t cp = uint64_t(r % ncopies);
                [en setComputePipelineState:p_v1];
                [en setBuffer:xbuf offset:0 atIndex:0];
                [en setBuffer:w1 offset:NSUInteger(cp * stride_v1) atIndex:1];
                [en setBuffer:s1 offset:0 atIndex:2]; [en setBuffer:y1 offset:0 atIndex:3];
                [en setBuffer:gsbuf offset:0 atIndex:4]; [en setBytes:&lp length:sizeof(lp) atIndex:5];
                [en dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            };

            struct Cand { const char* name; id<MTLComputePipelineState> ps; uint32_t ltgs; uint32_t thr; id<MTLBuffer> lutb; };
            Cand cands[] = {
                {"b243_tg16",   p_tg,   n_tg,   64,  lut_buf},
                {"b243_dev16",  p_dev,  n_tg,   64,  lut_buf},
                {"b243_tghalf", p_th,   n_tg,   64,  lut_buf},
                {"b243_mul",    p_mul,  n_tg,   64,  nil},
                {"b243_tg16x16",p_tg8,  n_tg16, 128, lut_buf},
            };
            bool exact[5] = {false,false,false,false,false};
            double maxdif[5] = {0,0,0,0,0};
            if (do_parity) {
                exec_once([&](id<MTLComputeCommandEncoder> en) { run_v1_job(en, 0); });
                const std::vector<uint16_t> ref((const uint16_t*)y1.contents, (const uint16_t*)y1.contents + N);
                for (int ci = 0; ci < 5; ++ci) {
                    std::memset(y2.contents, 0xAB, size_t(N) * 2u);
                    auto f = run_cand_job(cands[ci].ps, y2, cands[ci].ltgs, cands[ci].thr, cands[ci].lutb);
                    exec_once([&](id<MTLComputeCommandEncoder> en) { f(en, 0); });
                    const uint16_t* b = (const uint16_t*)y2.contents;
                    uint64_t ex = 0;
                    for (uint32_t n = 0; n < N; ++n) {
                        if (ref[n] == b[n]) ex++;
                        maxdif[ci] = std::max(maxdif[ci], (double)std::fabs(h2f(ref[n]) - h2f(b[n])));
                    }
                    exact[ci] = (ex == N);
                }
            }
            struct JobSpec { const char* name; std::function<void(Enc,int)> fn; uint64_t wbytes; std::string par; };
            std::vector<JobSpec> specs;
            specs.push_back({"2bit_v1", run_v1_job, wbytes_v1, "base (" + std::to_string(ncopies) + " copies)"});
            for (int ci = 0; ci < 5; ++ci) {
                std::function<void(Enc,int)> fn =
                    run_cand_job(cands[ci].ps, y2, cands[ci].ltgs, cands[ci].thr, cands[ci].lutb);
                specs.push_back({cands[ci].name, fn, wbytes_v2, do_parity ? (exact[ci] ? std::string("EXACT") : std::string("DIFF")) : std::string("skip(timing only)")});
            }
            // Single-CB inner-loop timing: one CB encodes NINNER dispatches (rotating weight
            // copies), GPU time / NINNER. Saturated GPU per CB (~2-20 ms) -> stable clocks,
            // no cross-CB overlap/timestamp artifacts.
            auto measure = [&](const std::function<void(Enc,int)>& fn, int base_copy) -> double {
                const int NINNER = 16, REPS = 5;
                auto one_cb = [&](int n, int start_copy, bool wait) -> double {
                    @autoreleasepool {
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
                        for (int i = 0; i < n; ++i) fn(en, start_copy + i);
                        [en endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        return ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3 / double(n);
                    }
                };
                // burn to boost clocks (24 dispatches in one CB)
                one_cb(24, base_copy, true);
                std::vector<double> v;
                for (int r = 0; r < REPS; ++r) v.push_back(one_cb(NINNER, base_copy + r * NINNER, true));
                std::sort(v.begin(), v.end());
                return v[v.size() / 2];
            };
            // per-shape burn after allocations
            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
                for (int i = 0; i < 64; ++i) run_v1_job(en, i);
                [en endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            const int nj = int(specs.size());
            std::vector<std::vector<double>> pass_meds(nj);
            for (int pass = 0; pass < 3; ++pass) {
                for (int k = 0; k < nj; ++k) {
                    const int j = (pass == 1) ? (nj - 1 - k) : ((k + pass) % nj);
                    pass_meds[j].push_back(measure(specs[j].fn, pass * 16));
                }
            }
            std::vector<double> med(nj);
            for (int j = 0; j < nj; ++j) std::sort(pass_meds[j].begin(), pass_meds[j].end());
            for (int j = 0; j < nj; ++j) med[j] = pass_meds[j][pass_meds[j].size() / 2];
            double med_v1 = med[0];
            std::printf("%-10s %-14s %9s %9s %7s %8s %7s  %s\n",
                        sh.name, "kernel", "med_ms", "passes", "GB/s", "TOP/s", "sp_med", "parity");
            for (int j = 0; j < nj; ++j) {
                double m = med[j];
                double gbs = double(specs[j].wbytes) / (m * 1e-3) / 1e9;
                double ton = 2.0 * double(N) * K / (m * 1e-3) / 1e12;
                std::printf("%-10s %-14s %9.4f  %7.3f/%7.3f/%7.3f %7.1f %8.2f %6.3fx  %s\n",
                            sh.name, specs[j].name, m,
                            pass_meds[j][0], pass_meds[j][1], pass_meds[j][2],
                            gbs, ton, med_v1 / m, specs[j].par.c_str());
            }
            std::printf("\n");
            std::fflush(stdout);
        }
    }
    return 0;
}
